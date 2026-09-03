use crate::sp_compress::adj::{AdjStore, INVALID_ADJ};
use crate::sp_compress::arena::{PNodeArena, INVALID_PNODE, PK_ATOMIC, PK_PARALLEL, PK_SERIES};
use crate::sp_compress::pmap32::{make_pair_key, pair_first, pair_second, FlatPairMap, PairKey};
use crate::sp_compress::types32::{
    child_as_edge, child_as_macro, child_is_edge, make_child_edge, make_child_macro, ChildRef,
    CompressionResult, CoreEdge, SpNode, SpNodeId, SpTree, SP_KIND_PARALLEL, SP_KIND_SERIES,
};
use crate::{stable_radix_sort_8bit, EdgeId, NodeId};
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
struct WorkEdge {
    u: NodeId,
    v: NodeId,
    pnode: u32,
    adj_node_u: u32,
    adj_node_v: u32,
    bucket_next: u32,
}

const _: () = assert!(std::mem::size_of::<WorkEdge>() == 24);

#[derive(Clone, Copy, Debug, Default)]
struct MaterializedChildKey {
    kind: u32,
    first_edge: u32,
    child: ChildRef,
}

#[inline(always)]
fn work_deactivate(w: &mut WorkEdge) {
    w.pnode = INVALID_PNODE;
}

pub fn compress_borrowed(
    n_nodes: u32,
    input_edges: &[crate::sp_compress::types32::InputEdge],
    contractible: &[u8],
) -> CompressionResult {
    let debug_reduction32 = std::env::var_os("BF_DEBUG_SP_COMPRESS_REDUCTION32").is_some()
        && input_edges.len() >= 1_000_000;
    let mut tree = SpTree::default();
    tree.stats.input_nodes = n_nodes;
    tree.stats.input_edges = input_edges.len() as u32;

    let t_input_edges = Instant::now();
    tree.set_input_edges(input_edges);
    if debug_reduction32 {
        eprintln!(
            "[sp-compress-reduction32] phase=input_edges ms={:.3} n_nodes={} edges={}",
            t_input_edges.elapsed().as_secs_f64() * 1000.0,
            n_nodes,
            input_edges.len(),
        );
    }

    if contractible.len() < n_nodes as usize {
        return CompressionResult {
            tree,
            success: false,
            error_message: Some("contractible mask shorter than n_nodes"),
        };
    }

    let t_init_work = Instant::now();
    let mut arena = PNodeArena::new();
    let work_capacity_hint = input_edges
        .len()
        .saturating_add(input_edges.len() / 2)
        .saturating_add(input_edges.len() / 4)
        .saturating_add(16);
    arena.reserve(work_capacity_hint);

    let mut adj = AdjStore::new();

    let mut pmap = FlatPairMap::default();
    pmap.init(input_edges.len() + 16);

    let pnode_start = arena.bulk_init_atomic(input_edges);

    let mut edges: Vec<WorkEdge> = Vec::with_capacity(work_capacity_hint);
    adj.init(n_nodes, input_edges.len());

    for (k, ie) in input_edges.iter().enumerate() {
        let pnode_id = pnode_start + k as u32;
        let edge_idx = edges.len() as u32;
        let adj_u = adj.insert(ie.u, edge_idx);
        let adj_v = if ie.u != ie.v {
            adj.insert(ie.v, edge_idx)
        } else {
            INVALID_ADJ
        };
        edges.push(WorkEdge {
            u: ie.u,
            v: ie.v,
            pnode: pnode_id,
            adj_node_u: adj_u,
            adj_node_v: adj_v,
            bucket_next: u32::MAX,
        });

        if ie.u != ie.v {
            let k = make_pair_key(ie.u, ie.v);
            let r = pmap.on_seen(k, edge_idx);
            apply_on_seen(r, edge_idx, &mut edges);
        }
    }
    if debug_reduction32 {
        eprintln!(
            "[sp-compress-reduction32] phase=init_work ms={:.3} work_edges={} adj_half_edges={} pmap_slots={} pmap_buckets={}",
            t_init_work.elapsed().as_secs_f64() * 1000.0,
            edges.len(),
            adj.head.len(),
            pmap.slots.len(),
            pmap.buckets.len(),
        );
    }
    let t_dirty_nodes = Instant::now();
    let mut node_dirty: Vec<NodeId> = Vec::new();
    let mut node_in_dirty: Vec<u64> = vec![0; (n_nodes as usize).div_ceil(64)];

    let n_nodes = n_nodes as usize;

    for v_idx in 0..n_nodes {
        let v = NodeId(v_idx as u32);
        if contractible[v_idx] != 0 && adj.deg[v_idx] == 2 {
            let bit = 1u64 << (v_idx & 63);
            let w = &mut node_in_dirty[v_idx >> 6];
            if (*w & bit) == 0 {
                *w |= bit;
                node_dirty.push(v);
            }
        }
    }
    if debug_reduction32 {
        eprintln!(
            "[sp-compress-reduction32] phase=init_dirty_nodes ms={:.3} dirty_nodes={}",
            t_dirty_nodes.elapsed().as_secs_f64() * 1000.0,
            node_dirty.len(),
        );
    }

    let t_dirty_pairs = Instant::now();
    let mut pair_dirty: Vec<PairKey> = Vec::new();

    if !pmap.buckets.is_empty() {
        for slot in pmap.slots.iter() {
            let v = slot.value;
            if FlatPairMap::is_indirect(v) {
                let bid = FlatPairMap::bucket_index(v) as usize;
                if pmap.buckets[bid].count >= 2 {
                    pair_dirty.push(slot.key);
                }
            }
        }
    }
    if debug_reduction32 {
        eprintln!(
            "[sp-compress-reduction32] phase=init_dirty_pairs ms={:.3} dirty_pairs={}",
            t_dirty_pairs.elapsed().as_secs_f64() * 1000.0,
            pair_dirty.len(),
        );
    }
    let mut series_reductions: u32 = 0;
    let mut parallel_reductions: u32 = 0;

    let mut bucket_edges_buf: Vec<u32> = Vec::with_capacity(64);
    let mut kid_pnodes_buf: Vec<u32> = Vec::with_capacity(64);

    let t_reduce = Instant::now();
    while !node_dirty.is_empty() || !pair_dirty.is_empty() {
        while let Some(v) = node_dirty.pop() {
            let v_idx = v.idx();
            node_in_dirty[v_idx >> 6] &= !(1u64 << (v_idx & 63));

            if contractible[v_idx] == 0 {
                continue;
            }
            if adj.deg[v_idx] != 2 {
                continue;
            }

            let (e1_idx, e2_idx) = adj.take_two(v);
            if e1_idx == e2_idx {
                continue;
            }

            let (e1_p, e1_u, e1_v, e1_au, e1_av) = {
                let e = &edges[e1_idx as usize];
                (e.pnode, e.u, e.v, e.adj_node_u, e.adj_node_v)
            };
            if e1_p == INVALID_PNODE || e1_u == e1_v {
                continue;
            }

            let (e2_p, e2_u, e2_v, e2_au, e2_av) = {
                let e = &edges[e2_idx as usize];
                (e.pnode, e.u, e.v, e.adj_node_u, e.adj_node_v)
            };
            if e2_p == INVALID_PNODE || e2_u == e2_v {
                continue;
            }

            let a = if e1_u == v { e1_v } else { e1_u };
            let b = if e2_u == v { e2_v } else { e2_u };
            if a == v || b == v {
                continue;
            }

            let merged = arena.combine_series(v, a, b, e1_p, e2_p);

            adj.remove(e1_u, e1_au);
            if e1_u != e1_v {
                adj.remove(e1_v, e1_av);
            }
            adj.remove(e2_u, e2_au);
            if e2_u != e2_v {
                adj.remove(e2_v, e2_av);
            }
            work_deactivate(&mut edges[e1_idx as usize]);
            work_deactivate(&mut edges[e2_idx as usize]);

            add_new_edge(
                a,
                b,
                merged,
                &mut edges,
                &mut adj,
                &mut pmap,
                &mut node_dirty,
                &mut node_in_dirty,
                &mut pair_dirty,
                contractible,
                n_nodes,
            );
            series_reductions += 1;
        }

        while let Some(k) = pair_dirty.pop() {
            bucket_compact(&mut pmap, &mut edges, k);

            let bid_opt = pmap.find_bucket(k);
            let bid = match bid_opt {
                Some(b) => b,
                None => continue,
            };
            if pmap.buckets[bid as usize].count < 2 {
                continue;
            }

            bucket_edges_buf.clear();
            let mut cur = pmap.buckets[bid as usize].head;
            while cur != u32::MAX {
                let e = &edges[cur as usize];
                let nxt = e.bucket_next;
                if e.pnode != INVALID_PNODE {
                    bucket_edges_buf.push(cur);
                }
                cur = nxt;
            }
            if bucket_edges_buf.len() < 2 {
                continue;
            }

            let a = pair_first(k);
            let c = pair_second(k);

            kid_pnodes_buf.clear();
            kid_pnodes_buf.reserve(bucket_edges_buf.len());
            for &idx in &bucket_edges_buf {
                kid_pnodes_buf.push(edges[idx as usize].pnode);
            }

            let merged = arena.make_parallel(a, c, &kid_pnodes_buf);

            for &idx in &bucket_edges_buf {
                let (eu, ev, eau, eav) = {
                    let e = &edges[idx as usize];
                    (e.u, e.v, e.adj_node_u, e.adj_node_v)
                };
                adj.remove(eu, eau);
                if eu != ev {
                    adj.remove(ev, eav);
                }
                work_deactivate(&mut edges[idx as usize]);
            }
            pmap.erase_pair(k);

            add_new_edge(
                a,
                c,
                merged,
                &mut edges,
                &mut adj,
                &mut pmap,
                &mut node_dirty,
                &mut node_in_dirty,
                &mut pair_dirty,
                contractible,
                n_nodes,
            );
            parallel_reductions += 1;
        }
    }
    if debug_reduction32 {
        eprintln!(
            "[sp-compress-reduction32] phase=reduce ms={:.3} series={} parallel={} work_edges={}",
            t_reduce.elapsed().as_secs_f64() * 1000.0,
            series_reductions,
            parallel_reductions,
            edges.len(),
        );
    }

    let reduction_count = (series_reductions as usize)
        .saturating_add(parallel_reductions as usize);
    tree.macros.reserve(reduction_count.saturating_add(16));
    tree.children.reserve(
        reduction_count
            .saturating_mul(2)
            .saturating_add(16),
    );
    tree.core_edges.reserve(
        input_edges
            .len()
            .saturating_sub(reduction_count)
            .saturating_add(16),
    );
    let t_materialize = Instant::now();
    let mut node_used: Vec<u64> = vec![0u64; n_nodes.div_ceil(64)];

    let mut mat_stack: Vec<(u32, u8)> = Vec::with_capacity(64);
    let mut mat_resolved: Vec<ChildRef> = Vec::with_capacity(64);
    let mut mat_sort_keys: Vec<MaterializedChildKey> = Vec::with_capacity(64);
    let mut mat_sort_scratch: Vec<MaterializedChildKey> = Vec::with_capacity(64);
    let mut macro_first_edges: Vec<EdgeId> = Vec::with_capacity(
        reduction_count.saturating_add(16),
    );

    for i in 0..edges.len() {
        let (epn, mut ce_u, mut ce_v) = {
            let e = &edges[i];
            if e.pnode == INVALID_PNODE {
                continue;
            }
            (e.pnode, e.u, e.v)
        };
        node_used[ce_u.idx() >> 6] |= 1u64 << (ce_u.idx() & 63);
        if ce_u != ce_v {
            node_used[ce_v.idx() >> 6] |= 1u64 << (ce_v.idx() & 63);
        }

        let root_ref = materialize(
            epn,
            &mut arena,
            &mut tree,
            &mut mat_stack,
            &mut mat_resolved,
            &mut mat_sort_keys,
            &mut mat_sort_scratch,
            &mut macro_first_edges,
        );

        if ce_u.0 > ce_v.0 {
            std::mem::swap(&mut ce_u, &mut ce_v);
        }
        tree.core_edges.push(CoreEdge {
            u: ce_u.0,
            v: ce_v.0,
            child: root_ref,
        });
    }
    if debug_reduction32 {
        eprintln!(
            "[sp-compress-reduction32] phase=materialize ms={:.3} macros={} children={} core_edges={}",
            t_materialize.elapsed().as_secs_f64() * 1000.0,
            tree.macros.len(),
            tree.children.len(),
            tree.core_edges.len(),
        );
    }
    let t_cleanup = Instant::now();
    arena.drop_storage();
    let _ = std::mem::take(&mut edges);
    adj.drop_storage();
    pmap.drop_storage();
    let _ = std::mem::take(&mut node_dirty);
    let _ = std::mem::take(&mut node_in_dirty);
    let _ = std::mem::take(&mut pair_dirty);
    if debug_reduction32 {
        eprintln!(
            "[sp-compress-reduction32] phase=cleanup ms={:.3}",
            t_cleanup.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let t_canon = Instant::now();
    canonize_series_orientation(&mut tree, &mut macro_first_edges);
    if debug_reduction32 {
        eprintln!(
            "[sp-compress-reduction32] phase=canon_series ms={:.3}",
            t_canon.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let t_sort = Instant::now();
    radix_sort_core_edges(&mut tree.core_edges);
    if debug_reduction32 {
        eprintln!(
            "[sp-compress-reduction32] phase=sort_core_edges ms={:.3}",
            t_sort.elapsed().as_secs_f64() * 1000.0,
        );
    }

    let t_collect_core_nodes = Instant::now();
    for v_idx in 0..n_nodes {
        if (node_used[v_idx >> 6] & (1u64 << (v_idx & 63))) != 0 {
            tree.core_nodes.push(NodeId(v_idx as u32));
        }
    }
    if debug_reduction32 {
        eprintln!(
            "[sp-compress-reduction32] phase=collect_core_nodes ms={:.3} core_nodes={}",
            t_collect_core_nodes.elapsed().as_secs_f64() * 1000.0,
            tree.core_nodes.len(),
        );
    }

    let t_stats = Instant::now();
    tree.stats.iterations = 1;
    tree.stats.series_reductions = series_reductions;
    tree.stats.parallel_reductions = parallel_reductions;
    tree.stats.fully_sp_reducible =
        if tree.core_edges.len() == 1 && tree.core_edges[0].u != tree.core_edges[0].v {
            1
        } else {
            0
        };

    tree.update_stats();

    // widen_tree copies these into new u64 columns right away, so shrinking here only adds copies
    tree.core_nodes.shrink_to_fit();
    tree.input_endpoints.shrink_to_fit();
    if debug_reduction32 {
        eprintln!(
            "[sp-compress-reduction32] phase=stats_shrink ms={:.3} macros={} core_nodes={} core_edges={} input_endpoints={}",
            t_stats.elapsed().as_secs_f64() * 1000.0,
            tree.macros.len(),
            tree.core_nodes.len(),
            tree.core_edges.len(),
            tree.input_endpoints.len(),
        );
    }

    CompressionResult {
        tree,
        success: true,
        error_message: None,
    }
}

fn radix_sort_core_edges(edges: &mut [CoreEdge]) {
    if edges.len() < 2 {
        return;
    }

    let mut scratch = vec![CoreEdge::default(); edges.len()];
    // least significant byte first gives the same (u, v, child) order as a comparison sort
    stable_radix_sort_8bit(edges, &mut scratch, 12, core_edge_radix_byte);
}

#[inline(always)]
fn core_edge_radix_byte(edge: &CoreEdge, pass: usize) -> usize {
    let (key, byte) = match pass {
        0..=3 => (edge.child, pass),
        4..=7 => (edge.v, pass - 4),
        _ => (edge.u, pass - 8),
    };
    ((key >> (byte * 8)) & 0xff) as usize
}

#[inline(always)]
fn apply_on_seen(
    result: crate::sp_compress::pmap32::OnSeenResult,
    edge_idx: u32,
    edges: &mut [WorkEdge],
) {
    use crate::sp_compress::pmap32::OnSeenResult;
    match result {
        OnSeenResult::SingleStored => {}
        OnSeenResult::InsertedFirst { bucket_next } => {
            edges[edge_idx as usize].bucket_next = bucket_next;
        }
        OnSeenResult::PromotedAndInserted {
            promoted_edge,
            bucket_next,
        } => {
            edges[promoted_edge as usize].bucket_next = u32::MAX;

            edges[edge_idx as usize].bucket_next = bucket_next;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn add_new_edge(
    u: NodeId,
    v: NodeId,
    pnode_id: u32,
    edges: &mut Vec<WorkEdge>,
    adj: &mut AdjStore,
    pmap: &mut FlatPairMap,
    node_dirty: &mut Vec<NodeId>,
    node_in_dirty: &mut [u64],
    pair_dirty: &mut Vec<PairKey>,
    contractible: &[u8],
    n_nodes: usize,
) -> u32 {
    let idx = edges.len() as u32;
    let adj_u = adj.insert(u, idx);
    let adj_v = if u != v {
        adj.insert(v, idx)
    } else {
        INVALID_ADJ
    };
    edges.push(WorkEdge {
        u,
        v,
        pnode: pnode_id,
        adj_node_u: adj_u,
        adj_node_v: adj_v,
        bucket_next: u32::MAX,
    });

    if u != v {
        let k = make_pair_key(u, v);
        let r = pmap.on_seen(k, idx);

        let needs_pair_dirty = matches!(
            r,
            crate::sp_compress::pmap32::OnSeenResult::PromotedAndInserted { .. }
                | crate::sp_compress::pmap32::OnSeenResult::InsertedFirst { .. }
        );
        apply_on_seen(r, idx, edges);
        if needs_pair_dirty {
            pair_dirty.push(k);
        }
    }

    let try_enq = |w: NodeId, node_dirty: &mut Vec<NodeId>, node_in_dirty: &mut [u64]| {
        let wi = w.idx();
        if wi >= n_nodes {
            return;
        }
        if contractible[wi] == 0 {
            return;
        }
        if adj.deg[wi] != 2 {
            return;
        }
        let bit = 1u64 << (wi & 63);
        if (node_in_dirty[wi >> 6] & bit) != 0 {
            return;
        }
        node_in_dirty[wi >> 6] |= bit;
        node_dirty.push(w);
    };
    try_enq(u, node_dirty, node_in_dirty);
    if u != v {
        try_enq(v, node_dirty, node_in_dirty);
    }

    idx
}

#[inline]
fn bucket_compact(pmap: &mut FlatPairMap, edges: &mut [WorkEdge], k: PairKey) {
    let bid = match pmap.find_bucket(k) {
        Some(b) => b,
        None => return,
    };
    let bid_us = bid as usize;
    let mut cur = pmap.buckets[bid_us].head;
    let mut new_head: u32 = u32::MAX;
    let mut kept: u32 = 0;
    while cur != u32::MAX {
        let e = &mut edges[cur as usize];
        let nxt = e.bucket_next;
        if e.pnode != INVALID_PNODE {
            e.bucket_next = new_head;
            new_head = cur;
            kept += 1;
        }
        cur = nxt;
    }
    pmap.buckets[bid_us].head = new_head;
    pmap.buckets[bid_us].count = kept;
    if kept == 0 {
        pmap.erase_pair(k);
    }
}

fn materialize(
    root_pnode: u32,
    arena: &mut PNodeArena,
    tree: &mut SpTree,
    mat_stack: &mut Vec<(u32, u8)>,
    mat_resolved: &mut Vec<ChildRef>,
    mat_sort_keys: &mut Vec<MaterializedChildKey>,
    mat_sort_scratch: &mut Vec<MaterializedChildKey>,
    macro_first_edges: &mut Vec<EdgeId>,
) -> ChildRef {
    mat_stack.clear();
    mat_stack.push((root_pnode, 0));

    while let Some(&top) = mat_stack.last() {
        let (p, phase) = top;

        let (kind, left_kid, left, right) = {
            let pn = &arena.pool[p as usize];
            (pn.kind, pn.left_kid, pn.left, pn.right)
        };

        if kind == PK_ATOMIC {
            mat_stack.pop();
            continue;
        }

        if phase == 0 {
            mat_stack.last_mut().unwrap().1 = 1;
            let mut previous = INVALID_PNODE;
            let mut c = left_kid;
            while c != INVALID_PNODE {
                mat_stack.push((c, 0));
                let next = arena.next_child(p, previous, c);
                previous = c;
                c = next;
            }
            continue;
        }

        mat_resolved.clear();
        let mut previous = INVALID_PNODE;
        let mut c = left_kid;
        while c != INVALID_PNODE {
            let next = arena.next_child(p, previous, c);
            let cn = &arena.pool[c as usize];
            if cn.kind == PK_ATOMIC {
                mat_resolved.push(make_child_edge(cn.edge_id));
            } else {
                let mm: SpNodeId = cn.edge_id.0;
                mat_resolved.push(make_child_macro(mm));
            }
            previous = c;
            c = next;
        }

        if kind == PK_PARALLEL && mat_resolved.len() > 1 {
            mat_sort_keys.clear();
            mat_sort_keys.reserve(mat_resolved.len());
            for &child in mat_resolved.iter() {
                let child_kind = if child_is_edge(child) {
                    0
                } else {
                    tree.macros[child_as_macro(child) as usize].kind as u32
                };
                mat_sort_keys.push(MaterializedChildKey {
                    kind: child_kind,
                    first_edge: child_first_edge_id(macro_first_edges, child).0,
                    child,
                });
            }
            radix_sort_materialized_children(mat_sort_keys, mat_sort_scratch);
            mat_resolved.clear();
            mat_resolved.extend(mat_sort_keys.iter().map(|key| key.child));
        }

        let children_offset = tree.children.len() as u32;
        for &cr in mat_resolved.iter() {
            tree.children.push(cr);
        }

        let m = SpNode {
            kind: if kind == PK_SERIES {
                SP_KIND_SERIES
            } else {
                SP_KIND_PARALLEL
            },
            _pad: [0; 3],
            left: left.0,
            right: right.0,
            children_offset,
            children_count: mat_resolved.len() as u32,
        };

        let new_mid = tree.macros.len() as SpNodeId;
        tree.macros.push(m);
        let first_edge = mat_resolved
            .first()
            .map(|&child| child_first_edge_id(macro_first_edges, child))
            .unwrap_or(EdgeId::INVALID);
        debug_assert_eq!(new_mid as usize, macro_first_edges.len());
        macro_first_edges.push(first_edge);

        arena.pool[p as usize].edge_id = EdgeId(new_mid);

        mat_stack.pop();
    }

    let root = &arena.pool[root_pnode as usize];
    if root.kind == PK_ATOMIC {
        return make_child_edge(root.edge_id);
    }
    make_child_macro(root.edge_id.0)
}

#[inline(always)]
fn child_first_edge_id(macro_first_edges: &[EdgeId], child: ChildRef) -> EdgeId {
    if child_is_edge(child) {
        child_as_edge(child)
    } else {
        macro_first_edges
            .get(child_as_macro(child) as usize)
            .copied()
            .unwrap_or(EdgeId::INVALID)
    }
}

fn radix_sort_materialized_children(
    keys: &mut [MaterializedChildKey],
    scratch: &mut Vec<MaterializedChildKey>,
) {
    if keys.len() < 2 {
        return;
    }
    scratch.resize(keys.len(), MaterializedChildKey::default());
    stable_radix_sort_8bit(
        keys,
        scratch.as_mut_slice(),
        12,
        materialized_child_radix_byte,
    );
}

#[inline(always)]
fn materialized_child_radix_byte(key: &MaterializedChildKey, pass: usize) -> usize {
    let (word, byte) = match pass {
        0..=3 => (key.child, pass),
        4..=7 => (key.first_edge, pass - 4),
        _ => (key.kind, pass - 8),
    };
    ((word >> (byte * 8)) & 0xff) as usize
}

fn canonize_series_orientation(tree: &mut SpTree, macro_first_edges: &mut [EdgeId]) {
    debug_assert_eq!(tree.macros.len(), macro_first_edges.len());

    for mid in 0..tree.macros.len() {
        let m = tree.macros[mid];
        if m.kind == SP_KIND_SERIES {
            let reverse_it = match m.left.cmp(&m.right) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => {
                    if m.children_count >= 2 {
                        let first_child = tree.children[m.children_offset as usize];
                        let last_child =
                            tree.children[(m.children_offset + m.children_count - 1) as usize];
                        let ef = child_first_edge_id(macro_first_edges, first_child);
                        let el = child_first_edge_id(macro_first_edges, last_child);
                        el < ef
                    } else {
                        false
                    }
                }
                std::cmp::Ordering::Less => false,
            };

            if reverse_it {
                let off = m.children_offset as usize;
                let cnt = m.children_count as usize;
                let mut a = 0;
                let mut b = cnt - 1;
                while a < b {
                    tree.children.swap(off + a, off + b);
                    a += 1;
                    b -= 1;
                }
                let mref = &mut tree.macros[mid];
                std::mem::swap(&mut mref.left, &mut mref.right);
            }
        }

        macro_first_edges[mid] = if m.children_count == 0 {
            EdgeId::INVALID
        } else {
            let first_child = tree.children[m.children_offset as usize];
            child_first_edge_id(macro_first_edges, first_child)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_child_radix_matches_the_previous_tuple_order() {
        let mut state = 0xd1b5_4a32_d192_ed03u64;
        let mut keys = Vec::new();
        for _ in 0..20_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            keys.push(MaterializedChildKey {
                kind: (state as u32) % 3,
                first_edge: (state >> 32) as u32,
                child: state.rotate_left(19) as u32,
            });
        }
        let mut expected: Vec<(u32, u32, u32)> = keys
            .iter()
            .map(|key| (key.kind, key.first_edge, key.child))
            .collect();
        expected.sort_unstable();

        let mut scratch = Vec::new();
        radix_sort_materialized_children(&mut keys, &mut scratch);

        let got: Vec<(u32, u32, u32)> = keys
            .iter()
            .map(|key| (key.kind, key.first_edge, key.child))
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn core_edge_radix_matches_lexicographic_order() {
        let mut edges = vec![
            CoreEdge {
                u: u32::MAX,
                v: 0,
                child: 7,
            },
            CoreEdge {
                u: 1,
                v: 0x0100,
                child: 0,
            },
            CoreEdge {
                u: 0,
                v: u32::MAX,
                child: u32::MAX,
            },
            CoreEdge {
                u: 1,
                v: 0,
                child: u32::MAX,
            },
            CoreEdge {
                u: 1,
                v: 0,
                child: 1,
            },
            CoreEdge {
                u: 1,
                v: 0,
                child: 0,
            },
            CoreEdge {
                u: 1,
                v: 0,
                child: 0,
            },
        ];
        let mut expected: Vec<(u32, u32, u32)> =
            edges.iter().map(|e| (e.u, e.v, e.child)).collect();
        expected.sort_unstable();

        radix_sort_core_edges(&mut edges);

        let got: Vec<(u32, u32, u32)> = edges.iter().map(|e| (e.u, e.v, e.child)).collect();
        assert_eq!(got, expected);
    }
}
