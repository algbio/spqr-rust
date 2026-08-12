use crate::sp_compress::adj::{AdjStore, INVALID_ADJ};
use crate::sp_compress::arena::{PNodeArena, INVALID_PNODE, PK_ATOMIC, PK_PARALLEL, PK_SERIES};
use crate::sp_compress::pmap::{make_pair_key, pair_first, pair_second, FlatPairMap, PairKey};
use crate::sp_compress::types::{
    child_as_edge, child_as_macro, child_is_edge, child_is_macro, make_child_edge,
    make_child_macro, ChildRef, CompressionInput, CompressionResult, CoreEdge, InputEdge, SpNode,
    SpNodeId, SpTree, SP_KIND_PARALLEL, SP_KIND_SERIES,
};
use crate::{EdgeId, NodeId};
use std::time::Instant;

#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct CompressionTimings {
    pub t_input_edges_us: u64,
    pub t_init_work_us: u64,
    pub t_init_dirty_us: u64,
    pub t_reduce_series_us: u64,
    pub t_reduce_parallel_us: u64,
    pub t_materialize_us: u64,
    pub t_cleanup_us: u64,
    pub t_canon_series_us: u64,
    pub t_sort_core_edges_us: u64,
    pub t_collect_core_nodes_us: u64,
    pub t_stats_shrink_us: u64,
}

const COMPACT_PAYLOAD_MAX: u32 = 0x7FFF_FFFF;

#[inline]
fn needs_wide_child_refs_for_max(edge_count: usize, max_original_edge_id: u32) -> bool {
    edge_count > COMPACT_PAYLOAD_MAX as usize || max_original_edge_id > COMPACT_PAYLOAD_MAX
}

#[inline]
fn max_original_edge_id(input_edges: &[InputEdge]) -> u32 {
    input_edges
        .iter()
        .map(|edge| edge.original_edge_id.0)
        .max()
        .unwrap_or(0)
}

fn widen_tree(tree: crate::sp_compress::types32::SpTree) -> SpTree {
    let widen_child = |child: crate::sp_compress::types32::ChildRef| {
        if crate::sp_compress::types32::child_is_macro(child) {
            make_child_macro(u64::from(crate::sp_compress::types32::child_as_macro(
                child,
            )))
        } else {
            make_child_edge(crate::sp_compress::types32::child_as_edge(child))
        }
    };

    SpTree {
        macros: tree
            .macros
            .into_iter()
            .map(|node| SpNode {
                kind: node.kind,
                _pad: node._pad,
                left: node.left,
                right: node.right,
                children_offset: node.children_offset as u64,
                children_count: node.children_count as u64,
            })
            .collect(),
        children: tree.children.into_iter().map(widen_child).collect(),
        core_edges: tree
            .core_edges
            .into_iter()
            .map(|edge| CoreEdge {
                u: edge.u,
                v: edge.v,
                child: widen_child(edge.child),
            })
            .collect(),
        core_nodes: tree.core_nodes,
        input_endpoints: tree.input_endpoints,
        stats: tree.stats,
    }
}

fn widen_result(result: crate::sp_compress::types32::CompressionResult) -> CompressionResult {
    CompressionResult {
        tree: widen_tree(result.tree),
        success: result.success,
        error_message: result.error_message,
    }
}

pub fn compress(input: &CompressionInput) -> CompressionResult {
    compress_borrowed_with_max_original_edge_id(
        input.n_nodes,
        &input.edges,
        &input.contractible,
        max_original_edge_id(&input.edges),
    )
}

pub fn compress_borrowed(
    n_nodes: u32,
    input_edges: &[InputEdge],
    contractible: &[u8],
) -> CompressionResult {
    compress_borrowed_with_max_original_edge_id(
        n_nodes,
        input_edges,
        contractible,
        max_original_edge_id(input_edges),
    )
}

pub(crate) fn compress_borrowed_with_max_original_edge_id(
    n_nodes: u32,
    input_edges: &[InputEdge],
    contractible: &[u8],
    max_original_edge_id: u32,
) -> CompressionResult {
    if needs_wide_child_refs_for_max(input_edges.len(), max_original_edge_id) {
        compress_borrowed_wide(n_nodes, input_edges, contractible)
    } else {
        widen_result(crate::sp_compress::reduction32::compress_borrowed(
            n_nodes,
            input_edges,
            contractible,
        ))
    }
}

pub(crate) fn compress_borrowed_timed(
    n_nodes: u32,
    input_edges: &[InputEdge],
    contractible: &[u8],
) -> (CompressionResult, CompressionTimings) {
    let mut timings = CompressionTimings::default();
    let result = compress_borrowed_impl(n_nodes, input_edges, contractible, Some(&mut timings));
    (result, timings)
}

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

#[inline(always)]
fn work_deactivate(w: &mut WorkEdge) {
    w.pnode = INVALID_PNODE;
}

fn compress_borrowed_wide(
    n_nodes: u32,
    input_edges: &[crate::sp_compress::types::InputEdge],
    contractible: &[u8],
) -> CompressionResult {
    compress_borrowed_impl(n_nodes, input_edges, contractible, None)
}

fn compress_borrowed_impl(
    n_nodes: u32,
    input_edges: &[crate::sp_compress::types::InputEdge],
    contractible: &[u8],
    mut timings: Option<&mut CompressionTimings>,
) -> CompressionResult {
    macro_rules! add_timing {
        ($field:ident, $start:expr) => {
            if let Some(t) = timings.as_mut() {
                t.$field += $start.elapsed().as_micros() as u64;
            }
        };
    }

    let mut tree = SpTree::default();
    tree.stats.input_nodes = n_nodes;
    tree.stats.input_edges = input_edges.len() as u32;

    let t_input_edges = Instant::now();
    tree.set_input_edges(input_edges);
    add_timing!(t_input_edges_us, t_input_edges);

    if contractible.len() < n_nodes as usize {
        return CompressionResult {
            tree,
            success: false,
            error_message: Some("contractible mask shorter than n_nodes"),
        };
    }

    let n_nodes_usize = n_nodes as usize;
    let t_init_work = Instant::now();

    let mut arena = PNodeArena::new();
    arena.reserve(input_edges.len() * 5 / 4 + 16);

    let mut adj = AdjStore::new();

    let mut pmap = FlatPairMap::new();
    pmap.init(input_edges.len() + 16);

    let pnode_start = arena.bulk_init_atomic(input_edges);

    let mut edges: Vec<WorkEdge> = Vec::with_capacity(input_edges.len() * 5 / 4 + 16);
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
    add_timing!(t_init_work_us, t_init_work);

    let t_init_dirty = Instant::now();
    let mut node_dirty: Vec<NodeId> = Vec::new();
    let mut node_in_dirty: Vec<u64> = vec![0; n_nodes_usize.div_ceil(64)];
    for v_idx in 0..n_nodes_usize {
        if contractible[v_idx] != 0 && adj.deg[v_idx] == 2 {
            let bit = 1u64 << (v_idx & 63);
            node_in_dirty[v_idx >> 6] |= bit;
            node_dirty.push(NodeId(v_idx as u32));
        }
    }

    let mut pair_dirty: Vec<PairKey> = Vec::new();
    if !pmap.buckets.is_empty() {
        for slot in pmap.slots.iter() {
            let v = slot.value;
            if FlatPairMap::is_indirect(v) {
                let bid = FlatPairMap::bucket_index(v) as usize;
                if pmap.buckets[bid].live_count() >= 2 {
                    pair_dirty.push(slot.key);
                }
            }
        }
    }
    add_timing!(t_init_dirty_us, t_init_dirty);

    let mut series_reductions: u32 = 0;
    let mut parallel_reductions: u32 = 0;

    let mut bucket_edges_buf: Vec<u32> = Vec::with_capacity(64);
    let mut kid_pnodes_buf: Vec<u32> = Vec::with_capacity(64);
    let mut flat_pnodes_buf: Vec<u32> = Vec::with_capacity(64);

    while !node_dirty.is_empty() || !pair_dirty.is_empty() {
        let t_reduce_series = Instant::now();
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
                n_nodes_usize,
            );
            series_reductions += 1;
        }
        add_timing!(t_reduce_series_us, t_reduce_series);

        let t_reduce_parallel = Instant::now();
        while let Some(k) = pair_dirty.pop() {
            let bid = match bucket_compact(&mut pmap, &mut edges, k) {
                Some(b) => b,
                None => continue,
            };
            if pmap.buckets[bid as usize].live_count() < 2 {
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

            let merged =
                arena.make_parallel_with_scratch(a, c, &kid_pnodes_buf, &mut flat_pnodes_buf);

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
                n_nodes_usize,
            );
            parallel_reductions += 1;
        }
        add_timing!(t_reduce_parallel_us, t_reduce_parallel);
    }

    let t_materialize = Instant::now();
    let mut node_used: Vec<u64> = vec![0u64; n_nodes_usize.div_ceil(64)];

    tree.children.reserve(input_edges.len());

    let mut mat_stack: Vec<(u32, u8)> = Vec::with_capacity(64);
    let mut mat_resolved: Vec<ChildRef> = Vec::with_capacity(64);
    let mut mat_sort_keys: Vec<(u32, u32, ChildRef)> = Vec::with_capacity(64);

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
    add_timing!(t_materialize_us, t_materialize);

    let t_cleanup = Instant::now();
    arena.drop_storage();
    let _ = std::mem::take(&mut edges);
    adj.drop_storage();
    pmap.drop_storage();
    let _ = std::mem::take(&mut node_dirty);
    let _ = std::mem::take(&mut node_in_dirty);
    let _ = std::mem::take(&mut pair_dirty);
    add_timing!(t_cleanup_us, t_cleanup);

    let t_canon_series = Instant::now();
    canonize_series_orientation(&mut tree);
    add_timing!(t_canon_series_us, t_canon_series);

    let t_sort_core_edges = Instant::now();
    tree.core_edges.sort_unstable_by(|a, b| {
        a.u.cmp(&b.u)
            .then(a.v.cmp(&b.v))
            .then(a.child.cmp(&b.child))
    });
    add_timing!(t_sort_core_edges_us, t_sort_core_edges);

    let t_collect_core_nodes = Instant::now();
    for v_idx in 0..n_nodes_usize {
        if (node_used[v_idx >> 6] & (1u64 << (v_idx & 63))) != 0 {
            tree.core_nodes.push(NodeId(v_idx as u32));
        }
    }
    add_timing!(t_collect_core_nodes_us, t_collect_core_nodes);

    let t_stats_shrink = Instant::now();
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

    add_timing!(t_stats_shrink_us, t_stats_shrink);

    CompressionResult {
        tree,
        success: true,
        error_message: None,
    }
}

#[inline(always)]
fn apply_on_seen(
    result: crate::sp_compress::pmap::OnSeenResult,
    edge_idx: u32,
    edges: &mut [WorkEdge],
) {
    use crate::sp_compress::pmap::OnSeenResult;
    match result {
        OnSeenResult::SingleStored => {}
        OnSeenResult::InsertedFirst { bucket_next, .. } => {
            edges[edge_idx as usize].bucket_next = bucket_next;
        }
        OnSeenResult::PromotedAndInserted {
            promoted_edge,
            bucket_next,
            ..
        } => {
            edges[promoted_edge as usize].bucket_next = u32::MAX;

            edges[edge_idx as usize].bucket_next = bucket_next;
        }
    }
}

#[inline]
fn enqueue_dirty_if_degree_two(
    w: NodeId,
    adj: &AdjStore,
    node_dirty: &mut Vec<NodeId>,
    node_in_dirty: &mut [u64],
    contractible: &[u8],
    n_nodes: usize,
) {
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
        if matches!(
            r,
            crate::sp_compress::pmap::OnSeenResult::InsertedFirst { .. }
                | crate::sp_compress::pmap::OnSeenResult::PromotedAndInserted { .. }
        ) {
            pair_dirty.push(k);
        }
        apply_on_seen(r, idx, edges);
    }

    enqueue_dirty_if_degree_two(u, adj, node_dirty, node_in_dirty, contractible, n_nodes);
    if u != v {
        enqueue_dirty_if_degree_two(v, adj, node_dirty, node_in_dirty, contractible, n_nodes);
    }

    idx
}

#[inline]
fn bucket_compact(pmap: &mut FlatPairMap, edges: &mut [WorkEdge], k: PairKey) -> Option<u32> {
    let bid = pmap.find_bucket(k)?;
    pmap.mark_bucket_clean(bid);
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
    pmap.buckets[bid_us].set_live_count(kept);
    if kept == 0 {
        pmap.erase_pair(k);
        return None;
    }
    Some(bid)
}

fn materialize(
    root_pnode: u32,
    arena: &mut PNodeArena,
    tree: &mut SpTree,
    mat_stack: &mut Vec<(u32, u8)>,
    mat_resolved: &mut Vec<ChildRef>,
    mat_sort_keys: &mut Vec<(u32, u32, ChildRef)>,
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
                let mm: SpNodeId = cn.edge_id.0 as SpNodeId;
                mat_resolved.push(make_child_macro(mm));
            }
            previous = c;
            c = next;
        }

        if kind == PK_PARALLEL && mat_resolved.len() > 1 {
            let macros_snapshot: &[SpNode] = &tree.macros;
            let children_snapshot: &[ChildRef] = &tree.children;
            let first_edge_of = |r: ChildRef| -> u32 {
                if child_is_edge(r) {
                    return child_as_edge(r).0;
                }
                let mut cur = r;
                while child_is_macro(cur) {
                    let m = &macros_snapshot[child_as_macro(cur) as usize];
                    if m.children_count == 0 {
                        return EdgeId::INVALID.0;
                    }
                    cur = children_snapshot[m.children_offset as usize];
                }
                if child_is_edge(cur) {
                    child_as_edge(cur).0
                } else {
                    EdgeId::INVALID.0
                }
            };

            mat_sort_keys.clear();
            mat_sort_keys.reserve(mat_resolved.len());
            for &r in mat_resolved.iter() {
                let kind_key = if child_is_edge(r) {
                    0
                } else {
                    macros_snapshot[child_as_macro(r) as usize].kind as u32
                };
                mat_sort_keys.push((kind_key, first_edge_of(r), r));
            }
            mat_sort_keys.sort_unstable();
            mat_resolved.clear();
            mat_resolved.extend(mat_sort_keys.iter().map(|&(_, _, r)| r));
        }

        let children_offset = tree.children.len() as u64;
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
            children_count: mat_resolved.len() as u64,
        };

        let new_mid = tree.macros.len() as SpNodeId;
        tree.macros.push(m);

        arena.pool[p as usize].edge_id = EdgeId(new_mid as u32);

        mat_stack.pop();
    }

    let root = &arena.pool[root_pnode as usize];
    if root.kind == PK_ATOMIC {
        return make_child_edge(root.edge_id);
    }
    make_child_macro(root.edge_id.0 as SpNodeId)
}

fn canonize_series_orientation(tree: &mut SpTree) {
    fn child_first_edge_id(tree: &SpTree, c: ChildRef) -> EdgeId {
        if child_is_edge(c) {
            return child_as_edge(c);
        }
        let mut cur_macro = child_as_macro(c);
        loop {
            let m = tree.macros[cur_macro as usize];
            if m.children_count == 0 {
                return EdgeId::INVALID;
            }
            let first = tree.children[m.children_offset as usize];
            if child_is_edge(first) {
                return child_as_edge(first);
            }
            cur_macro = child_as_macro(first);
        }
    }

    for mid in 0..tree.macros.len() {
        let m = tree.macros[mid];
        if m.kind != SP_KIND_SERIES {
            continue;
        }

        let reverse_it = match m.left.cmp(&m.right) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Equal => {
                if m.children_count >= 2 {
                    let first_child = tree.children[m.children_offset as usize];
                    let last_child =
                        tree.children[(m.children_offset + m.children_count - 1) as usize];
                    let ef = child_first_edge_id(tree, first_child);
                    let el = child_first_edge_id(tree, last_child);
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
}

#[cfg(test)]
mod dispatch_tests {
    use super::*;

    fn edge(id: u32) -> InputEdge {
        InputEdge {
            u: NodeId(0),
            v: NodeId(1),
            original_edge_id: EdgeId(id),
        }
    }

    #[test]
    fn dispatch_switches_at_tag_payload_limit() {
        let compact = [edge(COMPACT_PAYLOAD_MAX)];
        let wide = [edge(COMPACT_PAYLOAD_MAX + 1)];
        assert!(!needs_wide_child_refs_for_max(
            compact.len(),
            max_original_edge_id(&compact)
        ));
        assert!(needs_wide_child_refs_for_max(
            wide.len(),
            max_original_edge_id(&wide)
        ));
    }

    #[test]
    fn wide_path_preserves_edge_id_at_two_to_31() {
        let edge_id = EdgeId(COMPACT_PAYLOAD_MAX + 1);
        let edges = [edge(edge_id.0)];
        let result = compress_borrowed(2, &edges, &[1, 1]);
        assert!(result.success);
        assert_eq!(result.tree.core_edges.len(), 1);

        let child = result.tree.core_edges[0].child;
        assert!(crate::sp_compress::types::child_is_edge(child));
        assert_eq!(crate::sp_compress::types::child_as_edge(child), edge_id);
    }
}
