use crate::sp_compress::types::{CompressionInput, CompressionStats, SpTree};
use crate::{
    build_spqr_raw, build_spqr_raw_no_multi_edges, build_spqr_raw_no_self_loops,
    build_spqr_raw_no_multi_edges_timed, build_spqr_raw_no_self_loops_timed,
    build_spqr_raw_timed, Graph, NodeId, SpqrResult,
};
use std::time::Instant;

// The 32 bit triconnectivity code uses signed sort buckets (up to 3*n+4), signed degrees and u32 cursors,
// so ids that fit in u32 are not enough
#[inline]
fn core_requires_wide_kernel(nodes: usize, edges: usize) -> bool {
    nodes > (i32::MAX as usize - 4) / 3 || edges > i32::MAX as usize / 2
}

fn build_wide_core_checked<I: ExactSizeIterator<Item = (u32, u32)>>(
    n_nodes: u32,
    inv: &[NodeId],
    edges: I,
    no_non_loop_parallel: bool,
) -> Option<SpqrResult> {
    let edge_count = edges.len();
    let mapper = CoreNodeMapper::new(n_nodes as usize, inv);
    let mut graph = crate::wide::Graph::with_capacity(inv.len(), edge_count);
    graph.add_nodes_fast(inv.len());
    let mut has_self_loop = false;
    for (source, target) in edges {
        let source = mapper.lookup(inv, source) as u64;
        let target = mapper.lookup(inv, target) as u64;
        has_self_loop |= source == target;
        graph.add_edge(crate::wide::NodeId(source), crate::wide::NodeId(target));
    }
    drop(mapper);
    let observed = crate::sp_compress::ffi::observation_start();
    let wide = crate::wide::build_spqr_raw_core_releasing(
        &mut graph, no_non_loop_parallel, has_self_loop, true,
    );
    crate::sp_compress::ffi::observation_spqr_end(observed, true);
    drop(graph);
    // Only the kernel's internal indices are 64 bit,
    // so check every kept id and offset before making them 32 bit
    crate::sp_compress::ffi::narrow_wide_spqr_result(&wide, edge_count, inv.len())
}

pub(crate) enum CoreNodeMapper {
    Dense(Vec<u32>),
    Sparse(std::collections::HashMap<u32, u32>),
}

impl CoreNodeMapper {
    pub(crate) fn new(n_orig: usize, inv: &[NodeId]) -> Self {
        let dense_bytes = n_orig.saturating_mul(std::mem::size_of::<u32>());
        let sparse_est_bytes = inv.len().saturating_mul(16);
        if dense_bytes <= sparse_est_bytes.saturating_mul(2) {
            let mut remap = vec![u32::MAX; n_orig];
            for (idx, v) in inv.iter().enumerate() {
                let slot = remap
                    .get_mut(v.idx())
                    .expect("core node outside block-local node range");
                assert_eq!(*slot, u32::MAX, "duplicate node in core_nodes");
                *slot = idx as u32;
            }
            Self::Dense(remap)
        } else {
            let mut remap = std::collections::HashMap::with_capacity(inv.len());
            for (idx, v) in inv.iter().enumerate() {
                let previous = remap.insert(v.0, idx as u32);
                assert!(previous.is_none(), "duplicate node in core_nodes");
            }
            Self::Sparse(remap)
        }
    }

    #[inline]
    pub(crate) fn lookup(&self, _inv: &[NodeId], original: u32) -> u32 {
        match self {
            Self::Dense(remap) => {
                let mapped = *remap
                    .get(original as usize)
                    .expect("core edge endpoint outside block-local node range");
                assert_ne!(
                    mapped,
                    u32::MAX,
                    "core edge endpoint missing from core_nodes"
                );
                mapped
            }
            Self::Sparse(remap) => *remap
                .get(&original)
                .expect("core edge endpoint missing from core_nodes"),
        }
    }
}

pub struct CompressAndSpqrResult {
    pub macro_tree: SpTree,

    pub core_spqr: Option<SpqrResult>,

    pub core_node_remap: Vec<u32>,
    pub core_node_inv: Vec<NodeId>,
}

impl CompressAndSpqrResult {
    pub(crate) fn from_parts(
        macro_tree: SpTree,
        core_spqr: Option<SpqrResult>,
        core_node_remap: Vec<u32>,
        core_node_inv: Vec<NodeId>,
    ) -> Self {
        Self {
            macro_tree,
            core_spqr,
            core_node_remap,
            core_node_inv,
        }
    }

    pub fn stats(&self) -> &CompressionStats {
        &self.macro_tree.stats
    }
}

pub fn compress_and_build_spqr(input: &CompressionInput) -> CompressAndSpqrResult {
    compress_and_build_spqr_borrowed(input.n_nodes, &input.edges, &input.contractible)
}

pub fn compress_and_build_spqr_borrowed(
    n_nodes: u32,
    input_edges: &[crate::sp_compress::types::InputEdge],
    contractible: &[u8],
) -> CompressAndSpqrResult {
    let cr = crate::sp_compress::reduction::compress_borrowed(n_nodes, input_edges, contractible);
    let macro_tree = cr.tree;
    let (core_spqr, core_node_remap, core_node_inv) = build_core_spqr_parts(n_nodes, &macro_tree);

    CompressAndSpqrResult::from_parts(macro_tree, core_spqr, core_node_remap, core_node_inv)
}

#[inline]
pub(crate) fn build_core_spqr_parts(
    n_nodes: u32,
    macro_tree: &SpTree,
) -> (Option<SpqrResult>, Vec<u32>, Vec<NodeId>) {
    if macro_tree.stats.fully_sp_reducible != 0 || macro_tree.core_edges.is_empty() {
        // Record a real skip, not a missing timer
        crate::sp_compress::ffi::observation_spqr_end(
            crate::sp_compress::ffi::observation_start(), false);
        return (None, Vec::new(), Vec::new());
    }

    let n_orig = n_nodes as usize;
    let mut remap = vec![u32::MAX; n_orig];
    let mut inv: Vec<NodeId> = Vec::with_capacity(macro_tree.core_nodes.len());
    for v in &macro_tree.core_nodes {
        remap[v.idx()] = inv.len() as u32;
        inv.push(*v);
    }

    let n_core = inv.len();
    let m_core = macro_tree.core_edges.len();

    let mut graph = Graph::with_capacity(n_core, m_core);
    graph.add_nodes_fast(n_core);
    let mut has_self_loop = false;
    for ce in &macro_tree.core_edges {
        let u_remap = remap[ce.u as usize];
        let v_remap = remap[ce.v as usize];
        debug_assert!(u_remap != u32::MAX);
        debug_assert!(v_remap != u32::MAX);
        has_self_loop |= u_remap == v_remap;
        graph.add_edge(NodeId(u_remap), NodeId(v_remap));
    }

    let spqr = if core_edges_have_no_non_loop_parallel(macro_tree) {
        build_spqr_raw_no_multi_edges(&graph)
    } else if has_self_loop {
        build_spqr_raw(&graph)
    } else {
        build_spqr_raw_no_self_loops(&graph)
    };

    (Some(spqr), remap, inv)
}

#[inline]
pub(crate) fn build_core_spqr_parts_fast(
    n_nodes: u32,
    macro_tree: &SpTree,
) -> Option<(Option<SpqrResult>, Vec<u32>, Vec<NodeId>)> {
    if macro_tree.stats.fully_sp_reducible != 0 || macro_tree.core_edges.is_empty() {
        return Some((None, Vec::new(), Vec::new()));
    }

    if core_requires_wide_kernel(macro_tree.core_nodes.len(), macro_tree.core_edges.len()) {
        let core = build_wide_core_checked(n_nodes, &macro_tree.core_nodes,
            macro_tree.core_edges.iter().map(|edge| (edge.u, edge.v)),
            core_edges_have_no_non_loop_parallel(macro_tree))?;
        return Some((Some(core), Vec::new(), Vec::new()));
    }

    let debug = std::env::var_os("BF_DEBUG_CORE_SPQR_PARTS").is_some();
    let inv: &[NodeId] = &macro_tree.core_nodes;

    let t_mapper = Instant::now();
    let mapper = CoreNodeMapper::new(n_nodes as usize, inv);
    if debug {
        eprintln!(
            "[core-spqr-parts] phase=mapper ms={:.3} n_orig={} core_nodes={} core_edges={}",
            t_mapper.elapsed().as_secs_f64() * 1000.0,
            n_nodes,
            inv.len(),
            macro_tree.core_edges.len(),
        );
    }

    let n_core = inv.len();
    let m_core = macro_tree.core_edges.len();

    let t_graph = Instant::now();
    let mut graph = Graph::with_capacity(n_core, m_core);
    graph.add_nodes_fast(n_core);
    let mut has_self_loop = false;
    for ce in &macro_tree.core_edges {
        let u_remap = mapper.lookup(inv, ce.u);
        let v_remap = mapper.lookup(inv, ce.v);
        has_self_loop |= u_remap == v_remap;
        graph.add_edge(NodeId(u_remap), NodeId(v_remap));
    }
    drop(mapper);
    if debug {
        eprintln!(
            "[core-spqr-parts] phase=graph_build ms={:.3} nodes={} edges={} has_self_loop={}",
            t_graph.elapsed().as_secs_f64() * 1000.0,
            n_core,
            m_core,
            has_self_loop as u8,
        );
    }

    let t_parallel = Instant::now();
    let no_non_loop_parallel = core_edges_have_no_non_loop_parallel(macro_tree);
    if debug {
        eprintln!(
            "[core-spqr-parts] phase=parallel_check ms={:.3} no_non_loop_parallel={}",
            t_parallel.elapsed().as_secs_f64() * 1000.0,
            no_non_loop_parallel as u8,
        );
    }

    let t_spqr = Instant::now();
    let observed_spqr = crate::sp_compress::ffi::observation_start();
    let spqr = if debug {
        let (spqr, st) = if no_non_loop_parallel {
            build_spqr_raw_no_multi_edges_timed(&graph)
        } else if has_self_loop {
            build_spqr_raw_timed(&graph)
        } else {
            build_spqr_raw_no_self_loops_timed(&graph)
        };
        eprintln!(
            "[core-spqr-parts] phase=raw_spqr ms={:.3} self_loop_scan_us={} precheck_us={} split_multi_us={} work_graph_us={} triconn_us={} relabel_us={} combine_us={} merge_us={} assemble_us={} tree_total_us={} components={} tree_nodes={} skeleton_edges={}",
            t_spqr.elapsed().as_secs_f64() * 1000.0,
            st.t_self_loop_scan_us,
            st.t_precheck_us,
            st.t_split_multi_edges_us,
            st.t_work_graph_us,
            st.t_triconn_us,
            st.t_relabel_us,
            st.t_combine_us,
            st.t_merge_us,
            st.t_assemble_us,
            st.t_tree_total_us,
            st.c_triconn_components,
            st.c_tree_nodes,
            st.c_tree_skeleton_edges,
        );
        spqr
    } else if no_non_loop_parallel {
        build_spqr_raw_no_multi_edges(&graph)
    } else if has_self_loop {
        build_spqr_raw(&graph)
    } else {
        build_spqr_raw_no_self_loops(&graph)
    };

    crate::sp_compress::ffi::observation_spqr_end(observed_spqr, true);
    Some((Some(spqr), Vec::new(), Vec::new()))
}

/// Builds the core SPQR tree from the 32 bit SP tree, without widening ids to 64 bits.
pub(crate) fn build_core_spqr_parts_fast32(
    n_nodes: u32,
    macro_tree: &crate::sp_compress::types32::SpTree,
) -> Option<Option<SpqrResult>> {
    if macro_tree.stats.fully_sp_reducible != 0 || macro_tree.core_edges.is_empty() {
        return Some(None);
    }

    if core_requires_wide_kernel(macro_tree.core_nodes.len(), macro_tree.core_edges.len()) {
        let core = build_wide_core_checked(n_nodes, &macro_tree.core_nodes,
            macro_tree.core_edges.iter().map(|edge| (edge.u, edge.v)),
            core_edges_have_no_non_loop_parallel32(macro_tree))?;
        return Some(Some(core));
    }

    let inv: &[NodeId] = &macro_tree.core_nodes;
    let mapper = CoreNodeMapper::new(n_nodes as usize, inv);
    let mut graph = Graph::with_capacity(inv.len(), macro_tree.core_edges.len());
    graph.add_nodes_fast(inv.len());
    let mut has_self_loop = false;
    for edge in &macro_tree.core_edges {
        let source = mapper.lookup(inv, edge.u);
        let target = mapper.lookup(inv, edge.v);
        has_self_loop |= source == target;
        graph.add_edge(NodeId(source), NodeId(target));
    }
    drop(mapper);

    Some(Some(if core_edges_have_no_non_loop_parallel32(macro_tree) {
        build_spqr_raw_no_multi_edges(&graph)
    } else if has_self_loop {
        build_spqr_raw(&graph)
    } else {
        build_spqr_raw_no_self_loops(&graph)
    }))
}

pub(crate) fn core_edges_have_no_non_loop_parallel(macro_tree: &SpTree) -> bool {
    let mut prev: Option<(u32, u32)> = None;
    for ce in &macro_tree.core_edges {
        if ce.u == ce.v {
            continue;
        }
        let key = if ce.u <= ce.v {
            (ce.u, ce.v)
        } else {
            (ce.v, ce.u)
        };
        if let Some(prev_key) = prev {
            if key <= prev_key {
                return false;
            }
        }
        prev = Some(key);
    }
    true
}

fn core_edges_have_no_non_loop_parallel32(
    macro_tree: &crate::sp_compress::types32::SpTree,
) -> bool {
    let mut previous: Option<(u32, u32)> = None;
    for edge in &macro_tree.core_edges {
        if edge.u == edge.v {
            continue;
        }
        let key = if edge.u <= edge.v {
            (edge.u, edge.v)
        } else {
            (edge.v, edge.u)
        };
        if previous.is_some_and(|value| key <= value) {
            return false;
        }
        previous = Some(key);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sp_compress::types::InputEdge;
    use crate::EdgeId;

    #[test]
    fn wide_core_kernel_size_boundaries_without_large_allocations() {
        let phi_limit = (i32::MAX as usize - 4) / 3;
        assert_eq!(phi_limit, 715_827_881);
        assert!(!core_requires_wide_kernel(phi_limit, 0));
        assert!(core_requires_wide_kernel(phi_limit + 1, 0));
        let degree_limit = i32::MAX as usize / 2;
        assert!(!core_requires_wide_kernel(4, degree_limit));
        assert!(core_requires_wide_kernel(4, degree_limit + 1));
        assert!(core_requires_wide_kernel(4, 1usize << 31));
        assert!(core_requires_wide_kernel(u32::MAX as usize, u32::MAX as usize));
    }

    #[test]
    fn forced_wide_core_matches_retained_narrow_columns() {
        // force the fallback on small graphs of every kind
        for endpoints in [
            vec![(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)],
            vec![(0,1),(1,2),(2,3),(3,0)],
            vec![(0,1),(0,1),(0,1)],
            vec![(0,0),(0,1),(1,2),(2,0)],
            vec![(0,1),(1,2),(2,0),(0,3),(3,2),(0,2)],
        ] {
            let nodes = endpoints.iter().flat_map(|&(u,v)| [u,v]).max().unwrap()+1;
            let inv: Vec<_> = (0..nodes).map(|v| NodeId(2*v+1)).collect();
            let mapped: Vec<_> = endpoints.iter().map(|&(u,v)| (2*u+1,2*v+1)).collect();
            // Passing false forces the general 64 bit path on purpose
            let wide = build_wide_core_checked(2*nodes, &inv,
                mapped.iter().copied(), false).expect("checked wide core");
            let mut graph = Graph::with_capacity(nodes as usize, endpoints.len());
            graph.add_nodes_fast(nodes as usize);
            for &(u,v) in &endpoints { graph.add_edge(NodeId(u),NodeId(v)); }
            let narrow = build_spqr_raw(&graph);
            assert_eq!(wide.self_loops, narrow.self_loops);
            let (actual, expected) = (&wide.tree, &narrow.tree);
            assert_eq!(actual.root, expected.root);
            assert_eq!(actual.node_types, expected.node_types);
            assert_eq!(actual.node_parents, expected.node_parents);
            assert_eq!(actual.children_offsets, expected.children_offsets);
            assert_eq!(actual.children, expected.children);
            assert_eq!(actual.skeleton_offsets, expected.skeleton_offsets);
            let edges = |tree: &crate::SpqrTree| tree.skeleton_edges.iter().map(|edge|
                (edge.src, edge.dst, edge.real_edge, edge.virtual_id,
                 edge.twin_tree_node, edge.twin_edge_idx)).collect::<Vec<_>>();
            assert_eq!(edges(actual), edges(expected));
            assert_eq!(actual.node_mapping_offsets, expected.node_mapping_offsets);
            assert_eq!(actual.node_mapping, expected.node_mapping);
            assert_eq!(actual.skeleton_num_nodes, expected.skeleton_num_nodes);
            assert_eq!(actual.edge_to_tree_node, expected.edge_to_tree_node);
            assert_eq!(actual.min_real_per_node, expected.min_real_per_node);
        }
    }

    #[test]
    fn core_node_mapper_uses_block_local_dense_ids() {
        let inv = [NodeId(7), NodeId(2), NodeId(15)];
        let mapper = CoreNodeMapper::new(16, &inv);

        assert_eq!(mapper.lookup(&inv, 7), 0);
        assert_eq!(mapper.lookup(&inv, 2), 1);
        assert_eq!(mapper.lookup(&inv, 15), 2);
    }

    #[test]
    #[should_panic(expected = "core edge endpoint missing from core_nodes")]
    fn core_node_mapper_rejects_missing_endpoint() {
        let inv = [NodeId(1), NodeId(3)];
        let mapper = CoreNodeMapper::new(4, &inv);
        let _ = mapper.lookup(&inv, 2);
    }

    fn mk_input(n_nodes: u32, edges: &[(u32, u32)], contractible_set: &[u32]) -> CompressionInput {
        let mut input = CompressionInput {
            n_nodes,
            edges: Vec::with_capacity(edges.len()),
            contractible: vec![0u8; n_nodes as usize],
        };
        for &v in contractible_set {
            input.contractible[v as usize] = 1;
        }
        for (i, &(u, v)) in edges.iter().enumerate() {
            input.edges.push(InputEdge {
                u: NodeId(u),
                v: NodeId(v),
                original_edge_id: EdgeId(i as u32),
            });
        }
        input
    }

    #[test]
    fn theta_is_fully_reducible_so_no_spqr() {
        let input = mk_input(5, &[(0, 1), (1, 2), (2, 3), (0, 4), (4, 3)], &[1, 2, 4]);
        let r = compress_and_build_spqr(&input);
        assert_eq!(r.macro_tree.stats.fully_sp_reducible, 1);
        assert!(r.core_spqr.is_none());
    }

    #[test]
    fn k4_is_r_so_spqr_built() {
        let input = mk_input(
            4,
            &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
            &[0, 1, 2, 3],
        );
        let r = compress_and_build_spqr(&input);
        assert_eq!(r.macro_tree.stats.fully_sp_reducible, 0);
        assert!(r.core_spqr.is_some());

        let spqr = r.core_spqr.as_ref().unwrap();

        assert!(!spqr.tree.is_empty());
    }

    #[test]
    fn chain_is_fully_reducible() {
        let n = 100u32;
        let mut edges = Vec::new();
        for i in 0..=n {
            edges.push((i, i + 1));
        }
        let mut contr = Vec::new();
        for i in 1..=n {
            contr.push(i);
        }
        let input = mk_input(n + 2, &edges, &contr);
        let r = compress_and_build_spqr(&input);
        assert_eq!(r.macro_tree.stats.fully_sp_reducible, 1);
        assert!(r.core_spqr.is_none());
    }
}
