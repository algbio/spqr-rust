//! Smaller core tree for a query that reads it once. Rows take 16 bytes instead of 48.
//! Small cores, or ones too big for 40 bit fields, keep the normal 48 byte rows.
#![allow(unsafe_code)]

use super::*;

/// One core skeleton row, with only the fields the plan reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QueryCoreEdge {
    pub(crate) src: NodeId,
    pub(crate) dst: NodeId,
    pub(crate) real_edge: EdgeId,
    pub(crate) twin_tree_node: TreeNodeId,
}

impl QueryCoreEdge {
    #[inline(always)]
    pub(crate) fn from_skeleton(edge: &SkeletonEdge) -> Self {
        Self {
            src: edge.src,
            dst: edge.dst,
            real_edge: edge.real_edge,
            twin_tree_node: edge.twin_tree_node,
        }
    }
}

/// A record that may replace one used 16 byte row in place.
/// # Safety
/// Must be `#[repr(C)]`, hold only integers, be 16 bytes and be aligned to 8.
pub(crate) unsafe trait QueryCoreRecord: Copy {}

const ROW_BYTES: usize = std::mem::size_of::<PackedPayloadSkeletonEdge>();
const ROW_ALIGN: usize = std::mem::align_of::<PackedPayloadSkeletonEdge>();
const _: () = assert!(ROW_BYTES == 16 && ROW_ALIGN == 8);

/// Packed skeleton rows of one core, plus the two twin tree columns.
pub(crate) struct PackedQueryCoreSkeletons {
    rows: Vec<PackedPayloadSkeletonEdge>,
    first_virtual: u64,
    first_tree: PackedU40Column,
    second_tree: PackedU40Column,
    // rows below this cursor hold caller records and are never decoded
    consumed: usize,
}

impl PackedQueryCoreSkeletons {
    #[inline(always)]
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    #[inline(always)]
    pub(crate) fn consumed(&self) -> usize {
        self.consumed
    }

    pub(crate) fn heap_bytes(&self) -> u64 {
        let column = |c: &PackedU40Column| {
            c.low.capacity() * std::mem::size_of::<u32>() + c.high.capacity()
        };
        (self.rows.capacity() * ROW_BYTES + column(&self.first_tree) + column(&self.second_tree))
            as u64
    }

    #[inline(always)]
    fn twin_tree(column: &PackedU40Column, pair: usize) -> Option<TreeNodeId> {
        let low = *column.low.get(pair)?;
        let high = *column.high.get(pair)?;
        Some(TreeNodeId(PackedU40Column::decode(
            u64::from(low) | (u64::from(high) << 32),
        )))
    }

    /// Decodes an unused row, and returns None for a used, out of range or bad row instead of panicking.
    #[inline]
    pub(crate) fn edge(&self, index: usize) -> Option<QueryCoreEdge> {
        if index < self.consumed {
            return None;
        }
        let row = *self.rows.get(index)?;
        let (real_edge, twin_tree_node) = match row.kind() {
            SKELETON_EDGE_REAL => (EdgeId(row.identity()), TreeNodeId::INVALID),
            SKELETON_EDGE_EMPTY => (EdgeId::INVALID, TreeNodeId::INVALID),
            kind @ (SKELETON_EDGE_FIRST | SKELETON_EDGE_SECOND) => {
                let pair = usize::try_from(row.identity().checked_sub(self.first_virtual)?).ok()?;
                let other = if kind == SKELETON_EDGE_FIRST {
                    &self.second_tree
                } else {
                    &self.first_tree
                };
                (EdgeId::INVALID, Self::twin_tree(other, pair)?)
            }
            // a built tree pairs or clears every pending virtual row
            _ => return None,
        };
        Some(QueryCoreEdge {
            src: row.src(),
            dst: row.dst(),
            real_edge,
            twin_tree_node,
        })
    }

    /// Replaces row `index`, which must be the next unused row, with a caller record.
    /// Rows go in order, so a replaced row is never decoded again.
    #[inline]
    pub(crate) fn consume_next<T: QueryCoreRecord>(&mut self, index: usize, record: T) -> Option<()> {
        const {
            assert!(std::mem::size_of::<T>() == ROW_BYTES && std::mem::align_of::<T>() == ROW_ALIGN);
        }
        if index != self.consumed || index >= self.rows.len() {
            return None;
        }
        // Safe because index is in bounds, and T has the row size and alignment and only integers
        unsafe {
            self.rows.as_mut_ptr().add(index).cast::<T>().write(record);
        }
        self.consumed = index + 1;
        Some(())
    }

    /// Reads the fully used buffer as caller records, with no copy, and frees both twin columns.
    pub(crate) fn into_records<T: QueryCoreRecord>(self) -> Option<Vec<T>> {
        const {
            assert!(std::mem::size_of::<T>() == ROW_BYTES && std::mem::align_of::<T>() == ROW_ALIGN);
        }
        if self.consumed != self.rows.len() {
            return None;
        }
        let Self { rows, first_tree, second_tree, .. } = self;
        drop((first_tree, second_tree));
        let mut rows = std::mem::ManuallyDrop::new(rows);
        let (pointer, len, capacity) = (rows.as_mut_ptr(), rows.len(), rows.capacity());
        // Safe because it is the same buffer, with the same alignment and byte size,
        // and every element below len was written as a T
        Some(unsafe { Vec::from_raw_parts(pointer.cast::<T>(), len, capacity) })
    }

    /// Turns one row into an unpaired virtual row (tests only).
    #[cfg(test)]
    pub(crate) fn clear_row_for_test(&mut self, index: usize) {
        self.rows[index].clear();
    }

    #[cfg(test)]
    pub(crate) fn from_test_rows(
        edges: &[SkeletonEdge],
        first_virtual: u64,
        first_tree: &[u64],
        second_tree: &[u64],
        pair_kinds: &[u8],
    ) -> Self {
        let mut rows: Vec<_> = edges.iter().map(|&e| PackedPayloadSkeletonEdge::new(e)).collect();
        for (row, &kind) in rows.iter_mut().zip(pair_kinds) {
            if kind != SKELETON_EDGE_REAL {
                row.set_kind(kind);
            }
        }
        let column = |values: &[u64]| {
            let mut c = PackedU40Column::with_capacity(values.len());
            for &v in values {
                c.push_value(v);
            }
            c
        };
        Self {
            rows,
            first_virtual,
            first_tree: column(first_tree),
            second_tree: column(second_tree),
            consumed: 0,
        }
    }
}

/// Holds one packed SPQR core. Skeleton rows are read only through `skeletons`.
pub(crate) struct PackedQueryCore {
    pub(crate) tree: SpqrTree,
    pub(crate) skeletons: PackedQueryCoreSkeletons,
}

pub(crate) struct PackedQueryCoreResult {
    pub(crate) core: PackedQueryCore,
    pub(crate) self_loops: Vec<EdgeId>,
}

pub(crate) enum QueryCoreResult {
    /// The usual core result, same as `build_spqr_raw_core_releasing`.
    Plain(SpqrResult),
    Packed(PackedQueryCoreResult),
}

enum QueryCoreTree {
    Plain(SpqrTree),
    Packed(PackedQueryCore),
}

impl AssembledSpqrTree<PackedSkeletonEdges, Vec<NodeId>> {
    fn into_query_core(self) -> PackedQueryCore {
        // the plan only reads twin tree nodes, so free both twin edge index columns here
        let PackedVirtualPairs {
            first_virtual,
            first_tree,
            second_tree,
            ..
        } = self.payload_pairs.unwrap_or_else(PackedVirtualPairs::empty);
        PackedQueryCore {
            tree: SpqrTree {
                root: self.root,
                node_types: self.node_types,
                node_parents: self.node_parents,
                children_offsets: self.children_offsets,
                children: self.children,
                skeleton_offsets: self.skeleton_offsets,
                skeleton_edges: Vec::new(),
                node_mapping_offsets: self.node_mapping_offsets,
                node_mapping: self.node_mapping,
                skeleton_num_nodes: self.skeleton_num_nodes,
                edge_to_tree_node: self.edge_to_tree_node,
                min_real_per_node: self.min_real_per_node,
            },
            skeletons: PackedQueryCoreSkeletons {
                rows: self.skeleton_edges.edges,
                first_virtual,
                first_tree,
                second_tree,
                consumed: 0,
            },
        }
    }

    /// Full 48 byte decode, including virtual ids and twin indices, for tests.
    #[cfg(test)]
    fn into_full_tree_for_test(self) -> SpqrTree {
        let pairs = self.payload_pairs.unwrap_or_else(PackedVirtualPairs::empty);
        let skeleton_edges = (0..self.skeleton_edges.len())
            .map(|index| self.skeleton_edges.edge(index, Some(&pairs)))
            .collect();
        SpqrTree {
            root: self.root,
            node_types: self.node_types,
            node_parents: self.node_parents,
            children_offsets: self.children_offsets,
            children: self.children,
            skeleton_offsets: self.skeleton_offsets,
            skeleton_edges,
            node_mapping_offsets: self.node_mapping_offsets,
            node_mapping: self.node_mapping,
            skeleton_num_nodes: self.skeleton_num_nodes,
            edge_to_tree_node: self.edge_to_tree_node,
            min_real_per_node: self.min_real_per_node,
        }
    }
}

/// True when the core fits the packed row limits and passes the usual size check.
/// `force` skips only the size check, never a width limit (tests).
fn query_core_packing_admitted(
    node_count: usize,
    edge_count: usize,
    components: usize,
    skeleton_edges: usize,
    next_virtual: u64,
    force: bool,
) -> bool {
    const PACKED_LIMIT: usize = U40_MAX as usize - 1;
    let fits = node_count < PACKED_LIMIT
        && edge_count < PACKED_LIMIT
        && components < PACKED_LIMIT
        && skeleton_edges < PACKED_LIMIT
        && next_virtual < U40_MAX;
    fits && (force
        || (skeleton_edges >= PAYLOAD_SKELETON_PACK_MIN
            && compact_payload_saves_enough(edge_count, skeleton_edges, next_virtual)))
}

const QUERY_CORE_REPORT_ROWS: usize = 1 << 26;

/// Builds core trees for queries. Cores that do not fit the packed form get the usual tree.
struct QueryCoreAssembly<const FORCE_PACKED: bool>;

impl<const FORCE_PACKED: bool> TreeAssembly for QueryCoreAssembly<FORCE_PACKED> {
    type Tree = QueryCoreTree;

    fn from_tree(tree: SpqrTree) -> Self::Tree {
        QueryCoreTree::Plain(tree)
    }

    fn release_input_graph<G: GraphAccess>(graph: &mut G) {
        GeneralTreeAssembly::<true>::release_input_graph(graph);
    }

    fn release_input_edges<G: GraphAccess>(graph: &mut G) {
        GeneralTreeAssembly::<true>::release_input_edges(graph);
    }

    fn assemble<CE: ComponentEdges>(
        node_count: usize,
        edge_count: usize,
        components: Vec<SplitComponent<CE>>,
        component_types: Vec<SpqrNodeType>,
        next_virtual: u64,
        track_edge_mapping: bool,
    ) -> Self::Tree {
        let counts = components.iter().enumerate().try_fold(
            (0usize, None), |(total, last), (index, component)| {
                let rows = component.edges.len();
                total.checked_add(rows).map(|sum| (
                    sum, if rows > INLINE_SKELETON_EDGES { Some(index) } else { last },
                ))
            },
        );
        let skeleton_edges = counts.map(|(rows, _)| rows);
        let last_dense = counts.and_then(|(_, last)| last);
        let admitted = skeleton_edges.is_some_and(|rows| {
            !track_edge_mapping
                && query_core_packing_admitted(
                    node_count,
                    edge_count,
                    components.len(),
                    rows,
                    next_virtual,
                    FORCE_PACKED,
                )
        });
        // Log one line per giant core, with the numbers that show how much packing saves
        if let Some(rows) = skeleton_edges.filter(|&rows| rows >= QUERY_CORE_REPORT_ROWS) {
            eprintln!(
                "[wide-query-core64] nodes={node_count} edges={edge_count} tree_nodes={} \
                 skeleton_rows={rows} virtual_ids={} packed={}",
                components.len(),
                next_virtual.saturating_sub(edge_count as u64),
                u8::from(admitted),
            );
        }
        match skeleton_edges {
            Some(skeleton_edges) if admitted => {
                QueryCoreTree::Packed(
                    assemble_counted_spqr_tree_impl::<
                        PackedU40Column,
                        PackedSkeletonEdges,
                        Vec<NodeId>,
                        false,
                        false,
                        CE,
                    >(
                        node_count,
                        edge_count,
                        components,
                        component_types,
                        next_virtual,
                        skeleton_edges,
                        last_dense,
                    )
                    .into_query_core(),
                )
            }
            // Build the plain tree, without counting rows again
            Some(skeleton_edges) => QueryCoreTree::Plain(assemble_counted_spqr_tree(
                node_count,
                edge_count,
                components,
                component_types,
                next_virtual,
                track_edge_mapping,
                skeleton_edges,
            )),
            None => QueryCoreTree::Plain(assemble_spqr_tree(
                node_count,
                edge_count,
                components,
                component_types,
                next_virtual,
                track_edge_mapping,
            )),
        }
    }

    fn counts(tree: &Self::Tree) -> (usize, usize, usize, usize) {
        match tree {
            QueryCoreTree::Plain(tree) => GeneralTreeAssembly::<true>::counts(tree),
            QueryCoreTree::Packed(core) => {
                let rows = &core.skeletons.rows;
                let virtual_rows = rows
                    .iter()
                    .filter(|row| {
                        matches!(row.kind(), SKELETON_EDGE_FIRST | SKELETON_EDGE_SECOND)
                    })
                    .count();
                (core.tree.len(), core.tree.children.len(), rows.len(), virtual_rows)
            }
        }
    }
}

/// Builds the core SPQR result for a query that frees its input, maybe with packed rows.
/// Edge ids and order are kept. No inverse edge lookup is built.
pub(crate) fn build_spqr_query_core_releasing(
    graph: &mut Graph,
    no_non_loop_parallel: bool,
    has_self_loop: bool,
    force_packed: bool,
) -> QueryCoreResult {
    let mut self_loops = Vec::new();
    let mut flags = Vec::new();
    if has_self_loop {
        flags.resize(graph.num_edges(), false);
        for (index, flag) in flags.iter_mut().enumerate() {
            let edge = graph.edge(EdgeId(index as u64));
            if edge.src == edge.dst {
                *flag = true;
                self_loops.push(EdgeId(index as u64));
            }
        }
    }
    let loop_flags = if has_self_loop {
        SelfLoopFlags::from_slice(&flags)
    } else {
        SelfLoopFlags::none()
    };
    let multi_edges = if no_non_loop_parallel {
        MultiEdgeMode::KnownSimple
    } else {
        MultiEdgeMode::General
    };
    let mut view = GraphMut::<true>(graph);
    let tree = if force_packed {
        build_spqr_tree_filtered_view::<_, QueryCoreAssembly<true>>(
            &mut view, loop_flags, None, multi_edges, false,
        )
    } else {
        build_spqr_tree_filtered_view::<_, QueryCoreAssembly<false>>(
            &mut view, loop_flags, None, multi_edges, false,
        )
    };
    match tree {
        QueryCoreTree::Plain(tree) => QueryCoreResult::Plain(SpqrResult { tree, self_loops }),
        QueryCoreTree::Packed(core) => {
            QueryCoreResult::Packed(PackedQueryCoreResult { core, self_loops })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Record {
        a: u64,
        b: u64,
    }
    unsafe impl QueryCoreRecord for Record {}

    fn plain_core(graph: &Graph) -> SpqrResult {
        let (simple, loops) = core_flags(graph);
        let mut owned = graph.clone();
        build_spqr_raw_core_releasing(&mut owned, simple, loops, false)
    }

    fn core_flags(graph: &Graph) -> (bool, bool) {
        let mut keys = Vec::new();
        let mut loops = false;
        for index in 0..graph.num_edges() {
            let e = graph.edge(EdgeId(index as u64));
            if e.src == e.dst {
                loops = true;
            } else {
                keys.push((e.src.0.min(e.dst.0), e.src.0.max(e.dst.0)));
            }
        }
        let count = keys.len();
        keys.sort_unstable();
        keys.dedup();
        // test both multi edge modes the way the FFI picks them
        (keys.len() == count, loops)
    }

    fn query_core(graph: &Graph, force: bool) -> QueryCoreResult {
        let (simple, loops) = core_flags(graph);
        let mut owned = graph.clone();
        build_spqr_query_core_releasing(&mut owned, simple, loops, force)
    }

    /// Checks that every column and row field the plan reads matches the plain result.
    fn assert_raw_parity(graph: &Graph) -> bool {
        let plain = plain_core(graph);
        match query_core(graph, true) {
            QueryCoreResult::Plain(result) => {
                // fast paths (empty, single edge, parallel, simple cycle)
                assert!(result.tree == plain.tree);
                assert_eq!(result.self_loops, plain.self_loops);
                false
            }
            QueryCoreResult::Packed(PackedQueryCoreResult { core, self_loops }) => {
                assert_eq!(self_loops, plain.self_loops);
                let (t, p) = (&core.tree, &plain.tree);
                assert_eq!(t.root, p.root);
                assert_eq!(t.node_types, p.node_types);
                assert_eq!(t.node_parents, p.node_parents);
                assert_eq!(t.children_offsets, p.children_offsets);
                assert_eq!(t.children, p.children);
                assert_eq!(t.skeleton_offsets, p.skeleton_offsets);
                assert_eq!(t.node_mapping_offsets, p.node_mapping_offsets);
                assert_eq!(t.node_mapping, p.node_mapping);
                assert_eq!(t.skeleton_num_nodes, p.skeleton_num_nodes);
                assert!(t.skeleton_edges.is_empty() && t.edge_to_tree_node.is_empty());
                assert!(t.min_real_per_node.is_empty() && p.edge_to_tree_node.is_empty());
                assert_eq!(core.skeletons.len(), p.skeleton_edges.len());
                for (index, edge) in p.skeleton_edges.iter().enumerate() {
                    assert_eq!(core.skeletons.edge(index), Some(QueryCoreEdge::from_skeleton(edge)));
                }
                assert_eq!(core.skeletons.edge(p.skeleton_edges.len()), None);
                true
            }
        }
    }

    fn random_graphs() -> Vec<Graph> {
        let mut graphs = Vec::new();
        let mut state = 0x51f1_5eed_c0de_2026u64;
        let mut next = |bound: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % bound
        };
        for nodes in 3u64..40 {
            for variant in 0..6u64 {
                let mut src = Vec::new();
                let mut dst = Vec::new();
                // a Hamiltonian cycle keeps every graph biconnected
                for v in 0..nodes {
                    src.push(v);
                    dst.push((v + 1) % nodes);
                }
                for _ in 0..(variant * nodes / 2) {
                    let (a, b) = (next(nodes), next(nodes));
                    if a != b || variant % 3 == 2 {
                        src.push(a);
                        dst.push(b);
                    }
                }
                if variant % 2 == 1 {
                    // parallel bundles and repeated chords
                    let (a, b) = (next(nodes), (next(nodes - 1) + 1 + nodes) % nodes);
                    for _ in 0..3 {
                        src.push(a);
                        dst.push(b);
                    }
                }
                if variant == 5 {
                    src.reverse();
                    dst.reverse();
                }
                graphs.push(Graph::from_edge_arrays(nodes as usize, &src, &dst));
            }
        }
        graphs
    }

    fn fixtures() -> Vec<Graph> {
        let mut graphs = Vec::new();
        // wheel rims (R), split spokes (S), doubled rims (P), loops
        for rim in [3u64, 4, 7, 19, 64] {
            for variant in 0..4 {
                let (mut src, mut dst) = (Vec::new(), Vec::new());
                for v in 0..rim {
                    src.extend([1 + v, 0, 1 + rim + v]);
                    dst.extend([1 + (v + 1) % rim, 1 + rim + v, 1 + v]);
                    if variant & 1 != 0 {
                        src.push(1 + v);
                        dst.push(1 + (v + 1) % rim);
                    }
                }
                if variant & 2 != 0 {
                    src.extend([0, 1 + rim]);
                    dst.extend([0, 1 + rim]);
                }
                graphs.push(Graph::from_edge_arrays((2 * rim + 1) as usize, &src, &dst));
            }
        }
        // two branch theta graphs and long cycles with chords
        for len in [3u64, 5, 9] {
            let (mut src, mut dst) = (vec![0, 0], vec![1, 1]);
            let mut previous = 0;
            for v in 0..len {
                src.push(previous);
                dst.push(2 + v);
                previous = 2 + v;
            }
            src.push(previous);
            dst.push(1);
            graphs.push(Graph::from_edge_arrays((len + 2) as usize, &src, &dst));
        }
        graphs
    }

    #[test]
    fn packed_query_core_raw_rows_match_the_general_raw_core() {
        let mut packed = 0;
        let mut kinds = [0usize; 3];
        for graph in fixtures().iter().chain(random_graphs().iter()) {
            if assert_raw_parity(graph) {
                packed += 1;
                let plain = plain_core(graph);
                for &kind in &plain.tree.node_types {
                    kinds[kind as usize] += 1;
                }
            }
        }
        assert!(packed > 150, "packed={packed}");
        assert!(kinds.iter().all(|&count| count > 50), "S/P/R={kinds:?}");
    }

    /// Runs the real pipeline and builds the same final components both ways.
    struct FullDecodeAssembly;

    impl TreeAssembly for FullDecodeAssembly {
        type Tree = Option<(SpqrTree, SpqrTree)>;

        fn from_tree(_tree: SpqrTree) -> Self::Tree {
            None
        }

        fn release_input_graph<G: GraphAccess>(graph: &mut G) {
            GeneralTreeAssembly::<true>::release_input_graph(graph);
        }

        fn release_input_edges<G: GraphAccess>(graph: &mut G) {
            GeneralTreeAssembly::<true>::release_input_edges(graph);
        }

        fn assemble<CE: ComponentEdges>(
            node_count: usize,
            edge_count: usize,
            components: Vec<SplitComponent<CE>>,
            component_types: Vec<SpqrNodeType>,
            next_virtual: u64,
            _track_edge_mapping: bool,
        ) -> Self::Tree {
            let rows = components.iter().map(|c| c.edges.len()).sum();
            let plain = assemble_spqr_tree(
                node_count,
                edge_count,
                components.clone(),
                component_types.clone(),
                next_virtual,
                false,
            );
            let last_dense = components.iter().rposition(|c| c.edges.len() > INLINE_SKELETON_EDGES);
            let packed = assemble_counted_spqr_tree_impl::<
                PackedU40Column,
                PackedSkeletonEdges,
                Vec<NodeId>,
                false,
                false,
                CE,
            >(node_count, edge_count, components, component_types, next_virtual, rows, last_dense)
            .into_full_tree_for_test();
            Some((plain, packed))
        }

        fn counts(_tree: &Self::Tree) -> (usize, usize, usize, usize) {
            (0, 0, 0, 0)
        }
    }

    #[test]
    fn packed_query_assembly_full_decode_matches_general_assembly_fields() {
        // every SkeletonEdge field, before the twin edge columns are freed
        let mut compared = 0;
        for graph in fixtures().iter().chain(random_graphs().iter()) {
            let (simple, loops) = core_flags(graph);
            let mut flags = vec![false; graph.num_edges()];
            for (index, flag) in flags.iter_mut().enumerate() {
                let e = graph.edge(EdgeId(index as u64));
                *flag = e.src == e.dst;
            }
            let loop_flags =
                if loops { SelfLoopFlags::from_slice(&flags) } else { SelfLoopFlags::none() };
            let mode = if simple { MultiEdgeMode::KnownSimple } else { MultiEdgeMode::General };
            let mut owned = graph.clone();
            let mut view = GraphMut::<true>(&mut owned);
            let Some((plain, packed)) = build_spqr_tree_filtered_view::<_, FullDecodeAssembly>(
                &mut view, loop_flags, None, mode, false,
            ) else {
                continue;
            };
            let mut expected = plain;
            assert!(!expected.min_real_per_node.is_empty());
            expected.min_real_per_node = Vec::new();
            assert!(packed == expected);
            compared += 1;
        }
        assert!(compared > 150, "compared={compared}");
    }

    #[test]
    fn production_policy_keeps_small_cores_plain_and_the_seam_forces_packing() {
        let graph = &fixtures()[0];
        assert!(matches!(query_core(graph, false), QueryCoreResult::Plain(_)));
        assert!(matches!(query_core(graph, true), QueryCoreResult::Packed(_)));
        let QueryCoreResult::Plain(plain) = query_core(graph, false) else { unreachable!() };
        let reference = plain_core(graph);
        assert!(plain.tree == reference.tree);
        assert_eq!(plain.self_loops, reference.self_loops);
    }

    #[test]
    fn packing_admission_keeps_every_width_limit_and_the_size_policy() {
        let limit = U40_MAX as usize - 1;
        let fit = |n, m, c, s, v, force| query_core_packing_admitted(n, m, c, s, v, force);
        assert!(fit(10, 10, 3, 20, 14, true));
        assert!(!fit(10, 10, 3, 20, 14, false));
        for (n, m, c, s, v) in [
            (limit, 10, 3, 20, 14),
            (10, limit, 3, 20, 14),
            (10, 10, limit, 20, 14),
            (10, 10, 3, limit, 14),
            (10, 10, 3, 20, U40_MAX),
            (usize::MAX, 10, 3, 20, 14),
        ] {
            assert!(!fit(n, m, c, s, v, true), "{n} {m} {c} {s} {v}");
        }
        // the size check uses the usual rule
        let rows = 64usize << 20;
        let edges = 48usize << 20;
        assert!(fit(1 << 20, edges, 1 << 20, rows, (edges + (8 << 20)) as u64, false));
        assert!(!fit(1 << 20, edges, 1 << 20, PAYLOAD_SKELETON_PACK_MIN - 1, edges as u64, false));
        assert!(!fit(1 << 20, edges, 1 << 20, 8 << 20, (edges + (24 << 20)) as u64, false));
        assert!(fit(limit - 1, limit - 1, limit - 1, limit - 1, U40_MAX - 1, true));
    }

    #[test]
    fn checked_decoder_reads_wide_fields_and_rejects_malformed_rows() {
        let big = U40_MAX - 2;
        let first_virtual = 1u64 << 35;
        let edges = [
            SkeletonEdge { src: NodeId(big), dst: NodeId(u64::from(u32::MAX) + 7), real_edge: EdgeId(big - 1), ..SkeletonEdge::default() },
            SkeletonEdge { src: NodeId(1), dst: NodeId(2), virtual_id: first_virtual + 1, ..SkeletonEdge::default() },
            SkeletonEdge { src: NodeId(3), dst: NodeId(4), virtual_id: first_virtual + 1, ..SkeletonEdge::default() },
            SkeletonEdge { src: NodeId(5), dst: NodeId(6), ..SkeletonEdge::default() },
            SkeletonEdge { src: NodeId(7), dst: NodeId(8), virtual_id: first_virtual + 9, ..SkeletonEdge::default() },
            SkeletonEdge { src: NodeId(9), dst: NodeId(10), virtual_id: first_virtual + 1, ..SkeletonEdge::default() },
        ];
        let kinds = [
            SKELETON_EDGE_REAL, SKELETON_EDGE_FIRST, SKELETON_EDGE_SECOND,
            SKELETON_EDGE_REAL, SKELETON_EDGE_FIRST, SKELETON_EDGE_PENDING,
        ];
        let mut rows = PackedQueryCoreSkeletons::from_test_rows(
            &edges, first_virtual, &[0, u64::from(u32::MAX) + 3], &[0, big], &kinds);
        let decoded = |i| rows.edge(i);
        assert_eq!(decoded(0), Some(QueryCoreEdge { src: NodeId(big), dst: NodeId(u64::from(u32::MAX) + 7), real_edge: EdgeId(big - 1), twin_tree_node: TreeNodeId::INVALID }));
        assert_eq!(decoded(1).unwrap().twin_tree_node, TreeNodeId(big));
        assert_eq!(decoded(2).unwrap().twin_tree_node, TreeNodeId(u64::from(u32::MAX) + 3));
        // an unpaired virtual row decodes the same as a plain one
        assert_eq!(decoded(3), Some(QueryCoreEdge { src: NodeId(5), dst: NodeId(6), real_edge: EdgeId::INVALID, twin_tree_node: TreeNodeId::INVALID }));
        assert_eq!(decoded(4), None, "virtual ID outside its pair table");
        assert_eq!(decoded(5), None, "a pending row is never assembled");
        assert_eq!(decoded(6), None);

        // the cursor goes in order, without gaps, stays in bounds and ends
        assert_eq!(rows.consume_next(1, Record { a: 1, b: 2 }), None);
        assert_eq!(rows.consume_next(0, Record { a: 1, b: 2 }), Some(()));
        assert_eq!(rows.edge(0), None, "a consumed row is never decoded");
        assert_eq!(rows.consume_next(0, Record { a: 3, b: 4 }), None);
        assert!(rows.edge(1).is_some());
        assert_eq!(rows.consumed(), 1);
        for i in 1..edges.len() {
            assert_eq!(rows.consume_next(i, Record { a: i as u64, b: !(i as u64) }), Some(()));
        }
        assert_eq!(rows.consume_next(edges.len(), Record { a: 0, b: 0 }), None);
        let records = rows.into_records::<Record>().unwrap();
        assert_eq!(records[0], Record { a: 1, b: 2 });
        for i in 1..edges.len() {
            assert_eq!(records[i], Record { a: i as u64, b: !(i as u64) });
        }
        assert_eq!(records.capacity(), edges.len());

        // a half used cursor neither converts nor leaks
        let mut partial = PackedQueryCoreSkeletons::from_test_rows(&edges, first_virtual, &[0, 1], &[0, 2], &kinds);
        assert_eq!(partial.consume_next(0, Record { a: 9, b: 9 }), Some(()));
        assert!(partial.into_records::<Record>().is_none());
        let empty = PackedQueryCoreSkeletons::from_test_rows(&[], 0, &[], &[], &[]);
        assert_eq!(empty.into_records::<Record>().unwrap().len(), 0);
    }
}
