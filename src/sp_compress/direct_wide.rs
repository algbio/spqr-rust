use crate::sp_compress::wide::{
    child_is_macro, make_child_edge, make_child_macro, ChildRef, CompressionResult, CoreEdge,
    DeferredCoreNodes, SpNode, SpTree, SP_KIND_PARALLEL, SP_KIND_SERIES,
};
use crate::wide::{EdgeId, NodeId};

// Only edges and series parts come out here, so the child tag gives the kind.
// One more byte pads the item to 40 bytes
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CoreItem {
    u: u64,
    v: u64,
    child: ChildRef,
    first_edge: u64,
}

fn bucket_sort_core_items_by_pair(items: &mut [CoreItem]) {
    items.sort_unstable_by_key(|item| (item.u, item.v));
}

// with at most 2^32 nodes, `(u << 32) | v` sorts the same as `(u, v)`
const PAIR_KEY_NODE_LIMIT: u64 = 1 << 32;

/// Rows from one scan. The row layout is picked once per call from the node count.
trait CoreRows: Default {
    fn push_row(&mut self, u: u64, v: u64, child: ChildRef, first_edge: u64);
    /// Sorts rows by endpoint pair, groups parallel runs and returns the core edges.
    fn into_grouped(self, tree: &mut SpTree) -> Vec<CoreEdge>;
}

/// 32 byte rows, for more than 2^32 nodes.
#[derive(Default)]
struct WideCoreRows(Vec<CoreItem>);

impl CoreRows for WideCoreRows {
    #[inline]
    fn push_row(&mut self, u: u64, v: u64, child: ChildRef, first_edge: u64) {
        self.0.push(CoreItem { u, v, child, first_edge });
    }

    fn into_grouped(mut self, tree: &mut SpTree) -> Vec<CoreEdge> {
        bucket_sort_core_items_by_pair(&mut self.0);
        group_sorted_core_items(tree, self.0)
    }
}

/// Rows of 24 bytes, the same size as CoreEdge, so pairs can be grouped in place.
/// u holds the packed node pair, v the sort key (first input edge), child the child.
#[derive(Default)]
struct PairKeyedRows(Vec<CoreEdge>);

impl PairKeyedRows {
    #[inline(always)]
    fn pair(row: &CoreEdge) -> u64 {
        row.u
    }

    #[inline(always)]
    fn first_edge(row: &CoreEdge) -> u64 {
        row.v
    }
}

impl CoreRows for PairKeyedRows {
    #[inline]
    fn push_row(&mut self, u: u64, v: u64, child: ChildRef, first_edge: u64) {
        debug_assert!(u < PAIR_KEY_NODE_LIMIT && v < PAIR_KEY_NODE_LIMIT);
        self.0.push(CoreEdge {
            u: (u << 32) | v,
            v: first_edge,
            child,
        });
    }

    fn into_grouped(self, tree: &mut SpTree) -> Vec<CoreEdge> {
        let mut rows = self.0;
        rows.sort_unstable_by_key(Self::pair);
        let mut read = 0usize;
        let mut written = 0usize;
        while read < rows.len() {
            let pair = Self::pair(&rows[read]);
            let (u, v) = (pair >> 32, pair & u64::from(u32::MAX));
            let mut end = read + 1;
            while end < rows.len() && Self::pair(&rows[end]) == pair {
                end += 1;
            }
            if end - read >= 2 {
                rows[read..end].sort_unstable_by_key(|row| {
                    (child_is_macro(row.child), Self::first_edge(row), row.child)
                });
            }
            // written <= read, so each write lands on a row already read
            if u != v && end - read >= 2 {
                let child = push_parallel_macro(tree, u, v, &rows[read..end], |row| row.child);
                rows[written] = CoreEdge { u, v, child };
                written += 1;
                tree.stats.parallel_reductions += (end - read - 1) as u64;
            } else {
                for index in read..end {
                    let child = rows[index].child;
                    rows[written] = CoreEdge { u, v, child };
                    written += 1;
                }
            }
            read = end;
        }
        rows.truncate(written);
        rows.shrink_to_fit();
        rows
    }
}

fn bucket_sort_core_edges_by_pair(edges: &mut [CoreEdge]) {
    edges.sort_unstable_by_key(|e| (e.u, e.v));
}

enum EdgeXors {
    U40 { low: Vec<u32>, high: Vec<u8> },
    U64(Vec<u64>),
}

impl EdgeXors {
    fn new(len: usize, edge_count: usize) -> Self {
        if u64::try_from(edge_count).is_ok_and(|count| count <= 1u64 << 40) {
            Self::U40 {
                low: vec![0; len],
                high: vec![0; len],
            }
        } else {
            Self::U64(vec![0; len])
        }
    }

    fn empty_like(&self, len: usize) -> Self {
        match self {
            Self::U40 { .. } => Self::U40 {
                low: vec![0; len],
                high: vec![0; len],
            },
            Self::U64(_) => Self::U64(vec![0; len]),
        }
    }

    #[inline]
    fn get(&self, index: usize) -> u64 {
        match self {
            Self::U40 { low, high } => u64::from(low[index]) | (u64::from(high[index]) << 32),
            Self::U64(values) => values[index],
        }
    }

    #[inline]
    fn set(&mut self, index: usize, value: u64) {
        match self {
            Self::U40 { low, high } => {
                low[index] = value as u32;
                high[index] = (value >> 32) as u8;
            }
            Self::U64(values) => values[index] = value,
        }
    }

    #[inline]
    fn xor(&mut self, index: usize, value: u64) {
        match self {
            Self::U40 { low, high } => {
                low[index] ^= value as u32;
                high[index] ^= (value >> 32) as u8;
            }
            Self::U64(values) => values[index] ^= value,
        }
    }
}

enum IncidentMap {
    Dense { edges: EdgeXors, count: Vec<u8> },
    Sparse(SparseIncidentMap),
}

impl IncidentMap {
    fn new(n_nodes: usize, n_edges: usize) -> Self {
        const MIN_DENSE_NODES: usize = 4096;
        const MAX_DENSE_EDGE_OVERHEAD: usize = 3;

        let dense_limit = n_edges.saturating_mul(MAX_DENSE_EDGE_OVERHEAD);
        if n_nodes <= MIN_DENSE_NODES || n_nodes <= dense_limit {
            return Self::Dense {
                edges: EdgeXors::new(n_nodes, n_edges),
                count: vec![0; n_nodes],
            };
        }

        Self::Sparse(SparseIncidentMap::new(n_edges))
    }

    #[inline]
    fn add(&mut self, v: u64, edge: u64) -> Option<()> {
        match self {
            Self::Dense { edges, count } => {
                let idx = v as usize;
                if count[idx] == 2 {
                    return None;
                }
                edges.xor(idx, edge);
                count[idx] += 1;
                Some(())
            }
            Self::Sparse(map) => map.add(v, edge),
        }
    }

    #[inline]
    fn other(&self, v: u64, edge: u64) -> Option<u64> {
        match self {
            Self::Dense { edges, count } => {
                (count[v as usize] == 2).then(|| edges.get(v as usize) ^ edge)
            }
            Self::Sparse(map) => map.other(v, edge),
        }
    }
}

struct SparseIncidentMap {
    keys: Vec<u64>,
    edges: EdgeXors,
    count: Vec<u8>,
    len: usize,
    mask: usize,
}

impl SparseIncidentMap {
    fn new(n_edges: usize) -> Self {
        let mut cap = 16usize;
        let target = n_edges.saturating_mul(2).clamp(1, 1024);
        while cap < target {
            cap <<= 1;
        }
        Self {
            keys: vec![u64::MAX; cap],
            edges: EdgeXors::new(cap, n_edges),
            count: vec![0; cap],
            len: 0,
            mask: cap - 1,
        }
    }

    #[inline(always)]
    fn hash_u64(mut x: u64) -> usize {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (x ^ (x >> 31)) as usize
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let old_keys = std::mem::replace(&mut self.keys, vec![u64::MAX; new_cap]);
        let new_edges = self.edges.empty_like(new_cap);
        let old_edges = std::mem::replace(&mut self.edges, new_edges);
        let old_count = std::mem::replace(&mut self.count, vec![0; new_cap]);
        self.mask = new_cap - 1;

        for (i, &key) in old_keys.iter().enumerate() {
            if key == u64::MAX {
                continue;
            }
            let slot = self.find_slot_for_insert(key);
            self.keys[slot] = key;
            self.edges.set(slot, old_edges.get(i));
            self.count[slot] = old_count[i];
        }
    }

    #[inline]
    fn find_slot_for_insert(&self, key: u64) -> usize {
        let mut slot = Self::hash_u64(key) & self.mask;
        while self.keys[slot] != u64::MAX {
            slot = (slot + 1) & self.mask;
        }
        slot
    }

    #[inline]
    fn find_existing_slot(&self, key: u64) -> Option<usize> {
        let mut slot = Self::hash_u64(key) & self.mask;
        loop {
            let stored = self.keys[slot];
            if stored == key {
                return Some(slot);
            }
            if stored == u64::MAX {
                return None;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn slot_or_insert(&mut self, key: u64) -> usize {
        if let Some(slot) = self.find_existing_slot(key) {
            return slot;
        }
        if (self.len + 1) * 2 > self.keys.len() {
            self.grow();
        }
        let slot = self.find_slot_for_insert(key);
        self.keys[slot] = key;
        self.len += 1;
        slot
    }

    fn add(&mut self, v: u64, edge: u64) -> Option<()> {
        let slot = self.slot_or_insert(v);
        if self.count[slot] == 2 {
            return None;
        }
        self.edges.xor(slot, edge);
        self.count[slot] += 1;
        Some(())
    }

    fn other(&self, v: u64, edge: u64) -> Option<u64> {
        let slot = self.find_existing_slot(v)?;
        (self.count[slot] == 2).then(|| self.edges.get(slot) ^ edge)
    }
}

trait DirectEdges {
    fn len(&self) -> usize;
    fn endpoint(&self, i: usize) -> Option<(u64, u64)>;
    fn original_edge_id(&self, i: usize) -> EdgeId;
}

struct IndexedEdges<'a, Node> {
    src: &'a [Node],
    dst: &'a [Node],
}

impl<Node: Copy + Into<u64>> DirectEdges for IndexedEdges<'_, Node> {
    #[inline]
    fn len(&self) -> usize {
        self.src.len()
    }

    #[inline]
    fn endpoint(&self, i: usize) -> Option<(u64, u64)> {
        Some((self.src[i].into(), self.dst[i].into()))
    }

    #[inline]
    fn original_edge_id(&self, i: usize) -> EdgeId {
        EdgeId(i as u64)
    }
}

#[inline(always)]
pub(crate) fn decode_u40_endpoint(low: u32, high: u8) -> u64 {
    u64::from(low) | (u64::from(high) << 32)
}

struct PackedIndexedEdges<'a> {
    src_low: &'a [u32],
    dst_low: &'a [u32],
    src_high: &'a [u8],
    dst_high: &'a [u8],
}

impl DirectEdges for PackedIndexedEdges<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.src_low.len()
    }

    #[inline]
    fn endpoint(&self, i: usize) -> Option<(u64, u64)> {
        Some((
            decode_u40_endpoint(self.src_low[i], self.src_high[i]),
            decode_u40_endpoint(self.dst_low[i], self.dst_high[i]),
        ))
    }

    #[inline]
    fn original_edge_id(&self, i: usize) -> EdgeId {
        EdgeId(i as u64)
    }
}

enum EdgeSelectionIds<'a> {
    U40 { low: &'a [u32], high: &'a [u8] },
    U64(&'a [u64]),
}

impl EdgeSelectionIds<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::U40 { low, .. } => low.len(),
            Self::U64(ids) => ids.len(),
        }
    }

    #[inline]
    fn edge_id(&self, index: usize) -> u64 {
        match self {
            Self::U40 { low, high } => decode_u40_endpoint(low[index], high[index]),
            Self::U64(ids) => ids[index],
        }
    }
}

pub(crate) struct EdgeSelection<'a> {
    identity_prefix_len: u64,
    begin: u64,
    count: usize,
    ids: EdgeSelectionIds<'a>,
}

impl<'a> EdgeSelection<'a> {
    fn new(
        identity_prefix_len: u64,
        total_len: u64,
        begin: u64,
        count: u64,
        ids: EdgeSelectionIds<'a>,
    ) -> Option<Self> {
        let packed_len = total_len.checked_sub(identity_prefix_len)?;
        if u64::try_from(ids.len()).ok()? != packed_len
            || begin > total_len
            || count > total_len - begin
        {
            return None;
        }

        Some(Self {
            identity_prefix_len,
            begin,
            count: usize::try_from(count).ok()?,
            ids,
        })
    }

    #[inline]
    fn len(&self) -> usize {
        self.count
    }

    #[inline]
    fn edge_id(&self, index: usize) -> u64 {
        debug_assert!(index < self.count);
        let position = self.begin + index as u64;
        if position < self.identity_prefix_len {
            position
        } else {
            self.ids
                .edge_id((position - self.identity_prefix_len) as usize)
        }
    }
}

pub(crate) fn edge_selection_u64(
    identity_prefix_len: u64,
    total_len: u64,
    begin: u64,
    count: u64,
    ids: &[u64],
) -> Option<EdgeSelection<'_>> {
    EdgeSelection::new(
        identity_prefix_len,
        total_len,
        begin,
        count,
        EdgeSelectionIds::U64(ids),
    )
}

pub(crate) fn edge_selection_u40<'a>(
    identity_prefix_len: u64,
    total_len: u64,
    begin: u64,
    count: u64,
    low: &'a [u32],
    high: &'a [u8],
) -> Option<EdgeSelection<'a>> {
    if low.len() != high.len() {
        return None;
    }
    EdgeSelection::new(
        identity_prefix_len,
        total_len,
        begin,
        count,
        EdgeSelectionIds::U40 { low, high },
    )
}

struct SelectedIndexedEdges<'a, Node> {
    src: &'a [Node],
    dst: &'a [Node],
    selection: EdgeSelection<'a>,
}

impl<Node: Copy + Into<u64>> DirectEdges for SelectedIndexedEdges<'_, Node> {
    #[inline]
    fn len(&self) -> usize {
        self.selection.len()
    }

    #[inline]
    fn endpoint(&self, i: usize) -> Option<(u64, u64)> {
        let edge_id = self.selection.edge_id(i);
        if edge_id >= crate::sp_compress::wide::TAG_BIT {
            return None;
        }
        let edge_id = usize::try_from(edge_id).ok()?;
        Some(((*self.src.get(edge_id)?).into(), (*self.dst.get(edge_id)?).into()))
    }

    #[inline]
    fn original_edge_id(&self, i: usize) -> EdgeId {
        EdgeId(self.selection.edge_id(i))
    }
}

struct PackedSelectedIndexedEdges<'a> {
    src_low: &'a [u32],
    dst_low: &'a [u32],
    src_high: &'a [u8],
    dst_high: &'a [u8],
    selection: EdgeSelection<'a>,
}

impl DirectEdges for PackedSelectedIndexedEdges<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.selection.len()
    }

    #[inline]
    fn endpoint(&self, i: usize) -> Option<(u64, u64)> {
        let edge_id = self.selection.edge_id(i);
        if edge_id >= crate::sp_compress::wide::TAG_BIT {
            return None;
        }
        let edge_id = usize::try_from(edge_id).ok()?;
        Some((
            decode_u40_endpoint(*self.src_low.get(edge_id)?, *self.src_high.get(edge_id)?),
            decode_u40_endpoint(*self.dst_low.get(edge_id)?, *self.dst_high.get(edge_id)?),
        ))
    }

    #[inline]
    fn original_edge_id(&self, i: usize) -> EdgeId {
        EdgeId(self.selection.edge_id(i))
    }
}

pub(crate) fn try_compress_degree2_direct_indexed_u64(
    n_nodes: u64,
    src: &[u64],
    dst: &[u64],
    contractible: &[u8],
) -> Option<CompressionResult> {
    if src.len() != dst.len() {
        return None;
    }
    try_compress_degree2_direct_impl(n_nodes, IndexedEdges { src, dst }, contractible)
}

pub(crate) fn try_compress_degree2_direct_indexed_u32(
    n_nodes: u64,
    src: &[u32],
    dst: &[u32],
    contractible: &[u8],
) -> Option<CompressionResult> {
    if src.len() != dst.len() {
        return None;
    }
    try_compress_degree2_direct_impl(n_nodes, IndexedEdges { src, dst }, contractible)
}

/// Same reduction for a query that frees its input, but the caller must build the core node list.
pub(crate) fn try_compress_degree2_direct_indexed_u32_deferred_core_nodes(
    n_nodes: u64,
    src: &[u32],
    dst: &[u32],
    contractible: &[u8],
) -> Option<CompressionResult> {
    if src.len() != dst.len() {
        return None;
    }
    try_compress_degree2_direct_impl_policy(n_nodes, IndexedEdges { src, dst }, contractible, true)
}

pub(crate) fn try_compress_degree2_direct_indexed_u40(
    n_nodes: u64,
    src_low: &[u32],
    dst_low: &[u32],
    src_high: &[u8],
    dst_high: &[u8],
    contractible: &[u8],
) -> Option<CompressionResult> {
    let len = src_low.len();
    if dst_low.len() != len || src_high.len() != len || dst_high.len() != len {
        return None;
    }
    try_compress_degree2_direct_impl(
        n_nodes,
        PackedIndexedEdges {
            src_low,
            dst_low,
            src_high,
            dst_high,
        },
        contractible,
    )
}

pub(crate) fn try_compress_degree2_direct_indexed_subset_u64<'a>(
    n_nodes: u64,
    src: &'a [u64],
    dst: &'a [u64],
    contractible: &[u8],
    selection: EdgeSelection<'a>,
) -> Option<CompressionResult> {
    if src.len() != dst.len() {
        return None;
    }
    try_compress_degree2_direct_impl(
        n_nodes,
        SelectedIndexedEdges {
            src,
            dst,
            selection,
        },
        contractible,
    )
}

pub(crate) fn try_compress_degree2_direct_indexed_subset_u32<'a>(
    n_nodes: u64,
    src: &'a [u32],
    dst: &'a [u32],
    contractible: &[u8],
    selection: EdgeSelection<'a>,
) -> Option<CompressionResult> {
    if src.len() != dst.len() {
        return None;
    }
    try_compress_degree2_direct_impl(
        n_nodes,
        SelectedIndexedEdges { src, dst, selection },
        contractible,
    )
}

pub(crate) fn try_compress_degree2_direct_indexed_subset_u40<'a>(
    n_nodes: u64,
    src_low: &'a [u32],
    dst_low: &'a [u32],
    src_high: &'a [u8],
    dst_high: &'a [u8],
    contractible: &[u8],
    selection: EdgeSelection<'a>,
) -> Option<CompressionResult> {
    let len = src_low.len();
    if dst_low.len() != len || src_high.len() != len || dst_high.len() != len {
        return None;
    }
    try_compress_degree2_direct_impl(
        n_nodes,
        PackedSelectedIndexedEdges {
            src_low,
            dst_low,
            src_high,
            dst_high,
            selection,
        },
        contractible,
    )
}

fn try_compress_degree2_direct_impl<E: DirectEdges>(
    n_nodes: u64,
    input_edges: E,
    contractible: &[u8],
) -> Option<CompressionResult> {
    try_compress_degree2_direct_impl_policy(n_nodes, input_edges, contractible, false)
}

fn try_compress_degree2_direct_impl_policy<E: DirectEdges>(
    n_nodes: u64,
    input_edges: E,
    contractible: &[u8],
    defer_core_nodes: bool,
) -> Option<CompressionResult> {
    if n_nodes <= PAIR_KEY_NODE_LIMIT {
        try_compress_degree2_direct_rows_policy::<E, PairKeyedRows>(
            n_nodes, input_edges, contractible, defer_core_nodes,
        )
    } else {
        try_compress_degree2_direct_rows_policy::<E, WideCoreRows>(
            n_nodes, input_edges, contractible, defer_core_nodes,
        )
    }
}

#[cfg(test)]
fn try_compress_degree2_direct_rows<E: DirectEdges, R: CoreRows>(
    n_nodes: u64,
    input_edges: E,
    contractible: &[u8],
) -> Option<CompressionResult> {
    try_compress_degree2_direct_rows_policy::<E, R>(n_nodes, input_edges, contractible, false)
}

fn try_compress_degree2_direct_rows_policy<E: DirectEdges, R: CoreRows>(
    n_nodes: u64,
    input_edges: E,
    contractible: &[u8],
    defer_core_nodes: bool,
) -> Option<CompressionResult> {
    let n = usize::try_from(n_nodes).ok()?;
    if contractible.len() < n {
        return None;
    }
    let mut tree = SpTree::default();
    tree.stats.input_nodes = n_nodes;
    tree.stats.input_edges = input_edges.len() as u64;

    let mut incidents = IncidentMap::new(n, input_edges.len());
    for i in 0..input_edges.len() {
        let (u_raw, v_raw) = input_edges.endpoint(i)?;
        let u = u_raw as usize;
        let v = v_raw as usize;
        if u >= n || v >= n {
            return None;
        }
        if u == v {
            if contractible[u] != 0 {
                return None;
            }
        } else {
            if contractible[u] != 0 {
                incidents.add(u_raw, i as u64)?;
            }
            if contractible[v] != 0 {
                incidents.add(v_raw, i as u64)?;
            }
        }
    }
    let mut visited_edges = vec![0u64; input_edges.len().div_ceil(64)];
    let mut visited_count = 0usize;
    let mut core_items = R::default();
    let mut path_children: Vec<ChildRef> = Vec::with_capacity(64);

    for edge_idx in 0..input_edges.len() {
        if edge_marked(edge_idx, &visited_edges) {
            continue;
        }
        let (u, v) = input_edges.endpoint(edge_idx)?;
        if u == v {
            mark_edge(edge_idx, &mut visited_edges);
            visited_count += 1;
            let original_edge_id = input_edges.original_edge_id(edge_idx);
            core_items.push_row(u, v, make_child_edge(original_edge_id), original_edge_id.0);
            continue;
        }

        let cu = contractible[u as usize] != 0;
        let cv = contractible[v as usize] != 0;
        if cu && cv {
            continue;
        }

        let start = if !cu { u } else { v };
        let mut cur = start;
        let mut next_edge = edge_idx as u64;
        path_children.clear();
        loop {
            let ei = next_edge as usize;
            if edge_marked(ei, &visited_edges) {
                return None;
            }
            mark_edge(ei, &mut visited_edges);
            visited_count += 1;
            path_children.push(make_child_edge(input_edges.original_edge_id(ei)));

            let (ie_u, ie_v) = input_edges.endpoint(ei)?;
            let next = if ie_u == cur {
                ie_v
            } else if ie_v == cur {
                ie_u
            } else {
                return None;
            };

            if contractible[next as usize] == 0 {
                let (child, first_edge) =
                    make_path_child(&mut tree, start, next, &mut path_children);
                let (a, b) = ordered_pair(start, next);
                core_items.push_row(a, b, child, first_edge);
                break;
            }

            let found = incidents.other(next, next_edge)?;
            cur = next;
            next_edge = found;
        }
    }

    if visited_count != input_edges.len() {
        return None;
    }
    drop(incidents);

    let grouped = core_items.into_grouped(&mut tree);
    let grouped = fbrq_contract_residual_degree2(&mut tree, grouped, n, false);

    let mut core_node_bits = vec![0u64; n.div_ceil(64)];
    for edge in &grouped {
        let u_idx = edge.u as usize;
        core_node_bits[u_idx >> 6] |= 1u64 << (u_idx & 63);
        if edge.u != edge.v {
            let v_idx = edge.v as usize;
            core_node_bits[v_idx >> 6] |= 1u64 << (v_idx & 63);
        }
    }
    let core_nodes_capacity = grouped.len().saturating_mul(2).min(n);
    if defer_core_nodes {
        // The query that uses this tree builds this column later, from the bitmap
        tree.deferred_core_nodes =
            Some(DeferredCoreNodes::new(core_node_bits, n, core_nodes_capacity));
    } else {
        tree.core_nodes.reserve(core_nodes_capacity);
        for (word_idx, mut word) in core_node_bits.into_iter().enumerate() {
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let node = word_idx * 64 + bit;
                if node < n {
                    tree.core_nodes.push(NodeId(node as u64));
                }
                word &= word - 1;
            }
        }
    }
    tree.core_edges = grouped;
    tree.stats.iterations = 1;
    tree.stats.fully_sp_reducible =
        if tree.core_edges.len() == 1 && tree.core_edges[0].u != tree.core_edges[0].v {
            1
        } else {
            0
        };
    tree.update_stats();

    Some(CompressionResult {
        tree,
        success: true,
        error_message: None,
    })
}

const _: () = assert!(std::mem::size_of::<CoreItem>() == 32);
const _: () = assert!(std::mem::size_of::<CoreEdge>() == 24);
const _: () = assert!(std::mem::align_of::<CoreItem>() == std::mem::align_of::<CoreEdge>());

#[allow(unsafe_code)]
fn group_sorted_core_items(tree: &mut SpTree, mut items: Vec<CoreItem>) -> Vec<CoreEdge> {
    let mut read = 0usize;
    let mut written = 0usize;
    while read < items.len() {
        let (u, v) = (items[read].u, items[read].v);
        let mut end = read + 1;
        while end < items.len() && items[end].u == u && items[end].v == v {
            end += 1;
        }
        if end - read >= 2 {
            items[read..end]
                .sort_unstable_by_key(|item| (child_is_macro(item.child), item.first_edge, item.child));
        }
        if u != v && end - read >= 2 {
            // end the shared borrow before writing into the buffer
            let child = push_parallel_macro(tree, u, v, &items[read..end], |item| item.child);
            // Safe because these are plain integers, the run was read, written <= read, and 24*(written+1) <= 32*end
            unsafe {
                items.as_mut_ptr().cast::<CoreEdge>().add(written)
                    .write(CoreEdge { u, v, child });
            }
            written += 1;
            tree.stats.parallel_reductions += (end - read - 1) as u64;
        } else {
            for index in read..end {
                // copy the row by value, because no reference to the source may live during the write
                let item = items[index];
                let edge = CoreEdge { u: item.u, v: item.v, child: item.child };
                // Safe because written <= index, so this 24 byte write can't reach the next unread 32 byte row.
                // Rows already done stay valid if something panics later.
                unsafe {
                    items.as_mut_ptr().cast::<CoreEdge>().add(written).write(edge);
                }
                written += 1;
            }
        }
        read = end;
    }
    if written == 0 {
        return Vec::new();
    }
    let old_layout = std::alloc::Layout::array::<CoreItem>(items.capacity())
        .expect("existing core-item allocation layout");
    let new_layout = std::alloc::Layout::array::<CoreEdge>(written)
        .expect("packed core-edge allocation layout");
    let mut items = std::mem::ManuallyDrop::new(items);
    // Safe because realloc gets the old layout. 32/24 is not a whole number, so a rounded capacity
    // would be wrong. The new block is 24*written bytes and keeps the first rows
    let storage = unsafe {
        std::alloc::realloc(items.as_mut_ptr().cast::<u8>(), old_layout, new_layout.size())
    };
    if storage.is_null() {
        // a failed realloc leaves the first buffer as it was
        unsafe { std::mem::ManuallyDrop::drop(&mut items); }
        std::alloc::handle_alloc_error(new_layout);
    }
    // Safe because the buffer now has this type's layout and the first `written` items are set
    unsafe { Vec::from_raw_parts(storage.cast::<CoreEdge>(), written, written) }
}

fn fbrq_contract_residual_degree2(
    tree: &mut SpTree,
    edges: Vec<CoreEdge>,
    n: usize,
    group_parallel: bool,
) -> Vec<CoreEdge> {
    if edges.len() <= 1 || n == 0 {
        return edges;
    }

    let mut degree = vec![0u8; n];
    let mut degree_two = 0usize;
    for e in &edges {
        if e.u == e.v {
            continue;
        }
        let u = e.u as usize;
        let v = e.v as usize;
        if u >= n || v >= n {
            return edges;
        }
        for node in [u, v] {
            match degree[node] {
                0 => degree[node] = 1,
                1 => {
                    degree[node] = 2;
                    degree_two += 1;
                }
                2 => {
                    degree[node] = 3;
                    degree_two -= 1;
                }
                _ => {}
            }
        }
    }
    if degree_two == 0 {
        return maybe_fbrq_group_parallel(tree, edges, group_parallel);
    }
    contract_residual_paths(tree, edges, &degree, n, group_parallel)
}

// not inlined, because inlining made the pass above reload `n` for every row
#[inline(never)]
fn contract_residual_paths(
    tree: &mut SpTree,
    mut edges: Vec<CoreEdge>,
    degree: &[u8],
    n: usize,
    group_parallel: bool,
) -> Vec<CoreEdge> {
    let mut incidents = IncidentMap::new(n, edges.len());
    for (eid, e) in edges.iter().enumerate() {
        if e.u == e.v {
            continue;
        }
        if degree[e.u as usize] == 2 && incidents.add(e.u, eid as u64).is_none() {
            return edges;
        }
        if degree[e.v as usize] == 2 && incidents.add(e.v, eid as u64).is_none() {
            return edges;
        }
    }
    let mut visited = vec![0u64; edges.len().div_ceil(64)];
    // Write the result into `edges` in place while the output order matches the row order.
    // From the first path that breaks that order, build a separate list instead
    let mut quotient: Option<Vec<CoreEdge>> = None;
    let mut last_emitted: Option<usize> = None;
    let mut path: Vec<usize> = Vec::with_capacity(64);
    let mut chain_children: Vec<ChildRef> = Vec::with_capacity(64);

    for start_eid in 0..edges.len() {
        // only unmarked rows are read, and rewritten rows are marked
        if edge_marked(start_eid, &visited) {
            continue;
        }
        let e = edges[start_eid];
        if e.u == e.v {
            mark_edge(start_eid, &mut visited);
            match &mut quotient {
                Some(quotient) => quotient.push(e),
                None => last_emitted = Some(start_eid),
            }
            continue;
        }

        let du = degree[e.u as usize];
        let dv = degree[e.v as usize];
        if du != 2 && dv != 2 {
            mark_edge(start_eid, &mut visited);
            match &mut quotient {
                Some(quotient) => quotient.push(e),
                None => last_emitted = Some(start_eid),
            }
            continue;
        }

        if du == 2 && dv == 2 {
            continue;
        }

        let (start, mut curr) = if du != 2 && dv == 2 {
            (e.u, e.v)
        } else {
            (e.v, e.u)
        };
        let mut curr_eid = start_eid as u64;
        path.clear();
        let mut valid = true;
        mark_edge(start_eid, &mut visited);
        path.push(start_eid);

        while degree[curr as usize] == 2 {
            let Some(next_eid) = incidents.other(curr, curr_eid) else {
                valid = false;
                break;
            };
            let next_idx = next_eid as usize;
            if next_idx >= edges.len() || edge_marked(next_idx, &visited) {
                valid = false;
                break;
            }
            mark_edge(next_idx, &mut visited);
            path.push(next_idx);
            let ne = edges[next_idx];
            curr = if ne.u == curr {
                ne.v
            } else if ne.v == curr {
                ne.u
            } else {
                valid = false;
                break;
            };
            curr_eid = next_eid;
            if curr == start {
                valid = false;
                break;
            }
        }

        if valid && path.len() >= 2 && degree[curr as usize] != 2 && curr != start {
            let (mut left, mut right) = (start, curr);
            chain_children.clear();
            chain_children.extend(path.iter().map(|&eid| edges[eid].child));
            if left > right {
                chain_children.reverse();
                std::mem::swap(&mut left, &mut right);
            }
            let child = push_macro(tree, SP_KIND_SERIES, left, right, &chain_children);
            let contracted = CoreEdge {
                u: left,
                v: right,
                child,
            };
            match &mut quotient {
                Some(quotient) => quotient.push(contracted),
                None => {
                    edges[start_eid] = contracted;
                    for &eid in &path[1..] {
                        edges[eid] = DELETED_CORE_ROW;
                    }
                    last_emitted = Some(start_eid);
                }
            }
            tree.stats.series_reductions = tree
                .stats
                .series_reductions
                .saturating_add((chain_children.len() - 1) as u64);
        } else {
            let quotient = quotient
                .get_or_insert_with(|| legacy_quotient_prefix(&edges, &mut visited, &path, start_eid));
            for &eid in &path {
                quotient.push(edges[eid]);
            }
        }
    }

    if let Some(mut quotient) = quotient {
        for eid in 0..edges.len() {
            if edge_marked(eid, &visited) {
                continue;
            }
            mark_edge(eid, &mut visited);
            let e = edges[eid];
            quotient.push(e);
        }
        return maybe_fbrq_group_parallel(tree, quotient, group_parallel);
    }

    // Rows never reached (closed cycles) stay at the end. Move them only if one shows up earlier
    let first_unvisited = visited
        .iter()
        .position(|&word| word != u64::MAX)
        .map(|word| word * 64 + (!visited[word]).trailing_zeros() as usize)
        .filter(|&eid| eid < edges.len());
    if let (Some(unvisited), Some(emitted)) = (first_unvisited, last_emitted) {
        if unvisited < emitted {
            let mut quotient = Vec::with_capacity(edges.len());
            quotient.extend(
                edges
                    .iter()
                    .enumerate()
                    .filter(|&(eid, e)| edge_marked(eid, &visited) && !is_deleted_core_row(e))
                    .map(|(_, e)| *e),
            );
            quotient.extend(
                edges
                    .iter()
                    .enumerate()
                    .filter(|&(eid, _)| !edge_marked(eid, &visited))
                    .map(|(_, e)| *e),
            );
            return maybe_fbrq_group_parallel(tree, quotient, group_parallel);
        }
    }
    edges.retain(|e| !is_deleted_core_row(e));
    edges.shrink_to_fit();
    maybe_fbrq_group_parallel(tree, edges, group_parallel)
}

// Marks a row removed by the in place contraction. No live row can equal it
const DELETED_CORE_ROW: CoreEdge = CoreEdge {
    u: u64::MAX,
    v: 0,
    child: 0,
};

#[inline]
fn is_deleted_core_row(e: &CoreEdge) -> bool {
    e.u == u64::MAX && e.v == 0
}

/// Builds the separate edge list for rows before `start` from the rows changed in place.
fn legacy_quotient_prefix(
    edges: &[CoreEdge],
    visited: &mut [u64],
    path: &[usize],
    start: usize,
) -> Vec<CoreEdge> {
    for &eid in path {
        unmark_edge(eid, visited);
    }
    let mut quotient = Vec::with_capacity(edges.len());
    quotient.extend(
        edges[..start]
            .iter()
            .enumerate()
            .filter(|&(eid, e)| edge_marked(eid, visited) && !is_deleted_core_row(e))
            .map(|(_, e)| *e),
    );
    for &eid in path {
        mark_edge(eid, visited);
    }
    quotient
}

fn maybe_fbrq_group_parallel(
    tree: &mut SpTree,
    mut edges: Vec<CoreEdge>,
    group_parallel: bool,
) -> Vec<CoreEdge> {
    if !group_parallel || edges.len() <= 1 {
        return edges;
    }
    bucket_sort_core_edges_by_pair(&mut edges);
    let mut out = Vec::with_capacity(edges.len());
    let mut i = 0usize;
    while i < edges.len() {
        let u = edges[i].u;
        let v = edges[i].v;
        let mut j = i + 1;
        while j < edges.len() && edges[j].u == u && edges[j].v == v {
            j += 1;
        }
        if u != v && j - i >= 2 {
            let mut children: Vec<ChildRef> = edges[i..j].iter().map(|e| e.child).collect();
            children.sort_unstable();
            let child = push_macro(tree, SP_KIND_PARALLEL, u, v, &children);
            out.push(CoreEdge { u, v, child });
            tree.stats.parallel_reductions = tree
                .stats
                .parallel_reductions
                .saturating_add((j - i - 1) as u64);
        } else {
            out.extend_from_slice(&edges[i..j]);
        }
        i = j;
    }
    out
}

#[inline]
fn ordered_pair(a: u64, b: u64) -> (u64, u64) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

#[inline]
fn edge_marked(edge: usize, visited: &[u64]) -> bool {
    (visited[edge >> 6] & (1u64 << (edge & 63))) != 0
}

#[inline]
fn mark_edge(edge: usize, visited: &mut [u64]) {
    visited[edge >> 6] |= 1u64 << (edge & 63);
}

#[inline]
fn unmark_edge(edge: usize, visited: &mut [u64]) {
    visited[edge >> 6] &= !(1u64 << (edge & 63));
}

fn make_path_child(
    tree: &mut SpTree,
    mut left: u64,
    mut right: u64,
    children: &mut [ChildRef],
) -> (ChildRef, u64) {
    if children.len() == 1 {
        let child = children[0];
        return (child, child);
    }
    if left > right
        || (left == right
            && children.last().copied().unwrap_or(0) < children.first().copied().unwrap_or(0))
    {
        children.reverse();
        std::mem::swap(&mut left, &mut right);
    }
    let first_edge = children[0];
    let child = push_macro(tree, SP_KIND_SERIES, left, right, children);
    tree.stats.series_reductions += (children.len() - 1) as u64;
    (child, first_edge)
}

fn push_macro(
    tree: &mut SpTree,
    kind: u8,
    left: u64,
    right: u64,
    children: &[ChildRef],
) -> ChildRef {
    let off = tree.children.len() as u64;
    tree.children.extend_from_slice(children);
    let mid = tree.macros.len() as u64;
    tree.macros.push(SpNode {
        kind,
        _pad: [0; 3],
        left,
        right,
        children_offset: off,
        children_count: children.len() as u64,
    });
    make_child_macro(mid)
}

fn push_parallel_macro<Row>(
    tree: &mut SpTree,
    left: u64,
    right: u64,
    children: &[Row],
    child: impl Fn(&Row) -> ChildRef,
) -> ChildRef {
    let off = tree.children.len() as u64;
    tree.children.extend(children.iter().map(child));
    let mid = tree.macros.len() as u64;
    tree.macros.push(SpNode {
        kind: SP_KIND_PARALLEL,
        _pad: [0; 3],
        left,
        right,
        children_offset: off,
        children_count: children.len() as u64,
    });
    make_child_macro(mid)
}

#[cfg(test)]
mod tests {
    use super::IncidentMap;

    fn check_other(mut map: IncidentMap, node: u64, first: u64, second: u64) {
        assert_eq!(map.other(node, first), None);
        assert_eq!(map.add(node, first), Some(()));
        assert_eq!(map.other(node, first), None);
        assert_eq!(map.add(node, second), Some(()));
        assert_eq!(map.other(node, first), Some(second));
        assert_eq!(map.other(node, second), Some(first));
        assert_eq!(map.add(node, second + 1), None);
    }

    #[test]
    fn dense_incidents_keep_u40_edge_ids() {
        check_other(IncidentMap::new(32, 1usize << 33), 7, 0, (1u64 << 32) + 9);
    }

    #[test]
    fn sparse_incidents_keep_both_edges() {
        check_other(IncidentMap::new(10_000, 2), 9_000, 0, 1);
    }

    #[test]
    fn edge64_d01_leaf_ids_survive_direct_reduction_without_large_allocation() {
        use super::*;
        struct Shifted { first: u64 }
        impl DirectEdges for Shifted {
            fn len(&self) -> usize { 7 }
            fn endpoint(&self, i: usize) -> Option<(u64,u64)> {
                [(0,4),(4,1),(0,2),(0,3),(1,2),(1,3),(2,3)].get(i).copied()
            }
            fn original_edge_id(&self, i: usize) -> EdgeId { EdgeId(self.first+i as u64) }
        }
        // test both sides of 2^32 with seven rows, not billions of fake edges
        for first in [u32::MAX as u64-3, u32::MAX as u64+1, 4_512_088_220-7] {
            let result=try_compress_degree2_direct_impl(5,Shifted{first},&[0,0,0,0,1]).unwrap();
            assert_eq!(result.tree.stats.input_edges,7);
            assert_eq!(result.tree.stats.core_edges_count,6);
            assert_eq!(result.tree.stats.series_reductions,1);
            let mut observed=Vec::new();
            for edge in &result.tree.core_edges {
                result.tree.for_each_original_edge(edge.child,&mut |id|observed.push(id.0));
            }
            observed.sort_unstable();
            assert_eq!(observed,(first..first+7).collect::<Vec<_>>());
        }
    }

    #[test]
    fn edge64_d01_incident_xors_cross_u32_without_truncation() {
        check_other(IncidentMap::new(8,4_512_088_220usize),3,u32::MAX as u64,4_512_088_219);
    }

    #[derive(Clone,Copy)]
    struct LegacyCoreItem{u:u64,v:u64,child:u64,first_edge:u64,child_sort_kind:u8}
    fn group_reference(tree:&mut super::SpTree,mut items:Vec<LegacyCoreItem>)->Vec<super::CoreEdge> {
        use super::*;
        let mut grouped=Vec::with_capacity(items.len());let mut i=0;
        while i<items.len(){
            let(u,v)=(items[i].u,items[i].v);let mut j=i+1;
            while j<items.len()&&items[j].u==u&&items[j].v==v{j+=1;}
            if j-i>=2{items[i..j].sort_unstable_by_key(|x|(x.child_sort_kind,x.first_edge,x.child));}
            if u!=v&&j-i>=2{
                let off=tree.children.len() as u64;tree.children.extend(items[i..j].iter().map(|x|x.child));
                let mid=tree.macros.len() as u64;
                tree.macros.push(SpNode{kind:SP_KIND_PARALLEL,_pad:[0;3],left:u,right:v,children_offset:off,children_count:(j-i) as u64});
                grouped.push(CoreEdge{u,v,child:make_child_macro(mid)});tree.stats.parallel_reductions+=(j-i-1) as u64;
            }else{for item in &items[i..j]{grouped.push(CoreEdge{u:item.u,v:item.v,child:item.child});}}
            i=j;
        }
        grouped
    }
    fn group_signature(tree:&super::SpTree,edges:&[super::CoreEdge])->Vec<u64> {
        let mut out=vec![tree.stats.parallel_reductions,tree.stats.series_reductions,tree.macros.len() as u64,tree.children.len() as u64,edges.len() as u64];
        for n in &tree.macros{out.extend([n.kind as u64,n.left,n.right,n.children_offset,n.children_count]);}
        out.extend_from_slice(&tree.children);for e in edges{out.extend([e.u,e.v,e.child]);}out
    }
    #[test]
    fn grouped_core_reuses_arbitrary_capacity_without_reordering_loops_or_wide_ids(){
        use super::*;
        let high=u32::MAX as u64+123;
        for count in 0..98usize{for spare in [0,1,2,3,7,32]{
            let mut rows=Vec::with_capacity(count);
            for i in 0..count{
                let u=(1u64<<40)+(i*37%13) as u64;let v=u+u64::from(i%4!=0);
                let child_sort_kind=if i%3==0{SP_KIND_SERIES}else{0};let first_edge=high+(i*19%11) as u64;
                let child=if child_sort_kind==0{first_edge}else{make_child_macro((i%7) as u64)};
                assert_eq!(child_is_macro(child),child_sort_kind==SP_KIND_SERIES);
                rows.push(LegacyCoreItem{u,v,child,first_edge,child_sort_kind});
            }
            rows.sort_unstable_by_key(|x|(x.u,x.v));
            let(mut expected_tree,mut actual_tree)=(SpTree::default(),SpTree::default());
            for tree in [&mut expected_tree,&mut actual_tree]{push_macro(tree,SP_KIND_SERIES,17,29,&[high,high+1]);}
            let mut packed=Vec::with_capacity(count+spare);
            packed.extend(rows.iter().map(|x|CoreItem{u:x.u,v:x.v,child:x.child,first_edge:x.first_edge}));
            let expected=group_reference(&mut expected_tree,rows);let actual=group_sorted_core_items(&mut actual_tree,packed);
            assert_eq!(group_signature(&actual_tree,&actual),group_signature(&expected_tree,&expected));
            assert_eq!(actual.capacity(),actual.len());
        }}
    }

    // Both halves of the key reach u32::MAX and first_edge goes above 2^40, so any truncation reorders runs
    #[test]
    fn pair_keyed_rows_group_exactly_at_u32_endpoint_boundary(){
        use super::*;
        let max=u64::from(u32::MAX);let high=max+123;
        let nodes=[0,1,max-2,max-1,max];
        for count in 0..98usize{for spare in [0,1,3,32]{
            let mut legacy=Vec::with_capacity(count);
            for i in 0..count{
                let a=nodes[i*37%5];let b=nodes[(i*37%5+(i%4!=0) as usize*(1+i%2)).min(4)];
                let(u,v)=ordered_pair(a,b);
                let child_sort_kind=if i%3==0{SP_KIND_SERIES}else{0};
                let first_edge=high+(i*19%11) as u64+(((i%3) as u64)<<40);
                let child=if child_sort_kind==0{first_edge}else{make_child_macro((i%7) as u64)};
                legacy.push(LegacyCoreItem{u,v,child,first_edge,child_sort_kind});
            }
            let(mut pair,mut wide)=(PairKeyedRows(Vec::with_capacity(count+spare)),WideCoreRows(Vec::with_capacity(count+spare)));
            for x in legacy.iter().rev(){pair.push_row(x.u,x.v,x.child,x.first_edge);wide.push_row(x.u,x.v,x.child,x.first_edge);}
            legacy.sort_by_key(|x|(x.u,x.v));
            let mut trees=[SpTree::default(),SpTree::default(),SpTree::default()];
            for tree in &mut trees{push_macro(tree,SP_KIND_SERIES,17,29,&[high,high+1]);}
            let expected=group_reference(&mut trees[0],legacy);
            let pair=pair.into_grouped(&mut trees[1]);let wide=wide.into_grouped(&mut trees[2]);
            assert_eq!(group_signature(&trees[1],&pair),group_signature(&trees[0],&expected));
            assert_eq!(group_signature(&trees[2],&wide),group_signature(&trees[0],&expected));
            assert_eq!(pair.capacity(),pair.len());
        }}
    }

    struct TestEdges{ends:Vec<(u64,u64)>,ids:Vec<u64>}
    impl super::DirectEdges for TestEdges{
        fn len(&self)->usize{self.ends.len()}
        fn endpoint(&self,i:usize)->Option<(u64,u64)>{self.ends.get(i).copied()}
        fn original_edge_id(&self,i:usize)->super::EdgeId{super::EdgeId(self.ids[i])}
    }
    impl TestEdges{fn copy(&self)->Self{TestEdges{ends:self.ends.clone(),ids:self.ids.clone()}}}
    struct SplitMix(u64);
    impl SplitMix{
        fn next(&mut self)->u64{
            self.0=self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);let mut z=self.0;
            z=(z^(z>>30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);z=(z^(z>>27)).wrapping_mul(0x94d0_49bb_1331_11eb);z^(z>>31)
        }
        fn below(&mut self,n:u64)->u64{((self.next() as u128*n as u128)>>64) as u64}
        fn shuffle<T>(&mut self,v:&mut [T]){for i in (1..v.len()).rev(){v.swap(i,self.below(i as u64+1) as usize);}}
    }
    // All fields of the result as words, including the padding bytes of each merged node
    fn tree_words(result:&Option<super::CompressionResult>)->Vec<u64>{
        let Some(r)=result else{return vec![u64::MAX]};
        let(t,s)=(&r.tree,&r.tree.stats);
        let mut w=vec![r.success as u64,r.error_message.map_or(0,|m|m.len() as u64+1),s.input_nodes,s.input_edges,s.core_nodes,
            s.core_edges_count,s.macro_count,s.macro_series,s.macro_parallel,s.series_reductions,s.parallel_reductions,
            s.iterations,s.fully_sp_reducible as u64,t.macros.len() as u64];
        for m in &t.macros{w.extend([u64::from_le_bytes([m.kind,m._pad[0],m._pad[1],m._pad[2],0,0,0,0]),m.left,m.right,m.children_offset,m.children_count]);}
        w.push(t.children.len() as u64);w.extend_from_slice(&t.children);
        w.push(t.core_edges.len() as u64);for e in &t.core_edges{w.extend([e.u,e.v,e.child]);}
        w.push(t.core_nodes.len() as u64);w.extend(t.core_nodes.iter().map(|n|n.0));
        w.push(t.input_endpoints.len() as u64);for p in &t.input_endpoints{w.extend(p);}
        w
    }
    // random multigraphs with multi edges, loops, closed chains and a few bad inputs
    fn random_direct_case(rng:&mut SplitMix)->(u64,TestEdges,Vec<u8>){
        let k=1+rng.below(8);
        let mut ends=Vec::new();let mut contractible=vec![0u8;k as usize];
        for _ in 0..1+rng.below(14){
            let a=rng.below(k);let b=if rng.below(10)==0{a}else{rng.below(k)};
            let len=[0,0,0,0,1,1,1,2,2,3+rng.below(3)][rng.below(10) as usize];
            let mut prev=a;
            for _ in 0..len{let c=contractible.len() as u64;contractible.push((rng.below(12)!=0) as u8);ends.push((prev,c));prev=c;}
            ends.push((prev,b));
        }
        let used=contractible.len() as u64;
        match rng.below(40){
            0=>{let l=2+rng.below(3);for i in 0..l{contractible.push(1);ends.push((used+i,used+(i+1)%l));}}
            1=>contractible[rng.below(used) as usize]=1,
            2=>{let c=rng.below(used);ends.push((c,c));}
            3=>ends.push((rng.below(used),used+5)),
            _=>{}
        }
        let n=contractible.len() as u64+rng.below(3);
        contractible.resize(n as usize,0);
        let mut perm:Vec<u64>=(0..n).collect();rng.shuffle(&mut perm);
        let mut relabeled=vec![0u8;n as usize];
        for old in 0..n as usize{relabeled[perm[old] as usize]=contractible[old];}
        for e in &mut ends{
            let map=|x:u64|if x<n{perm[x as usize]}else{x};
            *e=if rng.below(2)==0{(map(e.0),map(e.1))}else{(map(e.1),map(e.0))};
        }
        rng.shuffle(&mut ends);
        let m=ends.len() as u64;
        let ids=match rng.below(5){
            0=>(0..m).collect(),
            1=>(0..m).map(|i|u64::from(u32::MAX)-3+i).collect(),
            2=>(0..m).map(|i|(1u64<<32)+1+i).collect(),
            3=>(0..m).map(|i|4_512_088_220-7+i).collect(),
            _=>{let mut ids:Vec<u64>=(0..m).map(|i|(rng.next()>>2)&!0xff|i).collect();rng.shuffle(&mut ids);ids}
        };
        (n,TestEdges{ends,ids},relabeled)
    }

    #[test]
    fn pair_lane_matches_wide_lane_on_random_graphs(){
        use super::*;
        let mut rng=SplitMix(0x5eed_d1ec_7000_0001);
        let(mut some,mut parallel,mut series,mut loops)=(0,0,0,0);
        for case in 0..20_000{
            let(n,edges,contractible)=random_direct_case(&mut rng);
            let wide=try_compress_degree2_direct_rows::<_,WideCoreRows>(n,edges.copy(),&contractible);
            let pair=try_compress_degree2_direct_rows::<_,PairKeyedRows>(n,edges.copy(),&contractible);
            assert_eq!(tree_words(&pair),tree_words(&wide),"case {case}");
            assert_eq!(tree_words(&try_compress_degree2_direct_impl(n,edges,&contractible)),tree_words(&wide),"case {case}");
            if let Some(r)=&pair{
                some+=1;parallel+=(r.tree.stats.parallel_reductions>0) as u32;series+=(r.tree.stats.series_reductions>0) as u32;
                loops+=r.tree.core_edges.iter().any(|e|e.u==e.v) as u32;
            }
        }
        assert!(some>15_000&&parallel>5_000&&series>10_000&&loops>2_000,"{some} {parallel} {series} {loops}");
    }

    // the arrays come from calloc and few nodes are touched, so 2^32 node inputs stay small
    #[test]
    fn direct_lanes_split_at_two_pow_32_nodes_with_large_edge_ids(){
        use super::*;
        for n in [1u64<<32,(1u64<<32)+1]{
            let a=n-1;let(b,c,z)=(a-1,a-2,0);let mids=[a-3,a-4,a-5];
            let mut contractible=vec![0u8;n as usize];
            for m in mids{contractible[m as usize]=1;}
            let ends=vec![(a,mids[0]),(mids[0],b),(a,b),(b,mids[1]),(mids[1],a),(a,a),(c,mids[2]),(mids[2],a),(z,a),(z,b),(z,c),(c,b)];
            let ids:Vec<u64>=(0..ends.len() as u64).map(|i|(1u64<<40)+(i*7%12)).collect();
            let edges=TestEdges{ends,ids};
            let wide=try_compress_degree2_direct_rows::<_,WideCoreRows>(n,edges.copy(),&contractible);
            let dispatched=try_compress_degree2_direct_impl(n,edges.copy(),&contractible);
            assert_eq!(tree_words(&dispatched),tree_words(&wide));
            if n<=PAIR_KEY_NODE_LIMIT{
                let pair=try_compress_degree2_direct_rows::<_,PairKeyedRows>(n,edges.copy(),&contractible);
                assert_eq!(tree_words(&pair),tree_words(&wide));
            }
            let tree=&dispatched.unwrap().tree;
            let rows:Vec<_>=tree.core_edges.iter().map(|e|(e.u,e.v,child_is_macro(e.child))).collect();
            assert_eq!(rows,[(z,c,false),(z,b,false),(z,a,false),(c,b,false),(c,a,true),(b,a,true),(a,a,false)]);
            let bundle=tree.macros[crate::sp_compress::wide::child_as_macro(tree.core_edges[5].child) as usize];
            assert_eq!((bundle.kind,bundle.left,bundle.right,bundle.children_count),(SP_KIND_PARALLEL,b,a,3));
            let off=bundle.children_offset as usize;
            assert_eq!(tree.children[off],(1u64<<40)+2*7%12);
            assert_eq!(tree.core_nodes.iter().map(|n|n.0).collect::<Vec<_>>(),[z,c,b,a]);
        }
    }

    // reference copy of the contraction with a separate list, to test the in place one
    fn fbrq_reference(tree:&mut super::SpTree,edges:Vec<super::CoreEdge>,n:usize,group_parallel:bool)->Vec<super::CoreEdge>{
        use super::*;
        if edges.len()<=1||n==0{return edges;}
        let mut degree=vec![0u8;n];let mut degree_two=0usize;
        for e in &edges{
            if e.u==e.v{continue;}
            let(u,v)=(e.u as usize,e.v as usize);
            if u>=n||v>=n{return edges;}
            for node in [u,v]{match degree[node]{0=>degree[node]=1,1=>{degree[node]=2;degree_two+=1;}2=>{degree[node]=3;degree_two-=1;}_=>{}}}
        }
        if degree_two==0{return maybe_fbrq_group_parallel(tree,edges,group_parallel);}
        let mut incidents=IncidentMap::new(n,edges.len());
        for(eid,e)in edges.iter().enumerate(){
            if e.u==e.v{continue;}
            if degree[e.u as usize]==2&&incidents.add(e.u,eid as u64).is_none(){return edges;}
            if degree[e.v as usize]==2&&incidents.add(e.v,eid as u64).is_none(){return edges;}
        }
        let mut visited=vec![0u64;edges.len().div_ceil(64)];let mut quotient=Vec::with_capacity(edges.len());let mut path=Vec::new();
        for start_eid in 0..edges.len(){
            if edge_marked(start_eid,&visited){continue;}
            let e=edges[start_eid];
            if e.u==e.v{mark_edge(start_eid,&mut visited);quotient.push(e);continue;}
            let(du,dv)=(degree[e.u as usize],degree[e.v as usize]);
            if du!=2&&dv!=2{mark_edge(start_eid,&mut visited);quotient.push(e);continue;}
            if du==2&&dv==2{continue;}
            let(start,mut curr)=if du!=2&&dv==2{(e.u,e.v)}else{(e.v,e.u)};
            let mut curr_eid=start_eid as u64;path.clear();let mut valid=true;
            mark_edge(start_eid,&mut visited);path.push(start_eid);
            while degree[curr as usize]==2{
                let Some(next_eid)=incidents.other(curr,curr_eid) else{valid=false;break};
                let next_idx=next_eid as usize;
                if next_idx>=edges.len()||edge_marked(next_idx,&visited){valid=false;break;}
                mark_edge(next_idx,&mut visited);path.push(next_idx);
                let ne=edges[next_idx];
                curr=if ne.u==curr{ne.v}else if ne.v==curr{ne.u}else{valid=false;break};
                curr_eid=next_eid;
                if curr==start{valid=false;break;}
            }
            if valid&&path.len()>=2&&degree[curr as usize]!=2&&curr!=start{
                let(mut left,mut right)=(start,curr);
                let mut chain:Vec<ChildRef>=path.iter().map(|&eid|edges[eid].child).collect();
                if left>right{chain.reverse();std::mem::swap(&mut left,&mut right);}
                let child=push_macro(tree,SP_KIND_SERIES,left,right,&chain);
                quotient.push(CoreEdge{u:left,v:right,child});
                tree.stats.series_reductions=tree.stats.series_reductions.saturating_add((chain.len()-1) as u64);
            }else{for &eid in &path{quotient.push(edges[eid]);}}
        }
        for eid in 0..edges.len(){if !edge_marked(eid,&visited){mark_edge(eid,&mut visited);quotient.push(edges[eid]);}}
        maybe_fbrq_group_parallel(tree,quotient,group_parallel)
    }
    fn rows(pairs:&[(u64,u64)])->Vec<super::CoreEdge>{
        pairs.iter().enumerate().map(|(i,&(u,v))|super::CoreEdge{u,v,child:(1u64<<40)+i as u64}).collect()
    }
    fn fbrq_both(pairs:&[(u64,u64)],n:usize,group_parallel:bool)->(super::SpTree,Vec<super::CoreEdge>){
        let(mut expected_tree,mut actual_tree)=(super::SpTree::default(),super::SpTree::default());
        let expected=fbrq_reference(&mut expected_tree,rows(pairs),n,group_parallel);
        let actual=super::fbrq_contract_residual_degree2(&mut actual_tree,rows(pairs),n,group_parallel);
        assert_eq!(group_signature(&actual_tree,&actual),group_signature(&expected_tree,&expected));
        (actual_tree,actual)
    }
    fn flat(edges:&[super::CoreEdge])->Vec<(u64,u64,u64)>{edges.iter().map(|e|(e.u,e.v,e.child)).collect()}

    // the same tests as in direct.rs, run on the 64 bit reducer
    #[test]
    fn fbrq_residual_fixtures_match_the_narrow_reducer(){
        use super::*;
        let e=|i:u64|(1u64<<40)+i;
        let(tree,out)=fbrq_both(&[(0,1),(1,2),(2,3)],4,false);
        assert_eq!(flat(&out),[(0,3,make_child_macro(0))]);
        assert_eq!((tree.macros[0].kind,tree.macros[0].left,tree.macros[0].right,tree.macros[0].children_count),(SP_KIND_SERIES,0,3,3));
        let(tree,out)=fbrq_both(&[(0,1),(1,2),(2,0)],3,false);
        assert_eq!(flat(&out),[(0,1,e(0)),(1,2,e(1)),(2,0,e(2))]);
        assert!(tree.macros.is_empty());
        let(tree,out)=fbrq_both(&[(3,2),(2,1),(1,0)],4,false);
        assert_eq!(flat(&out),[(0,3,make_child_macro(0))]);
        assert_eq!(tree.children,[e(2),e(1),e(0)]);
        let(tree,out)=fbrq_both(&[(0,1),(0,1)],2,true);
        assert_eq!(flat(&out),[(0,1,make_child_macro(0))]);
        assert_eq!((tree.macros[0].kind,tree.macros[0].children_count),(SP_KIND_PARALLEL,2));
    }

    // each mode, with the expected output worked out by hand
    #[test]
    fn fbrq_in_place_modes_keep_the_legacy_order(){
        use super::*;
        let e=|i:u64|(1u64<<40)+i;
        // A path is merged in place, then a cycle has a row before its start,
        // so the code must switch to the separate list
        let(_,out)=fbrq_both(&[(1,2),(0,5),(5,6),(0,1),(0,2),(0,7),(0,8),(8,8)],9,false);
        assert_eq!(flat(&out),[(0,6,make_child_macro(0)),(0,1,e(3)),(1,2,e(0)),(0,2,e(4)),(0,7,e(5)),(0,8,e(6)),(8,8,e(7))]);
        // A cycle 3, 4, 5 that is not reached before the emitted rows is rebuilt
        let(tree,out)=fbrq_both(&[(3,4),(0,9),(4,5),(9,1),(5,3),(0,1),(0,2),(2,1)],10,false);
        assert_eq!(flat(&out),[(0,1,make_child_macro(0)),(0,1,e(5)),(0,1,make_child_macro(1)),(3,4,e(0)),(4,5,e(2)),(5,3,e(4))]);
        assert_eq!(tree.children,[e(1),e(3),e(6),e(7)]);
        // A cycle after all output rows stays in place
        let(_,out)=fbrq_both(&[(0,9),(9,1),(0,1),(0,2),(2,1),(3,4),(4,5),(5,3)],10,false);
        assert_eq!(flat(&out),[(0,1,make_child_macro(0)),(0,1,e(2)),(0,1,make_child_macro(1)),(3,4,e(5)),(4,5,e(6)),(5,3,e(7))]);
        // inner rows below the start row are deleted in place
        let(_,out)=fbrq_both(&[(8,9),(0,1),(0,9),(8,1),(0,2),(1,2),(2,3)],10,false);
        assert_eq!(flat(&out),[(0,1,e(1)),(0,1,make_child_macro(0)),(0,2,e(4)),(1,2,e(5)),(2,3,e(6))]);
    }

    #[test]
    fn fbrq_in_place_matches_the_legacy_quotient_on_random_rows(){
        use super::*;
        let mut rng=SplitMix(0xfb7a_0000_0000_0001);
        for case in 0..20_000{
            let mut pairs:Vec<(u64,u64)>=Vec::new();
            let mut n:u64;
            if rng.below(3)==0{
                n=1+rng.below(14);
                for _ in 0..rng.below(18){let u=rng.below(n);pairs.push((u,if rng.below(10)==0{u}else{rng.below(n)}));}
            }else{
                let anchors=1+rng.below(4);n=anchors;
                for _ in 0..1+rng.below(6){
                    match rng.below(8){
                        0|1|2=>{let(a,b)=(rng.below(anchors),rng.below(anchors));let mut prev=a;
                            for _ in 1..1+rng.below(5){pairs.push((prev,n));prev=n;n+=1;}pairs.push((prev,b));}
                        3=>{let l=2+rng.below(4);for i in 0..l{pairs.push((n+i,n+(i+1)%l));}n+=l;}
                        4=>{let mut prev=rng.below(anchors);for _ in 0..1+rng.below(4){pairs.push((prev,n));prev=n;n+=1;}}
                        5=>{let a=rng.below(anchors);pairs.push((a,a));}
                        _=>pairs.push((rng.below(anchors),rng.below(anchors))),
                    }
                }
                n+=rng.below(3);
                let mut perm:Vec<u64>=(0..n).collect();rng.shuffle(&mut perm);
                for p in &mut pairs{*p=(perm[p.0 as usize],perm[p.1 as usize]);}
            }
            if rng.below(30)==0&&n>0{pairs.push((rng.below(n),n+rng.below(2)));}
            rng.shuffle(&mut pairs);
            let edges:Vec<CoreEdge>=pairs.iter().map(|&(a,b)|{
                let(u,v)=if rng.below(2)==0{(a,b)}else{(b,a)};
                CoreEdge{u,v,child:if rng.below(3)==0{make_child_macro(rng.below(8))}else{rng.next()>>1}}
            }).collect();
            let group_parallel=rng.below(4)==0;
            let(mut expected_tree,mut actual_tree)=(SpTree::default(),SpTree::default());
            for tree in [&mut expected_tree,&mut actual_tree]{push_macro(tree,SP_KIND_SERIES,3,4,&[7,8]);}
            let expected=fbrq_reference(&mut expected_tree,edges.clone(),n as usize,group_parallel);
            let actual=fbrq_contract_residual_degree2(&mut actual_tree,edges,n as usize,group_parallel);
            assert_eq!(group_signature(&actual_tree,&actual),group_signature(&expected_tree,&expected),"case {case}");
        }
    }

}
