use crate::sp_compress::wide::{
    make_child_edge, make_child_macro, ChildRef, CompressionResult, CoreEdge, SpNode, SpTree,
    SP_KIND_PARALLEL, SP_KIND_SERIES,
};
use crate::wide::{EdgeId, NodeId};

#[derive(Clone, Copy, Default)]
struct CoreItem {
    u: u64,
    v: u64,
    child: ChildRef,
    first_edge: u64,
    child_sort_kind: u8,
}

fn bucket_sort_core_items_by_pair(items: &mut [CoreItem]) {
    items.sort_unstable_by_key(|item| (item.u, item.v));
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

struct IndexedEdges<'a> {
    src: &'a [u64],
    dst: &'a [u64],
}

impl DirectEdges for IndexedEdges<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.src.len()
    }

    #[inline]
    fn endpoint(&self, i: usize) -> Option<(u64, u64)> {
        Some((self.src[i], self.dst[i]))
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

struct SelectedIndexedEdges<'a> {
    src: &'a [u64],
    dst: &'a [u64],
    selection: EdgeSelection<'a>,
}

impl DirectEdges for SelectedIndexedEdges<'_> {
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
        Some((*self.src.get(edge_id)?, *self.dst.get(edge_id)?))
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
    let mut core_items: Vec<CoreItem> = Vec::new();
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
            core_items.push(CoreItem {
                u,
                v,
                child: make_child_edge(original_edge_id),
                first_edge: original_edge_id.0,
                child_sort_kind: 0,
            });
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
                let (child, first_edge, child_sort_kind) =
                    make_path_child(&mut tree, start, next, &mut path_children);
                let (a, b) = ordered_pair(start, next);
                core_items.push(CoreItem {
                    u: a,
                    v: b,
                    child,
                    first_edge,
                    child_sort_kind,
                });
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
    bucket_sort_core_items_by_pair(&mut core_items);

    let mut grouped: Vec<CoreEdge> = Vec::with_capacity(core_items.len());
    let mut i = 0;
    while i < core_items.len() {
        let u = core_items[i].u;
        let v = core_items[i].v;
        let mut j = i + 1;
        while j < core_items.len() && core_items[j].u == u && core_items[j].v == v {
            j += 1;
        }
        if j - i >= 2 {
            core_items[i..j]
                .sort_unstable_by_key(|item| (item.child_sort_kind, item.first_edge, item.child));
        }
        if u != v && j - i >= 2 {
            let child = push_parallel_macro(&mut tree, u, v, &core_items[i..j]);
            grouped.push(CoreEdge { u, v, child });
            tree.stats.parallel_reductions += (j - i - 1) as u64;
        } else {
            for item in &core_items[i..j] {
                grouped.push(CoreEdge {
                    u: item.u,
                    v: item.v,
                    child: item.child,
                });
            }
        }
        i = j;
    }
    grouped = fbrq_contract_residual_degree2(&mut tree, grouped, n, false);

    let mut core_node_bits = vec![0u64; n.div_ceil(64)];
    for edge in &grouped {
        let u_idx = edge.u as usize;
        core_node_bits[u_idx >> 6] |= 1u64 << (u_idx & 63);
        if edge.u != edge.v {
            let v_idx = edge.v as usize;
            core_node_bits[v_idx >> 6] |= 1u64 << (v_idx & 63);
        }
    }
    tree.core_nodes
        .reserve(grouped.len().saturating_mul(2).min(n));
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
    let mut quotient: Vec<CoreEdge> = Vec::with_capacity(edges.len());
    let mut path: Vec<usize> = Vec::with_capacity(64);
    let mut chain_children: Vec<ChildRef> = Vec::with_capacity(64);

    for start_eid in 0..edges.len() {
        if edge_marked(start_eid, &visited) {
            continue;
        }
        let e = edges[start_eid];
        if e.u == e.v {
            mark_edge(start_eid, &mut visited);
            quotient.push(e);
            continue;
        }

        let du = degree[e.u as usize];
        let dv = degree[e.v as usize];
        if du != 2 && dv != 2 {
            mark_edge(start_eid, &mut visited);
            quotient.push(e);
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
            quotient.push(CoreEdge {
                u: left,
                v: right,
                child,
            });
            tree.stats.series_reductions = tree
                .stats
                .series_reductions
                .saturating_add((chain_children.len() - 1) as u64);
        } else {
            for &eid in &path {
                quotient.push(edges[eid]);
            }
        }
    }

    for eid in 0..edges.len() {
        if edge_marked(eid, &visited) {
            continue;
        }
        mark_edge(eid, &mut visited);
        let e = edges[eid];
        quotient.push(e);
    }

    maybe_fbrq_group_parallel(tree, quotient, group_parallel)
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

fn make_path_child(
    tree: &mut SpTree,
    mut left: u64,
    mut right: u64,
    children: &mut [ChildRef],
) -> (ChildRef, u64, u8) {
    if children.len() == 1 {
        let child = children[0];
        return (child, child, 0);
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
    (child, first_edge, SP_KIND_SERIES)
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

fn push_parallel_macro(
    tree: &mut SpTree,
    left: u64,
    right: u64,
    children: &[CoreItem],
) -> ChildRef {
    let off = tree.children.len() as u64;
    tree.children.extend(children.iter().map(|item| item.child));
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
}
