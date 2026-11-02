use crate::sp_compress::types::{
    child_as_edge, make_child_edge, make_child_macro, ChildRef, CompressionResult, CoreEdge,
    InputEdge, SpNode, SpTree, SP_KIND_PARALLEL, SP_KIND_SERIES,
};
use crate::{EdgeId, NodeId};

#[derive(Clone, Copy, Default)]
struct CoreItem {
    u: u32,
    v: u32,
    child: ChildRef,
    first_edge: u32,
    child_sort_kind: u8,
}

fn bucket_sort_core_items_by_pair(items: &mut [CoreItem]) {
    items.sort_unstable_by_key(|item| ((item.u as u64) << 32) | item.v as u64);
}

fn bucket_sort_core_edges_by_pair(edges: &mut [CoreEdge]) {
    edges.sort_unstable_by_key(|e| ((e.u as u64) << 32) | e.v as u64);
}

enum IncidentMap {
    Inline {
        inc0: [u32; 16],
        inc1: [u32; 16],
        touched: [u32; 16],
        touched_len: usize,
    },
    Dense {
        inc0: Vec<u32>,
        inc1: Vec<u32>,
        touched: Vec<u32>,
    },
    Sparse(SparseIncidentMap),
}

impl IncidentMap {
    fn new(n_nodes: usize, n_edges: usize) -> Self {
        const MIN_DENSE_NODES: usize = 4096;
        const MAX_DENSE_EDGE_OVERHEAD: usize = 3;

        if n_nodes <= 16 {
            return Self::Inline {
                inc0: [u32::MAX; 16],
                inc1: [u32::MAX; 16],
                touched: [u32::MAX; 16],
                touched_len: 0,
            };
        }

        let dense_limit = n_edges.saturating_mul(MAX_DENSE_EDGE_OVERHEAD);
        if n_nodes <= MIN_DENSE_NODES || n_nodes <= dense_limit {
            return Self::Dense {
                inc0: vec![u32::MAX; n_nodes],
                inc1: vec![u32::MAX; n_nodes],
                touched: Vec::with_capacity(n_nodes.min(n_edges)),
            };
        }

        Self::Sparse(SparseIncidentMap::new(n_edges))
    }

    #[inline]
    fn add(&mut self, v: u32, edge: u32) -> Option<()> {
        match self {
            Self::Inline {
                inc0,
                inc1,
                touched,
                touched_len,
            } => {
                let idx = v as usize;
                if inc0[idx] == u32::MAX {
                    inc0[idx] = edge;
                    touched[*touched_len] = v;
                    *touched_len += 1;
                    Some(())
                } else if inc1[idx] == u32::MAX {
                    inc1[idx] = edge;
                    Some(())
                } else {
                    None
                }
            }
            Self::Dense {
                inc0,
                inc1,
                touched,
            } => {
                let idx = v as usize;
                if inc0[idx] == u32::MAX {
                    inc0[idx] = edge;
                    touched.push(v);
                    Some(())
                } else if inc1[idx] == u32::MAX {
                    inc1[idx] = edge;
                    Some(())
                } else {
                    None
                }
            }
            Self::Sparse(map) => map.add(v, edge),
        }
    }

    #[inline]
    fn other(&self, v: u32, edge: u32) -> Option<u32> {
        match self {
            Self::Inline { inc0, inc1, .. } => {
                other_contractible_edge_dense(v as usize, edge, inc0, inc1)
            }
            Self::Dense { inc0, inc1, .. } => {
                other_contractible_edge_dense(v as usize, edge, inc0, inc1)
            }
            Self::Sparse(map) => map.other(v, edge),
        }
    }

    fn all_touched_have_two_incidents(&self) -> bool {
        match self {
            Self::Inline {
                inc0,
                inc1,
                touched,
                touched_len,
            } => touched[..*touched_len]
                .iter()
                .all(|&v| inc0[v as usize] != u32::MAX && inc1[v as usize] != u32::MAX),
            Self::Dense {
                inc0,
                inc1,
                touched,
            } => touched
                .iter()
                .all(|&v| inc0[v as usize] != u32::MAX && inc1[v as usize] != u32::MAX),
            Self::Sparse(map) => map.all_touched_have_two_incidents(),
        }
    }

    fn touched_count(&self) -> usize {
        match self {
            Self::Inline { touched_len, .. } => *touched_len,
            Self::Dense { touched, .. } => touched.len(),
            Self::Sparse(map) => map.touched.len(),
        }
    }
}

struct TinyVec<T: Copy + Default, const N: usize> {
    inline: [T; N],
    len: usize,
    heap: Option<Vec<T>>,
}

impl<T: Copy + Default, const N: usize> TinyVec<T, N> {
    fn new() -> Self {
        Self {
            inline: [T::default(); N],
            len: 0,
            heap: None,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
        if let Some(heap) = &mut self.heap {
            heap.clear();
        }
    }

    #[inline]
    fn push(&mut self, value: T) {
        if let Some(heap) = &mut self.heap {
            heap.push(value);
        } else if self.len < N {
            self.inline[self.len] = value;
            self.len += 1;
        } else {
            let mut heap = Vec::with_capacity(N.saturating_mul(2).saturating_add(1));
            heap.extend_from_slice(&self.inline);
            heap.push(value);
            self.heap = Some(heap);
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.heap {
            Some(heap) => heap.as_mut_slice(),
            None => &mut self.inline[..self.len],
        }
    }
}

enum EdgeMarks {
    Inline(u64),
    Heap(Vec<u64>),
}

impl EdgeMarks {
    fn new(n_edges: usize) -> Self {
        if n_edges <= 64 {
            Self::Inline(0)
        } else {
            Self::Heap(vec![0; n_edges.div_ceil(64)])
        }
    }

    #[inline]
    fn contains(&self, edge: usize) -> bool {
        match self {
            Self::Inline(bits) => (*bits & (1u64 << edge)) != 0,
            Self::Heap(words) => edge_marked(edge, words),
        }
    }

    #[inline]
    fn insert(&mut self, edge: usize) {
        match self {
            Self::Inline(bits) => *bits |= 1u64 << edge,
            Self::Heap(words) => mark_edge(edge, words),
        }
    }
}

struct SparseIncidentMap {
    keys: Vec<u32>,
    inc0: Vec<u32>,
    inc1: Vec<u32>,
    touched: Vec<u32>,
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
            keys: vec![u32::MAX; cap],
            inc0: vec![u32::MAX; cap],
            inc1: vec![u32::MAX; cap],
            touched: Vec::new(),
            len: 0,
            mask: cap - 1,
        }
    }

    #[inline(always)]
    fn hash_u32(mut x: u32) -> usize {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^= x >> 16;
        x as usize
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len() * 2;
        let old_keys = std::mem::replace(&mut self.keys, vec![u32::MAX; new_cap]);
        let old_inc0 = std::mem::replace(&mut self.inc0, vec![u32::MAX; new_cap]);
        let old_inc1 = std::mem::replace(&mut self.inc1, vec![u32::MAX; new_cap]);
        self.mask = new_cap - 1;

        for (i, &key) in old_keys.iter().enumerate() {
            if key == u32::MAX {
                continue;
            }
            let slot = self.find_slot_for_insert(key);
            self.keys[slot] = key;
            self.inc0[slot] = old_inc0[i];
            self.inc1[slot] = old_inc1[i];
        }
    }

    #[inline]
    fn find_slot_for_insert(&self, key: u32) -> usize {
        let mut slot = Self::hash_u32(key) & self.mask;
        while self.keys[slot] != u32::MAX {
            slot = (slot + 1) & self.mask;
        }
        slot
    }

    #[inline]
    fn find_existing_slot(&self, key: u32) -> Option<usize> {
        let mut slot = Self::hash_u32(key) & self.mask;
        loop {
            let stored = self.keys[slot];
            if stored == key {
                return Some(slot);
            }
            if stored == u32::MAX {
                return None;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    fn slot_or_insert(&mut self, key: u32) -> usize {
        if let Some(slot) = self.find_existing_slot(key) {
            return slot;
        }
        if (self.len + 1) * 2 > self.keys.len() {
            self.grow();
        }
        let slot = self.find_slot_for_insert(key);
        self.keys[slot] = key;
        self.len += 1;
        self.touched.push(key);
        slot
    }

    fn add(&mut self, v: u32, edge: u32) -> Option<()> {
        let slot = self.slot_or_insert(v);
        if self.inc0[slot] == u32::MAX {
            self.inc0[slot] = edge;
            Some(())
        } else if self.inc1[slot] == u32::MAX {
            self.inc1[slot] = edge;
            Some(())
        } else {
            None
        }
    }

    fn other(&self, v: u32, edge: u32) -> Option<u32> {
        let slot = self.find_existing_slot(v)?;
        let a = self.inc0[slot];
        let b = self.inc1[slot];
        if a == edge && b != u32::MAX {
            Some(b)
        } else if b == edge && a != u32::MAX {
            Some(a)
        } else {
            None
        }
    }

    fn all_touched_have_two_incidents(&self) -> bool {
        self.touched.iter().all(|&v| {
            let slot = self
                .find_existing_slot(v)
                .expect("touched sparse incident node missing");
            self.inc0[slot] != u32::MAX && self.inc1[slot] != u32::MAX
        })
    }
}

trait DirectEdges {
    fn len(&self) -> usize;
    fn endpoint(&self, i: usize) -> (u32, u32);
    fn original_edge_id(&self, i: usize) -> EdgeId;
}

struct GraphEdges<'a> {
    graph: &'a crate::Graph,
}

impl DirectEdges for GraphEdges<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.graph.num_edges()
    }

    #[inline]
    fn endpoint(&self, i: usize) -> (u32, u32) {
        let edge = self.graph.edge(EdgeId(i as u32));
        (edge.src.0, edge.dst.0)
    }

    #[inline]
    fn original_edge_id(&self, i: usize) -> EdgeId {
        EdgeId(i as u32)
    }
}

struct IndexedEdges<'a> {
    src: &'a [u32],
    dst: &'a [u32],
}

impl DirectEdges for IndexedEdges<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.src.len()
    }

    #[inline]
    fn endpoint(&self, i: usize) -> (u32, u32) {
        (self.src[i], self.dst[i])
    }

    #[inline]
    fn original_edge_id(&self, i: usize) -> EdgeId {
        EdgeId(i as u32)
    }
}

struct BorrowedInputEdges<'a> {
    edges: &'a [InputEdge],
}

impl DirectEdges for BorrowedInputEdges<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.edges.len()
    }

    #[inline]
    fn endpoint(&self, i: usize) -> (u32, u32) {
        let edge = self.edges[i];
        (edge.u.0, edge.v.0)
    }

    #[inline]
    fn original_edge_id(&self, i: usize) -> EdgeId {
        self.edges[i].original_edge_id
    }
}

pub(crate) fn try_compress_degree2_direct_indexed(
    n_nodes: u32,
    src: &[u32],
    dst: &[u32],
    contractible: &[u8],
) -> Option<CompressionResult> {
    if src.len() != dst.len() {
        return None;
    }
    try_compress_degree2_direct_exact(
        n_nodes,
        IndexedEdges { src, dst },
        contractible,
        false,
    )
}

/// Fast path that walks each degree two chain once and groups edges once.
/// A block of only degree two nodes becomes one cycle, closed at its smallest real edge.
pub(crate) fn try_compress_degree2_direct_input_edges(
    n_nodes: u32,
    input_edges: &[InputEdge],
    contractible: &[u8],
) -> Option<CompressionResult> {
    let mut result = try_compress_degree2_direct_exact(
        n_nodes,
        BorrowedInputEdges { edges: input_edges },
        contractible,
        true,
    )?;
    // The query structure (LogicalPlan) needs the input endpoints.
    // The later conversion moves this array without copying
    result.tree.set_input_edges(input_edges);
    Some(result)
}

fn try_compress_degree2_direct_exact<E: DirectEdges>(
    n_nodes: u32,
    input_edges: E,
    contractible: &[u8],
    close_degree_two_cycle: bool,
) -> Option<CompressionResult> {
    let profile = std::env::var_os("BF_PROFILE_SP_COMPRESS").is_some()
        && input_edges.len() > 1_000_000;
    let profile_t0 = if profile { Some(std::time::Instant::now()) } else { None };
    if profile {
        eprintln!(
            "[spcompress-profile] direct_exact_start nodes={} edges={}",
            n_nodes,
            input_edges.len(),
        );
    }
    let n = n_nodes as usize;
    if contractible.len() < n {
        return None;
    }
    let mut degree = vec![0u32; n];
    for i in 0..input_edges.len() {
        let (u_raw, v_raw) = input_edges.endpoint(i);
        let u = u_raw as usize;
        let v = v_raw as usize;
        if u >= n || v >= n {
            return None;
        }
        if u == v {
            if contractible[u] != 0 {
                return None;
            }
            degree[u] = degree[u].saturating_add(2);
        } else {
            degree[u] = degree[u].saturating_add(1);
            degree[v] = degree[v].saturating_add(1);
        }
    }
    if profile {
        if let Some(t) = profile_t0 {
            eprintln!("[spcompress-profile] degree_pass_ms={:.3}", t.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let verify_t0 = if profile { Some(std::time::Instant::now()) } else { None };
    let mut has_unmarked_incident_vertex = false;
    let mut marked_count = 0usize;
    for v in 0..n {
        let marked = contractible[v] != 0;
        // the mask may come from a bigger graph, so skip marked vertices with no edge in this block
        if degree[v] == 0 {
            continue;
        }
        if marked {
            marked_count += 1;
        }
        if (degree[v] == 2) != marked {
            return None;
        }
        has_unmarked_incident_vertex |= degree[v] != 0 && !marked;
    }
    if profile {
        if let Some(t) = verify_t0 {
            eprintln!("[spcompress-profile] verify_mask_ms={:.3}", t.elapsed().as_secs_f64() * 1000.0);
        }
    }
    if input_edges.len() != 0 && !has_unmarked_incident_vertex {
        if !close_degree_two_cycle || n < 2 {
            return None;
        }
        // A block where every vertex has degree two becomes one closed S cycle
        // Its smallest vertex is the pole, and the walk starts on its smallest real edge
        return compress_degree2_cycle_direct(n_nodes, input_edges, &degree);
    }
    if marked_count == 0 {
        return compress_no_contractible_direct_impl(n_nodes, input_edges);
    }
    // only contract vertices of degree two at the start, because doing more changes the snarls
    try_compress_degree2_direct_impl(
        n_nodes,
        input_edges,
        contractible,
        false,
    )
}

/// Turns one connected cycle into a single closed series group.
fn compress_degree2_cycle_direct<E: DirectEdges>(
    n_nodes: u32,
    input_edges: E,
    degree: &[u32],
) -> Option<CompressionResult> {
    let edge_count = input_edges.len();
    if edge_count < 2 || edge_count > u32::MAX as usize {
        return None;
    }
    let pole = degree.iter().position(|&value| value != 0)? as u32;
    if degree.get(pole as usize).copied() != Some(2) {
        return None;
    }

    let mut pole_edges = [usize::MAX; 2];
    let mut pole_edge_count = 0usize;
    let mut incidents = IncidentMap::new(n_nodes as usize, edge_count);
    for edge in 0..edge_count {
        let (u, v) = input_edges.endpoint(edge);
        if u == v {
            return None;
        }
        incidents.add(u, edge as u32)?;
        incidents.add(v, edge as u32)?;
        if u == pole || v == pole {
            if pole_edge_count >= pole_edges.len() {
                return None;
            }
            pole_edges[pole_edge_count] = edge;
            pole_edge_count += 1;
        }
    }
    if pole_edge_count != 2 || !incidents.all_touched_have_two_incidents() {
        return None;
    }
    pole_edges.sort_unstable_by_key(|&edge| {
        (input_edges.original_edge_id(edge).0, edge)
    });

    let mut children = Vec::with_capacity(edge_count);
    let mut visited = EdgeMarks::new(edge_count);
    let mut visited_count = 0usize;
    let mut current = pole;
    let mut current_edge = pole_edges[0] as u32;
    loop {
        let edge = current_edge as usize;
        if edge >= edge_count || visited.contains(edge) {
            return None;
        }
        visited.insert(edge);
        visited_count += 1;
        children.push(make_child_edge(input_edges.original_edge_id(edge)));

        let (u, v) = input_edges.endpoint(edge);
        let next = if u == current {
            v
        } else if v == current {
            u
        } else {
            return None;
        };
        if next == pole {
            break;
        }
        if degree.get(next as usize).copied() != Some(2) {
            return None;
        }
        let next_edge = incidents.other(next, current_edge)?;
        current = next;
        current_edge = next_edge;
    }
    if visited_count != edge_count {
        return None;
    }

    let mut tree = SpTree::default();
    tree.stats.input_nodes = n_nodes;
    tree.stats.input_edges = edge_count as u32;
    let child = push_macro(
        &mut tree,
        SP_KIND_SERIES,
        pole,
        pole,
        &children,
    );
    tree.core_nodes.push(NodeId(pole));
    tree.core_edges.push(CoreEdge {
        u: pole,
        v: pole,
        child,
    });
    tree.stats.iterations = 1;
    tree.stats.series_reductions = (edge_count - 1) as u32;
    tree.stats.fully_sp_reducible = 0;
    tree.update_stats();

    Some(CompressionResult {
        tree,
        success: true,
        error_message: None,
    })
}

/// Fast path for the Rust graph the C++ side already holds, so there is no second edge vector per block.
pub(crate) fn try_compress_degree2_direct_graph(
    graph: &crate::Graph,
    contractible: &[u8],
) -> Option<CompressionResult> {
    let n_nodes = u32::try_from(graph.num_nodes()).ok()?;
    if contractible.len() < graph.num_nodes() {
        return None;
    }
    // Only correct when compression is on (degree two nodes marked at the start).
    // Other masks return None
    let mut has_unmarked_incident_vertex = false;
    for (v, &marked) in contractible[..graph.num_nodes()].iter().enumerate() {
        let degree = graph.degree(NodeId(v as u32));
        if degree == 0 {
            continue;
        }
        if (degree == 2) != (marked != 0) {
            return None;
        }
        has_unmarked_incident_vertex |= degree != 0 && marked == 0;
    }
    // all marked means the block is one cycle, which the path builder can't handle, so give up early
    if graph.num_edges() != 0 && !has_unmarked_incident_vertex {
        return None;
    }
    compress_degree2_direct_graph_exact(graph, n_nodes, contractible)
}

fn compress_degree2_direct_graph_exact(
    graph: &crate::Graph,
    n_nodes: u32,
    contractible: &[u8],
) -> Option<CompressionResult> {
    let mut result = try_compress_degree2_direct_impl(
        n_nodes,
        GraphEdges { graph },
        contractible,
        false,
    )?;

    // count one parallel reduction per merged bucket, not per removed edge
    result.tree.stats.parallel_reductions = result.tree.stats.macro_parallel;

    Some(result)
}

fn try_compress_degree2_direct_impl<E: DirectEdges>(
    n_nodes: u32,
    input_edges: E,
    contractible: &[u8],
    contract_residual_degree2: bool,
) -> Option<CompressionResult> {
    let n = n_nodes as usize;
    if contractible.len() < n {
        return None;
    }
    if input_edges.len() > u32::MAX as usize {
        return None;
    }

    let mut tree = SpTree::default();
    tree.stats.input_nodes = n_nodes;
    tree.stats.input_edges = input_edges.len() as u32;

    let profile = std::env::var_os("BF_PROFILE_SP_COMPRESS").is_some() && input_edges.len() > 1_000_000;
    let incidents_t0 = if profile { Some(std::time::Instant::now()) } else { None };
    let mut incidents = IncidentMap::new(n, input_edges.len());
    for i in 0..input_edges.len() {
        let (u_raw, v_raw) = input_edges.endpoint(i);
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
                incidents.add(u_raw, i as u32)?;
            }
            if contractible[v] != 0 {
                incidents.add(v_raw, i as u32)?;
            }
        }
    }
    if profile {
        if let Some(t) = incidents_t0 {
            eprintln!("[spcompress-profile] incidents_build_ms={:.3} touched={}",
                      t.elapsed().as_secs_f64() * 1000.0,
                      incidents.touched_count());
        }
    }
    let incidents_verify_t0 = if profile { Some(std::time::Instant::now()) } else { None };
    if !incidents.all_touched_have_two_incidents() {
        return None;
    }
    if profile {
        if let Some(t) = incidents_verify_t0 {
            eprintln!("[spcompress-profile] incidents_verify_ms={:.3}", t.elapsed().as_secs_f64() * 1000.0);
        }
    }

    let path_t0 = if profile { Some(std::time::Instant::now()) } else { None };
    let mut visited_edges = EdgeMarks::new(input_edges.len());
    let mut visited_count = 0usize;
    let core_item_capacity = input_edges
        .len()
        .saturating_sub(incidents.touched_count())
        .max(1);
    let mut core_items: Vec<CoreItem> = Vec::with_capacity(core_item_capacity);
    let mut path_children: TinyVec<ChildRef, 16> = TinyVec::new();

    for edge_idx in 0..input_edges.len() {
        if visited_edges.contains(edge_idx) {
            continue;
        }
        let (u, v) = input_edges.endpoint(edge_idx);
        if u == v {
            visited_edges.insert(edge_idx);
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
        let mut next_edge = edge_idx as u32;
        path_children.clear();
        loop {
            let ei = next_edge as usize;
            if visited_edges.contains(ei) {
                return None;
            }
            visited_edges.insert(ei);
            visited_count += 1;
            path_children.push(make_child_edge(input_edges.original_edge_id(ei)));

            let (ie_u, ie_v) = input_edges.endpoint(ei);
            let next = if ie_u == cur {
                ie_v
            } else if ie_v == cur {
                ie_u
            } else {
                return None;
            };

            if contractible[next as usize] == 0 {
                let (child, first_edge, child_sort_kind) =
                    make_path_child(&mut tree, start, next, path_children.as_mut_slice());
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
    if profile {
        if let Some(t) = path_t0 {
            eprintln!("[spcompress-profile] path_walk_ms={:.3} core_items={}",
                      t.elapsed().as_secs_f64() * 1000.0,
                      core_items.len());
        }
    }
    let sort_t0 = if profile { Some(std::time::Instant::now()) } else { None };
    let core_items = core_items.as_mut_slice();
    bucket_sort_core_items_by_pair(core_items);
    if profile {
        if let Some(t) = sort_t0 {
            eprintln!("[spcompress-profile] core_sort_ms={:.3}", t.elapsed().as_secs_f64() * 1000.0);
        }
    }

    let group_t0 = if profile { Some(std::time::Instant::now()) } else { None };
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
            tree.stats.parallel_reductions += (j - i - 1) as u32;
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
    if profile {
        if let Some(t) = group_t0 {
            eprintln!("[spcompress-profile] group_parallel_ms={:.3} grouped={}",
                      t.elapsed().as_secs_f64() * 1000.0,
                      grouped.len());
        }
    }
    // Marked chains are done above. A rescan would wrongly contract vertices that became degree two later
    // The extra pass below is only for the indexed API
    if contract_residual_degree2 {
        grouped = fbrq_contract_residual_degree2(&mut tree, grouped, n, false);
    }

    let core_nodes_t0 = if profile { Some(std::time::Instant::now()) } else { None };
    tree.core_nodes
        .reserve(grouped.len().saturating_mul(2).min(n));
    if n <= 64 {
        let mut word = 0u64;
        for edge in &grouped {
            word |= 1u64 << edge.u;
            word |= 1u64 << edge.v;
        }
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            tree.core_nodes.push(NodeId(bit as u32));
            word &= word - 1;
        }
    } else {
        let mut core_node_bits = vec![0u64; n.div_ceil(64)];
        for edge in &grouped {
            let u_idx = edge.u as usize;
            core_node_bits[u_idx >> 6] |= 1u64 << (u_idx & 63);
            let v_idx = edge.v as usize;
            core_node_bits[v_idx >> 6] |= 1u64 << (v_idx & 63);
        }
        for (word_idx, mut word) in core_node_bits.into_iter().enumerate() {
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let node = word_idx * 64 + bit;
                if node < n {
                    tree.core_nodes.push(NodeId(node as u32));
                }
                word &= word - 1;
            }
        }
    }
    if profile {
        if let Some(t) = core_nodes_t0 {
            eprintln!("[spcompress-profile] core_nodes_ms={:.3} core_nodes={}",
                      t.elapsed().as_secs_f64() * 1000.0,
                      tree.core_nodes.len());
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


fn compress_no_contractible_direct_impl<E: DirectEdges>(
    n_nodes: u32,
    input_edges: E,
) -> Option<CompressionResult> {
    let n = n_nodes as usize;
    if input_edges.len() > u32::MAX as usize {
        return None;
    }

    let mut tree = SpTree::default();
    tree.stats.input_nodes = n_nodes;
    tree.stats.input_edges = input_edges.len() as u32;

    let profile = std::env::var_os("BF_PROFILE_SP_COMPRESS").is_some() && input_edges.len() > 1_000_000;
    let build_t0 = if profile { Some(std::time::Instant::now()) } else { None };

    let mut core_items: Vec<CoreItem> = Vec::with_capacity(input_edges.len().max(1));
    for edge_idx in 0..input_edges.len() {
        let (u_raw, v_raw) = input_edges.endpoint(edge_idx);
        if (u_raw as usize) >= n || (v_raw as usize) >= n {
            return None;
        }
        let original_edge_id = input_edges.original_edge_id(edge_idx);
        let (u, v) = ordered_pair(u_raw, v_raw);
        core_items.push(CoreItem {
            u,
            v,
            child: make_child_edge(original_edge_id),
            first_edge: original_edge_id.0,
            child_sort_kind: 0,
        });
    }
    if profile {
        if let Some(t) = build_t0 {
            eprintln!("[spcompress-profile] no_contractible_build_items_ms={:.3} core_items={}",
                      t.elapsed().as_secs_f64() * 1000.0,
                      core_items.len());
        }
    }

    let sort_t0 = if profile { Some(std::time::Instant::now()) } else { None };
    bucket_sort_core_items_by_pair(core_items.as_mut_slice());
    if profile {
        if let Some(t) = sort_t0 {
            eprintln!("[spcompress-profile] no_contractible_sort_ms={:.3}",
                      t.elapsed().as_secs_f64() * 1000.0);
        }
    }

    let group_t0 = if profile { Some(std::time::Instant::now()) } else { None };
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
            tree.stats.parallel_reductions += (j - i - 1) as u32;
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
    if profile {
        if let Some(t) = group_t0 {
            eprintln!("[spcompress-profile] no_contractible_group_ms={:.3} grouped={}",
                      t.elapsed().as_secs_f64() * 1000.0,
                      grouped.len());
        }
    }

    tree.core_nodes.reserve(grouped.len().saturating_mul(2).min(n));
    if n <= 64 {
        let mut word = 0u64;
        for edge in &grouped {
            word |= 1u64 << edge.u;
            word |= 1u64 << edge.v;
        }
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            tree.core_nodes.push(NodeId(bit as u32));
            word &= word - 1;
        }
    } else {
        let mut core_node_bits = vec![0u64; n.div_ceil(64)];
        for edge in &grouped {
            let u_idx = edge.u as usize;
            core_node_bits[u_idx >> 6] |= 1u64 << (u_idx & 63);
            let v_idx = edge.v as usize;
            core_node_bits[v_idx >> 6] |= 1u64 << (v_idx & 63);
        }
        for (word_idx, mut word) in core_node_bits.into_iter().enumerate() {
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                let node = word_idx * 64 + bit;
                if node < n {
                    tree.core_nodes.push(NodeId(node as u32));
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
    for e in &edges {
        if e.u == e.v {
            continue;
        }
        let u = e.u as usize;
        let v = e.v as usize;
        if u >= n || v >= n {
            return edges;
        }
        degree[u] = degree[u].saturating_add(1).min(3);
        degree[v] = degree[v].saturating_add(1).min(3);
    }
    if !degree.contains(&2) {
        return maybe_fbrq_group_parallel(tree, edges, group_parallel);
    }

    let mut incidents = IncidentMap::new(n, edges.len());
    for (eid, e) in edges.iter().enumerate() {
        if e.u == e.v {
            continue;
        }
        if degree[e.u as usize] == 2 && incidents.add(e.u, eid as u32).is_none() {
            return edges;
        }
        if degree[e.v as usize] == 2 && incidents.add(e.v, eid as u32).is_none() {
            return edges;
        }
    }
    if !incidents.all_touched_have_two_incidents() {
        return edges;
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
        let mut curr_eid = start_eid as u32;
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
                .saturating_add((chain_children.len() - 1) as u32);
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
                .saturating_add((j - i - 1) as u32);
        } else {
            out.extend_from_slice(&edges[i..j]);
        }
        i = j;
    }
    out
}

#[inline]
fn other_contractible_edge_dense(v: usize, edge: u32, inc0: &[u32], inc1: &[u32]) -> Option<u32> {
    let a = inc0[v];
    let b = inc1[v];
    if a == edge && b != u32::MAX {
        Some(b)
    } else if b == edge && a != u32::MAX {
        Some(a)
    } else {
        None
    }
}

#[inline]
fn ordered_pair(a: u32, b: u32) -> (u32, u32) {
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
    mut left: u32,
    mut right: u32,
    children: &mut [ChildRef],
) -> (ChildRef, u32, u8) {
    if children.len() == 1 {
        let child = children[0];
        return (child, child_as_edge(child).0, 0);
    }
    if left > right
        || (left == right
            && children.last().copied().unwrap_or(0) < children.first().copied().unwrap_or(0))
    {
        children.reverse();
        std::mem::swap(&mut left, &mut right);
    }
    let first_edge = child_as_edge(children[0]).0;
    let child = push_macro(tree, SP_KIND_SERIES, left, right, children);
    tree.stats.series_reductions += (children.len() - 1) as u32;
    (child, first_edge, SP_KIND_SERIES)
}

fn push_macro(
    tree: &mut SpTree,
    kind: u8,
    left: u32,
    right: u32,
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
    left: u32,
    right: u32,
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
    use super::*;
    use crate::sp_compress::integration::{
        build_core_spqr_parts_fast, CompressAndSpqrResult,
    };
    use crate::sp_compress::logical_plan::LogicalPlan;
    use crate::sp_compress::types::{child_as_macro, child_is_macro};
    use crate::sp_compress::{compress_borrowed, CompressionStats, InputEdge};

    fn indexed_edges(edges: &[(u32, u32)]) -> (Vec<u32>, Vec<u32>) {
        edges.iter().copied().unzip()
    }

    fn logical_plan(n_nodes: u32, tree: SpTree) -> LogicalPlan {
        let (core_spqr, core_node_remap, core_node_inv) =
            build_core_spqr_parts_fast(n_nodes, &tree).expect("representable core");
        LogicalPlan::from_result(Box::new(CompressAndSpqrResult::from_parts(
            tree,
            core_spqr,
            core_node_remap,
            core_node_inv,
        )))
        .expect("logical plan")
    }

    fn assert_logical_plan_equal(mut actual: LogicalPlan, mut expected: LogicalPlan) {
        assert_eq!(actual.node_types(), expected.node_types());
        assert_eq!(actual.node_parents(), expected.node_parents());
        assert_eq!(actual.child_offsets(), expected.child_offsets());
        assert_eq!(actual.children(), expected.children());
        for node in 0..actual.node_types().len() as u32 {
            assert!(actual.materialize_skeleton(node));
            assert!(expected.materialize_skeleton(node));
            assert_eq!(actual.scratch_mapping(), expected.scratch_mapping());
            assert_eq!(actual.scratch_edges(), expected.scratch_edges());
        }
    }

    #[test]
    fn transient_input_cycle_matches_legacy_logical_plan() {
        for endpoints in [
            vec![(0, 1), (1, 0)],
            vec![(1, 2), (0, 1), (2, 0)],
            vec![(2, 3), (0, 1), (4, 0), (1, 2), (3, 4)],
        ] {
            let n_nodes = endpoints
                .iter()
                .flat_map(|&(u, v)| [u, v])
                .max()
                .unwrap()
                + 1;
            let edges: Vec<InputEdge> = endpoints
                .into_iter()
                .enumerate()
                .map(|(edge, (u, v))| InputEdge {
                    u: NodeId(u),
                    v: NodeId(v),
                    original_edge_id: EdgeId(edge as u32),
                })
                .collect();
            let contractible = vec![1u8; n_nodes as usize];
            let direct = try_compress_degree2_direct_input_edges(
                n_nodes,
                &edges,
                &contractible,
            )
            .expect("cycle direct path");
            let legacy = compress_borrowed(n_nodes, &edges, &contractible);
            assert!(legacy.success);
            assert_logical_plan_equal(
                logical_plan(n_nodes, direct.tree),
                logical_plan(n_nodes, legacy.tree),
            );
        }
    }

    #[test]
    fn transient_input_rigid_core_matches_legacy_logical_plan() {
        let endpoints = [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 3),
        ];
        let edges: Vec<InputEdge> = endpoints
            .into_iter()
            .enumerate()
            .map(|(edge, (u, v))| InputEdge {
                u: NodeId(u),
                v: NodeId(v),
                original_edge_id: EdgeId(edge as u32),
            })
            .collect();
        let contractible = [0u8; 4];
        let direct = try_compress_degree2_direct_input_edges(4, &edges, &contractible)
            .expect("rigid direct path");
        let legacy = compress_borrowed(4, &edges, &contractible);
        assert!(legacy.success);
        assert_logical_plan_equal(
            logical_plan(4, direct.tree),
            logical_plan(4, legacy.tree),
        );
    }

    #[test]
    fn tiny_storage_inline_and_spill_match_heap_semantics() {
        let mut incidents = IncidentMap::new(5, 8);
        assert!(matches!(&incidents, IncidentMap::Inline { .. }));
        incidents.add(2, 3).unwrap();
        incidents.add(2, 7).unwrap();
        assert_eq!(incidents.other(2, 3), Some(7));
        assert!(incidents.all_touched_have_two_incidents());

        let mut marks = EdgeMarks::new(64);
        marks.insert(0);
        marks.insert(63);
        assert!(marks.contains(0) && marks.contains(63) && !marks.contains(1));
        let mut heap_marks = EdgeMarks::new(65);
        heap_marks.insert(64);
        assert!(heap_marks.contains(64) && !heap_marks.contains(63));

        let mut values: TinyVec<u32, 4> = TinyVec::new();
        for value in 0..7 {
            values.push(value);
        }
        assert_eq!(values.as_mut_slice(), &[0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn isolated_contractible_nodes_do_not_force_fallback() {
        let (src, dst) = indexed_edges(&[(0, 1), (1, 2), (2, 3)]);
        let mut contractible = vec![0u8; 10_000];
        contractible[1] = 1;
        contractible[2] = 1;
        contractible[9_999] = 1;

        let result = try_compress_degree2_direct_indexed(10_000, &src, &dst, &contractible)
            .expect("isolated contractible node should not affect direct compression");

        assert_eq!(result.tree.core_edges.len(), 1);
        assert_eq!(result.tree.core_edges[0].u, 0);
        assert_eq!(result.tree.core_edges[0].v, 3);
        assert_eq!(result.tree.core_nodes, vec![NodeId(0), NodeId(3)]);
        assert_eq!(result.tree.stats.series_reductions, 2);
        assert_eq!(result.tree.stats.fully_sp_reducible, 1);
    }

    #[test]
    fn touched_degree_one_contractible_node_still_rejects_direct_path() {
        let (src, dst) = indexed_edges(&[(0, 1)]);
        let contractible = [0u8, 1];

        assert!(try_compress_degree2_direct_indexed(2, &src, &dst, &contractible).is_none());
    }

    #[test]
    fn graph_exact_mask_does_not_contract_newly_degree_two_vertex() {
        // grouping (0,1) makes vertex 0 degree two, but it was not at the start, so keep it
        let endpoints = [
            (1, 2),
            (1, 3),
            (1, 4),
            (2, 3),
            (2, 4),
            (3, 4),
            (0, 1),
            (0, 1),
            (0, 2),
        ];
        let mut graph = crate::Graph::with_capacity(5, endpoints.len());
        graph.add_nodes_fast(5);
        let mut edges = Vec::with_capacity(endpoints.len());
        for (i, &(u, v)) in endpoints.iter().enumerate() {
            graph.add_edge(NodeId(u), NodeId(v));
            edges.push(InputEdge {
                u: NodeId(u),
                v: NodeId(v),
                original_edge_id: EdgeId(i as u32),
            });
        }
        let contractible = [0u8; 5];
        let direct = try_compress_degree2_direct_graph(&graph, &contractible).unwrap();
        let legacy = compress_borrowed(5, &edges, &contractible);
        assert!(legacy.success);
        let stats = |s: &CompressionStats| {
            (
                s.input_nodes,
                s.input_edges,
                s.core_nodes,
                s.core_edges_count,
                s.macro_count,
                s.macro_series,
                s.macro_parallel,
                s.series_reductions,
                s.parallel_reductions,
                s.iterations,
                s.fully_sp_reducible,
            )
        };
        assert_eq!(stats(&direct.tree.stats), stats(&legacy.tree.stats));
        assert_eq!(direct.tree.core_nodes, legacy.tree.core_nodes);
        assert_eq!(direct.tree.core_edges.len(), legacy.tree.core_edges.len());
    }

    #[test]
    fn graph_fully_degree_two_cycles_fall_back_before_direct_build() {
        for n in [2u32, 3, 5] {
            let mut graph = crate::Graph::with_capacity(n as usize, n as usize);
            graph.add_nodes_fast(n as usize);
            for v in 0..n {
                graph.add_edge(NodeId(v), NodeId((v + 1) % n));
            }
            let contractible = vec![1u8; n as usize];
            assert!(try_compress_degree2_direct_graph(&graph, &contractible).is_none());
        }
    }

    #[test]
    fn fbrq_contracts_residual_degree_two_path_into_series_macro() {
        let mut tree = SpTree::default();
        let edges = vec![
            CoreEdge {
                u: 0,
                v: 1,
                child: make_child_edge(EdgeId(0)),
            },
            CoreEdge {
                u: 1,
                v: 2,
                child: make_child_edge(EdgeId(1)),
            },
            CoreEdge {
                u: 2,
                v: 3,
                child: make_child_edge(EdgeId(2)),
            },
        ];

        let out = fbrq_contract_residual_degree2(&mut tree, edges, 4, false);

        assert_eq!(out.len(), 1);
        assert_eq!((out[0].u, out[0].v), (0, 3));
        assert!(child_is_macro(out[0].child));

        let mid = child_as_macro(out[0].child) as usize;
        assert_eq!(tree.macros[mid].kind, SP_KIND_SERIES);
        assert_eq!(tree.macros[mid].left, 0);
        assert_eq!(tree.macros[mid].right, 3);
        assert_eq!(tree.macros[mid].children_count, 3);
    }

    #[test]
    fn fbrq_keeps_all_degree_two_cycle_uncontracted() {
        let mut tree = SpTree::default();
        let edges = vec![
            CoreEdge {
                u: 0,
                v: 1,
                child: make_child_edge(EdgeId(0)),
            },
            CoreEdge {
                u: 1,
                v: 2,
                child: make_child_edge(EdgeId(1)),
            },
            CoreEdge {
                u: 2,
                v: 0,
                child: make_child_edge(EdgeId(2)),
            },
        ];

        let out = fbrq_contract_residual_degree2(&mut tree, edges, 3, false);

        assert_eq!(out.len(), 3);
        assert_eq!(tree.macros.len(), 0);
    }

    #[test]
    fn fbrq_reverses_series_children_when_endpoint_order_is_normalized() {
        let mut tree = SpTree::default();
        let edges = vec![
            CoreEdge {
                u: 3,
                v: 2,
                child: make_child_edge(EdgeId(0)),
            },
            CoreEdge {
                u: 2,
                v: 1,
                child: make_child_edge(EdgeId(1)),
            },
            CoreEdge {
                u: 1,
                v: 0,
                child: make_child_edge(EdgeId(2)),
            },
        ];

        let out = fbrq_contract_residual_degree2(&mut tree, edges, 4, false);

        assert_eq!(out.len(), 1);
        assert_eq!((out[0].u, out[0].v), (0, 3));
        assert!(child_is_macro(out[0].child));

        let mid = child_as_macro(out[0].child) as usize;
        let m = tree.macros[mid];
        assert_eq!(m.kind, SP_KIND_SERIES);
        assert_eq!(m.left, 0);
        assert_eq!(m.right, 3);
        assert_eq!(m.children_count, 3);
        let off = m.children_offset as usize;
        assert_eq!(
            &tree.children[off..off + 3],
            &[
                make_child_edge(EdgeId(2)),
                make_child_edge(EdgeId(1)),
                make_child_edge(EdgeId(0)),
            ]
        );
    }

    #[test]
    fn fbrq_can_group_parallel_quotient_edges_as_macro_p() {
        let mut tree = SpTree::default();
        let edges = vec![
            CoreEdge {
                u: 0,
                v: 1,
                child: make_child_edge(EdgeId(0)),
            },
            CoreEdge {
                u: 0,
                v: 1,
                child: make_child_edge(EdgeId(1)),
            },
        ];

        let out = fbrq_contract_residual_degree2(&mut tree, edges, 2, true);

        assert_eq!(out.len(), 1);
        assert!(child_is_macro(out[0].child));
        let mid = child_as_macro(out[0].child) as usize;
        assert_eq!(tree.macros[mid].kind, SP_KIND_PARALLEL);
        assert_eq!(tree.macros[mid].children_count, 2);
    }
}
