//! FFI (interface) for C/C++

#![allow(clippy::missing_safety_doc)]

use crate::biconnected::BCTree;
use crate::connected::{connected_components, ConnectedComponents};
use crate::spqr_format::write_spqr_format;
use crate::wide_biconnected::WideBCTree;
use crate::{
    build_spqr, EdgeId, Graph, NodeId, SkeletonEdge, SpqrNodeType, SpqrResult, SpqrTree,
    TreeNodeId, FAST_CYCLE_CALLS, FAST_CYCLE_HITS,
};
use std::ffi::CStr;
use std::io::Cursor;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

pub struct Graph64 {
    inner: crate::wide::Graph,
}

pub struct WideBCTreeFFI {
    inner: WideBCTree,
}

pub struct SpqrResult64 {
    inner: crate::wide::SpqrResult,
    self_loops_u64: Vec<u64>,
}

pub struct SpqrPayloadResult64 {
    inner: crate::wide::SpqrPayloadResult,
}

pub struct SpqrPayloadWriter64 {
    tree: crate::wide::SpqrPayloadTree,
    released: u16,
    direct_packed: bool,
}

#[repr(C)]
pub struct SpqrPayloadTreeColumns64 {
    pub root: u64,
    pub tree_nodes: u64,
    pub children: u64,
    pub skeleton_edges: u64,
    pub node_mapping: u64,
    pub node_types: *const u8,
    pub node_parents: *const u64,
    pub children_offsets: *const u64,
    pub child_nodes: *const u64,
    pub skeleton_offsets: *const u64,
    pub node_mapping_offsets: *const u64,
    pub node_mapping_values: *const u64,
    pub skeleton_num_nodes: *const u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpqrPackedU40Column64 {
    pub low: *const u32,
    pub high: *const u8,
    pub count: u64,
}

#[repr(C)]
pub struct SpqrPackedSkeleton64 {
    pub edge_words: *const u64,
    pub edge_count: u64,
    pub first_virtual: u64,
    pub first_tree: SpqrPackedU40Column64,
    pub first_edge: SpqrPackedU40Column64,
    pub second_tree: SpqrPackedU40Column64,
    pub second_edge: SpqrPackedU40Column64,
}

#[repr(C)]
pub struct SpqrPayloadWriterView64 {
    pub columns: SpqrPayloadTreeColumns64,
    pub packed_skeleton: SpqrPackedSkeleton64,
    pub packed_mapping: SpqrPackedU40Column64,
    pub plain_skeleton: *const crate::wide::SkeletonEdge,
    pub flags: u32,
}

pub(crate) fn make_spqr_result64(inner: crate::wide::SpqrResult) -> *mut SpqrResult64 {
    let self_loops_u64 = inner.self_loops.iter().map(|edge| edge.0).collect();
    Box::into_raw(Box::new(SpqrResult64 {
        inner,
        self_loops_u64,
    }))
}

#[repr(C)]
pub struct SkeletonEdgeInfo64 {
    pub src: u64,
    pub dst: u64,
    pub real_edge: u64,
    pub twin_tree_node: u64,
    pub is_virtual: bool,
}

#[inline]
fn ffi_u64_to_usize(value: u64) -> Option<usize> {
    if value <= usize::MAX as u64 {
        Some(value as usize)
    } else {
        None
    }
}

#[inline]
fn ffi_u64_invalid() -> u64 {
    u64::MAX
}

#[inline]
fn ffi_u64_or_invalid(value: u64) -> u64 {
    if value == u64::MAX {
        ffi_u64_invalid()
    } else {
        value
    }
}

#[inline]
fn ffi_capacity_hint(value: u64) -> usize {
    const MAX_EAGER_RESERVE: usize = 1 << 30;
    ffi_u64_to_usize(value)
        .filter(|&v| v <= MAX_EAGER_RESERVE)
        .unwrap_or(0)
}

#[inline]
unsafe fn graph64<'a>(graph: *const Graph64) -> Option<&'a crate::wide::Graph> {
    graph.as_ref().map(|graph| &graph.inner)
}

#[inline]
unsafe fn graph64_mut<'a>(graph: *mut Graph64) -> Option<&'a mut crate::wide::Graph> {
    graph.as_mut().map(|graph| &mut graph.inner)
}

#[inline]
unsafe fn graph64_node<'a>(graph: *const Graph64, node: u64) -> Option<&'a crate::wide::Graph> {
    let graph = graph64(graph)?;
    let node_idx = ffi_u64_to_usize(node)?;
    (node_idx < graph.num_nodes()).then_some(graph)
}

#[inline]
unsafe fn graph64_edge<'a>(
    graph: *const Graph64,
    edge_id: u64,
) -> Option<(&'a crate::wide::Graph, crate::wide::EdgeId)> {
    let graph = graph64(graph)?;
    let edge_idx = ffi_u64_to_usize(edge_id)?;
    (edge_idx < graph.num_edges()).then_some((graph, crate::wide::EdgeId(edge_id)))
}

#[inline]
unsafe fn tree64<'a>(tree: *const crate::wide::SpqrTree) -> Option<&'a crate::wide::SpqrTree> {
    tree.as_ref()
}

#[inline]
unsafe fn tree64_mut<'a>(
    tree: *mut crate::wide::SpqrTree,
) -> Option<&'a mut crate::wide::SpqrTree> {
    tree.as_mut()
}

#[inline]
unsafe fn tree64_node<'a>(
    tree: *const crate::wide::SpqrTree,
    node_id: u64,
) -> Option<crate::wide::SpqrTreeNodeView<'a>> {
    let tree = tree64(tree)?;
    let node_idx = ffi_u64_to_usize(node_id)?;
    (node_idx < tree.len()).then(|| tree.node(crate::wide::TreeNodeId(node_id)))
}

#[inline]
fn spqr_node_type_byte_u64(t: crate::wide::SpqrNodeType) -> u8 {
    match t {
        crate::wide::SpqrNodeType::S => SPQR_NODE_TYPE_S,
        crate::wide::SpqrNodeType::P => SPQR_NODE_TYPE_P,
        crate::wide::SpqrNodeType::R => SPQR_NODE_TYPE_R,
    }
}

#[no_mangle]
pub extern "C" fn spqr_get_fast_cycle_hits() -> u64 {
    FAST_CYCLE_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn spqr_get_fast_cycle_calls() -> u64 {
    FAST_CYCLE_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn spqr_set_canonicalize_root_enabled(enabled: u8) {
    crate::CANONICALIZE_ROOT_ENABLED.store(enabled != 0, std::sync::atomic::Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn spqr_set_thread_count(threads: u32) -> bool {
    crate::set_spqr_thread_count(threads as usize)
}

#[no_mangle]
pub extern "C" fn spqr_get_canonicalize_root_enabled() -> u8 {
    if crate::CANONICALIZE_ROOT_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        1
    } else {
        0
    }
}

#[no_mangle]
pub extern "C" fn spqr_graph_new_u64(node_capacity: u64, edge_capacity: u64) -> *mut Graph64 {
    Box::into_raw(Box::new(Graph64 {
        inner: crate::wide::Graph::with_capacity(
            ffi_capacity_hint(node_capacity),
            ffi_capacity_hint(edge_capacity),
        ),
    }))
}

#[no_mangle]
pub extern "C" fn spqr_graph_new_edge_storage_u64(num_nodes: u64, num_edges: u64) -> *mut Graph64 {
    let Some(n_usize) = ffi_u64_to_usize(num_nodes) else {
        return ptr::null_mut();
    };
    let Some(m_usize) = ffi_u64_to_usize(num_edges) else {
        return ptr::null_mut();
    };
    let Some(inner) = crate::wide::Graph::with_edge_storage(n_usize, m_usize) else {
        return ptr::null_mut();
    };
    match catch_unwind(AssertUnwindSafe(|| Box::new(Graph64 { inner }))) {
        Ok(graph) => Box::into_raw(graph),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn spqr_graph_new_split_edge_storage_u32(
    num_nodes: u64,
    num_edges: u64,
) -> *mut Graph64 {
    let Some(n_usize) = ffi_u64_to_usize(num_nodes) else {
        return ptr::null_mut();
    };
    let Some(m_usize) = ffi_u64_to_usize(num_edges) else {
        return ptr::null_mut();
    };
    match catch_unwind(AssertUnwindSafe(|| {
        crate::wide::Graph::with_split_edge_storage_u32(n_usize, m_usize)
            .map(|inner| Box::new(Graph64 { inner }))
    })) {
        Ok(Some(graph)) => Box::into_raw(graph),
        Err(_) | Ok(None) => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn spqr_graph_new_packed_edge_storage_u40(
    num_nodes: u64,
    num_edges: u64,
) -> *mut Graph64 {
    let Some(n_usize) = ffi_u64_to_usize(num_nodes) else {
        return ptr::null_mut();
    };
    let Some(m_usize) = ffi_u64_to_usize(num_edges) else {
        return ptr::null_mut();
    };
    let Some(inner) = crate::wide::Graph::with_packed_edge_storage(n_usize, m_usize) else {
        return ptr::null_mut();
    };
    match catch_unwind(AssertUnwindSafe(|| Box::new(Graph64 { inner }))) {
        Ok(graph) => Box::into_raw(graph),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub extern "C" fn spqr_graph_new_split_packed_edge_storage_u40(
    num_nodes: u64,
    num_edges: u64,
) -> *mut Graph64 {
    let Some(n_usize) = ffi_u64_to_usize(num_nodes) else {
        return ptr::null_mut();
    };
    let Some(m_usize) = ffi_u64_to_usize(num_edges) else {
        return ptr::null_mut();
    };
    match catch_unwind(AssertUnwindSafe(|| {
        crate::wide::Graph::with_split_packed_edge_storage(n_usize, m_usize)
            .map(|inner| Box::new(Graph64 { inner }))
    })) {
        Ok(Some(graph)) => Box::into_raw(graph),
        Err(_) => ptr::null_mut(),
        Ok(None) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_edge_storage_mut_u64(graph: *mut Graph64) -> *mut u64 {
    let Some(graph) = graph64_mut(graph) else {
        return ptr::null_mut();
    };
    graph
        .edge_storage_mut()
        .map_or(ptr::null_mut(), |values| values.as_mut_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_split_edge_storage_source_mut_u32(
    graph: *mut Graph64,
) -> *mut u32 {
    let Some(graph) = graph64_mut(graph) else {
        return ptr::null_mut();
    };
    graph
        .split_edge_storage_source_mut_u32()
        .map_or(ptr::null_mut(), |values| values.as_mut_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_allocate_split_edge_storage_target_u32(
    graph: *mut Graph64,
) -> bool {
    let Some(graph) = graph64_mut(graph) else {
        return false;
    };
    catch_unwind(AssertUnwindSafe(|| graph.allocate_split_edge_storage_target_u32()))
        .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_split_edge_storage_target_mut_u32(
    graph: *mut Graph64,
) -> *mut u32 {
    let Some(graph) = graph64_mut(graph) else {
        return ptr::null_mut();
    };
    graph
        .split_edge_storage_target_mut_u32()
        .map_or(ptr::null_mut(), |values| values.as_mut_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_packed_edge_storage_low_mut_u40(
    graph: *mut Graph64,
) -> *mut u32 {
    let Some(graph) = graph64_mut(graph) else {
        return ptr::null_mut();
    };
    graph
        .packed_edge_storage_low_mut()
        .map_or(ptr::null_mut(), |values| values.as_mut_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_packed_edge_storage_high_mut_u40(
    graph: *mut Graph64,
) -> *mut u8 {
    let Some(graph) = graph64_mut(graph) else {
        return ptr::null_mut();
    };
    graph
        .packed_edge_storage_high_mut()
        .map_or(ptr::null_mut(), |values| values.as_mut_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_split_packed_edge_storage_source_low_mut_u40(
    graph: *mut Graph64,
) -> *mut u32 {
    let Some(graph) = graph64_mut(graph) else {
        return ptr::null_mut();
    };
    graph
        .split_packed_edge_storage_source_low_mut()
        .map_or(ptr::null_mut(), |values| values.as_mut_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_split_packed_edge_storage_source_high_mut_u40(
    graph: *mut Graph64,
) -> *mut u8 {
    let Some(graph) = graph64_mut(graph) else {
        return ptr::null_mut();
    };
    graph
        .split_packed_edge_storage_source_high_mut()
        .map_or(ptr::null_mut(), |values| values.as_mut_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_allocate_split_packed_edge_storage_target_u40(
    graph: *mut Graph64,
) -> bool {
    let Some(graph) = graph64_mut(graph) else {
        return false;
    };
    catch_unwind(AssertUnwindSafe(|| {
        graph.allocate_split_packed_edge_storage_target()
    }))
    .unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_split_packed_edge_storage_target_low_mut_u40(
    graph: *mut Graph64,
) -> *mut u32 {
    let Some(graph) = graph64_mut(graph) else {
        return ptr::null_mut();
    };
    graph
        .split_packed_edge_storage_target_low_mut()
        .map_or(ptr::null_mut(), |values| values.as_mut_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_split_packed_edge_storage_target_high_mut_u40(
    graph: *mut Graph64,
) -> *mut u8 {
    let Some(graph) = graph64_mut(graph) else {
        return ptr::null_mut();
    };
    graph
        .split_packed_edge_storage_target_high_mut()
        .map_or(ptr::null_mut(), |values| values.as_mut_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_finalize_edge_storage_u64(graph: *mut Graph64) -> bool {
    let Some(graph) = graph64_mut(graph) else {
        return false;
    };
    catch_unwind(AssertUnwindSafe(|| graph.finalize_edge_storage())).unwrap_or(false)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_free_u64(graph: *mut Graph64) {
    if !graph.is_null() {
        drop(Box::from_raw(graph));
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_add_nodes_u64(graph: *mut Graph64, count: u64) -> u64 {
    let Some(graph) = graph64_mut(graph) else {
        return ffi_u64_invalid();
    };
    let Some(count_usize) = ffi_u64_to_usize(count) else {
        return ffi_u64_invalid();
    };
    let first = graph.num_nodes();
    if first.checked_add(count_usize).is_none() {
        return ffi_u64_invalid();
    }
    graph.add_nodes_fast(count_usize);
    first as u64
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_add_edge_u64(graph: *mut Graph64, u: u64, v: u64) -> u64 {
    let Some(graph) = graph64_mut(graph) else {
        return ffi_u64_invalid();
    };
    let Some(ui) = ffi_u64_to_usize(u) else {
        return ffi_u64_invalid();
    };
    let Some(vi) = ffi_u64_to_usize(v) else {
        return ffi_u64_invalid();
    };
    if ui >= graph.num_nodes() || vi >= graph.num_nodes() || graph.num_edges() as u64 == u64::MAX {
        return ffi_u64_invalid();
    }
    graph
        .add_edge(crate::wide::NodeId(u), crate::wide::NodeId(v))
        .0
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_from_arrays_u64(
    num_nodes: u64,
    src: *const u64,
    dst: *const u64,
    num_edges: u64,
) -> *mut Graph64 {
    let Some(n_usize) = ffi_u64_to_usize(num_nodes) else {
        return ptr::null_mut();
    };
    let Some(m_usize) = ffi_u64_to_usize(num_edges) else {
        return ptr::null_mut();
    };
    if m_usize.checked_mul(2).is_none() {
        return ptr::null_mut();
    }
    if m_usize > 0 && (src.is_null() || dst.is_null()) {
        return ptr::null_mut();
    }
    let empty: &[u64] = &[];
    let (src_slice, dst_slice) = if m_usize == 0 {
        (empty, empty)
    } else {
        (
            slice::from_raw_parts(src, m_usize),
            slice::from_raw_parts(dst, m_usize),
        )
    };
    let valid = if m_usize >= 4_000_000 && crate::spqr_thread_count() > 1 {
        let invalid = AtomicBool::new(false);
        let workers = crate::spqr_thread_count().min(m_usize).max(1);
        let chunk_len = m_usize.div_ceil(workers);
        thread::scope(|scope| {
            for (src_chunk, dst_chunk) in
                src_slice.chunks(chunk_len).zip(dst_slice.chunks(chunk_len))
            {
                let invalid = &invalid;
                scope.spawn(move || {
                    if src_chunk
                        .iter()
                        .zip(dst_chunk)
                        .any(|(&u, &v)| u >= n_usize as u64 || v >= n_usize as u64)
                    {
                        invalid.store(true, Ordering::Relaxed);
                    }
                });
            }
        });
        !invalid.load(Ordering::Relaxed)
    } else {
        src_slice.iter().zip(dst_slice).all(|(&u, &v)| {
            ffi_u64_to_usize(u).is_some_and(|ui| ui < n_usize)
                && ffi_u64_to_usize(v).is_some_and(|vi| vi < n_usize)
        })
    };
    if !valid {
        return ptr::null_mut();
    }
    match catch_unwind(AssertUnwindSafe(|| {
        Box::new(Graph64 {
            inner: crate::wide::Graph::from_edge_arrays(n_usize, src_slice, dst_slice),
        })
    })) {
        Ok(graph) => Box::into_raw(graph),
        Err(_) => ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_release_adjacency_u64(graph: *mut Graph64) {
    if let Some(graph) = graph64_mut(graph) {
        graph.release_adjacency();
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_num_nodes_u64(graph: *const Graph64) -> u64 {
    graph64(graph).map_or(0, |graph| graph.num_nodes() as u64)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_num_edges_u64(graph: *const Graph64) -> u64 {
    graph64(graph).map_or(0, |graph| graph.num_edges() as u64)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_copy_edges_u64(
    graph: *const Graph64,
    first_edge: u64,
    sources: *mut u64,
    targets: *mut u64,
    count: u64,
) -> bool {
    let Some(graph) = graph64(graph) else {
        return false;
    };
    let Some(first_edge) = ffi_u64_to_usize(first_edge) else {
        return false;
    };
    let Some(count) = ffi_u64_to_usize(count) else {
        return false;
    };
    if first_edge.checked_add(count).is_none()
        || first_edge + count > graph.num_edges()
        || (count != 0 && sources.is_null() && targets.is_null())
    {
        return false;
    }
    for offset in 0..count {
        let edge = graph.edge(crate::wide::EdgeId((first_edge + offset) as u64));
        if !sources.is_null() {
            *sources.add(offset) = edge.src.0;
        }
        if !targets.is_null() {
            *targets.add(offset) = edge.dst.0;
        }
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_packed_half_edges_u40(
    graph: *const Graph64,
    out: *mut SpqrPackedU40Column64,
) -> bool {
    let (Some(graph), Some(out)) = (graph64(graph), out.as_mut()) else {
        return false;
    };
    let Some((low, high)) = graph.packed_edge_storage() else {
        return false;
    };
    *out = SpqrPackedU40Column64 {
        low: low.as_ptr(),
        high: high.as_ptr(),
        count: low.len() as u64,
    };
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_split_edges_u32(
    graph: *const Graph64,
    source: *mut *const u32,
    target: *mut *const u32,
) -> bool {
    let (Some(graph), Some(source), Some(target)) =
        (graph64(graph), source.as_mut(), target.as_mut())
    else {
        return false;
    };
    let Some((source_values, target_values)) = graph.split_edge_storage_u32() else {
        return false;
    };
    *source = source_values.as_ptr();
    *target = target_values.as_ptr();
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_split_packed_edges_u40(
    graph: *const Graph64,
    source: *mut SpqrPackedU40Column64,
    target: *mut SpqrPackedU40Column64,
) -> bool {
    let (Some(graph), Some(source), Some(target)) =
        (graph64(graph), source.as_mut(), target.as_mut())
    else {
        return false;
    };
    let Some((source_low, source_high, target_low, target_high)) =
        graph.split_packed_edge_storage()
    else {
        return false;
    };
    *source = SpqrPackedU40Column64 {
        low: source_low.as_ptr(),
        high: source_high.as_ptr(),
        count: source_low.len() as u64,
    };
    *target = SpqrPackedU40Column64 {
        low: target_low.as_ptr(),
        high: target_high.as_ptr(),
        count: target_low.len() as u64,
    };
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_edge_src_u64(graph: *const Graph64, edge_id: u64) -> u64 {
    let Some((graph, edge_id)) = graph64_edge(graph, edge_id) else {
        return ffi_u64_invalid();
    };
    graph.edge(edge_id).src.0
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_edge_dst_u64(graph: *const Graph64, edge_id: u64) -> u64 {
    let Some((graph, edge_id)) = graph64_edge(graph, edge_id) else {
        return ffi_u64_invalid();
    };
    graph.edge(edge_id).dst.0
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_degree_u64(graph: *const Graph64, node: u64) -> u64 {
    let Some(graph) = graph64_node(graph, node) else {
        return ffi_u64_invalid();
    };
    graph.degree(crate::wide::NodeId(node)) as u64
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_adj_cursor_u64(graph: *const Graph64, node: u64) -> u64 {
    let Some(graph) = graph64_node(graph, node) else {
        return ffi_u64_invalid();
    };
    graph.adj_cursor(crate::wide::NodeId(node))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_adj_next_u64(
    graph: *const Graph64,
    cursor: u64,
    out_neighbor: *mut u64,
    out_edge: *mut u64,
    out_next_cursor: *mut u64,
) -> bool {
    if graph.is_null() {
        return false;
    }
    let graph = &*graph;
    let Some((neighbor, edge, next)) = graph.inner.adj_next(cursor) else {
        return false;
    };
    if !out_neighbor.is_null() {
        *out_neighbor = neighbor.0;
    }
    if !out_edge.is_null() {
        *out_edge = edge.0;
    }
    if !out_next_cursor.is_null() {
        *out_next_cursor = next;
    }
    true
}

type NeighborCallback64 = unsafe extern "C" fn(u64, u64, *mut std::ffi::c_void) -> bool;

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_for_each_neighbor_u64(
    graph: *const Graph64,
    node: u64,
    callback: Option<NeighborCallback64>,
    user_data: *mut std::ffi::c_void,
) {
    if graph.is_null() || callback.is_none() {
        return;
    }
    let Some(node_idx) = ffi_u64_to_usize(node) else {
        return;
    };
    let graph = &*graph;
    if node_idx >= graph.inner.num_nodes() {
        return;
    }
    let callback = callback.unwrap();
    for (neighbor, edge) in graph.inner.neighbors(crate::wide::NodeId(node)) {
        if !callback(neighbor.0, edge.0, user_data) {
            break;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_neighbors_to_buffer_u64(
    graph: *const Graph64,
    node: u64,
    nodes_out: *mut u64,
    edges_out: *mut u64,
    buffer_size: u64,
) -> u64 {
    if graph.is_null() {
        return 0;
    }
    let Some(node_idx) = ffi_u64_to_usize(node) else {
        return 0;
    };
    let Some(capacity) = ffi_u64_to_usize(buffer_size) else {
        return 0;
    };
    let graph = &*graph;
    if node_idx >= graph.inner.num_nodes() {
        return 0;
    }
    let mut count = 0usize;
    for (neighbor, edge) in graph.inner.neighbors(crate::wide::NodeId(node)) {
        if count >= capacity {
            break;
        }
        if !nodes_out.is_null() {
            *nodes_out.add(count) = neighbor.0;
        }
        if !edges_out.is_null() {
            *edges_out.add(count) = edge.0;
        }
        count += 1;
    }
    count as u64
}

unsafe fn wide_bc_tree_from_arrays_u64(
    num_nodes: u64,
    src: *const u64,
    dst: *const u64,
    num_edges: u64,
    ordered: bool,
    cyclic: bool,
) -> *mut WideBCTreeFFI {
    let Some(num_edges) = ffi_u64_to_usize(num_edges) else {
        return ptr::null_mut();
    };
    if num_edges > 0 && (src.is_null() || dst.is_null()) {
        return ptr::null_mut();
    }
    let empty: &[u64] = &[];
    let (src, dst) = if num_edges == 0 {
        (empty, empty)
    } else {
        (
            slice::from_raw_parts(src, num_edges),
            slice::from_raw_parts(dst, num_edges),
        )
    };
    let inner = match catch_unwind(AssertUnwindSafe(|| {
        if cyclic {
            WideBCTree::from_edge_arrays_cyclic(num_nodes, src, dst)
        } else if ordered {
            WideBCTree::from_edge_arrays_ordered(num_nodes, src, dst)
        } else {
            WideBCTree::from_edge_arrays(num_nodes, src, dst)
        }
    })) {
        Ok(Ok(inner)) => inner,
        _ => return ptr::null_mut(),
    };
    Box::into_raw(Box::new(WideBCTreeFFI { inner }))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_from_arrays_u64(
    num_nodes: u64,
    src: *const u64,
    dst: *const u64,
    num_edges: u64,
) -> *mut WideBCTreeFFI {
    wide_bc_tree_from_arrays_u64(num_nodes, src, dst, num_edges, false, false)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_from_arrays_ordered_u64(
    num_nodes: u64,
    src: *const u64,
    dst: *const u64,
    num_edges: u64,
) -> *mut WideBCTreeFFI {
    wide_bc_tree_from_arrays_u64(num_nodes, src, dst, num_edges, true, false)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_from_arrays_cyclic_u64(
    num_nodes: u64,
    src: *const u64,
    dst: *const u64,
    num_edges: u64,
) -> *mut WideBCTreeFFI {
    wide_bc_tree_from_arrays_u64(num_nodes, src, dst, num_edges, false, true)
}

unsafe fn wide_bc_tree_from_arrays_u32(
    num_nodes: u64,
    src: *const u32,
    dst: *const u32,
    num_edges: u64,
    compact: bool,
    ordered: bool,
    cyclic: bool,
) -> *mut WideBCTreeFFI {
    let Some(num_edges) = ffi_u64_to_usize(num_edges) else {
        return ptr::null_mut();
    };
    if num_edges > isize::MAX as usize / std::mem::size_of::<u32>()
        || (num_edges > 0 && (src.is_null() || dst.is_null()))
    {
        return ptr::null_mut();
    }
    let (src, dst) = if num_edges == 0 {
        (&[][..], &[][..])
    } else {
        (slice::from_raw_parts(src, num_edges), slice::from_raw_parts(dst, num_edges))
    };
    let inner = match catch_unwind(AssertUnwindSafe(|| {
        WideBCTree::from_u32_edge_arrays(
            num_nodes, src, dst, crate::spqr_thread_count(), compact, ordered, cyclic,
        )
    })) {
        Ok(Ok(inner)) => inner,
        _ => return ptr::null_mut(),
    };
    Box::into_raw(Box::new(WideBCTreeFFI { inner }))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_from_arrays_u32(
    num_nodes: u64,
    src: *const u32,
    dst: *const u32,
    num_edges: u64,
) -> *mut WideBCTreeFFI {
    wide_bc_tree_from_arrays_u32(num_nodes, src, dst, num_edges, false, false, false)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_from_arrays_ordered_u32(
    num_nodes: u64,
    src: *const u32,
    dst: *const u32,
    num_edges: u64,
) -> *mut WideBCTreeFFI {
    wide_bc_tree_from_arrays_u32(num_nodes, src, dst, num_edges, false, true, false)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_from_arrays_compact_u32(
    num_nodes: u64,
    src: *const u32,
    dst: *const u32,
    num_edges: u64,
) -> *mut WideBCTreeFFI {
    wide_bc_tree_from_arrays_u32(num_nodes, src, dst, num_edges, true, false, false)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_from_arrays_cyclic_compact_u32(
    num_nodes: u64,
    src: *const u32,
    dst: *const u32,
    num_edges: u64,
) -> *mut WideBCTreeFFI {
    wide_bc_tree_from_arrays_u32(num_nodes, src, dst, num_edges, true, false, true)
}

unsafe fn wide_bc_tree_from_packed_arrays_u40(
    num_nodes: u64,
    src_low: *const u32,
    src_high: *const u8,
    dst_low: *const u32,
    dst_high: *const u8,
    num_edges: u64,
    compact: bool,
    ordered: bool,
    cyclic: bool,
) -> *mut WideBCTreeFFI {
    let Some(num_edges) = ffi_u64_to_usize(num_edges) else {
        return ptr::null_mut();
    };
    if num_edges > 0
        && (src_low.is_null() || src_high.is_null() || dst_low.is_null() || dst_high.is_null())
    {
        return ptr::null_mut();
    }
    let empty_u32: &[u32] = &[];
    let empty_u8: &[u8] = &[];
    let (src_low, src_high, dst_low, dst_high) = if num_edges == 0 {
        (empty_u32, empty_u8, empty_u32, empty_u8)
    } else {
        (
            slice::from_raw_parts(src_low, num_edges),
            slice::from_raw_parts(src_high, num_edges),
            slice::from_raw_parts(dst_low, num_edges),
            slice::from_raw_parts(dst_high, num_edges),
        )
    };
    let inner = match catch_unwind(AssertUnwindSafe(|| {
        if cyclic {
            WideBCTree::from_packed_edge_arrays_cyclic_compact(
                num_nodes,
                src_low,
                src_high,
                dst_low,
                dst_high,
                crate::spqr_thread_count(),
            )
        } else if ordered {
            WideBCTree::from_packed_edge_arrays_ordered(
                num_nodes,
                src_low,
                src_high,
                dst_low,
                dst_high,
                crate::spqr_thread_count(),
            )
        } else if compact {
            WideBCTree::from_packed_edge_arrays_compact(
                num_nodes,
                src_low,
                src_high,
                dst_low,
                dst_high,
                crate::spqr_thread_count(),
            )
        } else {
            WideBCTree::from_packed_edge_arrays(
                num_nodes,
                src_low,
                src_high,
                dst_low,
                dst_high,
                crate::spqr_thread_count(),
            )
        }
    })) {
        Ok(Ok(inner)) => inner,
        _ => return ptr::null_mut(),
    };
    Box::into_raw(Box::new(WideBCTreeFFI { inner }))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_from_packed_arrays_u40(
    num_nodes: u64,
    src_low: *const u32,
    src_high: *const u8,
    dst_low: *const u32,
    dst_high: *const u8,
    num_edges: u64,
) -> *mut WideBCTreeFFI {
    wide_bc_tree_from_packed_arrays_u40(
        num_nodes, src_low, src_high, dst_low, dst_high, num_edges, false, false, false,
    )
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_from_packed_arrays_ordered_u40(
    num_nodes: u64,
    src_low: *const u32,
    src_high: *const u8,
    dst_low: *const u32,
    dst_high: *const u8,
    num_edges: u64,
) -> *mut WideBCTreeFFI {
    wide_bc_tree_from_packed_arrays_u40(
        num_nodes, src_low, src_high, dst_low, dst_high, num_edges, false, true, false,
    )
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_from_packed_arrays_compact_u40(
    num_nodes: u64,
    src_low: *const u32,
    src_high: *const u8,
    dst_low: *const u32,
    dst_high: *const u8,
    num_edges: u64,
) -> *mut WideBCTreeFFI {
    wide_bc_tree_from_packed_arrays_u40(
        num_nodes, src_low, src_high, dst_low, dst_high, num_edges, true, false, false,
    )
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_from_packed_arrays_cyclic_compact_u40(
    num_nodes: u64,
    src_low: *const u32,
    src_high: *const u8,
    dst_low: *const u32,
    dst_high: *const u8,
    num_edges: u64,
) -> *mut WideBCTreeFFI {
    wide_bc_tree_from_packed_arrays_u40(
        num_nodes, src_low, src_high, dst_low, dst_high, num_edges, true, false, true,
    )
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_free_u64(tree: *mut WideBCTreeFFI) {
    if !tree.is_null() {
        drop(Box::from_raw(tree));
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_release_block_memberships_u64(tree: *mut WideBCTreeFFI) {
    if let Some(tree) = tree.as_mut() {
        tree.inner.release_block_memberships();
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_get_sizes_u64(
    tree: *const WideBCTreeFFI,
    out_num_components: *mut u64,
    out_num_blocks: *mut u64,
    out_total_nodes: *mut u64,
    out_total_edges: *mut u64,
    out_num_cut_vertices: *mut u64,
) {
    for output in [
        out_num_components,
        out_num_blocks,
        out_total_nodes,
        out_total_edges,
        out_num_cut_vertices,
    ] {
        if !output.is_null() {
            *output = 0;
        }
    }
    let Some(tree) = tree.as_ref() else {
        return;
    };
    if !out_num_components.is_null() {
        *out_num_components = tree.inner.num_components;
    }
    if !out_num_blocks.is_null() {
        *out_num_blocks = tree.inner.num_blocks() as u64;
    }
    if !out_total_nodes.is_null() {
        *out_total_nodes = tree.inner.total_block_nodes();
    }
    if !out_total_edges.is_null() {
        *out_total_edges = tree.inner.total_block_edges();
    }
    if !out_num_cut_vertices.is_null() {
        *out_num_cut_vertices = tree.inner.num_cut_vertices() as u64;
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_identity_node_prefix_u64(
    tree: *const WideBCTreeFFI,
) -> u64 {
    tree.as_ref()
        .map_or(0, |tree| tree.inner.identity_node_prefix())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_identity_edge_prefix_u64(
    tree: *const WideBCTreeFFI,
) -> u64 {
    tree.as_ref()
        .map_or(0, |tree| tree.inner.identity_edge_prefix())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_is_biconnected_u64(tree: *const WideBCTreeFFI) -> bool {
    tree.as_ref()
        .is_some_and(|tree| tree.inner.is_biconnected())
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_is_cut_vertex_u64(
    tree: *const WideBCTreeFFI,
    node: u64,
) -> bool {
    tree.as_ref()
        .is_some_and(|tree| tree.inner.is_cut_vertex(node))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_bulk_export_u64(
    tree: *const WideBCTreeFFI,
    block_node_offsets: *mut u64,
    block_nodes: *mut u64,
    block_edge_offsets: *mut u64,
    block_edges: *mut u64,
    cut_vertices: *mut u64,
) -> bool {
    let Some(tree) = tree.as_ref() else {
        return false;
    };
    let tree = &tree.inner;
    if !block_nodes.is_null() && !tree.stores_block_nodes() {
        return false;
    }
    if !block_node_offsets.is_null() {
        for index in 0..=tree.num_blocks() {
            *block_node_offsets.add(index) = tree.block_node_offset(index);
        }
    }
    if !block_nodes.is_null() {
        if let Some(values) = tree.nodes_flat_u64() {
            ptr::copy_nonoverlapping(values.as_ptr(), block_nodes, values.len());
        } else {
            for index in 0..tree.total_block_nodes() as usize {
                *block_nodes.add(index) = tree.node_at(index);
            }
        }
    }
    if !block_edge_offsets.is_null() {
        for index in 0..=tree.num_blocks() {
            *block_edge_offsets.add(index) = tree.block_edge_offset(index);
        }
    }
    if !block_edges.is_null() {
        if let Some(values) = tree.edges_flat_u64() {
            ptr::copy_nonoverlapping(values.as_ptr(), block_edges, values.len());
        } else {
            for index in 0..tree.total_block_edges() as usize {
                *block_edges.add(index) = tree.edge_at(index);
            }
        }
    }
    if !cut_vertices.is_null() {
        ptr::copy_nonoverlapping(
            tree.cut_vertices().as_ptr(),
            cut_vertices,
            tree.cut_vertices().len(),
        );
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_nodes_u64(
    tree: *const WideBCTreeFFI,
    out_len: *mut u64,
) -> *const u64 {
    if !out_len.is_null() {
        *out_len = 0;
    }
    let Some(tree) = tree.as_ref() else {
        return ptr::null();
    };
    let Some(values) = tree.inner.nodes_flat_u64() else {
        return ptr::null();
    };
    if !out_len.is_null() {
        *out_len = values.len() as u64;
    }
    values.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_edges_u64(
    tree: *const WideBCTreeFFI,
    out_len: *mut u64,
) -> *const u64 {
    if !out_len.is_null() {
        *out_len = 0;
    }
    let Some(tree) = tree.as_ref() else {
        return ptr::null();
    };
    let Some(values) = tree.inner.edges_flat_u64() else {
        return ptr::null();
    };
    if !out_len.is_null() {
        *out_len = values.len() as u64;
    }
    values.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_nodes_u40(
    tree: *const WideBCTreeFFI,
    out_low: *mut *const u32,
    out_high: *mut *const u8,
    out_len: *mut u64,
) -> bool {
    if !out_low.is_null() {
        *out_low = ptr::null();
    }
    if !out_high.is_null() {
        *out_high = ptr::null();
    }
    if !out_len.is_null() {
        *out_len = 0;
    }
    let Some(tree) = tree.as_ref() else {
        return false;
    };
    let Some((low, high)) = tree.inner.nodes_flat_u40() else {
        return false;
    };
    if !out_low.is_null() {
        *out_low = low.as_ptr();
    }
    if !out_high.is_null() {
        *out_high = high.as_ptr();
    }
    if !out_len.is_null() {
        *out_len = low.len() as u64;
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_edges_u40(
    tree: *const WideBCTreeFFI,
    out_low: *mut *const u32,
    out_high: *mut *const u8,
    out_len: *mut u64,
) -> bool {
    if !out_low.is_null() {
        *out_low = ptr::null();
    }
    if !out_high.is_null() {
        *out_high = ptr::null();
    }
    if !out_len.is_null() {
        *out_len = 0;
    }
    let Some(tree) = tree.as_ref() else {
        return false;
    };
    let Some((low, high)) = tree.inner.edges_flat_u40() else {
        return false;
    };
    if !out_low.is_null() {
        *out_low = low.as_ptr();
    }
    if !out_high.is_null() {
        *out_high = high.as_ptr();
    }
    if !out_len.is_null() {
        *out_len = low.len() as u64;
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_wide_bc_tree_cut_vertices_u64(
    tree: *const WideBCTreeFFI,
    out_len: *mut u64,
) -> *const u64 {
    if !out_len.is_null() {
        *out_len = 0;
    }
    let Some(tree) = tree.as_ref() else {
        return ptr::null();
    };
    let values = tree.inner.cut_vertices();
    if !out_len.is_null() {
        *out_len = values.len() as u64;
    }
    values.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_build_u64(graph: *const Graph64) -> *mut SpqrResult64 {
    if graph.is_null() {
        return ptr::null_mut();
    }
    let graph_ref = &(*graph).inner;
    if graph_ref.num_nodes() > ((i64::MAX - 2) / 3) as usize
        || graph_ref.num_edges().checked_mul(2).is_none()
        || graph_ref
            .num_edges()
            .checked_add(graph_ref.num_nodes())
            .and_then(|size| size.checked_mul(2))
            .and_then(|size| size.checked_add(2))
            .is_none()
    {
        return ptr::null_mut();
    }
    let Ok(inner) = catch_unwind(AssertUnwindSafe(|| crate::wide::build_spqr(graph_ref))) else {
        return ptr::null_mut();
    };
    let self_loops_u64 = inner.self_loops.iter().map(|edge| edge.0).collect();
    Box::into_raw(Box::new(SpqrResult64 {
        inner,
        self_loops_u64,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_build_u64_releasing(graph: *mut Graph64) -> *mut SpqrResult64 {
    build_releasing_u64::<false>(graph, true)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_build_u64_stats_releasing(graph: *mut Graph64) -> *mut SpqrResult64 {
    build_releasing_u64::<false>(graph, false)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_build_u64_stats_consuming(graph: *mut Graph64) -> *mut SpqrResult64 {
    build_releasing_u64::<true>(graph, false)
}

unsafe fn build_releasing_u64<const RELEASE_INPUT_EDGES: bool>(
    graph: *mut Graph64,
    track_edge_mapping: bool,
) -> *mut SpqrResult64 {
    let Some(graph) = graph64_mut(graph) else {
        return ptr::null_mut();
    };
    if graph.num_nodes() > ((i64::MAX - 2) / 3) as usize
        || graph.num_edges().checked_mul(2).is_none()
        || graph
            .num_edges()
            .checked_add(graph.num_nodes())
            .and_then(|size| size.checked_mul(2))
            .and_then(|size| size.checked_add(2))
            .is_none()
    {
        return ptr::null_mut();
    }
    let Ok(inner) = catch_unwind(AssertUnwindSafe(|| {
        crate::wide::build_spqr_releasing::<RELEASE_INPUT_EDGES>(graph, track_edge_mapping)
    })) else {
        return ptr::null_mut();
    };
    let self_loops_u64 = inner.self_loops.iter().map(|edge| edge.0).collect();
    Box::into_raw(Box::new(SpqrResult64 {
        inner,
        self_loops_u64,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_build_u64_payload_releasing(
    graph: *mut Graph64,
) -> *mut SpqrPayloadResult64 {
    build_payload_releasing_u64(graph, crate::wide::build_spqr_payload_releasing)
}

/// The graph must be biconnected, with no self loops or parallel edges.
#[no_mangle]
pub unsafe extern "C" fn spqr_build_u64_simple_payload_releasing(
    graph: *mut Graph64,
) -> *mut SpqrPayloadResult64 {
    build_payload_releasing_u64(graph, crate::wide::build_simple_spqr_payload_releasing)
}

unsafe fn build_payload_releasing_u64(
    graph: *mut Graph64,
    build: fn(&mut crate::wide::Graph) -> crate::wide::SpqrPayloadResult,
) -> *mut SpqrPayloadResult64 {
    let Some(graph) = graph64_mut(graph) else {
        return ptr::null_mut();
    };
    if graph.num_nodes() > ((i64::MAX - 2) / 3) as usize
        || graph.num_edges().checked_mul(2).is_none()
        || graph
            .num_edges()
            .checked_add(graph.num_nodes())
            .and_then(|size| size.checked_mul(2))
            .and_then(|size| size.checked_add(2))
            .is_none()
    {
        return ptr::null_mut();
    }
    let Ok(inner) = catch_unwind(AssertUnwindSafe(|| build(graph))) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(SpqrPayloadResult64 { inner }))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_result_free_u64(result: *mut SpqrPayloadResult64) {
    if !result.is_null() {
        drop(Box::from_raw(result));
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_result_tree_u64(
    result: *const SpqrPayloadResult64,
) -> *const crate::wide::SpqrPayloadTree {
    if result.is_null() {
        return ptr::null();
    }
    &(*result).inner.tree
}

// Takes the whole result handle, so it is never left half empty. The writer keeps it until freed
#[no_mangle]
pub unsafe extern "C" fn spqr_payload_result_into_writer_u64(
    result: *mut SpqrPayloadResult64,
) -> *mut SpqrPayloadWriter64 {
    if result.is_null() {
        return ptr::null_mut();
    }
    let SpqrPayloadResult64 { inner } = *Box::from_raw(result);
    // All zero is a valid value for these fields. The accessor needs its output set before taking &mut
    let mut packed: SpqrPackedSkeleton64 = std::mem::zeroed();
    let direct_packed = if spqr_payload_tree_packed_skeleton_u64(&inner.tree, &mut packed) {
        let max = (1u64 << 40) - 1;
        packed.first_virtual <= max && packed.first_tree.count <= max - packed.first_virtual
    } else {
        false
    };
    Box::into_raw(Box::new(SpqrPayloadWriter64 {
        tree: inner.tree,
        released: 0,
        direct_packed,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_writer_free_u64(writer: *mut SpqrPayloadWriter64) {
    if !writer.is_null() {
        drop(Box::from_raw(writer));
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_writer_view_u64(
    writer: *const SpqrPayloadWriter64,
    out: *mut SpqrPayloadWriterView64,
) -> bool {
    let Some(writer) = writer.as_ref() else {
        return false;
    };
    if out.is_null() || writer.released != 0 {
        return false;
    }
    let tree = &writer.tree;
    let mut columns: SpqrPayloadTreeColumns64 = std::mem::zeroed();
    if !spqr_payload_tree_columns_u64(tree, &mut columns) {
        return false;
    }
    let empty = SpqrPackedU40Column64 { low: ptr::null(), high: ptr::null(), count: 0 };
    let mut packed_skeleton = SpqrPackedSkeleton64 {
        edge_words: ptr::null(), edge_count: 0, first_virtual: 0,
        first_tree: empty, first_edge: empty, second_tree: empty, second_edge: empty,
    };
    let mut packed_mapping = empty;
    let packed_edges = spqr_payload_tree_packed_skeleton_u64(tree, &mut packed_skeleton);
    let packed_nodes = spqr_payload_tree_node_mapping_u40(tree, &mut packed_mapping);
    out.write(SpqrPayloadWriterView64 {
        columns,
        packed_skeleton,
        packed_mapping,
        plain_skeleton: tree.plain_skeleton_edges(),
        flags: u32::from(packed_edges) | (u32::from(packed_nodes) << 1),
    });
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_writer_release_u64(
    writer: *mut SpqrPayloadWriter64,
    column: u32,
) -> bool {
    let Some(writer) = writer.as_mut() else { return false; };
    if column > 12 || writer.released & (1u16 << column) != 0 {
        return false;
    }
    const STRUCTURE: u16 = (1 << 6) - 1;
    const PAIRS: u16 = ((1 << 10) - 1) ^ STRUCTURE;
    const EDGES: u16 = 1 << 10;
    let required = match column {
        0..=5 => (1u16 << column) - 1,
        6..=9 => STRUCTURE | (((1u16 << column) - 1) & PAIRS)
            | if writer.direct_packed { 0 } else { EDGES },
        10 => STRUCTURE | if writer.direct_packed { PAIRS } else { 0 },
        11 => STRUCTURE | PAIRS | EDGES,
        12 => (1 << 12) - 1,
        _ => unreachable!(),
    };
    if writer.released & required != required {
        return false;
    }
    if !writer.tree.release_serialized_column(column) {
        return false;
    }
    writer.released |= 1u16 << column;
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_writer_copy_skeleton_edges_u64(
    writer: *const SpqrPayloadWriter64,
    first: u64,
    out: *mut crate::wide::SkeletonEdge,
    count: u64,
) -> bool {
    let Some(writer) = writer.as_ref() else { return false; };
    // The fallback copy needs these tables until every record is decoded, so fail if they were freed
    if writer.released & (((1 << 10) - (1 << 6)) | (1 << 10)) != 0 {
        return false;
    }
    spqr_payload_tree_copy_skeleton_edges_u64(&writer.tree, first, out, count)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_writer_copy_node_mapping_u64(
    writer: *const SpqrPayloadWriter64,
    first: u64,
    out: *mut u64,
    count: u64,
) -> bool {
    let Some(writer) = writer.as_ref() else { return false; };
    if writer.released & (1 << 12) != 0 {
        return false;
    }
    spqr_payload_tree_copy_node_mapping_u64(&writer.tree, first, out, count)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_tree_columns_u64(
    tree: *const crate::wide::SpqrPayloadTree,
    out: *mut SpqrPayloadTreeColumns64,
) -> bool {
    let (Some(tree), Some(out)) = (tree.as_ref(), out.as_mut()) else {
        return false;
    };
    *out = SpqrPayloadTreeColumns64 {
        root: tree.root.0,
        tree_nodes: tree.node_types.len() as u64,
        children: tree.children.len() as u64,
        skeleton_edges: tree.skeleton_edge_count() as u64,
        node_mapping: tree.node_mapping_count() as u64,
        node_types: tree.node_types.as_ptr() as *const u8,
        node_parents: tree.node_parents.as_ptr() as *const u64,
        children_offsets: tree.children_offsets.as_ptr(),
        child_nodes: tree.children.as_ptr() as *const u64,
        skeleton_offsets: tree.skeleton_offsets.as_ptr(),
        node_mapping_offsets: tree.node_mapping_offsets.as_ptr(),
        node_mapping_values: tree.plain_node_mapping() as *const u64,
        skeleton_num_nodes: tree.skeleton_num_nodes.as_ptr(),
    };
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_tree_skeleton_edges_u64(
    tree: *const crate::wide::SpqrPayloadTree,
) -> *const crate::wide::SkeletonEdge {
    let Some(tree) = tree.as_ref() else {
        return ptr::null();
    };
    tree.plain_skeleton_edges()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_tree_packed_skeleton_u64(
    tree: *const crate::wide::SpqrPayloadTree,
    out: *mut SpqrPackedSkeleton64,
) -> bool {
    let (Some(tree), Some(out)) = (tree.as_ref(), out.as_mut()) else {
        return false;
    };
    let Some(columns) = tree.packed_skeleton_columns() else {
        return false;
    };
    let pair_count = columns.first_tree_low.len() as u64;
    let column = |low: &[u32], high: &[u8]| SpqrPackedU40Column64 {
        low: low.as_ptr(),
        high: high.as_ptr(),
        count: low.len() as u64,
    };
    *out = SpqrPackedSkeleton64 {
        edge_words: columns.edge_words,
        edge_count: columns.edge_count as u64,
        first_virtual: columns.first_virtual,
        first_tree: column(columns.first_tree_low, columns.first_tree_high),
        first_edge: column(columns.first_edge_low, columns.first_edge_high),
        second_tree: column(columns.second_tree_low, columns.second_tree_high),
        second_edge: column(columns.second_edge_low, columns.second_edge_high),
    };
    out.first_tree.count == pair_count
        && out.first_edge.count == pair_count
        && out.second_tree.count == pair_count
        && out.second_edge.count == pair_count
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_tree_copy_skeleton_edges_u64(
    tree: *const crate::wide::SpqrPayloadTree,
    first: u64,
    out: *mut crate::wide::SkeletonEdge,
    count: u64,
) -> bool {
    let Some(tree) = tree.as_ref() else {
        return false;
    };
    let Some(first) = ffi_u64_to_usize(first) else {
        return false;
    };
    let Some(count) = ffi_u64_to_usize(count) else {
        return false;
    };
    let Some(end) = first.checked_add(count) else {
        return false;
    };
    if end > tree.skeleton_edge_count() || (count != 0 && out.is_null()) {
        return false;
    }
    for index in 0..count {
        out.add(index).write(tree.skeleton_edge(first + index));
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_tree_copy_node_mapping_u64(
    tree: *const crate::wide::SpqrPayloadTree,
    first: u64,
    out: *mut u64,
    count: u64,
) -> bool {
    let Some(tree) = tree.as_ref() else {
        return false;
    };
    let Some(first) = ffi_u64_to_usize(first) else {
        return false;
    };
    let Some(count) = ffi_u64_to_usize(count) else {
        return false;
    };
    let Some(end) = first.checked_add(count) else {
        return false;
    };
    if end > tree.node_mapping_count() {
        return false;
    }
    if count == 0 {
        return true;
    }
    if out.is_null() {
        return false;
    }
    let values = std::slice::from_raw_parts_mut(out, count);
    tree.copy_node_mapping_u64(first, values);
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_payload_tree_node_mapping_u40(
    tree: *const crate::wide::SpqrPayloadTree,
    out: *mut SpqrPackedU40Column64,
) -> bool {
    let (Some(tree), Some(out)) = (tree.as_ref(), out.as_mut()) else {
        return false;
    };
    let Some((low, high)) = tree.packed_node_mapping() else {
        return false;
    };
    *out = SpqrPackedU40Column64 {
        low: low.as_ptr(),
        high: high.as_ptr(),
        count: low.len() as u64,
    };
    true
}

/// Frees one copied tree column, picked by id (0 types, 1 parents, 2 and 3 children, 4 and 5 skeletons,
/// 6 and 7 node mapping, 8 skeleton sizes, 9 edge to tree node, 10 min real per node, 11 self loops).
#[no_mangle]
pub unsafe extern "C" fn spqr_result_release_tree_column_u64(
    result: *mut SpqrResult64,
    column: u32,
) -> bool {
    if result.is_null() {
        return false;
    }
    let owner = &mut *result;
    let tree = &mut owner.inner.tree;
    match column {
        0 => drop(std::mem::take(&mut tree.node_types)),
        1 => drop(std::mem::take(&mut tree.node_parents)),
        2 => drop(std::mem::take(&mut tree.children_offsets)),
        3 => drop(std::mem::take(&mut tree.children)),
        4 => drop(std::mem::take(&mut tree.skeleton_offsets)),
        5 => drop(std::mem::take(&mut tree.skeleton_edges)),
        6 => drop(std::mem::take(&mut tree.node_mapping_offsets)),
        7 => drop(std::mem::take(&mut tree.node_mapping)),
        8 => drop(std::mem::take(&mut tree.skeleton_num_nodes)),
        9 => drop(std::mem::take(&mut tree.edge_to_tree_node)),
        10 => drop(std::mem::take(&mut tree.min_real_per_node)),
        11 => {
            drop(std::mem::take(&mut owner.inner.self_loops));
            drop(std::mem::take(&mut owner.self_loops_u64));
        }
        _ => return false,
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_result_free_u64(result: *mut SpqrResult64) {
    if !result.is_null() {
        drop(Box::from_raw(result));
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_result_tree_u64(
    result: *const SpqrResult64,
) -> *const crate::wide::SpqrTree {
    if result.is_null() {
        return ptr::null();
    }
    &(*result).inner.tree
}

#[no_mangle]
pub unsafe extern "C" fn spqr_result_self_loops_u64(
    result: *const SpqrResult64,
    out_len: *mut u64,
) -> *const u64 {
    if result.is_null() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return ptr::null();
    }
    let loops = &(*result).self_loops_u64;
    if !out_len.is_null() {
        *out_len = loops.len() as u64;
    }
    loops.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_len_u64(tree: *const crate::wide::SpqrTree) -> u64 {
    tree64(tree).map_or(0, |tree| tree.len() as u64)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_root_u64(tree: *const crate::wide::SpqrTree) -> u64 {
    tree64(tree)
        .map(|tree| ffi_u64_or_invalid(tree.root.0))
        .unwrap_or_else(ffi_u64_invalid)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_type_u64(
    tree: *const crate::wide::SpqrTree,
    node_id: u64,
) -> u8 {
    tree64_node(tree, node_id)
        .map(|node| spqr_node_type_byte_u64(node.node_type))
        .unwrap_or(u8::MAX)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_parent_u64(
    tree: *const crate::wide::SpqrTree,
    node_id: u64,
) -> u64 {
    tree64_node(tree, node_id)
        .map(|node| ffi_u64_or_invalid(node.parent.0))
        .unwrap_or_else(ffi_u64_invalid)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_children_copy_u64(
    tree: *const crate::wide::SpqrTree,
    node_id: u64,
    out_children: *mut u64,
    out_capacity: u64,
) -> u64 {
    if tree.is_null() {
        return 0;
    }
    let Some(node_idx) = ffi_u64_to_usize(node_id) else {
        return 0;
    };
    let tree = &*tree;
    if node_idx >= tree.len() {
        return 0;
    }
    let children = tree.node(crate::wide::TreeNodeId(node_id)).children;
    let total = children.len() as u64;
    if !out_children.is_null() {
        let ncopy = std::cmp::min(out_capacity, total) as usize;
        for i in 0..ncopy {
            *out_children.add(i) = ffi_u64_or_invalid(children[i].0);
        }
    }
    total
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_num_edges_u64(
    tree: *const crate::wide::SpqrTree,
    node_id: u64,
) -> u64 {
    if tree.is_null() {
        return 0;
    }
    let Some(node_idx) = ffi_u64_to_usize(node_id) else {
        return 0;
    };
    let tree = &*tree;
    if node_idx >= tree.len() {
        return 0;
    }
    tree.node(crate::wide::TreeNodeId(node_id))
        .skeleton
        .num_edges() as u64
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_num_nodes_u64(
    tree: *const crate::wide::SpqrTree,
    node_id: u64,
) -> u64 {
    if tree.is_null() {
        return 0;
    }
    let Some(node_idx) = ffi_u64_to_usize(node_id) else {
        return 0;
    };
    let tree = &*tree;
    if node_idx >= tree.len() {
        return 0;
    }
    tree.node(crate::wide::TreeNodeId(node_id))
        .skeleton
        .num_nodes
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_poles_u64(
    tree: *const crate::wide::SpqrTree,
    node_id: u64,
    pole1: *mut u64,
    pole2: *mut u64,
) {
    if !pole1.is_null() {
        *pole1 = ffi_u64_invalid();
    }
    if !pole2.is_null() {
        *pole2 = ffi_u64_invalid();
    }
    if tree.is_null() {
        return;
    }
    let Some(node_idx) = ffi_u64_to_usize(node_id) else {
        return;
    };
    let tree = &*tree;
    if node_idx >= tree.len() {
        return;
    }
    let (p1, p2) = tree.node(crate::wide::TreeNodeId(node_id)).skeleton.poles();
    if !pole1.is_null() {
        *pole1 = ffi_u64_or_invalid(p1.0);
    }
    if !pole2.is_null() {
        *pole2 = ffi_u64_or_invalid(p2.0);
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_edge_u64(
    tree: *const crate::wide::SpqrTree,
    node_id: u64,
    edge_idx: u64,
    out: *mut SkeletonEdgeInfo64,
) {
    if out.is_null() {
        return;
    }
    (*out).src = ffi_u64_invalid();
    (*out).dst = ffi_u64_invalid();
    (*out).real_edge = ffi_u64_invalid();
    (*out).twin_tree_node = ffi_u64_invalid();
    (*out).is_virtual = false;
    if tree.is_null() {
        return;
    }
    let Some(node_idx) = ffi_u64_to_usize(node_id) else {
        return;
    };
    let Some(edge_idx_usize) = ffi_u64_to_usize(edge_idx) else {
        return;
    };
    let tree = &*tree;
    if node_idx >= tree.len() {
        return;
    }
    let skeleton = tree.node(crate::wide::TreeNodeId(node_id)).skeleton;
    if edge_idx_usize >= skeleton.edges.len() {
        return;
    }
    let edge = &skeleton.edges[edge_idx_usize];
    (*out).src = ffi_u64_or_invalid(edge.src.0);
    (*out).dst = ffi_u64_or_invalid(edge.dst.0);
    (*out).real_edge = ffi_u64_or_invalid(edge.real_edge.0);
    (*out).twin_tree_node = ffi_u64_or_invalid(edge.twin_tree_node.0);
    (*out).is_virtual = edge.twin_tree_node.is_valid();
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_original_node_u64(
    tree: *const crate::wide::SpqrTree,
    tree_node_id: u64,
    local_node: u64,
) -> u64 {
    if tree.is_null() {
        return ffi_u64_invalid();
    }
    let Some(tree_node_idx) = ffi_u64_to_usize(tree_node_id) else {
        return ffi_u64_invalid();
    };
    let Some(local_idx) = ffi_u64_to_usize(local_node) else {
        return ffi_u64_invalid();
    };
    let tree = &*tree;
    if tree_node_idx >= tree.len() {
        return ffi_u64_invalid();
    }
    let skeleton = tree.node(crate::wide::TreeNodeId(tree_node_id)).skeleton;
    if local_idx >= skeleton.node_to_original.len() {
        return ffi_u64_invalid();
    }
    ffi_u64_or_invalid(skeleton.node_to_original[local_idx].0)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_of_edge_u64(
    tree: *const crate::wide::SpqrTree,
    edge_id: u64,
) -> u64 {
    if tree.is_null() {
        return ffi_u64_invalid();
    }
    let Some(edge_idx) = ffi_u64_to_usize(edge_id) else {
        return ffi_u64_invalid();
    };
    let tree = &*tree;
    if edge_idx >= tree.edge_to_tree_node.len() {
        return ffi_u64_invalid();
    }
    ffi_u64_or_invalid(tree.tree_node_of_edge(crate::wide::EdgeId(edge_id)).0)
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_edge_mapping_copy_u64(
    tree: *const crate::wide::SpqrTree,
    out_tree_nodes: *mut u64,
    out_capacity: u64,
) -> u64 {
    if tree.is_null() {
        return 0;
    }
    let tree = &*tree;
    let total = tree.edge_to_tree_node.len() as u64;
    if !out_tree_nodes.is_null() {
        let ncopy = std::cmp::min(out_capacity, total) as usize;
        for i in 0..ncopy {
            *out_tree_nodes.add(i) = ffi_u64_or_invalid(tree.edge_to_tree_node[i].0);
        }
    }
    total
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_get_sizes_u64(
    tree: *const crate::wide::SpqrTree,
    out_num_nodes: *mut u64,
    out_total_children: *mut u64,
    out_total_skeleton_edges: *mut u64,
) {
    if !out_num_nodes.is_null() {
        *out_num_nodes = 0;
    }
    if !out_total_children.is_null() {
        *out_total_children = 0;
    }
    if !out_total_skeleton_edges.is_null() {
        *out_total_skeleton_edges = 0;
    }
    if tree.is_null() {
        return;
    }
    let tree = &*tree;
    if !out_num_nodes.is_null() {
        *out_num_nodes = tree.len() as u64;
    }
    if !out_total_children.is_null() {
        *out_total_children = tree.children.len() as u64;
    }
    if !out_total_skeleton_edges.is_null() {
        *out_total_skeleton_edges = tree.skeleton_edges.len() as u64;
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_bulk_export_u64(
    tree: *const crate::wide::SpqrTree,
    node_types: *mut u8,
    node_parents: *mut u64,
    children_offsets: *mut u64,
    children: *mut u64,
    skeleton_offsets: *mut u64,
    skeleton_src: *mut u64,
    skeleton_dst: *mut u64,
    skeleton_real_edge: *mut u64,
    skeleton_is_virtual: *mut u8,
) {
    if tree.is_null() {
        return;
    }
    let tree = &*tree;
    let n = tree.len();
    for i in 0..n {
        if !node_types.is_null() {
            *node_types.add(i) = spqr_node_type_byte_u64(tree.node_types[i]);
        }
        if !node_parents.is_null() {
            *node_parents.add(i) = ffi_u64_or_invalid(tree.node_parents[i].0);
        }
    }
    if !children_offsets.is_null() {
        for i in 0..=n {
            *children_offsets.add(i) = tree.children_offsets[i];
        }
    }
    if !children.is_null() {
        for (i, child) in tree.children.iter().enumerate() {
            *children.add(i) = ffi_u64_or_invalid(child.0);
        }
    }
    if !skeleton_offsets.is_null() {
        for i in 0..=n {
            *skeleton_offsets.add(i) = tree.skeleton_offsets[i];
        }
    }
    for (i, edge) in tree.skeleton_edges.iter().enumerate() {
        if !skeleton_src.is_null() {
            *skeleton_src.add(i) = ffi_u64_or_invalid(edge.src.0);
        }
        if !skeleton_dst.is_null() {
            *skeleton_dst.add(i) = ffi_u64_or_invalid(edge.dst.0);
        }
        if !skeleton_real_edge.is_null() {
            *skeleton_real_edge.add(i) = ffi_u64_or_invalid(edge.real_edge.0);
        }
        if !skeleton_is_virtual.is_null() {
            *skeleton_is_virtual.add(i) = if edge.twin_tree_node.is_valid() { 1 } else { 0 };
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_bulk_export_node_mapping_u64(
    tree: *const crate::wide::SpqrTree,
    node_mapping_offsets: *mut u64,
    node_mapping: *mut u64,
) {
    if tree.is_null() {
        return;
    }
    let tree = &*tree;
    let n = tree.len();
    if !node_mapping_offsets.is_null() {
        for i in 0..=n {
            *node_mapping_offsets.add(i) = tree.node_mapping_offsets[i];
        }
    }
    if !node_mapping.is_null() {
        for (i, orig) in tree.node_mapping.iter().enumerate() {
            *node_mapping.add(i) = ffi_u64_or_invalid(orig.0);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_edge_mapping_raw_u64(
    tree: *const crate::wide::SpqrTree,
    out_len: *mut u64,
) -> *const u64 {
    if !out_len.is_null() {
        *out_len = 0;
    }
    if tree.is_null() {
        return ptr::null();
    }
    let mapping = &(*tree).edge_to_tree_node;
    if !out_len.is_null() {
        *out_len = mapping.len() as u64;
    }
    mapping.as_ptr() as *const u64
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_edge_mapping_bulk_u64(
    tree: *const crate::wide::SpqrTree,
    num_edges: u64,
    out_tree_nodes: *mut u64,
) {
    if tree.is_null() || out_tree_nodes.is_null() {
        return;
    }
    let Some(n) = ffi_u64_to_usize(num_edges) else {
        return;
    };
    let tree = &*tree;
    let n = n.min(tree.edge_to_tree_node.len());
    for i in 0..n {
        *out_tree_nodes.add(i) = ffi_u64_or_invalid(tree.edge_to_tree_node[i].0);
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_normalize_u64(tree: *mut crate::wide::SpqrTree) {
    if let Some(tree) = tree64_mut(tree) {
        tree.normalize();
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_compact_u64(tree: *mut crate::wide::SpqrTree) {
    if let Some(tree) = tree64_mut(tree) {
        tree.compact();
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_count_by_type_u64(
    tree: *const crate::wide::SpqrTree,
    s_count: *mut u64,
    p_count: *mut u64,
    r_count: *mut u64,
) {
    if !s_count.is_null() {
        *s_count = 0;
    }
    if !p_count.is_null() {
        *p_count = 0;
    }
    if !r_count.is_null() {
        *r_count = 0;
    }
    if tree.is_null() {
        return;
    }
    let (s, p, r) = (*tree).count_by_type();
    if !s_count.is_null() {
        *s_count = s as u64;
    }
    if !p_count.is_null() {
        *p_count = p as u64;
    }
    if !r_count.is_null() {
        *r_count = r as u64;
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_info_u64(
    tree: *const crate::wide::SpqrTree,
    out_num_nodes: *mut u64,
    out_root: *mut u64,
) {
    if !out_num_nodes.is_null() {
        *out_num_nodes = 0;
    }
    if !out_root.is_null() {
        *out_root = ffi_u64_invalid();
    }
    if tree.is_null() {
        return;
    }
    let tree = &*tree;
    if !out_num_nodes.is_null() {
        *out_num_nodes = tree.len() as u64;
    }
    if !out_root.is_null() {
        *out_root = ffi_u64_or_invalid(tree.root.0);
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_types_raw_u64(
    tree: *const crate::wide::SpqrTree,
) -> *const u8 {
    if tree.is_null() {
        return ptr::null();
    }
    (*tree).node_types.as_ptr() as *const u8
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_parents_raw_u64(
    tree: *const crate::wide::SpqrTree,
) -> *const u64 {
    if tree.is_null() {
        return ptr::null();
    }
    (*tree).node_parents.as_ptr() as *const u64
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_children_offsets_raw_u64(
    tree: *const crate::wide::SpqrTree,
) -> *const u64 {
    if tree.is_null() {
        return ptr::null();
    }
    (*tree).children_offsets.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_children_raw_u64(
    tree: *const crate::wide::SpqrTree,
    out_len: *mut u64,
) -> *const u64 {
    if !out_len.is_null() {
        *out_len = 0;
    }
    if tree.is_null() {
        return ptr::null();
    }
    let c = &(*tree).children;
    if !out_len.is_null() {
        *out_len = c.len() as u64;
    }
    c.as_ptr() as *const u64
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_offsets_raw_u64(
    tree: *const crate::wide::SpqrTree,
) -> *const u64 {
    if tree.is_null() {
        return ptr::null();
    }
    (*tree).skeleton_offsets.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_edges_raw_u64(
    tree: *const crate::wide::SpqrTree,
    out_len: *mut u64,
) -> *const crate::wide::SkeletonEdge {
    if !out_len.is_null() {
        *out_len = 0;
    }
    if tree.is_null() {
        return ptr::null();
    }
    let edges = &(*tree).skeleton_edges;
    if !out_len.is_null() {
        *out_len = edges.len() as u64;
    }
    edges.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_mapping_raw_u64(
    tree: *const crate::wide::SpqrTree,
    out_offsets: *mut *const u64,
    out_mapping: *mut *const u64,
    out_mapping_len: *mut u64,
) {
    if !out_offsets.is_null() {
        *out_offsets = ptr::null();
    }
    if !out_mapping.is_null() {
        *out_mapping = ptr::null();
    }
    if !out_mapping_len.is_null() {
        *out_mapping_len = 0;
    }
    if tree.is_null() {
        return;
    }
    let t = &*tree;
    if !out_offsets.is_null() {
        *out_offsets = t.node_mapping_offsets.as_ptr();
    }
    if !out_mapping.is_null() {
        *out_mapping = t.node_mapping.as_ptr() as *const u64;
    }
    if !out_mapping_len.is_null() {
        *out_mapping_len = t.node_mapping.len() as u64;
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_num_nodes_raw_u64(
    tree: *const crate::wide::SpqrTree,
) -> *const u64 {
    if tree.is_null() {
        return ptr::null();
    }
    (*tree).skeleton_num_nodes.as_ptr()
}

#[no_mangle]
pub extern "C" fn spqr_graph_new(node_capacity: u32, edge_capacity: u32) -> *mut Graph {
    Box::into_raw(Box::new(Graph::with_capacity(
        node_capacity as usize,
        edge_capacity as usize,
    )))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_free(graph: *mut Graph) {
    if !graph.is_null() {
        drop(Box::from_raw(graph));
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_add_nodes(graph: *mut Graph, count: u32) -> u32 {
    let graph = &mut *graph;
    let first = graph.num_nodes() as u32;
    graph.add_nodes_fast(count as usize);
    first
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_add_edge(graph: *mut Graph, u: u32, v: u32) -> u32 {
    (*graph).add_edge(NodeId(u), NodeId(v)).0
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_add_edges_batch(
    graph: *mut Graph,
    edges: *const u32,
    count: u32,
) {
    let graph = &mut *graph;
    let pairs = slice::from_raw_parts(edges, (count * 2) as usize);
    graph.add_edges_flat(pairs);
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_from_edges(
    num_nodes: u32,
    edges: *const u32,
    num_edges: u32,
) -> *mut Graph {
    let pairs = slice::from_raw_parts(edges, (num_edges * 2) as usize);
    let graph = Graph::from_edge_pairs(num_nodes as usize, pairs);
    Box::into_raw(Box::new(graph))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_from_arrays(
    num_nodes: u32,
    src: *const u32,
    dst: *const u32,
    num_edges: u32,
) -> *mut Graph {
    let src_slice = slice::from_raw_parts(src, num_edges as usize);
    let dst_slice = slice::from_raw_parts(dst, num_edges as usize);
    let graph = Graph::from_edge_arrays(num_nodes as usize, src_slice, dst_slice);
    Box::into_raw(Box::new(graph))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_num_nodes(graph: *const Graph) -> u32 {
    (*graph).num_nodes() as u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_num_edges(graph: *const Graph) -> u32 {
    (*graph).num_edges() as u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_edge_src(graph: *const Graph, edge_id: u32) -> u32 {
    (*graph).edge(EdgeId(edge_id)).src.0
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_edge_dst(graph: *const Graph, edge_id: u32) -> u32 {
    (*graph).edge(EdgeId(edge_id)).dst.0
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_copy_edge_endpoints(
    graph: *const Graph,
    edge_ids: *const u32,
    count: u32,
    out_src: *mut u32,
    out_dst: *mut u32,
) -> bool {
    if graph.is_null() {
        return false;
    }
    if count != 0 && (edge_ids.is_null() || out_src.is_null() || out_dst.is_null()) {
        return false;
    }
    let g = &*graph;
    let n = count as usize;
    let ids = slice::from_raw_parts(edge_ids, n);
    let src = slice::from_raw_parts_mut(out_src, n);
    let dst = slice::from_raw_parts_mut(out_dst, n);
    let edge_count = g.num_edges();
    for i in 0..n {
        let eid = ids[i] as usize;
        if eid >= edge_count {
            return false;
        }
        let e = g.edge(EdgeId(ids[i]));
        src[i] = e.src.0;
        dst[i] = e.dst.0;
    }
    true
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_degree(graph: *const Graph, node: u32) -> u32 {
    (*graph).degree(NodeId(node)) as u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_adj_cursor(graph: *const Graph, node: u32) -> u32 {
    (*graph).adj_cursor(NodeId(node))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_adj_next(
    graph: *const Graph,
    cursor: u32,
    out_neighbor: *mut u32,
    out_edge: *mut u32,
    out_next_cursor: *mut u32,
) -> bool {
    match (*graph).adj_next(cursor) {
        Some((neighbor, edge, next)) => {
            *out_neighbor = neighbor.0;
            *out_edge = edge.0;
            *out_next_cursor = next;
            true
        }
        None => false,
    }
}

pub type NeighborCallback = unsafe extern "C" fn(u32, u32, *mut std::ffi::c_void) -> bool;

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_for_each_neighbor(
    graph: *const Graph,
    node: u32,
    callback: NeighborCallback,
    user_data: *mut std::ffi::c_void,
) {
    for (v, eid) in (*graph).neighbors(NodeId(node)) {
        if !callback(v.0, eid.0, user_data) {
            break;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_graph_neighbors_to_buffer(
    graph: *const Graph,
    node: u32,
    nodes_out: *mut u32,
    edges_out: *mut u32,
    buffer_size: u32,
) -> u32 {
    let mut count = 0u32;
    for (v, eid) in (*graph).neighbors(NodeId(node)) {
        if count >= buffer_size {
            break;
        }
        *nodes_out.add(count as usize) = v.0;
        *edges_out.add(count as usize) = eid.0;
        count += 1;
    }
    count
}

pub struct CCResult {
    inner: ConnectedComponents,
}

#[no_mangle]
pub unsafe extern "C" fn spqr_connected_components(graph: *const Graph) -> *mut CCResult {
    Box::into_raw(Box::new(CCResult {
        inner: connected_components(&*graph),
    }))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_cc_free(cc: *mut CCResult) {
    if !cc.is_null() {
        drop(Box::from_raw(cc));
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_cc_count(cc: *const CCResult) -> u32 {
    (*cc).inner.num_components
}

#[no_mangle]
pub unsafe extern "C" fn spqr_cc_component_of(cc: *const CCResult, node: u32) -> u32 {
    (*cc).inner.component_of(NodeId(node))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_cc_components_raw(
    cc: *const CCResult,
    out_len: *mut u32,
) -> *const u32 {
    let comp = &(*cc).inner.component;
    *out_len = comp.len() as u32;
    comp.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_cc_count_in(cc: *const CCResult, component_id: u32) -> u32 {
    (*cc).inner.count_in(component_id) as u32
}

pub type NodeCallback = unsafe extern "C" fn(u32, *mut std::ffi::c_void) -> bool;

#[no_mangle]
pub unsafe extern "C" fn spqr_cc_for_each_in(
    cc: *const CCResult,
    component_id: u32,
    callback: NodeCallback,
    user_data: *mut std::ffi::c_void,
) {
    for node in (*cc).inner.nodes_in_iter(component_id) {
        if !callback(node.0, user_data) {
            break;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_tree_build(graph: *const Graph) -> *mut BCTree {
    Box::into_raw(Box::new(BCTree::build(&*graph)))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_tree_free(bc: *mut BCTree) {
    if !bc.is_null() {
        drop(Box::from_raw(bc));
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_num_blocks(bc: *const BCTree) -> u32 {
    (*bc).num_blocks() as u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_num_cut_vertices(bc: *const BCTree) -> u32 {
    (*bc).num_cut_vertices() as u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_is_biconnected(bc: *const BCTree) -> bool {
    (*bc).is_biconnected()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_is_cut_vertex(bc: *const BCTree, node: u32) -> bool {
    (*bc).is_cut_vertex(NodeId(node))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_block_nodes(
    bc: *const BCTree,
    block_idx: u32,
    out_len: *mut u32,
) -> *const u32 {
    let nodes = (*bc).block_nodes(block_idx as usize);
    *out_len = nodes.len() as u32;
    nodes.as_ptr() as *const u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_block_edges(
    bc: *const BCTree,
    block_idx: u32,
    out_len: *mut u32,
) -> *const u32 {
    let edges = (*bc).block_edges(block_idx as usize);
    *out_len = edges.len() as u32;
    edges.as_ptr() as *const u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_cut_vertices(bc: *const BCTree, out_len: *mut u32) -> *const u32 {
    let cvs = (*bc).cut_vertices();
    *out_len = cvs.len() as u32;
    cvs.as_ptr() as *const u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_blocks_raw(
    bc: *const BCTree,
    out_num_blocks: *mut u32,
) -> *const u32 {
    let blocks = (*bc).blocks_raw();
    *out_num_blocks = blocks.len() as u32;
    blocks.as_ptr() as *const u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_nodes_flat_raw(
    bc: *const BCTree,
    out_len: *mut u32,
) -> *const u32 {
    let nodes = (*bc).nodes_flat_raw();
    *out_len = nodes.len() as u32;
    nodes.as_ptr() as *const u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_edges_flat_raw(
    bc: *const BCTree,
    out_len: *mut u32,
) -> *const u32 {
    let edges = (*bc).edges_flat_raw();
    *out_len = edges.len() as u32;
    edges.as_ptr() as *const u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_get_sizes(
    bc: *const BCTree,
    out_num_blocks: *mut u32,
    out_total_nodes: *mut u32,
    out_total_edges: *mut u32,
) {
    let bc = &*bc;
    let mut total_nodes = 0u32;
    let mut total_edges = 0u32;
    for i in 0..bc.num_blocks() {
        total_nodes += bc.block_nodes(i).len() as u32;
        total_edges += bc.block_edges(i).len() as u32;
    }
    *out_num_blocks = bc.num_blocks() as u32;
    *out_total_nodes = total_nodes;
    *out_total_edges = total_edges;
}

#[no_mangle]
pub unsafe extern "C" fn spqr_bc_bulk_export(
    bc: *const BCTree,
    block_node_offsets: *mut u32,
    block_nodes: *mut u32,
    block_edge_offsets: *mut u32,
    block_edges: *mut u32,
) {
    let bc = &*bc;
    let mut node_idx = 0u32;
    let mut edge_idx = 0u32;

    for i in 0..bc.num_blocks() {
        *block_node_offsets.add(i) = node_idx;
        for &node in bc.block_nodes(i) {
            *block_nodes.add(node_idx as usize) = node.0;
            node_idx += 1;
        }

        *block_edge_offsets.add(i) = edge_idx;
        for &edge in bc.block_edges(i) {
            *block_edges.add(edge_idx as usize) = edge.0;
            edge_idx += 1;
        }
    }

    let n = bc.num_blocks();
    *block_node_offsets.add(n) = node_idx;
    *block_edge_offsets.add(n) = edge_idx;
}

pub const SPQR_NODE_TYPE_S: u8 = 0;
pub const SPQR_NODE_TYPE_P: u8 = 1;
pub const SPQR_NODE_TYPE_R: u8 = 2;

#[no_mangle]
pub unsafe extern "C" fn spqr_build(graph: *const Graph) -> *mut SpqrResult {
    let observed_spqr = crate::sp_compress::ffi::observation_start();
    let result = build_spqr(&*graph);
    crate::sp_compress::ffi::observation_spqr_end(observed_spqr, true);
    Box::into_raw(Box::new(result))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_build_releasing(graph: *mut Graph) -> *mut SpqrResult {
    let Some(graph) = graph.as_mut() else {
        return ptr::null_mut();
    };
    if graph.heads.len() != graph.num_nodes() {
        return ptr::null_mut();
    }
    let observed_spqr = crate::sp_compress::ffi::observation_start();
    let Ok(result) = catch_unwind(AssertUnwindSafe(|| crate::build_spqr_releasing(graph))) else {
        return ptr::null_mut();
    };
    crate::sp_compress::ffi::observation_spqr_end(observed_spqr, true);
    Box::into_raw(Box::new(result))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_build_no_multi_edges(graph: *const Graph) -> *mut SpqrResult {
    if graph.is_null() {
        return ptr::null_mut();
    }
    let observed_spqr = crate::sp_compress::ffi::observation_start();
    let Ok(result) = catch_unwind(AssertUnwindSafe(|| {
        crate::build_spqr_raw_no_multi_edges(&*graph)
    })) else {
        return ptr::null_mut();
    };
    crate::sp_compress::ffi::observation_spqr_end(observed_spqr, true);
    Box::into_raw(Box::new(result))
}

#[no_mangle]
pub unsafe extern "C" fn spqr_result_free(result: *mut SpqrResult) {
    if !result.is_null() {
        drop(Box::from_raw(result));
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_result_tree(result: *const SpqrResult) -> *const SpqrTree {
    &(*result).tree
}

#[no_mangle]
pub unsafe extern "C" fn spqr_result_self_loops(
    result: *const SpqrResult,
    out_len: *mut u32,
) -> *const u32 {
    let loops = &(*result).self_loops;
    *out_len = loops.len() as u32;
    loops.as_ptr() as *const u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_len(tree: *const SpqrTree) -> u32 {
    (*tree).len() as u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_root(tree: *const SpqrTree) -> u32 {
    (*tree).root.0
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_get_sizes(
    tree: *const SpqrTree,
    out_num_nodes: *mut u32,
    out_total_children: *mut u32,
    out_total_skeleton_edges: *mut u32,
) {
    let tree = &*tree;
    let num_nodes = tree.len();
    let total_children = tree.children.len();
    let total_skeleton_edges = tree.skeleton_edges.len();

    *out_num_nodes = num_nodes as u32;
    *out_total_children = total_children as u32;
    *out_total_skeleton_edges = total_skeleton_edges as u32;
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_bulk_export(
    tree: *const SpqrTree,
    node_types: *mut u8,
    node_parents: *mut u32,
    children_offsets: *mut u32,
    children: *mut u32,
    skeleton_offsets: *mut u32,
    skeleton_src: *mut u32,
    skeleton_dst: *mut u32,
    skeleton_real_edge: *mut u32,
    skeleton_is_virtual: *mut u8,
) {
    let tree = &*tree;
    let n = tree.len();

    // Copy node types
    for i in 0..n {
        *node_types.add(i) = match tree.node_types[i] {
            SpqrNodeType::S => SPQR_NODE_TYPE_S,
            SpqrNodeType::P => SPQR_NODE_TYPE_P,
            SpqrNodeType::R => SPQR_NODE_TYPE_R,
        };
    }

    // Copy node parents
    for i in 0..n {
        *node_parents.add(i) = tree.node_parents[i].0;
    }

    // Copy children offsets and children
    for i in 0..=n {
        *children_offsets.add(i) = tree.children_offsets[i];
    }
    for (i, child) in tree.children.iter().enumerate() {
        *children.add(i) = child.0;
    }

    // Copy skeleton offsets
    for i in 0..=n {
        *skeleton_offsets.add(i) = tree.skeleton_offsets[i];
    }

    // Copy skeleton edges
    for (i, edge) in tree.skeleton_edges.iter().enumerate() {
        *skeleton_src.add(i) = edge.src.0;
        *skeleton_dst.add(i) = edge.dst.0;
        *skeleton_real_edge.add(i) = edge.real_edge.0;
        *skeleton_is_virtual.add(i) = if edge.twin_tree_node.is_valid() { 1 } else { 0 };
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_bulk_export_node_mapping(
    tree: *const SpqrTree,
    node_mapping_offsets: *mut u32,
    node_mapping: *mut u32,
) {
    let tree = &*tree;
    let n = tree.len();

    // Copy offsets
    for i in 0..=n {
        *node_mapping_offsets.add(i) = tree.node_mapping_offsets[i];
    }

    // Copy node mappings
    for (i, &orig) in tree.node_mapping.iter().enumerate() {
        *node_mapping.add(i) = orig.0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_type(tree: *const SpqrTree, node_id: u32) -> u8 {
    match (*tree).node(TreeNodeId(node_id)).node_type {
        SpqrNodeType::S => SPQR_NODE_TYPE_S,
        SpqrNodeType::P => SPQR_NODE_TYPE_P,
        SpqrNodeType::R => SPQR_NODE_TYPE_R,
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_parent(tree: *const SpqrTree, node_id: u32) -> u32 {
    (*tree).node(TreeNodeId(node_id)).parent.0
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_children(
    tree: *const SpqrTree,
    node_id: u32,
    out_len: *mut u32,
) -> *const u32 {
    let children = &(*tree).node(TreeNodeId(node_id)).children;
    *out_len = children.len() as u32;
    children.as_ptr() as *const u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_num_edges(tree: *const SpqrTree, node_id: u32) -> u32 {
    (*tree).node(TreeNodeId(node_id)).skeleton.num_edges() as u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_num_nodes(tree: *const SpqrTree, node_id: u32) -> u32 {
    (*tree).node(TreeNodeId(node_id)).skeleton.num_nodes
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_poles(
    tree: *const SpqrTree,
    node_id: u32,
    pole1: *mut u32,
    pole2: *mut u32,
) {
    let (p1, p2) = (*tree).node(TreeNodeId(node_id)).skeleton.poles();
    *pole1 = p1.0;
    *pole2 = p2.0;
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_of_edge(tree: *const SpqrTree, edge_id: u32) -> u32 {
    (*tree).tree_node_of_edge(EdgeId(edge_id)).0
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_edge_mapping_raw(
    tree: *const SpqrTree,
    out_len: *mut u32,
) -> *const u32 {
    let mapping = &(*tree).edge_to_tree_node;
    *out_len = mapping.len() as u32;
    mapping.as_ptr() as *const u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_edge_mapping_bulk(
    tree: *const SpqrTree,
    num_edges: u32,
    out_tree_nodes: *mut u32,
) {
    let tree = &*tree;
    for i in 0..num_edges as usize {
        *out_tree_nodes.add(i) = tree.tree_node_of_edge(EdgeId(i as u32)).0;
    }
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_normalize(tree: *mut SpqrTree) {
    (*tree).normalize();
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_compact(tree: *mut SpqrTree) {
    (*tree).compact();
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_count_by_type(
    tree: *const SpqrTree,
    s_count: *mut u32,
    p_count: *mut u32,
    r_count: *mut u32,
) {
    let (s, p, r) = (*tree).count_by_type();
    *s_count = s as u32;
    *p_count = p as u32;
    *r_count = r as u32;
}

#[repr(C)]
pub struct SkeletonEdgeInfo {
    pub src: u32,
    pub dst: u32,
    pub real_edge: u32,
    pub twin_tree_node: u32,
    pub is_virtual: bool,
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_edge(
    tree: *const SpqrTree,
    node_id: u32,
    edge_idx: u32,
    out: *mut SkeletonEdgeInfo,
) {
    let skeleton = &(*tree).node(TreeNodeId(node_id)).skeleton;
    let edge = &skeleton.edges[edge_idx as usize];
    (*out).src = edge.src.0;
    (*out).dst = edge.dst.0;
    (*out).real_edge = edge.real_edge.0;
    (*out).twin_tree_node = edge.twin_tree_node.0;
    (*out).is_virtual = edge.twin_tree_node.is_valid();
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_original_node(
    tree: *const SpqrTree,
    tree_node_id: u32,
    local_node: u32,
) -> u32 {
    let skeleton = &(*tree).node(TreeNodeId(tree_node_id)).skeleton;
    skeleton.node_to_original[local_node as usize].0
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_info(
    tree: *const SpqrTree,
    out_num_nodes: *mut u32,
    out_root: *mut u32,
) {
    let t = &*tree;
    *out_num_nodes = t.len() as u32;
    *out_root = t.root.0;
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_types_raw(tree: *const SpqrTree) -> *const u8 {
    (*tree).node_types.as_ptr() as *const u8
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_parents_raw(tree: *const SpqrTree) -> *const u32 {
    (*tree).node_parents.as_ptr() as *const u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_children_offsets_raw(tree: *const SpqrTree) -> *const u32 {
    (*tree).children_offsets.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_children_raw(
    tree: *const SpqrTree,
    out_len: *mut u32,
) -> *const u32 {
    let c = &(*tree).children;
    *out_len = c.len() as u32;
    c.as_ptr() as *const u32
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_offsets_raw(tree: *const SpqrTree) -> *const u32 {
    (*tree).skeleton_offsets.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_edges_raw(
    tree: *const SpqrTree,
    out_len: *mut u32,
) -> *const SkeletonEdge {
    let edges = &(*tree).skeleton_edges;
    *out_len = edges.len() as u32;
    edges.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_node_mapping_raw(
    tree: *const SpqrTree,
    out_offsets: *mut *const u32,
    out_mapping: *mut *const u32,
    out_mapping_len: *mut u32,
) {
    let t = &*tree;
    *out_offsets = t.node_mapping_offsets.as_ptr();
    *out_mapping = t.node_mapping.as_ptr() as *const u32;
    *out_mapping_len = t.node_mapping.len() as u32;
}

#[no_mangle]
pub unsafe extern "C" fn spqr_tree_skeleton_num_nodes_raw(tree: *const SpqrTree) -> *const u32 {
    (*tree).skeleton_num_nodes.as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn spqr_format_to_string(
    graph: *const Graph,
    result: *const SpqrResult,
) -> *mut c_char {
    let mut buffer = Cursor::new(Vec::new());
    if write_spqr_format(&mut buffer, &*graph, &*result).is_err() {
        return ptr::null_mut();
    }
    let mut bytes = buffer.into_inner();
    bytes.push(0);
    let ptr = bytes.as_mut_ptr() as *mut c_char;
    std::mem::forget(bytes);
    ptr
}

#[no_mangle]
pub unsafe extern "C" fn spqr_string_free(s: *mut c_char) {
    if !s.is_null() {
        let len = CStr::from_ptr(s).to_bytes_with_nul().len();
        drop(Vec::from_raw_parts(s as *mut u8, len, len));
    }
}

#[cfg(test)]
mod ffi64_tests {
    use super::*;

    #[test]
    fn ffi_u64_graph_builds_k4_with_wide_backend() {
        unsafe {
            let g = spqr_graph_new_u64(4, 6);
            assert!(!g.is_null());
            assert_eq!(spqr_graph_add_nodes_u64(g, 4), 0);
            assert_eq!(spqr_graph_add_edge_u64(g, 0, 1), 0);
            assert_eq!(spqr_graph_add_edge_u64(g, 0, 2), 1);
            assert_eq!(spqr_graph_add_edge_u64(g, 0, 3), 2);
            assert_eq!(spqr_graph_add_edge_u64(g, 1, 2), 3);
            assert_eq!(spqr_graph_add_edge_u64(g, 1, 3), 4);
            assert_eq!(spqr_graph_add_edge_u64(g, 2, 3), 5);
            assert_eq!(spqr_graph_num_nodes_u64(g), 4);
            assert_eq!(spqr_graph_num_edges_u64(g), 6);

            let r = spqr_build_u64(g);
            assert!(!r.is_null());
            let t = spqr_result_tree_u64(r);
            assert!(!t.is_null());
            assert!(spqr_tree_len_u64(t) > 0);
            assert_ne!(spqr_tree_root_u64(t), u64::MAX);
            assert_ne!(spqr_tree_node_type_u64(t, spqr_tree_root_u64(t)), u8::MAX);

            let mut p1 = u64::MAX;
            let mut p2 = u64::MAX;
            spqr_tree_skeleton_poles_u64(t, spqr_tree_root_u64(t), &mut p1, &mut p2);
            assert_ne!(p1, u64::MAX);
            assert_ne!(p2, u64::MAX);

            spqr_result_free_u64(r);
            spqr_graph_free_u64(g);
        }
    }

    #[test]
    fn ffi_u64_releases_adjacency_but_keeps_edges() {
        unsafe {
            let src = [0u64, 0, 0, 1, 1, 2];
            let dst = [1u64, 2, 3, 2, 3, 3];
            let g = spqr_graph_from_arrays_u64(4, src.as_ptr(), dst.as_ptr(), src.len() as u64);
            assert!(!g.is_null());
            let r = spqr_build_u64(g);
            assert!(!r.is_null());

            spqr_graph_release_adjacency_u64(g);
            assert_eq!(spqr_graph_num_nodes_u64(g), 4);
            assert_eq!(spqr_graph_num_edges_u64(g), src.len() as u64);
            let mut copied_src = [u64::MAX; 6];
            let mut copied_dst = [u64::MAX; 6];
            assert!(spqr_graph_copy_edges_u64(
                g,
                0,
                copied_src.as_mut_ptr(),
                copied_dst.as_mut_ptr(),
                src.len() as u64,
            ));
            assert_eq!(copied_src, src);
            assert_eq!(copied_dst, dst);

            spqr_result_free_u64(r);
            spqr_graph_free_u64(g);
        }
    }

    #[test]
    fn ffi_u64_releasing_build_keeps_edge_columns() {
        unsafe {
            let src = [0u64, 0, 0, 1, 1, 2];
            let dst = [1u64, 2, 3, 2, 3, 3];
            let g = spqr_graph_from_arrays_u64(4, src.as_ptr(), dst.as_ptr(), src.len() as u64);
            assert!(!g.is_null());

            let r = spqr_build_u64_releasing(g);
            assert!(!r.is_null());
            assert_eq!(spqr_graph_num_edges_u64(g), src.len() as u64);
            let mut copied_src = [u64::MAX; 6];
            let mut copied_dst = [u64::MAX; 6];
            assert!(spqr_graph_copy_edges_u64(
                g,
                0,
                copied_src.as_mut_ptr(),
                copied_dst.as_mut_ptr(),
                src.len() as u64,
            ));
            assert_eq!(copied_src, src);
            assert_eq!(copied_dst, dst);

            spqr_result_free_u64(r);
            spqr_graph_free_u64(g);
        }
    }

    #[test]
    fn ffi_u64_releasing_build_keeps_multiedge_and_loop_endpoints() {
        unsafe {
            // loops and parallel edges need a work graph, and its new edge ids must not replace the input ids
            let src = [0u64, 3, 0, 1, 2, 3, 4, 5, 0, 1, 4, 2];
            let dst = [1u64, 3, 1, 2, 3, 4, 5, 0, 3, 4, 1, 2];
            let graph = spqr_graph_from_arrays_u64(6, src.as_ptr(), dst.as_ptr(), src.len() as u64);
            assert!(!graph.is_null());
            let expected = spqr_build_u64(graph);
            assert!(!expected.is_null());

            let actual = spqr_build_u64_releasing(graph);
            assert!(!actual.is_null());
            assert_eq!(spqr_graph_num_nodes_u64(graph), 6);
            assert_eq!(spqr_graph_num_edges_u64(graph), src.len() as u64);
            let mut copied_src = [u64::MAX; 12];
            let mut copied_dst = [u64::MAX; 12];
            assert!(spqr_graph_copy_edges_u64(
                graph,
                0,
                copied_src.as_mut_ptr(),
                copied_dst.as_mut_ptr(),
                src.len() as u64,
            ));
            assert_eq!(copied_src.map(u64::to_ne_bytes), src.map(u64::to_ne_bytes));
            assert_eq!(copied_dst.map(u64::to_ne_bytes), dst.map(u64::to_ne_bytes));
            assert!((*actual).inner.tree == (*expected).inner.tree);
            assert_eq!((*actual).self_loops_u64, (*expected).self_loops_u64);
            assert_eq!((*actual).self_loops_u64, vec![1, 11]);

            spqr_result_free_u64(actual);
            spqr_result_free_u64(expected);
            spqr_graph_free_u64(graph);
        }
    }

    #[test]
    fn ffi_u64_stats_build_preserves_tree_when_releasing_endpoints() {
        let cases: &[(u64, &[u64], &[u64])] = &[
            (1, &[0], &[0]),
            (2, &[1], &[0]),
            (2, &[1, 0, 0, 1], &[0, 0, 1, 0]),
            (4, &[2, 1, 0, 3], &[3, 2, 1, 0]),
            (4, &[0, 0, 0, 1, 1, 2], &[1, 2, 3, 2, 3, 3]),
            (
                6,
                &[0, 3, 0, 1, 2, 3, 4, 5, 0, 1, 4, 2],
                &[1, 3, 1, 2, 3, 4, 5, 0, 3, 4, 1, 2],
            ),
        ];
        unsafe {
            for &(nodes, src, dst) in cases {
                let edges = src.len() as u64;
                let original = spqr_graph_from_arrays_u64(nodes, src.as_ptr(), dst.as_ptr(), edges);
                let for_stats = spqr_graph_from_arrays_u64(nodes, src.as_ptr(), dst.as_ptr(), edges);
                let for_replay = spqr_graph_from_arrays_u64(nodes, src.as_ptr(), dst.as_ptr(), edges);
                assert!(!original.is_null() && !for_stats.is_null() && !for_replay.is_null());
                let full = spqr_build_u64_releasing(original);
                let stats = spqr_build_u64_stats_releasing(for_stats);
                let replay = spqr_build_u64_stats_consuming(for_replay);
                assert!(!full.is_null() && !stats.is_null() && !replay.is_null());

                let full_tree = &mut (*full).inner.tree;
                let stats_tree = &mut (*stats).inner.tree;
                let replay_tree = &mut (*replay).inner.tree;
                assert_eq!(full_tree.edge_to_tree_node.len(), edges as usize);
                full_tree.edge_to_tree_node = Vec::new();
                assert!(stats_tree.edge_to_tree_node.is_empty());
                assert_eq!(stats_tree.min_real_per_node.len(), stats_tree.len());
                assert!(*full_tree == *stats_tree);
                assert!(*stats_tree == *replay_tree);
                assert_eq!((*full).self_loops_u64, (*stats).self_loops_u64);
                assert_eq!((*stats).self_loops_u64, (*replay).self_loops_u64);

                full_tree.normalize();
                stats_tree.normalize();
                replay_tree.normalize();
                full_tree.compact();
                stats_tree.compact();
                replay_tree.compact();
                assert!(*full_tree == *stats_tree);
                assert!(*stats_tree == *replay_tree);

                assert_eq!(spqr_graph_num_edges_u64(for_stats), edges);
                assert_eq!(spqr_graph_num_edges_u64(for_replay), 0);
                for (id, (&src, &dst)) in src.iter().zip(dst).enumerate() {
                    assert_eq!(spqr_graph_edge_src_u64(for_stats, id as u64), src);
                    assert_eq!(spqr_graph_edge_dst_u64(for_stats, id as u64), dst);
                }
                spqr_result_free_u64(full);
                spqr_result_free_u64(stats);
                spqr_result_free_u64(replay);
                spqr_graph_free_u64(original);
                spqr_graph_free_u64(for_stats);
                spqr_graph_free_u64(for_replay);
            }
        }
    }

    #[test]
    fn ffi_u64_payload_outlives_graph() {
        unsafe {
            let src = [0u64, 0, 0, 1, 1, 2];
            let dst = [1u64, 2, 3, 2, 3, 3];
            let graph = spqr_graph_from_arrays_u64(4, src.as_ptr(), dst.as_ptr(), src.len() as u64);
            assert!(!graph.is_null());

            let result = spqr_build_u64_payload_releasing(graph);
            assert!(!result.is_null());
            assert_eq!(spqr_graph_num_edges_u64(graph), 0);
            spqr_graph_free_u64(graph);

            let tree = spqr_payload_result_tree_u64(result);
            let mut columns = std::mem::MaybeUninit::<SpqrPayloadTreeColumns64>::uninit();
            assert!(spqr_payload_tree_columns_u64(tree, columns.as_mut_ptr()));
            assert!(columns.assume_init().tree_nodes > 0);
            spqr_payload_result_free_u64(result);
        }
    }

    #[test]
    fn ffi_u64_simple_payload_matches_generic_payload() {
        unsafe {
            for (nodes, src, dst) in [
                (4, &[0u64, 0, 0, 1, 1, 2][..], &[1u64, 2, 3, 2, 3, 3][..]),
                (5, &[0, 1, 2, 3, 4, 0][..], &[1, 2, 3, 4, 0, 2][..]),
            ] {
                let create = || {
                    spqr_graph_from_arrays_u64(nodes, src.as_ptr(), dst.as_ptr(), src.len() as u64)
                };
                let generic_graph = create();
                let simple_graph = create();
                let generic = spqr_build_u64_payload_releasing(generic_graph);
                let simple = spqr_build_u64_simple_payload_releasing(simple_graph);
                assert!(!generic.is_null());
                assert!(!simple.is_null());
                let generic = Box::from_raw(generic);
                let simple = Box::from_raw(simple);
                assert!(generic.inner.tree.into_tree() == simple.inner.tree.into_tree());
                spqr_graph_free_u64(generic_graph);
                spqr_graph_free_u64(simple_graph);
            }
        }
    }

    #[test]
    fn ffi_u64_edge_storage_can_be_filled_before_adjacency() {
        unsafe {
            let src = [0u64, 0, 0, 1, 1, 2];
            let dst = [1u64, 2, 3, 2, 3, 3];
            let g = spqr_graph_new_edge_storage_u64(4, src.len() as u64);
            assert!(!g.is_null());
            let storage = spqr_graph_edge_storage_mut_u64(g);
            assert!(!storage.is_null());
            for edge in 0..src.len() {
                *storage.add(edge * 2) = dst[edge];
                *storage.add(edge * 2 + 1) = src[edge];
            }
            assert!(spqr_graph_finalize_edge_storage_u64(g));

            let r = spqr_build_u64_releasing(g);
            assert!(!r.is_null());
            let mut copied_src = [u64::MAX; 6];
            let mut copied_dst = [u64::MAX; 6];
            assert!(spqr_graph_copy_edges_u64(
                g,
                0,
                copied_src.as_mut_ptr(),
                copied_dst.as_mut_ptr(),
                src.len() as u64,
            ));
            assert_eq!(copied_src, src);
            assert_eq!(copied_dst, dst);

            spqr_result_free_u64(r);
            spqr_graph_free_u64(g);
        }
    }

    #[test]
    fn ffi_u64_split_u32_edge_storage_keeps_edges() {
        unsafe {
            assert!(spqr_graph_new_split_edge_storage_u32(u32::MAX as u64 + 1, 0).is_null());
            let src = [0u32, 0, 0, 1, 1, 2];
            let dst = [1u32, 2, 3, 2, 3, 3];
            let graph = spqr_graph_new_split_edge_storage_u32(4, src.len() as u64);
            assert!(!graph.is_null());
            assert!(spqr_graph_split_edge_storage_target_mut_u32(graph).is_null());
            assert!(!spqr_graph_finalize_edge_storage_u64(graph));
            let source = spqr_graph_split_edge_storage_source_mut_u32(graph);
            assert!(!source.is_null());
            ptr::copy_nonoverlapping(src.as_ptr(), source, src.len());
            assert!(spqr_graph_allocate_split_edge_storage_target_u32(graph));
            let target = spqr_graph_split_edge_storage_target_mut_u32(graph);
            assert!(!target.is_null());
            ptr::copy_nonoverlapping(dst.as_ptr(), target, dst.len());
            assert!(spqr_graph_finalize_edge_storage_u64(graph));
            assert!(spqr_graph_split_edge_storage_source_mut_u32(graph).is_null());
            assert!(spqr_graph_split_edge_storage_target_mut_u32(graph).is_null());

            let mut source_view = ptr::null();
            let mut target_view = ptr::null();
            assert!(spqr_graph_split_edges_u32(graph, &mut source_view, &mut target_view));
            assert_eq!(source_view, source as *const u32);
            assert_eq!(target_view, target as *const u32);
            assert_eq!(spqr_graph_num_edges_u64(graph), src.len() as u64);
            let result = spqr_build_u64_releasing(graph);
            assert!(!result.is_null());
            let mut copied_src = [u64::MAX; 6];
            let mut copied_dst = [u64::MAX; 6];
            assert!(spqr_graph_copy_edges_u64(
                graph, 0, copied_src.as_mut_ptr(), copied_dst.as_mut_ptr(), src.len() as u64,
            ));
            assert_eq!(copied_src, src.map(u64::from));
            assert_eq!(copied_dst, dst.map(u64::from));
            spqr_result_free_u64(result);
            spqr_graph_free_u64(graph);
        }
    }

    #[test]
    fn ffi_u64_split_packed_edge_storage_keeps_edges() {
        unsafe {
            let src = [0u64, 0, 0, 1, 1, 2];
            let dst = [1u64, 2, 3, 2, 3, 3];
            let g = spqr_graph_new_split_packed_edge_storage_u40(4, src.len() as u64);
            assert!(!g.is_null());

            let source_low = spqr_graph_split_packed_edge_storage_source_low_mut_u40(g);
            let source_high = spqr_graph_split_packed_edge_storage_source_high_mut_u40(g);
            assert!(!source_low.is_null() && !source_high.is_null());
            for edge in 0..src.len() {
                *source_low.add(edge) = src[edge] as u32;
                *source_high.add(edge) = (src[edge] >> 32) as u8;
            }

            assert!(spqr_graph_allocate_split_packed_edge_storage_target_u40(g));
            let target_low = spqr_graph_split_packed_edge_storage_target_low_mut_u40(g);
            let target_high = spqr_graph_split_packed_edge_storage_target_high_mut_u40(g);
            assert!(!target_low.is_null() && !target_high.is_null());
            for edge in 0..dst.len() {
                *target_low.add(edge) = dst[edge] as u32;
                *target_high.add(edge) = (dst[edge] >> 32) as u8;
            }

            assert!(spqr_graph_finalize_edge_storage_u64(g));
            let mut packed = SpqrPackedU40Column64 {
                low: ptr::null(),
                high: ptr::null(),
                count: 0,
            };
            assert!(!spqr_graph_packed_half_edges_u40(g, &mut packed));
            let mut source = SpqrPackedU40Column64 {
                low: ptr::null(),
                high: ptr::null(),
                count: 0,
            };
            let mut target = SpqrPackedU40Column64 {
                low: ptr::null(),
                high: ptr::null(),
                count: 0,
            };
            assert!(spqr_graph_split_packed_edges_u40(
                g,
                &mut source,
                &mut target
            ));
            assert_eq!(source.count, src.len() as u64);
            assert_eq!(target.count, dst.len() as u64);
            for edge in 0..src.len() {
                assert_eq!(*source.low.add(edge) as u64, src[edge]);
                assert_eq!(*target.low.add(edge) as u64, dst[edge]);
            }
            let r = spqr_build_u64_releasing(g);
            assert!(!r.is_null());
            let mut copied_src = [u64::MAX; 6];
            let mut copied_dst = [u64::MAX; 6];
            assert!(spqr_graph_copy_edges_u64(
                g,
                0,
                copied_src.as_mut_ptr(),
                copied_dst.as_mut_ptr(),
                src.len() as u64,
            ));
            assert_eq!(copied_src, src);
            assert_eq!(copied_dst, dst);

            spqr_result_free_u64(r);
            spqr_graph_free_u64(g);
        }
    }

    #[test]
    fn ffi_u32_endpoints_keep_wide_bc_exports() {
        unsafe {
            let src = [0u32, 1, 2, 1];
            let dst = [1u32, 2, 0, 1];
            let high = [0u8; 4];
            let narrow = spqr_wide_bc_tree_from_arrays_u32(
                3, src.as_ptr(), dst.as_ptr(), src.len() as u64);
            let packed = spqr_wide_bc_tree_from_packed_arrays_u40(
                3, src.as_ptr(), high.as_ptr(), dst.as_ptr(), high.as_ptr(), src.len() as u64);
            assert!(!narrow.is_null() && !packed.is_null());
            let mut node_offsets = [0u64; 3];
            let mut nodes = [0u64; 4];
            let mut edge_offsets = [0u64; 3];
            let mut edges = [0u64; 4];
            assert!(spqr_wide_bc_tree_bulk_export_u64(narrow, node_offsets.as_mut_ptr(),
                nodes.as_mut_ptr(), edge_offsets.as_mut_ptr(), edges.as_mut_ptr(), ptr::null_mut()));
            assert_eq!(node_offsets, [0, 3, 4]);
            assert_eq!(nodes, [0, 1, 2, 1]);
            let mut expected_edges = [0u64; 4];
            assert!(spqr_wide_bc_tree_bulk_export_u64(packed, ptr::null_mut(),
                ptr::null_mut(), ptr::null_mut(), expected_edges.as_mut_ptr(), ptr::null_mut()));
            assert_eq!(edges, expected_edges);
            spqr_wide_bc_tree_free_u64(narrow);
            spqr_wide_bc_tree_free_u64(packed);
            let empty = spqr_wide_bc_tree_from_arrays_u32(0, ptr::null(), ptr::null(), 0);
            assert!(!empty.is_null());
            spqr_wide_bc_tree_free_u64(empty);
            assert!(spqr_wide_bc_tree_from_arrays_u32(3, ptr::null(), dst.as_ptr(), 1).is_null());
            assert!(spqr_wide_bc_tree_from_arrays_u32(3, src.as_ptr(), dst.as_ptr(), u64::MAX).is_null());
            assert!(spqr_wide_bc_tree_from_arrays_u32(2, src.as_ptr(), dst.as_ptr(), 4).is_null());
        }
    }

    #[test]
    fn ffi_wide_bc_tree_exports_u64_offsets() {
        unsafe {
            let src = [0u64, 0, 1, 1, 2];
            let dst = [0u64, 1, 2, 1, 2];
            let tree =
                spqr_wide_bc_tree_from_arrays_u64(3, src.as_ptr(), dst.as_ptr(), src.len() as u64);
            assert!(!tree.is_null());

            let mut components = 0;
            let mut blocks = 0;
            let mut total_nodes = 0;
            let mut total_edges = 0;
            let mut cuts = 0;
            spqr_wide_bc_tree_get_sizes_u64(
                tree,
                &mut components,
                &mut blocks,
                &mut total_nodes,
                &mut total_edges,
                &mut cuts,
            );
            assert_eq!((components, blocks, total_edges, cuts), (1, 5, 5, 1));
            assert!(spqr_wide_bc_tree_is_cut_vertex_u64(tree, 1));
            assert!(!spqr_wide_bc_tree_is_biconnected_u64(tree));

            let mut node_offsets = vec![0; blocks as usize + 1];
            let mut nodes = vec![0; total_nodes as usize];
            let mut edge_offsets = vec![0; blocks as usize + 1];
            let mut edges = vec![0; total_edges as usize];
            let mut cut_vertices = vec![0; cuts as usize];
            assert!(spqr_wide_bc_tree_bulk_export_u64(
                tree,
                node_offsets.as_mut_ptr(),
                nodes.as_mut_ptr(),
                edge_offsets.as_mut_ptr(),
                edges.as_mut_ptr(),
                cut_vertices.as_mut_ptr(),
            ));

            let mut view_nodes_len = 0;
            let mut view_edges_len = 0;
            let mut view_cuts_len = 0;
            let view_nodes = spqr_wide_bc_tree_nodes_u64(tree, &mut view_nodes_len);
            let view_edges = spqr_wide_bc_tree_edges_u64(tree, &mut view_edges_len);
            let view_cuts = spqr_wide_bc_tree_cut_vertices_u64(tree, &mut view_cuts_len);
            assert_eq!(view_nodes_len, total_nodes);
            assert_eq!(view_edges_len, total_edges);
            assert_eq!(view_cuts_len, cuts);
            assert_eq!(
                std::slice::from_raw_parts(view_nodes, view_nodes_len as usize),
                nodes.as_slice()
            );
            assert_eq!(
                std::slice::from_raw_parts(view_edges, view_edges_len as usize),
                edges.as_slice()
            );
            assert_eq!(
                std::slice::from_raw_parts(view_cuts, view_cuts_len as usize),
                cut_vertices.as_slice()
            );

            assert_eq!(node_offsets[0], 0);
            assert_eq!(node_offsets[blocks as usize], total_nodes);
            assert_eq!(edge_offsets[0], 0);
            assert_eq!(edge_offsets[blocks as usize], total_edges);
            edges.sort_unstable();
            assert_eq!(edges, vec![0, 1, 2, 3, 4]);
            assert_eq!(cut_vertices, vec![1]);

            spqr_wide_bc_tree_free_u64(tree);
        }
    }

    #[test]
    fn ffi_packed_wide_bc_tree_expands_implicit_nodes() {
        unsafe {
            let src = [0u32, 1, 2, 1];
            let dst = [1u32, 2, 0, 1];
            let high = [0u8; 4];
            let tree = spqr_wide_bc_tree_from_packed_arrays_u40(
                3,
                src.as_ptr(),
                high.as_ptr(),
                dst.as_ptr(),
                high.as_ptr(),
                src.len() as u64,
            );
            assert!(!tree.is_null());
            assert_eq!(spqr_wide_bc_tree_identity_node_prefix_u64(tree), 3);

            let mut components = 0;
            let mut blocks = 0;
            let mut total_nodes = 0;
            let mut total_edges = 0;
            let mut cuts = 0;
            spqr_wide_bc_tree_get_sizes_u64(
                tree,
                &mut components,
                &mut blocks,
                &mut total_nodes,
                &mut total_edges,
                &mut cuts,
            );
            assert_eq!(
                (components, blocks, total_nodes, total_edges, cuts),
                (1, 2, 4, 4, 0)
            );

            let mut node_offsets = vec![0; blocks as usize + 1];
            let mut nodes = vec![0; total_nodes as usize];
            assert!(spqr_wide_bc_tree_bulk_export_u64(
                tree,
                node_offsets.as_mut_ptr(),
                nodes.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ));
            assert_eq!(node_offsets, vec![0, 3, 4]);
            assert_eq!(nodes, vec![0, 1, 2, 1]);

            let mut low = ptr::null();
            let mut high = ptr::null();
            let mut length = 0;
            assert!(spqr_wide_bc_tree_nodes_u40(
                tree,
                &mut low,
                &mut high,
                &mut length
            ));
            assert_eq!(length, 1);
            assert_eq!(*low, 1);
            assert_eq!(*high, 0);
            spqr_wide_bc_tree_free_u64(tree);
        }
    }

    #[test]
    fn ffi_packed_wide_bc_tree_expands_implicit_edges() {
        unsafe {
            let src = [0u32, 1, 2];
            let dst = [1u32, 2, 0];
            let high = [0u8; 3];
            let tree = spqr_wide_bc_tree_from_packed_arrays_u40(
                3,
                src.as_ptr(),
                high.as_ptr(),
                dst.as_ptr(),
                high.as_ptr(),
                src.len() as u64,
            );
            assert!(!tree.is_null());
            assert_eq!(spqr_wide_bc_tree_identity_edge_prefix_u64(tree), 3);

            let mut components = 0;
            let mut blocks = 0;
            let mut total_nodes = 0;
            let mut total_edges = 0;
            let mut cuts = 0;
            spqr_wide_bc_tree_get_sizes_u64(
                tree,
                &mut components,
                &mut blocks,
                &mut total_nodes,
                &mut total_edges,
                &mut cuts,
            );
            assert_eq!(
                (components, blocks, total_nodes, total_edges, cuts),
                (1, 1, 3, 3, 0)
            );

            let mut edge_offsets = vec![0; blocks as usize + 1];
            let mut edges = vec![0; total_edges as usize];
            assert!(spqr_wide_bc_tree_bulk_export_u64(
                tree,
                ptr::null_mut(),
                ptr::null_mut(),
                edge_offsets.as_mut_ptr(),
                edges.as_mut_ptr(),
                ptr::null_mut(),
            ));
            assert_eq!(edge_offsets, vec![0, 3]);
            assert_eq!(edges, vec![0, 1, 2]);

            let mut low = ptr::null();
            let mut high = ptr::null();
            let mut length = 0;
            assert!(spqr_wide_bc_tree_edges_u40(
                tree,
                &mut low,
                &mut high,
                &mut length
            ));
            assert_eq!(length, 0);
            spqr_wide_bc_tree_free_u64(tree);
        }
    }

    #[test]
    fn ffi_compact_wide_bc_tree_rejects_node_export() {
        unsafe {
            let src = [0u32, 1, 2];
            let dst = [1u32, 2, 0];
            let high = [0u8; 3];
            let tree = spqr_wide_bc_tree_from_packed_arrays_compact_u40(
                3,
                src.as_ptr(),
                high.as_ptr(),
                dst.as_ptr(),
                high.as_ptr(),
                src.len() as u64,
            );
            assert!(!tree.is_null());

            let mut offsets = [u64::MAX; 2];
            let mut nodes = [u64::MAX; 3];
            assert!(!spqr_wide_bc_tree_bulk_export_u64(
                tree,
                offsets.as_mut_ptr(),
                nodes.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ));
            assert!(spqr_wide_bc_tree_bulk_export_u64(
                tree,
                offsets.as_mut_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            ));
            assert_eq!(offsets, [0, 3]);
            spqr_wide_bc_tree_free_u64(tree);
        }
    }

    fn tree_snapshot_u32(tree: &crate::SpqrTree) -> Vec<String> {
        fn wid(v: u32) -> u64 {
            if v == u32::MAX {
                u64::MAX
            } else {
                v as u64
            }
        }
        let mut out = Vec::new();
        out.push(format!("root:{}", wid(tree.root.0)));
        out.push(format!(
            "parents:{:?}",
            tree.node_parents
                .iter()
                .map(|v| wid(v.0))
                .collect::<Vec<_>>()
        ));
        out.push(format!(
            "types:{:?}",
            tree.node_types
                .iter()
                .map(|t| match t {
                    crate::SpqrNodeType::S => 0u8,
                    crate::SpqrNodeType::P => 1,
                    crate::SpqrNodeType::R => 2,
                })
                .collect::<Vec<_>>()
        ));
        out.push(format!(
            "children_offsets:{:?}",
            tree.children_offsets
                .iter()
                .map(|&v| v as u64)
                .collect::<Vec<_>>()
        ));
        out.push(format!(
            "children:{:?}",
            tree.children.iter().map(|v| wid(v.0)).collect::<Vec<_>>()
        ));
        out.push(format!(
            "skeleton_offsets:{:?}",
            tree.skeleton_offsets
                .iter()
                .map(|&v| v as u64)
                .collect::<Vec<_>>()
        ));
        out.push(format!(
            "skeleton_num_nodes:{:?}",
            tree.skeleton_num_nodes
                .iter()
                .map(|&v| v as u64)
                .collect::<Vec<_>>()
        ));
        out.push(format!(
            "node_mapping_offsets:{:?}",
            tree.node_mapping_offsets
                .iter()
                .map(|&v| v as u64)
                .collect::<Vec<_>>()
        ));
        out.push(format!(
            "node_mapping:{:?}",
            tree.node_mapping
                .iter()
                .map(|v| wid(v.0))
                .collect::<Vec<_>>()
        ));
        out.push(format!(
            "edge_to_tree:{:?}",
            tree.edge_to_tree_node
                .iter()
                .map(|v| wid(v.0))
                .collect::<Vec<_>>()
        ));
        out.push(format!(
            "skel:{:?}",
            tree.skeleton_edges
                .iter()
                .map(|e| (
                    wid(e.src.0),
                    wid(e.dst.0),
                    wid(e.real_edge.0),
                    wid(e.virtual_id),
                    wid(e.twin_tree_node.0),
                    wid(e.twin_edge_idx)
                ))
                .collect::<Vec<_>>()
        ));
        out
    }

    fn tree_snapshot_u64(tree: &crate::wide::SpqrTree) -> Vec<String> {
        let mut out = Vec::new();
        out.push(format!("root:{}", tree.root.0));
        out.push(format!(
            "parents:{:?}",
            tree.node_parents.iter().map(|v| v.0).collect::<Vec<_>>()
        ));
        out.push(format!(
            "types:{:?}",
            tree.node_types
                .iter()
                .map(|t| match t {
                    crate::wide::SpqrNodeType::S => 0u8,
                    crate::wide::SpqrNodeType::P => 1,
                    crate::wide::SpqrNodeType::R => 2,
                })
                .collect::<Vec<_>>()
        ));
        out.push(format!("children_offsets:{:?}", tree.children_offsets));
        out.push(format!(
            "children:{:?}",
            tree.children.iter().map(|v| v.0).collect::<Vec<_>>()
        ));
        out.push(format!("skeleton_offsets:{:?}", tree.skeleton_offsets));
        out.push(format!("skeleton_num_nodes:{:?}", tree.skeleton_num_nodes));
        out.push(format!(
            "node_mapping_offsets:{:?}",
            tree.node_mapping_offsets
        ));
        out.push(format!(
            "node_mapping:{:?}",
            tree.node_mapping.iter().map(|v| v.0).collect::<Vec<_>>()
        ));
        out.push(format!(
            "edge_to_tree:{:?}",
            tree.edge_to_tree_node
                .iter()
                .map(|v| v.0)
                .collect::<Vec<_>>()
        ));
        out.push(format!(
            "skel:{:?}",
            tree.skeleton_edges
                .iter()
                .map(|e| (
                    e.src.0,
                    e.dst.0,
                    e.real_edge.0,
                    e.virtual_id,
                    e.twin_tree_node.0,
                    e.twin_edge_idx
                ))
                .collect::<Vec<_>>()
        ));
        out
    }

    #[test]
    fn wide_backend_matches_u32_backend_on_canonical_small_graphs() {
        let cases: &[(usize, &[(u32, u32)])] = &[
            (2, &[(0, 1)]),
            (2, &[(0, 1), (0, 1), (0, 1)]),
            (5, &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]),
            (4, &[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
            (4, &[(0, 1), (1, 2), (2, 0), (0, 3), (3, 1)]),
            (4, &[(0, 1), (1, 2), (2, 0), (1, 3), (3, 2)]),
            (
                10,
                &[
                    (6, 7),
                    (4, 5),
                    (2, 3),
                    (3, 4),
                    (7, 8),
                    (5, 8),
                    (2, 4),
                    (0, 9),
                    (0, 1),
                    (1, 5),
                    (0, 3),
                    (8, 9),
                    (2, 6),
                ],
            ),
            (
                23,
                &[
                    (0, 9),
                    (9, 1),
                    (1, 10),
                    (10, 2),
                    (2, 11),
                    (11, 3),
                    (3, 4),
                    (4, 5),
                    (5, 6),
                    (6, 12),
                    (12, 7),
                    (7, 8),
                    (0, 13),
                    (13, 8),
                    (3, 5),
                    (1, 14),
                    (14, 2),
                    (5, 2),
                    (6, 15),
                    (15, 7),
                    (2, 16),
                    (16, 3),
                    (2, 7),
                    (6, 1),
                    (1, 5),
                    (4, 17),
                    (17, 6),
                    (1, 4),
                    (5, 0),
                    (0, 18),
                    (18, 8),
                    (3, 7),
                    (4, 19),
                    (19, 6),
                    (8, 3),
                    (2, 20),
                    (20, 3),
                    (4, 21),
                    (21, 6),
                    (6, 0),
                    (0, 22),
                    (22, 1),
                ],
            ),
        ];
        for (case_idx, (n, edges)) in cases.iter().enumerate() {
            let mut g32 = crate::Graph::with_capacity(*n, edges.len());
            g32.add_nodes_fast(*n);
            let mut g64 = crate::wide::Graph::with_capacity(*n, edges.len());
            g64.add_nodes_fast(*n);
            for &(u, v) in *edges {
                g32.add_edge(crate::NodeId(u), crate::NodeId(v));
                g64.add_edge(crate::wide::NodeId(u as u64), crate::wide::NodeId(v as u64));
            }
            let r32 = crate::build_spqr(&g32);
            let r64 = crate::wide::build_spqr_releasing::<false>(&mut g64, true);
            assert_eq!(
                r32.self_loops
                    .iter()
                    .map(|e| e.0 as u64)
                    .collect::<Vec<_>>(),
                r64.self_loops.iter().map(|e| e.0).collect::<Vec<_>>(),
                "self-loops mismatch in case {case_idx}"
            );
            assert_eq!(
                tree_snapshot_u32(&r32.tree),
                tree_snapshot_u64(&r64.tree),
                "tree mismatch in case {case_idx}"
            );
        }
    }

    #[test]
    fn ffi_u64_uses_wide_ids_and_checks_graph_bounds() {
        assert_eq!(std::mem::size_of::<crate::wide::NodeId>(), 8);
        assert_eq!(std::mem::size_of::<crate::wide::EdgeId>(), 8);
        assert_eq!(std::mem::size_of::<crate::wide::TreeNodeId>(), 8);

        unsafe {
            let g = spqr_graph_new_u64(u32::MAX as u64 + 1, 0);
            assert!(!g.is_null());
            assert_eq!(spqr_graph_num_nodes_u64(g), 0);
            assert_eq!(spqr_graph_add_edge_u64(g, 0, u32::MAX as u64 + 1), u64::MAX);
            spqr_graph_free_u64(g);
        }

        unsafe {
            let src = [0u64, 1, 2];
            let dst = [1u64, 2, u32::MAX as u64 + 1];
            assert!(spqr_graph_from_arrays_u64(3, src.as_ptr(), dst.as_ptr(), 3).is_null());
            assert!(
                spqr_graph_from_arrays_u64(0, std::ptr::null(), std::ptr::null(), u64::MAX)
                    .is_null()
            );
        }
    }
}
