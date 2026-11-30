#![allow(clippy::missing_safety_doc)]

use crate::sp_compress::direct::{
    try_compress_degree2_direct_graph, try_compress_degree2_direct_indexed,
    try_compress_degree2_direct_input_edges,
};
use crate::sp_compress::direct_wide::{
    decode_u40_endpoint, edge_selection_u40, edge_selection_u64,
    try_compress_degree2_direct_indexed_subset_u32, try_compress_degree2_direct_indexed_subset_u40,
    try_compress_degree2_direct_indexed_subset_u64, try_compress_degree2_direct_indexed_u32,
    try_compress_degree2_direct_indexed_u32_deferred_core_nodes,
    try_compress_degree2_direct_indexed_u40, try_compress_degree2_direct_indexed_u64,
    EdgeSelection,
};
use crate::sp_compress::integration::{
    build_core_spqr_parts_fast, build_core_spqr_parts_fast32,
    core_edges_have_no_non_loop_parallel, CompressAndSpqrResult, CoreNodeMapper,
};
use crate::sp_compress::logical_plan::{
    LogicalPlan, LogicalSkeletonEdge, LogicalSkeletonScratch,
};
use crate::sp_compress::reduction::{
    compress_borrowed, compress_borrowed_timed, compress_borrowed_with_max_original_edge_id,
    CompressionTimings,
};
use crate::sp_compress::types::{ChildRef, CompressionStats, CoreEdge, InputEdge, SpNode, SpTree};
use crate::{EdgeId, Graph, NodeId, SkeletonEdge, SpqrNodeType, SpqrResult, SpqrTree, TreeNodeId};
use std::ptr;
use std::slice;
use std::time::Instant;

// optional timeline callback, not called per edge. Keep it alive until all workers join
static REDUCTION_OBSERVER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[no_mangle]
pub extern "C" fn sp_compress_set_reduction_observer(observer: Option<extern "C" fn(u8)>) {
    REDUCTION_OBSERVER.store(observer.map_or(0, |f| f as usize), std::sync::atomic::Ordering::Release);
}
struct ReductionObservation(Option<extern "C" fn(u8)>);
impl ReductionObservation {
    fn begin() -> Self {
        let address = REDUCTION_OBSERVER.load(std::sync::atomic::Ordering::Acquire);
        let callback = if address == 0 { None } else {
            Some(unsafe { std::mem::transmute::<usize, extern "C" fn(u8)>(address) })
        };
        if let Some(f) = callback { f(1); }
        Self(callback)
    }
}
impl Drop for ReductionObservation {
    fn drop(&mut self) { if let Some(f) = self.0 { f(0); } }
}

// Optional stats from each worker. The C++ side always reads them out, even on exceptions
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct SpCompressObservation {
    pub compression_ns: u64,
    pub spqr_ns: u64,
    pub compression_calls: u64,
    pub spqr_phases: u64,
    pub spqr_kernel_calls: u64,
}

std::thread_local! {
    static QUERY_OBSERVATION: std::cell::Cell<Option<SpCompressObservation>> =
        const { std::cell::Cell::new(None) };
}

#[no_mangle]
pub extern "C" fn sp_compress_observation_begin() -> u8 {
    QUERY_OBSERVATION.with(|cell| {
        if cell.get().is_some() { return 0; }
        cell.set(Some(SpCompressObservation::default()));
        1
    })
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_observation_end(
    out: *mut SpCompressObservation,
) -> u8 {
    QUERY_OBSERVATION.with(|cell| {
        let Some(value) = cell.take() else { return 0; };
        if !out.is_null() { *out = value; }
        1
    })
}

pub(crate) fn observation_start() -> Option<Instant> {
    QUERY_OBSERVATION.with(|cell| cell.get().map(|_| Instant::now()))
}

fn observation_add(target: &mut u64, amount: u64) {
    *target = target.checked_add(amount).expect("stats phase counter overflow");
}

pub(crate) fn observation_compression_end(start: Option<Instant>) {
    let Some(start) = start else { return; };
    let ns = u64::try_from(start.elapsed().as_nanos()).expect("stats phase duration overflow");
    QUERY_OBSERVATION.with(|cell| {
        if let Some(mut value) = cell.get() {
            observation_add(&mut value.compression_ns, ns);
            observation_add(&mut value.compression_calls, 1);
            cell.set(Some(value));
        }
    });
}

pub(crate) fn observation_spqr_end(start: Option<Instant>, kernel_executed: bool) {
    let Some(start) = start else { return; };
    let ns = if kernel_executed {
        u64::try_from(start.elapsed().as_nanos()).expect("stats phase duration overflow")
    } else { 0 };
    QUERY_OBSERVATION.with(|cell| {
        if let Some(mut value) = cell.get() {
            observation_add(&mut value.spqr_ns, ns);
            observation_add(&mut value.spqr_phases, 1);
            observation_add(&mut value.spqr_kernel_calls, u64::from(kernel_executed));
            cell.set(Some(value));
        }
    });
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct InputEdge64 {
    pub u: u64,
    pub v: u64,
    pub original_edge_id: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpCompressEdgeSelection {
    pub packed_u40_low_ptr: *const u32,
    pub packed_u40_high_ptr: *const u8,
    pub packed_u64_ptr: *const u64,
    pub identity_prefix_len: u64,
    pub total_len: u64,
    pub begin: u64,
    pub count: u64,
}

const EDGE_CONVERSION_PARALLEL_THRESHOLD: usize = 1 << 20;

#[inline]
fn checked_u64_to_u32(value: u64) -> Option<u32> {
    if value <= u32::MAX as u64 {
        Some(value as u32)
    } else {
        None
    }
}

#[inline]
fn checked_u64_to_usize(value: u64) -> Option<usize> {
    if value <= usize::MAX as u64 {
        Some(value as usize)
    } else {
        None
    }
}

unsafe fn ffi_slice<'a, T>(ptr: *const T, len: u64) -> Option<&'a [T]> {
    let len = checked_u64_to_usize(len)?;
    if len.checked_mul(std::mem::size_of::<T>())? > isize::MAX as usize {
        return None;
    }
    if ptr.is_null() && len != 0 {
        return None;
    }
    Some(if len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    })
}

unsafe fn wide_ffi_slices<'a>(
    edges_ptr: *const InputEdge64,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
) -> Option<(&'a [InputEdge64], &'a [u8])> {
    Some((
        ffi_slice(edges_ptr, edges_len)?,
        ffi_slice(contractible_ptr, contractible_len)?,
    ))
}

unsafe fn wide_indexed_slices<'a>(
    src_ptr: *const u64,
    dst_ptr: *const u64,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
) -> Option<(&'a [u64], &'a [u64], &'a [u8])> {
    Some((
        ffi_slice(src_ptr, edges_len)?,
        ffi_slice(dst_ptr, edges_len)?,
        ffi_slice(contractible_ptr, contractible_len)?,
    ))
}

struct WideIndexedU40Slices<'a> {
    src_low: &'a [u32],
    dst_low: &'a [u32],
    src_high: &'a [u8],
    dst_high: &'a [u8],
    contractible: &'a [u8],
}

unsafe fn wide_indexed_u40_slices<'a>(
    src_low_ptr: *const u32,
    dst_low_ptr: *const u32,
    src_high_ptr: *const u8,
    dst_high_ptr: *const u8,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
) -> Option<WideIndexedU40Slices<'a>> {
    Some(WideIndexedU40Slices {
        src_low: ffi_slice(src_low_ptr, edges_len)?,
        dst_low: ffi_slice(dst_low_ptr, edges_len)?,
        src_high: ffi_slice(src_high_ptr, edges_len)?,
        dst_high: ffi_slice(dst_high_ptr, edges_len)?,
        contractible: ffi_slice(contractible_ptr, contractible_len)?,
    })
}

unsafe fn indexed_subset_selection<'a>(
    selection_ptr: *const SpCompressEdgeSelection,
) -> Option<EdgeSelection<'a>> {
    if selection_ptr.is_null() {
        return None;
    }
    let selection = &*selection_ptr;
    let packed_len = selection
        .total_len
        .checked_sub(selection.identity_prefix_len)?;
    match (
        selection.packed_u40_low_ptr.is_null(),
        selection.packed_u40_high_ptr.is_null(),
        selection.packed_u64_ptr.is_null(),
    ) {
        (true, true, true) if packed_len == 0 => edge_selection_u64(
            selection.identity_prefix_len,
            selection.total_len,
            selection.begin,
            selection.count,
            &[],
        ),
        (true, true, false) => edge_selection_u64(
            selection.identity_prefix_len,
            selection.total_len,
            selection.begin,
            selection.count,
            ffi_slice(selection.packed_u64_ptr, packed_len)?,
        ),
        (false, false, true) => edge_selection_u40(
            selection.identity_prefix_len,
            selection.total_len,
            selection.begin,
            selection.count,
            ffi_slice(selection.packed_u40_low_ptr, packed_len)?,
            ffi_slice(selection.packed_u40_high_ptr, packed_len)?,
        ),
        _ => None,
    }
}

fn downcast_u64_edges(n_nodes: u64, edges: &[InputEdge64]) -> Option<(u32, Vec<InputEdge>)> {
    let n32 = checked_u64_to_u32(n_nodes)?;
    if edges.len() > u32::MAX as usize {
        return None;
    }

    let workers = crate::spqr_thread_count()
        .min(edges.len().div_ceil(EDGE_CONVERSION_PARALLEL_THRESHOLD))
        .max(1);

    if workers == 1 {
        let mut out = Vec::with_capacity(edges.len());
        for e in edges {
            out.push(InputEdge {
                u: NodeId(checked_u64_to_u32(e.u)?),
                v: NodeId(checked_u64_to_u32(e.v)?),
                original_edge_id: EdgeId(checked_u64_to_u32(e.original_edge_id)?),
            });
        }
        return Some((n32, out));
    } else {
        let mut out = vec![InputEdge::default(); edges.len()];
        let chunk_len = edges.len().div_ceil(workers);
        let failed = std::sync::atomic::AtomicBool::new(false);
        let failed = &failed;
        std::thread::scope(|scope| {
            for (out_chunk, edge_chunk) in out.chunks_mut(chunk_len).zip(edges.chunks(chunk_len)) {
                scope.spawn(move || {
                    for (dst, e) in out_chunk.iter_mut().zip(edge_chunk) {
                        let Some(u) = checked_u64_to_u32(e.u) else {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        };
                        let Some(v) = checked_u64_to_u32(e.v) else {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        };
                        let Some(original_edge_id) = checked_u64_to_u32(e.original_edge_id) else {
                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        };
                        *dst = InputEdge {
                            u: NodeId(u),
                            v: NodeId(v),
                            original_edge_id: EdgeId(original_edge_id),
                        };
                    }
                });
            }
        });
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        Some((n32, out))
    }
}

fn parallel_wide_edge_map<F>(
    len: usize,
    fill: F,
) -> Option<Vec<crate::sp_compress::wide::InputEdge>>
where
    F: Fn(usize) -> Option<crate::sp_compress::wide::InputEdge> + Send + Sync,
{
    let workers = crate::spqr_thread_count()
        .min(len.div_ceil(EDGE_CONVERSION_PARALLEL_THRESHOLD))
        .max(1);
    if workers == 1 {
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(fill(i)?);
        }
        return Some(out);
    }

    let mut out = vec![crate::sp_compress::wide::InputEdge::default(); len];
    let chunk_len = len.div_ceil(workers);
    let failed = std::sync::atomic::AtomicBool::new(false);
    let failed = &failed;
    let fill = &fill;
    std::thread::scope(|scope| {
        for (chunk_index, out_chunk) in out.chunks_mut(chunk_len).enumerate() {
            scope.spawn(move || {
                let start = chunk_index * chunk_len;
                for (offset, dst) in out_chunk.iter_mut().enumerate() {
                    let Some(edge) = fill(start + offset) else {
                        failed.store(true, std::sync::atomic::Ordering::Relaxed);
                        return;
                    };
                    *dst = edge;
                }
            });
        }
    });
    if failed.load(std::sync::atomic::Ordering::Relaxed) {
        None
    } else {
        Some(out)
    }
}

fn wide_edges_from_ffi(edges: &[InputEdge64]) -> Option<Vec<crate::sp_compress::wide::InputEdge>> {
    parallel_wide_edge_map(edges.len(), |i| {
        let e = edges[i];
        (e.original_edge_id < crate::sp_compress::wide::TAG_BIT).then_some(
            crate::sp_compress::wide::InputEdge {
                u: crate::wide::NodeId(e.u),
                v: crate::wide::NodeId(e.v),
                original_edge_id: crate::wide::EdgeId(e.original_edge_id),
            },
        )
    })
}

fn wide_edges_from_ffi_dense(
    edges: &[InputEdge64],
) -> Option<Vec<crate::sp_compress::wide::InputEdge>> {
    parallel_wide_edge_map(edges.len(), |i| {
        let e = edges[i];
        (e.original_edge_id == i as u64 && e.original_edge_id < crate::sp_compress::wide::TAG_BIT)
            .then_some(crate::sp_compress::wide::InputEdge {
                u: crate::wide::NodeId(e.u),
                v: crate::wide::NodeId(e.v),
                original_edge_id: crate::wide::EdgeId(e.original_edge_id),
            })
    })
}

fn wide_edges_from_arrays<T: Copy + Into<u64> + Sync>(
    src: &[T],
    dst: &[T],
) -> Option<Vec<crate::sp_compress::wide::InputEdge>> {
    if src.len() != dst.len() {
        return None;
    }
    parallel_wide_edge_map(src.len(), |i| {
        if (i as u64) >= crate::sp_compress::wide::TAG_BIT {
            return None;
        }
        Some(crate::sp_compress::wide::InputEdge {
            u: crate::wide::NodeId(src[i].into()),
            v: crate::wide::NodeId(dst[i].into()),
            original_edge_id: crate::wide::EdgeId(i as u64),
        })
    })
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct SpCompressTimings {
    pub t_compress_us: u64,
    pub t_build_spqr_core_us: u64,
    pub t_reconstruct_us: u64,
    pub t_normalize_us: u64,

    pub t_canonicalize_us: u64,
    pub t_canon_root_us: u64,
    pub t_canon_node_order_us: u64,
    pub t_canon_edge_orient_us: u64,
    pub t_canon_move_root_us: u64,

    pub t_reconstruct_build_builder_us: u64,
    pub t_reconstruct_normalize_in_place_us: u64,
    pub t_reconstruct_finalize_us: u64,
    pub t_reconstruct_defensive_normalize_us: u64,

    pub t_core_remap_us: u64,
    pub t_core_graph_build_us: u64,
    pub t_core_spqr_raw_us: u64,
    pub t_handle_wrap_us: u64,
    pub t_total_us: u64,

    pub t_compress_input_edges_us: u64,
    pub t_compress_init_work_us: u64,
    pub t_compress_init_dirty_us: u64,
    pub t_compress_reduce_series_us: u64,
    pub t_compress_reduce_parallel_us: u64,
    pub t_compress_materialize_us: u64,
    pub t_compress_cleanup_us: u64,
    pub t_compress_canon_series_us: u64,
    pub t_compress_sort_core_edges_us: u64,
    pub t_compress_collect_core_nodes_us: u64,
    pub t_compress_stats_shrink_us: u64,

    pub t_spqr_self_loop_scan_us: u64,
    pub t_spqr_precheck_us: u64,
    pub t_spqr_split_multi_edges_us: u64,
    pub t_spqr_work_graph_us: u64,
    pub t_spqr_triconn_us: u64,
    pub t_spqr_relabel_us: u64,
    pub t_spqr_combine_us: u64,
    pub t_spqr_merge_us: u64,
    pub t_spqr_assemble_us: u64,
    pub t_spqr_tree_total_us: u64,

    pub c_spqr_multi_components: u64,
    pub c_spqr_triconn_components: u64,
    pub c_spqr_precombine_components: u64,
    pub c_spqr_combined_components: u64,
    pub c_spqr_merged_components: u64,
    pub c_spqr_merged_real_edges: u64,
    pub c_spqr_merged_virtual_incidences: u64,
    pub c_spqr_virtual_id_span: u64,
    pub c_spqr_tree_nodes: u64,
    pub c_spqr_tree_edges: u64,
    pub c_spqr_tree_skeleton_edges: u64,
    pub c_spqr_tree_virtual_incidences: u64,
}

fn fill_production_reconstruct_timings(
    timings: &mut SpCompressTimings,
    rt: crate::sp_compress::reconstruct::ReconstructTimings,
) {
    timings.t_reconstruct_build_builder_us = rt.t_build_builder_us;
    timings.t_reconstruct_normalize_in_place_us = rt.t_normalize_in_place_us;
    timings.t_reconstruct_finalize_us = rt.t_finalize_us;
    timings.t_reconstruct_defensive_normalize_us = rt.t_defensive_normalize_us;

    timings.t_reconstruct_us =
        rt.t_build_builder_us + rt.t_finalize_us + rt.t_defensive_normalize_us;
    timings.t_normalize_us = rt.t_normalize_in_place_us;

    timings.t_canon_root_us = rt.t_canon_root_us;
    timings.t_canon_node_order_us = rt.t_canon_node_order_us;
    timings.t_canon_edge_orient_us = rt.t_canon_edge_orient_us;
    timings.t_canon_move_root_us = rt.t_canon_move_root_us;

    timings.t_canonicalize_us = rt.t_canon_root_us
        + rt.t_canon_node_order_us
        + rt.t_canon_edge_orient_us
        + rt.t_canon_move_root_us;
}

fn fill_wide_production_reconstruct_timings(
    timings: &mut SpCompressTimings,
    rt: crate::sp_compress::reconstruct_wide::ReconstructTimings,
) {
    timings.t_reconstruct_build_builder_us = rt.t_build_builder_us;
    timings.t_reconstruct_normalize_in_place_us = rt.t_normalize_in_place_us;
    timings.t_reconstruct_finalize_us = rt.t_finalize_us;
    timings.t_reconstruct_defensive_normalize_us = rt.t_defensive_normalize_us;

    timings.t_reconstruct_us =
        rt.t_build_builder_us + rt.t_finalize_us + rt.t_defensive_normalize_us;
    timings.t_normalize_us = rt.t_normalize_in_place_us;

    timings.t_canon_root_us = rt.t_canon_root_us;
    timings.t_canon_node_order_us = rt.t_canon_node_order_us;
    timings.t_canon_edge_orient_us = rt.t_canon_edge_orient_us;
    timings.t_canon_move_root_us = rt.t_canon_move_root_us;

    timings.t_canonicalize_us = rt.t_canon_root_us
        + rt.t_canon_node_order_us
        + rt.t_canon_edge_orient_us
        + rt.t_canon_move_root_us;
}

fn fill_compression_timings(timings: &mut SpCompressTimings, ct: CompressionTimings) {
    timings.t_compress_input_edges_us = ct.t_input_edges_us;
    timings.t_compress_init_work_us = ct.t_init_work_us;
    timings.t_compress_init_dirty_us = ct.t_init_dirty_us;
    timings.t_compress_reduce_series_us = ct.t_reduce_series_us;
    timings.t_compress_reduce_parallel_us = ct.t_reduce_parallel_us;
    timings.t_compress_materialize_us = ct.t_materialize_us;
    timings.t_compress_cleanup_us = ct.t_cleanup_us;
    timings.t_compress_canon_series_us = ct.t_canon_series_us;
    timings.t_compress_sort_core_edges_us = ct.t_sort_core_edges_us;
    timings.t_compress_collect_core_nodes_us = ct.t_collect_core_nodes_us;
    timings.t_compress_stats_shrink_us = ct.t_stats_shrink_us;
}

#[repr(C)]
pub struct MacroTreeFfi {
    pub macros_ptr: *const SpNode,
    pub macros_len: u64,
    pub children_ptr: *const ChildRef,
    pub children_len: u64,
    pub core_edges_ptr: *const CoreEdge,
    pub core_edges_len: u64,

    pub core_nodes_ptr: *const u32,
    pub core_nodes_len: u64,

    pub input_endpoints_ptr: *const u32,
    pub input_endpoints_len: u64,
    pub stats: CompressionStats,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedSpNodeFfi {
    pub kind: u8,
    pub _pad: [u8; 3],
    pub left: u32,
    pub right: u32,
    pub children_offset: u32,
    pub children_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedSpNode16Ffi {
    pub kind_left: u32,
    pub right: u32,
    pub children_offset: u32,
    pub children_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedCoreEdgeFfi {
    pub u: u32,
    pub v: u32,
    pub child: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedSkeletonEdgeFfi {
    pub source: u32,
    pub target: u32,
    pub payload: u32,
    pub virtual_id: u32,
    pub aux: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PackedSkeletonEdge16Ffi {
    pub low: u64,
    pub high: u64,
}

#[repr(C)]
pub struct CoreSpqrSnapshotFfi {
    pub root: u32,
    pub node_count: u32,

    pub node_types_ptr: *const u8,
    pub node_parents_ptr: *const u32,

    pub children_offsets_ptr: *const u32,
    pub children_offsets_len: u32,
    pub children_ptr: *const u32,
    pub children_len: u32,

    pub skeleton_offsets_ptr: *const u32,
    pub skeleton_offsets_len: u32,
    pub skeleton_edges_ptr: *const SkeletonEdge,
    pub skeleton_edges_len: u32,

    pub node_mapping_offsets_ptr: *const u32,
    pub node_mapping_offsets_len: u32,
    pub node_mapping_ptr: *const u32,
    pub node_mapping_len: u32,

    pub skeleton_num_nodes_ptr: *const u32,
    pub skeleton_num_nodes_len: u32,

    pub packed_skeleton_edges_ptr: *const PackedSkeletonEdgeFfi,
    pub packed_skeleton_edges_u31: u32,
    pub packed_skeleton_edges16_ptr: *const PackedSkeletonEdge16Ffi,
    pub packed_skeleton_edges_u22_26: u32,
}

#[repr(C)]
pub struct SpCompressSnapshotFfi {
    pub macros_ptr: *const SpNode,
    pub macros_len: u64,
    pub children_ptr: *const ChildRef,
    pub children_len: u64,
    pub core_edges_ptr: *const CoreEdge,
    pub core_edges_len: u64,
    pub core_nodes_ptr: *const u32,
    pub core_nodes_len: u64,
    pub input_endpoints_ptr: *const u32,
    pub input_endpoints_len: u64,
    pub stats: CompressionStats,
    pub core_spqr: *const CoreSpqrSnapshotFfi,
    pub core_node_inv_ptr: *const u32,
    pub core_node_inv_len: u32,

    pub packed_macros_ptr: *const PackedSpNodeFfi,
    pub packed_macros16_ptr: *const PackedSpNode16Ffi,
    pub packed_children_ptr: *const u32,
    pub packed_core_edges_ptr: *const PackedCoreEdgeFfi,
    pub packed_sp_reduction_u31: u32,
    pub packed_sp_reduction_node_kind_bit: u32,
}

pub struct SpCompressLogicalPlan {
    plan: LogicalPlan,
}

pub struct SpCompressNativeRigidReader {
    plan: *const SpCompressLogicalPlan,
    reader: super::logical_plan::native_rigid_reader::NativeRigidReader,
}

#[repr(C)]
pub struct SpCompressNativeRigidView {
    node_count: u32,
    mapping_ptr: *const u32,
    edge_count: u32,
}

/// Creates a read only reader for one R node.
/// # Safety
/// `plan` must stay alive and unchanged until the reader and all its users are gone.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_native_rigid_reader_create_ffi(
    plan: *const SpCompressLogicalPlan, node: u32,
) -> *mut SpCompressNativeRigidReader {
    if plan.is_null() { return ptr::null_mut(); }
    let Some(reader)=super::logical_plan::native_rigid_reader::NativeRigidReader::new(
        &(*plan).plan,node) else { return ptr::null_mut(); };
    Box::into_raw(Box::new(SpCompressNativeRigidReader { plan,reader }))
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_native_rigid_reader_view_ffi(
    reader: *const SpCompressNativeRigidReader,
) -> SpCompressNativeRigidView {
    if reader.is_null() {
        return SpCompressNativeRigidView { node_count:0,mapping_ptr:ptr::null(),edge_count:0 };
    }
    let reader=&(*reader).reader;
    SpCompressNativeRigidView { node_count:reader.mapping.len() as u32,
        mapping_ptr:reader.mapping.as_ptr(),edge_count:reader.edge_count }
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_native_rigid_reader_edge_ffi(
    reader: *const SpCompressNativeRigidReader, index: u32,
    output: *mut super::logical_plan::native_rigid_reader::NativeRigidEdge,
) -> bool {
    if reader.is_null() || output.is_null() { return false; }
    let r=&*reader;
    let Some(edge)=r.reader.edge(&(*r.plan).plan,index) else { return false; };
    *output=edge;true
}

/// No accessor call may still be running when the view is freed.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_native_rigid_reader_free_ffi(
    reader: *mut SpCompressNativeRigidReader,
) {
    if !reader.is_null() { drop(Box::from_raw(reader)); }
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_macro_p_owners_ffi(
    handle: *const SpCompressLogicalPlan, out: *mut u32, len: u32,
) -> bool {
    if handle.is_null() || (out.is_null() && len != 0) { return false; }
    let owners = if len == 0 { &mut [] } else { slice::from_raw_parts_mut(out, len as usize) };
    (*handle).plan.native_macro_p_owners(owners).is_some()
}

#[repr(C)]
pub struct SpCompressNativeMacroView {
    pub tree: MacroTreeFfi,
    pub packed_macros: *const PackedSpNodeFfi,
    pub packed_children: *const u32,
    pub packed_core_edges: *const PackedCoreEdgeFfi,
    pub core_spqr: *const crate::SpqrTree,
    pub packed: u32,
}

/// Gives the collapsed S/P pieces as stored, with no copy, valid until the compressed tree is freed.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_native_macro_view_ffi(
    handle: *const SpCompressLogicalPlan,
    out: *mut SpCompressNativeMacroView,
) -> bool {
    if handle.is_null() || out.is_null() { return false; }
    let plan = &(*handle).plan;
    let view = if let Some(r) = plan.native_wide_backing() {
        let t = &r.macro_tree;
        let nodes = if r.core_node_inv.is_empty() { &t.core_nodes } else { &r.core_node_inv };
        SpCompressNativeMacroView {
            tree: MacroTreeFfi {
                macros_ptr: t.macros.as_ptr(), macros_len: t.macros.len() as u64,
                children_ptr: t.children.as_ptr(), children_len: t.children.len() as u64,
                core_edges_ptr: t.core_edges.as_ptr(), core_edges_len: t.core_edges.len() as u64,
                core_nodes_ptr: nodes.as_ptr() as *const u32, core_nodes_len: nodes.len() as u64,
                input_endpoints_ptr: t.input_endpoints.as_ptr() as *const u32,
                input_endpoints_len: (2 * t.input_endpoints.len()) as u64, stats: t.stats,
            },
            packed_macros: ptr::null(), packed_children: ptr::null(), packed_core_edges: ptr::null(),
            core_spqr: r.core_spqr.as_ref().map_or(ptr::null(), |c| &c.tree), packed: 0,
        }
    } else if let Some(t) = plan.native_packed_wide_backing() {
        SpCompressNativeMacroView {
            tree: MacroTreeFfi {
                macros_ptr: ptr::null(), macros_len: t.macros.len() as u64,
                children_ptr: ptr::null(), children_len: t.children_len as u64,
                core_edges_ptr: ptr::null(), core_edges_len: t.core_edges_len as u64,
                core_nodes_ptr: t.core_nodes.as_ptr() as *const u32, core_nodes_len: t.core_nodes.len() as u64,
                input_endpoints_ptr: t.input_endpoints.as_ptr() as *const u32,
                input_endpoints_len: (2 * t.input_endpoints.len()) as u64, stats: t.stats,
            },
            packed_macros: t.macros.as_ptr() as *const PackedSpNodeFfi,
            packed_children: t.children.as_ptr(),
            packed_core_edges: t.core_edges.as_ptr() as *const PackedCoreEdgeFfi,
            core_spqr: t.core_spqr.as_ref().map_or(ptr::null(), |c| &c.tree), packed: 2,
        }
    } else if let Some((t, core)) = plan.native_compact_backing() {
        assert_eq!(std::mem::size_of::<crate::sp_compress::types32::SpNode>(), std::mem::size_of::<PackedSpNodeFfi>());
        assert_eq!(std::mem::size_of::<crate::sp_compress::types32::CoreEdge>(), std::mem::size_of::<PackedCoreEdgeFfi>());
        SpCompressNativeMacroView {
            tree: MacroTreeFfi {
                macros_ptr: ptr::null(), macros_len: t.macros.len() as u64,
                children_ptr: ptr::null(), children_len: t.children.len() as u64,
                core_edges_ptr: ptr::null(), core_edges_len: t.core_edges.len() as u64,
                core_nodes_ptr: t.core_nodes.as_ptr() as *const u32, core_nodes_len: t.core_nodes.len() as u64,
                input_endpoints_ptr: t.input_endpoints.as_ptr() as *const u32,
                input_endpoints_len: (2 * t.input_endpoints.len()) as u64, stats: t.stats,
            },
            packed_macros: t.macros.as_ptr() as *const PackedSpNodeFfi,
            packed_children: t.children.as_ptr(),
            packed_core_edges: t.core_edges.as_ptr() as *const PackedCoreEdgeFfi,
            core_spqr: core.map_or(ptr::null(), |c| &c.tree), packed: 1,
        }
    } else { return false; };
    out.write(view);
    true
}

pub struct SpCompressLogicalReader {
    scratch: LogicalSkeletonScratch,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpCompressLogicalPlanView {
    pub root: u32,
    pub node_count: u32,
    pub node_types_ptr: *const u8,
    pub node_types_len: u32,
    pub node_parents_ptr: *const u32,
    pub node_parents_len: u32,
    pub child_offsets_ptr: *const u32,
    pub child_offsets_len: u32,
    pub children_ptr: *const u32,
    pub children_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpCompressLogicalSkeletonView {
    pub node_count: u32,
    pub mapping_ptr: *const u32,
    pub mapping_len: u32,
    pub edges_ptr: *const LogicalSkeletonEdge,
    pub edges_len: u32,
}

#[repr(C)]
pub struct MacroTreeFfi64 {
    pub macros_ptr: *const crate::sp_compress::wide::SpNode,
    pub macros_len: u64,
    pub children_ptr: *const crate::sp_compress::wide::ChildRef,
    pub children_len: u64,
    pub core_edges_ptr: *const crate::sp_compress::wide::CoreEdge,
    pub core_edges_len: u64,

    pub core_nodes_ptr: *const u64,
    pub core_nodes_len: u64,

    pub input_endpoints_ptr: *const u64,
    pub input_endpoints_len: u64,
    pub stats: crate::sp_compress::wide::CompressionStats,
}

impl MacroTreeFfi64 {
    fn empty() -> Self {
        Self {
            macros_ptr: ptr::null(),
            macros_len: 0,
            children_ptr: ptr::null(),
            children_len: 0,
            core_edges_ptr: ptr::null(),
            core_edges_len: 0,
            core_nodes_ptr: ptr::null(),
            core_nodes_len: 0,
            input_endpoints_ptr: ptr::null(),
            input_endpoints_len: 0,
            stats: crate::sp_compress::wide::CompressionStats::default(),
        }
    }
}

fn make_wide_spqr_result(
    macro_tree: crate::sp_compress::wide::SpTree,
    core_spqr: Option<crate::wide::SpqrResult>,
    core_node_inv: Vec<crate::wide::NodeId>,
    core_children: Vec<crate::sp_compress::wide::ChildRef>,
) -> CompressAndWideSpqrResult {
    CompressAndWideSpqrResult {
        macro_tree,
        core_spqr,
        core_node_inv,
        core_children,
    }
}

pub struct CompressAndWideSpqrResult {
    pub macro_tree: crate::sp_compress::wide::SpTree,
    pub core_spqr: Option<crate::wide::SpqrResult>,
    pub core_node_inv: Vec<crate::wide::NodeId>,
    /// Children of the core edges, kept after the core build has used the endpoints.
    /// Set only by the query that empties core_edges, and then exports refuse the handle.
    pub core_children: Vec<crate::sp_compress::wide::ChildRef>,
}

impl CompressAndWideSpqrResult {
    /// True when `macro_tree.core_edges` no longer has the endpoint rows.
    #[inline]
    pub(crate) fn core_edges_consumed(&self) -> bool {
        !self.core_children.is_empty()
    }
}

/// Scans parallel edges that are not loops in a fixed order, so both passes see the same rows.
#[derive(Clone, Copy)]
struct NonLoopParallelScan {
    prev: Option<(u64, u64)>,
    none_found: bool,
}

impl NonLoopParallelScan {
    #[inline]
    fn new() -> Self {
        Self { prev: None, none_found: true }
    }

    #[inline(always)]
    fn push(&mut self, u: u64, v: u64) {
        if !self.none_found || u == v {
            return;
        }
        let key = if u <= v { (u, v) } else { (v, u) };
        if let Some(prev_key) = self.prev {
            if key <= prev_key {
                self.none_found = false;
                return;
            }
        }
        self.prev = Some(key);
    }
}

/// Query result whose core keeps its rows in a small packed form, so only the LogicalPlan reader can use it.
pub struct CompressAndWideQueryCoreResult {
    pub macro_tree: crate::sp_compress::wide::SpTree,
    pub(crate) core: crate::wide::PackedQueryCoreResult,
    pub(crate) core_children: Vec<crate::sp_compress::wide::ChildRef>,
    /// Merged series and parallel nodes with their children, kept packed. Only `SpCompressLogicalPlan` reads them.
    pub(crate) parked_macros: Option<crate::sp_compress::parked_catalogue::ParkedMacroCatalogue>,
}

/// Says whether packed away series parallel parts are put back before the handle is returned.
fn wide_plan_parked_macros_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BF_DISABLE_WIDE_PLAN_PARKED_MACROS").is_none())
}

#[inline]
fn core_edges_have_no_non_loop_parallel_wide(
    core_edges: &[crate::sp_compress::wide::CoreEdge],
) -> bool {
    let mut scan = NonLoopParallelScan::new();
    for ce in core_edges {
        scan.push(ce.u, ce.v);
        if !scan.none_found {
            return false;
        }
    }
    scan.none_found
}

/// Cores smaller than this keep their full rows, since the saving is tiny.
/// A one edge core may still need its endpoints for the closed cycle root.
const WIDE_CORE_CHILD_CONSUME_MIN_EDGES: usize = 1 << 20;

#[cfg(test)]
thread_local! {
    /// Test only, and lowers the size limit on this thread so small tests take the path that frees core edges.
    static WIDE_CORE_CHILD_CONSUME_TEST_MIN: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_wide_core_child_consume_min_edges<R>(min: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            WIDE_CORE_CHILD_CONSUME_TEST_MIN.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(WIDE_CORE_CHILD_CONSUME_TEST_MIN.with(|cell| cell.replace(Some(min))));
    f()
}

fn wide_core_child_consume_min_edges() -> usize {
    #[cfg(test)]
    if let Some(min) = WIDE_CORE_CHILD_CONSUME_TEST_MIN.with(|cell| cell.get()) {
        return min;
    }
    WIDE_CORE_CHILD_CONSUME_MIN_EDGES
}

/// Says whether to drop the core endpoint rows and keep only the children.
/// Off for full exports and when the diagnostic or disable env switches are set.
fn consume_wide_core_children(permitted: bool, track_core_edge_mapping: bool, core_edges: usize) -> bool {
    permitted
        && !track_core_edge_mapping
        && core_edges >= 2
        && core_edges >= wide_core_child_consume_min_edges()
        && crate::sp_compress::logical_plan64::consuming_core_children_enabled()
}

/// Holds a core edge buffer whose rows are used up in order, and dropping it frees the memory.
struct ConsumedCoreEdgeRows {
    ptr: std::ptr::NonNull<crate::sp_compress::wide::CoreEdge>,
    len: usize,
    capacity: usize,
}

impl ConsumedCoreEdgeRows {
    fn new(rows: Vec<crate::sp_compress::wide::CoreEdge>) -> Self {
        let mut rows = std::mem::ManuallyDrop::new(rows);
        let (len, capacity) = (rows.len(), rows.capacity());
        // Safe because a Vec pointer is never null, even with no allocation
        let ptr = unsafe { std::ptr::NonNull::new_unchecked(rows.as_mut_ptr()) };
        Self { ptr, len, capacity }
    }

    /// Copies row `index`, so call it before `write_child(index)`.
    #[inline(always)]
    fn read(&self, index: usize) -> crate::sp_compress::wide::CoreEdge {
        assert!(index < self.len);
        // Safe because it is in bounds, and rows from index on are not written yet
        unsafe { self.ptr.as_ptr().add(index).read() }
    }

    /// Writes the child of row `index` into 8 byte slot `index`, which only covers rows already read.
    #[inline(always)]
    fn write_child(&mut self, index: usize, child: crate::sp_compress::wide::ChildRef) {
        assert!(index < self.len);
        const _: () = assert!(
            std::mem::size_of::<crate::sp_compress::wide::CoreEdge>()
                == 3 * std::mem::size_of::<crate::sp_compress::wide::ChildRef>()
        );
        const _: () = assert!(
            std::mem::align_of::<crate::sp_compress::wide::CoreEdge>()
                == std::mem::align_of::<crate::sp_compress::wide::ChildRef>()
        );
        // Safe because the alignment is the same, the slot is inside the buffer, and the row was copied first
        unsafe { self.ptr.as_ptr().cast::<crate::sp_compress::wide::ChildRef>().add(index).write(child) }
    }

    /// Turns the same buffer into the first `len` child slots and gives back the unused tail.
    fn into_children(self) -> Option<Vec<crate::sp_compress::wide::ChildRef>> {
        let capacity = self.capacity.checked_mul(3)?;
        let this = std::mem::ManuallyDrop::new(self);
        // Safe because slots < len are written, and cap CoreEdges and 3*cap ChildRefs have the same layout
        let mut children = unsafe {
            Vec::from_raw_parts(this.ptr.as_ptr().cast::<crate::sp_compress::wide::ChildRef>(), this.len, capacity)
        };
        children.shrink_to_fit();
        Some(children)
    }
}

impl Drop for ConsumedCoreEdgeRows {
    fn drop(&mut self) {
        // Safe because it is the first pointer and capacity, with no live elements
        unsafe {
            drop(Vec::from_raw_parts(self.ptr.as_ptr(), 0, self.capacity));
        }
    }
}

/// Fills the core graph and finds parallel edges in one pass, keeping only the child column.
/// If an endpoint lookup fails, the rows are freed and no core tree is returned.
fn fill_core_graph_consuming_children(
    core_edges: Vec<crate::sp_compress::wide::CoreEdge>,
    remap: &WideCoreNodeMapper,
    graph: &mut crate::wide::Graph,
) -> Option<(Vec<crate::sp_compress::wide::ChildRef>, bool, bool)> {
    let mut rows = ConsumedCoreEdgeRows::new(core_edges);
    let mut has_self_loop = false;
    let mut scan = NonLoopParallelScan::new();
    for index in 0..rows.len {
        let ce = rows.read(index);
        let u_remap = remap.lookup(ce.u)?;
        let v_remap = remap.lookup(ce.v)?;
        has_self_loop |= u_remap == v_remap;
        graph.add_edge(crate::wide::NodeId(u_remap), crate::wide::NodeId(v_remap));
        scan.push(ce.u, ce.v);
        rows.write_child(index, ce.child);
    }
    Some((rows.into_children()?, has_self_loop, scan.none_found))
}

enum WideCoreNodeMapper {
    Dense(Vec<u32>),
    Sparse(std::collections::HashMap<u64, u64>),
}

impl WideCoreNodeMapper {
    fn dense_len(core_nodes: usize, max_original: u64) -> Option<usize> {
        // u32::MAX marks a missing node, and sparse ids must not force a huge dense map
        if core_nodes > u32::MAX as usize {
            return None;
        }
        let domain = usize::try_from(max_original.checked_add(1)?).ok()?;
        let dense_bytes = domain.checked_mul(std::mem::size_of::<u32>())?;
        // use the dense map only if it is no bigger than the sparse map (16 bytes per node)
        (dense_bytes <= core_nodes.saturating_mul(16)).then_some(domain)
    }

    fn new(n_original: u64, inv: &[crate::wide::NodeId]) -> Option<Self> {
        let max_original = inv.iter().map(|node| node.0).max()?;
        // Some saved trees lack input_nodes, so take the size from the core ids but check it against a stored bound
        if max_original == u64::MAX || (n_original != 0 && max_original >= n_original) {
            return None;
        }
        if let Some(domain) = Self::dense_len(inv.len(), max_original) {
            let mut remap = Vec::new();
            remap.try_reserve_exact(domain).ok()?;
            remap.resize(domain, u32::MAX);
            for (idx, node) in inv.iter().enumerate() {
                let slot = remap.get_mut(usize::try_from(node.0).ok()?)?;
                if *slot != u32::MAX {
                    return None;
                }
                *slot = u32::try_from(idx).ok()?;
            }
            Some(Self::Dense(remap))
        } else {
            let mut remap = std::collections::HashMap::new();
            remap.try_reserve(inv.len()).ok()?;
            for (idx, node) in inv.iter().enumerate() {
                if remap.insert(node.0, u64::try_from(idx).ok()?).is_some() {
                    return None;
                }
            }
            Some(Self::Sparse(remap))
        }
    }

    /// Same as `new(n_original, &core_nodes)`, but built straight from the core node bitmap.
    fn from_deferred(
        n_original: u64,
        nodes: &crate::sp_compress::wide::DeferredCoreNodes,
    ) -> Option<Self> {
        let max_original = nodes.max_node()?;
        if max_original == u64::MAX || (n_original != 0 && max_original >= n_original) {
            return None;
        }
        let mut complete = true;
        if let Some(domain) = Self::dense_len(nodes.len(), max_original) {
            let mut remap = Vec::new();
            remap.try_reserve_exact(domain).ok()?;
            remap.resize(domain, u32::MAX);
            nodes.for_each(|idx, node| {
                // both values are in range, so neither conversion can fail
                match (usize::try_from(node).ok(), u32::try_from(idx).ok()) {
                    (Some(slot), Some(idx)) if slot < remap.len() => remap[slot] = idx,
                    _ => complete = false,
                }
            });
            complete.then_some(Self::Dense(remap))
        } else {
            let mut remap = std::collections::HashMap::new();
            remap.try_reserve(nodes.len()).ok()?;
            nodes.for_each(|idx, node| {
                remap.insert(node, idx as u64);
            });
            Some(Self::Sparse(remap))
        }
    }

    #[inline]
    fn lookup(&self, original: u64) -> Option<u64> {
        match self {
            Self::Dense(remap) => {
                let mapped = *remap.get(usize::try_from(original).ok()?)?;
                (mapped != u32::MAX).then_some(u64::from(mapped))
            }
            Self::Sparse(remap) => remap.get(&original).copied(),
        }
    }
}

/// The core SPQR tree, its inverse node map, and the child array (set only when the input is used up).
type WideCoreSpqrParts = (
    Option<crate::wide::SpqrResult>,
    Vec<crate::wide::NodeId>,
    Vec<crate::sp_compress::wide::ChildRef>,
);

/// Core rows, either borrowed or taken over by the caller that keeps only the children.
enum WideCoreRows<'a> {
    Borrowed(&'a [crate::sp_compress::wide::CoreEdge]),
    Consumed(&'a mut Vec<crate::sp_compress::wide::CoreEdge>),
}

impl WideCoreRows<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Borrowed(rows) => rows.len(),
            Self::Consumed(rows) => rows.len(),
        }
    }
}

/// Optional memory checkpoints for a giant query. VmHWM is the peak, VmRSS the current RSS, in KiB.
pub(crate) fn profile_large_query_memory(phase: &str, nodes: u64, edges: u64) {
    if edges < (1 << 26) { return; }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var_os("BF_PROFILE_QUERY_MEMORY").is_some()) { return; }
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        let value = |key: &str| status.lines().find_map(|line| {
            let mut fields = line.split_whitespace();
            (fields.next()? == key).then(|| fields.next()?.parse::<u64>().ok()).flatten()
        });
        if let (Some(rss), Some(hwm)) = (value("VmRSS:"), value("VmHWM:")) {
            eprintln!("[wide-query-memory64] phase={phase} nodes={nodes} edges={edges} rss_kib={rss} hwm_kib={hwm}");
        }
    }
}

/// Turns packing of core rows on or off. Also off when the compressed tree keeps the unpacked rows.
fn wide_query_core_packing_enabled() -> bool {
    #[cfg(test)]
    if query_core_test_mode() == QueryCoreTestMode::Legacy {
        return false;
    }
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BF_DISABLE_WIDE_QUERY_CORE_PACKING").is_none())
        && crate::sp_compress::logical_plan64::compact_core_recipes_enabled()
        && crate::sp_compress::logical_plan64::compact_core_mapping_enabled()
}

/// Test only, for each thread. `ForcePacked` allows small cores, and `Legacy` uses the normal builder.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QueryCoreTestMode {
    Production,
    ForcePacked,
    Legacy,
}

#[cfg(test)]
thread_local! {
    static QUERY_CORE_TEST_MODE: std::cell::Cell<QueryCoreTestMode> =
        const { std::cell::Cell::new(QueryCoreTestMode::Production) };
}

#[cfg(test)]
fn query_core_test_mode() -> QueryCoreTestMode {
    QUERY_CORE_TEST_MODE.with(|mode| mode.get())
}

#[cfg(test)]
pub(crate) fn with_query_core_test_mode<R>(mode: QueryCoreTestMode, run: impl FnOnce() -> R) -> R {
    struct Restore(QueryCoreTestMode);
    impl Drop for Restore {
        fn drop(&mut self) {
            QUERY_CORE_TEST_MODE.with(|mode| mode.set(self.0));
        }
    }
    let _restore = Restore(QUERY_CORE_TEST_MODE.with(|current| current.replace(mode)));
    run()
}

#[cfg(not(test))]
#[inline(always)]
fn force_packed_query_core() -> bool {
    false
}

#[cfg(test)]
fn force_packed_query_core() -> bool {
    query_core_test_mode() == QueryCoreTestMode::ForcePacked
}

#[cfg(test)]
thread_local! {
    /// Test only. Fills the core node list early on this thread.
    static EAGER_CORE_NODES_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn with_eager_core_nodes<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            EAGER_CORE_NODES_TEST.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(EAGER_CORE_NODES_TEST.with(|cell| cell.replace(true)));
    f()
}

#[cfg(test)]
thread_local! {
    /// Test only. Counts the bitmaps the core build read, and the ones expanded early.
    static DEFERRED_CORE_NODES_USE: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
pub(crate) fn take_deferred_core_nodes_use() -> (u32, u32) {
    DEFERRED_CORE_NODES_USE.with(|cell| cell.replace((0, 0)))
}

#[inline(always)]
fn note_deferred_core_nodes(by_core: bool) {
    #[cfg(test)]
    DEFERRED_CORE_NODES_USE.with(|cell| {
        let (core, early) = cell.get();
        cell.set(if by_core { (core + 1, early) } else { (core, early + 1) });
    });
    #[cfg(not(test))]
    let _ = by_core;
}

#[inline]
fn deferred_core_nodes_admitted() -> bool {
    #[cfg(test)]
    if EAGER_CORE_NODES_TEST.with(|cell| cell.get()) {
        return false;
    }
    true
}

enum WideQueryCore {
    Spqr(Option<crate::wide::SpqrResult>),
    Packed(crate::wide::PackedQueryCoreResult),
}

/// Like `build_core_spqr_wide_timed`, but frees its input as it goes and gives packed cores their own handle.
fn build_core_query_wide(
    macro_tree: &mut crate::sp_compress::wide::SpTree,
    force_packed: bool,
) -> (
    WideQueryCore,
    Vec<crate::sp_compress::wide::ChildRef>,
    Option<crate::sp_compress::parked_catalogue::ParkedMacroCatalogue>,
) {
    // the core node column stays a bitmap during the core build and is expanded after
    let deferred = macro_tree.deferred_core_nodes.take();
    if deferred.is_some() {
        note_deferred_core_nodes(true);
    }
    // The core build never reads the series parallel parts, so keep them packed until it ends
    let parked = if macro_tree.stats.fully_sp_reducible == 0 && !macro_tree.core_edges.is_empty() {
        crate::sp_compress::parked_catalogue::ParkedMacroCatalogue::park(macro_tree)
    } else {
        None
    };
    let (core, children) = build_core_query_wide_with(macro_tree, force_packed, deferred.as_ref());
    if let Some(deferred) = deferred {
        debug_assert!(macro_tree.core_nodes.is_empty());
        macro_tree.core_nodes = deferred.materialize();
    }
    // Only the compressed tree reads the packed S/P pieces. Other handles get them back as full rows
    let parked = match (parked, &core) {
        (Some(parked), WideQueryCore::Packed(_)) if wide_plan_parked_macros_enabled() => Some(parked),
        (Some(parked), _) => {
            parked.restore(macro_tree);
            None
        }
        (None, _) => None,
    };
    (core, children, parked)
}

fn build_core_query_wide_with(
    macro_tree: &mut crate::sp_compress::wide::SpTree,
    force_packed: bool,
    deferred: Option<&crate::sp_compress::wide::DeferredCoreNodes>,
) -> (WideQueryCore, Vec<crate::sp_compress::wide::ChildRef>) {
    if macro_tree.stats.fully_sp_reducible != 0 || macro_tree.core_edges.is_empty() {
        return (WideQueryCore::Spqr(None), Vec::new());
    }
    profile_large_query_memory("core_graph_begin", macro_tree.stats.input_nodes, macro_tree.stats.input_edges);
    let (remap, core_node_count) = match deferred {
        Some(nodes) => (WideCoreNodeMapper::from_deferred(macro_tree.stats.input_nodes, nodes), nodes.len()),
        None => (
            WideCoreNodeMapper::new(macro_tree.stats.input_nodes, &macro_tree.core_nodes),
            macro_tree.core_nodes.len(),
        ),
    };
    let Some(remap) = remap else {
        return (WideQueryCore::Spqr(None), Vec::new());
    };
    let mut graph = crate::wide::Graph::with_capacity(core_node_count, macro_tree.core_edges.len());
    graph.add_nodes_fast(core_node_count);
    let (children, has_self_loop, no_non_loop_parallel) = if
        consume_wide_core_children(true, false, macro_tree.core_edges.len()) {
        let Some(parts) = fill_core_graph_consuming_children(
            std::mem::take(&mut macro_tree.core_edges), &remap, &mut graph,
        ) else { return (WideQueryCore::Spqr(None), Vec::new()); };
        parts
    } else {
        let mut has_self_loop = false;
        for ce in &macro_tree.core_edges {
            let (Some(u_remap), Some(v_remap)) = (remap.lookup(ce.u), remap.lookup(ce.v)) else {
                return (WideQueryCore::Spqr(None), Vec::new());
            };
            has_self_loop |= u_remap == v_remap;
            graph.add_edge(crate::wide::NodeId(u_remap), crate::wide::NodeId(v_remap));
        }
        (Vec::new(), has_self_loop, core_edges_have_no_non_loop_parallel_wide(&macro_tree.core_edges))
    };
    drop(remap);
    // Keep the children packed in 40 bit cells until the query structure is built
    let children = crate::sp_compress::parked_catalogue::ParkedCoreChildren::park(children);
    profile_large_query_memory("core_graph_built", macro_tree.stats.input_nodes, macro_tree.stats.input_edges);
    let core = match crate::wide::build_spqr_query_core_releasing(
        &mut graph, no_non_loop_parallel, has_self_loop, force_packed,
    ) {
        crate::wide::QueryCoreResult::Plain(spqr) => WideQueryCore::Spqr(Some(spqr)),
        crate::wide::QueryCoreResult::Packed(core) => WideQueryCore::Packed(core),
    };
    profile_large_query_memory("core_spqr_assembled", macro_tree.stats.input_nodes, macro_tree.stats.input_edges);
    (core, children.restore())
}

fn build_core_spqr_wide_timed(
    macro_tree: &crate::sp_compress::wide::SpTree,
    timings: Option<&mut SpCompressTimings>,
    track_core_edge_mapping: bool,
) -> (Option<crate::wide::SpqrResult>, Vec<crate::wide::NodeId>) {
    let (spqr, inv, _) = build_core_spqr_wide_rows(
        &macro_tree.stats, &macro_tree.core_nodes, WideCoreRows::Borrowed(&macro_tree.core_edges),
        timings, track_core_edge_mapping,
    );
    (spqr, inv)
}

/// Entry point for queries that free their input, built the usual way unless the core rows can be dropped.
fn build_core_spqr_wide_policy(
    macro_tree: &mut crate::sp_compress::wide::SpTree,
    timings: Option<&mut SpCompressTimings>,
    track_core_edge_mapping: bool,
    consume_core_children_permitted: bool,
) -> WideCoreSpqrParts {
    let consume = consume_wide_core_children(
        consume_core_children_permitted, track_core_edge_mapping, macro_tree.core_edges.len(),
    );
    let rows = if consume {
        WideCoreRows::Consumed(&mut macro_tree.core_edges)
    } else {
        WideCoreRows::Borrowed(&macro_tree.core_edges)
    };
    build_core_spqr_wide_rows(
        &macro_tree.stats, &macro_tree.core_nodes, rows, timings, track_core_edge_mapping,
    )
}

fn build_core_spqr_wide_rows(
    stats: &crate::sp_compress::wide::CompressionStats,
    core_nodes: &[crate::wide::NodeId],
    rows: WideCoreRows<'_>,
    timings: Option<&mut SpCompressTimings>,
    track_core_edge_mapping: bool,
) -> WideCoreSpqrParts {
    if stats.fully_sp_reducible != 0 || rows.len() == 0 {
        return (None, Vec::new(), Vec::new());
    }

    let mut timings = timings;
    let t_graph = Instant::now();
    // The sorted core_nodes is already the inverse map,
    // so only callers that export it make a copy
    let owned_inv = track_core_edge_mapping.then(|| core_nodes.to_vec());
    let inv = owned_inv.as_deref().unwrap_or(core_nodes);
    let Some(remap) = WideCoreNodeMapper::new(stats.input_nodes, &inv) else {
        return (None, owned_inv.unwrap_or_default(), Vec::new());
    };

    let mut graph = crate::wide::Graph::with_capacity(inv.len(), rows.len());
    graph.add_nodes_fast(inv.len());
    let mut has_self_loop = false;
    let mut consumed = None;
    let mut borrowed: &[crate::sp_compress::wide::CoreEdge] = &[];
    match rows {
        WideCoreRows::Consumed(core_edges) => {
            // This is the last use of the endpoints. After it, only the child array is read
            let Some((children, loops, no_parallel)) =
                fill_core_graph_consuming_children(std::mem::take(core_edges), &remap, &mut graph)
            else {
                return (None, owned_inv.unwrap_or_default(), Vec::new());
            };
            has_self_loop = loops;
            consumed = Some((children, no_parallel));
        }
        WideCoreRows::Borrowed(core_edges) => {
            borrowed = core_edges;
            for ce in core_edges {
                let Some(u_remap) = remap.lookup(ce.u) else {
                    return (None, owned_inv.unwrap_or_default(), Vec::new());
                };
                let Some(v_remap) = remap.lookup(ce.v) else {
                    return (None, owned_inv.unwrap_or_default(), Vec::new());
                };
                has_self_loop |= u_remap == v_remap;
                graph.add_edge(crate::wide::NodeId(u_remap), crate::wide::NodeId(v_remap));
            }
        }
    }
    drop(remap);
    if let Some(t) = timings.as_mut() {
        t.t_core_graph_build_us = t_graph.elapsed().as_micros() as u64;
    }

    let t_spqr = Instant::now();
    let (core_children, no_non_loop_parallel) = match consumed {
        Some(consumed) => consumed,
        None => (Vec::new(), core_edges_have_no_non_loop_parallel_wide(borrowed)),
    };
    static EARLY_RELEASE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !track_core_edge_mapping || (timings.is_none() && *EARLY_RELEASE.get_or_init(
        || std::env::var_os("BF_DISABLE_WIDE_CORE_EARLY_RELEASE").is_none(),
    )) {
        // only this code uses the core graph, and the builder keeps edge order and frees adjacency after DFS
        let spqr = crate::wide::build_spqr_raw_core_releasing(
            &mut graph, no_non_loop_parallel, has_self_loop, track_core_edge_mapping,
        );
        return (Some(spqr), owned_inv.unwrap_or_default(), core_children);
    }
    debug_assert!(core_children.is_empty(), "consumption implies the consuming builder");
    let (spqr, st) = if no_non_loop_parallel {
        crate::wide::build_spqr_raw_no_multi_edges_timed(&graph)
    } else if has_self_loop {
        crate::wide::build_spqr_raw_timed(&graph)
    } else {
        crate::wide::build_spqr_raw_no_self_loops_timed(&graph)
    };
    if let Some(t) = timings.as_mut() {
        t.t_core_spqr_raw_us = t_spqr.elapsed().as_micros() as u64;
        t.t_spqr_self_loop_scan_us = st.t_self_loop_scan_us;
        t.t_spqr_precheck_us = st.t_precheck_us;
        t.t_spqr_split_multi_edges_us = st.t_split_multi_edges_us;
        t.t_spqr_work_graph_us = st.t_work_graph_us;
        t.t_spqr_triconn_us = st.t_triconn_us;
        t.t_spqr_relabel_us = st.t_relabel_us;
        t.t_spqr_combine_us = st.t_combine_us;
        t.t_spqr_merge_us = st.t_merge_us;
        t.t_spqr_assemble_us = st.t_assemble_us;
        t.t_spqr_tree_total_us = st.t_tree_total_us;
        t.c_spqr_multi_components = st.c_multi_components;
        t.c_spqr_triconn_components = st.c_triconn_components;
        t.c_spqr_precombine_components = st.c_precombine_components;
        t.c_spqr_combined_components = st.c_combined_components;
        t.c_spqr_merged_components = st.c_merged_components;
        t.c_spqr_merged_real_edges = st.c_merged_real_edges;
        t.c_spqr_merged_virtual_incidences = st.c_merged_virtual_incidences;
        t.c_spqr_virtual_id_span = st.c_virtual_id_span;
        t.c_spqr_tree_nodes = st.c_tree_nodes;
        t.c_spqr_tree_edges = st.c_tree_edges;
        t.c_spqr_tree_skeleton_edges = st.c_tree_skeleton_edges;
        t.c_spqr_tree_virtual_incidences = st.c_tree_virtual_incidences;
    }

    (Some(spqr), owned_inv.unwrap_or_default(), core_children)
}

fn box_wide_tree(
    macro_tree: crate::sp_compress::wide::SpTree,
    success: bool,
    build_core_spqr: u8,
    timings: Option<&mut SpCompressTimings>,
    track_core_edge_mapping: bool,
) -> *mut SpCompressHandle {
    box_wide_tree_policy(macro_tree, success, build_core_spqr, timings, track_core_edge_mapping, false)
}

/// Boxes the tree and sets `consume_core_children_permitted` only when nothing reads the 24 byte rows.
fn box_wide_tree_policy(
    mut macro_tree: crate::sp_compress::wide::SpTree,
    success: bool,
    build_core_spqr: u8,
    mut timings: Option<&mut SpCompressTimings>,
    track_core_edge_mapping: bool,
    consume_core_children_permitted: bool,
) -> *mut SpCompressHandle {
    let query_core = build_core_spqr != 0
        && success && consume_core_children_permitted
        && !track_core_edge_mapping && timings.is_none()
        && wide_query_core_packing_enabled();
    if !query_core {
        // Only one query path keeps core nodes as a bitmap. Expand it to a full list here
        if macro_tree.deferred_core_nodes.is_some() {
            note_deferred_core_nodes(false);
        }
        macro_tree.materialize_deferred_core_nodes();
    }
    let handle = if build_core_spqr != 0 {
        if query_core {
            // This core is only used for queries, so a big one may keep its rows packed
            let (core, core_children, parked_macros) =
                build_core_query_wide(&mut macro_tree, force_packed_query_core());
            match core {
                WideQueryCore::Packed(core) => SpCompressHandle::WideQueryPackedCore(Box::new(
                    CompressAndWideQueryCoreResult { macro_tree, core, core_children, parked_macros },
                )),
                WideQueryCore::Spqr(core_spqr) => SpCompressHandle::WideWithSpqr(Box::new(
                    make_wide_spqr_result(macro_tree, core_spqr, Vec::new(), core_children),
                )),
            }
        } else if success {
            let t0 = Instant::now();
            let (core_spqr, core_node_inv, core_children) = build_core_spqr_wide_policy(
                &mut macro_tree, timings.as_deref_mut(), track_core_edge_mapping,
                consume_core_children_permitted,
            );
            if let Some(t) = timings.as_mut() {
                t.t_build_spqr_core_us = t0.elapsed().as_micros() as u64;
            }
            SpCompressHandle::WideWithSpqr(Box::new(make_wide_spqr_result(
                macro_tree,
                core_spqr,
                core_node_inv,
                core_children,
            )))
        } else {
            SpCompressHandle::WidePlainTree {
                tree: macro_tree,
                success,
            }
        }
    } else {
        SpCompressHandle::WidePlainTree {
            tree: macro_tree,
            success,
        }
    };
    Box::into_raw(Box::new(handle))
}

fn make_wide_handle(
    n_nodes: u64,
    edges_slice: &[InputEdge64],
    contr_slice: &[u8],
    build_core_spqr: u8,
    mut timings: Option<&mut SpCompressTimings>,
) -> *mut SpCompressHandle {
    let Some(wide_edges) = wide_edges_from_ffi(edges_slice) else {
        return ptr::null_mut();
    };
    let t0 = Instant::now();
    let cr =
        crate::sp_compress::wide::compress_borrowed_remapped(n_nodes, &wide_edges, contr_slice);
    if let Some(t) = timings.as_mut() {
        t.t_compress_us = t0.elapsed().as_micros() as u64;
    }
    box_wide_tree(cr.tree, cr.success, build_core_spqr, timings, true)
}

fn make_wide_indexed_handle<T: Copy + Into<u64> + Sync>(
    n_nodes: u64,
    src_slice: &[T],
    dst_slice: &[T],
    contr_slice: &[u8],
    build_core_spqr: u8,
    track_core_edge_mapping: bool,
) -> *mut SpCompressHandle {
    make_wide_indexed_handle_policy(
        n_nodes, src_slice, dst_slice, contr_slice, build_core_spqr, track_core_edge_mapping, false,
    )
}

fn make_wide_indexed_handle_policy<T: Copy + Into<u64> + Sync>(
    n_nodes: u64,
    src_slice: &[T],
    dst_slice: &[T],
    contr_slice: &[u8],
    build_core_spqr: u8,
    track_core_edge_mapping: bool,
    consume_core_children_permitted: bool,
) -> *mut SpCompressHandle {
    let Some(wide_edges) = wide_edges_from_arrays(src_slice, dst_slice) else {
        return ptr::null_mut();
    };
    let cr =
        crate::sp_compress::wide::compress_borrowed_remapped(n_nodes, &wide_edges, contr_slice);
    box_wide_tree_policy(
        cr.tree, cr.success, build_core_spqr, None, track_core_edge_mapping,
        consume_core_children_permitted,
    )
}

pub struct SpCompressSeparatorFactors {
    factors: Vec<crate::sp_compress::reconstruct::SeparatorFactor>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpCompressSeparatorFactorView {
    pub factors_ptr: *const crate::sp_compress::reconstruct::SeparatorFactor,
    pub factors_len: u64,
}

pub enum SpCompressHandle {
    PlainTree {
        tree: SpTree,
        success: bool,
    },
    WithSpqr(Box<CompressAndSpqrResult>),
    WidePlainTree {
        tree: crate::sp_compress::wide::SpTree,
        success: bool,
    },
    WideWithSpqr(Box<CompressAndWideSpqrResult>),
    /// Only made by the FFI call for queries that free their input.
    WideQueryPackedCore(Box<CompressAndWideQueryCoreResult>),
}

impl SpCompressHandle {
    fn tree(&self) -> Option<&SpTree> {
        match self {
            SpCompressHandle::PlainTree { tree, .. } => Some(tree),
            SpCompressHandle::WithSpqr(r) => Some(&r.macro_tree),
            _ => None,
        }
    }

    fn wide_tree(&self) -> Option<&crate::sp_compress::wide::SpTree> {
        match self {
            SpCompressHandle::WidePlainTree { tree, .. } => Some(tree),
            SpCompressHandle::WideWithSpqr(r) => Some(&r.macro_tree),
            SpCompressHandle::WideQueryPackedCore(r) => Some(&r.macro_tree),
            _ => None,
        }
    }

    fn success(&self) -> bool {
        match self {
            SpCompressHandle::PlainTree { success, .. } => *success,
            SpCompressHandle::WithSpqr(_) => true,
            SpCompressHandle::WidePlainTree { success, .. } => *success,
            SpCompressHandle::WideWithSpqr(_) => true,
            SpCompressHandle::WideQueryPackedCore(_) => true,
        }
    }
}

fn failed_wide_handle() -> *mut SpCompressHandle {
    Box::into_raw(Box::new(SpCompressHandle::WidePlainTree {
        tree: crate::sp_compress::wide::SpTree::default(),
        success: false,
    }))
}

#[inline(always)]
fn build_core_spqr_timed(
    n_nodes: u32,
    macro_tree: &SpTree,
    timings: &mut SpCompressTimings,
    fill_spqr_timings: bool,
) -> (Option<crate::SpqrResult>, Vec<u32>, Vec<NodeId>) {
    if macro_tree.stats.fully_sp_reducible != 0 || macro_tree.core_edges.is_empty() {
        return (None, Vec::new(), Vec::new());
    }

    let t_remap = Instant::now();
    let inv: &[NodeId] = &macro_tree.core_nodes;
    let mapper = CoreNodeMapper::new(n_nodes as usize, inv);

    timings.t_core_remap_us = t_remap.elapsed().as_micros() as u64;

    let t_graph = Instant::now();
    let n_core = inv.len();
    let m_core = macro_tree.core_edges.len();

    let mut graph = crate::Graph::with_capacity(n_core, m_core);
    graph.add_nodes_fast(n_core);

    let mut has_self_loop = false;
    for ce in &macro_tree.core_edges {
        let u_remap = mapper.lookup(inv, ce.u);
        let v_remap = mapper.lookup(inv, ce.v);
        has_self_loop |= u_remap == v_remap;
        graph.add_edge(NodeId(u_remap), NodeId(v_remap));
    }

    timings.t_core_graph_build_us = t_graph.elapsed().as_micros() as u64;

    let t_spqr = Instant::now();
    let no_non_loop_parallel = core_edges_have_no_non_loop_parallel(macro_tree);
    let spqr = if fill_spqr_timings {
        let (spqr, st) = if no_non_loop_parallel {
            crate::build_spqr_raw_no_multi_edges_timed(&graph)
        } else if has_self_loop {
            crate::build_spqr_raw_timed(&graph)
        } else {
            crate::build_spqr_raw_no_self_loops_timed(&graph)
        };
        timings.t_spqr_self_loop_scan_us = st.t_self_loop_scan_us;
        timings.t_spqr_precheck_us = st.t_precheck_us;
        timings.t_spqr_split_multi_edges_us = st.t_split_multi_edges_us;
        timings.t_spqr_work_graph_us = st.t_work_graph_us;
        timings.t_spqr_triconn_us = st.t_triconn_us;
        timings.t_spqr_relabel_us = st.t_relabel_us;
        timings.t_spqr_combine_us = st.t_combine_us;
        timings.t_spqr_merge_us = st.t_merge_us;
        timings.t_spqr_assemble_us = st.t_assemble_us;
        timings.t_spqr_tree_total_us = st.t_tree_total_us;
        timings.c_spqr_multi_components = st.c_multi_components;
        timings.c_spqr_triconn_components = st.c_triconn_components;
        timings.c_spqr_precombine_components = st.c_precombine_components;
        timings.c_spqr_combined_components = st.c_combined_components;
        timings.c_spqr_merged_components = st.c_merged_components;
        timings.c_spqr_merged_real_edges = st.c_merged_real_edges;
        timings.c_spqr_merged_virtual_incidences = st.c_merged_virtual_incidences;
        timings.c_spqr_virtual_id_span = st.c_virtual_id_span;
        timings.c_spqr_tree_nodes = st.c_tree_nodes;
        timings.c_spqr_tree_edges = st.c_tree_edges;
        timings.c_spqr_tree_skeleton_edges = st.c_tree_skeleton_edges;
        timings.c_spqr_tree_virtual_incidences = st.c_tree_virtual_incidences;
        spqr
    } else if no_non_loop_parallel {
        crate::build_spqr_raw_no_multi_edges(&graph)
    } else if has_self_loop {
        crate::build_spqr_raw(&graph)
    } else {
        crate::build_spqr_raw_no_self_loops(&graph)
    };
    timings.t_core_spqr_raw_us = t_spqr.elapsed().as_micros() as u64;

    (Some(spqr), Vec::new(), Vec::new())
}

fn copy_slice<T: Copy>(ptr: *const T, len: usize) -> Option<Vec<T>> {
    if len == 0 {
        return Some(Vec::new());
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { slice::from_raw_parts(ptr, len) }.to_vec())
}

unsafe fn borrow_slice<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if len == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    Some(unsafe { slice::from_raw_parts(ptr, len) })
}

#[inline]
fn unpack_child_u31(child: u32) -> ChildRef {
    if child & 0x8000_0000 != 0 {
        crate::sp_compress::types::TAG_BIT | u64::from(child & 0x7fff_ffff)
    } else {
        u64::from(child)
    }
}

fn spqr_tree_from_snapshot(core: &CoreSpqrSnapshotFfi, num_core_edges: usize) -> Option<SpqrTree> {
    let n = core.node_count as usize;
    if n == 0 {
        return None;
    }
    if core.root as usize >= n {
        return None;
    }
    if core.children_offsets_len as usize != n + 1
        || core.skeleton_offsets_len as usize != n + 1
        || core.node_mapping_offsets_len as usize != n + 1
        || core.skeleton_num_nodes_len as usize != n
    {
        return None;
    }

    let type_bytes = copy_slice(core.node_types_ptr, n)?;
    let mut node_types = Vec::with_capacity(n);
    for value in type_bytes {
        node_types.push(match value {
            crate::ffi::SPQR_NODE_TYPE_S => SpqrNodeType::S,
            crate::ffi::SPQR_NODE_TYPE_P => SpqrNodeType::P,
            crate::ffi::SPQR_NODE_TYPE_R => SpqrNodeType::R,
            _ => return None,
        });
    }

    let node_parents_raw = copy_slice(core.node_parents_ptr, n)?;
    let node_parents: Vec<TreeNodeId> = node_parents_raw.into_iter().map(TreeNodeId).collect();
    let children_offsets = copy_slice(core.children_offsets_ptr, n + 1)?;
    let children_raw = copy_slice(core.children_ptr, core.children_len as usize)?;
    let children: Vec<TreeNodeId> = children_raw.into_iter().map(TreeNodeId).collect();
    let skeleton_offsets = copy_slice(core.skeleton_offsets_ptr, n + 1)?;
    if core.packed_skeleton_edges_u22_26 > 1
        || (core.packed_skeleton_edges_u22_26 == 1
            && core.packed_skeleton_edges_u31 != 1)
    {
        return None;
    }
    let skeleton_edges = if core.packed_skeleton_edges_u31 == 0 {
        copy_slice(core.skeleton_edges_ptr, core.skeleton_edges_len as usize)?
    } else if core.packed_skeleton_edges_u22_26 == 1 {
        let packed = unsafe {
            borrow_slice(
                core.packed_skeleton_edges16_ptr,
                core.skeleton_edges_len as usize,
            )?
        };
        let mut decoded = Vec::with_capacity(packed.len());
        for &edge in packed {
            if edge.high >> 60 != 0 {
                return None;
            }
            let source = (edge.low & 0x003f_ffff) as u32;
            let target = ((edge.low >> 22) & 0x003f_ffff) as u32;
            let aux_raw = (((edge.low >> 44) & 0x000f_ffff)
                | ((edge.high & 0x3) << 20)) as u32;
            let virtual_raw = ((edge.high >> 2) & 0x03ff_ffff) as u32;
            let payload = (edge.high >> 28) as u32;
            let aux = if aux_raw == 0x003f_ffff {
                crate::INVALID
            } else {
                aux_raw
            };
            let virtual_id = if virtual_raw == 0x03ff_ffff {
                crate::INVALID
            } else {
                virtual_raw
            };
            if payload & 0x8000_0000 == 0 {
                if virtual_id != crate::INVALID || aux != crate::INVALID {
                    return None;
                }
                decoded.push(SkeletonEdge {
                    src: NodeId(source), dst: NodeId(target),
                    real_edge: EdgeId(payload), virtual_id: crate::INVALID,
                    twin_tree_node: TreeNodeId::INVALID,
                    twin_edge_idx: crate::INVALID,
                });
            } else {
                let twin = payload & 0x7fff_ffff;
                if virtual_id == crate::INVALID || aux == crate::INVALID
                    || twin as usize >= n
                {
                    return None;
                }
                decoded.push(SkeletonEdge {
                    src: NodeId(source), dst: NodeId(target),
                    real_edge: EdgeId::INVALID, virtual_id,
                    twin_tree_node: TreeNodeId(twin), twin_edge_idx: aux,
                });
            }
        }
        decoded
    } else {
        if core.packed_skeleton_edges_u31 != 1 {
            return None;
        }
        let packed = unsafe {
            borrow_slice(
                core.packed_skeleton_edges_ptr,
                core.skeleton_edges_len as usize,
            )?
        };
        let mut decoded = Vec::with_capacity(packed.len());
        for &edge in packed {
            if edge.payload & 0x8000_0000 == 0 {
                if edge.virtual_id != crate::INVALID || edge.aux != crate::INVALID {
                    return None;
                }
                decoded.push(SkeletonEdge {
                    src: NodeId(edge.source),
                    dst: NodeId(edge.target),
                    real_edge: EdgeId(edge.payload),
                    virtual_id: crate::INVALID,
                    twin_tree_node: TreeNodeId::INVALID,
                    twin_edge_idx: crate::INVALID,
                });
            } else {
                let twin = edge.payload & 0x7fff_ffff;
                if edge.virtual_id == crate::INVALID
                    || edge.aux == crate::INVALID
                    || twin as usize >= n
                {
                    return None;
                }
                decoded.push(SkeletonEdge {
                    src: NodeId(edge.source),
                    dst: NodeId(edge.target),
                    real_edge: EdgeId::INVALID,
                    virtual_id: edge.virtual_id,
                    twin_tree_node: TreeNodeId(twin),
                    twin_edge_idx: edge.aux,
                });
            }
        }
        decoded
    };
    let node_mapping_offsets = copy_slice(core.node_mapping_offsets_ptr, n + 1)?;
    let node_mapping_raw = copy_slice(core.node_mapping_ptr, core.node_mapping_len as usize)?;
    let node_mapping: Vec<NodeId> = node_mapping_raw.into_iter().map(NodeId).collect();
    let skeleton_num_nodes = copy_slice(core.skeleton_num_nodes_ptr, n)?;

    if children_offsets.last().copied().unwrap_or(0) as usize != children.len()
        || skeleton_offsets.last().copied().unwrap_or(0) as usize != skeleton_edges.len()
        || node_mapping_offsets.last().copied().unwrap_or(0) as usize != node_mapping.len()
    {
        return None;
    }

    let mut edge_to_tree_node = vec![TreeNodeId::INVALID; num_core_edges];
    let mut min_real_per_node = vec![u32::MAX; n];
    for tn in 0..n {
        let start = skeleton_offsets[tn] as usize;
        let end = skeleton_offsets[tn + 1] as usize;
        if start > end || end > skeleton_edges.len() {
            return None;
        }
        for edge in &skeleton_edges[start..end] {
            if edge.real_edge.is_valid() {
                let eidx = edge.real_edge.idx();
                if eidx < edge_to_tree_node.len() {
                    edge_to_tree_node[eidx] = TreeNodeId(tn as u32);
                }
                if edge.real_edge.0 < min_real_per_node[tn] {
                    min_real_per_node[tn] = edge.real_edge.0;
                }
            }
        }
    }

    Some(SpqrTree {
        root: TreeNodeId(core.root),
        node_types,
        node_parents,
        children_offsets,
        children,
        skeleton_offsets,
        skeleton_edges,
        node_mapping_offsets,
        node_mapping,
        skeleton_num_nodes,
        edge_to_tree_node,
        min_real_per_node,
    })
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_from_snapshot_ffi(
    snapshot: *const SpCompressSnapshotFfi,
) -> *mut SpCompressHandle {
    if snapshot.is_null() {
        return ptr::null_mut();
    }
    let snap = unsafe { &*snapshot };

    if snap.packed_sp_reduction_u31 > 1
        || snap.packed_sp_reduction_node_kind_bit > 1
        || (snap.packed_sp_reduction_node_kind_bit == 1
            && snap.packed_sp_reduction_u31 == 0)
    {
        return ptr::null_mut();
    }
    let (macros, children, core_edges) = if snap.packed_sp_reduction_u31 == 0 {
        let macros = match copy_slice(snap.macros_ptr, snap.macros_len as usize) {
            Some(v) => v,
            None => return ptr::null_mut(),
        };
        let children = match copy_slice(snap.children_ptr, snap.children_len as usize) {
            Some(v) => v,
            None => return ptr::null_mut(),
        };
        let core_edges = match copy_slice(snap.core_edges_ptr, snap.core_edges_len as usize) {
            Some(v) => v,
            None => return ptr::null_mut(),
        };
        (macros, children, core_edges)
    } else {
        let macros: Vec<SpNode> = if snap.packed_sp_reduction_node_kind_bit == 1 {
            let packed = match unsafe {
                borrow_slice(snap.packed_macros16_ptr, snap.macros_len as usize)
            } {
                Some(v) => v,
                None => return ptr::null_mut(),
            };
            packed.iter().map(|node| SpNode {
                kind: if node.kind_left & 0x8000_0000 != 0 { 2 } else { 1 },
                _pad: [0; 3],
                left: node.kind_left & 0x7fff_ffff,
                right: node.right,
                children_offset: u64::from(node.children_offset),
                children_count: u64::from(node.children_count),
            }).collect()
        } else {
            let packed = match unsafe {
                borrow_slice(snap.packed_macros_ptr, snap.macros_len as usize)
            } {
                Some(v) => v,
                None => return ptr::null_mut(),
            };
            packed.iter().map(|node| SpNode {
                kind: node.kind,
                _pad: node._pad,
                left: node.left,
                right: node.right,
                children_offset: u64::from(node.children_offset),
                children_count: u64::from(node.children_count),
            }).collect()
        };
        let packed_children = match unsafe {
            borrow_slice(snap.packed_children_ptr, snap.children_len as usize)
        } {
            Some(v) => v,
            None => return ptr::null_mut(),
        };
        let packed_core_edges = match unsafe {
            borrow_slice(snap.packed_core_edges_ptr, snap.core_edges_len as usize)
        } {
            Some(v) => v,
            None => return ptr::null_mut(),
        };
        let children = packed_children
            .iter()
            .copied()
            .map(unpack_child_u31)
            .collect();
        let core_edges = packed_core_edges
            .iter()
            .map(|edge| CoreEdge {
                u: edge.u,
                v: edge.v,
                child: unpack_child_u31(edge.child),
            })
            .collect();
        (macros, children, core_edges)
    };
    let core_nodes_raw = match copy_slice(snap.core_nodes_ptr, snap.core_nodes_len as usize) {
        Some(v) => v,
        None => return ptr::null_mut(),
    };
    let input_endpoint_raw =
        match copy_slice(snap.input_endpoints_ptr, snap.input_endpoints_len as usize) {
            Some(v) => v,
            None => return ptr::null_mut(),
        };
    if input_endpoint_raw.len() % 2 != 0 {
        return ptr::null_mut();
    }
    let input_endpoints: Vec<[u32; 2]> =
        input_endpoint_raw.chunks(2).map(|p| [p[0], p[1]]).collect();

    let mut tree = SpTree {
        macros,
        children,
        core_edges,
        core_nodes: core_nodes_raw.into_iter().map(NodeId).collect(),
        input_endpoints,
        stats: snap.stats,
    };
    tree.update_stats();
    tree.stats.input_edges = tree.input_endpoints.len() as u32;
    tree.stats.input_nodes = snap.stats.input_nodes;
    tree.stats.series_reductions = snap.stats.series_reductions;
    tree.stats.parallel_reductions = snap.stats.parallel_reductions;
    tree.stats.iterations = snap.stats.iterations;
    tree.stats.fully_sp_reducible = snap.stats.fully_sp_reducible;

    let core_spqr = if snap.core_spqr.is_null() {
        None
    } else {
        match spqr_tree_from_snapshot(unsafe { &*snap.core_spqr }, tree.core_edges.len()) {
            Some(tree) => Some(SpqrResult {
                tree,
                self_loops: Vec::new(),
            }),
            None => return ptr::null_mut(),
        }
    };

    let core_node_inv_raw =
        match copy_slice(snap.core_node_inv_ptr, snap.core_node_inv_len as usize) {
            Some(v) => v,
            None => return ptr::null_mut(),
        };
    let core_node_inv: Vec<NodeId> = core_node_inv_raw.into_iter().map(NodeId).collect();
    let result = CompressAndSpqrResult::from_parts(tree, core_spqr, Vec::new(), core_node_inv);
    Box::into_raw(Box::new(SpCompressHandle::WithSpqr(Box::new(result))))
}

fn empty_logical_plan_view() -> SpCompressLogicalPlanView {
    SpCompressLogicalPlanView {
        root: crate::INVALID,
        node_count: 0,
        node_types_ptr: ptr::null(),
        node_types_len: 0,
        node_parents_ptr: ptr::null(),
        node_parents_len: 0,
        child_offsets_ptr: ptr::null(),
        child_offsets_len: 0,
        children_ptr: ptr::null(),
        children_len: 0,
    }
}

fn empty_logical_skeleton_view() -> SpCompressLogicalSkeletonView {
    SpCompressLogicalSkeletonView {
        node_count: 0,
        mapping_ptr: ptr::null(),
        mapping_len: 0,
        edges_ptr: ptr::null(),
        edges_len: 0,
    }
}

/// Takes a 32 bit compression handle and keeps only the compressed tree and a small query structure.
/// It never falls back to a full SPQR tree.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_handle_into_logical_plan_ffi(
    handle: *mut SpCompressHandle,
) -> *mut SpCompressLogicalPlan {
    logical_plan_from_handle(handle, false)
}

/// Optional version that stores columns as full 32 bit values.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_handle_into_packed_wide_logical_plan_ffi(
    handle: *mut SpCompressHandle,
) -> *mut SpCompressLogicalPlan {
    logical_plan_from_handle(handle, true)
}

unsafe fn logical_plan_from_handle(
    handle: *mut SpCompressHandle, packed_wide: bool,
) -> *mut SpCompressLogicalPlan {
    if handle.is_null() {
        return ptr::null_mut();
    }
    let owned = Box::from_raw(handle);
    let result = match *owned {
        SpCompressHandle::WithSpqr(result) => result,
        _ => return ptr::null_mut(),
    };
    let plan = if packed_wide { LogicalPlan::from_packed_wide_result(result) }
        else { LogicalPlan::from_result(result) };
    let Some(plan) = plan else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(SpCompressLogicalPlan { plan }))
}

fn narrow_direct_child(
    child: crate::sp_compress::types::ChildRef,
) -> Option<crate::sp_compress::types32::ChildRef> {
    if crate::sp_compress::types::child_is_macro(child) {
        let macro_id = crate::sp_compress::types::child_as_macro(child);
        let compact = u32::try_from(macro_id).ok()?;
        if compact > crate::sp_compress::types32::PAYLOAD_MASK {
            return None;
        }
        Some(crate::sp_compress::types32::make_child_macro(compact))
    } else {
        let edge = crate::sp_compress::types::child_as_edge(child);
        if edge.0 > crate::sp_compress::types32::PAYLOAD_MASK {
            return None;
        }
        Some(crate::sp_compress::types32::make_child_edge(edge))
    }
}

/// Turns the 64 bit tree from the direct reduction into the 32 bit tree used for queries.
/// Endpoints and core nodes move without a copy, and each id is checked before it is cut to 32 bits.
fn narrow_direct_tree(
    tree: crate::sp_compress::types::SpTree,
) -> Option<crate::sp_compress::types32::SpTree> {
    let crate::sp_compress::types::SpTree {
        macros,
        children,
        core_edges,
        core_nodes,
        input_endpoints,
        stats,
    } = tree;
    if macros.len()
        > crate::sp_compress::types32::PAYLOAD_MASK as usize + 1usize
    {
        return None;
    }
    let macros = macros
        .into_iter()
        .map(|node| {
            Some(crate::sp_compress::types32::SpNode {
                kind: node.kind,
                _pad: node._pad,
                left: node.left,
                right: node.right,
                children_offset: u32::try_from(node.children_offset).ok()?,
                children_count: u32::try_from(node.children_count).ok()?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let children = children
        .into_iter()
        .map(narrow_direct_child)
        .collect::<Option<Vec<_>>>()?;
    let core_edges = core_edges
        .into_iter()
        .map(|edge| {
            Some(crate::sp_compress::types32::CoreEdge {
                u: edge.u,
                v: edge.v,
                child: narrow_direct_child(edge.child)?,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(crate::sp_compress::types32::SpTree {
        macros,
        children,
        core_edges,
        core_nodes,
        input_endpoints,
        stats,
    })
}

/// Builds an SpCompressLogicalPlan directly from the 32 bit reduction, without converting to 64 bit.
/// Inputs too big for 32 bit child ids are refused, and saved snapshots use `sp_compress_ffi`.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_compact_logical_plan_ffi(
    n_nodes: u32,
    edges_ptr: *const InputEdge,
    edges_len: u32,
    max_original_edge_id: u32,
    contractible_ptr: *const u8,
    contractible_len: u32,
) -> *mut SpCompressLogicalPlan {
    if (edges_ptr.is_null() && edges_len != 0)
        || (contractible_ptr.is_null() && contractible_len != 0)
        || contractible_len < n_nodes
        || max_original_edge_id > crate::sp_compress::types32::PAYLOAD_MASK
    {
        return ptr::null_mut();
    }
    let edges = if edges_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(edges_ptr, edges_len as usize)
    };
    let contractible = if contractible_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(contractible_ptr, contractible_len as usize)
    };
    let compact_tree = {
        let _timeline = ReductionObservation::begin();
        if let Some(tree) = super::direct_compact_query::try_input(n_nodes, edges, contractible) {
            tree
        } else {
            // Inputs this fast path does not support go to the general path before any query work starts
            let Some(compressed) = try_compress_degree2_direct_input_edges(
                n_nodes, edges, contractible) else { return ptr::null_mut(); };
            if !compressed.success { return ptr::null_mut(); }
            let Some(tree) = narrow_direct_tree(compressed.tree) else { return ptr::null_mut(); };
            tree
        }
    };
    let Some(core_spqr) = build_core_spqr_parts_fast32(n_nodes, &compact_tree) else {
        return ptr::null_mut();
    };
    let Some(plan) = LogicalPlan::from_compact_result(compact_tree, core_spqr) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(SpCompressLogicalPlan { plan }))
}

/// Builds the query structure from a saved reduction, without rebuilding the full tree.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_from_snapshot_ffi(
    snapshot: *const SpCompressSnapshotFfi,
) -> *mut SpCompressLogicalPlan {
    if !snapshot.is_null() {
        let snap = unsafe { &*snapshot };
        // snapshots with packed 31 bit SP reduction data keep that layout, and others take the 64 bit path below
        if snap.packed_sp_reduction_u31 == 1 && snap.core_node_inv_len == 0 {
            if snap.packed_sp_reduction_node_kind_bit > 1 {
                return ptr::null_mut();
            }
            let packed_macros = if snap.packed_sp_reduction_node_kind_bit == 0 {
                let Some(value) = (unsafe {
                    borrow_slice(snap.packed_macros_ptr, snap.macros_len as usize)
                }) else {
                    return ptr::null_mut();
                };
                Some(value)
            } else {
                None
            };
            let packed_macros16 = if snap.packed_sp_reduction_node_kind_bit == 1 {
                let Some(value) = (unsafe {
                    borrow_slice(snap.packed_macros16_ptr, snap.macros_len as usize)
                }) else {
                    return ptr::null_mut();
                };
                Some(value)
            } else {
                None
            };
            let Some(packed_children) = (unsafe {
                borrow_slice(snap.packed_children_ptr, snap.children_len as usize)
            }) else {
                return ptr::null_mut();
            };
            let Some(packed_core_edges) = (unsafe {
                borrow_slice(snap.packed_core_edges_ptr, snap.core_edges_len as usize)
            }) else {
                return ptr::null_mut();
            };
            let Some(core_nodes_raw) = copy_slice(
                snap.core_nodes_ptr,
                snap.core_nodes_len as usize,
            ) else {
                return ptr::null_mut();
            };
            let Some(input_endpoint_raw) = copy_slice(
                snap.input_endpoints_ptr,
                snap.input_endpoints_len as usize,
            ) else {
                return ptr::null_mut();
            };
            if input_endpoint_raw.len() % 2 != 0
                || input_endpoint_raw.len() / 2 > u32::MAX as usize
            {
                return ptr::null_mut();
            }
            let input_edge_count = input_endpoint_raw.len() / 2;
            let macro_count = snap.macros_len as usize;
            let child_ok = |child: u32| {
                let payload = (child & 0x7fff_ffff) as usize;
                if child & 0x8000_0000 != 0 {
                    payload < macro_count
                } else {
                    payload < input_edge_count
                }
            };
            if let Some(nodes) = packed_macros {
                for node in nodes {
                    let begin = node.children_offset as usize;
                    let count = node.children_count as usize;
                    if (node.kind != crate::sp_compress::types32::SP_KIND_SERIES
                        && node.kind != crate::sp_compress::types32::SP_KIND_PARALLEL)
                        || begin > packed_children.len()
                        || count > packed_children.len() - begin
                    {
                        return ptr::null_mut();
                    }
                }
            }
            if let Some(nodes) = packed_macros16 {
                for node in nodes {
                    let begin = node.children_offset as usize;
                    let count = node.children_count as usize;
                    if begin > packed_children.len()
                        || count > packed_children.len() - begin
                    {
                        return ptr::null_mut();
                    }
                }
            }
            if packed_children.iter().copied().any(|child| !child_ok(child))
                || packed_core_edges.iter().any(|edge| !child_ok(edge.child))
            {
                return ptr::null_mut();
            }
            let macros = if let Some(nodes) = packed_macros16 {
                nodes.iter().map(|node| crate::sp_compress::types32::SpNode {
                    kind: if node.kind_left & 0x8000_0000 != 0 {
                        crate::sp_compress::types32::SP_KIND_PARALLEL
                    } else {
                        crate::sp_compress::types32::SP_KIND_SERIES
                    },
                    _pad: [0; 3],
                    left: node.kind_left & 0x7fff_ffff,
                    right: node.right,
                    children_offset: node.children_offset,
                    children_count: node.children_count,
                }).collect()
            } else {
                packed_macros.unwrap().iter().map(|node| {
                    crate::sp_compress::types32::SpNode {
                        kind: node.kind,
                        _pad: node._pad,
                        left: node.left,
                        right: node.right,
                        children_offset: node.children_offset,
                        children_count: node.children_count,
                    }
                }).collect()
            };
            let children = packed_children.to_vec();
            let core_edges = packed_core_edges
                .iter()
                .map(|edge| crate::sp_compress::types32::CoreEdge {
                    u: edge.u,
                    v: edge.v,
                    child: edge.child,
                })
                .collect();
            let input_endpoints = input_endpoint_raw
                .chunks_exact(2)
                .map(|pair| [pair[0], pair[1]])
                .collect();
            let mut compact_tree = crate::sp_compress::types32::SpTree {
                macros,
                children,
                core_edges,
                core_nodes: core_nodes_raw.into_iter().map(NodeId).collect(),
                input_endpoints,
                stats: snap.stats,
            };
            compact_tree.update_stats();
            compact_tree.stats.input_edges = input_edge_count as u32;
            compact_tree.stats.input_nodes = snap.stats.input_nodes;
            compact_tree.stats.series_reductions = snap.stats.series_reductions;
            compact_tree.stats.parallel_reductions = snap.stats.parallel_reductions;
            compact_tree.stats.iterations = snap.stats.iterations;
            compact_tree.stats.fully_sp_reducible = snap.stats.fully_sp_reducible;

            let core_spqr = if snap.core_spqr.is_null() {
                None
            } else {
                let Some(tree) = spqr_tree_from_snapshot(
                    unsafe { &*snap.core_spqr },
                    compact_tree.core_edges.len(),
                ) else {
                    return ptr::null_mut();
                };
                Some(SpqrResult { tree, self_loops: Vec::new() })
            };
            let Some(plan) = LogicalPlan::from_compact_result(compact_tree, core_spqr)
            else {
                return ptr::null_mut();
            };
            return Box::into_raw(Box::new(SpCompressLogicalPlan { plan }));
        }
    }
    let handle = sp_compress_from_snapshot_ffi(snapshot);
    sp_compress_handle_into_logical_plan_ffi(handle)
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_get_view(
    handle: *const SpCompressLogicalPlan,
) -> SpCompressLogicalPlanView {
    if handle.is_null() {
        return empty_logical_plan_view();
    }
    let plan = &(*handle).plan;
    let node_types = plan.node_types();
    let node_parents = plan.node_parents();
    let child_offsets = plan.child_offsets();
    let children = plan.children();
    let Ok(node_count) = u32::try_from(node_types.len()) else {
        return empty_logical_plan_view();
    };
    let (Ok(node_types_len), Ok(node_parents_len),
         Ok(child_offsets_len), Ok(children_len)) = (
        u32::try_from(node_types.len()),
        u32::try_from(node_parents.len()),
        u32::try_from(child_offsets.len()),
        u32::try_from(children.len()),
    ) else {
        return empty_logical_plan_view();
    };
    let Some(expected_child_offsets_len) = node_count.checked_add(1) else {
        return empty_logical_plan_view();
    };
    if node_count == 0
        || node_types_len != node_count
        || node_parents_len != node_count
        || child_offsets_len != expected_child_offsets_len
    {
        return empty_logical_plan_view();
    }
    SpCompressLogicalPlanView {
        root: plan.root(),
        node_count,
        node_types_ptr: node_types.as_ptr(),
        node_types_len,
        node_parents_ptr: node_parents.as_ptr(),
        node_parents_len,
        child_offsets_ptr: child_offsets.as_ptr(),
        child_offsets_len,
        children_ptr: children.as_ptr(),
        children_len,
    }
}

/// Frees the plan's core edge lookup. Call it before prepare_readers, and only
/// when you are its only user and won't export the full tree.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_release_core_owner_index_ffi(
    handle: *mut SpCompressLogicalPlan,
) -> u64 {
    if handle.is_null() { return 0; }
    (*handle).plan.release_core_owner_index_for_consuming_query()
}

/// Uses the caller's endpoint rows instead of the plan's own copy when they are equal.
/// Returns the bytes freed.
/// # Safety
/// Call before any reader, and the rows must stay unchanged until the plan is freed.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_borrow_input_endpoints_ffi(
    handle: *mut SpCompressLogicalPlan, rows: *const u32, pairs: u64,
) -> u64 {
    if handle.is_null() || rows.is_null() || (rows as usize) % std::mem::align_of::<[u32; 2]>() != 0 {
        return 0;
    }
    let Ok(len) = usize::try_from(pairs) else { return 0; };
    (*handle).plan.borrow_input_endpoints_for_consuming_query(rows.cast::<[u32; 2]>(), len)
}

/// Sets up the twin columns, so call before starting reader threads.
/// # Safety
/// The plan must stay alive and unchanged until every reader call is done.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_prepare_readers_ffi(
    handle: *mut SpCompressLogicalPlan,
) -> bool {
    if handle.is_null() {
        return false;
    }
    (*handle).plan.prepare_readers()
}

#[no_mangle]
pub extern "C" fn sp_compress_logical_reader_create_ffi()
    -> *mut SpCompressLogicalReader
{
    Box::into_raw(Box::new(SpCompressLogicalReader {
        scratch: LogicalSkeletonScratch::default(),
    }))
}

/// Returns pointers to columns already prepared, with no allocation.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_parent_edges_ffi(
    handle: *const SpCompressLogicalPlan,
    reciprocal: bool,
    length: *mut u32,
) -> *const u32 {
    if length.is_null() { return ptr::null(); }
    *length = 0;
    if handle.is_null() { return ptr::null(); }
    let plan = &(*handle).plan;
    let values = if reciprocal { plan.parent_twin_edges() } else { plan.parent_edges() };
    if values.len() != plan.node_types().len() { return ptr::null(); }
    let Ok(count) = u32::try_from(values.len()) else { return ptr::null(); };
    *length = count;
    values.as_ptr()
}

/// Returns one stored byte per real edge that says how the edge belongs to S nodes, without allocating.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_real_edge_s_memberships_ffi(
    handle: *const SpCompressLogicalPlan, length: *mut u32,
) -> *const u8 {
    if length.is_null() { return ptr::null(); }
    *length = 0;
    if handle.is_null() { return ptr::null(); }
    let values = (*handle).plan.real_edge_s_memberships();
    if values.is_empty() { return ptr::null(); }
    let Ok(count) = u32::try_from(values.len()) else { return ptr::null(); };
    *length = count;
    values.as_ptr()
}

/// Reads the three edges of a small leaf S node without allocating, and leaves output unchanged on false.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_leaf_triangle_ffi(
    handle: *const SpCompressLogicalPlan, tree_node: u32, output: *mut u32,
) -> bool {
    if handle.is_null() || output.is_null() { return false; }
    let Some(recipe) = (*handle).plan.leaf_triangle(tree_node) else { return false; };
    ptr::copy_nonoverlapping(recipe.as_ptr(), output, recipe.len());
    true
}

/// Writes the fixed 8 word description of a P node with three edges.
/// Returns 0 if not supported (output unchanged), else 1 plus its parent edge (4 means root).
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_parallel_three_ffi(
    handle: *const SpCompressLogicalPlan, tree_node: u32, output: *mut u32,
) -> u8 {
    if handle.is_null() || output.is_null() { return 0; }
    let Some((recipe,parent)) = (*handle).plan.parallel_three(tree_node) else { return 0; };
    ptr::copy_nonoverlapping(recipe.as_ptr(), output, recipe.len());
    parent
}

/// Writes the two poles of a P node, sorted, as block ids. Output is unchanged on false.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_parallel_poles_ffi(
    handle: *const SpCompressLogicalPlan, tree_node: u32, output: *mut u32,
) -> bool {
    if handle.is_null() || output.is_null() { return false; }
    let Some(poles) = (*handle).plan.parallel_poles(tree_node) else { return false; };
    ptr::copy_nonoverlapping(poles.as_ptr(), output, 2);
    true
}

/// Builds one skeleton from a prepared plan into a reader.
/// # Safety
/// One caller per reader at a time. The result stays valid until the next build on that reader or its free.
/// The plan must stay alive and unchanged until all reader threads have joined.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_reader_materialize_skeleton_ffi(
    handle: *const SpCompressLogicalPlan,
    reader: *mut SpCompressLogicalReader,
    tree_node: u32,
) -> SpCompressLogicalSkeletonView {
    if handle.is_null() || reader.is_null() {
        return empty_logical_skeleton_view();
    }
    let plan = &(*handle).plan;
    let scratch = &mut (*reader).scratch;
    if !plan.materialize_skeleton_into(tree_node, scratch) {
        return empty_logical_skeleton_view();
    }
    logical_skeleton_view(scratch.mapping(), scratch.edges())
}

/// Returns the ordered cycle of an S node, or empty to mean use the general reader.
/// Any call ends the earlier results of this reader.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_reader_series_cycle_ffi(
    handle: *const SpCompressLogicalPlan,
    reader: *mut SpCompressLogicalReader,
    tree_node: u32,
) -> SpCompressLogicalSkeletonView {
    if handle.is_null() || reader.is_null() { return empty_logical_skeleton_view(); }
    let plan=&(*handle).plan;
    let scratch=&mut (*reader).scratch;
    if !plan.materialize_series_cycle_into(tree_node,scratch) { return empty_logical_skeleton_view(); }
    logical_skeleton_view(scratch.mapping(),scratch.edges())
}

/// Free only after all calls using this reader have finished.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_reader_free_ffi(
    reader: *mut SpCompressLogicalReader,
) {
    if !reader.is_null() {
        drop(Box::from_raw(reader));
    }
}

/// Builds a skeleton into the one shared buffer of the compressed tree.
/// # Safety
/// Pointers last until the next call on the same tree. Do not call while reader calls run.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_materialize_skeleton_ffi(
    handle: *mut SpCompressLogicalPlan,
    tree_node: u32,
) -> SpCompressLogicalSkeletonView {
    if handle.is_null() {
        return empty_logical_skeleton_view();
    }
    let plan = &mut (*handle).plan;
    if !plan.materialize_skeleton(tree_node) {
        return empty_logical_skeleton_view();
    }
    let mapping = plan.scratch_mapping();
    let edges = plan.scratch_edges();
    logical_skeleton_view(mapping, edges)
}

fn logical_skeleton_view(
    mapping: &[u32],
    edges: &[LogicalSkeletonEdge],
) -> SpCompressLogicalSkeletonView {
    let (Ok(node_count), Ok(mapping_len), Ok(edges_len)) = (
        u32::try_from(mapping.len()),
        u32::try_from(mapping.len()),
        u32::try_from(edges.len()),
    ) else {
        return empty_logical_skeleton_view();
    };
    if node_count == 0 || edges_len == 0 {
        return empty_logical_skeleton_view();
    }
    SpCompressLogicalSkeletonView {
        node_count,
        mapping_ptr: mapping.as_ptr(),
        mapping_len,
        edges_ptr: edges.as_ptr(),
        edges_len,
    }
}

/// Heap bytes kept by the query structure, for diagnostics, or zero for a null handle.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_heap_bytes(
    handle: *const SpCompressLogicalPlan,
) -> u64 {
    if handle.is_null() {
        return 0;
    }
    std::mem::size_of::<SpCompressLogicalPlan>() as u64 - std::mem::size_of::<LogicalPlan>() as u64
        + (*handle).plan.heap_bytes()
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_free(
    handle: *mut SpCompressLogicalPlan,
) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_ffi(
    n_nodes: u32,
    edges_ptr: *const InputEdge,
    edges_len: u32,
    max_original_edge_id: u32,
    contractible_ptr: *const u8,
    contractible_len: u32,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    if edges_ptr.is_null() && edges_len > 0 {
        return ptr::null_mut();
    }
    if contractible_ptr.is_null() && contractible_len > 0 {
        return ptr::null_mut();
    }
    if (contractible_len as u64) < (n_nodes as u64) {
        return ptr::null_mut();
    }

    let edges_slice: &[InputEdge] = if edges_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(edges_ptr, edges_len as usize)
    };
    let contr_slice: &[u8] = if contractible_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(contractible_ptr, contractible_len as usize)
    };

    let debug_sp_compress_ffi = std::env::var_os("BF_DEBUG_SP_COMPRESS_FFI").is_some();
    let t_compress = Instant::now();
    let cr = {
        let _timeline = ReductionObservation::begin();
        let cr = compress_borrowed_with_max_original_edge_id(
        n_nodes,
        edges_slice,
        contr_slice,
        max_original_edge_id,
    );
        cr
    };
    if debug_sp_compress_ffi {
        eprintln!(
            "[sp-compress-ffi] phase=compress ms={:.3} n_nodes={} edges={} success={} macros={} core_nodes={} core_edges={} series={} parallel={} fully_sp={}",
            t_compress.elapsed().as_secs_f64() * 1000.0,
            n_nodes,
            edges_len,
            cr.success as u8,
            cr.tree.stats.macro_count,
            cr.tree.stats.core_nodes,
            cr.tree.stats.core_edges_count,
            cr.tree.stats.series_reductions,
            cr.tree.stats.parallel_reductions,
            cr.tree.stats.fully_sp_reducible,
        );
    }
    let success = cr.success;
    let macro_tree = cr.tree;

    let handle = if build_core_spqr != 0 {
        if success {
            let t_core_spqr = Instant::now();
            let Some((core_spqr, core_node_remap, core_node_inv)) =
                build_core_spqr_parts_fast(n_nodes, &macro_tree) else { return ptr::null_mut(); };
            if debug_sp_compress_ffi {
                eprintln!(
                    "[sp-compress-ffi] phase=build_core_spqr ms={:.3} core_spqr={} core_node_inv={}",
                    t_core_spqr.elapsed().as_secs_f64() * 1000.0,
                    core_spqr.is_some() as u8,
                    core_node_inv.len(),
                );
            }
            let r = CompressAndSpqrResult::from_parts(
                macro_tree,
                core_spqr,
                core_node_remap,
                core_node_inv,
            );
            SpCompressHandle::WithSpqr(Box::new(r))
        } else {
            SpCompressHandle::PlainTree {
                tree: macro_tree,
                success,
            }
        }
    } else {
        SpCompressHandle::PlainTree {
            tree: macro_tree,
            success,
        }
    };

    Box::into_raw(Box::new(handle))
}

/// Compresses the series and parallel parts of the graph and keeps all memory in the returned handle.
/// The common degree two case needs no C++ edges and no SPQR tree.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_direct_input_edges_ffi(
    n_nodes: u32,
    edges_ptr: *const InputEdge,
    edges_len: u32,
    _max_original_edge_id: u32,
    contractible_ptr: *const u8,
    contractible_len: u32,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    if (edges_ptr.is_null() && edges_len != 0)
        || (contractible_ptr.is_null() && contractible_len != 0)
        || (contractible_len as u64) < (n_nodes as u64)
    {
        return ptr::null_mut();
    }
    let edges_slice: &[InputEdge] = if edges_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(edges_ptr, edges_len as usize)
    };
    let contr_slice: &[u8] = if contractible_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(contractible_ptr, contractible_len as usize)
    };

    let debug_sp_compress_ffi = std::env::var_os("BF_DEBUG_SP_COMPRESS_FFI").is_some();
    let t_compress = Instant::now();
    let cr = {
        let _timeline = ReductionObservation::begin();
        let Some(cr) = try_compress_degree2_direct_input_edges(
        n_nodes,
        edges_slice,
        contr_slice,
    ) else {
        return ptr::null_mut();
    };
        cr
    };
    if debug_sp_compress_ffi {
        eprintln!(
            "[sp-compress-ffi] phase=direct_input_edges ms={:.3} n_nodes={} edges={} success={} macros={} core_nodes={} core_edges={} series={} parallel={} fully_sp={}",
            t_compress.elapsed().as_secs_f64() * 1000.0,
            n_nodes,
            edges_len,
            cr.success as u8,
            cr.tree.stats.macro_count,
            cr.tree.stats.core_nodes,
            cr.tree.stats.core_edges_count,
            cr.tree.stats.series_reductions,
            cr.tree.stats.parallel_reductions,
            cr.tree.stats.fully_sp_reducible,
        );
    }
    let success = cr.success;
    let macro_tree = cr.tree;
    let handle = if build_core_spqr != 0 {
        if success {
            let t_core_spqr = Instant::now();
            let Some((core_spqr, core_node_remap, core_node_inv)) =
                build_core_spqr_parts_fast(n_nodes, &macro_tree) else { return ptr::null_mut(); };
            if debug_sp_compress_ffi {
                eprintln!(
                    "[sp-compress-ffi] phase=direct_build_core_spqr ms={:.3} core_spqr={} core_node_inv={}",
                    t_core_spqr.elapsed().as_secs_f64() * 1000.0,
                    core_spqr.is_some() as u8,
                    core_node_inv.len(),
                );
            }
            SpCompressHandle::WithSpqr(Box::new(CompressAndSpqrResult::from_parts(
                macro_tree,
                core_spqr,
                core_node_remap,
                core_node_inv,
            )))
        } else {
            SpCompressHandle::PlainTree {
                tree: macro_tree,
                success,
            }
        }
    } else {
        SpCompressHandle::PlainTree {
            tree: macro_tree,
            success,
        }
    };
    Box::into_raw(Box::new(handle))
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_graph_ffi(
    graph: *const Graph,
    contractible_ptr: *const u8,
    contractible_len: u32,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    if graph.is_null() || (contractible_ptr.is_null() && contractible_len > 0) {
        return ptr::null_mut();
    }
    let graph = &*graph;
    if graph.num_nodes() > u32::MAX as usize
        || graph.num_edges() > u32::MAX as usize
        || (contractible_len as usize) < graph.num_nodes()
    {
        return ptr::null_mut();
    }
    let contractible = if contractible_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(contractible_ptr, contractible_len as usize)
    };
    let observed_compression = observation_start();
    let cr = match try_compress_degree2_direct_graph(graph, contractible) {
        Some(result) => result,
        None => {
            let mut edges = Vec::with_capacity(graph.num_edges());
            for i in 0..graph.num_edges() {
                let edge = graph.edge(EdgeId(i as u32));
                edges.push(InputEdge {
                    u: edge.src,
                    v: edge.dst,
                    original_edge_id: EdgeId(i as u32),
                });
            }
            compress_borrowed(graph.num_nodes() as u32, &edges, contractible)
        }
    };
    observation_compression_end(observed_compression);
    let success = cr.success;
    let macro_tree = cr.tree;
    let handle = if build_core_spqr != 0 && success {
        let Some((core_spqr, core_node_remap, core_node_inv)) =
            build_core_spqr_parts_fast(graph.num_nodes() as u32, &macro_tree) else { return ptr::null_mut(); };
        SpCompressHandle::WithSpqr(Box::new(CompressAndSpqrResult::from_parts(
            macro_tree, core_spqr, core_node_remap, core_node_inv,
        )))
    } else {
        SpCompressHandle::PlainTree { tree: macro_tree, success }
    };
    Box::into_raw(Box::new(handle))
}

/// Takes a compression handle and rebuilds the full SPQR result without compressing again.
/// # Safety
/// Every non null handle is freed, even on error, so drop all views of it. `graph` is only borrowed.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_handle_reconstruct_graph_ffi(
    handle: *mut SpCompressHandle,
    graph: *const Graph,
) -> *mut crate::SpqrResult {
    if handle.is_null() {
        return ptr::null_mut();
    }

    // take the handle first so it is freed once, even on bad calls
    let owned = Box::from_raw(handle);
    if graph.is_null() {
        return ptr::null_mut();
    }
    let graph = &*graph;

    let mut result = match *owned {
        SpCompressHandle::WithSpqr(result) => result,
        _ => return ptr::null_mut(),
    };
    if result.macro_tree.stats.input_nodes as usize != graph.num_nodes()
        || result.macro_tree.stats.input_edges as usize != graph.num_edges()
    {
        return ptr::null_mut();
    }

    // Nothing was compressed, so as in sp_compress_reconstruct_graph_ffi there is no core to reuse
    if result.macro_tree.stats.macro_count == 0 {
        return Box::into_raw(Box::new(crate::build_spqr(graph)));
    }

    // the compressor skips this column, so fill it once from the same graph
    populate_graph_input_endpoints(&mut result.macro_tree, graph);
    let tree = crate::sp_compress::reconstruct::reconstruct_from_compress_result(&result);
    let self_loops = (0..graph.num_edges())
        .filter_map(|i| {
            let edge = graph.edge(EdgeId(i as u32));
            (edge.src == edge.dst).then_some(EdgeId(i as u32))
        })
        .collect();
    Box::into_raw(Box::new(crate::SpqrResult { tree, self_loops }))
}

#[inline]
fn checked_usize_to_u32(value: usize) -> Option<u32> {
    u32::try_from(value).ok()
}

// u32::MAX is a valid 64 bit id but means invalid in 32 bit form, so don't convert it silently
#[inline]
fn narrow_wide_id_or_invalid(value: u64) -> Option<u32> {
    if value == crate::wide::INVALID {
        return Some(crate::INVALID);
    }
    let value = checked_u64_to_u32(value)?;
    (value != crate::INVALID).then_some(value)
}

#[inline]
fn narrow_wide_valid_id(value: u64) -> Option<u32> {
    let value = narrow_wide_id_or_invalid(value)?;
    (value != crate::INVALID).then_some(value)
}

#[inline]
fn narrow_wide_node_id(value: crate::wide::NodeId) -> Option<NodeId> {
    Some(NodeId(narrow_wide_id_or_invalid(value.0)?))
}

#[inline]
fn narrow_wide_edge_id(value: crate::wide::EdgeId) -> Option<EdgeId> {
    Some(EdgeId(narrow_wide_id_or_invalid(value.0)?))
}

#[inline]
fn narrow_wide_tree_node_id(value: crate::wide::TreeNodeId) -> Option<TreeNodeId> {
    Some(TreeNodeId(narrow_wide_id_or_invalid(value.0)?))
}

fn narrow_wide_offsets(
    offsets: &[u64],
    item_count: usize,
    column_len: usize,
) -> Option<Vec<u32>> {
    if offsets.len() != item_count.checked_add(1)? || offsets.first().copied() != Some(0) {
        return None;
    }
    let column_len = checked_usize_to_u32(column_len)?;
    let mut result = Vec::with_capacity(offsets.len());
    let mut previous = 0;
    for &offset in offsets {
        let offset = checked_u64_to_u32(offset)?;
        if offset < previous || offset > column_len {
            return None;
        }
        result.push(offset);
        previous = offset;
    }
    (previous == column_len).then_some(result)
}

fn narrow_wide_child_ref(
    child: crate::sp_compress::wide::ChildRef,
    macro_count: usize,
    input_edges: u32,
) -> Option<ChildRef> {
    if crate::sp_compress::wide::child_is_macro(child) {
        let macro_id = checked_u64_to_usize(crate::sp_compress::wide::child_as_macro(child))?;
        (macro_id < macro_count).then_some(child)
    } else {
        let edge_id = narrow_wide_valid_id(crate::sp_compress::wide::child_as_edge(child).0)?;
        (edge_id < input_edges).then_some(child)
    }
}

fn narrow_wide_macro_tree(
    wide_tree: &crate::sp_compress::wide::SpTree,
    graph: &Graph,
) -> Option<SpTree> {
    let stats = CompressionStats {
        input_nodes: checked_u64_to_u32(wide_tree.stats.input_nodes)?,
        input_edges: checked_u64_to_u32(wide_tree.stats.input_edges)?,
        core_nodes: checked_u64_to_u32(wide_tree.stats.core_nodes)?,
        core_edges_count: checked_u64_to_u32(wide_tree.stats.core_edges_count)?,
        macro_count: checked_u64_to_u32(wide_tree.stats.macro_count)?,
        macro_series: checked_u64_to_u32(wide_tree.stats.macro_series)?,
        macro_parallel: checked_u64_to_u32(wide_tree.stats.macro_parallel)?,
        series_reductions: checked_u64_to_u32(wide_tree.stats.series_reductions)?,
        parallel_reductions: checked_u64_to_u32(wide_tree.stats.parallel_reductions)?,
        iterations: checked_u64_to_u32(wide_tree.stats.iterations)?,
        fully_sp_reducible: wide_tree.stats.fully_sp_reducible,
    };
    if stats.fully_sp_reducible > 1
        || stats.input_nodes != checked_usize_to_u32(graph.num_nodes())?
        || stats.input_edges != checked_usize_to_u32(graph.num_edges())?
        || stats.macro_count != checked_usize_to_u32(wide_tree.macros.len())?
        || stats.core_nodes != checked_usize_to_u32(wide_tree.core_nodes.len())?
        || stats.core_edges_count != checked_usize_to_u32(wide_tree.core_edges.len())?
    {
        return None;
    }

    let mut macros = Vec::with_capacity(wide_tree.macros.len());
    let mut series = 0usize;
    let mut parallel = 0usize;
    for macro_node in &wide_tree.macros {
        match macro_node.kind {
            crate::sp_compress::wide::SP_KIND_SERIES => series += 1,
            crate::sp_compress::wide::SP_KIND_PARALLEL => parallel += 1,
            _ => return None,
        }
        let left = narrow_wide_valid_id(macro_node.left)?;
        let right = narrow_wide_valid_id(macro_node.right)?;
        if left >= stats.input_nodes || right >= stats.input_nodes {
            return None;
        }
        let offset = checked_u64_to_usize(macro_node.children_offset)?;
        let count = checked_u64_to_usize(macro_node.children_count)?;
        if offset.checked_add(count)? > wide_tree.children.len() {
            return None;
        }
        macros.push(SpNode {
            kind: macro_node.kind,
            _pad: macro_node._pad,
            left,
            right,
            children_offset: macro_node.children_offset,
            children_count: macro_node.children_count,
        });
    }
    if stats.macro_series != checked_usize_to_u32(series)?
        || stats.macro_parallel != checked_usize_to_u32(parallel)?
    {
        return None;
    }

    let mut children = Vec::with_capacity(wide_tree.children.len());
    for &child in &wide_tree.children {
        children.push(narrow_wide_child_ref(
            child,
            wide_tree.macros.len(),
            stats.input_edges,
        )?);
    }

    let mut core_nodes = Vec::with_capacity(wide_tree.core_nodes.len());
    for node in &wide_tree.core_nodes {
        let node = narrow_wide_valid_id(node.0)?;
        if node >= stats.input_nodes {
            return None;
        }
        core_nodes.push(NodeId(node));
    }
    let mut core_edges = Vec::with_capacity(wide_tree.core_edges.len());
    for edge in &wide_tree.core_edges {
        let u = narrow_wide_valid_id(edge.u)?;
        let v = narrow_wide_valid_id(edge.v)?;
        if u >= stats.input_nodes || v >= stats.input_nodes {
            return None;
        }
        core_edges.push(CoreEdge {
            u,
            v,
            child: narrow_wide_child_ref(edge.child, wide_tree.macros.len(), stats.input_edges)?,
        });
    }

    let mut input_endpoints = Vec::new();
    if !wide_tree.input_endpoints.is_empty() {
        if wide_tree.input_endpoints.len() != graph.num_edges() {
            return None;
        }
        input_endpoints.reserve(wide_tree.input_endpoints.len());
        for (index, &[src, dst]) in wide_tree.input_endpoints.iter().enumerate() {
            let src = narrow_wide_valid_id(src)?;
            let dst = narrow_wide_valid_id(dst)?;
            let graph_edge = graph.edge(EdgeId(checked_usize_to_u32(index)?));
            if src != graph_edge.src.0
                || dst != graph_edge.dst.0
                || src >= stats.input_nodes
                || dst >= stats.input_nodes
            {
                return None;
            }
            input_endpoints.push([src, dst]);
        }
    }

    Some(SpTree {
        macros,
        children,
        core_edges,
        core_nodes,
        input_endpoints,
        stats,
    })
}

fn narrow_wide_spqr_tree(
    wide_tree: &crate::wide::SpqrTree,
    expected_edges: usize,
    inverse_len: usize,
) -> Option<SpqrTree> {
    let node_count = wide_tree.len();
    checked_usize_to_u32(node_count)?;
    if wide_tree.node_parents.len() != node_count
        || wide_tree.skeleton_num_nodes.len() != node_count
        || wide_tree.min_real_per_node.len() != node_count
        || wide_tree.edge_to_tree_node.len() != expected_edges
    {
        return None;
    }
    let children_offsets =
        narrow_wide_offsets(&wide_tree.children_offsets, node_count, wide_tree.children.len())?;
    let skeleton_offsets = narrow_wide_offsets(
        &wide_tree.skeleton_offsets,
        node_count,
        wide_tree.skeleton_edges.len(),
    )?;
    let node_mapping_offsets = narrow_wide_offsets(
        &wide_tree.node_mapping_offsets,
        node_count,
        wide_tree.node_mapping.len(),
    )?;
    let root = narrow_wide_tree_node_id(wide_tree.root)?;
    if (node_count == 0 && root.is_valid()) || (node_count > 0 && (!root.is_valid() || root.idx() >= node_count)) {
        return None;
    }

    let mut node_parents = Vec::with_capacity(node_count);
    for parent in &wide_tree.node_parents {
        let parent = narrow_wide_tree_node_id(*parent)?;
        if parent.is_valid() && parent.idx() >= node_count {
            return None;
        }
        node_parents.push(parent);
    }
    let mut children = Vec::with_capacity(wide_tree.children.len());
    for child in &wide_tree.children {
        let child = narrow_wide_tree_node_id(*child)?;
        if !child.is_valid() || child.idx() >= node_count {
            return None;
        }
        children.push(child);
    }
    let mut skeleton_num_nodes = Vec::with_capacity(node_count);
    for &count in &wide_tree.skeleton_num_nodes {
        skeleton_num_nodes.push(checked_u64_to_u32(count)?);
    }
    let mut node_mapping = Vec::with_capacity(wide_tree.node_mapping.len());
    for node in &wide_tree.node_mapping {
        let node = narrow_wide_node_id(*node)?;
        if node.is_valid() && node.idx() >= inverse_len {
            return None;
        }
        node_mapping.push(node);
    }
    let mut skeleton_edges = Vec::with_capacity(wide_tree.skeleton_edges.len());
    for edge in &wide_tree.skeleton_edges {
        let real_edge = narrow_wide_edge_id(edge.real_edge)?;
        if real_edge.is_valid() && real_edge.idx() >= expected_edges {
            return None;
        }
        let twin_tree_node = narrow_wide_tree_node_id(edge.twin_tree_node)?;
        if twin_tree_node.is_valid() && twin_tree_node.idx() >= node_count {
            return None;
        }
        skeleton_edges.push(SkeletonEdge {
            src: narrow_wide_node_id(edge.src)?,
            dst: narrow_wide_node_id(edge.dst)?,
            real_edge,
            virtual_id: narrow_wide_id_or_invalid(edge.virtual_id)?,
            twin_tree_node,
            twin_edge_idx: narrow_wide_id_or_invalid(edge.twin_edge_idx)?,
        });
    }
    let mut edge_to_tree_node = Vec::with_capacity(wide_tree.edge_to_tree_node.len());
    for owner in &wide_tree.edge_to_tree_node {
        let owner = narrow_wide_tree_node_id(*owner)?;
        if owner.is_valid() && owner.idx() >= node_count {
            return None;
        }
        edge_to_tree_node.push(owner);
    }
    let mut min_real_per_node = Vec::with_capacity(node_count);
    for &minimum in &wide_tree.min_real_per_node {
        let minimum = narrow_wide_id_or_invalid(minimum)?;
        if minimum != crate::INVALID && usize::try_from(minimum).ok()? >= expected_edges {
            return None;
        }
        min_real_per_node.push(minimum);
    }
    let node_types = wide_tree
        .node_types
        .iter()
        .map(|kind| match kind {
            crate::wide::SpqrNodeType::S => SpqrNodeType::S,
            crate::wide::SpqrNodeType::P => SpqrNodeType::P,
            crate::wide::SpqrNodeType::R => SpqrNodeType::R,
        })
        .collect();

    for node in 0..node_count {
        let mapping_begin = usize::try_from(node_mapping_offsets[node]).ok()?;
        let mapping_end = usize::try_from(node_mapping_offsets[node + 1]).ok()?;
        let skeleton_begin = usize::try_from(skeleton_offsets[node]).ok()?;
        let skeleton_end = usize::try_from(skeleton_offsets[node + 1]).ok()?;
        if mapping_end.checked_sub(mapping_begin)?
            != usize::try_from(skeleton_num_nodes[node]).ok()?
        {
            return None;
        }
        for edge in &skeleton_edges[skeleton_begin..skeleton_end] {
            if !edge.src.is_valid()
                || !edge.dst.is_valid()
                || edge.src.idx() >= mapping_end - mapping_begin
                || edge.dst.idx() >= mapping_end - mapping_begin
            {
                return None;
            }
            if edge.twin_tree_node.is_valid() {
                let twin = edge.twin_tree_node.idx();
                let twin_begin = usize::try_from(skeleton_offsets[twin]).ok()?;
                let twin_end = usize::try_from(skeleton_offsets[twin + 1]).ok()?;
                if edge.twin_edge_idx == crate::INVALID
                    || usize::try_from(edge.twin_edge_idx).ok()? >= twin_end - twin_begin
                {
                    return None;
                }
            } else if edge.twin_edge_idx != crate::INVALID {
                return None;
            }
        }
    }

    Some(SpqrTree {
        root,
        node_types,
        node_parents,
        children_offsets,
        children,
        skeleton_offsets,
        skeleton_edges,
        node_mapping_offsets,
        node_mapping,
        skeleton_num_nodes,
        edge_to_tree_node,
        min_real_per_node,
    })
}

pub(crate) fn narrow_wide_spqr_result(
    wide_result: &crate::wide::SpqrResult,
    expected_edges: usize,
    inverse_len: usize,
) -> Option<crate::SpqrResult> {
    let tree = narrow_wide_spqr_tree(&wide_result.tree, expected_edges, inverse_len)?;
    let mut self_loops = Vec::with_capacity(wide_result.self_loops.len());
    for edge in &wide_result.self_loops {
        let edge = narrow_wide_edge_id(*edge)?;
        if !edge.is_valid() || edge.idx() >= expected_edges {
            return None;
        }
        self_loops.push(edge);
    }
    Some(crate::SpqrResult { tree, self_loops })
}

fn graph_self_loops(graph: &Graph) -> Option<Vec<EdgeId>> {
    let mut self_loops = Vec::new();
    for index in 0..graph.num_edges() {
        let edge_id = EdgeId(checked_usize_to_u32(index)?);
        let edge = graph.edge(edge_id);
        if edge.src == edge.dst {
            self_loops.push(edge_id);
        }
    }
    Some(self_loops)
}

fn reconstruct_wide_handle_to_u32(
    wide_result: &CompressAndWideSpqrResult,
    graph: &Graph,
) -> Option<crate::SpqrResult> {
    if wide_result.core_edges_consumed() {
        return None;
    }
    let mut macro_tree = narrow_wide_macro_tree(&wide_result.macro_tree, graph)?;
    if macro_tree.stats.macro_count == 0 {
        return None;
    }
    // The 64 bit path may leave this array empty. Fill it only from the checked graph
    populate_graph_input_endpoints(&mut macro_tree, graph);
    if macro_tree.input_endpoints.len() != graph.num_edges() {
        return None;
    }

    let (core_spqr, core_node_inv) = if macro_tree.stats.fully_sp_reducible != 0 {
        if wide_result.core_spqr.is_some() || !wide_result.core_node_inv.is_empty() {
            return None;
        }
        (None, Vec::new())
    } else {
        if macro_tree.core_edges.is_empty()
            || macro_tree.core_nodes.is_empty()
            || wide_result.core_node_inv.len() != macro_tree.core_nodes.len()
            || wide_result.core_node_inv.is_empty()
        {
            return None;
        }
        let core_nodes: std::collections::HashSet<u32> =
            macro_tree.core_nodes.iter().map(|node| node.0).collect();
        if macro_tree
            .core_edges
            .iter()
            .any(|edge| !core_nodes.contains(&edge.u) || !core_nodes.contains(&edge.v))
        {
            return None;
        }
        let mut core_node_inv = Vec::with_capacity(wide_result.core_node_inv.len());
        for (index, node) in wide_result.core_node_inv.iter().enumerate() {
            let node = NodeId(narrow_wide_valid_id(node.0)?);
            if node != macro_tree.core_nodes[index] {
                return None;
            }
            core_node_inv.push(node);
        }
        let core_spqr = narrow_wide_spqr_result(
            wide_result.core_spqr.as_ref()?,
            macro_tree.core_edges.len(),
            core_node_inv.len(),
        )?;
        // A tree with a core must keep a real core tree. It can't take the path for blocks that reduce fully
        if core_spqr.tree.is_empty() {
            return None;
        }
        (Some(core_spqr), core_node_inv)
    };

    let retained = CompressAndSpqrResult::from_parts(
        macro_tree,
        core_spqr,
        Vec::new(),
        core_node_inv,
    );
    let result = crate::SpqrResult {
        tree: crate::sp_compress::reconstruct::reconstruct_from_compress_result(&retained),
        self_loops: graph_self_loops(graph)?,
    };
    if result.tree.is_empty() || result.tree.edge_to_tree_node.len() != graph.num_edges() {
        return None;
    }
    for index in 0..graph.num_edges() {
        let edge = graph.edge(EdgeId(checked_usize_to_u32(index)?));
        let owner = result.tree.edge_to_tree_node[index];
        if (edge.src == edge.dst && owner.is_valid())
            || (edge.src != edge.dst && !owner.is_valid())
            || (owner.is_valid() && owner.idx() >= result.tree.len())
        {
            return None;
        }
    }
    Some(result)
}

/// Takes a 64 bit handle and rebuilds a `u32` result. The handle is always freed.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_handle_reconstruct_graph_ffi_wide_to_u32(
    handle: *mut SpCompressHandle,
    graph: *const Graph,
) -> *mut crate::SpqrResult {
    if handle.is_null() {
        return ptr::null_mut();
    }
    let owned = Box::from_raw(handle);
    if graph.is_null() {
        return ptr::null_mut();
    }
    let graph = &*graph;
    let wide_result = match *owned {
        SpCompressHandle::WideWithSpqr(result) => result,
        _ => return ptr::null_mut(),
    };
    let Ok(Some(result)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        reconstruct_wide_handle_to_u32(&wide_result, graph)
    })) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(result))
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_ffi64(
    n_nodes: u64,
    edges_ptr: *const InputEdge64,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    let Some((edges_slice, contr_slice)) =
        wide_ffi_slices(edges_ptr, edges_len, contractible_ptr, contractible_len)
    else {
        return ptr::null_mut();
    };

    if contractible_len >= n_nodes {
        if let (Some((n32, downcast_edges)), Some(contractible_len32)) = (
            downcast_u64_edges(n_nodes, edges_slice),
            checked_u64_to_u32(contractible_len),
        ) {
            return sp_compress_ffi(
                n32,
                downcast_edges.as_ptr(),
                downcast_edges.len() as u32,
                downcast_edges
                    .iter()
                    .map(|edge| edge.original_edge_id.0)
                    .max()
                    .unwrap_or(0),
                contractible_ptr,
                contractible_len32,
                build_core_spqr,
            );
        }
    }

    make_wide_handle(n_nodes, edges_slice, contr_slice, build_core_spqr, None)
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_ffi_u64(
    n_nodes: u64,
    edges_ptr: *const InputEdge64,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    let Some((edges_slice, contr_slice)) =
        wide_ffi_slices(edges_ptr, edges_len, contractible_ptr, contractible_len)
    else {
        return ptr::null_mut();
    };
    make_wide_handle(n_nodes, edges_slice, contr_slice, build_core_spqr, None)
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_timed_ffi(
    n_nodes: u32,
    edges_ptr: *const InputEdge,
    edges_len: u32,
    _max_original_edge_id: u32,
    contractible_ptr: *const u8,
    contractible_len: u32,
    build_core_spqr: u8,
    out_timings: *mut SpCompressTimings,
) -> *mut SpCompressHandle {
    if edges_ptr.is_null() && edges_len > 0 {
        return ptr::null_mut();
    }
    if contractible_ptr.is_null() && contractible_len > 0 {
        return ptr::null_mut();
    }
    if (contractible_len as u64) < (n_nodes as u64) {
        return ptr::null_mut();
    }

    let edges_slice: &[InputEdge] = if edges_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(edges_ptr, edges_len as usize)
    };
    let contr_slice: &[u8] = if contractible_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(contractible_ptr, contractible_len as usize)
    };

    let total_t0 = Instant::now();
    let mut timings = SpCompressTimings::default();

    let handle = if build_core_spqr != 0 {
        let t0 = Instant::now();
        let (cr, ct) = compress_borrowed_timed(n_nodes, edges_slice, contr_slice);
        let macro_tree = cr.tree;
        timings.t_compress_us = t0.elapsed().as_micros() as u64;
        fill_compression_timings(&mut timings, ct);

        let core_total_t0 = Instant::now();
        let (core_spqr, core_node_remap, core_node_inv) =
            build_core_spqr_timed(n_nodes, &macro_tree, &mut timings, true);

        timings.t_build_spqr_core_us = core_total_t0.elapsed().as_micros() as u64;

        let t_wrap = Instant::now();
        let h = SpCompressHandle::WithSpqr(Box::new(CompressAndSpqrResult::from_parts(
            macro_tree,
            core_spqr,
            core_node_remap,
            core_node_inv,
        )));
        timings.t_handle_wrap_us = t_wrap.elapsed().as_micros() as u64;
        h
    } else {
        let t0 = Instant::now();
        let (r, ct) = compress_borrowed_timed(n_nodes, edges_slice, contr_slice);

        timings.t_compress_us = t0.elapsed().as_micros() as u64;
        fill_compression_timings(&mut timings, ct);

        let t_wrap = Instant::now();
        let h = SpCompressHandle::PlainTree {
            tree: r.tree,
            success: r.success,
        };
        timings.t_handle_wrap_us = t_wrap.elapsed().as_micros() as u64;
        h
    };

    timings.t_total_us = total_t0.elapsed().as_micros() as u64;

    if !out_timings.is_null() {
        *out_timings = timings;
    }

    Box::into_raw(Box::new(handle))
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_timed_ffi64(
    n_nodes: u64,
    edges_ptr: *const InputEdge64,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
    out_timings: *mut SpCompressTimings,
) -> *mut SpCompressHandle {
    let Some((edges_slice, contr_slice)) =
        wide_ffi_slices(edges_ptr, edges_len, contractible_ptr, contractible_len)
    else {
        return ptr::null_mut();
    };

    if contractible_len >= n_nodes {
        if let (Some((n32, downcast_edges)), Some(contractible_len32)) = (
            downcast_u64_edges(n_nodes, edges_slice),
            checked_u64_to_u32(contractible_len),
        ) {
            return sp_compress_timed_ffi(
                n32,
                downcast_edges.as_ptr(),
                downcast_edges.len() as u32,
                downcast_edges
                    .iter()
                    .map(|edge| edge.original_edge_id.0)
                    .max()
                    .unwrap_or(0),
                contractible_ptr,
                contractible_len32,
                build_core_spqr,
                out_timings,
            );
        }
    }

    let total_t0 = Instant::now();
    let mut timings = SpCompressTimings::default();
    let handle = make_wide_handle(
        n_nodes,
        edges_slice,
        contr_slice,
        build_core_spqr,
        Some(&mut timings),
    );
    timings.t_total_us = total_t0.elapsed().as_micros() as u64;
    if !out_timings.is_null() {
        *out_timings = timings;
    }
    handle
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_timed_ffi_u64(
    n_nodes: u64,
    edges_ptr: *const InputEdge64,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
    out_timings: *mut SpCompressTimings,
) -> *mut SpCompressHandle {
    let Some((edges_slice, contr_slice)) =
        wide_ffi_slices(edges_ptr, edges_len, contractible_ptr, contractible_len)
    else {
        return ptr::null_mut();
    };
    let total_t0 = Instant::now();
    let mut timings = SpCompressTimings::default();
    let handle = make_wide_handle(
        n_nodes,
        edges_slice,
        contr_slice,
        build_core_spqr,
        Some(&mut timings),
    );
    timings.t_total_us = total_t0.elapsed().as_micros() as u64;
    if !out_timings.is_null() {
        *out_timings = timings;
    }
    handle
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_indexed_ffi(
    n_nodes: u32,
    src_ptr: *const u32,
    dst_ptr: *const u32,
    edges_len: u32,
    contractible_ptr: *const u8,
    contractible_len: u32,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    if (src_ptr.is_null() || dst_ptr.is_null()) && edges_len > 0 {
        return ptr::null_mut();
    }
    if contractible_ptr.is_null() && contractible_len > 0 {
        return ptr::null_mut();
    }
    if (contractible_len as u64) < (n_nodes as u64) {
        return ptr::null_mut();
    }

    let src_slice: &[u32] = if edges_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(src_ptr, edges_len as usize)
    };
    let dst_slice: &[u32] = if edges_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(dst_ptr, edges_len as usize)
    };
    let contr_slice: &[u8] = if contractible_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(contractible_ptr, contractible_len as usize)
    };

    let debug_indexed = std::env::var_os("BF_DEBUG_SP_COMPRESS_INDEXED_FFI").is_some();
    let t_compress = Instant::now();
    let mut used_direct_indexed = true;
    let observed_compression = observation_start();
    let cr = match try_compress_degree2_direct_indexed(n_nodes, src_slice, dst_slice, contr_slice) {
        Some(r) => r,
        None => {
            used_direct_indexed = false;
            let mut edges = Vec::with_capacity(edges_len as usize);
            for i in 0..edges_len as usize {
                edges.push(InputEdge {
                    u: NodeId(src_slice[i]),
                    v: NodeId(dst_slice[i]),
                    original_edge_id: EdgeId(i as u32),
                });
            }
            compress_borrowed(n_nodes, &edges, contr_slice)
        }
    };
    observation_compression_end(observed_compression);
    if debug_indexed {
        eprintln!(
            "[sp-compress-indexed-ffi] phase=compress ms={:.3} n_nodes={} edges={} direct={} success={} macros={} core_nodes={} core_edges={} series={} parallel={} fully_sp={}",
            t_compress.elapsed().as_secs_f64() * 1000.0,
            n_nodes,
            edges_len,
            used_direct_indexed as u8,
            cr.success as u8,
            cr.tree.stats.macro_count,
            cr.tree.stats.core_nodes,
            cr.tree.stats.core_edges_count,
            cr.tree.stats.series_reductions,
            cr.tree.stats.parallel_reductions,
            cr.tree.stats.fully_sp_reducible,
        );
    }
    let macro_tree = cr.tree;

    let handle = if build_core_spqr != 0 {
        let t_core_spqr = Instant::now();
        let Some((core_spqr, core_node_remap, core_node_inv)) =
            build_core_spqr_parts_fast(n_nodes, &macro_tree) else { return ptr::null_mut(); };
        if debug_indexed {
            eprintln!(
                "[sp-compress-indexed-ffi] phase=build_core_spqr ms={:.3} core_spqr={} remap={} inv={}",
                t_core_spqr.elapsed().as_secs_f64() * 1000.0,
                core_spqr.is_some() as u8,
                core_node_remap.len(),
                core_node_inv.len(),
            );
        }
        SpCompressHandle::WithSpqr(Box::new(CompressAndSpqrResult::from_parts(
            macro_tree,
            core_spqr,
            core_node_remap,
            core_node_inv,
        )))
    } else {
        SpCompressHandle::PlainTree {
            tree: macro_tree,
            success: cr.success,
        }
    };

    Box::into_raw(Box::new(handle))
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_indexed_ffi_u64(
    n_nodes: u64,
    src_ptr: *const u64,
    dst_ptr: *const u64,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    let Some((src_slice, dst_slice, contr_slice)) = wide_indexed_slices(
        src_ptr,
        dst_ptr,
        edges_len,
        contractible_ptr,
        contractible_len,
    ) else {
        return ptr::null_mut();
    };

    let direct = {
        let _timeline = ReductionObservation::begin();
        try_compress_degree2_direct_indexed_u64(n_nodes, src_slice, dst_slice, contr_slice)
    };
    if let Some(cr) = direct {
        return box_wide_tree(cr.tree, cr.success, build_core_spqr, None, true);
    }

    make_wide_indexed_handle(n_nodes, src_slice, dst_slice, contr_slice, build_core_spqr, true)
}

/// Builds the tree of an SP reduction with 64 bit edge ids for the 64 bit query code, without shrinking ids.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_handle_reconstruct_indexed_ffi_u64(
    handle: *mut SpCompressHandle,
    src_ptr: *const u64,
    dst_ptr: *const u64,
    edges_len: u64,
) -> *mut crate::ffi::SpqrResult64 {
    if handle.is_null() {
        return ptr::null_mut();
    }
    let owned = Box::from_raw(handle);
    let SpCompressHandle::WideWithSpqr(result) = *owned else {
        return ptr::null_mut();
    };
    // building needs the full core rows
    if result.core_edges_consumed() {
        return ptr::null_mut();
    }
    let Some((src, dst, _)) = wide_indexed_slices(
        src_ptr, dst_ptr, edges_len, ptr::null(), 0,
    ) else {
        return ptr::null_mut();
    };
    let CompressAndWideSpqrResult { mut macro_tree, core_spqr, core_node_inv, .. } = *result;
    let Ok(Some(developed)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if macro_tree.stats.input_edges != edges_len
            || edges_len >= crate::sp_compress::wide::TAG_BIT
            || src.iter().chain(dst).any(|&v| v >= macro_tree.stats.input_nodes)
        {
            return None;
        }
        macro_tree.input_endpoints.clear();
        macro_tree.input_endpoints.extend(src.iter().zip(dst).map(|(&u, &v)| [u, v]));
        let self_loops = src.iter().zip(dst).enumerate().filter_map(|(i, (&u, &v))| {
            (u == v).then_some(crate::wide::EdgeId(i as u64))
        }).collect();
        // A plain cycle becomes one closed S part, so the core is just a loop with no SPQR tree
        // That is still valid
        let closed_series_cycle = macro_tree.core_edges.as_slice().first().is_some_and(|edge| {
            macro_tree.core_edges.len()==1 && edge.u==edge.v
                && crate::sp_compress::wide::child_is_macro(edge.child)
                && macro_tree.macros.get(crate::sp_compress::wide::child_as_macro(edge.child) as usize)
                    .is_some_and(|node| node.kind==crate::sp_compress::wide::SP_KIND_SERIES
                        && node.left==node.right)
        });
        let tree = match core_spqr {
            Some(core) if !core.tree.is_empty() => {
                crate::sp_compress::reconstruct_wide::reconstruct_owned(core.tree, macro_tree, core_node_inv)
            }
            _ if macro_tree.stats.fully_sp_reducible != 0 || closed_series_cycle => {
                crate::sp_compress::reconstruct_wide::reconstruct_fully_reducible_timed(&macro_tree).0
            }
            _ => return None,
        };
        if tree.is_empty() || tree.edge_to_tree_node.len() != src.len() {
            return None;
        }
        for (i, (&u, &v)) in src.iter().zip(dst).enumerate() {
            let owner = tree.edge_to_tree_node[i];
            if (u == v && owner.is_valid()) || (u != v && !owner.is_valid())
                || (owner.is_valid() && owner.idx() >= tree.len())
            {
                return None;
            }
        }
        Some(crate::wide::SpqrResult { tree, self_loops })
    })) else {
        return ptr::null_mut();
    };
    crate::ffi::make_spqr_result64(developed)
}

/// First step of the build with 64 bit edge ids. It copies the endpoints into the reduction.
/// The handle is not freed. After success the caller can free its own columns early.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_handle_attach_endpoints_ffi_u64(
    handle: *mut SpCompressHandle,
    src_ptr: *const u64,
    dst_ptr: *const u64,
    edges_len: u64,
) -> bool {
    let Some((src, dst, _)) = wide_indexed_slices(
        src_ptr, dst_ptr, edges_len, ptr::null(), 0,
    ) else {
        return false;
    };
    attach_wide_endpoints(handle.as_mut(), src, dst, edges_len)
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_handle_attach_endpoints_ffi_u32(
    handle: *mut SpCompressHandle,
    src_ptr: *const u32,
    dst_ptr: *const u32,
    edges_len: u64,
) -> bool {
    let (Some(src), Some(dst)) = (ffi_slice(src_ptr, edges_len), ffi_slice(dst_ptr, edges_len))
    else {
        return false;
    };
    attach_wide_endpoints(handle.as_mut(), src, dst, edges_len)
}

fn attach_wide_endpoints<T: Copy + Into<u64>>(
    handle: Option<&mut SpCompressHandle>,
    src: &[T],
    dst: &[T],
    edges_len: u64,
) -> bool {
    let macro_tree = match handle {
        Some(SpCompressHandle::WideWithSpqr(result)) => &mut result.macro_tree,
        Some(SpCompressHandle::WideQueryPackedCore(result)) => &mut result.macro_tree,
        _ => return false,
    };
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if macro_tree.stats.input_edges != edges_len
            || edges_len >= crate::sp_compress::wide::TAG_BIT
            || src.iter().chain(dst).any(|&v| v.into() >= macro_tree.stats.input_nodes)
        {
            return false;
        }
        macro_tree.input_endpoints.clear();
        macro_tree.input_endpoints.extend(src.iter().zip(dst).map(|(&u, &v)| [u.into(), v.into()]));
        true
    }))
    .unwrap_or(false)
}

/// Second half, which takes and frees a handle with endpoints attached and builds the same tree.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_handle_reconstruct_attached_ffi_u64(
    handle: *mut SpCompressHandle,
) -> *mut crate::ffi::SpqrResult64 {
    if handle.is_null() {
        return ptr::null_mut();
    }
    let owned = Box::from_raw(handle);
    let SpCompressHandle::WideWithSpqr(result) = *owned else {
        return ptr::null_mut();
    };
    // building needs the full core rows
    if result.core_edges_consumed() {
        return ptr::null_mut();
    }
    let CompressAndWideSpqrResult { macro_tree, core_spqr, core_node_inv, .. } = *result;
    let Ok(Some(developed)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let edges_len = macro_tree.stats.input_edges;
        if edges_len >= crate::sp_compress::wide::TAG_BIT
            || macro_tree.input_endpoints.len() as u64 != edges_len
        {
            return None;
        }
        let edges = macro_tree.input_endpoints.len();
        let mut loop_bits = vec![0u64; edges / 64 + usize::from(edges % 64 != 0)];
        let mut self_loops = Vec::new();
        for (i, &[u, v]) in macro_tree.input_endpoints.iter().enumerate() {
            if u == v {
                loop_bits[i / 64] |= 1u64 << (i % 64);
                self_loops.push(crate::wide::EdgeId(i as u64));
            }
        }
        let closed_series_cycle = macro_tree.core_edges.as_slice().first().is_some_and(|edge| {
            macro_tree.core_edges.len()==1 && edge.u==edge.v
                && crate::sp_compress::wide::child_is_macro(edge.child)
                && macro_tree.macros.get(crate::sp_compress::wide::child_as_macro(edge.child) as usize)
                    .is_some_and(|node| node.kind==crate::sp_compress::wide::SP_KIND_SERIES
                        && node.left==node.right)
        });
        let tree = match core_spqr {
            Some(core) if !core.tree.is_empty() => {
                crate::sp_compress::reconstruct_wide::reconstruct_owned(core.tree, macro_tree, core_node_inv)
            }
            _ if macro_tree.stats.fully_sp_reducible != 0 || closed_series_cycle => {
                crate::sp_compress::reconstruct_wide::reconstruct_fully_reducible_timed(&macro_tree).0
            }
            _ => return None,
        };
        if tree.is_empty() || tree.edge_to_tree_node.len() != edges {
            return None;
        }
        for i in 0..edges {
            let is_loop = (loop_bits[i / 64] >> (i % 64)) & 1 != 0;
            let owner = tree.edge_to_tree_node[i];
            if (is_loop && owner.is_valid()) || (!is_loop && !owner.is_valid())
                || (owner.is_valid() && owner.idx() >= tree.len())
            {
                return None;
            }
        }
        Some(crate::wide::SpqrResult { tree, self_loops })
    })) else {
        return ptr::null_mut();
    };
    crate::ffi::make_spqr_result64(developed)
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_indexed_ffi_u32(
    n_nodes: u64,
    src_ptr: *const u32,
    dst_ptr: *const u32,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    compress_wide_indexed_u32(
        n_nodes, src_ptr, dst_ptr, edges_len, contractible_ptr, contractible_len,
        build_core_spqr, true, false,
    )
}

/// Query mode. Keeps core skeletons in input order, without the reverse edge table.
/// The handle can only become a plan.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_indexed_query_ffi_u32(
    n_nodes: u64,
    src_ptr: *const u32,
    dst_ptr: *const u32,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
) -> *mut SpCompressHandle {
    compress_wide_indexed_u32(
        n_nodes, src_ptr, dst_ptr, edges_len, contractible_ptr, contractible_len,
        1, false, false,
    )
}

/// Like the query call above, but a big core may drop its 24 byte rows, so callers must never read them.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_indexed_query_consuming_ffi_u32(
    n_nodes: u64,
    src_ptr: *const u32,
    dst_ptr: *const u32,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
) -> *mut SpCompressHandle {
    compress_wide_indexed_u32(
        n_nodes, src_ptr, dst_ptr, edges_len, contractible_ptr, contractible_len,
        1, false, true,
    )
}

/// Same as the query that frees its input, but hands back the column of contractible (degree two) nodes
/// after the direct reduction. The callback runs before the core build, never on the fallback path.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_indexed_query_consuming_release_ffi_u32(
    n_nodes: u64,
    src_ptr: *const u32,
    dst_ptr: *const u32,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    release_contractible: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
    release_context: *mut std::ffi::c_void,
) -> *mut SpCompressHandle {
    compress_wide_indexed_u32_releasing(
        n_nodes, src_ptr, dst_ptr, edges_len, contractible_ptr, contractible_len,
        1, false, true, release_contractible.map(|release| (release, release_context)),
    )
}

unsafe fn compress_wide_indexed_u32(
    n_nodes: u64,
    src_ptr: *const u32,
    dst_ptr: *const u32,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
    track_core_edge_mapping: bool,
    consume_core_children_permitted: bool,
) -> *mut SpCompressHandle {
    compress_wide_indexed_u32_releasing(
        n_nodes, src_ptr, dst_ptr, edges_len, contractible_ptr, contractible_len,
        build_core_spqr, track_core_edge_mapping, consume_core_children_permitted, None,
    )
}

type ContractibleRelease = (unsafe extern "C" fn(*mut std::ffi::c_void), *mut std::ffi::c_void);

#[allow(clippy::too_many_arguments)]
unsafe fn compress_wide_indexed_u32_releasing(
    n_nodes: u64,
    src_ptr: *const u32,
    dst_ptr: *const u32,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
    track_core_edge_mapping: bool,
    consume_core_children_permitted: bool,
    release_contractible: Option<ContractibleRelease>,
) -> *mut SpCompressHandle {
    let (Some(src), Some(dst), Some(contractible)) = (
        ffi_slice(src_ptr, edges_len),
        ffi_slice(dst_ptr, edges_len),
        ffi_slice(contractible_ptr, contractible_len),
    ) else {
        return ptr::null_mut();
    };
    // the core node column may stay a bitmap until the core is built
    let defer_core_nodes = consume_core_children_permitted
        && build_core_spqr != 0
        && !track_core_edge_mapping
        && deferred_core_nodes_admitted();
    let direct = {
        let _timeline = ReductionObservation::begin();
        if defer_core_nodes {
            try_compress_degree2_direct_indexed_u32_deferred_core_nodes(n_nodes, src, dst, contractible)
        } else {
            try_compress_degree2_direct_indexed_u32(n_nodes, src, dst, contractible)
        }
    };
    if let Some(cr) = direct {
        // The direct reduction was the last reader of the contractible node column
        if let Some((release, context)) = release_contractible {
            let _ = contractible;
            release(context);
        }
        return box_wide_tree_policy(
            cr.tree, cr.success, build_core_spqr, None, track_core_edge_mapping,
            consume_core_children_permitted,
        );
    }
    make_wide_indexed_handle_policy(
        n_nodes, src, dst, contractible, build_core_spqr, track_core_edge_mapping,
        consume_core_children_permitted,
    )
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_indexed_ffi_u40(
    n_nodes: u64,
    src_low_ptr: *const u32,
    dst_low_ptr: *const u32,
    src_high_ptr: *const u8,
    dst_high_ptr: *const u8,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    let Some(edges) = wide_indexed_u40_slices(
        src_low_ptr,
        dst_low_ptr,
        src_high_ptr,
        dst_high_ptr,
        edges_len,
        contractible_ptr,
        contractible_len,
    ) else {
        return ptr::null_mut();
    };

    if let Some(cr) = try_compress_degree2_direct_indexed_u40(
        n_nodes,
        edges.src_low,
        edges.dst_low,
        edges.src_high,
        edges.dst_high,
        edges.contractible,
    ) {
        return box_wide_tree(cr.tree, cr.success, build_core_spqr, None, true);
    }

    let mut unpacked = Vec::with_capacity(edges.src_low.len());
    for i in 0..edges.src_low.len() {
        unpacked.push(InputEdge64 {
            u: decode_u40_endpoint(edges.src_low[i], edges.src_high[i]),
            v: decode_u40_endpoint(edges.dst_low[i], edges.dst_high[i]),
            original_edge_id: i as u64,
        });
    }
    make_wide_handle(
        n_nodes,
        &unpacked,
        edges.contractible,
        build_core_spqr,
        None,
    )
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_indexed_subset_ffi_u64(
    n_nodes: u64,
    src_ptr: *const u64,
    dst_ptr: *const u64,
    edges_len: u64,
    selection_ptr: *const SpCompressEdgeSelection,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    let Some((src, dst, contractible)) = wide_indexed_slices(
        src_ptr,
        dst_ptr,
        edges_len,
        contractible_ptr,
        contractible_len,
    ) else {
        return failed_wide_handle();
    };
    let Some(selection) = indexed_subset_selection(selection_ptr) else {
        return failed_wide_handle();
    };
    let Some(compression) =
        try_compress_degree2_direct_indexed_subset_u64(n_nodes, src, dst, contractible, selection)
    else {
        return failed_wide_handle();
    };
    box_wide_tree(compression.tree, compression.success, build_core_spqr, None, true)
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_indexed_subset_ffi_u32(
    n_nodes: u64,
    src_ptr: *const u32,
    dst_ptr: *const u32,
    edges_len: u64,
    selection_ptr: *const SpCompressEdgeSelection,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    let (Some(src), Some(dst), Some(contractible)) = (
        ffi_slice(src_ptr, edges_len),
        ffi_slice(dst_ptr, edges_len),
        ffi_slice(contractible_ptr, contractible_len),
    ) else {
        return failed_wide_handle();
    };
    let Some(selection) = indexed_subset_selection(selection_ptr) else {
        return failed_wide_handle();
    };
    let Some(compression) =
        try_compress_degree2_direct_indexed_subset_u32(n_nodes, src, dst, contractible, selection)
    else {
        return failed_wide_handle();
    };
    box_wide_tree(compression.tree, compression.success, build_core_spqr, None, true)
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_indexed_subset_ffi_u40(
    n_nodes: u64,
    src_low_ptr: *const u32,
    dst_low_ptr: *const u32,
    src_high_ptr: *const u8,
    dst_high_ptr: *const u8,
    edges_len: u64,
    selection_ptr: *const SpCompressEdgeSelection,
    contractible_ptr: *const u8,
    contractible_len: u64,
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    let Some(edges) = wide_indexed_u40_slices(
        src_low_ptr,
        dst_low_ptr,
        src_high_ptr,
        dst_high_ptr,
        edges_len,
        contractible_ptr,
        contractible_len,
    ) else {
        return failed_wide_handle();
    };
    let Some(selection) = indexed_subset_selection(selection_ptr) else {
        return failed_wide_handle();
    };
    let Some(compression) = try_compress_degree2_direct_indexed_subset_u40(
        n_nodes,
        edges.src_low,
        edges.dst_low,
        edges.src_high,
        edges.dst_high,
        edges.contractible,
        selection,
    ) else {
        return failed_wide_handle();
    };
    box_wide_tree(compression.tree, compression.success, build_core_spqr, None, true)
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_free(handle: *mut SpCompressHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}


fn box_separator_factors_from_result(
    result: &CompressAndSpqrResult,
) -> *mut SpCompressSeparatorFactors {
    let Ok(factors) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::sp_compress::reconstruct::separator_factors_from_compress_result(result)
    })) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(SpCompressSeparatorFactors { factors }))
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_build_separator_factors(
    handle: *const SpCompressHandle,
) -> *mut SpCompressSeparatorFactors {
    if handle.is_null() {
        return ptr::null_mut();
    }
    let SpCompressHandle::WithSpqr(result) = &*handle else {
        return ptr::null_mut();
    };
    box_separator_factors_from_result(result)
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_build_separator_factors_graph(
    handle: *mut SpCompressHandle,
    graph: *const Graph,
) -> *mut SpCompressSeparatorFactors {
    if handle.is_null() || graph.is_null() {
        return ptr::null_mut();
    }
    let graph = &*graph;
    let SpCompressHandle::WithSpqr(result) = &mut *handle else {
        return ptr::null_mut();
    };
    if result.macro_tree.stats.input_nodes as usize != graph.num_nodes()
        || result.macro_tree.stats.input_edges as usize != graph.num_edges()
    {
        return ptr::null_mut();
    }
    populate_graph_input_endpoints(&mut result.macro_tree, graph);
    box_separator_factors_from_result(result)
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_build_separator_factors_indexed(
    handle: *mut SpCompressHandle,
    src_ptr: *const u32,
    dst_ptr: *const u32,
    edges_len: u32,
) -> *mut SpCompressSeparatorFactors {
    if handle.is_null() || ((src_ptr.is_null() || dst_ptr.is_null()) && edges_len > 0) {
        return ptr::null_mut();
    }
    let src = if edges_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(src_ptr, edges_len as usize)
    };
    let dst = if edges_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(dst_ptr, edges_len as usize)
    };
    let SpCompressHandle::WithSpqr(result) = &mut *handle else {
        return ptr::null_mut();
    };
    if result.macro_tree.stats.input_edges as usize != edges_len as usize {
        return ptr::null_mut();
    }
    let n_nodes = result.macro_tree.stats.input_nodes;
    if src.iter().any(|&node| node >= n_nodes) || dst.iter().any(|&node| node >= n_nodes) {
        return ptr::null_mut();
    }

    let inserted_endpoints = result.macro_tree.input_endpoints.is_empty();
    if inserted_endpoints {
        result.macro_tree.input_endpoints.reserve(edges_len as usize);
        for i in 0..edges_len as usize {
            result.macro_tree.input_endpoints.push([src[i], dst[i]]);
        }
    }
    let out = box_separator_factors_from_result(result);
    if inserted_endpoints {
        result.macro_tree.input_endpoints.clear();
        result.macro_tree.input_endpoints.shrink_to_fit();
    }
    out
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_get_separator_factors(
    factors: *const SpCompressSeparatorFactors,
) -> SpCompressSeparatorFactorView {
    if factors.is_null() {
        return SpCompressSeparatorFactorView {
            factors_ptr: ptr::null(),
            factors_len: 0,
        };
    }
    let factors = &(*factors).factors;
    SpCompressSeparatorFactorView {
        factors_ptr: factors.as_ptr(),
        factors_len: factors.len() as u64,
    }
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_separator_factors_free(
    factors: *mut SpCompressSeparatorFactors,
) {
    if !factors.is_null() {
        drop(Box::from_raw(factors));
    }
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_success(handle: *const SpCompressHandle) -> u8 {
    if handle.is_null() {
        return 0;
    }

    if (*handle).success() {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_get_tree(handle: *const SpCompressHandle) -> MacroTreeFfi {
    if handle.is_null() {
        return MacroTreeFfi {
            macros_ptr: ptr::null(),
            macros_len: 0,
            children_ptr: ptr::null(),
            children_len: 0,
            core_edges_ptr: ptr::null(),
            core_edges_len: 0,
            core_nodes_ptr: ptr::null(),
            core_nodes_len: 0,
            input_endpoints_ptr: ptr::null(),
            input_endpoints_len: 0,
            stats: CompressionStats::default(),
        };
    }

    let Some(t) = (*handle).tree() else {
        return MacroTreeFfi {
            macros_ptr: ptr::null(),
            macros_len: 0,
            children_ptr: ptr::null(),
            children_len: 0,
            core_edges_ptr: ptr::null(),
            core_edges_len: 0,
            core_nodes_ptr: ptr::null(),
            core_nodes_len: 0,
            input_endpoints_ptr: ptr::null(),
            input_endpoints_len: 0,
            stats: CompressionStats::default(),
        };
    };

    MacroTreeFfi {
        macros_ptr: t.macros.as_ptr(),
        macros_len: t.macros.len() as u64,
        children_ptr: t.children.as_ptr(),
        children_len: t.children.len() as u64,
        core_edges_ptr: t.core_edges.as_ptr(),
        core_edges_len: t.core_edges.len() as u64,
        core_nodes_ptr: t.core_nodes.as_ptr() as *const u32,
        core_nodes_len: t.core_nodes.len() as u64,
        input_endpoints_ptr: t.input_endpoints.as_ptr() as *const u32,
        input_endpoints_len: (t.input_endpoints.len() * 2) as u64,
        stats: t.stats,
    }
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_get_tree_u64(
    handle: *const SpCompressHandle,
) -> MacroTreeFfi64 {
    if handle.is_null() {
        return MacroTreeFfi64::empty();
    }
    let Some(t) = (*handle).wide_tree() else {
        return MacroTreeFfi64::empty();
    };
    // no endpoint rows here. Report (null, 0) so a reader that checks the count fails
    let consumed = matches!(&*handle, SpCompressHandle::WideWithSpqr(r) if r.core_edges_consumed());
    MacroTreeFfi64 {
        macros_ptr: t.macros.as_ptr(),
        macros_len: t.macros.len() as u64,
        children_ptr: t.children.as_ptr(),
        children_len: t.children.len() as u64,
        core_edges_ptr: if consumed { ptr::null() } else { t.core_edges.as_ptr() },
        core_edges_len: t.core_edges.len() as u64,
        core_nodes_ptr: t.core_nodes.as_ptr() as *const u64,
        core_nodes_len: t.core_nodes.len() as u64,
        input_endpoints_ptr: t.input_endpoints.as_ptr() as *const u64,
        input_endpoints_len: (t.input_endpoints.len() * 2) as u64,
        stats: t.stats,
    }
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_get_core_spqr(
    handle: *const SpCompressHandle,
) -> *const crate::SpqrTree {
    if handle.is_null() {
        return ptr::null();
    }

    if let SpCompressHandle::WithSpqr(r) = &*handle {
        if let Some(s) = &r.core_spqr {
            return &s.tree as *const _;
        }
    }

    ptr::null()
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_get_core_spqr_u64(
    handle: *const SpCompressHandle,
) -> *const crate::wide::SpqrTree {
    if handle.is_null() {
        return ptr::null();
    }

    if let SpCompressHandle::WideWithSpqr(r) = &*handle {
        // a core tree export needs the core rows
        if r.core_edges_consumed() {
            return ptr::null();
        }
        if let Some(s) = &r.core_spqr {
            return &s.tree as *const _;
        }
    }

    ptr::null()
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_core_node_inv(
    handle: *const SpCompressHandle,
    out_len: *mut u32,
) -> *const NodeId {
    if handle.is_null() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return ptr::null();
    }

    if let SpCompressHandle::WithSpqr(r) = &*handle {
        if r.core_spqr.is_none() {
            if !out_len.is_null() {
                *out_len = 0;
            }
            return ptr::null();
        }

        let inv: &[NodeId] = if r.core_node_inv.is_empty() {
            &r.macro_tree.core_nodes
        } else {
            &r.core_node_inv
        };
        if !out_len.is_null() {
            *out_len = inv.len() as u32;
        }
        if inv.is_empty() {
            return ptr::null();
        }
        return inv.as_ptr();
    }

    if !out_len.is_null() {
        *out_len = 0;
    }

    ptr::null()
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_core_node_inv_u64(
    handle: *const SpCompressHandle,
    out_len: *mut u64,
) -> *const u64 {
    if handle.is_null() {
        if !out_len.is_null() {
            *out_len = 0;
        }
        return ptr::null();
    }

    if let SpCompressHandle::WideWithSpqr(r) = &*handle {
        if r.core_spqr.is_none() {
            if !out_len.is_null() {
                *out_len = 0;
            }
            return ptr::null();
        }
        let inv: &[crate::wide::NodeId] = if r.core_node_inv.is_empty() {
            &r.macro_tree.core_nodes
        } else {
            &r.core_node_inv
        };
        if !out_len.is_null() {
            *out_len = inv.len() as u64;
        }
        if inv.is_empty() {
            return ptr::null();
        }
        return inv.as_ptr() as *const u64;
    }

    if !out_len.is_null() {
        *out_len = 0;
    }
    ptr::null()
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_reconstruct_ffi(
    n_nodes: u32,
    edges_ptr: *const InputEdge,
    edges_len: u32,
    _max_original_edge_id: u32,
    contractible_ptr: *const u8,
    contractible_len: u32,
) -> *mut crate::SpqrResult {
    if edges_ptr.is_null() && edges_len > 0 {
        return ptr::null_mut();
    }
    if contractible_ptr.is_null() && contractible_len > 0 {
        return ptr::null_mut();
    }
    if (contractible_len as u64) < (n_nodes as u64) {
        return ptr::null_mut();
    }

    let edges_slice: &[InputEdge] = if edges_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(edges_ptr, edges_len as usize)
    };
    let contr_slice: &[u8] = if contractible_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(contractible_ptr, contractible_len as usize)
    };

    let result =
        crate::sp_compress::compress_and_build_spqr_borrowed(n_nodes, edges_slice, contr_slice);

    let tree = crate::sp_compress::reconstruct::reconstruct_from_compress_result(&result);

    let self_loops: Vec<crate::EdgeId> = edges_slice
        .iter()
        .filter(|e| e.u == e.v)
        .map(|e| e.original_edge_id)
        .collect();

    let spqr_result = crate::SpqrResult { tree, self_loops };
    Box::into_raw(Box::new(spqr_result))
}

fn populate_graph_input_endpoints(tree: &mut crate::sp_compress::SpTree, graph: &Graph) {
    // The fallback already fills this column. The fast path leaves it empty,
    // so blocks that keep their ids skip it
    if !tree.input_endpoints.is_empty() {
        return;
    }
    tree.input_endpoints.reserve(graph.num_edges());
    for i in 0..graph.num_edges() {
        let edge = graph.edge(EdgeId(i as u32));
        tree.input_endpoints.push([edge.src.0, edge.dst.0]);
    }
}

/// Rebuilds the tree straight from the Rust graph held by the C++ side, which saves work per input edge.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_reconstruct_graph_ffi(
    graph: *const Graph,
    contractible_ptr: *const u8,
    contractible_len: u32,
) -> *mut crate::SpqrResult {
    if graph.is_null() || (contractible_ptr.is_null() && contractible_len > 0) {
        return ptr::null_mut();
    }
    let graph = &*graph;
    if graph.num_nodes() > u32::MAX as usize
        || graph.num_edges() > u32::MAX as usize
        || (contractible_len as usize) < graph.num_nodes()
    {
        return ptr::null_mut();
    }
    let contractible = if contractible_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(contractible_ptr, contractible_len as usize)
    };

    let result = match try_compress_degree2_direct_graph(graph, contractible) {
        Some(result) => result,
        None => {
            let mut edges = Vec::with_capacity(graph.num_edges());
            for i in 0..graph.num_edges() {
                let edge = graph.edge(EdgeId(i as u32));
                edges.push(InputEdge {
                    u: edge.src,
                    v: edge.dst,
                    original_edge_id: EdgeId(i as u32),
                });
            }
            compress_borrowed(graph.num_nodes() as u32, &edges, contractible)
        }
    };
    if !result.success {
        return ptr::null_mut();
    }
    let mut macro_tree = result.tree;
    if macro_tree.stats.macro_count == 0 {
        return Box::into_raw(Box::new(crate::build_spqr(graph)));
    }
    populate_graph_input_endpoints(&mut macro_tree, graph);
    let Some((core_spqr, core_node_remap, core_node_inv)) =
        build_core_spqr_parts_fast(graph.num_nodes() as u32, &macro_tree) else { return ptr::null_mut(); };
    let result =
        CompressAndSpqrResult::from_parts(macro_tree, core_spqr, core_node_remap, core_node_inv);
    let tree = crate::sp_compress::reconstruct::reconstruct_from_compress_result(&result);
    let self_loops = (0..graph.num_edges())
        .filter_map(|i| {
            let edge = graph.edge(EdgeId(i as u32));
            (edge.src == edge.dst).then_some(EdgeId(i as u32))
        })
        .collect();
    Box::into_raw(Box::new(crate::SpqrResult { tree, self_loops }))
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_reconstruct_graph_with_stats_ffi(
    graph: *const Graph,
    contractible_ptr: *const u8,
    contractible_len: u32,
    out_stats: *mut CompressionStats,
) -> *mut crate::SpqrResult {
    if graph.is_null() || (contractible_ptr.is_null() && contractible_len > 0) {
        return ptr::null_mut();
    }
    let graph = &*graph;
    if graph.num_nodes() > u32::MAX as usize
        || graph.num_edges() > u32::MAX as usize
        || (contractible_len as usize) < graph.num_nodes()
    {
        return ptr::null_mut();
    }
    let contractible = if contractible_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(contractible_ptr, contractible_len as usize)
    };
    let result = match try_compress_degree2_direct_graph(graph, contractible) {
        Some(result) => result,
        None => {
            let mut edges = Vec::with_capacity(graph.num_edges());
            for i in 0..graph.num_edges() {
                let edge = graph.edge(EdgeId(i as u32));
                edges.push(InputEdge {
                    u: edge.src,
                    v: edge.dst,
                    original_edge_id: EdgeId(i as u32),
                });
            }
            compress_borrowed(graph.num_nodes() as u32, &edges, contractible)
        }
    };
    if !result.success {
        return ptr::null_mut();
    }
    let mut macro_tree = result.tree;
    if !out_stats.is_null() {
        *out_stats = macro_tree.stats;
    }
    if macro_tree.stats.macro_count == 0 {
        return Box::into_raw(Box::new(crate::build_spqr(graph)));
    }
    populate_graph_input_endpoints(&mut macro_tree, graph);
    let Some((core_spqr, core_node_remap, core_node_inv)) =
        build_core_spqr_parts_fast(graph.num_nodes() as u32, &macro_tree) else { return ptr::null_mut(); };
    let result =
        CompressAndSpqrResult::from_parts(macro_tree, core_spqr, core_node_remap, core_node_inv);
    let tree = crate::sp_compress::reconstruct::reconstruct_from_compress_result(&result);
    let self_loops = (0..graph.num_edges())
        .filter_map(|i| {
            let edge = graph.edge(EdgeId(i as u32));
            (edge.src == edge.dst).then_some(EdgeId(i as u32))
        })
        .collect();
    Box::into_raw(Box::new(crate::SpqrResult { tree, self_loops }))
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_reconstruct_with_timings_ffi(
    n_nodes: u32,
    edges_ptr: *const InputEdge,
    edges_len: u32,
    _max_original_edge_id: u32,
    contractible_ptr: *const u8,
    contractible_len: u32,
    out_stats: *mut CompressionStats,
    out_timings: *mut SpCompressTimings,
) -> *mut crate::SpqrResult {
    if edges_ptr.is_null() && edges_len > 0 {
        return ptr::null_mut();
    }
    if contractible_ptr.is_null() && contractible_len > 0 {
        return ptr::null_mut();
    }
    if (contractible_len as u64) < (n_nodes as u64) {
        return ptr::null_mut();
    }

    let edges_slice: &[InputEdge] = if edges_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(edges_ptr, edges_len as usize)
    };
    let contr_slice: &[u8] = if contractible_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(contractible_ptr, contractible_len as usize)
    };

    let mut timings = SpCompressTimings::default();

    let t0 = Instant::now();
    let cr = compress_borrowed(n_nodes, edges_slice, contr_slice);
    let macro_tree = cr.tree;
    timings.t_compress_us = t0.elapsed().as_micros() as u64;

    if !out_stats.is_null() {
        *out_stats = macro_tree.stats;
    }

    let t1 = Instant::now();
    let (core_spqr, core_node_remap, core_node_inv) =
        build_core_spqr_timed(n_nodes, &macro_tree, &mut timings, false);

    timings.t_build_spqr_core_us = t1.elapsed().as_micros() as u64;

    let result =
        CompressAndSpqrResult::from_parts(macro_tree, core_spqr, core_node_remap, core_node_inv);

    let (tree, rt) = match &result.core_spqr {
        Some(spqr) if !spqr.tree.is_empty() => {
            let core_node_inv = if result.core_node_inv.is_empty() {
                &result.macro_tree.core_nodes
            } else {
                &result.core_node_inv
            };
            crate::sp_compress::reconstruct::reconstruct_timed(
                &spqr.tree,
                &result.macro_tree,
                core_node_inv,
            )
        }
        _ => crate::sp_compress::reconstruct::reconstruct_fully_reducible_timed(&result.macro_tree),
    };

    fill_production_reconstruct_timings(&mut timings, rt);

    if !out_timings.is_null() {
        *out_timings = timings;
    }

    let self_loops: Vec<crate::EdgeId> = edges_slice
        .iter()
        .filter(|e| e.u == e.v)
        .map(|e| e.original_edge_id)
        .collect();

    let spqr_result = crate::SpqrResult { tree, self_loops };
    Box::into_raw(Box::new(spqr_result))
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_reconstruct_graph_with_timings_ffi(
    graph: *const Graph,
    contractible_ptr: *const u8,
    contractible_len: u32,
    out_stats: *mut CompressionStats,
    out_timings: *mut SpCompressTimings,
) -> *mut crate::SpqrResult {
    if graph.is_null() || (contractible_ptr.is_null() && contractible_len > 0) {
        return ptr::null_mut();
    }
    let graph = &*graph;
    if graph.num_nodes() > u32::MAX as usize
        || graph.num_edges() > u32::MAX as usize
        || (contractible_len as usize) < graph.num_nodes()
    {
        return ptr::null_mut();
    }
    let contractible = if contractible_len == 0 {
        &[]
    } else {
        slice::from_raw_parts(contractible_ptr, contractible_len as usize)
    };
    let mut timings = SpCompressTimings::default();
    let compress_t0 = Instant::now();
    let result = match try_compress_degree2_direct_graph(graph, contractible) {
        Some(result) => result,
        None => {
            let mut edges = Vec::with_capacity(graph.num_edges());
            for i in 0..graph.num_edges() {
                let edge = graph.edge(EdgeId(i as u32));
                edges.push(InputEdge {
                    u: edge.src,
                    v: edge.dst,
                    original_edge_id: EdgeId(i as u32),
                });
            }
            compress_borrowed(graph.num_nodes() as u32, &edges, contractible)
        }
    };
    timings.t_compress_us = compress_t0.elapsed().as_micros() as u64;
    if !result.success {
        return ptr::null_mut();
    }
    let mut macro_tree = result.tree;
    if !out_stats.is_null() {
        *out_stats = macro_tree.stats;
    }
    if macro_tree.stats.macro_count == 0 {
        let core_t0 = Instant::now();
        let result = crate::build_spqr(graph);
        timings.t_build_spqr_core_us = core_t0.elapsed().as_micros() as u64;
        if !out_timings.is_null() {
            *out_timings = timings;
        }
        return Box::into_raw(Box::new(result));
    }
    populate_graph_input_endpoints(&mut macro_tree, graph);
    let core_t0 = Instant::now();
    let (core_spqr, core_node_remap, core_node_inv) =
        build_core_spqr_timed(graph.num_nodes() as u32, &macro_tree, &mut timings, false);
    timings.t_build_spqr_core_us = core_t0.elapsed().as_micros() as u64;
    let result =
        CompressAndSpqrResult::from_parts(macro_tree, core_spqr, core_node_remap, core_node_inv);
    let (tree, rt) = match &result.core_spqr {
        Some(spqr) if !spqr.tree.is_empty() => {
            let core_node_inv = if result.core_node_inv.is_empty() {
                &result.macro_tree.core_nodes
            } else {
                &result.core_node_inv
            };
            crate::sp_compress::reconstruct::reconstruct_timed(
                &spqr.tree,
                &result.macro_tree,
                core_node_inv,
            )
        }
        _ => crate::sp_compress::reconstruct::reconstruct_fully_reducible_timed(&result.macro_tree),
    };
    fill_production_reconstruct_timings(&mut timings, rt);
    if !out_timings.is_null() {
        *out_timings = timings;
    }
    let self_loops = (0..graph.num_edges())
        .filter_map(|i| {
            let edge = graph.edge(EdgeId(i as u32));
            (edge.src == edge.dst).then_some(EdgeId(i as u32))
        })
        .collect();
    Box::into_raw(Box::new(crate::SpqrResult { tree, self_loops }))
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_reconstruct_ffi64(
    n_nodes: u64,
    edges_ptr: *const InputEdge64,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
) -> *mut crate::ffi::SpqrResult64 {
    sp_compress_reconstruct_with_timings_ffi64(
        n_nodes,
        edges_ptr,
        edges_len,
        contractible_ptr,
        contractible_len,
        ptr::null_mut(),
        ptr::null_mut(),
    )
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_reconstruct_ffi_u64(
    n_nodes: u64,
    edges_ptr: *const InputEdge64,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
) -> *mut crate::ffi::SpqrResult64 {
    sp_compress_reconstruct_ffi64(
        n_nodes,
        edges_ptr,
        edges_len,
        contractible_ptr,
        contractible_len,
    )
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_reconstruct_with_timings_ffi64(
    n_nodes: u64,
    edges_ptr: *const InputEdge64,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    out_stats: *mut crate::sp_compress::wide::CompressionStats,
    out_timings: *mut SpCompressTimings,
) -> *mut crate::ffi::SpqrResult64 {
    let Some((edges_slice, contr_slice)) =
        wide_ffi_slices(edges_ptr, edges_len, contractible_ptr, contractible_len)
    else {
        return ptr::null_mut();
    };

    let Some(wide_edges) = wide_edges_from_ffi_dense(edges_slice) else {
        return ptr::null_mut();
    };

    let total_t0 = Instant::now();
    let mut timings = SpCompressTimings::default();

    let t0 = Instant::now();
    let cr =
        crate::sp_compress::wide::compress_borrowed_remapped(n_nodes, &wide_edges, contr_slice);
    let macro_tree = cr.tree;
    timings.t_compress_us = t0.elapsed().as_micros() as u64;

    if !cr.success {
        return ptr::null_mut();
    }

    if !out_stats.is_null() {
        *out_stats = macro_tree.stats;
    }

    let t1 = Instant::now();
    let (core_spqr, core_node_inv) = build_core_spqr_wide_timed(&macro_tree, Some(&mut timings), true);
    timings.t_build_spqr_core_us = t1.elapsed().as_micros() as u64;

    let (tree, rt) = match &core_spqr {
        Some(spqr) if !spqr.tree.is_empty() => {
            let inv: &[crate::wide::NodeId] = if core_node_inv.is_empty() {
                &macro_tree.core_nodes
            } else {
                &core_node_inv
            };
            crate::sp_compress::reconstruct_wide::reconstruct_timed(&spqr.tree, &macro_tree, inv)
        }
        _ => crate::sp_compress::reconstruct_wide::reconstruct_fully_reducible_timed(&macro_tree),
    };

    fill_wide_production_reconstruct_timings(&mut timings, rt);
    timings.t_total_us = total_t0.elapsed().as_micros() as u64;

    if !out_timings.is_null() {
        *out_timings = timings;
    }

    let self_loops: Vec<crate::wide::EdgeId> = wide_edges
        .iter()
        .filter(|e| e.u == e.v)
        .map(|e| e.original_edge_id)
        .collect();
    crate::ffi::make_spqr_result64(crate::wide::SpqrResult { tree, self_loops })
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_reconstruct_with_timings_ffi_u64(
    n_nodes: u64,
    edges_ptr: *const InputEdge64,
    edges_len: u64,
    contractible_ptr: *const u8,
    contractible_len: u64,
    out_stats: *mut crate::sp_compress::wide::CompressionStats,
    out_timings: *mut SpCompressTimings,
) -> *mut crate::ffi::SpqrResult64 {
    sp_compress_reconstruct_with_timings_ffi64(
        n_nodes,
        edges_ptr,
        edges_len,
        contractible_ptr,
        contractible_len,
        out_stats,
        out_timings,
    )
}

#[cfg(test)]
#[path = "core_children_ffi_tests.rs"]
mod core_children_ffi_tests;

#[cfg(test)]
#[path = "core_children_bench.rs"]
mod core_children_bench;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EdgeId;

    #[test]
    fn wide_core_remap_bounds_dense_storage_and_keeps_sparse_ids_wide() {
        use crate::wide::NodeId as WideNodeId;

        // isolated nodes don't make the map bigger
        let nodes = [WideNodeId(3), WideNodeId(0), WideNodeId(1)];
        let dense = WideCoreNodeMapper::new(u64::MAX, &nodes).unwrap();
        assert!(matches!(&dense, WideCoreNodeMapper::Dense(map) if map.len() == 4));
        for (idx, node) in nodes.iter().enumerate() {
            assert_eq!(dense.lookup(node.0), Some(idx as u64));
        }
        assert_eq!(dense.lookup(2), None);
        assert_eq!(dense.lookup(4), None);
        assert_eq!(dense.lookup(u64::MAX), None);

        let base = 1u64 << 40;
        let nodes = [WideNodeId(base + 3), WideNodeId(base), WideNodeId(base + 1)];
        let sparse = WideCoreNodeMapper::new(base + 4, &nodes).unwrap();
        assert!(matches!(&sparse, WideCoreNodeMapper::Sparse(map) if map.len() == 3));
        for (idx, node) in nodes.iter().enumerate() {
            assert_eq!(sparse.lookup(node.0), Some(idx as u64));
        }
        assert_eq!(sparse.lookup(base + 2), None);

        assert_eq!(WideCoreNodeMapper::dense_len(2, 7), Some(8));
        assert_eq!(WideCoreNodeMapper::dense_len(2, 8), None);
        assert_eq!(WideCoreNodeMapper::dense_len(2, u64::MAX), None);
        if usize::BITS > 32 {
            let max_count = u32::MAX as usize;
            assert_eq!(WideCoreNodeMapper::dense_len(max_count, 3), Some(4));
            assert_eq!(WideCoreNodeMapper::dense_len(max_count + 1, 3), None);
        }
    }

    #[test]
    fn wide_core_remap_rejects_invalid_nodes_and_missing_endpoints() {
        use crate::wide::NodeId as WideNodeId;

        let base = 1u64 << 40;
        for (bound, nodes) in [
            (4, vec![WideNodeId(4)]),
            (0, vec![WideNodeId(u64::MAX)]),
            (4, vec![WideNodeId(1), WideNodeId(1)]),
            (base + 4, vec![WideNodeId(base), WideNodeId(base)]),
            (0, vec![]),
        ] {
            assert!(WideCoreNodeMapper::new(bound, &nodes).is_none());
        }

        for (base, missing) in [(0, 2), (0, 5), (base, base + 2)] {
            let mut tree = crate::sp_compress::wide::SpTree::default();
            tree.core_nodes = [0, 1, 3, 4].map(|v| WideNodeId(base + v)).to_vec();
            tree.stats.input_nodes = base + 6;
            tree.core_edges.push(crate::sp_compress::wide::CoreEdge {
                u: base,
                v: missing,
                child: 0,
            });
            let (core, inv) = build_core_spqr_wide_timed(&tree, None, true);
            assert!(core.is_none());
            assert_eq!(inv, tree.core_nodes);
        }
    }

    #[test]
    fn wide_core_remap_preserves_spqr_and_legacy_unknown_node_bounds() {
        use crate::wide::NodeId as WideNodeId;

        let edges = [(1, 3), (1, 0), (1, 2), (3, 0), (3, 2), (0, 2)];
        for base in [0, 1u64 << 40] {
            // keep the inverse unsorted on purpose, as some snapshots do
            let nodes = [2, 0, 3, 1].map(|v| WideNodeId(base + v));
            for extras in [vec![], vec![(3, 1)], vec![(3, 1), (2, 2)]] {
                let local_edges: Vec<_> = edges.iter().copied().chain(extras).collect();
                let mut expected_graph = crate::wide::Graph::with_capacity(4, local_edges.len());
                expected_graph.add_nodes_fast(4);
                let mut tree = crate::sp_compress::wide::SpTree::default();
                tree.core_nodes = nodes.to_vec();
                for (child, &(u, v)) in local_edges.iter().enumerate() {
                    expected_graph.add_edge(WideNodeId(u as u64), WideNodeId(v as u64));
                    tree.core_edges.push(crate::sp_compress::wide::CoreEdge {
                        u: nodes[u].0,
                        v: nodes[v].0,
                        child: child as u64,
                    });
                }
                let (expected, _) = crate::wide::build_spqr_raw_timed(&expected_graph);
                for input_nodes in [0, base + 4] {
                    tree.stats.input_nodes = input_nodes;
                    let (actual, inv) = build_core_spqr_wide_timed(&tree, None, true);
                    let actual = actual.expect("valid core with known or legacy unknown node bound");
                    assert_eq!(inv, nodes);
                    assert!(actual.tree == expected.tree);
                    assert_eq!(actual.self_loops, expected.self_loops);
                }
            }
        }
    }

    fn split_u40(values: &[u64]) -> (Vec<u32>, Vec<u8>) {
        (
            values.iter().map(|&value| value as u32).collect(),
            values.iter().map(|&value| (value >> 32) as u8).collect(),
        )
    }

    fn k4(offset: u64) -> ([u64; 6], [u64; 6]) {
        (
            [offset, offset, offset, offset + 1, offset + 1, offset + 2],
            [
                offset + 1,
                offset + 2,
                offset + 3,
                offset + 2,
                offset + 3,
                offset + 3,
            ],
        )
    }

    fn assert_wide_macro_columns_equal(
        left: &crate::sp_compress::wide::SpTree,
        right: &crate::sp_compress::wide::SpTree,
    ) {
        assert_eq!(left.macros.len(), right.macros.len());
        for (a, b) in left.macros.iter().zip(&right.macros) {
            assert_eq!(
                (
                    a.kind,
                    a._pad,
                    a.left,
                    a.right,
                    a.children_offset,
                    a.children_count,
                ),
                (
                    b.kind,
                    b._pad,
                    b.left,
                    b.right,
                    b.children_offset,
                    b.children_count,
                )
            );
        }
        assert_eq!(left.children, right.children);
        assert_eq!(left.core_edges.len(), right.core_edges.len());
        for (a, b) in left.core_edges.iter().zip(&right.core_edges) {
            assert_eq!((a.u, a.v, a.child), (b.u, b.v, b.child));
        }
        assert!(left.core_nodes == right.core_nodes);
        assert_eq!(
            (
                left.stats.input_nodes,
                left.stats.input_edges,
                left.stats.core_nodes,
                left.stats.core_edges_count,
                left.stats.macro_count,
                left.stats.macro_series,
                left.stats.macro_parallel,
                left.stats.series_reductions,
                left.stats.parallel_reductions,
                left.stats.iterations,
                left.stats.fully_sp_reducible,
            ),
            (
                right.stats.input_nodes,
                right.stats.input_edges,
                right.stats.core_nodes,
                right.stats.core_edges_count,
                right.stats.macro_count,
                right.stats.macro_series,
                right.stats.macro_parallel,
                right.stats.series_reductions,
                right.stats.parallel_reductions,
                right.stats.iterations,
                right.stats.fully_sp_reducible,
            )
        );
    }

    #[test]
    fn graph_borrowed_reconstruct_matches_legacy_edge_slice() {
        let endpoints = [
            (0, 1),
            (1, 2),
            (2, 3),
            (0, 4),
            (4, 3),
            (0, 3),
            (0, 3),
            (0, 3),
        ];
        let mut graph = Graph::with_capacity(5, endpoints.len());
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
        let contractible = [0u8, 1, 1, 0, 1];

        unsafe {
            let mut legacy_stats = CompressionStats::default();
            let mut borrowed_stats = CompressionStats::default();
            let mut legacy_timings = SpCompressTimings::default();
            let mut borrowed_timings = SpCompressTimings::default();
            let legacy = sp_compress_reconstruct_with_timings_ffi(
                5,
                edges.as_ptr(),
                edges.len() as u32,
                edges.len() as u32 - 1,
                contractible.as_ptr(),
                contractible.len() as u32,
                &mut legacy_stats,
                &mut legacy_timings,
            );
            let borrowed = sp_compress_reconstruct_graph_with_timings_ffi(
                &graph,
                contractible.as_ptr(),
                contractible.len() as u32,
                &mut borrowed_stats,
                &mut borrowed_timings,
            );
            assert!(!legacy.is_null());
            assert!(!borrowed.is_null());
            assert_eq!(
                crate::sp_compress::iso::canonical_form(&(*legacy).tree),
                crate::sp_compress::iso::canonical_form(&(*borrowed).tree),
            );
            assert_eq!((*legacy).self_loops, (*borrowed).self_loops);
            assert_eq!(
                (
                    legacy_stats.input_nodes,
                    legacy_stats.input_edges,
                    legacy_stats.core_nodes,
                    legacy_stats.core_edges_count,
                    legacy_stats.macro_count,
                    legacy_stats.macro_series,
                    legacy_stats.macro_parallel,
                    legacy_stats.series_reductions,
                    legacy_stats.parallel_reductions,
                    legacy_stats.iterations,
                    legacy_stats.fully_sp_reducible,
                ),
                (
                    borrowed_stats.input_nodes,
                    borrowed_stats.input_edges,
                    borrowed_stats.core_nodes,
                    borrowed_stats.core_edges_count,
                    borrowed_stats.macro_count,
                    borrowed_stats.macro_series,
                    borrowed_stats.macro_parallel,
                    borrowed_stats.series_reductions,
                    borrowed_stats.parallel_reductions,
                    borrowed_stats.iterations,
                    borrowed_stats.fully_sp_reducible,
                ),
            );
            crate::ffi::spqr_result_free(legacy);
            crate::ffi::spqr_result_free(borrowed);
        }
    }

    #[test]
    fn graph_identity_fast_finish_matches_stats_and_timed_routes() {
        let endpoints = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let mut graph = Graph::with_capacity(4, endpoints.len());
        graph.add_nodes_fast(4);
        let mut edges = Vec::with_capacity(endpoints.len());
        for (i, &(u, v)) in endpoints.iter().enumerate() {
            graph.add_edge(NodeId(u), NodeId(v));
            edges.push(InputEdge {
                u: NodeId(u),
                v: NodeId(v),
                original_edge_id: EdgeId(i as u32),
            });
        }
        let contractible = [0u8; 4];
        unsafe {
            let mut stats_only = CompressionStats::default();
            let mut timed_stats = CompressionStats::default();
            let mut timings = SpCompressTimings::default();
            let stats_result = sp_compress_reconstruct_graph_with_stats_ffi(
                &graph,
                contractible.as_ptr(),
                contractible.len() as u32,
                &mut stats_only,
            );
            let timed_result = sp_compress_reconstruct_graph_with_timings_ffi(
                &graph,
                contractible.as_ptr(),
                contractible.len() as u32,
                &mut timed_stats,
                &mut timings,
            );
            assert!(!stats_result.is_null());
            assert!(!timed_result.is_null());
            let expected = crate::build_spqr(&graph);
            let expected_form = crate::sp_compress::iso::canonical_form(&expected.tree);
            assert_eq!(
                crate::sp_compress::iso::canonical_form(&(*stats_result).tree),
                expected_form
            );
            assert_eq!(
                crate::sp_compress::iso::canonical_form(&(*timed_result).tree),
                expected_form
            );
            let stats_tuple = |s: &CompressionStats| {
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
            assert_eq!(stats_tuple(&stats_only), stats_tuple(&timed_stats));
            assert_eq!(stats_only.macro_count, 0);
            crate::ffi::spqr_result_free(stats_result);
            crate::ffi::spqr_result_free(timed_result);
        }
    }

    fn wide_original_edge_ids(tree: &crate::sp_compress::wide::SpTree) -> Vec<u64> {
        let mut ids = Vec::new();
        for edge in &tree.core_edges {
            tree.for_each_original_edge(edge.child, &mut |edge_id| ids.push(edge_id.0));
        }
        ids.sort_unstable();
        ids
    }

    unsafe fn assert_wide_columns_equal(
        left: *const SpCompressHandle,
        right: *const SpCompressHandle,
    ) {
        assert!(!left.is_null());
        assert!(!right.is_null());
        let (SpCompressHandle::WideWithSpqr(left), SpCompressHandle::WideWithSpqr(right)) =
            (&*left, &*right)
        else {
            panic!("expected wide core-SPQR handles");
        };
        assert_wide_macro_columns_equal(&left.macro_tree, &right.macro_tree);
        assert!(left.core_node_inv == right.core_node_inv);
        let (Some(left_core), Some(right_core)) = (&left.core_spqr, &right.core_spqr) else {
            panic!("expected a core SPQR tree");
        };
        assert!(left_core.tree == right_core.tree);
        assert!(left_core.self_loops == right_core.self_loops);
    }

    #[test]
    fn ffi_compress_basic() {
        let edges = [
            InputEdge {
                u: NodeId(0),
                v: NodeId(1),
                original_edge_id: EdgeId(0),
            },
            InputEdge {
                u: NodeId(1),
                v: NodeId(2),
                original_edge_id: EdgeId(1),
            },
            InputEdge {
                u: NodeId(2),
                v: NodeId(3),
                original_edge_id: EdgeId(2),
            },
        ];
        let contr = [0u8, 1, 1, 0];

        unsafe {
            let h = sp_compress_ffi(
                4,
                edges.as_ptr(),
                edges.len() as u32,
                edges.len() as u32 - 1,
                contr.as_ptr(),
                contr.len() as u32,
                0,
            );

            assert!(!h.is_null());

            let view = sp_compress_get_tree(h);
            assert_eq!(view.macros_len, 1);
            assert_eq!(view.core_edges_len, 1);
            assert_eq!(view.input_endpoints_len, 6);

            sp_compress_free(h);
        }
    }

    #[test]
    fn graph_borrowed_macro_direct_matches_slice_and_owns_result() {
        let endpoints = [(0, 1), (1, 2), (2, 3)];
        let mut graph = Graph::with_capacity(4, endpoints.len());
        graph.add_nodes_fast(4);
        let mut edges = Vec::new();
        for (i, &(u, v)) in endpoints.iter().enumerate() {
            graph.add_edge(NodeId(u), NodeId(v));
            edges.push(InputEdge {
                u: NodeId(u), v: NodeId(v), original_edge_id: EdgeId(i as u32),
            });
        }
        let contractible = [0u8, 1, 1, 0];
        unsafe {
            let graph_handle = sp_compress_graph_ffi(
                &graph, contractible.as_ptr(), contractible.len() as u32, 1);
            let slice_handle = sp_compress_ffi(
                4, edges.as_ptr(), edges.len() as u32, edges.len() as u32 - 1,
                contractible.as_ptr(), contractible.len() as u32, 1);
            assert_eq!(sp_compress_success(graph_handle), 1);
            assert_eq!(sp_compress_success(slice_handle), 1);
            let graph_view = sp_compress_get_tree(graph_handle);
            let slice_view = sp_compress_get_tree(slice_handle);
            assert_eq!(graph_view.macros_len, slice_view.macros_len);
            assert_eq!(graph_view.children_len, slice_view.children_len);
            assert_eq!(graph_view.core_edges_len, slice_view.core_edges_len);
            assert_eq!(graph_view.stats.input_nodes, slice_view.stats.input_nodes);
            assert_eq!(graph_view.stats.input_edges, slice_view.stats.input_edges);
            assert_eq!(graph_view.stats.macro_count, slice_view.stats.macro_count);
            assert_eq!(graph_view.stats.series_reductions,
                       slice_view.stats.series_reductions);
            assert_eq!(graph_view.stats.parallel_reductions,
                       slice_view.stats.parallel_reductions);
            assert_eq!(graph_view.stats.fully_sp_reducible, 1);
            sp_compress_free(graph_handle);
            sp_compress_free(slice_handle);
        }
    }

    fn residual_k4_with_subdivided_edge() -> (Graph, [u8; 5]) {
        // vertex 4 is folded into one series piece and the rest is a K4 core, so the core is reused
        let endpoints = [
            (0, 4), (4, 1),
            (0, 2), (0, 3),
            (1, 2), (1, 3),
            (2, 3),
        ];
        let mut graph = Graph::with_capacity(5, endpoints.len());
        graph.add_nodes_fast(5);
        for (u, v) in endpoints {
            graph.add_edge(NodeId(u), NodeId(v));
        }
        (graph, [0, 0, 0, 0, 1])
    }

    #[test]
    fn consumed_graph_handle_reconstructs_residual_exactly() {
        let (graph, contractible) = residual_k4_with_subdivided_edge();
        unsafe {
            let expected = sp_compress_reconstruct_graph_ffi(
                &graph, contractible.as_ptr(), contractible.len() as u32);
            assert!(!expected.is_null());

            let handle = sp_compress_graph_ffi(
                &graph, contractible.as_ptr(), contractible.len() as u32, 1);
            assert!(!handle.is_null());
            let view = sp_compress_get_tree(handle);
            assert_eq!(view.stats.fully_sp_reducible, 0);
            assert!(view.stats.macro_count > 0);
            assert!(view.stats.core_edges_count > 0);

            let reused = sp_compress_handle_reconstruct_graph_ffi(handle, &graph);
            assert!(!reused.is_null());
            assert_eq!(
                crate::sp_compress::iso::canonical_form(&(*expected).tree),
                crate::sp_compress::iso::canonical_form(&(*reused).tree));
            assert_eq!((*expected).self_loops, (*reused).self_loops);

            crate::ffi::spqr_result_free(expected);
            crate::ffi::spqr_result_free(reused);
            // the reconstruct call already freed `handle`, so don't free it again
        }
    }

    #[test]
    fn consumed_graph_handle_rejects_mismatched_graph_and_plain_handle() {
        let (graph, contractible) = residual_k4_with_subdivided_edge();
        let mut wrong_graph = Graph::with_capacity(1, 0);
        wrong_graph.add_nodes_fast(1);
        unsafe {
            let retained = sp_compress_graph_ffi(
                &graph, contractible.as_ptr(), contractible.len() as u32, 1);
            assert!(!retained.is_null());
            assert!(sp_compress_handle_reconstruct_graph_ffi(
                retained, &wrong_graph).is_null());

            let plain = sp_compress_graph_ffi(
                &graph, contractible.as_ptr(), contractible.len() as u32, 0);
            assert!(!plain.is_null());
            assert!(sp_compress_handle_reconstruct_graph_ffi(
                plain, &graph).is_null());
            // both handles were freed even though the rebuild failed. ASan or Miri would catch a leak
        }
    }

    #[test]
    fn consumed_graph_handle_preserves_zero_macro_special_case() {
        let endpoints = [
            (0, 1), (0, 2), (0, 3),
            (1, 2), (1, 3), (2, 3),
        ];
        let mut graph = Graph::with_capacity(4, endpoints.len());
        graph.add_nodes_fast(4);
        for (u, v) in endpoints {
            graph.add_edge(NodeId(u), NodeId(v));
        }
        let contractible = [0u8; 4];
        unsafe {
            let expected = Box::into_raw(Box::new(crate::build_spqr(&graph)));
            let handle = sp_compress_graph_ffi(
                &graph, contractible.as_ptr(), contractible.len() as u32, 1);
            assert!(!handle.is_null());
            assert_eq!(sp_compress_get_tree(handle).stats.macro_count, 0);
            let reused = sp_compress_handle_reconstruct_graph_ffi(handle, &graph);
            assert!(!reused.is_null());
            assert_eq!(
                crate::sp_compress::iso::canonical_form(&(*expected).tree),
                crate::sp_compress::iso::canonical_form(&(*reused).tree));
            assert_eq!((*expected).self_loops, (*reused).self_loops);
            crate::ffi::spqr_result_free(expected);
            crate::ffi::spqr_result_free(reused);
        }
    }

    #[test]
    fn consuming_wide_query_borrows_the_existing_core_inverse() {
        // renumbered ids, a rigid core and kept source loops
        for loops in [false, true] {
            let mut ends = vec![(0u32, 2u32), (2, 1), (0, 3), (0, 4),
                                (1, 3), (1, 4), (3, 4)];
            if loops { ends.extend([(0, 0), (3, 3)]); }
            let src: Vec<u32> = ends.iter().map(|e| e.0).collect();
            let dst: Vec<u32> = ends.iter().map(|e| e.1).collect();
            let contractible = [0u8, 0, 1, 0, 0];
            let tree = crate::sp_compress::direct_wide::try_compress_degree2_direct_indexed_u32(
                5, &src, &dst, &contractible).unwrap().tree;
            assert_eq!(tree.core_nodes.iter().map(|n| n.0).collect::<Vec<_>>(), [0, 1, 3, 4]);
            let (a, inverse) = build_core_spqr_wide_timed(&tree, None, true);
            let (b, borrowed) = build_core_spqr_wide_timed(&tree, None, false);
            assert_eq!(inverse, tree.core_nodes);
            assert!(borrowed.is_empty());
            let (a, mut b) = (a.unwrap(), b.unwrap());
            assert!(!a.tree.edge_to_tree_node.is_empty());
            assert!(b.tree.edge_to_tree_node.is_empty());
            // copy back the one column that was left out on purpose
            b.tree.edge_to_tree_node = a.tree.edge_to_tree_node.clone();
            assert!(a.tree == b.tree);
            assert_eq!(a.self_loops, b.self_loops);
            assert_eq!(tree.core_nodes.iter().map(|n| n.0).collect::<Vec<_>>(), [0, 1, 3, 4]);
        }
    }

    #[test]
    fn edge64_consuming_reconstruction_matches_borrowed_reference_columns() {
        let mut cases: Vec<(u64,Vec<(u64,u64)>)> = vec![
            (4,vec![(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]),
            (5,vec![(0,4),(4,1),(0,2),(0,3),(1,2),(1,3),(2,3)]),
            (5,vec![(0,4),(4,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,2)]),
        ];
        for rim in [3u64,4,7,16,31] {
            for subdivide_all in [false,true] {
                let mut nodes=rim+1;
                let mut edges=Vec::new();
                for v in 0..rim {
                    for (u,w) in [(0,v+1),(v+1,(v+1)%rim+1)] {
                        if subdivide_all || (u==0 && w==1) {
                            let mid=nodes;nodes+=1;
                            edges.push((u,mid));edges.push((mid,w));
                        } else {edges.push((u,w));}
                    }
                }
                cases.push((nodes,edges));
            }
        }
        for (nodes,edges) in cases {
            let src:Vec<_>=edges.iter().map(|e|e.0).collect();
            let dst:Vec<_>=edges.iter().map(|e|e.1).collect();
            let mut mask=vec![0u8;nodes as usize];
            for &(u,v) in &edges {mask[u as usize]+=1;mask[v as usize]+=1;}
            for d in &mut mask {*d=u8::from(*d==2);}
            unsafe {
                let build=||sp_compress_indexed_ffi_u64(nodes,src.as_ptr(),dst.as_ptr(),
                    src.len() as u64,mask.as_ptr(),mask.len() as u64,1);
                let handle=build();assert!(!handle.is_null());
                let SpCompressHandle::WideWithSpqr(mut reference)=*Box::from_raw(handle) else {
                    panic!("reference requires the 64-bit-edge owner");
                };
                reference.macro_tree.input_endpoints=src.iter().zip(&dst).map(|(&u,&v)|[u,v]).collect();
                let core=reference.core_spqr.as_ref().expect("residual rigid core");
                assert!(!core.tree.is_empty());
                let inverse=if reference.core_node_inv.is_empty() {
                    &reference.macro_tree.core_nodes
                } else {&reference.core_node_inv};
                let expected=crate::sp_compress::reconstruct_wide::reconstruct(
                    &core.tree,&reference.macro_tree,inverse);
                drop(reference);
                let found=sp_compress_handle_reconstruct_indexed_ffi_u64(
                    build(),src.as_ptr(),dst.as_ptr(),src.len() as u64);
                assert!(!found.is_null());
                assert!(expected==*crate::ffi::spqr_result_tree_u64(found),
                    "consuming tree columns differ for nodes={nodes},edges={edges:?}");
                crate::ffi::spqr_result_free_u64(found);
            }
        }
    }

    #[test]
    fn edge64_consumed_indexed_handle_preserves_every_source_edge() {
        let cases: &[(u64,&[(u64,u64)])]=&[
            (5,&[(0,4),(4,1),(0,2),(0,3),(1,2),(1,3),(2,3)]),
            (4,&[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]),
            (4,&[(0,1),(1,2),(2,3),(3,0)]),
            (3,&[(0,1),(0,1),(0,2),(2,1)]),
            (4,&[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,2)]),
        ];
        for &(nodes,edges) in cases {
            let src: Vec<_>=edges.iter().map(|e|e.0).collect();
            let dst: Vec<_>=edges.iter().map(|e|e.1).collect();
            let mut mask=vec![0u8;nodes as usize];
            for &(u,v) in edges {mask[u as usize]+=1;mask[v as usize]+=1;}
            for degree in &mut mask {*degree=u8::from(*degree==2);}
            unsafe {
                let h=sp_compress_indexed_ffi_u64(nodes,src.as_ptr(),dst.as_ptr(),edges.len() as u64,
                    mask.as_ptr(),mask.len() as u64,1);
                assert!(!h.is_null() && sp_compress_success(h)!=0);
                let result=sp_compress_handle_reconstruct_indexed_ffi_u64(h,src.as_ptr(),dst.as_ptr(),edges.len() as u64);
                assert!(!result.is_null(),"source {edges:?}");
                let tree=&*crate::ffi::spqr_result_tree_u64(result);
                let mut seen=vec![0;edges.len()];
                for n in 0..tree.len() {
                    let id=crate::wide::TreeNodeId(n as u64);
                    let mapping=tree.node_mapping_slice(id);
                    for e in tree.skeleton_edges_slice(id) {
                        if !e.real_edge.is_valid() {continue;}
                        let source=edges[e.real_edge.idx()];
                        let found=(mapping[e.src.idx()].0,mapping[e.dst.idx()].0);
                        assert!(found==source || found==(source.1,source.0));
                        seen[e.real_edge.idx()]+=1;
                    }
                }
                for (i,&(u,v)) in edges.iter().enumerate() {assert_eq!(seen[i],if u==v {0}else{1});}
                crate::ffi::spqr_result_free_u64(result);
            }
        }
    }

    #[test]
    fn edge64_attached_endpoints_develop_the_same_tree_and_loops() {
        let cases: &[(u64,&[(u64,u64)])]=&[
            (5,&[(0,4),(4,1),(0,2),(0,3),(1,2),(1,3),(2,3)]),
            (4,&[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]),
            (4,&[(0,1),(1,2),(2,3),(3,0)]),
            (3,&[(0,1),(0,1),(0,2),(2,1)]),
            (4,&[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,2)]),
            (4,&[(0,1),(1,1),(0,2),(0,3),(1,2),(1,3),(2,3),(3,3)]),
        ];
        for &(nodes,edges) in cases {
            let src: Vec<_>=edges.iter().map(|e|e.0).collect();
            let dst: Vec<_>=edges.iter().map(|e|e.1).collect();
            let mut mask=vec![0u8;nodes as usize];
            for &(u,v) in edges {mask[u as usize]+=1;mask[v as usize]+=1;}
            for degree in &mut mask {*degree=u8::from(*degree==2);}
            unsafe {
                let make=||sp_compress_indexed_ffi_u64(nodes,src.as_ptr(),dst.as_ptr(),edges.len() as u64,
                    mask.as_ptr(),mask.len() as u64,1);
                let one=sp_compress_handle_reconstruct_indexed_ffi_u64(make(),src.as_ptr(),dst.as_ptr(),edges.len() as u64);
                let h=make();
                assert!(sp_compress_handle_attach_endpoints_ffi_u64(h,src.as_ptr(),dst.as_ptr(),edges.len() as u64));
                // the caller's columns are no longer needed, so use copies and drop them
                let two=sp_compress_handle_reconstruct_attached_ffi_u64(h);
                assert_eq!(one.is_null(),two.is_null(),"{edges:?}");
                if !one.is_null() {
                    assert!(*crate::ffi::spqr_result_tree_u64(one)==*crate::ffi::spqr_result_tree_u64(two),"{edges:?}");
                    let (mut a,mut b)=(0u64,0u64);
                    let la=crate::ffi::spqr_result_self_loops_u64(one,&mut a);
                    let lb=crate::ffi::spqr_result_self_loops_u64(two,&mut b);
                    assert_eq!(std::slice::from_raw_parts(la,a as usize),std::slice::from_raw_parts(lb,b as usize));
                    crate::ffi::spqr_result_free_u64(one);crate::ffi::spqr_result_free_u64(two);
                }
            }
        }
        unsafe {
            let src=[0u64,0,0,1,1,2];let dst=[1u64,2,3,2,3,3];let mask=[0u8;4];
            let h=sp_compress_indexed_ffi_u64(4,src.as_ptr(),dst.as_ptr(),6,mask.as_ptr(),4,1);
            assert!(!sp_compress_handle_attach_endpoints_ffi_u64(h,src.as_ptr(),dst.as_ptr(),5));
            let wrong=[1u64,2,4,2,3,3];
            assert!(!sp_compress_handle_attach_endpoints_ffi_u64(h,src.as_ptr(),wrong.as_ptr(),6));
            assert!(!sp_compress_handle_attach_endpoints_ffi_u64(ptr::null_mut(),src.as_ptr(),dst.as_ptr(),6));
            // unattached endpoints are refused instead of building a wrong tree
            let fresh=sp_compress_indexed_ffi_u64(4,src.as_ptr(),dst.as_ptr(),6,mask.as_ptr(),4,1);
            let SpCompressHandle::WideWithSpqr(r)=&mut *fresh else {panic!("64-bit-edge owner")};
            r.macro_tree.input_endpoints.clear();
            assert!(sp_compress_handle_reconstruct_attached_ffi_u64(fresh).is_null());
            sp_compress_free(h);
        }
    }

    #[test]
    fn logical_plan_heap_bytes_counts_the_retained_owner() {
        use crate::sp_compress::types::InputEdge;
        let edges=[(0u32,1u32),(1,2),(0,2),(0,3),(1,3),(2,3)];
        let input: Vec<InputEdge>=edges.iter().enumerate().map(|(i,&(u,v))| InputEdge{
            u: crate::NodeId(u), v: crate::NodeId(v), original_edge_id: crate::EdgeId(i as u32)}).collect();
        let contractible=[0u8;4];
        unsafe {
            assert_eq!(sp_compress_logical_plan_heap_bytes(ptr::null()),0);
            let h=sp_compress_direct_input_edges_ffi(4,input.as_ptr(),6,5,contractible.as_ptr(),4,1);
            assert!(!h.is_null());
            let plan=sp_compress_handle_into_packed_wide_logical_plan_ffi(h);
            assert!(!plan.is_null());
            let bytes=sp_compress_logical_plan_heap_bytes(plan);
            // at least the SpCompressLogicalPlan struct, its boxed data and the 6 endpoints
            assert!(bytes >= (std::mem::size_of::<SpCompressLogicalPlan>() + 6*8) as u64, "{bytes}");
            sp_compress_logical_plan_free(plan);
        }
    }

    #[test]
    fn edge64_consumed_indexed_handle_rejects_wrong_binding() {
        let src=[0,0,0,1,1,2];let dst=[1,2,3,2,3,3];let mask=[0u8;4];
        unsafe {
            let make=||sp_compress_indexed_ffi_u64(4,src.as_ptr(),dst.as_ptr(),6,mask.as_ptr(),4,1);
            assert!(sp_compress_handle_reconstruct_indexed_ffi_u64(make(),src.as_ptr(),dst.as_ptr(),5).is_null());
            let wrong=[1,2,4,2,3,3];
            assert!(sp_compress_handle_reconstruct_indexed_ffi_u64(make(),src.as_ptr(),wrong.as_ptr(),6).is_null());
            assert!(sp_compress_handle_reconstruct_indexed_ffi_u64(make(),ptr::null(),dst.as_ptr(),6).is_null());
            assert!(sp_compress_handle_reconstruct_indexed_ffi_u64(ptr::null_mut(),src.as_ptr(),dst.as_ptr(),6).is_null());
            let plain=sp_compress_indexed_ffi_u64(4,src.as_ptr(),dst.as_ptr(),6,mask.as_ptr(),4,0);
            assert!(sp_compress_handle_reconstruct_indexed_ffi_u64(plain,src.as_ptr(),dst.as_ptr(),6).is_null());
        }
    }

    #[test]
    fn ffi64_downcasts_when_block_fits_u32() {
        let edges = [
            InputEdge64 {
                u: 0,
                v: 1,
                original_edge_id: 0,
            },
            InputEdge64 {
                u: 1,
                v: 2,
                original_edge_id: 1,
            },
            InputEdge64 {
                u: 2,
                v: 3,
                original_edge_id: 2,
            },
        ];
        let contr = [0u8, 1, 1, 0];

        unsafe {
            let h = sp_compress_ffi64(
                4,
                edges.as_ptr(),
                edges.len() as u64,
                contr.as_ptr(),
                contr.len() as u64,
                0,
            );

            assert!(!h.is_null());
            let view = sp_compress_get_tree(h);
            assert_eq!(view.macros_len, 1);
            assert_eq!(view.core_edges_len, 1);
            assert_eq!(view.input_endpoints_len, 6);
            sp_compress_free(h);
        }
    }

    #[test]
    fn ffi_u64_aliases_and_indexed_path_work() {
        let edges = [
            InputEdge64 {
                u: 0,
                v: 1,
                original_edge_id: 0,
            },
            InputEdge64 {
                u: 1,
                v: 2,
                original_edge_id: 1,
            },
        ];
        let src = [0u64, 1];
        let dst = [1u64, 2];
        let contr = [0u8, 1, 0];

        unsafe {
            let h = sp_compress_ffi_u64(
                3,
                edges.as_ptr(),
                edges.len() as u64,
                contr.as_ptr(),
                contr.len() as u64,
                0,
            );
            assert!(!h.is_null());
            sp_compress_free(h);

            let h = sp_compress_indexed_ffi_u64(
                3,
                src.as_ptr(),
                dst.as_ptr(),
                src.len() as u64,
                contr.as_ptr(),
                contr.len() as u64,
                0,
            );
            assert!(!h.is_null());
            sp_compress_free(h);
        }
    }

    #[test]
    fn indexed_u40_fast_path_matches_u64_columns() {
        let (src, dst) = k4(0);
        let (src_low, src_high) = split_u40(&src);
        let (dst_low, dst_high) = split_u40(&dst);
        let contractible = [0u8; 4];

        let u64_direct =
            try_compress_degree2_direct_indexed_u64(4, &src, &dst, &contractible).unwrap();
        let u40_direct = try_compress_degree2_direct_indexed_u40(
            4,
            &src_low,
            &dst_low,
            &src_high,
            &dst_high,
            &contractible,
        )
        .unwrap();
        assert_wide_macro_columns_equal(&u64_direct.tree, &u40_direct.tree);
        let u32_direct = try_compress_degree2_direct_indexed_u32(
            4, &src_low, &dst_low, &contractible).unwrap();
        assert_wide_macro_columns_equal(&u64_direct.tree, &u32_direct.tree);

        unsafe {
            let u64_handle = sp_compress_indexed_ffi_u64(
                4,
                src.as_ptr(),
                dst.as_ptr(),
                src.len() as u64,
                contractible.as_ptr(),
                contractible.len() as u64,
                1,
            );
            let u40_handle = sp_compress_indexed_ffi_u40(
                4,
                src_low.as_ptr(),
                dst_low.as_ptr(),
                src_high.as_ptr(),
                dst_high.as_ptr(),
                src_low.len() as u64,
                contractible.as_ptr(),
                contractible.len() as u64,
                1,
            );
            assert_wide_columns_equal(u64_handle, u40_handle);
            let u32_handle = sp_compress_indexed_ffi_u32(
                4, src_low.as_ptr(), dst_low.as_ptr(), src_low.len() as u64,
                contractible.as_ptr(), contractible.len() as u64, 1);
            assert_wide_columns_equal(u64_handle, u32_handle);
            sp_compress_free(u64_handle);
            sp_compress_free(u40_handle);
            sp_compress_free(u32_handle);
        }
    }

    #[test]
    fn indexed_u40_matches_u64_above_u32() {
        let base = u32::MAX as u64 + 100;
        let (src, dst) = k4(base);
        let (src_low, src_high) = split_u40(&src);
        let (dst_low, dst_high) = split_u40(&dst);
        let contractible = [0u8; 4];

        unsafe {
            let u64_handle = sp_compress_indexed_ffi_u64(
                base + 4,
                src.as_ptr(),
                dst.as_ptr(),
                src.len() as u64,
                contractible.as_ptr(),
                contractible.len() as u64,
                1,
            );
            let u40_handle = sp_compress_indexed_ffi_u40(
                base + 4,
                src_low.as_ptr(),
                dst_low.as_ptr(),
                src_high.as_ptr(),
                dst_high.as_ptr(),
                src_low.len() as u64,
                contractible.as_ptr(),
                contractible.len() as u64,
                1,
            );
            assert_wide_columns_equal(u64_handle, u40_handle);
            assert!((*u40_handle)
                .wide_tree()
                .unwrap()
                .core_nodes
                .iter()
                .any(|node| node.0 > u32::MAX as u64));
            sp_compress_free(u64_handle);
            sp_compress_free(u40_handle);
        }
    }

    #[test]
    fn indexed_u40_rejects_a_missing_column() {
        let low = [0u32];
        let high = [0u8];
        let contractible = [0u8; 2];
        unsafe {
            let handle = sp_compress_indexed_ffi_u40(
                2,
                low.as_ptr(),
                low.as_ptr(),
                ptr::null(),
                high.as_ptr(),
                1,
                contractible.as_ptr(),
                contractible.len() as u64,
                0,
            );
            assert!(handle.is_null());
        }
    }

    #[test]
    fn indexed_subset_u64_uses_an_identity_prefix() {
        let src = [0u64, 1, 2];
        let dst = [1u64, 2, 3];
        let contractible = [0u8, 1, 1, 0];
        let selection = SpCompressEdgeSelection {
            packed_u40_low_ptr: ptr::null(),
            packed_u40_high_ptr: ptr::null(),
            packed_u64_ptr: ptr::null(),
            identity_prefix_len: 3,
            total_len: 3,
            begin: 0,
            count: 3,
        };

        unsafe {
            let handle = sp_compress_indexed_subset_ffi_u64(
                4,
                src.as_ptr(),
                dst.as_ptr(),
                src.len() as u64,
                &selection,
                contractible.as_ptr(),
                contractible.len() as u64,
                0,
            );
            assert!(!handle.is_null());
            assert_eq!(sp_compress_success(handle), 1);
            assert_eq!(
                wide_original_edge_ids((*handle).wide_tree().unwrap()),
                vec![0, 1, 2]
            );
            sp_compress_free(handle);
        }
    }

    #[test]
    fn indexed_subset_u64_endpoints_accept_u40_ids_after_an_offset() {
        let src = [0u64, 0, 1, 0, 0, 2, 3];
        let dst = [0u64, 0, 2, 0, 1, 3, 3];
        let packed = [6u64, 4, 2, 5];
        let (packed_low, packed_high) = split_u40(&packed);
        let contractible = [0u8, 1, 1, 0];
        let selection = SpCompressEdgeSelection {
            packed_u40_low_ptr: packed_low.as_ptr(),
            packed_u40_high_ptr: packed_high.as_ptr(),
            packed_u64_ptr: ptr::null(),
            identity_prefix_len: 1,
            total_len: 5,
            begin: 2,
            count: 3,
        };

        unsafe {
            let handle = sp_compress_indexed_subset_ffi_u64(
                4,
                src.as_ptr(),
                dst.as_ptr(),
                src.len() as u64,
                &selection,
                contractible.as_ptr(),
                contractible.len() as u64,
                0,
            );
            assert!(!handle.is_null());
            assert_eq!(sp_compress_success(handle), 1);
            assert_eq!(
                wide_original_edge_ids((*handle).wide_tree().unwrap()),
                vec![2, 4, 5]
            );
            sp_compress_free(handle);
        }
    }

    #[test]
    fn indexed_subset_rejects_invalid_selection_bounds_and_endpoints() {
        let src = [0u64, 1];
        let dst = [1u64, 2];
        let contractible = [0u8, 1, 0];
        let out_of_bounds = [2u64];
        let packed_u40_low = [0u32];
        let packed_u40_high = [0u8];
        let packed_u64 = [0u64];
        let invalid_edge = SpCompressEdgeSelection {
            packed_u40_low_ptr: ptr::null(),
            packed_u40_high_ptr: ptr::null(),
            packed_u64_ptr: out_of_bounds.as_ptr(),
            identity_prefix_len: 0,
            total_len: 1,
            begin: 0,
            count: 1,
        };
        let invalid_window = SpCompressEdgeSelection {
            packed_u40_low_ptr: ptr::null(),
            packed_u40_high_ptr: ptr::null(),
            packed_u64_ptr: ptr::null(),
            identity_prefix_len: 0,
            total_len: 0,
            begin: 1,
            count: 0,
        };
        let bad_endpoint_src = [0u64, 1];
        let bad_endpoint_dst = [1u64, 3];
        let identity = SpCompressEdgeSelection {
            packed_u40_low_ptr: ptr::null(),
            packed_u40_high_ptr: ptr::null(),
            packed_u64_ptr: ptr::null(),
            identity_prefix_len: 2,
            total_len: 2,
            begin: 0,
            count: 2,
        };
        let ambiguous_encoding = SpCompressEdgeSelection {
            packed_u40_low_ptr: packed_u40_low.as_ptr(),
            packed_u40_high_ptr: packed_u40_high.as_ptr(),
            packed_u64_ptr: packed_u64.as_ptr(),
            identity_prefix_len: 0,
            total_len: 1,
            begin: 0,
            count: 1,
        };
        let incomplete_u40_encoding = SpCompressEdgeSelection {
            packed_u40_low_ptr: packed_u40_low.as_ptr(),
            packed_u40_high_ptr: ptr::null(),
            packed_u64_ptr: ptr::null(),
            identity_prefix_len: 0,
            total_len: 1,
            begin: 0,
            count: 1,
        };

        unsafe {
            for (src, dst, selection) in [
                (&src[..], &dst[..], &invalid_edge),
                (&src[..], &dst[..], &invalid_window),
                (&bad_endpoint_src[..], &bad_endpoint_dst[..], &identity),
                (&src[..], &dst[..], &ambiguous_encoding),
                (&src[..], &dst[..], &incomplete_u40_encoding),
            ] {
                let handle = sp_compress_indexed_subset_ffi_u64(
                    3,
                    src.as_ptr(),
                    dst.as_ptr(),
                    src.len() as u64,
                    selection,
                    contractible.as_ptr(),
                    contractible.len() as u64,
                    0,
                );
                assert!(!handle.is_null());
                assert_eq!(sp_compress_success(handle), 0);
                sp_compress_free(handle);
            }
        }
    }

    #[test]
    fn indexed_subset_u40_endpoints_accept_u64_ids_and_match_explicit_edges() {
        let src = [0u64, 0, 1, 0, 0, 2, 3];
        let dst = [0u64, 0, 2, 0, 1, 3, 3];
        let (src_low, src_high) = split_u40(&src);
        let (dst_low, dst_high) = split_u40(&dst);
        let packed = [6u64, 4, 2, 5];
        let contractible = [0u8, 1, 1, 0];
        let selection = SpCompressEdgeSelection {
            packed_u40_low_ptr: ptr::null(),
            packed_u40_high_ptr: ptr::null(),
            packed_u64_ptr: packed.as_ptr(),
            identity_prefix_len: 1,
            total_len: 5,
            begin: 2,
            count: 3,
        };
        let explicit = [
            InputEdge64 {
                u: src[4],
                v: dst[4],
                original_edge_id: 4,
            },
            InputEdge64 {
                u: src[2],
                v: dst[2],
                original_edge_id: 2,
            },
            InputEdge64 {
                u: src[5],
                v: dst[5],
                original_edge_id: 5,
            },
        ];

        unsafe {
            let selected = sp_compress_indexed_subset_ffi_u40(
                4,
                src_low.as_ptr(),
                dst_low.as_ptr(),
                src_high.as_ptr(),
                dst_high.as_ptr(),
                src.len() as u64,
                &selection,
                contractible.as_ptr(),
                contractible.len() as u64,
                0,
            );
            let contiguous = sp_compress_ffi_u64(
                4,
                explicit.as_ptr(),
                explicit.len() as u64,
                contractible.as_ptr(),
                contractible.len() as u64,
                0,
            );
            assert!(!selected.is_null());
            assert!(!contiguous.is_null());
            assert_eq!(sp_compress_success(selected), 1);
            assert_eq!(sp_compress_success(contiguous), 1);
            assert_wide_macro_columns_equal(
                (*selected).wide_tree().unwrap(),
                (*contiguous).wide_tree().unwrap(),
            );
            let u32_selected = sp_compress_indexed_subset_ffi_u32(
                4, src_low.as_ptr(), dst_low.as_ptr(), src.len() as u64, &selection,
                contractible.as_ptr(), contractible.len() as u64, 0);
            assert!(!u32_selected.is_null());
            assert_eq!(sp_compress_success(u32_selected), 1);
            assert_wide_macro_columns_equal(
                (*u32_selected).wide_tree().unwrap(),
                (*contiguous).wide_tree().unwrap(),
            );
            sp_compress_free(selected);
            sp_compress_free(contiguous);
            sp_compress_free(u32_selected);
        }
    }

    #[test]
    fn ffi64_compresses_values_requiring_true_u64_backend() {
        let base = u32::MAX as u64 + 10;
        let edges = [
            InputEdge64 {
                u: base,
                v: base + 1,
                original_edge_id: 0,
            },
            InputEdge64 {
                u: base + 1,
                v: base + 2,
                original_edge_id: 1,
            },
        ];
        let contr_dense_over_touched_nodes = [0u8, 1, 0];

        unsafe {
            let h = sp_compress_ffi64(
                base + 3,
                edges.as_ptr(),
                edges.len() as u64,
                contr_dense_over_touched_nodes.as_ptr(),
                contr_dense_over_touched_nodes.len() as u64,
                0,
            );
            assert!(!h.is_null());
            assert_eq!(sp_compress_success(h), 1);

            let old_view = sp_compress_get_tree(h);
            assert_eq!(old_view.core_edges_len, 0);

            let view = sp_compress_get_tree_u64(h);
            assert_eq!(view.macros_len, 1);
            assert_eq!(view.core_edges_len, 1);
            assert_eq!(view.input_endpoints_len, 4);
            let core = *view.core_edges_ptr;
            assert_eq!(core.u, base);
            assert_eq!(core.v, base + 2);

            sp_compress_free(h);
        }
    }

    #[test]
    fn ffi64_builds_wide_core_spqr() {
        let base = u32::MAX as u64 + 100;
        let edges = [
            InputEdge64 {
                u: base,
                v: base + 1,
                original_edge_id: 0,
            },
            InputEdge64 {
                u: base,
                v: base + 2,
                original_edge_id: 1,
            },
            InputEdge64 {
                u: base,
                v: base + 3,
                original_edge_id: 2,
            },
            InputEdge64 {
                u: base + 1,
                v: base + 2,
                original_edge_id: 3,
            },
            InputEdge64 {
                u: base + 1,
                v: base + 3,
                original_edge_id: 4,
            },
            InputEdge64 {
                u: base + 2,
                v: base + 3,
                original_edge_id: 5,
            },
        ];
        let contr_dense_over_touched_nodes = [0u8, 0, 0, 0];

        unsafe {
            let h = sp_compress_ffi64(
                base + 4,
                edges.as_ptr(),
                edges.len() as u64,
                contr_dense_over_touched_nodes.as_ptr(),
                contr_dense_over_touched_nodes.len() as u64,
                1,
            );
            assert!(!h.is_null());
            assert_eq!(sp_compress_success(h), 1);

            let view = sp_compress_get_tree_u64(h);
            assert_eq!(view.core_edges_len, 6);
            assert_eq!(view.core_nodes_len, 4);
            assert!(!view.core_nodes_ptr.is_null());
            assert_eq!(*view.core_nodes_ptr, base);

            let tree = sp_compress_get_core_spqr_u64(h);
            assert!(!tree.is_null());
            assert!(crate::ffi::spqr_tree_len_u64(tree) > 0);

            let mut inv_len = 0u64;
            let inv = sp_compress_core_node_inv_u64(h, &mut inv_len);
            assert_eq!(inv_len, 4);
            assert!(!inv.is_null());
            assert_eq!(*inv, base);

            sp_compress_free(h);
        }
    }

    #[test]
    fn ffi_with_spqr_k4() {
        let edges = [
            InputEdge {
                u: NodeId(0),
                v: NodeId(1),
                original_edge_id: EdgeId(0),
            },
            InputEdge {
                u: NodeId(0),
                v: NodeId(2),
                original_edge_id: EdgeId(1),
            },
            InputEdge {
                u: NodeId(0),
                v: NodeId(3),
                original_edge_id: EdgeId(2),
            },
            InputEdge {
                u: NodeId(1),
                v: NodeId(2),
                original_edge_id: EdgeId(3),
            },
            InputEdge {
                u: NodeId(1),
                v: NodeId(3),
                original_edge_id: EdgeId(4),
            },
            InputEdge {
                u: NodeId(2),
                v: NodeId(3),
                original_edge_id: EdgeId(5),
            },
        ];
        let contr = [1u8, 1, 1, 1];

        unsafe {
            let h = sp_compress_ffi(
                4,
                edges.as_ptr(),
                edges.len() as u32,
                edges.len() as u32 - 1,
                contr.as_ptr(),
                contr.len() as u32,
                1,
            );

            assert!(!h.is_null());

            let spqr = sp_compress_get_core_spqr(h);
            assert!(!spqr.is_null());

            let mut len: u32 = 0;
            let inv = sp_compress_core_node_inv(h, &mut len as *mut u32);

            assert!(len > 0);
            assert!(!inv.is_null());

            sp_compress_free(h);
        }
    }

    #[test]
    fn logical_readers_match_legacy_and_keep_independent_views() {
        let mut cases = vec![
            (5u32, vec![(0u32, 2u32), (2, 1), (0, 3), (3, 1), (0, 4), (4, 1)], vec![0, 0, 1, 1, 1]),
            (3u32, vec![(0u32, 1u32), (1, 2), (2, 0)], vec![1u8; 3]),
            (
                4u32,
                vec![(0u32, 1u32), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
                vec![0u8; 4],
            ),
            (
                6u32,
                vec![
                    (0u32, 1u32), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
                    (0, 4), (0, 5), (1, 4), (1, 5), (4, 5),
                ],
                vec![0u8; 6],
            ),
        ];
        // Random connected cycles with chords give S, P and R nodes and parallel edges, for 32 and 64 bit ids
        let mut seed = 0x7819531u64;
        for trial in 0..64u32 {
            let n = 4 + trial % 24;
            let mut edges: Vec<_> = (0..n).map(|v| (v, (v + 1) % n)).collect();
            for _ in 0..(trial % (n + 1)) {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let a = ((seed >> 32) as u32) % n;
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let b = ((seed >> 32) as u32) % n;
                if a != b { edges.push((a,b)); }
            }
            let mut degrees = vec![0u32; n as usize];
            for &(a,b) in &edges { degrees[a as usize] += 1; degrees[b as usize] += 1; }
            let contractible = degrees.into_iter().map(|d| u8::from(d == 2)).collect();
            cases.push((n, edges, contractible));
        }
        unsafe {
            assert!(!sp_compress_logical_plan_prepare_readers_ffi(ptr::null_mut()));
            sp_compress_logical_reader_free_ffi(ptr::null_mut());
            let mut count = 123;
            assert!(sp_compress_logical_plan_parent_edges_ffi(ptr::null(), false, &mut count).is_null());
            assert_eq!(count, 0);
            let mut recipe = [123u32; 7];
            assert!(!sp_compress_logical_leaf_triangle_ffi(ptr::null(), 0, recipe.as_mut_ptr()));
            assert_eq!(recipe, [123; 7]);
            assert!(!sp_compress_logical_parallel_poles_ffi(ptr::null(), 0, recipe.as_mut_ptr()));
            assert_eq!(recipe, [123; 7]);
            let mut parallel = [123u32; 8];
            assert_eq!(sp_compress_logical_parallel_three_ffi(ptr::null(),0,parallel.as_mut_ptr()),0);
            assert_eq!(parallel,[123;8]);
        }
        for (n_nodes, endpoints, contractible) in cases {
            let edges: Vec<InputEdge> = endpoints.into_iter().enumerate()
                .map(|(edge, (u, v))| InputEdge {
                    u: NodeId(u), v: NodeId(v), original_edge_id: EdgeId(edge as u32),
                }).collect();
            // test both id widths without copying the SP compression data into a reader
            for backing in [0u32, 1, 2] {
                let compact = backing == 1;
                unsafe {
                    let plan = if compact {
                        sp_compress_compact_logical_plan_ffi(
                            n_nodes, edges.as_ptr(), edges.len() as u32,
                            edges.len() as u32 - 1, contractible.as_ptr(),
                            contractible.len() as u32,
                        )
                    } else {
                        let compressed = sp_compress_ffi(
                            n_nodes, edges.as_ptr(), edges.len() as u32,
                            edges.len() as u32 - 1, contractible.as_ptr(),
                            contractible.len() as u32, 1,
                        );
                        assert!(!compressed.is_null());
                        if backing == 2 {
                            sp_compress_handle_into_packed_wide_logical_plan_ffi(compressed)
                        } else { sp_compress_handle_into_logical_plan_ffi(compressed) }
                    };
                    assert!(!plan.is_null(), "logical fixture n={n_nodes}, compact={compact}, edges={edges:?}");
                    let mut native = std::mem::MaybeUninit::<SpCompressNativeMacroView>::uninit();
                    assert!(!sp_compress_logical_plan_native_macro_view_ffi(ptr::null(), native.as_mut_ptr()));
                    assert!(!sp_compress_logical_plan_native_macro_view_ffi(plan, ptr::null_mut()));
                    assert!(sp_compress_logical_plan_native_macro_view_ffi(plan, native.as_mut_ptr()));
                    let native = native.assume_init();
                    assert_eq!(native.packed, backing);
                    let mut native_owners = vec![u32::MAX; native.tree.macros_len as usize];
                    assert!(!sp_compress_logical_macro_p_owners_ffi(ptr::null(), native_owners.as_mut_ptr(), native_owners.len() as u32));
                    assert!(sp_compress_logical_macro_p_owners_ffi(plan, native_owners.as_mut_ptr(), native_owners.len() as u32));
                    assert_eq!(native.tree.stats.input_nodes, n_nodes);
                    assert_eq!(native.tree.input_endpoints_len, 2 * edges.len() as u64);
                    for (i, e) in edges.iter().enumerate() {
                        assert_eq!(*native.tree.input_endpoints_ptr.add(2*i), e.u.0);
                        assert_eq!(*native.tree.input_endpoints_ptr.add(2*i+1), e.v.0);
                    }
                    for i in 0..native.tree.macros_len as usize {
                        let (kind, left, right, begin, len) = if native.packed != 0 {
                            let m = &*native.packed_macros.add(i);
                            (m.kind, m.left, m.right, u64::from(m.children_offset), u64::from(m.children_count))
                        } else {
                            let m = &*native.tree.macros_ptr.add(i);
                            (m.kind, m.left, m.right, m.children_offset, m.children_count)
                        };
                        assert!(kind == 1 || kind == 2);
                        assert!(left < n_nodes && right < n_nodes);
                        assert!(begin + len <= native.tree.children_len);
                    }
                    let first = sp_compress_logical_reader_create_ffi();
                    let second = sp_compress_logical_reader_create_ffi();
                    assert!(!first.is_null() && !second.is_null());
                    let unprepared = sp_compress_logical_reader_materialize_skeleton_ffi(
                        plan, first, 0,
                    );
                    assert_eq!(unprepared.node_count, 0);
                    assert!(unprepared.mapping_ptr.is_null());
                    assert!(unprepared.edges_ptr.is_null());
                    let mut count = 123;
                    assert!(sp_compress_logical_plan_parent_edges_ffi(plan, false, &mut count).is_null());
                    assert_eq!(count, 0);
                    let mut recipe = [123u32; 7];
                    assert!(!sp_compress_logical_leaf_triangle_ffi(plan, 0, recipe.as_mut_ptr()));
                    assert_eq!(recipe, [123; 7]);
                    assert!(sp_compress_logical_plan_prepare_readers_ffi(plan));
                    assert!(sp_compress_logical_plan_prepare_readers_ffi(plan));
                    let node_count = sp_compress_logical_plan_get_view(plan).node_count;
                    assert!(node_count > 0);
                    for (id, &owner) in native_owners.iter().enumerate() {
                        if owner == u32::MAX { continue; }
                        assert!(owner < node_count);
                        let mut poles = [u32::MAX; 2];
                        assert!(sp_compress_logical_parallel_poles_ffi(plan, owner, poles.as_mut_ptr()));
                        let mut expected = if native.packed != 0 {
                            let m = &*native.packed_macros.add(id); [m.left, m.right]
                        } else {
                            let m = &*native.tree.macros_ptr.add(id); [m.left, m.right]
                        };
                        poles.sort_unstable(); expected.sort_unstable();
                        assert_eq!(poles, expected, "native macro P owner id={id} compact={compact}");
                    }
                    for reciprocal in [false, true] {
                        let values = sp_compress_logical_plan_parent_edges_ffi(plan, reciprocal, &mut count);
                        assert!(!values.is_null());
                        assert_eq!(count, node_count);
                        let metadata = sp_compress_logical_plan_get_view(plan);
                        let parents = slice::from_raw_parts(metadata.node_parents_ptr, node_count as usize);
                        for node in 0..node_count {
                            let edge = *values.add(node as usize);
                            if node == metadata.root { assert_eq!(edge, u32::MAX); continue; }
                            let target = if reciprocal { parents[node as usize] } else { node };
                            let sk = sp_compress_logical_reader_materialize_skeleton_ffi(plan, first, target);
                            assert!(edge < sk.edges_len);
                            let entry = *sk.edges_ptr.add(edge as usize);
                            assert_eq!(entry.neighbor_tree_node, if reciprocal { node } else { parents[node as usize] });
                        }
                    }

                    // build the expected result before any shared borrow
                    let expected: Vec<_> = (0..node_count).map(|node| {
                        let view = sp_compress_logical_plan_materialize_skeleton_ffi(plan, node);
                        assert!(view.node_count > 0 && view.edges_len > 0);
                        (
                            slice::from_raw_parts(view.mapping_ptr, view.mapping_len as usize).to_vec(),
                            slice::from_raw_parts(view.edges_ptr, view.edges_len as usize).to_vec(),
                        )
                    }).collect();
                    let mut membership_len = 0;
                    let membership_ptr = sp_compress_logical_real_edge_s_memberships_ffi(plan, &mut membership_len);
                    assert_eq!(membership_len as usize, edges.len());
                    assert!(!membership_ptr.is_null());
                    let membership = slice::from_raw_parts(membership_ptr, membership_len as usize);
                    let metadata = sp_compress_logical_plan_get_view(plan);
                    let types = slice::from_raw_parts(metadata.node_types_ptr, node_count as usize);
                    for (i, edge) in edges.iter().enumerate() {
                        let brute = expected.iter().enumerate().any(|(owner, (mapping, _))|
                            types[owner] == 0 && mapping.contains(&edge.u.0) && mapping.contains(&edge.v.0));
                        assert_eq!(membership[i], u8::from(brute), "real edge {i}, n={n_nodes}, compact={compact}");
                    }
                    let mut direct_parallel = 0;
                    for node in 0..node_count {
                        let mut recipe = [123u32; 8];
                        let parent = sp_compress_logical_parallel_three_ffi(plan,node,recipe.as_mut_ptr());
                        if parent == 0 { assert_eq!(recipe,[123;8]); continue; }
                        direct_parallel += 1;
                        let (mapping, edges) = &expected[node as usize];
                        assert_eq!(&recipe[..2],mapping.as_slice());
                        assert_eq!(edges.len(),3);
                        for (i,e) in edges.iter().enumerate() {
                            assert_eq!((e.source,e.target),(0,1));
                            assert_eq!(recipe[2+2*i],e.neighbor_tree_node);
                            assert_eq!(recipe[3+2*i],if e.neighbor_tree_node == u32::MAX {
                                e.real_edge
                            } else { e.neighbor_edge_index });
                        }
                        let parents = slice::from_raw_parts(metadata.node_parents_ptr,node_count as usize);
                        let want = edges.iter().position(|e| e.neighbor_tree_node != u32::MAX &&
                            e.neighbor_tree_node == parents[node as usize]).map_or(4, |i| i as u8+1);
                        assert_eq!(parent,want);
                    }
                    let mut direct_triangles = 0u32;
                    for node in 0..node_count {
                        let mut recipe = [123u32; 7];
                        if !sp_compress_logical_leaf_triangle_ffi(plan, node, recipe.as_mut_ptr()) {
                            assert_eq!(recipe, [123; 7]);
                            continue;
                        }
                        direct_triangles += 1;
                        let (mapping, edges) = &expected[node as usize];
                        assert_eq!(mapping.len(), 3);
                        assert_eq!(edges.len(), 3);
                        for (i, (a,b)) in [(0usize,1usize),(1,2),(0,2)].into_iter().enumerate() {
                            let e = edges[i];
                            let mut want = [recipe[a], recipe[b]];
                            want.sort_unstable();
                            assert_eq!([mapping[e.source as usize],mapping[e.target as usize]], want);
                            if i < 2 { assert_eq!(e.real_edge, recipe[3+i]); }
                            else {
                                assert_eq!(e.real_edge, u32::MAX);
                                assert_eq!(e.neighbor_tree_node, recipe[5]);
                                assert_eq!(e.neighbor_edge_index, recipe[6]);
                            }
                        }
                    }
                    if n_nodes == 5 && edges.len() == 6 && edges[0].v.0 == 2 {
                        assert!(direct_triangles >= 2);
                        assert!(direct_parallel >= 1, "three-branch theta must exercise direct P");
                    }
                    for node in 0..node_count {
                        let view = sp_compress_logical_reader_materialize_skeleton_ffi(plan, first, node);
                        assert_eq!(slice::from_raw_parts(view.mapping_ptr, view.mapping_len as usize),
                                   expected[node as usize].0.as_slice());
                        assert_eq!(slice::from_raw_parts(view.edges_ptr, view.edges_len as usize),
                                   expected[node as usize].1.as_slice());
                        // Test builds compare each cycle edge and twin with the general skeleton reader
                        let cycle = sp_compress_logical_reader_series_cycle_ffi(plan, first, node);
                        if cycle.node_count != 0 {
                            assert_eq!(cycle.edges_len,cycle.node_count);
                            assert_eq!(cycle.node_count as usize,expected[node as usize].0.len());
                        }
                    }
                    let held = sp_compress_logical_reader_materialize_skeleton_ffi(plan, first, 0);
                    for node in (0..node_count).rev().cycle().take(node_count as usize * 3) {
                        let view = sp_compress_logical_reader_materialize_skeleton_ffi(plan, second, node);
                        assert_eq!(slice::from_raw_parts(view.edges_ptr, view.edges_len as usize),
                                   expected[node as usize].1.as_slice());
                    }
                    sp_compress_logical_reader_free_ffi(second);
                    assert_eq!(slice::from_raw_parts(held.mapping_ptr, held.mapping_len as usize),
                               expected[0].0.as_slice());
                    assert_eq!(slice::from_raw_parts(held.edges_ptr, held.edges_len as usize),
                               expected[0].1.as_slice());

                    for (candidate_plan, candidate_reader, node) in [
                        (ptr::null(), first, 0),
                        (plan as *const SpCompressLogicalPlan, ptr::null_mut(), 0),
                        (plan as *const SpCompressLogicalPlan, first, node_count),
                        (plan as *const SpCompressLogicalPlan, first, u32::MAX),
                    ] {
                        let invalid = sp_compress_logical_reader_materialize_skeleton_ffi(
                            candidate_plan, candidate_reader, node,
                        );
                        assert_eq!(invalid.node_count, 0);
                        assert_eq!(invalid.mapping_len, 0);
                        assert_eq!(invalid.edges_len, 0);
                        assert!(invalid.mapping_ptr.is_null() && invalid.edges_ptr.is_null());
                    }
                    assert!((*first).scratch.mapping().is_empty());
                    assert!((*first).scratch.edges().is_empty());
                    sp_compress_logical_reader_free_ffi(first);

                    // a shared reference shows the plan is Sync, and each thread makes and frees its own reader
                    let shared: &SpCompressLogicalPlan = &*plan;
                    std::thread::scope(|scope| {
                        for _ in 0..4 {
                            let expected = &expected;
                            scope.spawn(move || {
                                let reader = sp_compress_logical_reader_create_ffi();
                                assert!(!reader.is_null());
                                for node in (0..node_count).cycle().take(node_count as usize * 4) {
                                    let view = sp_compress_logical_reader_materialize_skeleton_ffi(
                                        shared, reader, node,
                                    );
                                    assert_eq!(slice::from_raw_parts(view.mapping_ptr, view.mapping_len as usize),
                                               expected[node as usize].0.as_slice());
                                    assert_eq!(slice::from_raw_parts(view.edges_ptr, view.edges_len as usize),
                                               expected[node as usize].1.as_slice());
                                }
                                sp_compress_logical_reader_free_ffi(reader);
                            });
                        }
                    });
                    sp_compress_logical_plan_free(plan);
                }
            }
        }
    }

    #[test]
    fn compact_logical_plan_covers_cycle_rigid_core_and_exact_twins() {
        let mut cases = vec![
            (3u32, vec![(0u32, 1u32), (1, 2), (2, 0)], vec![1u8; 3], false),
            (
                4u32,
                vec![(0u32, 1u32), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
                vec![0u8; 4],
                false,
            ),
            // two K4s share the pair {0,1}, so the tree must have real virtual edges between parent and child
            (
                6u32,
                vec![
                    (0u32, 1u32), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
                    (0, 4), (0, 5), (1, 4), (1, 5), (4, 5),
                ],
                vec![0u8; 6],
                true,
            ),
        ];

        // a big wheel with split spokes tests the R core and the S/core twins together
        let rim = 6000u32;
        let mut large_edges = Vec::new();
        let mut next_node = rim + 1;
        for node in 1..=rim {
            large_edges.push((node, if node == rim { 1 } else { node + 1 }));
            if node % 31 == 0 {
                large_edges.extend([(0, next_node), (next_node, node)]);
                next_node += 1;
            } else {
                large_edges.push((0, node));
            }
        }
        let mut contractible = vec![0u8; next_node as usize];
        contractible[(rim + 1) as usize..].fill(1);
        cases.push((next_node, large_edges, contractible, true));

        for (n_nodes, endpoints, contractible, expect_virtual) in cases {
            let edges: Vec<InputEdge> = endpoints
                .into_iter()
                .enumerate()
                .map(|(edge, (u, v))| InputEdge {
                    u: NodeId(u), v: NodeId(v), original_edge_id: EdgeId(edge as u32),
                })
                .collect();
            unsafe {
                let plan = sp_compress_compact_logical_plan_ffi(
                    n_nodes, edges.as_ptr(), edges.len() as u32,
                    edges.len() as u32 - 1, contractible.as_ptr(),
                    contractible.len() as u32,
                );
                assert!(!plan.is_null());
                let view = sp_compress_logical_plan_get_view(plan);
                assert!(view.node_count > 0);

                let mut mappings = Vec::with_capacity(view.node_count as usize);
                let mut skeletons = Vec::with_capacity(view.node_count as usize);
                for node in 0..view.node_count {
                    let skeleton =
                        sp_compress_logical_plan_materialize_skeleton_ffi(plan, node);
                    assert!(skeleton.node_count > 0);
                    assert!(skeleton.edges_len > 0);
                    mappings.push(slice::from_raw_parts(
                        skeleton.mapping_ptr, skeleton.mapping_len as usize).to_vec());
                    skeletons.push(slice::from_raw_parts(
                        skeleton.edges_ptr, skeleton.edges_len as usize).to_vec());
                }

                let mut virtual_incidences = 0usize;
                let mut seen_real = vec![false; edges.len()];
                for (node, skeleton) in skeletons.iter().enumerate() {
                    for (edge_index, edge) in skeleton.iter().enumerate() {
                        if edge.neighbor_tree_node == crate::INVALID {
                            assert_eq!(edge.neighbor_edge_index, crate::INVALID);
                            let real = edge.real_edge as usize;
                            assert!(!seen_real[real]);
                            seen_real[real] = true;
                            let mut actual = [mappings[node][edge.source as usize],
                                              mappings[node][edge.target as usize]];
                            let mut expected = [edges[real].u.0, edges[real].v.0];
                            actual.sort_unstable();
                            expected.sort_unstable();
                            assert_eq!(actual, expected);
                            continue;
                        }
                        virtual_incidences += 1;
                        let neighbor = edge.neighbor_tree_node as usize;
                        let neighbor_edge = edge.neighbor_edge_index as usize;
                        let twin = skeletons.get(neighbor)
                            .and_then(|values| values.get(neighbor_edge))
                            .expect("compact virtual twin index outside neighbor skeleton");
                        assert_eq!(twin.neighbor_tree_node, node as u32);
                        assert_eq!(twin.neighbor_edge_index, edge_index as u32);

                        let mut endpoints = [mappings[node][edge.source as usize],
                                             mappings[node][edge.target as usize]];
                        let mut twin_endpoints = [mappings[neighbor][twin.source as usize],
                                                  mappings[neighbor][twin.target as usize]];
                        endpoints.sort_unstable();
                        twin_endpoints.sort_unstable();
                        assert_eq!(endpoints, twin_endpoints);
                    }
                }
                assert_eq!(virtual_incidences,
                           2usize * (view.node_count as usize - 1));
                assert!(seen_real.iter().all(|&seen| seen));
                if expect_virtual {
                    assert!(view.node_count > 1);
                    assert!(virtual_incidences > 0);
                }
                sp_compress_logical_plan_free(plan);
            }
        }
    }
}
