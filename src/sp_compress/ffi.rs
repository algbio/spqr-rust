#![allow(clippy::missing_safety_doc)]

use crate::sp_compress::direct::{
    try_compress_degree2_direct_graph, try_compress_degree2_direct_indexed,
};
use crate::sp_compress::direct_wide::{
    decode_u40_endpoint, edge_selection_u40, edge_selection_u64,
    try_compress_degree2_direct_indexed_subset_u40, try_compress_degree2_direct_indexed_subset_u64,
    try_compress_degree2_direct_indexed_u40, try_compress_degree2_direct_indexed_u64,
    EdgeSelection,
};
use crate::sp_compress::integration::{
    build_core_spqr_parts_fast, build_core_spqr_parts_fast32,
    core_edges_have_no_non_loop_parallel, CompressAndSpqrResult, CoreNodeMapper,
};
use crate::sp_compress::logical_plan::{
    LogicalPlan, LogicalSkeletonEdge,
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

fn wide_edges_from_arrays(
    src: &[u64],
    dst: &[u64],
) -> Option<Vec<crate::sp_compress::wide::InputEdge>> {
    if src.len() != dst.len() {
        return None;
    }
    parallel_wide_edge_map(src.len(), |i| {
        if (i as u64) >= crate::sp_compress::wide::TAG_BIT {
            return None;
        }
        Some(crate::sp_compress::wide::InputEdge {
            u: crate::wide::NodeId(src[i]),
            v: crate::wide::NodeId(dst[i]),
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
}

pub struct SpCompressLogicalPlan {
    plan: LogicalPlan,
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
) -> CompressAndWideSpqrResult {
    CompressAndWideSpqrResult {
        macro_tree,
        core_spqr,
        core_node_inv,
    }
}

pub struct CompressAndWideSpqrResult {
    pub macro_tree: crate::sp_compress::wide::SpTree,
    pub core_spqr: Option<crate::wide::SpqrResult>,
    pub core_node_inv: Vec<crate::wide::NodeId>,
}

#[inline]
fn core_edges_have_no_non_loop_parallel_wide(
    macro_tree: &crate::sp_compress::wide::SpTree,
) -> bool {
    let mut prev: Option<(u64, u64)> = None;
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

fn build_core_spqr_wide_timed(
    macro_tree: &crate::sp_compress::wide::SpTree,
    timings: Option<&mut SpCompressTimings>,
) -> (Option<crate::wide::SpqrResult>, Vec<crate::wide::NodeId>) {
    if macro_tree.stats.fully_sp_reducible != 0 || macro_tree.core_edges.is_empty() {
        return (None, Vec::new());
    }

    let mut timings = timings;
    let t_graph = Instant::now();
    let inv = macro_tree.core_nodes.clone();
    let mut remap = std::collections::HashMap::with_capacity(inv.len().saturating_mul(2));
    for (idx, node) in inv.iter().enumerate() {
        remap.insert(node.0, idx as u64);
    }

    let mut graph = crate::wide::Graph::with_capacity(inv.len(), macro_tree.core_edges.len());
    graph.add_nodes_fast(inv.len());
    let mut has_self_loop = false;
    for ce in &macro_tree.core_edges {
        let Some(&u_remap) = remap.get(&ce.u) else {
            return (None, inv);
        };
        let Some(&v_remap) = remap.get(&ce.v) else {
            return (None, inv);
        };
        has_self_loop |= u_remap == v_remap;
        graph.add_edge(crate::wide::NodeId(u_remap), crate::wide::NodeId(v_remap));
    }
    if let Some(t) = timings.as_mut() {
        t.t_core_graph_build_us = t_graph.elapsed().as_micros() as u64;
    }

    let t_spqr = Instant::now();
    let no_non_loop_parallel = core_edges_have_no_non_loop_parallel_wide(macro_tree);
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

    (Some(spqr), inv)
}

fn box_wide_tree(
    macro_tree: crate::sp_compress::wide::SpTree,
    success: bool,
    build_core_spqr: u8,
    mut timings: Option<&mut SpCompressTimings>,
) -> *mut SpCompressHandle {
    let handle = if build_core_spqr != 0 {
        if success {
            let t0 = Instant::now();
            let (core_spqr, core_node_inv) =
                build_core_spqr_wide_timed(&macro_tree, timings.as_deref_mut());
            if let Some(t) = timings.as_mut() {
                t.t_build_spqr_core_us = t0.elapsed().as_micros() as u64;
            }
            SpCompressHandle::WideWithSpqr(Box::new(make_wide_spqr_result(
                macro_tree,
                core_spqr,
                core_node_inv,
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
    box_wide_tree(cr.tree, cr.success, build_core_spqr, timings)
}

fn make_wide_indexed_handle(
    n_nodes: u64,
    src_slice: &[u64],
    dst_slice: &[u64],
    contr_slice: &[u8],
    build_core_spqr: u8,
) -> *mut SpCompressHandle {
    let Some(wide_edges) = wide_edges_from_arrays(src_slice, dst_slice) else {
        return ptr::null_mut();
    };
    let cr =
        crate::sp_compress::wide::compress_borrowed_remapped(n_nodes, &wide_edges, contr_slice);
    box_wide_tree(cr.tree, cr.success, build_core_spqr, None)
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
            _ => None,
        }
    }

    fn success(&self) -> bool {
        match self {
            SpCompressHandle::PlainTree { success, .. } => *success,
            SpCompressHandle::WithSpqr(_) => true,
            SpCompressHandle::WidePlainTree { success, .. } => *success,
            SpCompressHandle::WideWithSpqr(_) => true,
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
    let skeleton_edges = copy_slice(core.skeleton_edges_ptr, core.skeleton_edges_len as usize)?;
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
    if handle.is_null() {
        return ptr::null_mut();
    }
    let owned = Box::from_raw(handle);
    let result = match *owned {
        SpCompressHandle::WithSpqr(result) => result,
        _ => return ptr::null_mut(),
    };
    let Some(plan) = LogicalPlan::from_result(result) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(SpCompressLogicalPlan { plan }))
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
    let compressed = crate::sp_compress::reduction32::compress_borrowed(
        n_nodes,
        edges,
        contractible,
    );
    if !compressed.success || compressed.tree.macros.is_empty() {
        return ptr::null_mut();
    }
    let core_spqr = build_core_spqr_parts_fast32(n_nodes, &compressed.tree);
    let Some(plan) = LogicalPlan::from_compact_result(compressed.tree, core_spqr) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(SpCompressLogicalPlan { plan }))
}

/// Builds the query structure from a saved reduction, without rebuilding the full tree.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_from_snapshot_ffi(
    snapshot: *const SpCompressSnapshotFfi,
) -> *mut SpCompressLogicalPlan {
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

/// The pointers stay valid only until the next call on the same compressed tree.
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
    let cr = compress_borrowed_with_max_original_edge_id(
        n_nodes,
        edges_slice,
        contr_slice,
        max_original_edge_id,
    );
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
            let (core_spqr, core_node_remap, core_node_inv) =
                build_core_spqr_parts_fast(n_nodes, &macro_tree);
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
    let success = cr.success;
    let macro_tree = cr.tree;
    let handle = if build_core_spqr != 0 && success {
        let (core_spqr, core_node_remap, core_node_inv) =
            build_core_spqr_parts_fast(graph.num_nodes() as u32, &macro_tree);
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

fn narrow_wide_spqr_result(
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
        let (core_spqr, core_node_remap, core_node_inv) =
            build_core_spqr_parts_fast(n_nodes, &macro_tree);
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

    if let Some(cr) =
        try_compress_degree2_direct_indexed_u64(n_nodes, src_slice, dst_slice, contr_slice)
    {
        return box_wide_tree(cr.tree, cr.success, build_core_spqr, None);
    }

    make_wide_indexed_handle(n_nodes, src_slice, dst_slice, contr_slice, build_core_spqr)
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
        return box_wide_tree(cr.tree, cr.success, build_core_spqr, None);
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
    box_wide_tree(compression.tree, compression.success, build_core_spqr, None)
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
    box_wide_tree(compression.tree, compression.success, build_core_spqr, None)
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
    MacroTreeFfi64 {
        macros_ptr: t.macros.as_ptr(),
        macros_len: t.macros.len() as u64,
        children_ptr: t.children.as_ptr(),
        children_len: t.children.len() as u64,
        core_edges_ptr: t.core_edges.as_ptr(),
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
    let (core_spqr, core_node_remap, core_node_inv) =
        build_core_spqr_parts_fast(graph.num_nodes() as u32, &macro_tree);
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
    let (core_spqr, core_node_remap, core_node_inv) =
        build_core_spqr_parts_fast(graph.num_nodes() as u32, &macro_tree);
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
    let (core_spqr, core_node_inv) = build_core_spqr_wide_timed(&macro_tree, Some(&mut timings));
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
mod tests {
    use super::*;
    use crate::EdgeId;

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
            sp_compress_free(u64_handle);
            sp_compress_free(u40_handle);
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
            sp_compress_free(selected);
            sp_compress_free(contiguous);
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
}
