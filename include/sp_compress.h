#ifndef SP_COMPRESS_H
#define SP_COMPRESS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "spqr_tree.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SpCompressHandle SpCompressHandle;
typedef struct SpCompressLogicalPlan SpCompressLogicalPlan;
typedef struct SpCompressLogicalReader SpCompressLogicalReader;
typedef struct SpCompressNativeRigidReader SpCompressNativeRigidReader;
typedef struct SpCompressSeparatorFactors SpCompressSeparatorFactors;

typedef struct {
    uint32_t first;
    uint32_t second;
    uint8_t child_has_internal_alt;
    uint8_t parent_has_internal_alt;
    uint8_t _padding[2];
} SpCompressSeparatorFactor;

typedef struct {
    const SpCompressSeparatorFactor* factors_ptr;
    uint64_t factors_len;
} SpCompressSeparatorFactorView;

typedef struct {
    uint32_t u;
    uint32_t v;
    uint32_t original_edge_id;
} SpCompressInputEdge;

typedef struct {
    uint64_t u;
    uint64_t v;
    uint64_t original_edge_id;
} SpCompressInputEdge64;

/* Logical order: [0, identity_prefix_len), then the packed IDs.
 * Use either the U40 pair or the U64 pointer, independently of endpoint width. */
typedef struct {
    const uint32_t* packed_u40_low_ptr;
    const uint8_t* packed_u40_high_ptr;
    const uint64_t* packed_u64_ptr;
    uint64_t identity_prefix_len;
    uint64_t total_len;
    uint64_t begin;
    uint64_t count;
} SpCompressEdgeSelection;

typedef uint64_t SpCompressChildRef;
typedef uint64_t SpCompressSize;

#define SP_COMPRESS_KIND_SERIES   1
#define SP_COMPRESS_KIND_PARALLEL 2


typedef struct {
    uint8_t  kind;
    uint8_t  _pad[3];
    uint32_t left;
    uint32_t right;
    SpCompressSize children_offset;
    SpCompressSize children_count;
} SpCompressNode;

typedef struct {
    uint32_t u;
    uint32_t v;
    SpCompressChildRef child;
} SpCompressCoreEdge;

/* Exact physical v4 snapshot records. The high bit of a packed child is the
 * macro tag; the remaining 31 bits are the edge/macro id. */
typedef struct {
    uint8_t  kind;
    uint8_t  _pad[3];
    uint32_t left;
    uint32_t right;
    uint32_t children_offset;
    uint32_t children_count;
} SpCompressPackedNode;

typedef struct {
    uint32_t kind_left;
    uint32_t right;
    uint32_t children_offset;
    uint32_t children_count;
} SpCompressPackedNode16;

typedef uint32_t SpCompressPackedChildRef;

typedef struct {
    uint32_t u;
    uint32_t v;
    SpCompressPackedChildRef child;
} SpCompressPackedCoreEdge;

/* payload is a real edge when bit 31 is clear, otherwise it is the tagged
 * twin tree node. virtual_id remains explicit and aux is the twin local edge. */
typedef struct {
    uint32_t source;
    uint32_t target;
    uint32_t payload;
    uint32_t virtual_id;
    uint32_t aux;
} SpCompressPackedSkeletonEdge;

typedef struct {
    uint64_t low;
    uint64_t high;
} SpCompressPackedSkeletonEdge16;

typedef struct {
    uint8_t  kind;
    uint8_t  _pad[3];
    uint64_t left;
    uint64_t right;
    uint64_t children_offset;
    uint64_t children_count;
} SpCompressNode64;

typedef struct {
    uint64_t u;
    uint64_t v;
    uint64_t child;
} SpCompressCoreEdge64;


#define SP_COMPRESS_TAG_BIT      UINT64_C(0x8000000000000000)
#define SP_COMPRESS_PAYLOAD_MASK UINT64_C(0x7FFFFFFFFFFFFFFF)

#define SP_COMPRESS_CHILD_IS_MACRO(c)  (((c) & SP_COMPRESS_TAG_BIT) != 0)
#define SP_COMPRESS_CHILD_IS_EDGE(c)   (((c) & SP_COMPRESS_TAG_BIT) == 0)
#define SP_COMPRESS_CHILD_AS_EDGE(c)   ((uint32_t)(c))
#define SP_COMPRESS_CHILD_AS_MACRO(c)  ((SpCompressSize)((c) & SP_COMPRESS_PAYLOAD_MASK))

#define SP_COMPRESS_TAG_BIT64      0x8000000000000000ull
#define SP_COMPRESS_PAYLOAD_MASK64 0x7FFFFFFFFFFFFFFFull

#define SP_COMPRESS_CHILD_IS_MACRO64(c)  (((c) & SP_COMPRESS_TAG_BIT64) != 0)
#define SP_COMPRESS_CHILD_IS_EDGE64(c)   (((c) & SP_COMPRESS_TAG_BIT64) == 0)
#define SP_COMPRESS_CHILD_AS_EDGE64(c)   ((c))
#define SP_COMPRESS_CHILD_AS_MACRO64(c)  ((c) & SP_COMPRESS_PAYLOAD_MASK64)

typedef struct {
    uint32_t input_nodes;
    uint32_t input_edges;
    uint32_t core_nodes;
    uint32_t core_edges_count;
    uint32_t macro_count;
    uint32_t macro_series;
    uint32_t macro_parallel;
    uint32_t series_reductions;
    uint32_t parallel_reductions;
    uint32_t iterations;
    uint8_t  fully_sp_reducible;
} SpCompressStats;

typedef struct {

    const SpCompressNode* macros_ptr;
    SpCompressSize macros_len;

    const SpCompressChildRef* children_ptr;
    SpCompressSize children_len;

    const SpCompressCoreEdge* core_edges_ptr;
    SpCompressSize core_edges_len;

    const uint32_t* core_nodes_ptr;
    SpCompressSize core_nodes_len;

    const uint32_t* input_endpoints_ptr;
    SpCompressSize input_endpoints_len;


    SpCompressStats stats;
} SpCompressTreeView;

/* Immutable query view. All pointers borrow the logical plan; no widening,
 * snapshot, materialization or allocation occurs. packed=0: wide columns;
 * packed=1: u31 payload/tag words; packed=2: full-u32 payloads, with one tag
 * bitmap immediately after children[N] and core_edges[N] respectively.
 * Both compact layouts use 20-byte nodes and 12-byte core-edge records.
 * Counts exclude the trailing ceil(N/32) uint32_t bitmap words. */
typedef struct {
    SpCompressTreeView tree;
    const SpCompressPackedNode* packed_macros;
    const SpCompressPackedChildRef* packed_children;
    const SpCompressPackedCoreEdge* packed_core_edges;
    const SpqrTree* core_spqr;
    uint32_t packed;
} SpCompressNativeMacroView;

/* Decode a single value; never widen or duplicate an owning column. A null
 * bitmap selects the historical u31 representation. */
static inline SpCompressChildRef sp_compress_unpack_native_child(
    uint32_t payload, const uint32_t* macro_bits, SpCompressSize index)
{
    if (macro_bits != NULL)
        return (SpCompressChildRef)payload |
            (((macro_bits[index / 32] >> (index % 32)) & 1u) ? SP_COMPRESS_TAG_BIT : 0);
    return (SpCompressChildRef)(payload & UINT32_C(0x7fffffff)) |
        ((payload & UINT32_C(0x80000000)) ? SP_COMPRESS_TAG_BIT : 0);
}

static inline const uint32_t* sp_compress_native_child_macro_bits(
    const SpCompressNativeMacroView* view)
{
    return view->packed == 2 ? view->packed_children + view->tree.children_len : NULL;
}

static inline const uint32_t* sp_compress_native_core_macro_bits(
    const SpCompressNativeMacroView* view)
{
    return view->packed == 2
        ? (const uint32_t*)view->packed_core_edges + 3 * view->tree.core_edges_len : NULL;
}

bool sp_compress_logical_plan_native_macro_view_ffi(
    const SpCompressLogicalPlan* plan, SpCompressNativeMacroView* out);
bool sp_compress_logical_macro_p_owners_ffi(
    const SpCompressLogicalPlan* plan, uint32_t* out, uint32_t len);


typedef struct {
    uint64_t input_nodes;
    uint64_t input_edges;
    uint64_t core_nodes;
    uint64_t core_edges_count;
    uint64_t macro_count;
    uint64_t macro_series;
    uint64_t macro_parallel;
    uint64_t series_reductions;
    uint64_t parallel_reductions;
    uint64_t iterations;
    uint8_t  fully_sp_reducible;
} SpCompressStats64;

typedef struct {

    const SpCompressNode64* macros_ptr;
    uint64_t macros_len;

    const uint64_t* children_ptr;
    uint64_t children_len;

    const SpCompressCoreEdge64* core_edges_ptr;
    uint64_t core_edges_len;

    const uint64_t* core_nodes_ptr;
    uint64_t core_nodes_len;

    const uint64_t* input_endpoints_ptr;
    uint64_t input_endpoints_len;


    SpCompressStats64 stats;
} SpCompressTreeView64;


typedef struct {
    uint32_t root;
    uint32_t node_count;

    const uint8_t* node_types_ptr;
    const uint32_t* node_parents_ptr;

    const uint32_t* children_offsets_ptr;
    uint32_t children_offsets_len;
    const uint32_t* children_ptr;
    uint32_t children_len;

    const uint32_t* skeleton_offsets_ptr;
    uint32_t skeleton_offsets_len;
    const SkeletonEdge* skeleton_edges_ptr;
    uint32_t skeleton_edges_len;

    const uint32_t* node_mapping_offsets_ptr;
    uint32_t node_mapping_offsets_len;
    const uint32_t* node_mapping_ptr;
    uint32_t node_mapping_len;

    const uint32_t* skeleton_num_nodes_ptr;
    uint32_t skeleton_num_nodes_len;

    const SpCompressPackedSkeletonEdge* packed_skeleton_edges_ptr;
    uint32_t packed_skeleton_edges_u31;
    const SpCompressPackedSkeletonEdge16* packed_skeleton_edges16_ptr;
    uint32_t packed_skeleton_edges_u22_26;
} SpCompressCoreSpqrSnapshot;

typedef struct {
    const SpCompressNode* macros_ptr;
    SpCompressSize macros_len;

    const SpCompressChildRef* children_ptr;
    SpCompressSize children_len;

    const SpCompressCoreEdge* core_edges_ptr;
    SpCompressSize core_edges_len;

    const uint32_t* core_nodes_ptr;
    SpCompressSize core_nodes_len;

    const uint32_t* input_endpoints_ptr;
    SpCompressSize input_endpoints_len;

    SpCompressStats stats;

    const SpCompressCoreSpqrSnapshot* core_spqr;
    const uint32_t* core_node_inv_ptr;
    uint32_t core_node_inv_len;

    const SpCompressPackedNode* packed_macros_ptr;
    const SpCompressPackedNode16* packed_macros16_ptr;
    const SpCompressPackedChildRef* packed_children_ptr;
    const SpCompressPackedCoreEdge* packed_core_edges_ptr;
    uint32_t packed_sp_reduction_u31;
    uint32_t packed_sp_reduction_node_kind_bit;
} SpCompressSnapshotView;

typedef struct {
    uint32_t source;
    uint32_t target;
    uint32_t real_edge;
    uint32_t neighbor_tree_node;
    uint32_t neighbor_edge_index;
} SpCompressLogicalSkeletonEdge;

typedef struct {
    uint32_t root;
    uint32_t node_count;
    const uint8_t* node_types_ptr;
    uint32_t node_types_len;
    const uint32_t* node_parents_ptr;
    uint32_t node_parents_len;
    const uint32_t* child_offsets_ptr;
    uint32_t child_offsets_len;
    const uint32_t* children_ptr;
    uint32_t children_len;
} SpCompressLogicalPlanView;

typedef struct {
    uint32_t node_count;
    const uint32_t* mapping_ptr;
    uint32_t mapping_len;
    const SpCompressLogicalSkeletonEdge* edges_ptr;
    uint32_t edges_len;
} SpCompressLogicalSkeletonView;

typedef struct {
    uint32_t node_count;
    const uint32_t* mapping_ptr;
    uint32_t edge_count;
} SpCompressNativeRigidView;

typedef struct {
    uint32_t source;
    uint32_t target;
    uint32_t real_edge;
    uint32_t virtual_id;
    uint32_t twin_tree_node;
    uint32_t twin_edge_index;
} SpCompressNativeRigidEdge;

/* The prepared parent plan must outlive this immutable view. Native wide R
 * nodes only; NULL selects the existing materializing fallback. No skeleton
 * edge array is allocated. Concurrent reads require no mutable scratch. */
SpCompressNativeRigidReader* sp_compress_native_rigid_reader_create_ffi(
    const SpCompressLogicalPlan* plan, uint32_t tree_node);
SpCompressNativeRigidView sp_compress_native_rigid_reader_view_ffi(
    const SpCompressNativeRigidReader* reader);
bool sp_compress_native_rigid_reader_edge_ffi(
    const SpCompressNativeRigidReader* reader, uint32_t index,
    SpCompressNativeRigidEdge* output);
void sp_compress_native_rigid_reader_free_ffi(SpCompressNativeRigidReader* reader);

SpCompressHandle* sp_compress_ffi(
    uint32_t n_nodes,
    const SpCompressInputEdge* edges_ptr,
    uint32_t edges_len,
    uint32_t max_original_edge_id,
    const uint8_t* contractible_ptr,
    uint32_t contractible_len,
    uint8_t build_core_spqr
);

/* Thread-local stats observer; no handle/data format changes. End also cancels
 * when out is null. Begin returns zero for an invalid nested observation. */
typedef struct {
    uint64_t compression_ns;
    uint64_t spqr_ns;
    uint64_t compression_calls;
    uint64_t spqr_phases;
    uint64_t spqr_kernel_calls;
} SpCompressObservation;
uint8_t sp_compress_observation_begin(void);
uint8_t sp_compress_observation_end(SpCompressObservation* out);

/* Exact direct reducer for block-local input edges. Returns the same retained
 * handle contract as sp_compress_ffi(), but skips the generic iterative
 * reducer. It fails closed if the direct reducer cannot prove the input. */
SpCompressHandle* sp_compress_direct_input_edges_ffi(
    uint32_t n_nodes,
    const SpCompressInputEdge* edges_ptr,
    uint32_t edges_len,
    uint32_t max_original_edge_id,
    const uint8_t* contractible_ptr,
    uint32_t contractible_len,
    uint8_t build_core_spqr
);

SpCompressHandle* sp_compress_graph_ffi(
    const SpqrGraphFFI* graph,
    const uint8_t* contractible_ptr,
    uint32_t contractible_len,
    uint8_t build_core_spqr
);

/*
 * Consume handle and reconstruct from its retained macro/core decomposition.
 * A non-null handle is consumed on every return path.  All views previously
 * borrowed from it become invalid.  The returned SpqrResult owns its storage.
 */
struct SpqrResult* sp_compress_handle_reconstruct_graph_ffi(
    SpCompressHandle* handle,
    const SpqrGraphFFI* graph
);

/*
 * Consume a retained wide macro/core handle and reconstruct the generic u32
 * result without repeating compression or residual-core SPQR work. Every
 * non-null handle is consumed, including a failed conversion; borrowed views
 * become invalid and the returned result is released with spqr_result_free().
 */
struct SpqrResult* sp_compress_handle_reconstruct_graph_ffi_wide_to_u32(
    SpCompressHandle* handle,
    const SpqrGraphFFI* graph
);

SpCompressHandle* sp_compress_ffi64(
    uint64_t n_nodes,
    const SpCompressInputEdge64* edges_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    uint8_t build_core_spqr
);

SpCompressHandle* sp_compress_ffi_u64(
    uint64_t n_nodes,
    const SpCompressInputEdge64* edges_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    uint8_t build_core_spqr
);

SpCompressHandle* sp_compress_from_snapshot_ffi(
    const SpCompressSnapshotView* snapshot
);

/*
 * Consume a retained compression/core-SPQR handle and build a compact logical
 * traversal plan. A non-null handle is consumed on every return path. There is
 * deliberately no generic-SPQR fallback.
 */
SpCompressLogicalPlan* sp_compress_handle_into_logical_plan_ffi(
    SpCompressHandle* handle
);

/* Consume a reduction into a query plan that may expose packed=2 full-u32
 * columns. Only clients implementing the bitmap view opt in through here;
 * the original constructor and persisted snapshot layouts remain unchanged. */
SpCompressLogicalPlan* sp_compress_handle_into_packed_wide_logical_plan_ffi(
    SpCompressHandle* handle
);

/* Transient-only compact route: build the owning logical plan directly from
 * the u32 reduction without allocating a widened macro/core tree. Returns
 * null when child IDs exceed the compact tag domain; there is no fallback. */
SpCompressLogicalPlan* sp_compress_compact_logical_plan_ffi(
    uint32_t n_nodes,
    const SpCompressInputEdge* edges_ptr,
    uint32_t edges_len,
    uint32_t max_original_edge_id,
    const uint8_t* contractible_ptr,
    uint32_t contractible_len
);

/* Build the same owning logical plan directly from a persisted snapshot. */
SpCompressLogicalPlan* sp_compress_logical_plan_from_snapshot_ffi(
    const SpCompressSnapshotView* snapshot
);

/* All pointers in this view borrow the plan and remain valid until it is
 * released. The root is canonicalized to logical node 0. */
SpCompressLogicalPlanView sp_compress_logical_plan_get_view(
    const SpCompressLogicalPlan* handle
);

/* Materialize exactly one canonical logical skeleton into reusable scratch.
 * Returned pointers remain valid only until the next materialization call on
 * the same plan or until the plan is released. */
SpCompressLogicalSkeletonView
sp_compress_logical_plan_materialize_skeleton_ffi(
    SpCompressLogicalPlan* handle,
    uint32_t tree_node
);

/* Prepare once before reader threads start. Returns false for a null/invalid
 * plan. Keep the plan alive and do not mutate it (including via the legacy
 * materializer above), prepare it again, or free it until all readers join. */
bool sp_compress_logical_plan_prepare_readers_ffi(SpCompressLogicalPlan* handle);
/* Exclusive consuming-query transition, before any reader preparation. Drops
 * only the raw kernel's edge-owner lookup and returns released column bytes.
 * Logical query ownership remains available; complete raw-kernel export is
 * no longer permitted. Caller must guarantee exclusive ownership; prepared
 * plans are left unchanged. */
uint64_t sp_compress_logical_plan_release_core_owner_index_ffi(SpCompressLogicalPlan* handle);
/* a packed plan borrows the caller's identical block input
 * endpoint rows ({source,target} u32 pairs); returns freed bytes or 0. The
 * rows must outlive the plan; call before any reader or view is created. */
uint64_t sp_compress_logical_plan_borrow_input_endpoints_ffi(
    SpCompressLogicalPlan* handle, const uint32_t* rows, uint64_t pairs);
/* Prepared parent local-edge indices, or reciprocal indices in the parent.
 * Borrowed until plan destruction; null/length=0 before preparation. */
const uint32_t* sp_compress_logical_plan_parent_edges_ffi(
    const SpCompressLogicalPlan* handle, bool reciprocal, uint32_t* length);
/* Allocation-free S3 leaf recipe: cycle vertices[3], real input edges[2],
 * virtual neighbor and reciprocal edge. Requires a prepared immutable plan.
 * output points to seven u32s; unchanged on false (including non-S3 nodes). */
bool sp_compress_logical_leaf_triangle_ffi(
    const SpCompressLogicalPlan* handle, uint32_t tree_node, uint32_t* output);
/* Two sorted block-local poles of a P, without decoding its edges.
 * output points to two u32s and is unchanged on false. */
bool sp_compress_logical_parallel_poles_ffi(
    const SpCompressLogicalPlan* handle, uint32_t tree_node, uint32_t* output);
/* Eight-word three-edge P recipe: poles[2], then (neighbor,twin-or-real-id)
 * for each edge. neighbor=UINT32_MAX denotes a real edge. No scratch.
 * Returns 0 unsupported/unchanged, else parent edge index+1 (4 for root). */
uint8_t sp_compress_logical_parallel_three_ffi(
    const SpCompressLogicalPlan* handle, uint32_t tree_node, uint32_t* output);
/* For each input edge: do its two endpoints co-occur in any S skeleton?
 * Immutable structural flags, prepared with twins; no topology result masks. */
const uint8_t* sp_compress_logical_real_edge_s_memberships_ffi(
    const SpCompressLogicalPlan* handle, uint32_t* length);

/* Each reader owns only three reusable scratch vectors, not a plan copy.
 * Distinct readers may concurrently read the same prepared immutable plan.
 * A reader must have exactly one caller at a time. */
SpCompressLogicalReader* sp_compress_logical_reader_create_ffi(void);

/* Returns an empty view on null arguments, an unprepared plan, or an invalid
 * node. Pointers belong to this reader and remain valid until its next
 * materialization (including a failed call) or its destruction; other readers
 * never invalidate them. The plan must outlive all calls and remain immutable
 * until reader threads join. */
SpCompressLogicalSkeletonView
sp_compress_logical_reader_materialize_skeleton_ffi(
    const SpCompressLogicalPlan* handle,
    SpCompressLogicalReader* reader,
    uint32_t tree_node
);

/* Query-only cycle-local vertex order, canonical edge/twin indices unchanged.
 * Empty view on unsupported shapes. Invalidates previous reader views even
 * on fallback. Never use this entry point as the canonical disk serializer. */
SpCompressLogicalSkeletonView sp_compress_logical_reader_series_cycle_ffi(
    const SpCompressLogicalPlan* handle, SpCompressLogicalReader* reader,
    uint32_t tree_node);

/* No call on this reader may be in flight when it is freed. */
void sp_compress_logical_reader_free_ffi(SpCompressLogicalReader* reader);

void sp_compress_logical_plan_free(SpCompressLogicalPlan* handle);
/* Requested heap bytes retained by a transient plan; representation choice only. */
uint64_t sp_compress_logical_plan_heap_bytes(const SpCompressLogicalPlan* handle);

void sp_compress_free(SpCompressHandle* handle);

/* Build normalized raw SPQR tree-edge separator factors from a retained
 * compression+core-SPQR handle. The returned factor owner belongs to the
 * caller and must be released with sp_compress_separator_factors_free. */
SpCompressSeparatorFactors* sp_compress_build_separator_factors(
    const SpCompressHandle* handle);
SpCompressSeparatorFactors* sp_compress_build_separator_factors_graph(
    SpCompressHandle* handle,
    const SpqrGraphFFI* graph);
SpCompressSeparatorFactors* sp_compress_build_separator_factors_indexed(
    SpCompressHandle* handle,
    const uint32_t* src_ptr,
    const uint32_t* dst_ptr,
    uint32_t edges_len);
SpCompressSeparatorFactorView sp_compress_get_separator_factors(
    const SpCompressSeparatorFactors* factors);
void sp_compress_separator_factors_free(SpCompressSeparatorFactors* factors);

uint8_t sp_compress_success(const SpCompressHandle* handle);

SpCompressTreeView sp_compress_get_tree(const SpCompressHandle* handle);
SpCompressTreeView64 sp_compress_get_tree_u64(const SpCompressHandle* handle);

const SpqrTree* sp_compress_get_core_spqr(const SpCompressHandle* handle);
const SpqrTree64* sp_compress_get_core_spqr_u64(const SpCompressHandle* handle);

const uint32_t* sp_compress_core_node_inv(const SpCompressHandle* handle, uint32_t* out_len);
const uint64_t* sp_compress_core_node_inv_u64(const SpCompressHandle* handle, uint64_t* out_len);

struct SpqrResult* sp_compress_reconstruct_ffi(
    uint32_t n_nodes,
    const SpCompressInputEdge* edges_ptr,
    uint32_t edges_len,
    uint32_t max_original_edge_id,
    const uint8_t* contractible_ptr,
    uint32_t contractible_len);

struct SpqrResult64* sp_compress_reconstruct_ffi64(
    uint64_t n_nodes,
    const SpCompressInputEdge64* edges_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len);

struct SpqrResult64* sp_compress_reconstruct_ffi_u64(
    uint64_t n_nodes,
    const SpCompressInputEdge64* edges_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len);

typedef struct {
    uint64_t t_compress_us;

    uint64_t t_build_spqr_core_us;
    uint64_t t_reconstruct_us;
    uint64_t t_normalize_us;

    uint64_t t_canonicalize_us;
    uint64_t t_canon_root_us;
    uint64_t t_canon_node_order_us;
    uint64_t t_canon_edge_orient_us;
    uint64_t t_canon_move_root_us;

    uint64_t t_reconstruct_build_builder_us;
    uint64_t t_reconstruct_normalize_in_place_us;
    uint64_t t_reconstruct_finalize_us;
    uint64_t t_reconstruct_defensive_normalize_us;

    uint64_t t_core_remap_us;
    uint64_t t_core_graph_build_us;
    uint64_t t_core_spqr_raw_us;
    uint64_t t_handle_wrap_us;

    uint64_t t_total_us;

    uint64_t t_compress_input_edges_us;
    uint64_t t_compress_init_work_us;
    uint64_t t_compress_init_dirty_us;

    uint64_t t_compress_reduce_series_us;
    uint64_t t_compress_reduce_parallel_us;

    uint64_t t_compress_materialize_us;
    uint64_t t_compress_cleanup_us;
    uint64_t t_compress_canon_series_us;
    uint64_t t_compress_sort_core_edges_us;

    uint64_t t_compress_collect_core_nodes_us;
    uint64_t t_compress_stats_shrink_us;

    uint64_t t_spqr_self_loop_scan_us;
    uint64_t t_spqr_precheck_us;
    uint64_t t_spqr_split_multi_edges_us;
    uint64_t t_spqr_work_graph_us;

    uint64_t t_spqr_triconn_us;
    uint64_t t_spqr_relabel_us;
    uint64_t t_spqr_combine_us;
    uint64_t t_spqr_merge_us;

    uint64_t t_spqr_assemble_us;
    uint64_t t_spqr_tree_total_us;

    uint64_t c_spqr_multi_components;
    uint64_t c_spqr_triconn_components;
    uint64_t c_spqr_precombine_components;
    uint64_t c_spqr_combined_components;
    uint64_t c_spqr_merged_components;
    uint64_t c_spqr_merged_real_edges;
    uint64_t c_spqr_merged_virtual_incidences;
    uint64_t c_spqr_virtual_id_span;
    uint64_t c_spqr_tree_nodes;
    uint64_t c_spqr_tree_edges;
    uint64_t c_spqr_tree_skeleton_edges;
    uint64_t c_spqr_tree_virtual_incidences;
} SpCompressTimings;

SpCompressHandle* sp_compress_timed_ffi(
    uint32_t n_nodes,
    const SpCompressInputEdge* edges_ptr,
    uint32_t edges_len,
    uint32_t max_original_edge_id,
    const uint8_t* contractible_ptr,
    uint32_t contractible_len,
    uint8_t build_core_spqr,
    SpCompressTimings* out_timings);

SpCompressHandle* sp_compress_timed_ffi64(
    uint64_t n_nodes,
    const SpCompressInputEdge64* edges_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    uint8_t build_core_spqr,
    SpCompressTimings* out_timings);

SpCompressHandle* sp_compress_timed_ffi_u64(
    uint64_t n_nodes,
    const SpCompressInputEdge64* edges_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    uint8_t build_core_spqr,
    SpCompressTimings* out_timings);

SpCompressHandle* sp_compress_indexed_ffi(
    uint32_t n_nodes,
    const uint32_t* src_ptr,
    const uint32_t* dst_ptr,
    uint32_t edges_len,
    const uint8_t* contractible_ptr,
    uint32_t contractible_len,
    uint8_t build_core_spqr);

SpCompressHandle* sp_compress_indexed_ffi_u64(
    uint64_t n_nodes,
    const uint64_t* src_ptr,
    const uint64_t* dst_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    uint8_t build_core_spqr);

/* Query-only edge64 bridge. Consumes handle on every return path, including
 * rejection. Source rows have dense u64 edge IDs in array order; arrays are
 * borrowed synchronously. The result owns an expanded u64 SPQR tree. This is
 * deliberately distinct from the compact u32 logical-plan ABI. */
struct SpqrResult64* sp_compress_handle_reconstruct_indexed_ffi_u64(
    SpCompressHandle* handle,
    const uint64_t* src_ptr,
    const uint64_t* dst_ptr,
    uint64_t edges_len);

/* Same development in two calls so the caller can free its own source rows
 * before reconstruction: attach copies/validates the rows into the handle
 * (handle NOT consumed; false on any rejection), reconstruct_attached then
 * consumes the handle exactly like the one-call variant above. */
bool sp_compress_handle_attach_endpoints_ffi_u64(
    SpCompressHandle* handle,
    const uint64_t* src_ptr,
    const uint64_t* dst_ptr,
    uint64_t edges_len);
bool sp_compress_handle_attach_endpoints_ffi_u32(
    SpCompressHandle* handle,
    const uint32_t* src_ptr,
    const uint32_t* dst_ptr,
    uint64_t edges_len);
struct SpqrResult64* sp_compress_handle_reconstruct_attached_ffi_u64(
    SpCompressHandle* handle);

/* Endpoint-only u32 columns with u64 original edge positions and wide output. */
SpCompressHandle* sp_compress_indexed_ffi_u32(
    uint64_t n_nodes,
    const uint32_t* src_ptr,
    const uint32_t* dst_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    uint8_t build_core_spqr);
/* Consuming logical-query handle, with no inverse core edge-owner table. */
SpCompressHandle* sp_compress_indexed_query_ffi_u32(
    uint64_t n_nodes,
    const uint32_t* src_ptr,
    const uint32_t* dst_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len);
/* Same handle, for a caller that excluded every reader of the 24-byte core
 * catalogue (panel-b/stats query metrics read core_edges_ptr). A large core
 * may then keep only its child column: sp_compress_get_tree_u64 reports
 * core_edges_len == 0 while stats.core_edges_count is unchanged. Only for
 * sp_compress_handle_into_*logical_plan_ffi_u64; generic reconstruction and
 * core-tree exports refuse it. BF_DISABLE_WIDE_CORE_CHILD_CONSUME and the
 * diagnostic NO_CORE_RECIPES/NO_CORE_MAPPING modes keep the full rows. */
SpCompressHandle* sp_compress_indexed_query_consuming_ffi_u32(
    uint64_t n_nodes,
    const uint32_t* src_ptr,
    const uint32_t* dst_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len);
/* Same as sp_compress_indexed_query_consuming_ffi_u32. When the direct
 * reduction succeeds, release_contractible(release_context) is called once,
 * before the residual core is built: the contractible column is never read
 * again. It is not called when the reduction falls back to the general
 * reducer, which keeps reading the column until it returns. */
SpCompressHandle* sp_compress_indexed_query_consuming_release_ffi_u32(
    uint64_t n_nodes,
    const uint32_t* src_ptr,
    const uint32_t* dst_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    void (*release_contractible)(void*),
    void* release_context);

SpCompressHandle* sp_compress_indexed_subset_ffi_u32(
    uint64_t n_nodes,
    const uint32_t* src_ptr,
    const uint32_t* dst_ptr,
    uint64_t edges_len,
    const SpCompressEdgeSelection* selection_ptr,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    uint8_t build_core_spqr);

SpCompressHandle* sp_compress_indexed_ffi_u40(
    uint64_t n_nodes,
    const uint32_t* src_low_ptr,
    const uint32_t* dst_low_ptr,
    const uint8_t* src_high_ptr,
    const uint8_t* dst_high_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    uint8_t build_core_spqr);

SpCompressHandle* sp_compress_indexed_subset_ffi_u64(
    uint64_t n_nodes,
    const uint64_t* src_ptr,
    const uint64_t* dst_ptr,
    uint64_t edges_len,
    const SpCompressEdgeSelection* selection_ptr,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    uint8_t build_core_spqr);

SpCompressHandle* sp_compress_indexed_subset_ffi_u40(
    uint64_t n_nodes,
    const uint32_t* src_low_ptr,
    const uint32_t* dst_low_ptr,
    const uint8_t* src_high_ptr,
    const uint8_t* dst_high_ptr,
    uint64_t edges_len,
    const SpCompressEdgeSelection* selection_ptr,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    uint8_t build_core_spqr);


struct SpqrResult* sp_compress_reconstruct_with_timings_ffi(
    uint32_t n_nodes,
    const SpCompressInputEdge* edges_ptr,
    uint32_t edges_len,
    uint32_t max_original_edge_id,
    const uint8_t* contractible_ptr,
    uint32_t contractible_len,
    SpCompressStats* out_stats,
    SpCompressTimings* out_timings);

struct SpqrResult* sp_compress_reconstruct_graph_ffi(
    const SpqrGraphFFI* graph,
    const uint8_t* contractible_ptr,
    uint32_t contractible_len);

struct SpqrResult* sp_compress_reconstruct_graph_with_stats_ffi(
    const SpqrGraphFFI* graph,
    const uint8_t* contractible_ptr,
    uint32_t contractible_len,
    SpCompressStats* out_stats);

struct SpqrResult* sp_compress_reconstruct_graph_with_timings_ffi(
    const SpqrGraphFFI* graph,
    const uint8_t* contractible_ptr,
    uint32_t contractible_len,
    SpCompressStats* out_stats,
    SpCompressTimings* out_timings);

struct SpqrResult64* sp_compress_reconstruct_with_timings_ffi64(
    uint64_t n_nodes,
    const SpCompressInputEdge64* edges_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    SpCompressStats64* out_stats,
    SpCompressTimings* out_timings);

struct SpqrResult64* sp_compress_reconstruct_with_timings_ffi_u64(
    uint64_t n_nodes,
    const SpCompressInputEdge64* edges_ptr,
    uint64_t edges_len,
    const uint8_t* contractible_ptr,
    uint64_t contractible_len,
    SpCompressStats64* out_stats,
    SpCompressTimings* out_timings);

#ifdef __cplusplus
}
#endif

#endif
