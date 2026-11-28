#pragma once
#include "sp_compress.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct SpCompressLogicalPlan64 SpCompressLogicalPlan64;
typedef struct SpCompressLogicalReader64 SpCompressLogicalReader64;
typedef struct SpCompressNativeRigidReader64 SpCompressNativeRigidReader64;
typedef struct {
    uint32_t source,target;
    uint64_t real_edge;
    uint32_t neighbor_tree_node,neighbor_edge_index;
} SpCompressLogicalSkeletonEdge64;
typedef struct {
    uint32_t node_count;
    const uint32_t* mapping_ptr;
    uint32_t mapping_len;
    const SpCompressLogicalSkeletonEdge64* edges_ptr;
    uint32_t edges_len;
    uint8_t cyclic_order;
} SpCompressLogicalSkeletonView64;
typedef struct {
    const uint32_t* parent_edges_ptr;
    const uint32_t* parent_twin_edges_ptr;
    uint32_t parent_len;
    const uint8_t* edge_in_s_ptr;
    uint64_t edge_in_s_len;
    uint64_t real_incidences;
} SpCompressLogicalIndexes64;
typedef struct {
    uint32_t node_count;
    const uint32_t* mapping_ptr;
    uint32_t edge_count;
} SpCompressNativeRigidView64;
typedef struct {
    uint32_t source,target;
    uint64_t real_edge,virtual_id;
    uint32_t twin_tree_node,twin_edge_index;
} SpCompressNativeRigidEdge64;
typedef struct {
    uint32_t pole_a,middle,pole_b;
    uint64_t first,second;
    uint32_t neighbor,twin;
    uint64_t virtual_id;
} SpCompressLeafRecipe64;
typedef struct {
    uint32_t source,target;
} SpCompressInputEndpoint64;

/* Consumes the handle on all paths; retains core/macros, never reconstructs. */
SpCompressLogicalPlan64* sp_compress_handle_into_logical_plan_ffi_u64(SpCompressHandle*);
/* Consumes the handle. The already validated endpoints are in original input
 * order and must remain immutable and allocated through all plan readers. */
SpCompressLogicalPlan64* sp_compress_handle_into_borrowed_logical_plan_ffi_u64(
    SpCompressHandle*,const SpCompressInputEndpoint64*,uint64_t);
void sp_compress_logical_plan_free_u64(SpCompressLogicalPlan64*);
bool sp_compress_logical_plan_prepare_readers_ffi_u64(SpCompressLogicalPlan64*);
SpCompressLogicalPlanView sp_compress_logical_plan_get_view_u64(const SpCompressLogicalPlan64*);
bool sp_compress_logical_plan_input_counts_ffi_u64(const SpCompressLogicalPlan64*,uint64_t*,uint64_t*);
SpCompressLogicalIndexes64 sp_compress_logical_plan_indexes_ffi_u64(const SpCompressLogicalPlan64*);
SpCompressLogicalReader64* sp_compress_logical_reader_create_ffi_u64(void);
void sp_compress_logical_reader_free_ffi_u64(SpCompressLogicalReader64*);
/* Scratch belongs to reader, private per worker; plan is immutable/shared. */
SpCompressLogicalSkeletonView64 sp_compress_logical_reader_skeleton_ffi_u64(
    const SpCompressLogicalPlan64*,SpCompressLogicalReader64*,uint32_t);
bool sp_compress_logical_plan_parallel_poles_ffi_u64(const SpCompressLogicalPlan64*,uint32_t,uint32_t*);
bool sp_compress_logical_plan_leaf_recipe_ffi_u64(const SpCompressLogicalPlan64*,uint32_t,SpCompressLeafRecipe64*);
uint64_t sp_compress_logical_plan_heap_bytes_u64(const SpCompressLogicalPlan64*);
SpCompressNativeRigidReader64* sp_compress_native_rigid_reader_create_ffi_u64(const SpCompressLogicalPlan64*,uint32_t);
void sp_compress_native_rigid_reader_free_ffi_u64(SpCompressNativeRigidReader64*);
SpCompressNativeRigidView64 sp_compress_native_rigid_reader_view_ffi_u64(const SpCompressNativeRigidReader64*);
bool sp_compress_native_rigid_reader_edge_ffi_u64(const SpCompressNativeRigidReader64*,uint32_t,SpCompressNativeRigidEdge64*);
#ifdef __cplusplus
}
#endif
