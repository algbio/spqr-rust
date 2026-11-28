/**
 * @file spqr_tree.h
 * @brief C API for SPQR Tree Library
 */

#ifndef SPQR_TREE_H
#define SPQR_TREE_H

#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SPQR_INVALID UINT32_MAX
#define SPQR_INVALID_U64 UINT64_MAX

#define SPQR_NODE_TYPE_S 0
#define SPQR_NODE_TYPE_P 1
#define SPQR_NODE_TYPE_R 2

typedef struct SpqrGraphFFI SpqrGraphFFI;
typedef struct SpqrCCResult SpqrCCResult;
typedef struct SpqrBCTreeFFI SpqrBCTreeFFI;
typedef struct SpqrResult SpqrResult;
typedef struct SpqrTree SpqrTree;
typedef struct SpqrGraphFFI64 SpqrGraphFFI64;
typedef struct SpqrWideBCTreeFFI SpqrWideBCTreeFFI;
typedef struct SpqrResult64 SpqrResult64;
typedef struct SpqrTree64 SpqrTree64;
typedef struct SpqrPayloadResult64 SpqrPayloadResult64;
typedef struct SpqrPayloadWriter64 SpqrPayloadWriter64;
typedef struct SpqrPayloadTree64 SpqrPayloadTree64;

typedef struct SkeletonEdge {
	uint32_t src;
	uint32_t dst;
	uint32_t real_edge;        // SPQR_INVALID if virtual
	uint32_t virtual_id;
	uint32_t twin_tree_node;
	uint32_t twin_edge_idx;
} SkeletonEdge;

typedef struct SkeletonEdge64 {
	uint64_t src;
	uint64_t dst;
	uint64_t real_edge;
	uint64_t virtual_id;
	uint64_t twin_tree_node;
	uint64_t twin_edge_idx;
} SkeletonEdge64;

typedef struct SpqrPayloadTreeColumns64 {
	uint64_t root;
	uint64_t tree_nodes;
	uint64_t children;
	uint64_t skeleton_edges;
	uint64_t node_mapping;
	const uint8_t* node_types;
	const uint64_t* node_parents;
	const uint64_t* children_offsets;
	const uint64_t* child_nodes;
	const uint64_t* skeleton_offsets;
	const uint64_t* node_mapping_offsets;
	const uint64_t* node_mapping_values;
	const uint64_t* skeleton_num_nodes;
} SpqrPayloadTreeColumns64;

typedef struct SpqrPackedU40Column64 {
	const uint32_t* low;
	const uint8_t* high;
	uint64_t count;
} SpqrPackedU40Column64;

typedef struct SpqrPackedSkeleton64 {
	const uint64_t* edge_words;
	uint64_t edge_count;
	uint64_t first_virtual;
	SpqrPackedU40Column64 first_tree;
	SpqrPackedU40Column64 first_edge;
	SpqrPackedU40Column64 second_tree;
	SpqrPackedU40Column64 second_edge;
} SpqrPackedSkeleton64;

typedef struct SpqrPayloadWriterView64 {
    SpqrPayloadTreeColumns64 columns;
    SpqrPackedSkeleton64 packed_skeleton;
    SpqrPackedU40Column64 packed_mapping;
    const SkeletonEdge64* plain_skeleton;
    uint32_t flags; /* 1 packed skeleton present; 2 packed mapping present. */
} SpqrPayloadWriterView64;

enum SpqrPayloadWriteColumn64 {
    SPQR_PAYLOAD_WRITE_TYPES = 0, SPQR_PAYLOAD_WRITE_PARENTS = 1,
    SPQR_PAYLOAD_WRITE_CHILD_OFFSETS = 2, SPQR_PAYLOAD_WRITE_CHILDREN = 3,
    SPQR_PAYLOAD_WRITE_SKELETON_OFFSETS = 4, SPQR_PAYLOAD_WRITE_SKELETON_NODES = 5,
    SPQR_PAYLOAD_WRITE_FIRST_TREE = 6, SPQR_PAYLOAD_WRITE_FIRST_EDGE = 7,
    SPQR_PAYLOAD_WRITE_SECOND_TREE = 8, SPQR_PAYLOAD_WRITE_SECOND_EDGE = 9,
    SPQR_PAYLOAD_WRITE_SKELETON_EDGES = 10,
    SPQR_PAYLOAD_WRITE_MAPPING_OFFSETS = 11, SPQR_PAYLOAD_WRITE_MAPPING = 12
};

typedef struct SkeletonEdgeInfo {
	uint32_t src;
	uint32_t dst;
	uint32_t real_edge;
	uint32_t twin_tree_node;
	bool is_virtual;
} SkeletonEdgeInfo;

typedef struct SkeletonEdgeInfo64 {
	uint64_t src;
	uint64_t dst;
	uint64_t real_edge;
	uint64_t twin_tree_node;
	bool is_virtual;
} SkeletonEdgeInfo64;


SpqrGraphFFI64* spqr_graph_new_u64(uint64_t node_capacity, uint64_t edge_capacity);
SpqrGraphFFI64* spqr_graph_new_edge_storage_u64(uint64_t num_nodes, uint64_t num_edges);
/* Compact endpoint columns with uint64_t edge IDs and counts. */
SpqrGraphFFI64* spqr_graph_new_split_edge_storage_u32(uint64_t num_nodes,
                                                    uint64_t num_edges);
uint32_t* spqr_graph_split_edge_storage_source_mut_u32(SpqrGraphFFI64* graph);
bool spqr_graph_allocate_split_edge_storage_target_u32(SpqrGraphFFI64* graph);
uint32_t* spqr_graph_split_edge_storage_target_mut_u32(SpqrGraphFFI64* graph);
SpqrGraphFFI64* spqr_graph_new_packed_edge_storage_u40(uint64_t num_nodes,
                                                       uint64_t num_edges);
SpqrGraphFFI64* spqr_graph_new_split_packed_edge_storage_u40(uint64_t num_nodes,
                                                             uint64_t num_edges);
uint64_t* spqr_graph_edge_storage_mut_u64(SpqrGraphFFI64* graph);
uint32_t* spqr_graph_packed_edge_storage_low_mut_u40(SpqrGraphFFI64* graph);
uint8_t* spqr_graph_packed_edge_storage_high_mut_u40(SpqrGraphFFI64* graph);
uint32_t* spqr_graph_split_packed_edge_storage_source_low_mut_u40(SpqrGraphFFI64* graph);
uint8_t* spqr_graph_split_packed_edge_storage_source_high_mut_u40(SpqrGraphFFI64* graph);
bool spqr_graph_allocate_split_packed_edge_storage_target_u40(SpqrGraphFFI64* graph);
uint32_t* spqr_graph_split_packed_edge_storage_target_low_mut_u40(SpqrGraphFFI64* graph);
uint8_t* spqr_graph_split_packed_edge_storage_target_high_mut_u40(SpqrGraphFFI64* graph);
bool spqr_graph_finalize_edge_storage_u64(SpqrGraphFFI64* graph);
void spqr_graph_free_u64(SpqrGraphFFI64* graph);
uint64_t spqr_graph_add_nodes_u64(SpqrGraphFFI64* graph, uint64_t count);
uint64_t spqr_graph_add_edge_u64(SpqrGraphFFI64* graph, uint64_t u, uint64_t v);
SpqrGraphFFI64* spqr_graph_from_arrays_u64(uint64_t num_nodes,
                                           const uint64_t* src,
                                           const uint64_t* dst,
                                           uint64_t num_edges);
void spqr_graph_release_adjacency_u64(SpqrGraphFFI64* graph);
uint64_t spqr_graph_num_nodes_u64(const SpqrGraphFFI64* graph);
uint64_t spqr_graph_num_edges_u64(const SpqrGraphFFI64* graph);
bool spqr_graph_copy_edges_u64(const SpqrGraphFFI64* graph,
                               uint64_t first_edge,
                               uint64_t* sources,
                               uint64_t* targets,
                               uint64_t count);
bool spqr_graph_packed_half_edges_u40(const SpqrGraphFFI64* graph,
                                      SpqrPackedU40Column64* out);
/* Borrowed columns contain spqr_graph_num_edges_u64(graph) entries. */
bool spqr_graph_split_edges_u32(const SpqrGraphFFI64* graph,
                                const uint32_t** source,
                                const uint32_t** target);
bool spqr_graph_split_packed_edges_u40(const SpqrGraphFFI64* graph,
                                       SpqrPackedU40Column64* source,
                                       SpqrPackedU40Column64* target);
uint64_t spqr_graph_edge_src_u64(const SpqrGraphFFI64* graph, uint64_t edge_id);
uint64_t spqr_graph_edge_dst_u64(const SpqrGraphFFI64* graph, uint64_t edge_id);
uint64_t spqr_graph_degree_u64(const SpqrGraphFFI64* graph, uint64_t node);
uint64_t spqr_graph_adj_cursor_u64(const SpqrGraphFFI64* graph, uint64_t node);
bool spqr_graph_adj_next_u64(const SpqrGraphFFI64* graph,
                             uint64_t cursor,
                             uint64_t* out_neighbor,
                             uint64_t* out_edge,
                             uint64_t* out_next_cursor);
typedef bool (*NeighborCallback64)(uint64_t neighbor_node, uint64_t edge_id, void* user_data);
void spqr_graph_for_each_neighbor_u64(const SpqrGraphFFI64* graph,
                                      uint64_t node,
                                      NeighborCallback64 callback,
                                      void* user_data);
uint64_t spqr_graph_neighbors_to_buffer_u64(const SpqrGraphFFI64* graph,
                                            uint64_t node,
                                            uint64_t* nodes_out,
                                            uint64_t* edges_out,
                                            uint64_t buffer_size);

// Wide BC tree. Node IDs are dense in [0, num_nodes); edge IDs are input positions.
// Call get_sizes first, then allocate block_count + 1 offsets and the flat arrays.
SpqrWideBCTreeFFI* spqr_wide_bc_tree_from_arrays_u64(uint64_t num_nodes,
                                                      const uint64_t* src,
                                                      const uint64_t* dst,
                                                      uint64_t num_edges);
SpqrWideBCTreeFFI* spqr_wide_bc_tree_from_arrays_ordered_u64(uint64_t num_nodes,
                                                              const uint64_t* src,
                                                              const uint64_t* dst,
                                                              uint64_t num_edges);
SpqrWideBCTreeFFI* spqr_wide_bc_tree_from_arrays_cyclic_u64(uint64_t num_nodes,
                                                             const uint64_t* src,
                                                             const uint64_t* dst,
                                                             uint64_t num_edges);
/* Only endpoints use u32; node/edge counts, input edge positions and all
 * returned BC-tree IDs retain the wide ABI. */
SpqrWideBCTreeFFI* spqr_wide_bc_tree_from_arrays_u32(uint64_t num_nodes,
                                                     const uint32_t* src,
                                                     const uint32_t* dst,
                                                     uint64_t num_edges);
SpqrWideBCTreeFFI* spqr_wide_bc_tree_from_arrays_ordered_u32(uint64_t num_nodes,
                                                             const uint32_t* src,
                                                             const uint32_t* dst,
                                                             uint64_t num_edges);
SpqrWideBCTreeFFI* spqr_wide_bc_tree_from_arrays_compact_u32(uint64_t num_nodes,
                                                             const uint32_t* src,
                                                             const uint32_t* dst,
                                                             uint64_t num_edges);
SpqrWideBCTreeFFI* spqr_wide_bc_tree_from_arrays_cyclic_compact_u32(
    uint64_t num_nodes,
    const uint32_t* src,
    const uint32_t* dst,
    uint64_t num_edges);
SpqrWideBCTreeFFI* spqr_wide_bc_tree_from_packed_arrays_u40(uint64_t num_nodes,
                                                            const uint32_t* src_low,
                                                            const uint8_t* src_high,
                                                            const uint32_t* dst_low,
                                                            const uint8_t* dst_high,
                                                            uint64_t num_edges);
SpqrWideBCTreeFFI* spqr_wide_bc_tree_from_packed_arrays_ordered_u40(
    uint64_t num_nodes,
    const uint32_t* src_low,
    const uint8_t* src_high,
    const uint32_t* dst_low,
    const uint8_t* dst_high,
    uint64_t num_edges);
SpqrWideBCTreeFFI* spqr_wide_bc_tree_from_packed_arrays_compact_u40(
    uint64_t num_nodes,
    const uint32_t* src_low,
    const uint8_t* src_high,
    const uint32_t* dst_low,
    const uint8_t* dst_high,
    uint64_t num_edges);
SpqrWideBCTreeFFI* spqr_wide_bc_tree_from_packed_arrays_cyclic_compact_u40(
    uint64_t num_nodes,
    const uint32_t* src_low,
    const uint8_t* src_high,
    const uint32_t* dst_low,
    const uint8_t* dst_high,
    uint64_t num_edges);
void spqr_wide_bc_tree_free_u64(SpqrWideBCTreeFFI* tree);
/* Invalidate all node/edge membership views after their final consumer.
 * Borrowed cut-vertex rows stay valid until the tree is freed. */
void spqr_wide_bc_tree_release_block_memberships_u64(SpqrWideBCTreeFFI* tree);
void spqr_wide_bc_tree_get_sizes_u64(const SpqrWideBCTreeFFI* tree,
                                     uint64_t* out_num_components,
                                     uint64_t* out_num_blocks,
                                     uint64_t* out_total_nodes,
                                     uint64_t* out_total_edges,
                                     uint64_t* out_num_cut_vertices);
uint64_t spqr_wide_bc_tree_identity_node_prefix_u64(const SpqrWideBCTreeFFI* tree);
uint64_t spqr_wide_bc_tree_identity_edge_prefix_u64(const SpqrWideBCTreeFFI* tree);
bool spqr_wide_bc_tree_is_biconnected_u64(const SpqrWideBCTreeFFI* tree);
bool spqr_wide_bc_tree_is_cut_vertex_u64(const SpqrWideBCTreeFFI* tree, uint64_t node);
bool spqr_wide_bc_tree_bulk_export_u64(const SpqrWideBCTreeFFI* tree,
                                       uint64_t* block_node_offsets,
                                       uint64_t* block_nodes,
                                       uint64_t* block_edge_offsets,
                                       uint64_t* block_edges,
                                       uint64_t* cut_vertices);
const uint64_t* spqr_wide_bc_tree_nodes_u64(const SpqrWideBCTreeFFI* tree,
                                            uint64_t* out_len);
const uint64_t* spqr_wide_bc_tree_edges_u64(const SpqrWideBCTreeFFI* tree,
                                            uint64_t* out_len);
bool spqr_wide_bc_tree_nodes_u40(const SpqrWideBCTreeFFI* tree,
                                 const uint32_t** out_low,
                                 const uint8_t** out_high,
                                 uint64_t* out_len);
bool spqr_wide_bc_tree_edges_u40(const SpqrWideBCTreeFFI* tree,
                                 const uint32_t** out_low,
                                 const uint8_t** out_high,
                                 uint64_t* out_len);
const uint64_t* spqr_wide_bc_tree_cut_vertices_u64(const SpqrWideBCTreeFFI* tree,
                                                   uint64_t* out_len);
SpqrResult64* spqr_build_u64(const SpqrGraphFFI64* graph);
SpqrResult64* spqr_build_u64_releasing(SpqrGraphFFI64* graph);
/* Stats keeps the original endpoints and canonical tree with an empty edge owner map. */
SpqrResult64* spqr_build_u64_stats_releasing(SpqrGraphFFI64* graph);
/* Stats consumes the graph's edge storage. The caller still frees the graph handle. */
SpqrResult64* spqr_build_u64_stats_consuming(SpqrGraphFFI64* graph);
SpqrPayloadResult64* spqr_build_u64_payload_releasing(SpqrGraphFFI64* graph);
/* Requires a biconnected graph without self-loops or parallel edges. */
SpqrPayloadResult64* spqr_build_u64_simple_payload_releasing(SpqrGraphFFI64* graph);
void spqr_payload_result_free_u64(SpqrPayloadResult64* result);
/* Always consumes a non-null result handle. Only writer_free may free the
 * returned exclusive owner. View pointers remain valid until that column is
 * released, or until the writer is freed. Obtain the view before any release.
 * Releases reject unknown, repeated, or out-of-order columns. Raw skeleton
 * fallback keeps all pair columns until decoding and releasing its records. */
SpqrPayloadWriter64* spqr_payload_result_into_writer_u64(SpqrPayloadResult64* result);
void spqr_payload_writer_free_u64(SpqrPayloadWriter64* writer);
bool spqr_payload_writer_view_u64(const SpqrPayloadWriter64* writer,
                                 SpqrPayloadWriterView64* out);
bool spqr_payload_writer_release_u64(SpqrPayloadWriter64* writer, uint32_t column);
bool spqr_payload_writer_copy_skeleton_edges_u64(const SpqrPayloadWriter64* writer,
                                                uint64_t first, SkeletonEdge64* out,
                                                uint64_t count);
bool spqr_payload_writer_copy_node_mapping_u64(const SpqrPayloadWriter64* writer,
                                              uint64_t first, uint64_t* out,
                                              uint64_t count);
const SpqrPayloadTree64* spqr_payload_result_tree_u64(const SpqrPayloadResult64* result);
bool spqr_payload_tree_columns_u64(const SpqrPayloadTree64* tree,
                                   SpqrPayloadTreeColumns64* out);
const SkeletonEdge64* spqr_payload_tree_skeleton_edges_u64(const SpqrPayloadTree64* tree);
bool spqr_payload_tree_packed_skeleton_u64(const SpqrPayloadTree64* tree,
                                           SpqrPackedSkeleton64* out);
bool spqr_payload_tree_copy_skeleton_edges_u64(const SpqrPayloadTree64* tree,
                                               uint64_t first,
                                               SkeletonEdge64* out,
                                               uint64_t count);
bool spqr_payload_tree_copy_node_mapping_u64(const SpqrPayloadTree64* tree,
                                             uint64_t first,
                                             uint64_t* out,
                                             uint64_t count);
bool spqr_payload_tree_node_mapping_u40(const SpqrPayloadTree64* tree,
                                        SpqrPackedU40Column64* out);
void spqr_result_free_u64(SpqrResult64* result);
/* Consuming copy support: drop one developed-tree column after copying it.
 * 0 types 1 parents 2 child offsets 3 children 4 skeleton offsets
 * 5 skeleton edges 6 mapping offsets 7 mapping 8 skeleton node counts
 * 9 edge owners 10 min real per node 11 self loops. */
bool spqr_result_release_tree_column_u64(SpqrResult64* result, uint32_t column);
const SpqrTree64* spqr_result_tree_u64(const SpqrResult64* result);
const uint64_t* spqr_result_self_loops_u64(const SpqrResult64* result, uint64_t* out_len);

uint64_t spqr_tree_len_u64(const SpqrTree64* tree);
uint64_t spqr_tree_root_u64(const SpqrTree64* tree);
uint8_t spqr_tree_node_type_u64(const SpqrTree64* tree, uint64_t node_id);
uint64_t spqr_tree_node_parent_u64(const SpqrTree64* tree, uint64_t node_id);
uint64_t spqr_tree_node_children_copy_u64(const SpqrTree64* tree,
                                          uint64_t node_id,
                                          uint64_t* out_children,
                                          uint64_t out_capacity);
uint64_t spqr_tree_skeleton_num_edges_u64(const SpqrTree64* tree, uint64_t node_id);
uint64_t spqr_tree_skeleton_num_nodes_u64(const SpqrTree64* tree, uint64_t node_id);
void spqr_tree_skeleton_poles_u64(const SpqrTree64* tree,
                                  uint64_t node_id,
                                  uint64_t* pole1,
                                  uint64_t* pole2);
void spqr_tree_skeleton_edge_u64(const SpqrTree64* tree,
                                 uint64_t node_id,
                                 uint64_t edge_idx,
                                 SkeletonEdgeInfo64* out);
uint64_t spqr_tree_skeleton_original_node_u64(const SpqrTree64* tree,
                                              uint64_t tree_node_id,
                                              uint64_t local_node);
uint64_t spqr_tree_node_of_edge_u64(const SpqrTree64* tree, uint64_t edge_id);
uint64_t spqr_tree_edge_mapping_copy_u64(const SpqrTree64* tree,
                                         uint64_t* out_tree_nodes,
                                         uint64_t out_capacity);
const uint64_t* spqr_tree_edge_mapping_raw_u64(const SpqrTree64* tree, uint64_t* out_len);
void spqr_tree_edge_mapping_bulk_u64(const SpqrTree64* tree,
                                     uint64_t num_edges,
                                     uint64_t* out_tree_nodes);
void spqr_tree_normalize_u64(SpqrTree64* tree);
void spqr_tree_compact_u64(SpqrTree64* tree);
void spqr_tree_count_by_type_u64(const SpqrTree64* tree,
                                 uint64_t* s_count,
                                 uint64_t* p_count,
                                 uint64_t* r_count);
void spqr_tree_get_sizes_u64(const SpqrTree64* tree,
                             uint64_t* out_num_nodes,
                             uint64_t* out_total_children,
                             uint64_t* out_total_skeleton_edges);
void spqr_tree_bulk_export_u64(const SpqrTree64* tree,
                               uint8_t* node_types,
                               uint64_t* node_parents,
                               uint64_t* children_offsets,
                               uint64_t* children,
                               uint64_t* skeleton_offsets,
                               uint64_t* skeleton_src,
                               uint64_t* skeleton_dst,
                               uint64_t* skeleton_real_edge,
                               uint8_t* skeleton_is_virtual);
void spqr_tree_bulk_export_node_mapping_u64(const SpqrTree64* tree,
                                            uint64_t* node_mapping_offsets,
                                            uint64_t* node_mapping);
void spqr_tree_info_u64(const SpqrTree64* tree, uint64_t* out_num_nodes, uint64_t* out_root);
const uint8_t* spqr_tree_node_types_raw_u64(const SpqrTree64* tree);
const uint64_t* spqr_tree_node_parents_raw_u64(const SpqrTree64* tree);
const uint64_t* spqr_tree_children_offsets_raw_u64(const SpqrTree64* tree);
const uint64_t* spqr_tree_children_raw_u64(const SpqrTree64* tree, uint64_t* out_len);
const uint64_t* spqr_tree_skeleton_offsets_raw_u64(const SpqrTree64* tree);
const SkeletonEdge64* spqr_tree_skeleton_edges_raw_u64(const SpqrTree64* tree, uint64_t* out_len);
void spqr_tree_node_mapping_raw_u64(const SpqrTree64* tree,
                                    const uint64_t** out_offsets,
                                    const uint64_t** out_mapping,
                                    uint64_t* out_mapping_len);
const uint64_t* spqr_tree_skeleton_num_nodes_raw_u64(const SpqrTree64* tree);

SpqrGraphFFI* spqr_graph_new(uint32_t node_capacity, uint32_t edge_capacity);
void spqr_graph_free(SpqrGraphFFI* graph);

uint64_t spqr_get_fast_cycle_hits(void);
uint64_t spqr_get_fast_cycle_calls(void);

void spqr_set_canonicalize_root_enabled(uint8_t enabled);
uint8_t spqr_get_canonicalize_root_enabled(void);
bool spqr_set_thread_count(uint32_t threads);

// returns ID of first added node
uint32_t spqr_graph_add_nodes(SpqrGraphFFI* graph, uint32_t count);
uint32_t spqr_graph_add_edge(SpqrGraphFFI* graph, uint32_t u, uint32_t v);

// edges array contains pairs like: [u0, v0, u1, v1, ..]
void spqr_graph_add_edges_batch(SpqrGraphFFI* graph, const uint32_t* edges, uint32_t count);
SpqrGraphFFI* spqr_graph_from_edges(uint32_t num_nodes, const uint32_t* edges, uint32_t num_edges);

SpqrGraphFFI* spqr_graph_from_arrays(uint32_t num_nodes,
                              const uint32_t* src,
                              const uint32_t* dst,
                              uint32_t num_edges);

uint32_t spqr_graph_num_nodes(const SpqrGraphFFI* graph);
uint32_t spqr_graph_num_edges(const SpqrGraphFFI* graph);
uint32_t spqr_graph_edge_src(const SpqrGraphFFI* graph, uint32_t edge_id);
uint32_t spqr_graph_edge_dst(const SpqrGraphFFI* graph, uint32_t edge_id);
bool spqr_graph_copy_edge_endpoints(const SpqrGraphFFI* graph,
                                    const uint32_t* edge_ids,
                                    uint32_t count,
                                    uint32_t* out_src,
                                    uint32_t* out_dst);
uint32_t spqr_graph_degree(const SpqrGraphFFI* graph, uint32_t node);

uint32_t spqr_graph_adj_cursor(const SpqrGraphFFI* graph, uint32_t node);
bool spqr_graph_adj_next(const SpqrGraphFFI* graph,
                         uint32_t cursor,
                         uint32_t* out_neighbor,
                         uint32_t* out_edge,
                         uint32_t* out_next_cursor);

typedef bool (*NeighborCallback)(uint32_t neighbor_node, uint32_t edge_id, void* user_data);

void spqr_graph_for_each_neighbor(const SpqrGraphFFI* graph,
                                  uint32_t node,
                                  NeighborCallback callback,
                                  void* user_data);

uint32_t spqr_graph_neighbors_to_buffer(const SpqrGraphFFI* graph,
                                        uint32_t node,
                                        uint32_t* nodes_out,
                                        uint32_t* edges_out,
                                        uint32_t buffer_size);

// CC

SpqrCCResult* spqr_connected_components(const SpqrGraphFFI* graph);
void spqr_cc_free(SpqrCCResult* cc);
uint32_t spqr_cc_count(const SpqrCCResult* cc);
uint32_t spqr_cc_component_of(const SpqrCCResult* cc, uint32_t node);

// raw pointer, valid until cc freed
const uint32_t* spqr_cc_components_raw(const SpqrCCResult* cc, uint32_t* out_len);

uint32_t spqr_cc_count_in(const SpqrCCResult* cc, uint32_t component_id);

typedef bool (*NodeCallback)(uint32_t node_id, void* user_data);

void spqr_cc_for_each_in(const SpqrCCResult* cc,
                         uint32_t component_id,
                         NodeCallback callback,
                         void* user_data);

// BC tree
SpqrBCTreeFFI* spqr_bc_tree_build(const SpqrGraphFFI* graph);
void spqr_bc_tree_free(SpqrBCTreeFFI* bc);

uint32_t spqr_bc_num_blocks(const SpqrBCTreeFFI* bc);
uint32_t spqr_bc_num_cut_vertices(const SpqrBCTreeFFI* bc);
bool spqr_bc_is_biconnected(const SpqrBCTreeFFI* bc);  // single block, no cut vertices
bool spqr_bc_is_cut_vertex(const SpqrBCTreeFFI* bc, uint32_t node);

const uint32_t* spqr_bc_block_nodes(const SpqrBCTreeFFI* bc, uint32_t block_idx, uint32_t* out_len);
const uint32_t* spqr_bc_block_edges(const SpqrBCTreeFFI* bc, uint32_t block_idx, uint32_t* out_len);
const uint32_t* spqr_bc_cut_vertices(const SpqrBCTreeFFI* bc, uint32_t* out_len);

typedef struct {
	uint32_t node_start;
	uint32_t node_count;
	uint32_t edge_start;
	uint32_t edge_count;
} BCBlock;

// zero copy access to internal arrays
const BCBlock* spqr_bc_blocks_raw(const SpqrBCTreeFFI* bc, uint32_t* out_num_blocks);
const uint32_t* spqr_bc_nodes_flat_raw(const SpqrBCTreeFFI* bc, uint32_t* out_len);
const uint32_t* spqr_bc_edges_flat_raw(const SpqrBCTreeFFI* bc, uint32_t* out_len);

void spqr_bc_get_sizes(const SpqrBCTreeFFI* bc,
                       uint32_t* out_num_blocks,
                       uint32_t* out_total_nodes,
                       uint32_t* out_total_edges);

// copies data (use raw functions above if you don't need owned copies)
void spqr_bc_bulk_export(const SpqrBCTreeFFI* bc,
                         uint32_t* block_node_offsets,
                         uint32_t* block_nodes,
                         uint32_t* block_edge_offsets,
                         uint32_t* block_edges);

// SPQR tree

SpqrResult* spqr_build(const SpqrGraphFFI* graph);  // graph should be biconnected
// takes the graph and frees its adjacency while solving
// afterwards only endpoints, counts and spqr_graph_free may be used
SpqrResult* spqr_build_releasing(SpqrGraphFFI* graph);
SpqrResult* spqr_build_no_multi_edges(const SpqrGraphFFI* graph);  // graph already has no parallel edges
void spqr_result_free(SpqrResult* result);

const SpqrTree* spqr_result_tree(const SpqrResult* result);
const uint32_t* spqr_result_self_loops(const SpqrResult* result, uint32_t* out_len);

uint32_t spqr_tree_len(const SpqrTree* tree);
uint32_t spqr_tree_root(const SpqrTree* tree);

// returns SPQR_NODE_TYPE_S/P/R
uint8_t spqr_tree_node_type(const SpqrTree* tree, uint32_t node_id);

// SPQR_INVALID if root
uint32_t spqr_tree_node_parent(const SpqrTree* tree, uint32_t node_id);

const uint32_t* spqr_tree_node_children(const SpqrTree* tree,
                                        uint32_t node_id,
                                        uint32_t* out_len);

uint32_t spqr_tree_skeleton_num_edges(const SpqrTree* tree, uint32_t node_id);
uint32_t spqr_tree_skeleton_num_nodes(const SpqrTree* tree, uint32_t node_id);

// poles = separation pair (original node IDs)
void spqr_tree_skeleton_poles(const SpqrTree* tree,
                              uint32_t node_id,
                              uint32_t* pole1,
                              uint32_t* pole2);

void spqr_tree_skeleton_edge(const SpqrTree* tree,
                             uint32_t node_id,
                             uint32_t edge_idx,
                             SkeletonEdgeInfo* out);

uint32_t spqr_tree_skeleton_original_node(const SpqrTree* tree,
                                          uint32_t tree_node_id,
                                          uint32_t local_node);

uint32_t spqr_tree_node_of_edge(const SpqrTree* tree, uint32_t edge_id);

// result[edge_id] = tree_node_id, SPQR_INVALID for self-loops
const uint32_t* spqr_tree_edge_mapping_raw(const SpqrTree* tree, uint32_t* out_len);

void spqr_tree_edge_mapping_bulk(const SpqrTree* tree,
                                 uint32_t num_edges,
                                 uint32_t* out_tree_nodes);

void spqr_tree_normalize(SpqrTree* tree); // merge adjacent S-S and P-P
void spqr_tree_compact(SpqrTree* tree); // call after normalize()

void spqr_tree_count_by_type(const SpqrTree* tree,
                             uint32_t* s_count,
                             uint32_t* p_count,
                             uint32_t* r_count);

/* call get_sizes first to know how much to allocate */

void spqr_tree_get_sizes(const SpqrTree* tree,
                         uint32_t* out_num_nodes,
                         uint32_t* out_total_children,
                         uint32_t* out_total_skeleton_edges);

void spqr_tree_bulk_export(const SpqrTree* tree,
                           uint8_t* node_types,
                           uint32_t* node_parents,
                           uint32_t* children_offsets,     // CSR
                           uint32_t* children,
                           uint32_t* skeleton_offsets,     // CSR
                           uint32_t* skeleton_src,
                           uint32_t* skeleton_dst,
                           uint32_t* skeleton_real_edge,
                           uint8_t* skeleton_is_virtual);

void spqr_tree_bulk_export_node_mapping(const SpqrTree* tree,
                                        uint32_t* node_mapping_offsets,
                                        uint32_t* node_mapping);

/*
 * Zero-copy access to internal flat arrays.
 * Pointers valid until tree is free
 */

void spqr_tree_info(const SpqrTree* tree, uint32_t* out_num_nodes, uint32_t* out_root);

const uint8_t* spqr_tree_node_types_raw(const SpqrTree* tree);
const uint32_t* spqr_tree_node_parents_raw(const SpqrTree* tree);
const uint32_t* spqr_tree_children_offsets_raw(const SpqrTree* tree);
const uint32_t* spqr_tree_children_raw(const SpqrTree* tree, uint32_t* out_len);
const uint32_t* spqr_tree_skeleton_offsets_raw(const SpqrTree* tree);
const SkeletonEdge* spqr_tree_skeleton_edges_raw(const SpqrTree* tree, uint32_t* out_len);

void spqr_tree_node_mapping_raw(const SpqrTree* tree,
                                const uint32_t** out_offsets,
                                const uint32_t** out_mapping,
                                uint32_t* out_mapping_len);

const uint32_t* spqr_tree_skeleton_num_nodes_raw(const SpqrTree* tree);

char* spqr_format_to_string(const SpqrGraphFFI* graph, const SpqrResult* result);
void spqr_string_free(char* s);

#ifdef __cplusplus
}

#include <memory>
#include <stdexcept>

namespace spqr_ffi {

struct GraphDeleter { void operator()(SpqrGraphFFI* p) const { spqr_graph_free(p); } };
struct CCResultDeleter { void operator()(SpqrCCResult* p) const { spqr_cc_free(p); } };
struct BCTreeDeleter { void operator()(SpqrBCTreeFFI* p) const { spqr_bc_tree_free(p); } };
struct SpqrResultDeleter { void operator()(SpqrResult* p) const { spqr_result_free(p); } };
struct StringDeleter { void operator()(char* p) const { spqr_string_free(p); } };

using GraphPtr = std::unique_ptr<SpqrGraphFFI, GraphDeleter>;
using CCResultPtr = std::unique_ptr<SpqrCCResult, CCResultDeleter>;
using BCTreePtr = std::unique_ptr<SpqrBCTreeFFI, BCTreeDeleter>;
using SpqrResultPtr = std::unique_ptr<SpqrResult, SpqrResultDeleter>;
using StringPtr = std::unique_ptr<char, StringDeleter>;

inline GraphPtr make_graph(uint32_t node_capacity=0, uint32_t edge_capacity=0) {
    return GraphPtr(spqr_graph_new(node_capacity, edge_capacity));
}
inline SpqrResultPtr build_spqr(const SpqrGraphFFI* graph) {
    return SpqrResultPtr(spqr_build(graph));
}
inline SpqrResultPtr build_spqr_no_multi_edges(const SpqrGraphFFI* graph) {
    return SpqrResultPtr(spqr_build_no_multi_edges(graph));
}
inline BCTreePtr build_bc_tree(const SpqrGraphFFI* graph) {
    return BCTreePtr(spqr_bc_tree_build(graph));
}
inline CCResultPtr compute_cc(const SpqrGraphFFI* graph) {
    return CCResultPtr(spqr_connected_components(graph));
}

}

#endif
#endif
