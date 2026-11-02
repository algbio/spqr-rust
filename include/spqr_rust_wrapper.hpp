/**
 * @file spqr_rust_wrapper.hpp
 * @brief C++ wrapper
 */

#ifndef SPQR_RUST_WRAPPER_HPP
#define SPQR_RUST_WRAPPER_HPP

#include "spqr_tree.h"
#include "sp_compress.h"
#include <vector>
#include <memory>
#include <stdexcept>
#include <string>
#include <functional>
#include <cstring>

namespace spqr_rust {

using node = uint32_t;
using edge = uint32_t;
using tree_node = uint32_t;

constexpr node INVALID_NODE = SPQR_INVALID;
constexpr edge INVALID_EDGE = SPQR_INVALID;
constexpr tree_node INVALID_TREE_NODE = SPQR_INVALID;

class RustGraph;
class RustSPQRTree;
class RustBCTree;
class RustConnectedComponents;

class RustGraph {
public:
    RustGraph(uint32_t nodeCapacity = 0, uint32_t edgeCapacity = 0)
        : ptr_(spqr_graph_new(nodeCapacity, edgeCapacity)) {
        if (!ptr_) throw std::bad_alloc();
    }

    static RustGraph fromRaw(SpqrGraphFFI* ptr) {
        RustGraph g;
        spqr_graph_free(g.ptr_);
        g.ptr_ = ptr;
        return g;
    }

    static RustGraph fromEdges(uint32_t numNodes, const uint32_t* edges, uint32_t numEdges) {
        SpqrGraphFFI* g = spqr_graph_from_edges(numNodes, edges, numEdges);
        if (!g) throw std::bad_alloc();
        return fromRaw(g);
    }

    static RustGraph fromArrays(uint32_t numNodes, const node* src, 
                                 const node* dst, uint32_t numEdges) {
        SpqrGraphFFI* g = spqr_graph_from_arrays(numNodes, src, dst, numEdges);
        if (!g) throw std::bad_alloc();
        return fromRaw(g);
    }

    static RustGraph fromVectors(const std::vector<node>& src,
                                  const std::vector<node>& dst,
                                  uint32_t numNodes) {
        if (src.size() != dst.size()) throw std::invalid_argument("src and dst must have same size");
        return fromArrays(numNodes, src.data(), dst.data(), static_cast<uint32_t>(src.size()));
    }

    ~RustGraph() {
        if (ptr_) spqr_graph_free(ptr_);
    }

    RustGraph(RustGraph&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }
    RustGraph& operator=(RustGraph&& other) noexcept {
        if (this != &other) {
            if (ptr_) spqr_graph_free(ptr_);
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
        }
        return *this;
    }
    RustGraph(const RustGraph&) = delete;
    RustGraph& operator=(const RustGraph&) = delete;

    node addNodes(uint32_t count) {
        return spqr_graph_add_nodes(ptr_, count);
    }
    
    node addNode() {
        return spqr_graph_add_nodes(ptr_, 1);
    }

    edge addEdge(node u, node v) {
        return spqr_graph_add_edge(ptr_, u, v);
    }

    void addEdgesBatch(const std::vector<std::pair<node, node>>& edges) {
        static_assert(sizeof(std::pair<node, node>) == 2 * sizeof(uint32_t),
                      "pair layout must be compact");
        spqr_graph_add_edges_batch(ptr_, 
            reinterpret_cast<const uint32_t*>(edges.data()), 
            static_cast<uint32_t>(edges.size()));
    }

    void addEdgesBatchFlat(const uint32_t* edges, uint32_t count) {
        spqr_graph_add_edges_batch(ptr_, edges, count);
    }

    void addEdgesBatchArrays(const node* src, const node* dst, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            spqr_graph_add_edge(ptr_, src[i], dst[i]);
        }
    }

    uint32_t numNodes() const { return spqr_graph_num_nodes(ptr_); }
    uint32_t numEdges() const { return spqr_graph_num_edges(ptr_); }
    node edgeSrc(edge e) const { return spqr_graph_edge_src(ptr_, e); }
    node edgeDst(edge e) const { return spqr_graph_edge_dst(ptr_, e); }
    uint32_t degree(node v) const { return spqr_graph_degree(ptr_, v); }
    
    // Compute outdeg/indeg by counting (O(degree) per call)
    uint32_t outdeg(node v) const {
        uint32_t count = 0;
        uint32_t cursor = spqr_graph_adj_cursor(ptr_, v);
        node neighbor;
        edge e;
        uint32_t next;
        while (spqr_graph_adj_next(ptr_, cursor, &neighbor, &e, &next)) {
            if (spqr_graph_edge_src(ptr_, e) == v) ++count;
            cursor = next;
        }
        return count;
    }
    
    uint32_t indeg(node v) const {
        uint32_t count = 0;
        uint32_t cursor = spqr_graph_adj_cursor(ptr_, v);
        node neighbor;
        edge e;
        uint32_t next;
        while (spqr_graph_adj_next(ptr_, cursor, &neighbor, &e, &next)) {
            if (spqr_graph_edge_dst(ptr_, e) == v) ++count;
            cursor = next;
        }
        return count;
    }

    uint32_t adjCursor(node v) const {
        return spqr_graph_adj_cursor(ptr_, v);
    }

    bool adjNext(uint32_t cursor, node& neighbor, edge& e, uint32_t& nextCursor) const {
        return spqr_graph_adj_next(ptr_, cursor, &neighbor, &e, &nextCursor);
    }

    template<typename F>
    void forEachNeighbor(node v, F&& callback) const {
        uint32_t cursor = spqr_graph_adj_cursor(ptr_, v);
        node neighbor;
        edge e;
        uint32_t next;
        while (spqr_graph_adj_next(ptr_, cursor, &neighbor, &e, &next)) {
            callback(neighbor, e);
            cursor = next;
        }
    }

    SpqrGraphFFI* raw() { return ptr_; }
    const SpqrGraphFFI* raw() const { return ptr_; }

private:
    SpqrGraphFFI* ptr_;
};

/**
 * @brief SPQR node type enum
 */
enum class SPQRNodeType : uint8_t {
    S = SPQR_NODE_TYPE_S,// S
    P = SPQR_NODE_TYPE_P,// P
    R = SPQR_NODE_TYPE_R// R
};


class RustSPQRResult {
public:
    // Takes over a Rust result that already holds the full tree
    explicit RustSPQRResult(SpqrResult* owned_result)
        : result_(owned_result) {
        if (!result_) throw std::runtime_error("Cannot adopt a null SPQR result");
    }

    explicit RustSPQRResult(const RustGraph& graph)
        : RustSPQRResult(graph, false) {}

    RustSPQRResult(const RustGraph& graph, bool graph_has_no_parallel_edges)
        : result_(graph_has_no_parallel_edges
              ? spqr_build_no_multi_edges(graph.raw())
              : spqr_build(graph.raw())) {
        if (!result_) throw std::runtime_error("Failed to build SPQR tree");
    }

    RustSPQRResult(uint32_t n_nodes,
                   const SpCompressInputEdge* edges,
                   uint32_t edges_len,
                   uint32_t max_original_edge_id,
                   const uint8_t* contractible,
                   uint32_t contractible_len)
        : result_(sp_compress_reconstruct_ffi(
              n_nodes, edges, edges_len, max_original_edge_id, contractible, contractible_len)) {
        if (!result_) {
            throw std::runtime_error("sp_compress_reconstruct_ffi failed");
        }
    }

    RustSPQRResult(const RustGraph& graph,
                   const uint8_t* contractible,
                   uint32_t contractible_len)
        : result_(sp_compress_reconstruct_graph_ffi(
              graph.raw(), contractible, contractible_len)) {
        if (!result_) {
            throw std::runtime_error("sp_compress_reconstruct_graph_ffi failed");
        }
    }

    RustSPQRResult(const RustGraph& graph,
                   const uint8_t* contractible,
                   uint32_t contractible_len,
                   SpCompressStats* out_stats,
                   SpCompressTimings* out_timings)
        : result_(out_timings
              ? sp_compress_reconstruct_graph_with_timings_ffi(
                    graph.raw(), contractible, contractible_len,
                    out_stats, out_timings)
              : sp_compress_reconstruct_graph_with_stats_ffi(
                    graph.raw(), contractible, contractible_len, out_stats)) {
        if (!result_) {
            throw std::runtime_error(
                "sp_compress_reconstruct_graph_with_timings_ffi failed");
        }
    }

    RustSPQRResult(uint32_t n_nodes,
                   const SpCompressInputEdge* edges,
                   uint32_t edges_len,
                   uint32_t max_original_edge_id,
                   const uint8_t* contractible,
                   uint32_t contractible_len,
                   SpCompressStats* out_stats,
                   SpCompressTimings* out_timings)
        : result_(sp_compress_reconstruct_with_timings_ffi(
              n_nodes, edges, edges_len, max_original_edge_id,
              contractible, contractible_len, out_stats, out_timings)) {
        if (!result_) {
            throw std::runtime_error("sp_compress_reconstruct_with_timings_ffi failed");
        }
    }

    ~RustSPQRResult() {
        if (result_) spqr_result_free(result_);
    }

    RustSPQRResult(RustSPQRResult&& other) noexcept : result_(other.result_) { other.result_ = nullptr; }
    RustSPQRResult& operator=(RustSPQRResult&&) = delete;
    RustSPQRResult(const RustSPQRResult&) = delete;
    RustSPQRResult& operator=(const RustSPQRResult&) = delete;

    const SpqrTree* tree() const { return spqr_result_tree(result_); }

    std::vector<edge> selfLoops() const {
        uint32_t len;
        const uint32_t* data = spqr_result_self_loops(result_, &len);
        return std::vector<edge>(data, data + len);
    }

    uint32_t treeLen() const { return spqr_tree_len(tree()); }
    tree_node treeRoot() const { return spqr_tree_root(tree()); }

    SPQRNodeType nodeType(tree_node tn) const {
        return static_cast<SPQRNodeType>(spqr_tree_node_type(tree(), tn));
    }

    tree_node nodeParent(tree_node tn) const {
        return spqr_tree_node_parent(tree(), tn);
    }

    std::vector<tree_node> nodeChildren(tree_node tn) const {
        uint32_t len;
        const uint32_t* data = spqr_tree_node_children(tree(), tn, &len);
        return std::vector<tree_node>(data, data + len);
    }

    uint32_t skeletonNumEdges(tree_node tn) const {
        return spqr_tree_skeleton_num_edges(tree(), tn);
    }

    uint32_t skeletonNumNodes(tree_node tn) const {
        return spqr_tree_skeleton_num_nodes(tree(), tn);
    }

    std::pair<node, node> skeletonPoles(tree_node tn) const {
        node p1, p2;
        spqr_tree_skeleton_poles(tree(), tn, &p1, &p2);
        return {p1, p2};
    }

    SkeletonEdgeInfo skeletonEdge(tree_node tn, uint32_t edgeIdx) const {
        SkeletonEdgeInfo info;
        spqr_tree_skeleton_edge(tree(), tn, edgeIdx, &info);
        return info;
    }

    node skeletonOriginalNode(tree_node tn, uint32_t localNode) const {
        return spqr_tree_skeleton_original_node(tree(), tn, localNode);
    }

    tree_node nodeOfEdge(edge e) const {
        return spqr_tree_node_of_edge(tree(), e);
    }

    void countByType(uint32_t& sCount, uint32_t& pCount, uint32_t& rCount) const {
        spqr_tree_count_by_type(tree(), &sCount, &pCount, &rCount);
    }

    std::string toFormatString(const RustGraph& graph) const {
        char* s = spqr_format_to_string(graph.raw(), result_);
        if (!s) return "";
        std::string result(s);
        spqr_string_free(s);
        return result;
    }

private:
    SpqrResult* result_;
};


class SPQRTreeExport {
public:
    explicit SPQRTreeExport(const RustSPQRResult& result) {
        const SpqrTree* tree = result.tree();
        
        uint32_t totalChildren, totalSkelEdges;
        spqr_tree_get_sizes(tree, &numNodes_, &totalChildren, &totalSkelEdges);
        
        nodeTypes.resize(numNodes_);
        nodeParents.resize(numNodes_);
        childrenOffsets.resize(numNodes_ + 1);
        children.resize(totalChildren);
        skeletonOffsets.resize(numNodes_ + 1);
        skeletonSrc.resize(totalSkelEdges);
        skeletonDst.resize(totalSkelEdges);
        skeletonRealEdge.resize(totalSkelEdges);
        skeletonIsVirtual.resize(totalSkelEdges);
        
        spqr_tree_bulk_export(tree,
            nodeTypes.data(),
            nodeParents.data(),
            childrenOffsets.data(),
            children.data(),
            skeletonOffsets.data(),
            skeletonSrc.data(),
            skeletonDst.data(),
            skeletonRealEdge.data(),
            skeletonIsVirtual.data());
    }
    
    SPQRTreeExport(SPQRTreeExport&&) = default;
    SPQRTreeExport& operator=(SPQRTreeExport&&) = default;
    SPQRTreeExport(const SPQRTreeExport&) = delete;
    SPQRTreeExport& operator=(const SPQRTreeExport&) = delete;
    
    uint32_t numNodes() const { return numNodes_; }
    
    uint8_t nodeType(uint32_t i) const { return nodeTypes[i]; }
    uint32_t nodeParent(uint32_t i) const { return nodeParents[i]; }
    
    uint32_t childrenBegin(uint32_t i) const { return childrenOffsets[i]; }
    uint32_t childrenEnd(uint32_t i) const { return childrenOffsets[i + 1]; }
    uint32_t numChildren(uint32_t i) const { return childrenEnd(i) - childrenBegin(i); }
    
    uint32_t skeletonBegin(uint32_t i) const { return skeletonOffsets[i]; }
    uint32_t skeletonEnd(uint32_t i) const { return skeletonOffsets[i + 1]; }
    uint32_t numSkeletonEdges(uint32_t i) const { return skeletonEnd(i) - skeletonBegin(i); }
    
    static std::vector<uint32_t> exportEdgeMapping(const RustSPQRResult& result, uint32_t numEdges) {
        std::vector<uint32_t> mapping(numEdges);
        spqr_tree_edge_mapping_bulk(result.tree(), numEdges, mapping.data());
        return mapping;
    }

    static std::pair<const uint32_t*, uint32_t> edgeMappingZeroCopy(const RustSPQRResult& result) {
        uint32_t len;
        const uint32_t* ptr = spqr_tree_edge_mapping_raw(result.tree(), &len);
        return {ptr, len};
    }
    
    std::vector<uint8_t> nodeTypes;
    std::vector<uint32_t> nodeParents;
    std::vector<uint32_t> childrenOffsets;
    std::vector<uint32_t> children;
    std::vector<uint32_t> skeletonOffsets;
    std::vector<uint32_t> skeletonSrc;
    std::vector<uint32_t> skeletonDst;
    std::vector<uint32_t> skeletonRealEdge;
    std::vector<uint8_t> skeletonIsVirtual;
    
private:
    uint32_t numNodes_;
};


// scratch space kept by the caller. Reuse it across blocks to skip an allocation per tree
struct TwinPoleValidationScratch {
    std::vector<uint8_t> parentState;
    std::vector<uint32_t> parentPath;
    std::vector<uint8_t> seen;

    void reset(uint32_t treeNodes) {
        parentState.assign(treeNodes, 0);
        parentPath.clear();
        if (parentPath.capacity() < treeNodes) {
            parentPath.reserve(treeNodes);
        }
        seen.assign(treeNodes, 0);
    }
};

class SpqrTreeFlatView {
public:
    const void* indexedSkeletonEdges = nullptr;
    SkeletonEdge (*readSkeletonEdge)(const void*, uint32_t) = nullptr;
    // Fixed size edge records with source, target, edge data, virtual id and twin index.
    // Inline reads skip the callback when only one field is needed
    const uint8_t* packedSkeletonEdges = nullptr;
    bool hasSkeletonEdges() const noexcept {
        return skeletonEdges != nullptr || packedSkeletonEdges != nullptr ||
               (indexedSkeletonEdges && readSkeletonEdge);
    }
    SkeletonEdge skeletonEdge(uint32_t index) const {
        if (index >= numSkeletonEdges || !hasSkeletonEdges())
            throw std::out_of_range("SPQR indexed skeleton edge");
        if (skeletonEdges) return skeletonEdges[index];
        if (packedSkeletonEdges) {
            uint32_t words[5];
            std::memcpy(words, packedSkeletonEdges + uint64_t{index} * 20u, sizeof(words));
            const uint32_t virtualMask = 0u - (words[2] >> 31u);
            return {words[0], words[1], words[2] | virtualMask, words[3],
                    (words[2] & 0x7fffffffu) | ~virtualMask, words[4]};
        }
        return readSkeletonEdge(indexedSkeletonEdges, index);
    }
    SpqrTreeFlatView()
        : numNodes(0),
          root(INVALID_TREE_NODE),
          nodeTypes(nullptr),
          nodeParents(nullptr),
          childrenOffsets(nullptr),
          children(nullptr),
          numChildren(0),
          skeletonOffsets(nullptr),
          skeletonEdges(nullptr),
          numSkeletonEdges(0),
          skeletonNumNodes(nullptr),
          nodeMappingOffsets(nullptr),
          nodeMapping(nullptr),
          numNodeMapping(0),
          edgeToTreeNode(nullptr),
          numEdges(0),
          tree_(nullptr) {}

    explicit SpqrTreeFlatView(const RustSPQRResult& result)
        : tree_(result.tree()) {
        if (!tree_) throw std::runtime_error("No SPQR tree in result");
        
        spqr_tree_info(tree_, &numNodes, &root);
        
        nodeTypes = spqr_tree_node_types_raw(tree_);
        nodeParents = spqr_tree_node_parents_raw(tree_);
        childrenOffsets = spqr_tree_children_offsets_raw(tree_);
        children = spqr_tree_children_raw(tree_, &numChildren);
        skeletonOffsets = spqr_tree_skeleton_offsets_raw(tree_);
        skeletonEdges = spqr_tree_skeleton_edges_raw(tree_, &numSkeletonEdges);
        spqr_tree_node_mapping_raw(tree_, &nodeMappingOffsets, &nodeMapping, &numNodeMapping);
        skeletonNumNodes = spqr_tree_skeleton_num_nodes_raw(tree_);

        edgeToTreeNode = spqr_tree_edge_mapping_raw(tree_, &numEdges);
    }

    SpqrTreeFlatView(uint32_t num_nodes,
                     uint32_t root_node,
                     const uint8_t* node_types,
                     const uint32_t* node_parents,
                     const uint32_t* children_offsets,
                     const uint32_t* children_ptr,
                     uint32_t children_len,
                     const uint32_t* skeleton_offsets,
                     const SkeletonEdge* skeleton_edges,
                     uint32_t skeleton_edges_len,
                     const uint32_t* skeleton_num_nodes,
                     const uint32_t* node_mapping_offsets,
                     const uint32_t* node_mapping,
                     uint32_t node_mapping_len,
                     const uint32_t* edge_to_tree_node,
                     uint32_t edge_to_tree_node_len)
        : numNodes(num_nodes),
          root(root_node),
          nodeTypes(node_types),
          nodeParents(node_parents),
          childrenOffsets(children_offsets),
          children(children_ptr),
          numChildren(children_len),
          skeletonOffsets(skeleton_offsets),
          skeletonEdges(skeleton_edges),
          numSkeletonEdges(skeleton_edges_len),
          skeletonNumNodes(skeleton_num_nodes),
          nodeMappingOffsets(node_mapping_offsets),
          nodeMapping(node_mapping),
          numNodeMapping(node_mapping_len),
          edgeToTreeNode(edge_to_tree_node),
          numEdges(edge_to_tree_node_len),
          tree_(nullptr) {}
    
    ~SpqrTreeFlatView() = default;
    
    SpqrTreeFlatView(SpqrTreeFlatView&& other) noexcept = default;
    SpqrTreeFlatView(const SpqrTreeFlatView&) = delete;
    SpqrTreeFlatView& operator=(const SpqrTreeFlatView&) = delete;
    SpqrTreeFlatView& operator=(SpqrTreeFlatView&&) = delete;
    // in a live tree, twin_edge_idx is local to the twin's skeleton, not global
    enum class TwinEdgeIndexSpace : uint8_t {
        LocalToTwinSkeleton = 1
    };

    struct TreeEdgeTwinPoles {
        static constexpr TwinEdgeIndexSpace twin_edge_index_space =
            TwinEdgeIndexSpace::LocalToTwinSkeleton;

        uint32_t child_tree_node;
        uint32_t parent_tree_node;
        uint32_t child_local_edge_index;
        uint32_t parent_local_edge_index;
        uint32_t first_pole;
        uint32_t second_pole;
    };

    // One edge record, used both for a tree built in memory and for a saved tree read back
    struct TwinPoleEdge {
        uint32_t source;
        uint32_t target;
        uint32_t real_edge;
        uint32_t virtual_id;
        uint32_t twin_tree_node;
        uint32_t twin_edge_index;
    };

    struct TwinPoleTraversalCertificate {
        uint64_t real_incidences = 0;
        uint64_t virtual_incidences = 0;
        uint64_t reciprocal_pairs = 0;
        uint64_t emitted_pairs = 0;
    };

    template<class Callback>
    uint32_t forEachTreeEdgeTwinPoles(
        TwinPoleValidationScratch& scratch, Callback&& callback) const {
        if (numSkeletonEdges != 0 && !hasSkeletonEdges()) {
            throw std::runtime_error(
                "SPQR flat twin-pole view is missing required payload columns");
        }
        const TwinPoleTraversalCertificate certificate =
            forEachTreeEdgeTwinPolesFromAccessor(
                scratch,
                [&](uint32_t index) {
                    const SkeletonEdge edge = skeletonEdge(index);
                    return TwinPoleEdge{
                        edge.src, edge.dst, edge.real_edge, edge.virtual_id,
                        edge.twin_tree_node, edge.twin_edge_idx};
                },
                [](const TreeEdgeTwinPoles&) {},
                callback);
        return static_cast<uint32_t>(certificate.emitted_pairs);
    }

    template<class Callback>
    uint32_t forEachTreeEdgeTwinPoles(Callback&& callback) const {
        TwinPoleValidationScratch scratch;
        return forEachTreeEdgeTwinPoles(scratch, callback);
    }

    // Three passes. Check twins, check pairs, then output. A late failure outputs nothing
    template<class EdgeAt, class Validate, class Callback>
    TwinPoleTraversalCertificate forEachTreeEdgeTwinPolesFromAccessor(
        TwinPoleValidationScratch& scratch, EdgeAt&& edgeAt,
        Validate&& validate, Callback&& callback) const {
        TwinPoleTraversalCertificate certificate;
        if (numNodes == 0) {
            if (numSkeletonEdges != 0 || numNodeMapping != 0) {
                throw std::runtime_error(
                    "empty SPQR flat view has non-empty skeleton storage");
            }
            scratch.reset(0);
            return certificate;
        }
        if (root >= numNodes || nodeParents == nullptr ||
            skeletonOffsets == nullptr || skeletonNumNodes == nullptr ||
            nodeMappingOffsets == nullptr) {
            throw std::runtime_error(
                "SPQR flat twin-pole view is missing required tree columns");
        }
        if (numNodeMapping != 0 && nodeMapping == nullptr) {
            throw std::runtime_error(
                "SPQR flat twin-pole view is missing required payload columns");
        }
        if (skeletonOffsets[0] != 0 || nodeMappingOffsets[0] != 0) {
            throw std::runtime_error(
                "SPQR flat twin-pole offsets do not start at zero");
        }

        for (uint32_t treeNode = 0; treeNode < numNodes; ++treeNode) {
            const uint32_t skeletonBegin = skeletonOffsets[treeNode];
            const uint32_t skeletonEnd = skeletonOffsets[treeNode + 1];
            const uint32_t mappingBegin = nodeMappingOffsets[treeNode];
            const uint32_t mappingEnd = nodeMappingOffsets[treeNode + 1];
            if (skeletonEnd < skeletonBegin ||
                skeletonEnd > numSkeletonEdges ||
                mappingEnd < mappingBegin || mappingEnd > numNodeMapping) {
                throw std::runtime_error(
                    "SPQR flat twin-pole offsets are not monotone and bounded");
            }
            if (mappingEnd - mappingBegin != skeletonNumNodes[treeNode]) {
                throw std::runtime_error(
                    "SPQR flat twin-pole node mapping has the wrong local size");
            }
        }
        if (skeletonOffsets[numNodes] != numSkeletonEdges ||
            nodeMappingOffsets[numNodes] != numNodeMapping) {
            throw std::runtime_error(
                "SPQR flat twin-pole offsets do not cover their payloads");
        }

        const uint32_t rootParent = nodeParents[root];
        if (rootParent != INVALID_TREE_NODE && rootParent != root) {
            throw std::runtime_error(
                "SPQR flat twin-pole root has a non-root parent");
        }
        for (uint32_t treeNode = 0; treeNode < numNodes; ++treeNode) {
            if (treeNode == root) continue;
            const uint32_t parent = nodeParents[treeNode];
            if (parent >= numNodes || parent == treeNode) {
                throw std::runtime_error(
                    "SPQR flat twin-pole tree has an invalid parent");
            }
        }

        scratch.reset(numNodes);
        scratch.parentState[root] = 2;
        for (uint32_t start = 0; start < numNodes; ++start) {
            if (scratch.parentState[start] == 2) continue;
            scratch.parentPath.clear();
            uint32_t current = start;
            while (current != root && scratch.parentState[current] == 0) {
                scratch.parentState[current] = 1;
                scratch.parentPath.push_back(current);
                current = nodeParents[current];
            }
            if (current != root && scratch.parentState[current] == 1) {
                throw std::runtime_error(
                    "SPQR flat twin-pole parent relation contains a cycle");
            }
            if (current != root && scratch.parentState[current] != 2) {
                throw std::runtime_error(
                    "SPQR flat twin-pole parent relation is disconnected");
            }
            for (uint32_t treeNode : scratch.parentPath) {
                scratch.parentState[treeNode] = 2;
            }
        }

        // first pass, check edge data and parent/child links both ways, no callback yet
        for (uint32_t treeNode = 0; treeNode < numNodes; ++treeNode) {
            const uint32_t skeletonBegin = skeletonOffsets[treeNode];
            const uint32_t skeletonEnd = skeletonOffsets[treeNode + 1];
            const uint32_t mappingBegin = nodeMappingOffsets[treeNode];
            const uint32_t localNodes = skeletonNumNodes[treeNode];
            for (uint32_t absoluteEdge = skeletonBegin;
                 absoluteEdge < skeletonEnd; ++absoluteEdge) {
                const TwinPoleEdge skeletonEdge = edgeAt(absoluteEdge);
                if (skeletonEdge.source >= localNodes ||
                    skeletonEdge.target >= localNodes) {
                    throw std::runtime_error(
                        "SPQR flat view has an invalid skeleton edge");
                }
                if (skeletonEdge.real_edge != INVALID_EDGE) {
                    if (skeletonEdge.twin_tree_node != INVALID_TREE_NODE ||
                        skeletonEdge.twin_edge_index != INVALID_EDGE) {
                        throw std::runtime_error(
                            "SPQR flat real edge has virtual twin coordinates");
                    }
                    ++certificate.real_incidences;
                    continue;
                }
                ++certificate.virtual_incidences;
                if (skeletonEdge.twin_tree_node >= numNodes ||
                    skeletonEdge.twin_tree_node == treeNode) {
                    throw std::runtime_error(
                        "SPQR flat view has an invalid virtual edge");
                }

                const uint32_t twinNode = skeletonEdge.twin_tree_node;
                const uint32_t twinBegin = skeletonOffsets[twinNode];
                const uint32_t twinEnd = skeletonOffsets[twinNode + 1];
                const uint32_t twinCount = twinEnd - twinBegin;
                if (skeletonEdge.twin_edge_index >= twinCount) {
                    throw std::runtime_error(
                        "SPQR flat virtual edge has an out-of-range local twin index");
                }
                const uint32_t twinAbsolute =
                    twinBegin + skeletonEdge.twin_edge_index;
                const TwinPoleEdge twin = edgeAt(twinAbsolute);
                const uint32_t localEdge = absoluteEdge - skeletonBegin;
                if (twin.real_edge != INVALID_EDGE ||
                    twin.twin_tree_node != treeNode ||
                    twin.twin_edge_index != localEdge) {
                    throw std::runtime_error(
                        "SPQR flat virtual twin relation is not reciprocal");
                }

                const uint32_t twinLocalNodes = skeletonNumNodes[twinNode];
                if (twin.source >= twinLocalNodes ||
                    twin.target >= twinLocalNodes) {
                    throw std::runtime_error(
                        "SPQR flat virtual twin has invalid local poles");
                }
                const uint32_t first =
                    nodeMapping[mappingBegin + skeletonEdge.source];
                const uint32_t second =
                    nodeMapping[mappingBegin + skeletonEdge.target];
                const uint32_t twinMappingBegin =
                    nodeMappingOffsets[twinNode];
                const uint32_t twinFirst =
                    nodeMapping[twinMappingBegin + twin.source];
                const uint32_t twinSecond =
                    nodeMapping[twinMappingBegin + twin.target];
                if (!((first == twinFirst && second == twinSecond) ||
                      (first == twinSecond && second == twinFirst))) {
                    throw std::runtime_error(
                        "SPQR flat virtual twins disagree on mapped poles");
                }

                const bool currentIsChild =
                    nodeParents[treeNode] == twinNode;
                const bool twinIsChild =
                    nodeParents[twinNode] == treeNode;
                if (currentIsChild == twinIsChild) {
                    throw std::runtime_error(
                        "SPQR flat virtual twin does not represent one tree edge");
                }
                if (!currentIsChild) continue;
                if (scratch.seen[treeNode] != 0) {
                    throw std::runtime_error(
                        "SPQR flat tree edge has more than one virtual twin pair");
                }
                scratch.seen[treeNode] = 1;
                ++certificate.reciprocal_pairs;
            }
        }

        const uint64_t expectedPairs =
            static_cast<uint64_t>(numNodes) - 1u;
        if (certificate.reciprocal_pairs != expectedPairs) {
            throw std::runtime_error(
                "SPQR flat tree does not have one virtual twin pair per edge");
        }
        for (uint32_t treeNode = 0; treeNode < numNodes; ++treeNode) {
            if (treeNode != root && scratch.seen[treeNode] == 0) {
                throw std::runtime_error(
                    "SPQR flat tree edge is missing its virtual twin pair");
            }
        }
        if (certificate.virtual_incidences != expectedPairs * 2u) {
            throw std::runtime_error(
                "SPQR flat tree has extra virtual incidences");
        }

        const auto forEachChildPair = [&](auto&& visitor) {
            for (uint32_t treeNode = 0; treeNode < numNodes; ++treeNode) {
                const uint32_t skeletonBegin = skeletonOffsets[treeNode];
                const uint32_t skeletonEnd = skeletonOffsets[treeNode + 1];
                const uint32_t mappingBegin = nodeMappingOffsets[treeNode];
                for (uint32_t absoluteEdge = skeletonBegin;
                     absoluteEdge < skeletonEnd; ++absoluteEdge) {
                    const TwinPoleEdge edge = edgeAt(absoluteEdge);
                    if (edge.real_edge != INVALID_EDGE ||
                        nodeParents[treeNode] != edge.twin_tree_node) {
                        continue;
                    }
                    const uint32_t twinNode = edge.twin_tree_node;
                    visitor(TreeEdgeTwinPoles{
                        treeNode, twinNode,
                        absoluteEdge - skeletonBegin, edge.twin_edge_index,
                        nodeMapping[mappingBegin + edge.source],
                        nodeMapping[mappingBegin + edge.target]});
                }
            }
        };

        // all checks finish before any pair is emitted
        forEachChildPair([&](const TreeEdgeTwinPoles& pair) {
            validate(pair);
        });
        forEachChildPair([&](const TreeEdgeTwinPoles& pair) {
            callback(pair);
            ++certificate.emitted_pairs;
        });
        return certificate;
    }

    template<class EdgeAt, class Validate, class Callback>
    TwinPoleTraversalCertificate forEachTreeEdgeTwinPolesFromAccessor(
        EdgeAt&& edgeAt, Validate&& validate, Callback&& callback) const {
        TwinPoleValidationScratch scratch;
        return forEachTreeEdgeTwinPolesFromAccessor(
            scratch, edgeAt, validate, callback);
    }
    
    uint32_t numNodes;
    uint32_t root;
    
    const uint8_t* nodeTypes;       
    const uint32_t* nodeParents;    
    
    const uint32_t* childrenOffsets; 
    const uint32_t* children;        
    uint32_t numChildren;
    
    const uint32_t* skeletonOffsets; 
    const SkeletonEdge* skeletonEdges;
    uint32_t numSkeletonEdges;
    
    const uint32_t* skeletonNumNodes;     
    
    const uint32_t* nodeMappingOffsets;   
    const uint32_t* nodeMapping;          
    uint32_t numNodeMapping;
    
    const uint32_t* edgeToTreeNode; 
    uint32_t numEdges;
    
private:
    const SpqrTree* tree_;
};


class RustBCTree {
public:
    explicit RustBCTree(const RustGraph& graph)
        : bc_(spqr_bc_tree_build(graph.raw())) {
        if (!bc_) throw std::runtime_error("Failed to build BC tree");
    }

    ~RustBCTree() {
        if (bc_) spqr_bc_tree_free(bc_);
    }

    RustBCTree(RustBCTree&& other) noexcept : bc_(other.bc_) { other.bc_ = nullptr; }
    RustBCTree& operator=(RustBCTree&&) = delete;
    RustBCTree(const RustBCTree&) = delete;
    RustBCTree& operator=(const RustBCTree&) = delete;

    uint32_t numBlocks() const { return spqr_bc_num_blocks(bc_); }
    uint32_t numCutVertices() const { return spqr_bc_num_cut_vertices(bc_); }
    bool isBiconnected() const { return spqr_bc_is_biconnected(bc_); }
    bool isCutVertex(node v) const { return spqr_bc_is_cut_vertex(bc_, v); }

    std::vector<node> blockNodes(uint32_t blockIdx) const {
        uint32_t len;
        const uint32_t* data = spqr_bc_block_nodes(bc_, blockIdx, &len);
        return std::vector<node>(data, data + len);
    }

    std::vector<edge> blockEdges(uint32_t blockIdx) const {
        uint32_t len;
        const uint32_t* data = spqr_bc_block_edges(bc_, blockIdx, &len);
        return std::vector<edge>(data, data + len);
    }

    std::vector<node> cutVertices() const {
        uint32_t len;
        const uint32_t* data = spqr_bc_cut_vertices(bc_, &len);
        return std::vector<node>(data, data + len);
    }

    SpqrBCTreeFFI* raw() { return bc_; }
    const SpqrBCTreeFFI* raw() const { return bc_; }

private:
    SpqrBCTreeFFI* bc_;
};


class BCTreeExport {
public:
    explicit BCTreeExport(const RustBCTree& bc) {
        // Get sizes
        uint32_t totalNodes, totalEdges;
        spqr_bc_get_sizes(bc.raw(), &numBlocks_, &totalNodes, &totalEdges);
        
        // Allocate
        blockNodeOffsets.resize(numBlocks_ + 1);
        blockNodes.resize(totalNodes);
        blockEdgeOffsets.resize(numBlocks_ + 1);
        blockEdges.resize(totalEdges);
        
        spqr_bc_bulk_export(bc.raw(),
            blockNodeOffsets.data(),
            blockNodes.data(),
            blockEdgeOffsets.data(),
            blockEdges.data());
    }
    
    uint32_t numBlocks() const { return numBlocks_; }
    
    uint32_t blockNodesBegin(uint32_t i) const { return blockNodeOffsets[i]; }
    uint32_t blockNodesEnd(uint32_t i) const { return blockNodeOffsets[i + 1]; }
    uint32_t numBlockNodes(uint32_t i) const { return blockNodesEnd(i) - blockNodesBegin(i); }
    
    uint32_t blockEdgesBegin(uint32_t i) const { return blockEdgeOffsets[i]; }
    uint32_t blockEdgesEnd(uint32_t i) const { return blockEdgeOffsets[i + 1]; }
    uint32_t numBlockEdges(uint32_t i) const { return blockEdgesEnd(i) - blockEdgesBegin(i); }
    
    std::vector<uint32_t> blockNodeOffsets;
    std::vector<uint32_t> blockNodes;
    std::vector<uint32_t> blockEdgeOffsets;
    std::vector<uint32_t> blockEdges;
    
private:
    uint32_t numBlocks_;
};


class BCTreeZeroCopy {
public:
    explicit BCTreeZeroCopy(const RustBCTree& bc) {
        blocks = reinterpret_cast<const BCBlock*>(
            spqr_bc_blocks_raw(bc.raw(), &numBlocks));
        nodesFlat = spqr_bc_nodes_flat_raw(bc.raw(), &numNodesFlat);
        edgesFlat = spqr_bc_edges_flat_raw(bc.raw(), &numEdgesFlat);
    }
    
    const BCBlock* blocks;
    const uint32_t* nodesFlat;
    const uint32_t* edgesFlat;
    uint32_t numBlocks;
    uint32_t numNodesFlat;
    uint32_t numEdgesFlat;
};

class RustConnectedComponents {
public:
    explicit RustConnectedComponents(const RustGraph& graph)
        : cc_(spqr_connected_components(graph.raw())) {
        if (!cc_) throw std::runtime_error("Failed to compute connected components");
    }

    ~RustConnectedComponents() {
        if (cc_) spqr_cc_free(cc_);
    }

    RustConnectedComponents(RustConnectedComponents&& other) noexcept : cc_(other.cc_) { other.cc_ = nullptr; }
    RustConnectedComponents& operator=(RustConnectedComponents&&) = delete;
    RustConnectedComponents(const RustConnectedComponents&) = delete;
    RustConnectedComponents& operator=(const RustConnectedComponents&) = delete;

    uint32_t count() const { return spqr_cc_count(cc_); }

    uint32_t componentOf(node v) const {
        return spqr_cc_component_of(cc_, v);
    }

    uint32_t countIn(uint32_t componentId) const {
        return spqr_cc_count_in(cc_, componentId);
    }

    std::pair<const uint32_t*, uint32_t> componentsRaw() const {
        uint32_t len;
        const uint32_t* data = spqr_cc_components_raw(cc_, &len);
        return {data, len};
    }

private:
    SpqrCCResult* cc_;
};


inline RustSPQRResult buildSPQR(const RustGraph& graph) {
    return RustSPQRResult(graph);
}

inline RustBCTree buildBCTree(const RustGraph& graph) {
    return RustBCTree(graph);
}

inline RustConnectedComponents computeCC(const RustGraph& graph) {
    return RustConnectedComponents(graph);
}

}
#endif
