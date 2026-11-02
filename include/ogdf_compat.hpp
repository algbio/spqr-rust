#pragma once
// spqr-rust C++ interface
//
// Two namespaces:
//   spqr             -> with G.source(e) syntax
//   spqr::ogdf_compat -> with e->source() syntax, like OGDF
// Pick spqr unless you're porting OGDF code and don't want to change every call site

#include "spqr_rust_wrapper.hpp"
#include <vector>
#include <memory>
#include <unordered_map>
#include <cstdint>
#include <stdexcept>

namespace spqr {

struct node {
    uint32_t idx;
    
    constexpr node() : idx(UINT32_MAX) {}
    constexpr node(uint32_t i) : idx(i) {}
    constexpr node(std::nullptr_t) : idx(UINT32_MAX) {}
    
    constexpr operator uint32_t() const { return idx; }
    constexpr uint32_t index() const { return idx; }
    
    constexpr bool operator!() const { return idx == UINT32_MAX; }
    constexpr explicit operator bool() const { return idx != UINT32_MAX; }
    constexpr bool operator==(std::nullptr_t) const { return idx == UINT32_MAX; }
    constexpr bool operator!=(std::nullptr_t) const { return idx != UINT32_MAX; }
    constexpr bool operator==(node o) const { return idx == o.idx; }
    constexpr bool operator!=(node o) const { return idx != o.idx; }
    constexpr bool operator<(node o) const { return idx < o.idx; }
};

struct edge {
    uint32_t idx;
    
    constexpr edge() : idx(UINT32_MAX) {}
    constexpr edge(uint32_t i) : idx(i) {}
    constexpr edge(std::nullptr_t) : idx(UINT32_MAX) {}
    
    constexpr operator uint32_t() const { return idx; }
    constexpr uint32_t index() const { return idx; }
    
    constexpr bool operator!() const { return idx == UINT32_MAX; }
    constexpr explicit operator bool() const { return idx != UINT32_MAX; }
    constexpr bool operator==(std::nullptr_t) const { return idx == UINT32_MAX; }
    constexpr bool operator!=(std::nullptr_t) const { return idx != UINT32_MAX; }
    constexpr bool operator==(edge o) const { return idx == o.idx; }
    constexpr bool operator!=(edge o) const { return idx != o.idx; }
    constexpr bool operator<(edge o) const { return idx < o.idx; }
};

constexpr node INVALID_NODE{UINT32_MAX};
constexpr edge INVALID_EDGE{UINT32_MAX};

// adjEntry for OGDF compatibility
struct adjEntry {
    node neighbor;
    edge e;
    node twinNode() const { return neighbor; }
    edge theEdge() const { return e; }
};


template<typename T>
class NodeArray {
    std::vector<T> data_;
    T default_{};
public:
    NodeArray() = default;
    template<typename G> NodeArray(const G& g, const T& def = T())
        : data_(g.numberOfNodes(), def), default_(def) {}
    NodeArray(size_t n, const T& def = T()) : data_(n, def), default_(def) {}

    template<typename G> void init(const G& g, const T& def = T()) {
        data_.assign(g.numberOfNodes(), def);
        default_ = def;
    }

    T& operator[](size_t idx) {
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return data_[idx];
    }
    const T& operator[](size_t idx) const { return data_[idx]; }

    T& operator()(node v) { return (*this)[v.idx]; }
    const T& operator()(node v) const { return data_[v.idx]; }

    size_t size() const { return data_.size(); }
    void resize(size_t n, const T& val = T()) { data_.resize(n, val); }
    void clear() { data_.clear(); }
    template<typename Iter> void assign(Iter first, Iter last) { data_.assign(first, last); }
    void assign(size_t n, const T& val) { data_.assign(n, val); }
    auto begin() { return data_.begin(); }
    auto end() { return data_.end(); }
    auto begin() const { return data_.begin(); }
    auto end() const { return data_.end(); }
};

// Specialization for bool to avoid std::vector<bool> proxy issues
template<>
class NodeArray<bool> {
    std::vector<char> data_;
    char default_ = 0;
public:
    NodeArray() = default;
    template<typename G> NodeArray(const G& g, bool def = false)
        : data_(g.numberOfNodes(), def ? 1 : 0), default_(def ? 1 : 0) {}
    NodeArray(size_t n, bool def = false) : data_(n, def ? 1 : 0), default_(def ? 1 : 0) {}

    template<typename G> void init(const G& g, bool def = false) {
        default_ = def ? 1 : 0;
        data_.assign(g.numberOfNodes(), default_);
    }

    // Proxy class for bool access
    class Ref {
        char& c_;
    public:
        Ref(char& c) : c_(c) {}
        operator bool() const { return c_ != 0; }
        Ref& operator=(bool b) { c_ = b ? 1 : 0; return *this; }
    };

    Ref operator[](size_t idx) {
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return Ref(data_[idx]);
    }
    bool operator[](size_t idx) const { return data_[idx] != 0; }

    Ref operator()(node v) { return (*this)[v.idx]; }
    bool operator()(node v) const { return data_[v.idx] != 0; }

    size_t size() const { return data_.size(); }
    void resize(size_t n, bool val = false) { data_.resize(n, val ? 1 : 0); }
    void clear() { data_.clear(); }
};

template<typename T>
class EdgeArray {
    std::vector<T> data_;
    T default_{};
public:
    EdgeArray() = default;
    template<typename G> EdgeArray(const G& g, const T& def = T())
        : data_(g.numberOfEdges(), def), default_(def) {}
    EdgeArray(size_t n, const T& def = T()) : data_(n, def), default_(def) {}

    template<typename G> void init(const G& g, const T& def = T()) {
        data_.assign(g.numberOfEdges(), def);
        default_ = def;
    }

    T& operator[](size_t idx) {
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return data_[idx];
    }
    const T& operator[](size_t idx) const { return data_[idx]; }

    T& operator()(edge e) { return (*this)[e.idx]; }
    const T& operator()(edge e) const { return data_[e.idx]; }

    size_t size() const { return data_.size(); }
    void resize(size_t n, const T& val = T()) { data_.resize(n, val); }
    void clear() { data_.clear(); }
    template<typename Iter> void assign(Iter first, Iter last) { data_.assign(first, last); }
    void assign(size_t n, const T& val) { data_.assign(n, val); }
    auto begin() { return data_.begin(); }
    auto end() { return data_.end(); }
    auto begin() const { return data_.begin(); }
    auto end() const { return data_.end(); }
};

// Specialization for bool to avoid std::vector<bool> proxy issues
template<>
class EdgeArray<bool> {
    std::vector<char> data_;
    char default_ = 0;
public:
    EdgeArray() = default;
    template<typename G> EdgeArray(const G& g, bool def = false)
        : data_(g.numberOfEdges(), def ? 1 : 0), default_(def ? 1 : 0) {}
    EdgeArray(size_t n, bool def = false) : data_(n, def ? 1 : 0), default_(def ? 1 : 0) {}

    template<typename G> void init(const G& g, bool def = false) {
        default_ = def ? 1 : 0;
        data_.assign(g.numberOfEdges(), default_);
    }

    class Ref {
        char& c_;
    public:
        Ref(char& c) : c_(c) {}
        operator bool() const { return c_ != 0; }
        Ref& operator=(bool b) { c_ = b ? 1 : 0; return *this; }
    };

    Ref operator[](size_t idx) {
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return Ref(data_[idx]);
    }
    bool operator[](size_t idx) const { return data_[idx] != 0; }

    Ref operator()(edge e) { return (*this)[e.idx]; }
    bool operator()(edge e) const { return data_[e.idx] != 0; }

    size_t size() const { return data_.size(); }
    void resize(size_t n, bool val = false) { data_.resize(n, val ? 1 : 0); }
    void clear() { data_.clear(); }
};

// Graph

class Graph {
    std::unique_ptr<spqr_rust::RustGraph> g_;
    std::vector<char> deletedEdge_;
    uint32_t deletedCount_ = 0;
    uint32_t virtualNodeCount_ = UINT32_MAX;

    bool virtualNoEdges_() const noexcept { return !g_; }
    uint32_t rawEdgeEnd_() const { return virtualNoEdges_() ? 0u : g_->numEdges(); }
    spqr_rust::RustGraph& requireRaw_() {
        if (virtualNoEdges_()) throw std::runtime_error("virtual no-edge Graph has no RustGraph backing");
        return *g_;
    }
    const spqr_rust::RustGraph& requireRaw_() const {
        if (virtualNoEdges_()) throw std::runtime_error("virtual no-edge Graph has no RustGraph backing");
        return *g_;
    }

    bool isDeleted_(uint32_t eidx) const {
        return !deletedEdge_.empty() && eidx < deletedEdge_.size() && deletedEdge_[eidx];
    }

public:
    struct NodesRange {
        const Graph* g;
        struct It {
            uint32_t i;
            constexpr node operator*() const { return node{i}; }
            constexpr It& operator++() { ++i; return *this; }
            constexpr It operator++(int) { It tmp = *this; ++i; return tmp; }
            constexpr bool operator!=(It o) const { return i != o.i; }
            constexpr bool operator==(It o) const { return i == o.i; }
        };
        It begin() const { return {0}; }
        It end() const { return {g->numberOfNodes()}; }
        uint32_t size() const { return g->numberOfNodes(); }
    };
    struct EdgesRange {
        const Graph* g;
        struct It {
            const Graph* g;
            uint32_t i;
            uint32_t endi;
            void advance_to_live() { while (i < endi && g->isDeleted_(i)) ++i; }
            edge operator*() const { return edge{i}; }
            It& operator++() { ++i; advance_to_live(); return *this; }
            It operator++(int) { It tmp = *this; ++(*this); return tmp; }
            bool operator!=(It o) const { return i != o.i; }
            bool operator==(It o) const { return i == o.i; }
        };
        It begin() const {
            const uint32_t raw = g->rawEdgeEnd_();
            It it{g, 0, raw};
            it.advance_to_live();
            return it;
        }
        It end() const {
            const uint32_t raw = g->rawEdgeEnd_();
            return {g, raw, raw};
        }
        uint32_t size() const { return g->numberOfEdges(); }
    };

    Graph() : Graph(0, 0) {}
    Graph(uint32_t nodeCapacity, uint32_t edgeCapacity)
        : g_(std::make_unique<spqr_rust::RustGraph>(nodeCapacity, edgeCapacity)),
          nodes{this}, edges{this} {}
    
    void makeVirtualNodesNoEdges(uint32_t count) {
        g_.reset();
        deletedEdge_.clear();
        deletedCount_ = 0;
        virtualNodeCount_ = count;
    }

    void clear() {
        g_ = std::make_unique<spqr_rust::RustGraph>(0, 0);
        deletedEdge_.clear();
        deletedCount_ = 0;
        virtualNodeCount_ = UINT32_MAX;
    }

    node newNode() { return node{requireRaw_().addNode()}; }
    node newNodes(uint32_t count) { return node{requireRaw_().addNodes(count)}; }
    edge newEdge(node u, node v) { return edge{requireRaw_().addEdge(u.idx, v.idx)}; }
    edge newEdgesBatchFlat(const uint32_t* endpoints, uint32_t count) {
        auto& raw = requireRaw_();
        uint32_t first = raw.numEdges();
        raw.addEdgesBatchFlat(endpoints, count);
        return edge{first};
    }

    void delEdge(edge e) {
        if (virtualNoEdges_()) return;
        const uint32_t rawN = g_->numEdges();
        if (e.idx >= rawN) return;
        if (deletedEdge_.size() < rawN) deletedEdge_.resize(rawN, 0);
        if (!deletedEdge_[e.idx]) {
            deletedEdge_[e.idx] = 1;
            ++deletedCount_;
        }
    }
    
    uint32_t numberOfNodes() const { return virtualNoEdges_() ? virtualNodeCount_ : g_->numNodes(); }
    uint32_t numberOfEdges() const { return virtualNoEdges_() ? 0u : g_->numEdges() - deletedCount_; }
    
    node firstNode() const { return numberOfNodes() > 0 ? node{0u} : INVALID_NODE; }
    
    node source(edge e) const { return node{requireRaw_().edgeSrc(e.idx)}; }
    node target(edge e) const { return node{requireRaw_().edgeDst(e.idx)}; }
    
    NodesRange nodes;
    EdgesRange edges;
    
    template<typename F>
    void forEachAdj(node v, F&& f) const {
        if (virtualNoEdges_()) return;
        if (deletedCount_ == 0) {
            g_->forEachNeighbor(v.idx, [&](uint32_t n, uint32_t e) { f(node{n}, edge{e}); });
        } else {
            g_->forEachNeighbor(v.idx, [&](uint32_t n, uint32_t e) {
                if (!isDeleted_(e)) f(node{n}, edge{e});
            });
        }
    }

    uint32_t adjCursor(node v) const { return virtualNoEdges_() ? 0u : g_->adjCursor(v.idx); }

    bool adjNext(uint32_t cursor, node& neighbor, edge& e, uint32_t& nextCursor) const {
        if (virtualNoEdges_()) return false;
        uint32_t n, rawEdge, next = cursor;
        while (g_->adjNext(next, n, rawEdge, nextCursor)) {
            if (!isDeleted_(rawEdge)) {
                neighbor = node{n};
                e = edge{rawEdge};
                return true;
            }
            next = nextCursor;
        }
        return false;
    }

    
    uint32_t degree(node v) const {
        if (virtualNoEdges_()) return 0u;
        if (deletedCount_ == 0) return g_->degree(v.idx);
        uint32_t c = 0;
        g_->forEachNeighbor(v.idx, [&](uint32_t, uint32_t e) { if (!isDeleted_(e)) ++c; });
        return c;
    }
    uint32_t outdeg(node v) const {
        if (virtualNoEdges_()) return 0u;
        if (deletedCount_ == 0) return g_->outdeg(v.idx);
        uint32_t c = 0;
        g_->forEachNeighbor(v.idx, [&](uint32_t, uint32_t e) {
            if (!isDeleted_(e) && g_->edgeSrc(e) == v.idx) ++c;
        });
        return c;
    }
    uint32_t indeg(node v) const {
        if (virtualNoEdges_()) return 0u;
        if (deletedCount_ == 0) return g_->indeg(v.idx);
        uint32_t c = 0;
        g_->forEachNeighbor(v.idx, [&](uint32_t, uint32_t e) {
            if (!isDeleted_(e) && g_->edgeDst(e) == v.idx) ++c;
        });
        return c;
    }
    
    spqr_rust::RustGraph& raw() { return requireRaw_(); }
    const spqr_rust::RustGraph& raw() const { return requireRaw_(); }
};

// BCTree

class BCTree {
    std::unique_ptr<spqr_rust::RustBCTree> bc_;
    std::vector<bool> isCut_;

public:
    enum class BNodeType { BComp, CComp };
    enum class GNodeType { Normal, CutVertex };
    
    explicit BCTree(const Graph& g) : bc_(std::make_unique<spqr_rust::RustBCTree>(g.raw())) {
        isCut_.assign(g.numberOfNodes(), false);
        for (uint32_t v : bc_->cutVertices()) isCut_[v] = true;
    }
    
    uint32_t numberOfBComps() const { return bc_->numBlocks(); }
    uint32_t numberOfCComps() const { return bc_->numCutVertices(); }
    
    GNodeType typeOfGNode(node v) const { return isCut_[v.idx] ? GNodeType::CutVertex : GNodeType::Normal; }
    BNodeType typeOfBNode(node v) const { return v.idx < bc_->numBlocks() ? BNodeType::BComp : BNodeType::CComp; }
    
    std::vector<edge> hEdges(node bNode) const {
        if (bNode.idx >= bc_->numBlocks()) return {};
        auto raw = bc_->blockEdges(bNode.idx);
        std::vector<edge> r; r.reserve(raw.size());
        for (auto e : raw) r.push_back(edge{e});
        return r;
    }
    const uint32_t* hEdgesRaw(node bNode, uint32_t* out_len) const {
        if (out_len) *out_len = 0;
        if (bNode.idx >= bc_->numBlocks()) return nullptr;
        return spqr_bc_block_edges(bc_->raw(), bNode.idx, out_len);
    }
    uint32_t hEdgeCount(node bNode) const {
        uint32_t len = 0;
        (void)hEdgesRaw(bNode, &len);
        return len;
    }
    template<typename F>
    void forEachHEdge(node bNode, F&& f) const {
        uint32_t len = 0;
        const uint32_t* raw = hEdgesRaw(bNode, &len);
        for (uint32_t i = 0; i < len; ++i) f(edge{raw[i]});
    }
    
    edge original(edge e) const { return e; }
    node repVertex(node v, node) const { return v; }
    node bcproper(node v) const { return v; }
    
    struct BCTreeGraph {
        uint32_t n_;
        struct NodesRange {
            uint32_t n;
            struct It {
                uint32_t i;
                node operator*() const { return node{i}; }
                It& operator++() { ++i; return *this; }
                It operator++(int) { It tmp = *this; ++i; return tmp; }
                bool operator!=(It o) const { return i != o.i; }
                bool operator==(It o) const { return i == o.i; }
            };
            It begin() const { return {0}; }
            It end() const { return {n}; }
            uint32_t size() const { return n; }
        };
        NodesRange nodes{0};
        BCTreeGraph(uint32_t n) : n_(n), nodes{n} {}
        uint32_t numberOfNodes() const { return n_; }
    };
    BCTreeGraph bcTree() const { return BCTreeGraph{bc_->numBlocks() + bc_->numCutVertices()}; }
};

// StaticSPQRTree

using tree_node = node;

class TreeGraph {
    uint32_t n_ = 0;
    std::vector<uint32_t> parents_, src_, tgt_;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> adj_;  // adj_[v] = [(neighbor, edge_idx), ...]
    const uint32_t* borrowedParents_ = nullptr;
    const uint32_t* borrowedChildOffsets_ = nullptr;
    const uint32_t* borrowedChildren_ = nullptr;
    bool borrowedTreeView_ = false;

    bool hasBorrowedTreeEdge_(uint32_t child) const {
        if (!borrowedTreeView_ || borrowedParents_ == nullptr || child >= n_) return false;
        const uint32_t parent = borrowedParents_[child];
        return parent != UINT32_MAX && parent != child && parent < n_;
    }

public:
    void build(uint32_t n, const std::vector<uint32_t>& parents) {
        n_ = n; parents_ = parents;
        borrowedParents_ = nullptr;
        borrowedChildOffsets_ = nullptr;
        borrowedChildren_ = nullptr;
        borrowedTreeView_ = false;
        src_.clear(); tgt_.clear();
        adj_.assign(n, {});
        for (uint32_t i = 0; i < n; ++i) {
            if (parents[i] != UINT32_MAX && parents[i] != i) {
                uint32_t eIdx = src_.size();
                src_.push_back(parents[i]);
                tgt_.push_back(i);
                adj_[parents[i]].push_back({i, eIdx});
                adj_[i].push_back({parents[i], eIdx});
            }
        }
    }

    void borrow(uint32_t n,
                const uint32_t* parents,
                const uint32_t* childOffsets,
                const uint32_t* children) {
        n_ = n;
        parents_.clear();
        src_.clear();
        tgt_.clear();
        adj_.clear();
        borrowedParents_ = parents;
        borrowedChildOffsets_ = childOffsets;
        borrowedChildren_ = children;
        borrowedTreeView_ = parents != nullptr && childOffsets != nullptr && children != nullptr;
        if (!borrowedTreeView_) {
            std::vector<uint32_t> tmp;
            if (parents != nullptr) tmp.assign(parents, parents + n);
            build(n, tmp);
        }
    }

    uint32_t numberOfNodes() const { return n_; }
    // When reading a borrowed tree, edge ids are child node ids and n_ covers every id
    uint32_t numberOfEdges() const { return borrowedTreeView_ ? n_ : static_cast<uint32_t>(src_.size()); }
    node source(edge e) const {
        if (borrowedTreeView_) return hasBorrowedTreeEdge_(e.idx) ? node{borrowedParents_[e.idx]} : INVALID_NODE;
        return node{src_[e.idx]};
    }
    node target(edge e) const {
        if (borrowedTreeView_) return hasBorrowedTreeEdge_(e.idx) ? node{e.idx} : INVALID_NODE;
        return node{tgt_[e.idx]};
    }
    
    template<typename F>
    void forEachAdj(node v, F&& f) const {
        if (borrowedTreeView_) {
            if (v.idx >= n_) return;
            const uint32_t parent = borrowedParents_[v.idx];
            if (parent != UINT32_MAX && parent != v.idx && parent < n_) {
                f(node{parent}, edge{v.idx});
            }
            const uint32_t begin = borrowedChildOffsets_[v.idx];
            const uint32_t end = borrowedChildOffsets_[v.idx + 1];
            for (uint32_t p = begin; p < end; ++p) {
                const uint32_t child = borrowedChildren_[p];
                if (child < n_) f(node{child}, edge{child});
            }
            return;
        }
        for (auto& [neighbor, eIdx] : adj_[v.idx]) {
            f(node{neighbor}, edge{eIdx});
        }
    }
    
    // Zero-overhead ranges - size computed on access
    struct NodesRange {
        const TreeGraph* g;
        struct It {
            uint32_t i;
            node operator*() const { return node{i}; }
            It& operator++() { ++i; return *this; }
            It operator++(int) { It tmp = *this; ++i; return tmp; }
            bool operator!=(It o) const { return i != o.i; }
            bool operator==(It o) const { return i == o.i; }
        };
        It begin() const { return {0}; }
        It end() const { return {g->n_}; }
        uint32_t size() const { return g->n_; }
    };
    struct EdgesRange {
        const TreeGraph* g;
        struct It {
            const TreeGraph* g;
            uint32_t i;
            void skip_invalid() {
                if (g == nullptr || !g->borrowedTreeView_) return;
                while (i < g->n_ && !g->hasBorrowedTreeEdge_(i)) ++i;
            }
            edge operator*() const { return edge{i}; }
            It& operator++() { ++i; skip_invalid(); return *this; }
            It operator++(int) { It tmp = *this; ++(*this); return tmp; }
            bool operator!=(It o) const { return i != o.i; }
            bool operator==(It o) const { return i == o.i; }
        };
        It begin() const { It it{g, 0}; it.skip_invalid(); return it; }
        It end() const { return {g, g->borrowedTreeView_ ? g->n_ : static_cast<uint32_t>(g->src_.size())}; }
        uint32_t size() const { return g->borrowedTreeView_ ? (g->n_ == 0 ? 0u : g->n_ - 1u) : static_cast<uint32_t>(g->src_.size()); }
    };
    
    // OGDF-style member access (lazy evaluation - zero sync overhead)
    NodesRange nodes{this};
    EdgesRange edges{this};

    node firstNode() const { return n_ > 0 ? node{0u} : node{}; }
};

class StaticSPQRTree {
public:
    struct FlatData {
        uint32_t numNodes = 0;
        uint32_t root = UINT32_MAX;
        std::vector<uint8_t> nodeTypes;
        std::vector<uint32_t> nodeParents;
        std::vector<uint32_t> childrenOffsets;
        std::vector<uint32_t> children;
        std::vector<uint32_t> skeletonOffsets;
        std::vector<SkeletonEdge> skeletonEdges;
        std::vector<uint32_t> skeletonNumNodes;
        std::vector<uint32_t> nodeMappingOffsets;
        std::vector<uint32_t> nodeMapping;
        std::vector<uint32_t> edgeToTreeNode;

        spqr_rust::SpqrTreeFlatView view() const {
            return spqr_rust::SpqrTreeFlatView(
                numNodes,
                root,
                nodeTypes.empty() ? nullptr : nodeTypes.data(),
                nodeParents.empty() ? nullptr : nodeParents.data(),
                childrenOffsets.empty() ? nullptr : childrenOffsets.data(),
                children.empty() ? nullptr : children.data(),
                static_cast<uint32_t>(children.size()),
                skeletonOffsets.empty() ? nullptr : skeletonOffsets.data(),
                skeletonEdges.empty() ? nullptr : skeletonEdges.data(),
                static_cast<uint32_t>(skeletonEdges.size()),
                skeletonNumNodes.empty() ? nullptr : skeletonNumNodes.data(),
                nodeMappingOffsets.empty() ? nullptr : nodeMappingOffsets.data(),
                nodeMapping.empty() ? nullptr : nodeMapping.data(),
                static_cast<uint32_t>(nodeMapping.size()),
                edgeToTreeNode.empty() ? nullptr : edgeToTreeNode.data(),
                static_cast<uint32_t>(edgeToTreeNode.size()));
        }
    };

    // Pointers into a flat SPQR tree held elsewhere. The caller keeps them valid while this tree lives
    struct BorrowedFlatData {
        uint32_t numNodes = 0;
        uint32_t root = UINT32_MAX;
        const uint8_t* nodeTypes = nullptr;
        const uint32_t* nodeParents = nullptr;
        const uint32_t* childrenOffsets = nullptr;
        const uint32_t* children = nullptr;
        uint32_t numChildren = 0;
        const uint32_t* skeletonOffsets = nullptr;
        const SkeletonEdge* skeletonEdges = nullptr;
        const void* indexedSkeletonEdges = nullptr;
        SkeletonEdge (*readSkeletonEdge)(const void*, uint32_t) = nullptr;
        const uint8_t* packedSkeletonEdges = nullptr;
        uint32_t numSkeletonEdges = 0;
        const uint32_t* skeletonNumNodes = nullptr;
        const uint32_t* nodeMappingOffsets = nullptr;
        const uint32_t* nodeMapping = nullptr;
        uint32_t numNodeMapping = 0;
        const uint32_t* edgeToTreeNode = nullptr;
        uint32_t numEdges = 0;
        std::shared_ptr<const void> owner;

        spqr_rust::SpqrTreeFlatView view() const {
            return spqr_rust::SpqrTreeFlatView(
                numNodes,
                root,
                nodeTypes,
                nodeParents,
                childrenOffsets,
                children,
                numChildren,
                skeletonOffsets,
                skeletonEdges,
                numSkeletonEdges,
                skeletonNumNodes,
                nodeMappingOffsets,
                nodeMapping,
                numNodeMapping,
                edgeToTreeNode,
                numEdges);
        }
    };

private:
    std::unique_ptr<spqr_rust::RustSPQRResult> result_;
    std::unique_ptr<FlatData> ownedFlat_;
    std::shared_ptr<const void> borrowedFlatOwner_;
    spqr_rust::SpqrTreeFlatView view_;
    std::vector<uint32_t> parents_;
    TreeGraph tree_;
    const Graph* gccGraph_ = nullptr;

    mutable std::unordered_map<uint64_t, uint32_t> virtualIndex_;
    mutable bool virtualIndexBuilt_ = false;

    static uint64_t packTreePair_(uint32_t from, uint32_t to) {
        return (static_cast<uint64_t>(from) << 32) | static_cast<uint64_t>(to);
    }

    void buildVirtualIndex_() const {
        if (virtualIndexBuilt_) return;
        virtualIndex_.reserve(view_.numNodes * 2);
        for (uint32_t tn = 0; tn < view_.numNodes; ++tn) {
            uint32_t s = view_.skeletonOffsets[tn];
            uint32_t e = view_.skeletonOffsets[tn + 1];
            for (uint32_t i = s; i < e; ++i) {
                const auto& se = view_.skeletonEdge(i);
                if (se.real_edge == UINT32_MAX) {
                    virtualIndex_.emplace(packTreePair_(tn, se.twin_tree_node), i);
                }
            }
        }
        virtualIndexBuilt_ = true;
    }

    void buildTree() {
        parents_.resize(view_.numNodes);
        for (uint32_t i = 0; i < view_.numNodes; ++i) parents_[i] = view_.nodeParents[i];
        tree_.build(view_.numNodes, parents_);
    }
    void borrowTreeView_() {
        parents_.clear();
        tree_.borrow(view_.numNodes, view_.nodeParents, view_.childrenOffsets, view_.children);
    }
    edge findVirtual(tree_node from, tree_node to) const {
        if (from.idx >= view_.numNodes) return INVALID_EDGE;
        const uint32_t begin = view_.skeletonOffsets[from.idx];
        const uint32_t end = view_.skeletonOffsets[from.idx + 1];
        for (uint32_t i = begin; i < end; ++i) {
            const auto& se = view_.skeletonEdge(i);
            if (se.real_edge == UINT32_MAX && se.twin_tree_node == to.idx) {
                return edge{i - begin};
            }
        }
        return INVALID_EDGE;
    }
    // Returns the global edge id. The twin node is stored, so a lookup in this skeleton finds it
    edge findVirtualGlobal(tree_node from, tree_node to) const {
        if (from.idx >= view_.numNodes) return INVALID_EDGE;
        const uint32_t begin = view_.skeletonOffsets[from.idx];
        const uint32_t end = view_.skeletonOffsets[from.idx + 1];
        for (uint32_t i = begin; i < end; ++i) {
            const auto& se = view_.skeletonEdge(i);
            if (se.real_edge == UINT32_MAX && se.twin_tree_node == to.idx) {
                return edge{i};
            }
        }
        return INVALID_EDGE;
    }

public:
    enum class NodeType { SNode, PNode, RNode };
    using SkeletonEdge = ::SkeletonEdge;
    
    explicit StaticSPQRTree(const Graph& g)
        : StaticSPQRTree(g, false) {}

    StaticSPQRTree(const Graph& g, bool graph_has_no_parallel_edges)
        : result_(std::make_unique<spqr_rust::RustSPQRResult>(
              g.raw(), graph_has_no_parallel_edges)),
          view_(*result_),
          gccGraph_(&g) { buildTree(); }

    StaticSPQRTree(
        const Graph& g,
        std::unique_ptr<spqr_rust::RustSPQRResult> ownedResult)
        : result_(std::move(ownedResult)),
          view_(*result_),
          gccGraph_(&g) {
        buildTree();
    }

    /**
     * Build via SP-Compress + Reconstruct
     *
     * contractible[v] != 0 iff vertex v is eligible for Series compression
     * (for example any non-pole interior vertex of the biconnected block)
     */
    StaticSPQRTree(const Graph& g, const uint8_t* contractible, uint32_t contractible_len)
        : result_(buildViaSpCompress_(g, contractible, contractible_len)),
          view_(*result_),
          gccGraph_(&g) {
        buildTree();
    }

    StaticSPQRTree(const Graph& g,
                   const uint8_t* contractible,
                   uint32_t contractible_len,
                   SpCompressStats* out_stats,
                   SpCompressTimings* out_timings)
        : result_(buildViaSpCompress_(
              g, contractible, contractible_len, out_stats, out_timings)),
          view_(*result_),
          gccGraph_(&g) {
        buildTree();
    }

    StaticSPQRTree(FlatData data, const Graph* gccGraph)
        : ownedFlat_(std::make_unique<FlatData>(std::move(data))),
          view_(ownedFlat_->view()),
          gccGraph_(gccGraph) {
        buildTree();
    }

    StaticSPQRTree(BorrowedFlatData data, const Graph* gccGraph)
        : borrowedFlatOwner_(std::move(data.owner)),
          view_(data.view()),
          gccGraph_(gccGraph) {
        view_.indexedSkeletonEdges = data.indexedSkeletonEdges;
        view_.readSkeletonEdge = data.readSkeletonEdge;
        view_.packedSkeletonEdges = data.packedSkeletonEdges;
        borrowTreeView_();
    }

private:
    // With deleted edges, keep the first numberOfEdges() slots with ids that have no gaps,
    // or results change. Only graphs with no deleted edges take the fast path
    static std::vector<SpCompressInputEdge> materializeHistoricalEdges_(const Graph& g)
    {
        std::vector<SpCompressInputEdge> edges;
        edges.reserve(g.numberOfEdges());
        for (uint32_t i = 0; i < g.numberOfEdges(); ++i) {
            edges.push_back(SpCompressInputEdge{
                spqr_graph_edge_src(g.raw().raw(), i),
                spqr_graph_edge_dst(g.raw().raw(), i), i});
        }
        return edges;
    }

    static std::unique_ptr<spqr_rust::RustSPQRResult> buildViaSpCompress_(
        const Graph& g, const uint8_t* contractible, uint32_t contractible_len)
    {
        if (g.numberOfEdges() != g.raw().numEdges()) {
            auto edges = materializeHistoricalEdges_(g);
            return std::make_unique<spqr_rust::RustSPQRResult>(
                g.numberOfNodes(), edges.empty() ? nullptr : edges.data(),
                static_cast<uint32_t>(edges.size()),
                edges.empty() ? 0u : static_cast<uint32_t>(edges.size()) - 1u,
                contractible, contractible_len);
        }
        return std::make_unique<spqr_rust::RustSPQRResult>(
            g.raw(), contractible, contractible_len);
    }

    static std::unique_ptr<spqr_rust::RustSPQRResult> buildViaSpCompress_(
        const Graph& g,
        const uint8_t* contractible,
        uint32_t contractible_len,
        SpCompressStats* out_stats,
        SpCompressTimings* out_timings)
    {
        if (g.numberOfEdges() != g.raw().numEdges()) {
            auto edges = materializeHistoricalEdges_(g);
            return std::make_unique<spqr_rust::RustSPQRResult>(
                g.numberOfNodes(), edges.empty() ? nullptr : edges.data(),
                static_cast<uint32_t>(edges.size()),
                edges.empty() ? 0u : static_cast<uint32_t>(edges.size()) - 1u,
                contractible, contractible_len, out_stats, out_timings);
        }
        return std::make_unique<spqr_rust::RustSPQRResult>(
            g.raw(), contractible, contractible_len, out_stats, out_timings);
    }

public:
    tree_node rootNode() const { return node{view_.root}; }
    uint32_t numberOfNodes() const { return view_.numNodes; }
    NodeType typeOf(tree_node tn) const { return view_.nodeTypes[tn.idx] == 0 ? NodeType::SNode : view_.nodeTypes[tn.idx] == 1 ? NodeType::PNode : NodeType::RNode; }
    const TreeGraph& tree() const { return tree_; }
    tree_node parent(tree_node tn) const { return node{view_.nodeParents[tn.idx]}; }


    const spqr_rust::SpqrTreeFlatView& flatView() const { return view_; }
    const Graph* gccGraph() const { return gccGraph_; }

    class SkeletonGraph {
        const spqr_rust::SpqrTreeFlatView& view_;
        const Graph* gccGraph_;
        tree_node tn_;
        uint32_t nNodes_, edgeOff_, edgeEnd_;
        uint32_t mapOff_;

        mutable std::vector<uint32_t> adjStart_;
        mutable std::vector<uint32_t> adjEdges_;
        mutable std::vector<uint32_t> adjNeighbors_;
        mutable bool adjBuilt_ = false;

        std::pair<uint32_t, uint32_t> orientedEndpoints_(uint32_t skelIdx) const {
            const auto& se = view_.skeletonEdge(skelIdx);
            if (se.real_edge == UINT32_MAX || gccGraph_ == nullptr)
                return {se.src, se.dst};
            auto gSrc = gccGraph_->source(::spqr::edge{se.real_edge});
            if (view_.nodeMapping[mapOff_ + se.src] == gSrc.idx)
                return {se.src, se.dst};
            return {se.dst, se.src};
        }

        void buildAdj_() const {
            if (adjBuilt_) return;
            const uint32_t n = nNodes_;
            // 1) degree count
            adjStart_.assign(n + 1, 0);
            for (uint32_t i = edgeOff_; i < edgeEnd_; ++i) {
                auto [s, d] = orientedEndpoints_(i);
                ++adjStart_[s + 1];
                if (d != s) ++adjStart_[d + 1];
            }
            // 2) prefix sum offsets
            for (uint32_t v = 0; v < n; ++v)
                adjStart_[v + 1] += adjStart_[v];
            // 3) bucket fill
            const uint32_t total = adjStart_[n];
            adjEdges_.assign(total, 0);
            adjNeighbors_.assign(total, 0);
            std::vector<uint32_t> cursor(adjStart_.begin(), adjStart_.begin() + n);
            for (uint32_t i = edgeOff_; i < edgeEnd_; ++i) {
                auto [s, d] = orientedEndpoints_(i);
                uint32_t ps = cursor[s]++;
                adjEdges_[ps] = i;
                adjNeighbors_[ps] = d;
                if (d != s) {
                    uint32_t pd = cursor[d]++;
                    adjEdges_[pd] = i;
                    adjNeighbors_[pd] = s;
                }
            }
            adjBuilt_ = true;
        }

    public:
        SkeletonGraph(const spqr_rust::SpqrTreeFlatView& view, tree_node tn, const Graph* gccGraph)
            : view_(view), gccGraph_(gccGraph), tn_(tn),
              nNodes_(view.skeletonNumNodes[tn.idx]),
              edgeOff_(view.skeletonOffsets[tn.idx]),
              edgeEnd_(view.skeletonOffsets[tn.idx + 1]),
              mapOff_(view.nodeMappingOffsets[tn.idx]) {}

        uint32_t numberOfNodes() const { return nNodes_; }
        uint32_t numberOfEdges() const { return edgeEnd_ - edgeOff_; }

        // source/target accept GLOBAL edge indices
        node source(edge e) const { return node{orientedEndpoints_(e.idx).first}; }
        node target(edge e) const { return node{orientedEndpoints_(e.idx).second}; }

        node firstNode() const { return nNodes_ > 0 ? node{0u} : node{}; }

        template<typename F>
        void forEachAdj(node v, F&& f) const {
            buildAdj_();
            const uint32_t begin = adjStart_[v.idx];
            const uint32_t end   = adjStart_[v.idx + 1];
            for (uint32_t k = begin; k < end; ++k)
                f(node{adjNeighbors_[k]}, edge{adjEdges_[k]});
        }
        
        struct NodesRange {
            uint32_t n;
            struct It {
                uint32_t i;
                node operator*() const { return node{i}; }
                It& operator++() { ++i; return *this; }
                It operator++(int) { It tmp = *this; ++i; return tmp; }
                bool operator!=(It o) const { return i != o.i; }
            };
            It begin() const { return {0}; }
            It end() const { return {n}; }
            uint32_t size() const { return n; }
        };
        NodesRange nodes{nNodes_};
        
        struct EdgesRange {
            uint32_t off, end_;
            struct It {
                uint32_t i;
                edge operator*() const { return edge{i}; }
                It& operator++() { ++i; return *this; }
                It operator++(int) { It tmp = *this; ++i; return tmp; }
                bool operator!=(It o) const { return i != o.i; }
            };
            It begin() const { return {off}; }
            It end() const { return {end_}; }
            uint32_t size() const { return end_ - off; }
        };
        EdgesRange edges{edgeOff_, edgeEnd_};
    };

    class Skeleton {
        const StaticSPQRTree& t_; tree_node tn_; mutable std::unique_ptr<SkeletonGraph> g_;

        SkeletonEdge edgeAt(edge e) const { return t_.view_.skeletonEdge(e.idx); }
    public:
        Skeleton(const StaticSPQRTree& t, tree_node tn) : t_(t), tn_(tn) {}
        const SkeletonGraph& getGraph() const { if (!g_) g_ = std::make_unique<SkeletonGraph>(t_.view_, tn_, t_.gccGraph_); return *g_; }
        node original(node local) const { return node{t_.view_.nodeMapping[t_.view_.nodeMappingOffsets[tn_.idx] + local.idx]}; }
        // All edge methods accept GLOBAL edge indices
        bool isVirtual(edge e) const { return edgeAt(e).real_edge == UINT32_MAX; }
        tree_node twinTreeNode(edge e) const { auto se = edgeAt(e); return se.real_edge == UINT32_MAX ? node{se.twin_tree_node} : INVALID_NODE; }
        edge realEdge(edge e) const { auto se = edgeAt(e); return se.real_edge != UINT32_MAX ? edge{se.real_edge} : INVALID_EDGE; }
        node source(edge e) const {
            const auto se = edgeAt(e);
            uint32_t s = se.src;
            uint32_t d = se.dst;
            if (se.real_edge != UINT32_MAX && t_.gccGraph_ != nullptr) {
                const uint32_t mapOff = t_.view_.nodeMappingOffsets[tn_.idx];
                const auto gSrc = t_.gccGraph_->source(edge{se.real_edge});
                if (t_.view_.nodeMapping[mapOff + s] != gSrc.idx) {
                    const uint32_t tmp = s; s = d; d = tmp;
                }
            }
            return node{s};
        }
        node target(edge e) const {
            const auto se = edgeAt(e);
            uint32_t s = se.src;
            uint32_t d = se.dst;
            if (se.real_edge != UINT32_MAX && t_.gccGraph_ != nullptr) {
                const uint32_t mapOff = t_.view_.nodeMappingOffsets[tn_.idx];
                const auto gSrc = t_.gccGraph_->source(edge{se.real_edge});
                if (t_.view_.nodeMapping[mapOff + s] != gSrc.idx) {
                    const uint32_t tmp = s; s = d; d = tmp;
                }
            }
            return node{d};
        }

        uint32_t numberOfNodes() const {
            return t_.view_.skeletonNumNodes[tn_.idx];
        }
        uint32_t numberOfEdges() const {
            return t_.view_.skeletonOffsets[tn_.idx + 1] - t_.view_.skeletonOffsets[tn_.idx];
        }

        template<typename F>
        void forEachEdge(F&& f) const {
            const auto& view = t_.view_;
            const uint32_t off = view.skeletonOffsets[tn_.idx];
            const uint32_t end = view.skeletonOffsets[tn_.idx + 1];
            const uint32_t mapOff = view.nodeMappingOffsets[tn_.idx];
            const Graph* gccGraph = t_.gccGraph_;
            for (uint32_t i = off; i < end; ++i) {
                const auto& se = view.skeletonEdge(i);
                uint32_t s = se.src, d = se.dst;
                if (se.real_edge != UINT32_MAX && gccGraph != nullptr) {
                    auto gSrc = gccGraph->source(edge{se.real_edge});
                    if (view.nodeMapping[mapOff + s] != gSrc.idx) {
                        uint32_t tmp = s; s = d; d = tmp;
                    }
                }
                f(edge{i}, node{s}, node{d});
            }
        }
    };
    
    Skeleton skeleton(tree_node tn) const { return Skeleton(*this, tn); }
    edge skeletonEdgeSrc(edge te) const { return findVirtualGlobal(tree_.source(te), tree_.target(te)); }
    edge skeletonEdgeTgt(edge te) const { return findVirtualGlobal(tree_.target(te), tree_.source(te)); }
};

using SPQRTree = StaticSPQRTree;
using Skeleton = StaticSPQRTree::Skeleton;

template<typename NA>
inline uint32_t connectedComponents(const Graph& g, NA& comp) {
    spqr_rust::RustConnectedComponents cc(g.raw());
    auto [data, len] = cc.componentsRaw();
    comp.assign(data, data + len);
    return cc.count();
}


namespace ogdf_compat {

using node = spqr::node;
constexpr node INVALID_NODE = spqr::INVALID_NODE;

class Graph;

struct edge {
    uint32_t idx;
    const Graph* g;
    
    constexpr edge() : idx(UINT32_MAX), g(nullptr) {}
    constexpr edge(uint32_t i) : idx(i), g(nullptr) {}
    constexpr edge(uint32_t i, const Graph* gr) : idx(i), g(gr) {}
    constexpr edge(std::nullptr_t) : idx(UINT32_MAX), g(nullptr) {}
    
    constexpr uint32_t index() const { return idx; }
    
    constexpr bool operator!() const { return idx == UINT32_MAX; }
    constexpr explicit operator bool() const { return idx != UINT32_MAX; }
    constexpr bool operator==(std::nullptr_t) const { return idx == UINT32_MAX; }
    constexpr bool operator!=(std::nullptr_t) const { return idx != UINT32_MAX; }
    constexpr bool operator==(edge o) const { return idx == o.idx; }
    constexpr bool operator!=(edge o) const { return idx != o.idx; }
    constexpr bool operator<(edge o) const { return idx < o.idx; }
    
    inline node source() const;
    inline node target() const;
    
    const edge* operator->() const { return this; }
};

const edge INVALID_EDGE{UINT32_MAX, nullptr};

struct adjEntry {
    node neighbor;
    edge e;
    node twinNode() const { return neighbor; }
    edge theEdge() const { return e; }
};

template<typename T>
class NodeArray {
    mutable std::vector<T> data_;
    T default_{};
    const void* graph_ = nullptr;
    uint32_t (*size_fn_)(const void*) = nullptr;

    template<typename G> static uint32_t node_count_of(const void* g) {
        return static_cast<const G*>(g)->numberOfNodes();
    }

    void sync_() const {
        if (size_fn_) {
            uint32_t n = size_fn_(graph_);
            if (data_.size() < n) data_.resize(n, default_);
        }
    }
public:
    NodeArray() = default;
    template<typename G> NodeArray(const G& g, const T& def = T())
        : data_(g.numberOfNodes(), def), default_(def),
          graph_(&g), size_fn_(&node_count_of<G>) {}
    NodeArray(size_t n, const T& def = T()) : data_(n, def), default_(def) {}

    template<typename G> void init(const G& g, const T& def = T()) {
        default_ = def;
        graph_ = &g;
        size_fn_ = &node_count_of<G>;
        data_.assign(g.numberOfNodes(), def);
    }

    T& operator[](size_t idx) {
        sync_();
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return data_[idx];
    }
    const T& operator[](size_t idx) const {
        sync_();
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return data_[idx];
    }

    T& operator()(node v) { return (*this)[v.idx]; }
    const T& operator()(node v) const { return (*this)[v.idx]; }

    size_t size() const { sync_(); return data_.size(); }
    void resize(size_t n, const T& val = T()) { data_.resize(n, val); }
    void clear() { data_.clear(); }
    template<typename Iter> void assign(Iter first, Iter last) { data_.assign(first, last); }
    void assign(size_t n, const T& val) { data_.assign(n, val); }
    auto begin() { sync_(); return data_.begin(); }
    auto end() { sync_(); return data_.end(); }
    auto begin() const { sync_(); return data_.begin(); }
    auto end() const { sync_(); return data_.end(); }
};

// Specialization for bool to avoid std::vector<bool> proxy issues
template<>
class NodeArray<bool> {
    mutable std::vector<char> data_;
    char default_ = 0;
    const void* graph_ = nullptr;
    uint32_t (*size_fn_)(const void*) = nullptr;

    template<typename G> static uint32_t node_count_of(const void* g) {
        return static_cast<const G*>(g)->numberOfNodes();
    }

    void sync_() const {
        if (size_fn_) {
            uint32_t n = size_fn_(graph_);
            if (data_.size() < n) data_.resize(n, default_);
        }
    }
public:
    NodeArray() = default;
    template<typename G> NodeArray(const G& g, bool def = false)
        : data_(g.numberOfNodes(), def ? 1 : 0), default_(def ? 1 : 0),
          graph_(&g), size_fn_(&node_count_of<G>) {}
    NodeArray(size_t n, bool def = false) : data_(n, def ? 1 : 0), default_(def ? 1 : 0) {}

    template<typename G> void init(const G& g, bool def = false) {
        default_ = def ? 1 : 0;
        graph_ = &g;
        size_fn_ = &node_count_of<G>;
        data_.assign(g.numberOfNodes(), default_);
    }

    class Ref {
        char& c_;
    public:
        Ref(char& c) : c_(c) {}
        operator bool() const { return c_ != 0; }
        Ref& operator=(bool b) { c_ = b ? 1 : 0; return *this; }
    };

    Ref operator[](size_t idx) {
        sync_();
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return Ref(data_[idx]);
    }
    bool operator[](size_t idx) const {
        sync_();
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return data_[idx] != 0;
    }

    Ref operator()(node v) { return (*this)[v.idx]; }
    bool operator()(node v) const { return (*this)[v.idx]; }

    size_t size() const { sync_(); return data_.size(); }
    void resize(size_t n, bool val = false) { data_.resize(n, val ? 1 : 0); }
    void clear() { data_.clear(); }
};

template<typename T>
class EdgeArray {
    mutable std::vector<T> data_;
    T default_{};
    const void* graph_ = nullptr;
    uint32_t (*size_fn_)(const void*) = nullptr;

    template<typename G> static uint32_t edge_count_of(const void* g) {
        return static_cast<const G*>(g)->numberOfEdges();
    }

    void sync_() const {
        if (size_fn_) {
            uint32_t n = size_fn_(graph_);
            if (data_.size() < n) data_.resize(n, default_);
        }
    }
public:
    EdgeArray() = default;
    template<typename G> EdgeArray(const G& g, const T& def = T())
        : data_(g.numberOfEdges(), def), default_(def),
          graph_(&g), size_fn_(&edge_count_of<G>) {}
    EdgeArray(size_t n, const T& def = T()) : data_(n, def), default_(def) {}

    template<typename G> void init(const G& g, const T& def = T()) {
        default_ = def;
        graph_ = &g;
        size_fn_ = &edge_count_of<G>;
        data_.assign(g.numberOfEdges(), def);
    }

    T& operator[](size_t idx) {
        sync_();
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return data_[idx];
    }
    const T& operator[](size_t idx) const {
        sync_();
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return data_[idx];
    }

    T& operator()(edge e) { return (*this)[e.idx]; }
    const T& operator()(edge e) const { return (*this)[e.idx]; }
    T& operator()(::spqr::edge e) { return (*this)[e.idx]; }
    const T& operator()(::spqr::edge e) const { return (*this)[e.idx]; }

    size_t size() const { sync_(); return data_.size(); }
    void resize(size_t n, const T& val = T()) { data_.resize(n, val); }
    void clear() { data_.clear(); }
    template<typename Iter> void assign(Iter first, Iter last) { data_.assign(first, last); }
    void assign(size_t n, const T& val) { data_.assign(n, val); }
    auto begin() { sync_(); return data_.begin(); }
    auto end() { sync_(); return data_.end(); }
    auto begin() const { sync_(); return data_.begin(); }
    auto end() const { sync_(); return data_.end(); }
};

// Specialization for bool to avoid std::vector<bool> proxy issues
template<>
class EdgeArray<bool> {
    mutable std::vector<char> data_;
    char default_ = 0;
    const void* graph_ = nullptr;
    uint32_t (*size_fn_)(const void*) = nullptr;

    template<typename G> static uint32_t edge_count_of(const void* g) {
        return static_cast<const G*>(g)->numberOfEdges();
    }

    void sync_() const {
        if (size_fn_) {
            uint32_t n = size_fn_(graph_);
            if (data_.size() < n) data_.resize(n, default_);
        }
    }
public:
    EdgeArray() = default;
    template<typename G> EdgeArray(const G& g, bool def = false)
        : data_(g.numberOfEdges(), def ? 1 : 0), default_(def ? 1 : 0),
          graph_(&g), size_fn_(&edge_count_of<G>) {}
    EdgeArray(size_t n, bool def = false) : data_(n, def ? 1 : 0), default_(def ? 1 : 0) {}

    template<typename G> void init(const G& g, bool def = false) {
        default_ = def ? 1 : 0;
        graph_ = &g;
        size_fn_ = &edge_count_of<G>;
        data_.assign(g.numberOfEdges(), default_);
    }

    class Ref {
        char& c_;
    public:
        Ref(char& c) : c_(c) {}
        operator bool() const { return c_ != 0; }
        Ref& operator=(bool b) { c_ = b ? 1 : 0; return *this; }
    };

    Ref operator[](size_t idx) {
        sync_();
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return Ref(data_[idx]);
    }
    bool operator[](size_t idx) const {
        sync_();
        if (idx >= data_.size()) data_.resize(idx + 1, default_);
        return data_[idx] != 0;
    }

    Ref operator()(edge e) { return (*this)[e.idx]; }
    bool operator()(edge e) const { return (*this)[e.idx]; }
    Ref operator()(::spqr::edge e) { return (*this)[e.idx]; }
    bool operator()(::spqr::edge e) const { return (*this)[e.idx]; }

    size_t size() const { sync_(); return data_.size(); }
    void resize(size_t n, bool val = false) { data_.resize(n, val ? 1 : 0); }
    void clear() { data_.clear(); }
};

class Graph {
    std::unique_ptr<spqr_rust::RustGraph> g_;
    mutable std::vector<adjEntry> adjCache_;

public:
    struct NodesRange {
        const Graph* g;
        struct It { uint32_t i; node operator*() const { return node{i}; } It& operator++() { ++i; return *this; } bool operator!=(It o) const { return i != o.i; } };
        It begin() const { return {0}; }
        It end() const { return {g->numberOfNodes()}; }
    };
    struct EdgesRange {
        const Graph* g;
        struct It { uint32_t i; const Graph* g; edge operator*() const { return edge{i, g}; } It& operator++() { ++i; return *this; } bool operator!=(It o) const { return i != o.i; } };
        It begin() const { return {0, g}; }
        It end() const { return {g->numberOfEdges(), g}; }
    };

    Graph() : g_(std::make_unique<spqr_rust::RustGraph>()), nodes{this}, edges{this} {}
    
    node newNode() { return node{g_->addNode()}; }
    edge newEdge(node u, node v) { return edge{g_->addEdge(u.idx, v.idx), this}; }
    
    uint32_t numberOfNodes() const { return g_->numNodes(); }
    uint32_t numberOfEdges() const { return g_->numEdges(); }
    
    node firstNode() const { return numberOfNodes() > 0 ? node{0u} : INVALID_NODE; }
    
    node source(edge e) const { return node{g_->edgeSrc(e.idx)}; }
    node target(edge e) const { return node{g_->edgeDst(e.idx)}; }
    
    NodesRange nodes;
    EdgesRange edges;
    
    template<typename F>
    void forEachAdj(node v, F&& f) const {
        g_->forEachNeighbor(v.idx, [&](uint32_t n, uint32_t e) { f(node{n}, edge{e, this}); });
    }
    
    const std::vector<adjEntry>& getAdjEntries(node v) const {
        adjCache_.clear();
        g_->forEachNeighbor(v.idx, [this](uint32_t n, uint32_t e) {
            adjCache_.push_back({node{n}, edge{e, this}});
        });
        return adjCache_;
    }
    
    uint32_t degree(node v) const { return g_->degree(v.idx); }
    
    spqr_rust::RustGraph& raw() { return *g_; }
    const spqr_rust::RustGraph& raw() const { return *g_; }
};

inline node edge::source() const { return g->source(*this); }
inline node edge::target() const { return g->target(*this); }

// BCTree / StaticSPQRTree for ogdf_compat
// (mostly copy-paste from above, but using ogdf_compat::edge)

class BCTree {
    std::unique_ptr<spqr_rust::RustBCTree> bc_;
    std::vector<bool> isCut_;
public:
    enum class BNodeType { BComp, CComp };
    enum class GNodeType { Normal, CutVertex };
    
    explicit BCTree(const Graph& g) : bc_(std::make_unique<spqr_rust::RustBCTree>(g.raw())) {
        isCut_.assign(g.numberOfNodes(), false);
        for (uint32_t v : bc_->cutVertices()) isCut_[v] = true;
    }
    
    uint32_t numberOfBComps() const { return bc_->numBlocks(); }
    uint32_t numberOfCComps() const { return bc_->numCutVertices(); }
    GNodeType typeOfGNode(node v) const { return isCut_[v.idx] ? GNodeType::CutVertex : GNodeType::Normal; }
    BNodeType typeOfBNode(node v) const { return v.idx < bc_->numBlocks() ? BNodeType::BComp : BNodeType::CComp; }
    
    std::vector<edge> hEdges(node bNode) const {
        if (bNode.idx >= bc_->numBlocks()) return {};
        auto raw = bc_->blockEdges(bNode.idx);
        std::vector<edge> r; r.reserve(raw.size());
        for (auto e : raw) r.push_back(edge{e});
        return r;
    }
    const uint32_t* hEdgesRaw(node bNode, uint32_t* out_len) const {
        if (out_len) *out_len = 0;
        if (bNode.idx >= bc_->numBlocks()) return nullptr;
        return spqr_bc_block_edges(bc_->raw(), bNode.idx, out_len);
    }
    uint32_t hEdgeCount(node bNode) const {
        uint32_t len = 0;
        (void)hEdgesRaw(bNode, &len);
        return len;
    }
    template<typename F>
    void forEachHEdge(node bNode, F&& f) const {
        uint32_t len = 0;
        const uint32_t* raw = hEdgesRaw(bNode, &len);
        for (uint32_t i = 0; i < len; ++i) f(edge{raw[i]});
    }
    edge original(edge e) const { return e; }
    node repVertex(node v, node) const { return v; }
    node bcproper(node v) const { return v; }
    
    struct BCTreeGraph {
        uint32_t n_;
        struct NodesRange {
            uint32_t n;
            struct It {
                uint32_t i;
                node operator*() const { return node{i}; }
                It& operator++() { ++i; return *this; }
                It operator++(int) { It tmp = *this; ++i; return tmp; }
                bool operator!=(It o) const { return i != o.i; }
                bool operator==(It o) const { return i == o.i; }
            };
            It begin() const { return {0}; }
            It end() const { return {n}; }
            uint32_t size() const { return n; }
        };
        NodesRange nodes{0};
        BCTreeGraph(uint32_t n) : n_(n), nodes{n} {}
        uint32_t numberOfNodes() const { return n_; }
    };
    BCTreeGraph bcTree() const { return BCTreeGraph{bc_->numBlocks() + bc_->numCutVertices()}; }
};

using tree_node = node;

class TreeGraph {
    uint32_t n_ = 0;
    std::vector<uint32_t> parents_, src_, tgt_;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> adj_;
public:
    void build(uint32_t n, const std::vector<uint32_t>& parents) {
        n_ = n; parents_ = parents; src_.clear(); tgt_.clear();
        adj_.assign(n, {});
        for (uint32_t i = 0; i < n; ++i) {
            if (parents[i] != UINT32_MAX && parents[i] != i) {
                uint32_t eIdx = src_.size();
                src_.push_back(parents[i]);
                tgt_.push_back(i);
                adj_[parents[i]].push_back({i, eIdx});
                adj_[i].push_back({parents[i], eIdx});
            }
        }
    }
    uint32_t numberOfNodes() const { return n_; }
    uint32_t numberOfEdges() const { return src_.size(); }
    node source(edge e) const { return node{src_[e.idx]}; }
    node target(edge e) const { return node{tgt_[e.idx]}; }
    template<typename F>
    void forEachAdj(node v, F&& f) const {
        for (auto& [neighbor, eIdx] : adj_[v.idx]) {
            f(node{neighbor}, edge{eIdx});
        }
    }
    
    // Zero-overhead ranges - size computed on access
    struct NodesRange {
        const TreeGraph* g;
        struct It {
            uint32_t i;
            node operator*() const { return node{i}; }
            It& operator++() { ++i; return *this; }
            It operator++(int) { It tmp = *this; ++i; return tmp; }
            bool operator!=(It o) const { return i != o.i; }
            bool operator==(It o) const { return i == o.i; }
        };
        It begin() const { return {0}; }
        It end() const { return {g->n_}; }
        uint32_t size() const { return g->n_; }
    };
    struct EdgesRange {
        const TreeGraph* g;
        struct It {
            uint32_t i;
            edge operator*() const { return edge{i}; }
            It& operator++() { ++i; return *this; }
            It operator++(int) { It tmp = *this; ++i; return tmp; }
            bool operator!=(It o) const { return i != o.i; }
            bool operator==(It o) const { return i == o.i; }
        };
        It begin() const { return {0}; }
        It end() const { return {uint32_t(g->src_.size())}; }
        uint32_t size() const { return g->src_.size(); }
    };
    
    NodesRange nodes{this};
    EdgesRange edges{this};
    node firstNode() const { return n_ > 0 ? node{0u} : node{}; }
};

class StaticSPQRTree {
    std::unique_ptr<spqr_rust::RustSPQRResult> result_;
    spqr_rust::SpqrTreeFlatView view_;
    std::vector<uint32_t> parents_;
    TreeGraph tree_;

    mutable std::unordered_map<uint64_t, uint32_t> virtualIndex_;
    mutable bool virtualIndexBuilt_ = false;

    static uint64_t packTreePair_(uint32_t from, uint32_t to) {
        return (static_cast<uint64_t>(from) << 32) | static_cast<uint64_t>(to);
    }

    void buildVirtualIndex_() const {
        if (virtualIndexBuilt_) return;
        virtualIndex_.reserve(view_.numNodes * 2);
        for (uint32_t tn = 0; tn < view_.numNodes; ++tn) {
            uint32_t s = view_.skeletonOffsets[tn];
            uint32_t e = view_.skeletonOffsets[tn + 1];
            for (uint32_t i = s; i < e; ++i) {
                const auto& se = view_.skeletonEdge(i);
                if (se.real_edge == UINT32_MAX) {
                    virtualIndex_.emplace(packTreePair_(tn, se.twin_tree_node), i);
                }
            }
        }
        virtualIndexBuilt_ = true;
    }

    void buildTree() { parents_.resize(view_.numNodes); for (uint32_t i = 0; i < view_.numNodes; ++i) parents_[i] = view_.nodeParents[i]; tree_.build(view_.numNodes, parents_); }
    edge findVirtual(tree_node from, tree_node to) const {
        buildVirtualIndex_();
        auto it = virtualIndex_.find(packTreePair_(from.idx, to.idx));
        if (it == virtualIndex_.end()) return INVALID_EDGE;
        return edge{it->second - view_.skeletonOffsets[from.idx]};
    }
    edge findVirtualGlobal(tree_node from, tree_node to) const {
        buildVirtualIndex_();
        auto it = virtualIndex_.find(packTreePair_(from.idx, to.idx));
        if (it == virtualIndex_.end()) return INVALID_EDGE;
        return edge{it->second};
    }
public:
    enum class NodeType { SNode, PNode, RNode };
    using SkeletonEdge = ::SkeletonEdge;
    
    explicit StaticSPQRTree(const Graph& g) : result_(std::make_unique<spqr_rust::RustSPQRResult>(g.raw())), view_(*result_) { buildTree(); }

    /**
     * Build via SP-Compress + Reconstruct.
     *
     * contractible is a byte mask indexed by node ID: contractible[v] != 0
     * iff vertex v is eligible for Series compression. Typically, the caller
     * marks every interior vertex of the biconnected block (= all vertices
     * except the BC-tree poles, or equivalently every vertex whose degree in
     * the block equals its degree in the global graph minus 0... in practice,
     * just all vertices that are not BCcut vertices)
     *
     * The SPQR tree returned is isomorphic to that of the regular
     * constructor StaticSPQRTree(const Graph&) (modulo as permutation of skeleton
     * edges and children).
     */
    StaticSPQRTree(const Graph& g, const uint8_t* contractible, uint32_t contractible_len)
        : result_(buildViaSpCompress_(g, contractible, contractible_len)),
          view_(*result_) {
        buildTree();
    }

private:
    static std::unique_ptr<spqr_rust::RustSPQRResult> buildViaSpCompress_(
        const Graph& g, const uint8_t* contractible, uint32_t contractible_len)
    {
        return std::make_unique<spqr_rust::RustSPQRResult>(
            g.raw(), contractible, contractible_len);
    }

public:
    tree_node rootNode() const { return node{view_.root}; }
    uint32_t numberOfNodes() const { return view_.numNodes; }
    NodeType typeOf(tree_node tn) const { return view_.nodeTypes[tn.idx] == 0 ? NodeType::SNode : view_.nodeTypes[tn.idx] == 1 ? NodeType::PNode : NodeType::RNode; }
    const TreeGraph& tree() const { return tree_; }
    tree_node parent(tree_node tn) const { return node{parents_[tn.idx]}; }

    const spqr_rust::SpqrTreeFlatView& flatView() const { return view_; }
    
    class SkeletonGraph {
        const spqr_rust::SpqrTreeFlatView& view_;
        tree_node tn_;
        uint32_t nNodes_, edgeOff_, edgeEnd_;
        mutable std::vector<uint32_t> adjStart_;
        mutable std::vector<uint32_t> adjEdges_;
        mutable std::vector<uint32_t> adjNeighbors_;
        mutable bool adjBuilt_ = false;

        void buildAdj_() const {
            if (adjBuilt_) return;
            const uint32_t n = nNodes_;
            adjStart_.assign(n + 1, 0);
            for (uint32_t i = edgeOff_; i < edgeEnd_; ++i) {
                const auto& se = view_.skeletonEdge(i);
                ++adjStart_[se.src + 1];
                if (se.dst != se.src) ++adjStart_[se.dst + 1];
            }
            for (uint32_t v = 0; v < n; ++v)
                adjStart_[v + 1] += adjStart_[v];
            const uint32_t total = adjStart_[n];
            adjEdges_.assign(total, 0);
            adjNeighbors_.assign(total, 0);
            std::vector<uint32_t> cursor(adjStart_.begin(), adjStart_.begin() + n);
            for (uint32_t i = edgeOff_; i < edgeEnd_; ++i) {
                const auto& se = view_.skeletonEdge(i);
                uint32_t ps = cursor[se.src]++;
                adjEdges_[ps] = i;
                adjNeighbors_[ps] = se.dst;
                if (se.dst != se.src) {
                    uint32_t pd = cursor[se.dst]++;
                    adjEdges_[pd] = i;
                    adjNeighbors_[pd] = se.src;
                }
            }
            adjBuilt_ = true;
        }

    public:
        SkeletonGraph(const spqr_rust::SpqrTreeFlatView& view, tree_node tn)
            : view_(view), tn_(tn),
              nNodes_(view.skeletonNumNodes[tn.idx]),
              edgeOff_(view.skeletonOffsets[tn.idx]),
              edgeEnd_(view.skeletonOffsets[tn.idx + 1]) {}
        
        uint32_t numberOfNodes() const { return nNodes_; }
        uint32_t numberOfEdges() const { return edgeEnd_ - edgeOff_; }
        node source(edge e) const { return node{view_.skeletonEdge(e.idx).src}; }
        node target(edge e) const { return node{view_.skeletonEdge(e.idx).dst}; }
        node firstNode() const { return nNodes_ > 0 ? node{0u} : node{}; }
        
        // O(deg(v)) after a single O(E_skel) build on first call.
        template<typename F>
        void forEachAdj(node v, F&& f) const {
            buildAdj_();
            const uint32_t begin = adjStart_[v.idx];
            const uint32_t end   = adjStart_[v.idx + 1];
            for (uint32_t k = begin; k < end; ++k)
                f(node{adjNeighbors_[k]}, edge{adjEdges_[k]});
        }
        
        struct NodesRange {
            uint32_t n;
            struct It {
                uint32_t i;
                node operator*() const { return node{i}; }
                It& operator++() { ++i; return *this; }
                It operator++(int) { It tmp = *this; ++i; return tmp; }
                bool operator!=(It o) const { return i != o.i; }
            };
            It begin() const { return {0}; }
            It end() const { return {n}; }
            uint32_t size() const { return n; }
        };
        NodesRange nodes{nNodes_};
        
        struct EdgesRange {
            uint32_t off, end_;
            struct It {
                uint32_t i;
                edge operator*() const { return edge{i}; }
                It& operator++() { ++i; return *this; }
                It operator++(int) { It tmp = *this; ++i; return tmp; }
                bool operator!=(It o) const { return i != o.i; }
            };
            It begin() const { return {off}; }
            It end() const { return {end_}; }
            uint32_t size() const { return end_ - off; }
        };
        EdgesRange edges{edgeOff_, edgeEnd_};
    };

    class Skeleton {
        const StaticSPQRTree& t_; tree_node tn_; mutable std::unique_ptr<SkeletonGraph> g_;
        SkeletonEdge edgeAt(edge e) const { return t_.view_.skeletonEdge(e.idx); }
    public:
        Skeleton(const StaticSPQRTree& t, tree_node tn) : t_(t), tn_(tn) {}
        const SkeletonGraph& getGraph() const { if (!g_) g_ = std::make_unique<SkeletonGraph>(t_.view_, tn_); return *g_; }
        node original(node local) const { return node{t_.view_.nodeMapping[t_.view_.nodeMappingOffsets[tn_.idx] + local.idx]}; }
        bool isVirtual(edge e) const { return edgeAt(e).real_edge == UINT32_MAX; }
        tree_node twinTreeNode(edge e) const { auto se = edgeAt(e); return se.real_edge == UINT32_MAX ? node{se.twin_tree_node} : INVALID_NODE; }
        edge realEdge(edge e) const { auto se = edgeAt(e); return se.real_edge != UINT32_MAX ? edge{se.real_edge} : INVALID_EDGE; }

        // V2 zero-alloc accessors (added 2026-04-23). Same semantics as
        // this namespace's SkeletonGraph::source/target (no reorientation).
        uint32_t numberOfNodes() const {
            return t_.view_.skeletonNumNodes[tn_.idx];
        }
        uint32_t numberOfEdges() const {
            return t_.view_.skeletonOffsets[tn_.idx + 1] - t_.view_.skeletonOffsets[tn_.idx];
        }

        template<typename F>
        void forEachEdge(F&& f) const {
            const auto& view = t_.view_;
            const uint32_t off = view.skeletonOffsets[tn_.idx];
            const uint32_t end = view.skeletonOffsets[tn_.idx + 1];
            for (uint32_t i = off; i < end; ++i) {
                const auto& se = view.skeletonEdge(i);
                f(edge{i}, node{se.src}, node{se.dst});
            }
        }
    };
    
    Skeleton skeleton(tree_node tn) const { return Skeleton(*this, tn); }
    edge skeletonEdgeSrc(edge te) const { return findVirtualGlobal(tree_.source(te), tree_.target(te)); }
    edge skeletonEdgeTgt(edge te) const { return findVirtualGlobal(tree_.target(te), tree_.source(te)); }
};

using SPQRTree = StaticSPQRTree;
using Skeleton = StaticSPQRTree::Skeleton;

inline uint32_t connectedComponents(const Graph& g, NodeArray<int>& comp) {
    spqr_rust::RustConnectedComponents cc(g.raw());
    auto [data, len] = cc.componentsRaw();
    comp.assign(data, data + len);
    return cc.count();
}

template<typename NA>
inline uint32_t connectedComponents(const Graph& g, NA& comp) {
    spqr_rust::RustConnectedComponents cc(g.raw());
    auto [data, len] = cc.componentsRaw();
    comp.assign(data, data + len);
    return cc.count();
}

}
}

namespace spqr {

template<bool Skip>
inline bool isAcyclicImpl(const Graph& G, edge skipped) {
    NodeArray<std::uint8_t> state(G, 0);
    struct Frame { node vertex; std::uint32_t cursor; };
    std::vector<Frame> stack;
    stack.reserve(G.numberOfNodes());
    for (node root : G.nodes) {
        if (state[root] != 0) continue;
        state[root] = 1;
        stack.push_back({root, G.adjCursor(root)});
        while (!stack.empty()) {
            Frame& frame = stack.back();
            node neighbor;
            edge current;
            std::uint32_t next = 0;
            bool descended = false;
            while (G.adjNext(frame.cursor, neighbor, current, next)) {
                frame.cursor = next;
                if constexpr (Skip) if (current.idx == skipped.idx) continue;
                if (G.source(current) != frame.vertex) continue;
                if (state[neighbor] == 1) return false;
                if (state[neighbor] == 0) {
                    state[neighbor] = 1;
                    stack.push_back({neighbor, G.adjCursor(neighbor)});
                    descended = true;
                    break;
                }
            }
            if (!descended) {
                state[frame.vertex] = 2;
                stack.pop_back();
            }
        }
    }
    return true;
}

inline bool isAcyclic(const Graph& G) {
    return isAcyclicImpl<false>(G, INVALID_EDGE);
}

inline bool isAcyclicWithoutEdge(const Graph& G, edge skip) {
    return isAcyclicImpl<true>(G, skip);
}

template<typename NA>
inline int strongComponents(const Graph& G, NA& comp) {
    const std::uint32_t n = G.numberOfNodes();
    comp.init(G, -1);
    std::vector<node> order;
    order.reserve(n);
    NodeArray<bool> visited(G, false);
    struct Frame { node vertex; std::uint32_t cursor; };
    std::vector<Frame> frames;
    frames.reserve(n);
    for (node root : G.nodes) {
        if (visited[root]) continue;
        visited[root] = true;
        frames.push_back({root, G.adjCursor(root)});
        while (!frames.empty()) {
            Frame& frame = frames.back();
            node neighbor;
            edge current;
            std::uint32_t next = 0;
            bool descended = false;
            while (G.adjNext(frame.cursor, neighbor, current, next)) {
                frame.cursor = next;
                if (G.source(current) != frame.vertex || visited[neighbor]) continue;
                visited[neighbor] = true;
                frames.push_back({neighbor, G.adjCursor(neighbor)});
                descended = true;
                break;
            }
            if (!descended) {
                order.push_back(frame.vertex);
                frames.pop_back();
            }
        }
    }

    std::vector<std::vector<node>> reverse(n);
    for (edge current : G.edges) {
        reverse[G.target(current).idx].push_back(G.source(current));
    }
    int count = 0;
    std::vector<node> stack;
    stack.reserve(n);
    for (std::size_t i = order.size(); i-- != 0;) {
        const node root = order[i];
        if (comp[root] != -1) continue;
        comp[root] = count;
        stack.push_back(root);
        while (!stack.empty()) {
            const node current = stack.back();
            stack.pop_back();
            for (node neighbor : reverse[current.idx]) {
                if (comp[neighbor] != -1) continue;
                comp[neighbor] = count;
                stack.push_back(neighbor);
            }
        }
        ++count;
    }
    return count;
}

}

namespace std {
    template<> struct hash<spqr::node> {
        size_t operator()(spqr::node n) const noexcept {
            return std::hash<uint32_t>{}(n.idx);
        }
    };
    template<> struct hash<spqr::edge> {
        size_t operator()(spqr::edge e) const noexcept {
            return std::hash<uint32_t>{}(e.idx);
        }
    };
}
