use crate::sp_compress::types::INVALID_SP_NODE;
use crate::{EdgeId, NodeId};

pub const INVALID_PNODE: u32 = u32::MAX;
pub const INVALID_EDGE: EdgeId = EdgeId::INVALID;
const _: () = {
    let _ = INVALID_SP_NODE;
};

pub const PK_ATOMIC: u8 = 0;
pub const PK_SERIES: u8 = 1;
pub const PK_PARALLEL: u8 = 2;

#[derive(Clone, Copy, Debug)]
pub struct PNode {
    pub kind: u8,
    pub alive: bool,
    pub left_kid: u32,
    pub right_kid: u32,
    pub left: NodeId,
    pub right: NodeId,
    pub prev: u32,
    pub next: u32,
    pub edge_id: EdgeId,
}

impl Default for PNode {
    fn default() -> Self {
        PNode {
            kind: 0,
            alive: false,
            left_kid: INVALID_PNODE,
            right_kid: INVALID_PNODE,
            left: NodeId::INVALID,
            right: NodeId::INVALID,
            prev: INVALID_PNODE,
            next: INVALID_PNODE,
            edge_id: INVALID_EDGE,
        }
    }
}

pub struct PNodeArena {
    pub pool: Vec<PNode>,
}

impl PNodeArena {
    pub fn new() -> Self {
        PNodeArena { pool: Vec::new() }
    }

    pub fn reserve(&mut self, capacity: usize) {
        self.pool.reserve(capacity);
    }

    #[inline]
    pub fn make_atomic(&mut self, u: NodeId, v: NodeId, eid: EdgeId) -> u32 {
        let id = self.pool.len() as u32;
        self.pool.push(PNode {
            kind: PK_ATOMIC,
            alive: true,
            left_kid: INVALID_PNODE,
            right_kid: INVALID_PNODE,
            left: u,
            right: v,
            prev: INVALID_PNODE,
            next: INVALID_PNODE,
            edge_id: eid,
        });
        id
    }

    pub fn bulk_init_atomic(&mut self, edges: &[crate::sp_compress::types::InputEdge]) -> u32 {
        let start = self.pool.len() as u32;
        self.pool.reserve(edges.len());
        for ie in edges {
            self.pool.push(PNode {
                kind: PK_ATOMIC,
                alive: true,
                left_kid: INVALID_PNODE,
                right_kid: INVALID_PNODE,
                left: ie.u,
                right: ie.v,
                prev: INVALID_PNODE,
                next: INVALID_PNODE,
                edge_id: ie.original_edge_id,
            });
        }
        start
    }

    pub fn make_series_pair(&mut self, left: NodeId, right: NodeId, kid_a: u32, kid_b: u32) -> u32 {
        self.pool[kid_a as usize].prev = INVALID_PNODE;
        self.pool[kid_a as usize].next = kid_b;
        self.pool[kid_b as usize].prev = kid_a;
        self.pool[kid_b as usize].next = INVALID_PNODE;

        let id = self.pool.len() as u32;
        self.pool.push(PNode {
            kind: PK_SERIES,
            alive: true,
            left_kid: kid_a,
            right_kid: kid_b,
            left,
            right,
            prev: INVALID_PNODE,
            next: INVALID_PNODE,
            edge_id: INVALID_EDGE,
        });
        id
    }

    pub fn make_parallel(&mut self, u: NodeId, v: NodeId, kids: &[u32]) -> u32 {
        self.make_parallel_spliced(u, v, kids)
    }

    pub fn make_parallel_with_scratch(
        &mut self,
        u: NodeId,
        v: NodeId,
        kids: &[u32],
        flat_kids: &mut Vec<u32>,
    ) -> u32 {
        // Some callers keep this buffer. Clearing it avoids copying the children of a flat P node
        flat_kids.clear();
        self.make_parallel_spliced(u, v, kids)
    }

    fn make_parallel_spliced(&mut self, u: NodeId, v: NodeId, kids: &[u32]) -> u32 {
        let id = self.pool.len() as u32;
        self.pool.push(PNode {
            kind: PK_PARALLEL,
            alive: true,
            left_kid: INVALID_PNODE,
            right_kid: INVALID_PNODE,
            left: u,
            right: v,
            prev: INVALID_PNODE,
            next: INVALID_PNODE,
            edge_id: INVALID_EDGE,
        });

        let mut first = INVALID_PNODE;
        let mut last = INVALID_PNODE;
        for &k in kids {
            let (kid_first, kid_last) = if self.pool[k as usize].kind == PK_PARALLEL {
                let kid_first = self.pool[k as usize].left_kid;
                let kid_last = self.pool[k as usize].right_kid;
                self.pool[k as usize].alive = false;
                self.pool[k as usize].left_kid = INVALID_PNODE;
                self.pool[k as usize].right_kid = INVALID_PNODE;
                (kid_first, kid_last)
            } else {
                // a live root is not in a sibling chain yet
                self.pool[k as usize].prev = INVALID_PNODE;
                self.pool[k as usize].next = INVALID_PNODE;
                (k, k)
            };

            if kid_first == INVALID_PNODE {
                continue;
            }
            if first == INVALID_PNODE {
                first = kid_first;
            } else {
                self.link_path_ends(last, kid_first);
            }
            last = kid_last;
        }

        if first == INVALID_PNODE {
            self.pool[id as usize].alive = false;
            return id;
        }

        self.pool[id as usize].left_kid = first;
        self.pool[id as usize].right_kid = last;
        id
    }

    pub fn reverse_series_children(&mut self, series_pnode: u32) {
        let n = &mut self.pool[series_pnode as usize];
        std::mem::swap(&mut n.left_kid, &mut n.right_kid);
        std::mem::swap(&mut n.left, &mut n.right);
    }

    // The parent's left or right child sets the chain direction,
    // so flipping a series never rewrites it
    #[inline]
    pub fn next_child(&self, parent: u32, previous: u32, current: u32) -> u32 {
        if current == self.pool[parent as usize].right_kid {
            return INVALID_PNODE;
        }
        let node = &self.pool[current as usize];
        if node.prev != INVALID_PNODE && node.prev != previous {
            node.prev
        } else if node.next != INVALID_PNODE && node.next != previous {
            node.next
        } else {
            INVALID_PNODE
        }
    }

    fn link_path_ends(&mut self, left: u32, right: u32) {
        debug_assert_ne!(left, INVALID_PNODE);
        debug_assert_ne!(right, INVALID_PNODE);
        debug_assert_ne!(left, right);

        if self.pool[left as usize].next == INVALID_PNODE {
            self.pool[left as usize].next = right;
        } else {
            debug_assert_eq!(self.pool[left as usize].prev, INVALID_PNODE);
            self.pool[left as usize].prev = right;
        }

        if self.pool[right as usize].prev == INVALID_PNODE {
            self.pool[right as usize].prev = left;
        } else {
            debug_assert_eq!(self.pool[right as usize].next, INVALID_PNODE);
            self.pool[right as usize].next = left;
        }
    }

    #[inline]
    pub fn combine_series(
        &mut self,
        pivot: NodeId,
        left_endpoint: NodeId,
        right_endpoint: NodeId,
        kid_a: u32,
        kid_b: u32,
    ) -> u32 {
        let a_is_series = self.pool[kid_a as usize].kind == PK_SERIES;
        let b_is_series = self.pool[kid_b as usize].kind == PK_SERIES;

        if a_is_series {
            if self.pool[kid_a as usize].right == pivot {
            } else if self.pool[kid_a as usize].left == pivot {
                self.reverse_series_children(kid_a);
            }
        }

        if b_is_series {
            if self.pool[kid_b as usize].left == pivot {
            } else if self.pool[kid_b as usize].right == pivot {
                self.reverse_series_children(kid_b);
            }
        }

        if a_is_series && b_is_series {
            let a_last = self.pool[kid_a as usize].right_kid;
            let b_first = self.pool[kid_b as usize].left_kid;
            let b_last = self.pool[kid_b as usize].right_kid;

            self.link_path_ends(a_last, b_first);

            self.pool[kid_a as usize].right_kid = b_last;
            self.pool[kid_a as usize].left = left_endpoint;
            self.pool[kid_a as usize].right = right_endpoint;

            self.pool[kid_b as usize].alive = false;
            self.pool[kid_b as usize].left_kid = INVALID_PNODE;
            self.pool[kid_b as usize].right_kid = INVALID_PNODE;
            return kid_a;
        }

        if a_is_series && !b_is_series {
            let a_last = self.pool[kid_a as usize].right_kid;
            self.pool[kid_b as usize].prev = INVALID_PNODE;
            self.pool[kid_b as usize].next = INVALID_PNODE;
            self.link_path_ends(a_last, kid_b);
            self.pool[kid_a as usize].right_kid = kid_b;
            self.pool[kid_a as usize].left = left_endpoint;
            self.pool[kid_a as usize].right = right_endpoint;
            return kid_a;
        }

        if !a_is_series && b_is_series {
            let b_first = self.pool[kid_b as usize].left_kid;
            self.pool[kid_a as usize].prev = INVALID_PNODE;
            self.pool[kid_a as usize].next = INVALID_PNODE;
            self.link_path_ends(kid_a, b_first);
            self.pool[kid_b as usize].left_kid = kid_a;
            self.pool[kid_b as usize].left = left_endpoint;
            self.pool[kid_b as usize].right = right_endpoint;
            return kid_b;
        }

        self.make_series_pair(left_endpoint, right_endpoint, kid_a, kid_b)
    }

    pub fn drop_storage(&mut self) {
        self.pool = Vec::new();
    }
}

impl Default for PNodeArena {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn children(arena: &PNodeArena, parent: u32) -> Vec<u32> {
        let mut result = Vec::new();
        let mut previous = INVALID_PNODE;
        let mut current = arena.pool[parent as usize].left_kid;
        while current != INVALID_PNODE {
            result.push(current);
            let next = arena.next_child(parent, previous, current);
            previous = current;
            current = next;
        }
        result
    }

    #[test]
    fn make_atomic_basic() {
        let mut a = PNodeArena::new();
        let id = a.make_atomic(NodeId(0), NodeId(1), EdgeId(7));
        assert_eq!(id, 0);
        assert_eq!(a.pool[0].kind, PK_ATOMIC);
        assert!(a.pool[0].alive);
        assert_eq!(a.pool[0].edge_id, EdgeId(7));
    }

    #[test]
    fn series_pair_chain() {
        let mut a = PNodeArena::new();
        let e1 = a.make_atomic(NodeId(0), NodeId(1), EdgeId(0));
        let e2 = a.make_atomic(NodeId(1), NodeId(2), EdgeId(1));
        let s = a.make_series_pair(NodeId(0), NodeId(2), e1, e2);
        assert_eq!(a.pool[s as usize].kind, PK_SERIES);
        assert_eq!(a.pool[s as usize].left_kid, e1);
        assert_eq!(a.pool[s as usize].right_kid, e2);
        assert_eq!(a.pool[e1 as usize].next, e2);
        assert_eq!(a.pool[e2 as usize].prev, e1);
    }

    #[test]
    fn parallel_inlines_parallel_kids() {
        let mut a = PNodeArena::new();
        let e1 = a.make_atomic(NodeId(0), NodeId(1), EdgeId(0));
        let e2 = a.make_atomic(NodeId(0), NodeId(1), EdgeId(1));
        let p1 = a.make_parallel(NodeId(0), NodeId(1), &[e1, e2]);

        let e3 = a.make_atomic(NodeId(0), NodeId(1), EdgeId(2));
        let p2 = a.make_parallel(NodeId(0), NodeId(1), &[p1, e3]);

        assert!(!a.pool[p1 as usize].alive);

        assert_eq!(children(&a, p2), vec![e1, e2, e3]);
    }

    #[test]
    fn combine_series_atomic_atomic() {
        let mut a = PNodeArena::new();
        let e1 = a.make_atomic(NodeId(0), NodeId(1), EdgeId(0));
        let e2 = a.make_atomic(NodeId(1), NodeId(2), EdgeId(1));

        let s = a.combine_series(NodeId(1), NodeId(0), NodeId(2), e1, e2);
        assert_eq!(a.pool[s as usize].kind, PK_SERIES);
        assert_eq!(a.pool[s as usize].left, NodeId(0));
        assert_eq!(a.pool[s as usize].right, NodeId(2));
    }

    #[test]
    fn combine_series_absorbs_existing_series() {
        let mut a = PNodeArena::new();

        let e0 = a.make_atomic(NodeId(0), NodeId(1), EdgeId(0));
        let e1 = a.make_atomic(NodeId(1), NodeId(2), EdgeId(1));
        let s_existing = a.make_series_pair(NodeId(0), NodeId(2), e0, e1);

        let e2 = a.make_atomic(NodeId(2), NodeId(3), EdgeId(2));

        let s = a.combine_series(NodeId(2), NodeId(0), NodeId(3), s_existing, e2);

        assert_eq!(s, s_existing);
        assert_eq!(a.pool[s as usize].left, NodeId(0));
        assert_eq!(a.pool[s as usize].right, NodeId(3));

        assert_eq!(children(&a, s), vec![e0, e1, e2]);
    }

    #[test]
    fn combine_series_reorients() {
        let mut a = PNodeArena::new();

        let e0 = a.make_atomic(NodeId(2), NodeId(1), EdgeId(0));
        let e1 = a.make_atomic(NodeId(1), NodeId(0), EdgeId(1));
        let s_existing = a.make_series_pair(NodeId(2), NodeId(0), e0, e1);

        let e2 = a.make_atomic(NodeId(2), NodeId(3), EdgeId(2));

        let s = a.combine_series(NodeId(2), NodeId(0), NodeId(3), s_existing, e2);

        assert_eq!(a.pool[s as usize].left, NodeId(0));
        assert_eq!(a.pool[s as usize].right, NodeId(3));
    }

    #[test]
    fn reversing_a_series_only_swaps_its_logical_ends() {
        let mut a = PNodeArena::new();
        let e0 = a.make_atomic(NodeId(0), NodeId(1), EdgeId(0));
        let e1 = a.make_atomic(NodeId(1), NodeId(2), EdgeId(1));
        let e2 = a.make_atomic(NodeId(2), NodeId(3), EdgeId(2));
        let s = a.make_series_pair(NodeId(0), NodeId(2), e0, e1);
        let s = a.combine_series(NodeId(2), NodeId(0), NodeId(3), s, e2);
        let links: Vec<(u32, u32)> = [e0, e1, e2]
            .iter()
            .map(|&edge| {
                let node = a.pool[edge as usize];
                (node.prev, node.next)
            })
            .collect();

        for _ in 0..10_001 {
            a.reverse_series_children(s);
        }

        assert_eq!(children(&a, s), vec![e2, e1, e0]);
        let links_after: Vec<(u32, u32)> = [e0, e1, e2]
            .iter()
            .map(|&edge| {
                let node = a.pool[edge as usize];
                (node.prev, node.next)
            })
            .collect();
        assert_eq!(links_after, links);
    }

    #[test]
    fn nested_parallel_nodes_are_spliced_without_changing_order() {
        let mut a = PNodeArena::new();
        let mut expected = Vec::new();
        let first = a.make_atomic(NodeId(0), NodeId(1), EdgeId(0));
        expected.push(first);
        let mut root = first;
        for edge_id in 1..4096 {
            let edge = a.make_atomic(NodeId(0), NodeId(1), EdgeId(edge_id));
            expected.push(edge);
            root = a.make_parallel(NodeId(0), NodeId(1), &[root, edge]);
        }
        assert_eq!(children(&a, root), expected);
    }
}
