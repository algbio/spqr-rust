//! Query columns with full u32 values and separate one bit tags.
//! The tag bitmap follows the values in the same buffer.
use crate::sp_compress::integration::CompressAndSpqrResult;
use crate::sp_compress::{types, types32};
use crate::{NodeId, SpqrResult};

/// Input endpoints of a packed tree. Either its own rows, or the same rows borrowed from the C++ side.
pub(crate) enum EndpointColumn {
    Owned(Vec<[u32; 2]>),
    Borrowed { rows: std::ptr::NonNull<[u32; 2]>, len: usize },
}

// Whoever holds these rows must not modify them until all readers and the LogicalPlan are dropped
#[allow(unsafe_code)]
unsafe impl Send for EndpointColumn {}
#[allow(unsafe_code)]
unsafe impl Sync for EndpointColumn {}

#[allow(unsafe_code)]
impl std::ops::Deref for EndpointColumn {
    type Target = [[u32; 2]];
    fn deref(&self) -> &[[u32; 2]] {
        match self {
            Self::Owned(rows) => rows,
            // Safe because of the borrowing rule above
            Self::Borrowed { rows, len } => unsafe { std::slice::from_raw_parts(rows.as_ptr(), *len) },
        }
    }
}

impl EndpointColumn {
    pub(crate) fn heap_bytes(&self) -> u64 {
        match self {
            Self::Owned(rows) => (rows.capacity() * std::mem::size_of::<[u32; 2]>()) as u64,
            Self::Borrowed { .. } => 0,
        }
    }

    /// Uses the caller's rows if they are the same. Returns bytes freed, or 0 if anything differs.
    /// # Safety
    /// `rows` must point to `len` set rows that stay unchanged while this column is read.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn borrow_identical(&mut self, rows: *const [u32; 2], len: usize) -> u64 {
        let Self::Owned(owned) = self else { return 0; };
        let Some(pointer) = std::ptr::NonNull::new(rows as *mut [u32; 2]) else { return 0; };
        if owned.len() != len { return 0; }
        let borrowed = std::slice::from_raw_parts(rows, len);
        if owned.as_slice() != borrowed { return 0; }
        let bytes = self.heap_bytes();
        *self = Self::Borrowed { rows: pointer, len };
        bytes
    }
}

pub(crate) struct PackedWideResult {
    pub macros: Vec<types32::SpNode>,
    // N values, then ceil(N/32) tag words
    pub children: Vec<u32>,
    pub children_len: usize,
    // 3*N (u, v, value) words, then ceil(N/32) tags
    pub core_edges: Vec<u32>,
    pub core_edges_len: usize,
    pub core_nodes: Vec<NodeId>,
    pub input_endpoints: EndpointColumn,
    pub stats: types::CompressionStats,
    pub core_spqr: Option<SpqrResult>,
}

fn payload(child: types::ChildRef) -> Option<u32> {
    u32::try_from(child & types::PAYLOAD_MASK).ok()
}

fn tag_words(len: usize) -> usize {
    len / 32 + usize::from(len % 32 != 0)
}

/// Decodes a child, keeping the high bit, and the tag comes from the array position.
#[cfg(test)]
fn child_at(values: &[u32], tags: &[u32], index: usize) -> Option<u64> {
    let value = u64::from(*values.get(index)?);
    let tag = (*tags.get(index / 32)? >> (index % 32)) & 1;
    Some(value | if tag != 0 { types::TAG_BIT } else { 0 })
}

impl PackedWideResult {
    /// Checks that every id fits in 32 bits before moving any column. If one does not, the 64 bit form is kept.
    pub(super) fn try_from_wide(
        result: Box<CompressAndSpqrResult>,
    ) -> Result<Box<Self>, Box<CompressAndSpqrResult>> {
        let tree = &result.macro_tree;
        if tree.macros.len() > u32::MAX as usize
            || tree.macros.iter().any(|n| {
                u32::try_from(n.children_offset).is_err()
                    || u32::try_from(n.children_count).is_err()
            })
            || tree.children.iter().any(|&c| payload(c).is_none())
            || tree.core_edges.iter().any(|e| payload(e.child).is_none())
            || tree.children.len().checked_add(tag_words(tree.children.len())).is_none()
            || tree.core_edges.len().checked_mul(3)
                .and_then(|n| n.checked_add(tag_words(tree.core_edges.len()))).is_none()
        {
            return Err(result);
        }
        let CompressAndSpqrResult {
            macro_tree, core_spqr, core_node_remap: _, core_node_inv,
        } = *result;
        let types::SpTree {
            macros, children, core_edges, core_nodes, input_endpoints, stats,
        } = macro_tree;

        // new allocations on purpose, so the big source buffer is not kept as spare space
        let mut packed_macros = Vec::with_capacity(macros.len());
        for node in macros {
            packed_macros.push(types32::SpNode {
                kind: node.kind, _pad: node._pad, left: node.left, right: node.right,
                children_offset: node.children_offset as u32,
                children_count: node.children_count as u32,
            });
        }
        let children_len = children.len();
        let mut packed_children = vec![0u32; children_len + tag_words(children_len)];
        for (i, child) in children.into_iter().enumerate() {
            packed_children[i] = (child & types::PAYLOAD_MASK) as u32;
            if types::child_is_macro(child) {
                packed_children[children_len + i / 32] |= 1 << (i % 32);
            }
        }
        let core_edges_len = core_edges.len();
        let tags_begin = 3 * core_edges_len;
        let mut packed_edges = vec![0u32; tags_begin + tag_words(core_edges_len)];
        for (i, edge) in core_edges.into_iter().enumerate() {
            packed_edges[3 * i] = edge.u;
            packed_edges[3 * i + 1] = edge.v;
            packed_edges[3 * i + 2] = (edge.child & types::PAYLOAD_MASK) as u32;
            if types::child_is_macro(edge.child) {
                packed_edges[tags_begin + i / 32] |= 1 << (i % 32);
            }
        }
        let core_nodes = if core_node_inv.is_empty() { core_nodes } else { core_node_inv };
        Ok(Box::new(Self {
            macros: packed_macros, children: packed_children, children_len,
            core_edges: packed_edges, core_edges_len, core_nodes,
            input_endpoints: EndpointColumn::Owned(input_endpoints), stats, core_spqr,
        }))
    }

    pub(super) fn child_tags(&self) -> &[u32] {
        &self.children[self.children_len..]
    }

    pub(super) fn core_edge(&self, index: usize) -> Option<(u32, u32, u64)> {
        if index >= self.core_edges_len { return None; }
        let base = 3 * index;
        let payload = u64::from(self.core_edges[base + 2]);
        let tag = (self.core_edges[3 * self.core_edges_len + index / 32]
            >> (index % 32)) & 1;
        Some((self.core_edges[base], self.core_edges[base + 1],
            payload | if tag != 0 { types::TAG_BIT } else { 0 }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(tree: types::SpTree) -> Box<CompressAndSpqrResult> {
        Box::new(CompressAndSpqrResult::from_parts(tree, None, Vec::new(), Vec::new()))
    }

    #[test]
    fn full_u32_packed_tags_do_not_consume_the_payload_high_bit() {
        let values: [u32; 6] = [0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_fffe, 0xffff_ffff];
        let mut tree = types::SpTree::default();
        let mut expected = Vec::new();
        for i in 0..130 {
            let value = u64::from(values[i % values.len()]);
            let child = value | if i % 3 == 0 { types::TAG_BIT } else { 0 };
            expected.push(child);
            tree.children.push(child);
            tree.core_edges.push(types::CoreEdge {
                u: 0x8000_0000 + i as u32, v: u32::MAX - i as u32, child,
            });
        }
        let packed = PackedWideResult::try_from_wide(result(tree)).ok().unwrap();
        for (i, &child) in expected.iter().enumerate() {
            assert_eq!(child_at(&packed.children[..packed.children_len], packed.child_tags(), i), Some(child));
            assert_eq!(packed.core_edge(i), Some((0x8000_0000 + i as u32, u32::MAX - i as u32, child)));
        }
        assert_eq!(child_at(&packed.children[..packed.children_len], packed.child_tags(), 130), None);
        assert_eq!(packed.core_edge(130), None);
        assert_eq!(packed.children.len(), 130 + 5);
        assert_eq!(packed.core_edges.len(), 3 * 130 + 5);
    }

    #[test]
    fn full_u32_packed_unsupported_offsets_and_payloads_keep_original() {
        for (offset, count, child) in [
            (1u64 << 32, 0, 0), (0, 1u64 << 32, 0),
            (0, 0, types::TAG_BIT | (1u64 << 32)),
        ] {
            let mut tree = types::SpTree::default();
            tree.macros.push(types::SpNode {
                children_offset: offset, children_count: count, ..Default::default()
            });
            tree.children.push(child);
            let original = PackedWideResult::try_from_wide(result(tree)).err().unwrap();
            assert_eq!(original.macro_tree.macros[0].children_offset, offset);
            assert_eq!(original.macro_tree.macros[0].children_count, count);
            assert_eq!(original.macro_tree.children, [child]);
        }
    }

    #[test]
    fn full_u32_packed_moves_endpoint_and_inverse_columns_and_reduces_storage() {
        let mut tree = types::SpTree::default();
        for i in 0..97 {
            tree.macros.push(types::SpNode { children_offset: i, children_count: 1, ..Default::default() });
            tree.children.push(types::TAG_BIT | i);
            tree.core_edges.push(types::CoreEdge { u: 0, v: 1, child: i });
        }
        tree.input_endpoints = vec![[0, 1]; 97];
        tree.core_nodes = vec![NodeId(1), NodeId(2)];
        let endpoints = tree.input_endpoints.as_ptr();
        let inverse = vec![NodeId(7), NodeId(9)];
        let inverse_ptr = inverse.as_ptr();
        let original = Box::new(CompressAndSpqrResult::from_parts(tree, None, vec![0; 10], inverse));
        let packed = PackedWideResult::try_from_wide(original).ok().unwrap();
        assert_eq!(packed.input_endpoints.as_ptr(), endpoints);
        assert_eq!(packed.core_nodes.as_ptr(), inverse_ptr);
        let bytes = packed.macros.capacity() * 20 + packed.children.capacity() * 4 + packed.core_edges.capacity() * 4;
        assert!(bytes < 97 * (32 + 8 + 16));
        assert!(bytes <= 97 * (20 + 4 + 12) + 2 * 4 * 4);
    }

    #[test]
    #[allow(unsafe_code)]
    fn packed_endpoints_borrow_only_identical_rows() {
        let rows: Vec<[u32; 2]> = (0..300u32).map(|i| [i, i + 1]).collect();
        let mut column = EndpointColumn::Owned(rows.clone());
        let mut different = rows.clone();
        different[299] = [7, 7];
        // Different length or content, so the column keeps its own rows
        assert_eq!(unsafe { column.borrow_identical(rows.as_ptr(), rows.len() - 1) }, 0);
        assert_eq!(unsafe { column.borrow_identical(different.as_ptr(), different.len()) }, 0);
        assert!(matches!(column, EndpointColumn::Owned(_)));
        assert_eq!(unsafe { column.borrow_identical(std::ptr::null(), rows.len()) }, 0);
        let freed = unsafe { column.borrow_identical(rows.as_ptr(), rows.len()) };
        assert!(freed >= 300 * 8);
        assert!(matches!(column, EndpointColumn::Borrowed { .. }));
        assert_eq!(column.as_ptr(), rows.as_ptr());
        assert_eq!(&column[..], rows.as_slice());
        assert_eq!(column.heap_bytes(), 0);
        // already borrowed, so no second swap
        assert_eq!(unsafe { column.borrow_identical(rows.as_ptr(), rows.len()) }, 0);
    }
}
