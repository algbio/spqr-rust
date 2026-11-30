//! Packs the 64 bit series and parallel part data while a query builds its core, which never reads it.
//! Each part takes 12 bytes and each child 40 bits. If anything does not fit, nothing is packed.

use crate::sp_compress::wide::{
    child_as_macro, child_is_macro, make_child_macro, ChildRef, SpNode, SpTree, SP_KIND_PARALLEL,
    SP_KIND_SERIES,
};

const TAG40: u64 = 1 << 39;
const MASK40: u64 = (1 << 40) - 1;
const BYTES40: usize = 5;
/// Spare bytes after the last 5 byte cell, since cells are read as unaligned u64s.
const SLACK40: usize = 8 - BYTES40;

/// Smaller lists are not parked. The saving would be tiny.
pub(crate) const PARK_MIN_ROWS: usize = 1 << 16;

#[cfg(test)]
thread_local! {
    static PARK_TEST_MIN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static PARK_TEST_COUNT: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// Test only. Lowers the minimum size for packing on this thread.
#[cfg(test)]
pub(crate) fn with_park_min_rows<R>(min: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<usize>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PARK_TEST_MIN.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(PARK_TEST_MIN.with(|cell| cell.replace(Some(min))));
    f()
}

/// Test only. Counts the part lists and child columns packed away on this thread since the last call.
#[cfg(test)]
pub(crate) fn take_park_counts() -> (u32, u32) {
    PARK_TEST_COUNT.with(|cell| cell.replace((0, 0)))
}

#[inline]
fn note_park(core_children: bool) {
    #[cfg(test)]
    PARK_TEST_COUNT.with(|cell| {
        let (macros, children) = cell.get();
        cell.set(if core_children { (macros, children + 1) } else { (macros + 1, children) });
    });
    #[cfg(not(test))]
    let _ = core_children;
}

pub(crate) fn park_min_rows() -> usize {
    #[cfg(test)]
    if let Some(min) = PARK_TEST_MIN.with(|cell| cell.get()) {
        return min;
    }
    PARK_MIN_ROWS
}

fn parking_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BF_DISABLE_WIDE_CORE_CATALOGUE_PARKING").is_none())
}

fn profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BF_PROFILE_QUERY_MEMORY").is_some())
}

/// Child references packed in 5 byte little endian cells.
pub(crate) struct PackedChildren40 {
    bytes: Vec<u8>,
    len: usize,
}

impl PackedChildren40 {
    #[inline(always)]
    fn encode(child: ChildRef) -> Option<u64> {
        if child_is_macro(child) {
            let payload = child_as_macro(child);
            (payload < TAG40).then_some(payload | TAG40)
        } else {
            (child < TAG40).then_some(child)
        }
    }

    #[inline(always)]
    fn decode(cell: u64) -> ChildRef {
        if cell & TAG40 != 0 {
            make_child_macro(cell & (TAG40 - 1))
        } else {
            cell
        }
    }

    /// Copies `children` into 5 byte cells, or returns `None` if one doesn't fit in 40 bits.
    #[allow(unsafe_code)]
    pub(crate) fn encode_slice(children: &[ChildRef]) -> Option<Self> {
        let len = children.len();
        let size = len.checked_mul(BYTES40)?.checked_add(SLACK40)?;
        let mut bytes: Vec<u8> = Vec::new();
        bytes.try_reserve_exact(size).ok()?;
        let base = bytes.as_mut_ptr();
        for (index, &child) in children.iter().enumerate() {
            let cell = Self::encode(child)?;
            // Safe because index*5 + 8 <= size <= capacity, and each write only spills into cells written later
            unsafe { base.add(index * BYTES40).cast::<u64>().write_unaligned(cell.to_le()) };
        }
        if len == 0 {
            // Safe because capacity >= SLACK40, and the slack is zeroed
            unsafe { base.write_bytes(0, SLACK40) };
        }
        // Safe because every byte below size was written (or zeroed for an empty column)
        unsafe { bytes.set_len(size) };
        Some(Self { bytes, len })
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    #[allow(unsafe_code)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn get(&self, index: usize) -> Option<ChildRef> {
        if index >= self.len {
            return None;
        }
        // Safe because index < len, so index*5 + 8 <= bytes.len()
        let word = unsafe { self.bytes.as_ptr().add(index * BYTES40).cast::<u64>().read_unaligned() };
        Some(Self::decode(u64::from_le(word) & MASK40))
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.bytes.capacity()
    }

    /// Decodes the whole column, with no spare capacity.
    #[allow(unsafe_code)]
    pub(crate) fn decode_all(&self) -> Vec<ChildRef> {
        let base = self.bytes.as_ptr();
        (0..self.len)
            .map(|index| {
                // Safe for the same reason as in `get`
                let word = unsafe { base.add(index * BYTES40).cast::<u64>().read_unaligned() };
                Self::decode(u64::from_le(word) & MASK40)
            })
            .collect()
    }
}

/// 12 byte group row with left, right, and a kind bit (set for parallel) above 31 offset bits.
type CompactMacroRow = [u32; 3];
const OFFSET_BITS: u32 = 31;
const OFFSET_MASK: u32 = (1 << OFFSET_BITS) - 1;
const PARALLEL_BIT: u32 = 1 << OFFSET_BITS;

/// One series or parallel part, read back from the packed list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ParkedMacro {
    pub(crate) kind: u8,
    pub(crate) left: u32,
    pub(crate) right: u32,
    pub(crate) children_offset: u64,
    pub(crate) children_count: u64,
}

/// Packed rows of the compressed SP parts and their children, kept while the core is built.
/// Each row has left, right, a kind bit and the low 31 offset bits, and `wraps` gives the high bits.
pub(crate) struct ParkedMacroCatalogue {
    rows: Vec<CompactMacroRow>,
    wraps: Vec<usize>,
    end: u64,
    children: PackedChildren40,
    /// Byte size of the unpacked data, for diagnostics.
    full_bytes: usize,
}

impl ParkedMacroCatalogue {
    fn encode_rows(macros: &[SpNode]) -> Option<(Vec<CompactMacroRow>, Vec<usize>, u64)> {
        let mut rows: Vec<CompactMacroRow> = Vec::new();
        rows.try_reserve_exact(macros.len()).ok()?;
        let mut wraps = Vec::new();
        let mut offset = 0u64;
        for (index, node) in macros.iter().enumerate() {
            if !(node.kind == SP_KIND_SERIES || node.kind == SP_KIND_PARALLEL)
                || node._pad != [0; 3]
                || node.children_offset != offset
            {
                return None;
            }
            let left = u32::try_from(node.left).ok()?;
            let right = u32::try_from(node.right).ok()?;
            while (wraps.len() as u64) < offset >> OFFSET_BITS {
                wraps.push(index);
            }
            let kind = if node.kind == SP_KIND_PARALLEL { PARALLEL_BIT } else { 0 };
            rows.push([left, right, kind | (offset as u32 & OFFSET_MASK)]);
            offset = offset.checked_add(node.children_count)?;
        }
        Some((rows, wraps, offset))
    }

    #[inline(always)]
    fn offset(&self, index: usize) -> u64 {
        if index >= self.rows.len() {
            return self.end;
        }
        let high = if self.wraps.is_empty() { 0 } else { self.wraps.partition_point(|&first| first <= index) };
        ((high as u64) << OFFSET_BITS) | u64::from(self.rows[index][2] & OFFSET_MASK)
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    pub(crate) fn children(&self) -> &PackedChildren40 {
        &self.children
    }

    /// Merged node `index`, same as the `SpNode` row.
    #[inline]
    pub(crate) fn node(&self, index: usize) -> Option<ParkedMacro> {
        let &[left, right, packed] = self.rows.get(index)?;
        let begin = self.offset(index);
        let end = self.offset(index + 1);
        let parallel = packed & PARALLEL_BIT != 0;
        Some(ParkedMacro {
            kind: if parallel { SP_KIND_PARALLEL } else { SP_KIND_SERIES },
            left,
            right,
            children_offset: begin,
            children_count: end - begin,
        })
    }

    pub(crate) fn heap_bytes(&self) -> u64 {
        (self.rows.capacity() * std::mem::size_of::<CompactMacroRow>()
            + self.wraps.capacity() * std::mem::size_of::<usize>()
            + self.children.heap_bytes()) as u64
    }

    fn decode_rows(&self) -> Vec<SpNode> {
        (0..self.rows.len())
            .map(|index| {
                // rows are always complete, so `node` can't fail here
                let node = self.node(index).unwrap_or(ParkedMacro {
                    kind: 0, left: 0, right: 0, children_offset: 0, children_count: 0,
                });
                SpNode {
                    kind: node.kind,
                    _pad: [0; 3],
                    left: u64::from(node.left),
                    right: u64::from(node.right),
                    children_offset: node.children_offset,
                    children_count: node.children_count,
                }
            })
            .collect()
    }

    /// Moves `tree.macros` and `tree.children` into a packed form.
    /// Returns `None` and leaves the tree alone if a value doesn't fit or the tree is small.
    pub(crate) fn park(tree: &mut SpTree) -> Option<Self> {
        if !parking_enabled() || tree.macros.len().saturating_add(tree.children.len()) < park_min_rows() {
            return None;
        }
        let (rows, wraps, end) = Self::encode_rows(&tree.macros)?;
        let children = PackedChildren40::encode_slice(&tree.children)?;
        let full_bytes = tree.macros.len() * std::mem::size_of::<SpNode>()
            + tree.children.len() * std::mem::size_of::<ChildRef>();
        tree.macros = Vec::new();
        tree.children = Vec::new();
        note_park(false);
        let parked = Self { rows, wraps, end, children, full_bytes };
        parked.report("macro_catalogue_parked");
        Some(parked)
    }

    /// Puts the original columns back into `tree`, with no spare capacity.
    pub(crate) fn restore(self, tree: &mut SpTree) {
        debug_assert!(tree.macros.is_empty() && tree.children.is_empty());
        tree.macros = self.decode_rows();
        let Self { rows, children, .. } = self;
        drop(rows);
        tree.children = children.decode_all();
    }

    fn report(&self, stage: &str) {
        if profile_enabled() && self.rows.len().saturating_add(self.children.len()) >= PARK_MIN_ROWS {
            eprintln!(
                "[wide-query-core-park] stage={stage} macros={} macro_children={} parked_bytes={} full_bytes={}",
                self.rows.len(),
                self.children.len(),
                self.heap_bytes(),
                self.full_bytes,
            );
        }
    }
}

/// Core child column, packed in 40 bit cells while the core is built, or left as is.
pub(crate) enum ParkedCoreChildren {
    Plain(Vec<ChildRef>),
    Packed(PackedChildren40),
}

impl ParkedCoreChildren {
    pub(crate) fn park(children: Vec<ChildRef>) -> Self {
        if !parking_enabled() || children.len() < park_min_rows() {
            return Self::Plain(children);
        }
        match PackedChildren40::encode_slice(&children) {
            Some(packed) => {
                if profile_enabled() && children.len() >= PARK_MIN_ROWS {
                    eprintln!(
                        "[wide-query-core-park] stage=core_children_parked core_children={} parked_bytes={} full_bytes={}",
                        children.len(),
                        packed.heap_bytes(),
                        children.len() * std::mem::size_of::<ChildRef>(),
                    );
                }
                drop(children);
                note_park(true);
                Self::Packed(packed)
            }
            None => Self::Plain(children),
        }
    }

    pub(crate) fn restore(self) -> Vec<ChildRef> {
        match self {
            Self::Plain(children) => children,
            Self::Packed(packed) => packed.decode_all(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sp_compress::wide::{make_child_edge, SP_KIND_PARALLEL, SP_KIND_SERIES};
    use crate::wide::EdgeId;

    fn tree_with(macros: Vec<SpNode>, children: Vec<ChildRef>) -> SpTree {
        SpTree { macros, children, ..Default::default() }
    }

    fn contiguous(counts: &[(u8, u64, u64, u64)]) -> Vec<SpNode> {
        let mut offset = 0;
        counts
            .iter()
            .map(|&(kind, left, right, count)| {
                let node = SpNode { kind, _pad: [0; 3], left, right, children_offset: offset, children_count: count };
                offset += count;
                node
            })
            .collect()
    }

    fn same_nodes(a: &[SpNode], b: &[SpNode]) -> bool {
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| {
                x.kind == y.kind
                    && x._pad == y._pad
                    && x.left == y.left
                    && x.right == y.right
                    && x.children_offset == y.children_offset
                    && x.children_count == y.children_count
            })
    }

    #[test]
    fn packed_children_round_trip_extremes() {
        let values = vec![
            0,
            1,
            make_child_edge(EdgeId(TAG40 - 1)),
            make_child_macro(0),
            make_child_macro(TAG40 - 1),
            make_child_edge(EdgeId(0x12_3456_789a)),
            make_child_macro(0x7f_ffff_fffe),
        ];
        let packed = PackedChildren40::encode_slice(&values).expect("fits");
        assert_eq!(packed.len(), values.len());
        assert_eq!(packed.heap_bytes(), values.len() * 5 + 3);
        for (index, &value) in values.iter().enumerate() {
            assert_eq!(packed.get(index), Some(value));
        }
        assert_eq!(packed.get(values.len()), None);
        assert_eq!(packed.decode_all(), values);
        let empty = PackedChildren40::encode_slice(&[]).expect("empty");
        assert!(empty.decode_all().is_empty());
        // values over 40 bits are refused
        assert!(PackedChildren40::encode_slice(&[make_child_edge(EdgeId(TAG40))]).is_none());
        assert!(PackedChildren40::encode_slice(&[make_child_macro(TAG40)]).is_none());
    }

    #[test]
    fn macro_catalogue_round_trip_is_exact() {
        let macros = contiguous(&[
            (SP_KIND_SERIES, 7, 3, 3),
            (SP_KIND_PARALLEL, 0, u64::from(u32::MAX), 2),
            (SP_KIND_SERIES, 5, 5, 0),
            (SP_KIND_PARALLEL, 9, 1, 11),
        ]);
        let total = macros.iter().map(|m| m.children_count).sum::<u64>() as usize;
        let children: Vec<ChildRef> = (0..total as u64)
            .map(|i| if i % 3 == 0 { make_child_macro(i % 4) } else { make_child_edge(EdgeId(i * 977)) })
            .collect();
        let mut tree = tree_with(macros.clone(), children.clone());
        let parked = with_park_min_rows(0, || ParkedMacroCatalogue::park(&mut tree)).expect("admitted");
        assert!(tree.macros.is_empty() && tree.children.is_empty());
        assert_eq!(parked.len(), macros.len());
        for (index, m) in macros.iter().enumerate() {
            let node = parked.node(index).expect("row");
            assert_eq!((node.kind, u64::from(node.left), u64::from(node.right), node.children_offset, node.children_count),
                       (m.kind, m.left, m.right, m.children_offset, m.children_count));
            for c in 0..m.children_count as usize {
                assert_eq!(parked.children().get(node.children_offset as usize + c),
                           Some(children[m.children_offset as usize + c]));
            }
        }
        assert!(parked.node(macros.len()).is_none());
        parked.restore(&mut tree);
        assert!(same_nodes(&tree.macros, &macros));
        assert_eq!(tree.children, children);
        assert_eq!(tree.macros.capacity(), macros.len());
        assert_eq!(tree.children.capacity(), children.len());
    }

    #[test]
    fn macro_offsets_beyond_u32_are_exact() {
        // counts that cross several 2^31 windows, jump two, or land on a window edge
        let macros = contiguous(&[
            (SP_KIND_SERIES, 1, 2, (1 << 31) - 1),
            (SP_KIND_PARALLEL, 2, 3, 1),
            (SP_KIND_PARALLEL, 2, 3, 3_000_000_000),
            (SP_KIND_SERIES, 3, 4, 9_000_000_000),
            (SP_KIND_PARALLEL, 4, 5, 0),
            (SP_KIND_PARALLEL, u32::MAX as u64, 0, 7),
            (SP_KIND_SERIES, 5, 6, 7),
        ]);
        let (rows, wraps, end) = ParkedMacroCatalogue::encode_rows(&macros).expect("fits");
        let parked = ParkedMacroCatalogue {
            rows, wraps, end,
            children: PackedChildren40::encode_slice(&[]).expect("empty"),
            full_bytes: 0,
        };
        assert!(same_nodes(&parked.decode_rows(), &macros));
    }

    #[test]
    fn macro_catalogue_refusals_keep_the_tree() {
        let base = contiguous(&[(SP_KIND_SERIES, 1, 2, 2), (SP_KIND_PARALLEL, 3, 4, 2)]);
        let children: Vec<ChildRef> = vec![1, 2, 3, make_child_macro(0)];
        let mut cases = Vec::new();
        let mut gap = base.clone();
        gap[1].children_offset = 3;
        cases.push(gap);
        let mut wide_left = base.clone();
        wide_left[0].left = u64::from(u32::MAX) + 1;
        cases.push(wide_left);
        let mut wide_right = base.clone();
        wide_right[1].right = u64::MAX;
        cases.push(wide_right);
        let mut pad = base.clone();
        pad[1]._pad = [0, 1, 0];
        cases.push(pad);
        for kind in [0u8, 3, 4] {
            let mut odd = base.clone();
            odd[0].kind = kind;
            cases.push(odd);
        }
        for macros in cases {
            let mut tree = tree_with(macros.clone(), children.clone());
            assert!(with_park_min_rows(0, || ParkedMacroCatalogue::park(&mut tree)).is_none());
            assert!(same_nodes(&tree.macros, &macros));
            assert_eq!(tree.children, children);
        }
        let mut wide_child = tree_with(base.clone(), vec![1, 2, make_child_edge(EdgeId(TAG40)), 4]);
        assert!(with_park_min_rows(0, || ParkedMacroCatalogue::park(&mut wide_child)).is_none());
        assert_eq!(wide_child.children.len(), 4);
        // below the minimum size nothing is packed
        let mut small = tree_with(base.clone(), children.clone());
        assert!(ParkedMacroCatalogue::park(&mut small).is_none());
        assert_eq!(small.macros.len(), 2);
    }

    #[test]
    fn core_children_round_trip() {
        let children: Vec<ChildRef> = (0..1000u64)
            .map(|i| if i % 7 == 0 { make_child_macro(i * 3) } else { make_child_edge(EdgeId(i << 20)) })
            .collect();
        let parked = with_park_min_rows(0, || ParkedCoreChildren::park(children.clone()));
        assert!(matches!(parked, ParkedCoreChildren::Packed(_)));
        assert_eq!(parked.restore(), children);
        let plain = ParkedCoreChildren::park(children.clone());
        assert!(matches!(plain, ParkedCoreChildren::Plain(_)));
        assert_eq!(plain.restore(), children);
    }
}
