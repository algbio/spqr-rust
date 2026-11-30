#![allow(clippy::needless_range_loop)]
#![allow(dead_code)]

use crate::{spqr_thread_count, CANONICALIZE_ROOT_ENABLED};
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use std::collections::HashMap;
use std::fmt;
use std::time::Instant;

const PARALLEL_GRAPH_MIN_EDGES: usize = 4_000_000;
const NODE_PACKED_MAX: u64 = (1u64 << 40) - 1;
const WORK_GRAPH_SHRINK_MIN_SAVINGS: u128 = 1 << 30;

fn packed_half_edge_count(num_edges: usize) -> Option<usize> {
    let half_edges = num_edges.checked_mul(2)?;
    (half_edges <= isize::MAX as usize / std::mem::size_of::<u32>()).then_some(half_edges)
}

fn split_u32_storage_fits(num_nodes: usize, num_edges: usize) -> bool {
    num_nodes <= u32::MAX as usize
        && num_edges <= isize::MAX as usize / std::mem::size_of::<u32>()
        && num_edges.checked_mul(2).is_some()
}

#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub u64);
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EdgeId(pub u64);
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TreeNodeId(pub u64);

impl Default for NodeId {
    fn default() -> Self {
        NodeId::INVALID
    }
}
impl Default for EdgeId {
    fn default() -> Self {
        EdgeId::INVALID
    }
}
impl Default for TreeNodeId {
    fn default() -> Self {
        TreeNodeId::INVALID
    }
}

impl fmt::Debug for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}
impl fmt::Debug for EdgeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "e{}", self.0)
    }
}
impl fmt::Debug for TreeNodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "t{}", self.0)
    }
}

pub const INVALID: u64 = u64::MAX;

impl NodeId {
    pub const INVALID: NodeId = NodeId(INVALID);
    #[inline(always)]
    pub fn is_valid(self) -> bool {
        self.0 != INVALID
    }
    #[inline(always)]
    pub fn idx(self) -> usize {
        self.0 as usize
    }
}
impl EdgeId {
    pub const INVALID: EdgeId = EdgeId(INVALID);
    #[inline(always)]
    pub fn is_valid(self) -> bool {
        self.0 != INVALID
    }
    #[inline(always)]
    pub fn idx(self) -> usize {
        self.0 as usize
    }
}
impl TreeNodeId {
    pub const INVALID: TreeNodeId = TreeNodeId(INVALID);
    #[inline(always)]
    pub fn is_valid(self) -> bool {
        self.0 != INVALID
    }
    #[inline(always)]
    pub fn idx(self) -> usize {
        self.0 as usize
    }
}

trait PackedNode: Copy + Send {
    fn pack(value: u64) -> Self;
    fn unpack(value: Self) -> NodeId;
}

impl PackedNode for u32 {
    #[inline(always)]
    fn pack(value: u64) -> Self {
        debug_assert!(value < u32::MAX as u64);
        value as u32
    }

    #[inline(always)]
    fn unpack(value: Self) -> NodeId {
        NodeId(value as u64)
    }
}

impl PackedNode for u64 {
    #[inline(always)]
    fn pack(value: u64) -> Self {
        value
    }

    #[inline(always)]
    fn unpack(value: Self) -> NodeId {
        NodeId(value)
    }
}

#[inline(always)]
fn compact_interleaved<T: PackedNode>(
    values: &mut Vec<T>,
    old_edge_count: usize,
    keep: &mut impl FnMut(usize) -> bool,
    synthetic: &[(u64, u64, u64)],
    emit: &mut impl FnMut(u64, u64, u64),
) {
    let mut output = 0;
    for edge in 0..old_edge_count {
        if !keep(edge) {
            continue;
        }
        let input = edge * 2;
        let target = values[input];
        let source = values[input + 1];
        let output_index = output * 2;
        values[output_index] = target;
        values[output_index + 1] = source;
        emit(edge as u64, T::unpack(source).0, T::unpack(target).0);
        output += 1;
    }
    values.truncate(output * 2);
    for &(source, target, virtual_id) in synthetic {
        values.push(T::pack(target));
        values.push(T::pack(source));
        emit(virtual_id, source, target);
    }
}

#[derive(Clone)]
enum NodeColumn {
    Compact(Vec<u32>),
    SplitCompact {
        source: Vec<u32>,
        target: Vec<u32>,
        target_ready: bool,
    },
    Packed {
        low: Vec<u32>,
        high: Vec<u8>,
    },
    SplitPacked {
        source_low: Vec<u32>,
        source_high: Vec<u8>,
        target_low: Vec<u32>,
        target_high: Vec<u8>,
        target_ready: bool,
    },
    Wide(Vec<u64>),
}

impl NodeColumn {
    fn worth_shrinking(len: usize, capacity: usize, unused_bytes: u128) -> bool {
        (len as u128) * 4 <= (capacity as u128) * 3 && unused_bytes >= WORK_GRAPH_SHRINK_MIN_SAVINGS
    }

    fn shrink_compacted(&mut self) {
        match self {
            Self::Compact(values) => {
                let unused = (values.capacity() - values.len()) as u128 * 4;
                if Self::worth_shrinking(values.len(), values.capacity(), unused) {
                    values.shrink_to_fit();
                }
            }
            Self::SplitCompact { source, target, .. } => {
                let unused = ((source.capacity() - source.len()) as u128
                    + (target.capacity() - target.len()) as u128) * 4;
                if Self::worth_shrinking(source.len(), source.capacity(), unused) {
                    source.shrink_to_fit();
                    target.shrink_to_fit();
                }
            }
            Self::Packed { low, high } => {
                let unused = (low.capacity() - low.len()) as u128 * 4
                    + (high.capacity() - high.len()) as u128;
                if Self::worth_shrinking(low.len(), low.capacity(), unused) {
                    low.shrink_to_fit();
                    high.shrink_to_fit();
                }
            }
            Self::SplitPacked {
                source_low,
                source_high,
                target_low,
                target_high,
                ..
            } => {
                let unused = (source_low.capacity() - source_low.len()) as u128 * 4
                    + (source_high.capacity() - source_high.len()) as u128
                    + (target_low.capacity() - target_low.len()) as u128 * 4
                    + (target_high.capacity() - target_high.len()) as u128;
                if Self::worth_shrinking(source_low.len(), source_low.capacity(), unused) {
                    source_low.shrink_to_fit();
                    source_high.shrink_to_fit();
                    target_low.shrink_to_fit();
                    target_high.shrink_to_fit();
                }
            }
            Self::Wide(values) => {
                let unused = (values.capacity() - values.len()) as u128 * 8;
                if Self::worth_shrinking(values.len(), values.capacity(), unused) {
                    values.shrink_to_fit();
                }
            }
        }
    }

    fn with_capacity(num_nodes: usize, num_edges: usize) -> Self {
        let capacity = num_edges.checked_mul(2).expect("wide graph is too large");
        if num_nodes <= u32::MAX as usize {
            Self::Compact(Vec::with_capacity(capacity))
        } else {
            Self::Wide(Vec::with_capacity(capacity))
        }
    }

    fn with_len(num_nodes: usize, len: usize) -> Self {
        if num_nodes <= u32::MAX as usize {
            Self::Compact(vec![0; len])
        } else {
            Self::Wide(vec![0; len])
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::Compact(values) => values.len(),
            Self::SplitCompact { source, .. } => source
                .len()
                .checked_mul(2)
                .expect("split edge storage is too large"),
            Self::Packed { low, .. } => low.len(),
            Self::SplitPacked { source_low, .. } => source_low
                .len()
                .checked_mul(2)
                .expect("split edge storage is too large"),
            Self::Wide(values) => values.len(),
        }
    }

    #[inline(always)]
    fn reserve(&mut self, additional_edges: usize) {
        match self {
            Self::Compact(values) => values.reserve(additional_edges * 2),
            Self::Packed { low, high } => {
                low.reserve(additional_edges * 2);
                high.reserve(additional_edges * 2);
            }
            Self::SplitCompact { .. } | Self::SplitPacked { .. } => {
                panic!("cannot reserve split edge storage")
            }
            Self::Wide(values) => values.reserve(additional_edges * 2),
        }
    }

    #[inline(always)]
    fn push(&mut self, value: NodeId) {
        match self {
            Self::Compact(values) => values.push(<u32 as PackedNode>::pack(value.0)),
            Self::Packed { low, high } => {
                debug_assert!(value.0 <= NODE_PACKED_MAX);
                low.push(value.0 as u32);
                high.push((value.0 >> 32) as u8);
            }
            Self::SplitCompact { .. } | Self::SplitPacked { .. } => {
                panic!("cannot append to split edge storage")
            }
            Self::Wide(values) => values.push(value.0),
        }
    }

    #[inline(always)]
    fn get(&self, index: usize) -> NodeId {
        match self {
            Self::Compact(values) => <u32 as PackedNode>::unpack(values[index]),
            Self::SplitCompact { source, target, target_ready } => {
                assert!(*target_ready, "split edge storage is incomplete");
                let edge = index / 2;
                NodeId(if index & 1 == 0 { target[edge] } else { source[edge] } as u64)
            }
            Self::Packed { low, high } => NodeId(low[index] as u64 | ((high[index] as u64) << 32)),
            Self::SplitPacked {
                source_low,
                source_high,
                target_low,
                target_high,
                target_ready,
            } => {
                assert!(*target_ready, "split edge storage is incomplete");
                let edge = index / 2;
                if index & 1 == 0 {
                    NodeId(target_low[edge] as u64 | ((target_high[edge] as u64) << 32))
                } else {
                    NodeId(source_low[edge] as u64 | ((source_high[edge] as u64) << 32))
                }
            }
            Self::Wide(values) => <u64 as PackedNode>::unpack(values[index]),
        }
    }

    fn packed_with_len(len: usize) -> Self {
        Self::Packed {
            low: vec![0; len],
            high: vec![0; len],
        }
    }

    fn split_compact_with_source_len(len: usize) -> Self {
        Self::SplitCompact {
            source: vec![0; len],
            target: Vec::new(),
            target_ready: false,
        }
    }

    fn split_compact_source_mut(&mut self) -> Option<&mut [u32]> {
        match self {
            Self::SplitCompact { source, .. } => Some(source),
            _ => None,
        }
    }

    fn allocate_split_compact_target(&mut self) -> bool {
        match self {
            Self::SplitCompact { source, target, target_ready } if !*target_ready => {
                target.resize(source.len(), 0);
                *target_ready = true;
                true
            }
            _ => false,
        }
    }

    fn split_compact_target_mut(&mut self) -> Option<&mut [u32]> {
        match self {
            Self::SplitCompact { target, target_ready: true, .. } => Some(target),
            _ => None,
        }
    }

    fn split_compact_parts(&self) -> Option<(&[u32], &[u32])> {
        match self {
            Self::SplitCompact { source, target, target_ready: true }
                if source.len() == target.len() => Some((source, target)),
            _ => None,
        }
    }

    fn split_packed_with_source_len(len: usize) -> Self {
        Self::SplitPacked {
            source_low: vec![0; len],
            source_high: vec![0; len],
            target_low: Vec::new(),
            target_high: Vec::new(),
            target_ready: false,
        }
    }

    fn split_packed_source_low_mut(&mut self) -> Option<&mut [u32]> {
        match self {
            Self::SplitPacked { source_low, .. } => Some(source_low),
            _ => None,
        }
    }

    fn split_packed_source_high_mut(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::SplitPacked { source_high, .. } => Some(source_high),
            _ => None,
        }
    }

    fn allocate_split_packed_target(&mut self) -> bool {
        match self {
            Self::SplitPacked {
                source_low,
                target_low,
                target_high,
                target_ready,
                ..
            } if !*target_ready => {
                target_low.resize(source_low.len(), 0);
                target_high.resize(source_low.len(), 0);
                *target_ready = true;
                true
            }
            _ => false,
        }
    }

    fn split_packed_target_low_mut(&mut self) -> Option<&mut [u32]> {
        match self {
            Self::SplitPacked {
                target_low,
                target_ready: true,
                ..
            } => Some(target_low),
            _ => None,
        }
    }

    fn split_packed_target_high_mut(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::SplitPacked {
                target_high,
                target_ready: true,
                ..
            } => Some(target_high),
            _ => None,
        }
    }

    fn packed_parts(&self) -> Option<(&[u32], &[u8])> {
        match self {
            Self::Packed { low, high } if low.len() == high.len() => Some((low, high)),
            _ => None,
        }
    }

    fn split_packed_parts(&self) -> Option<(&[u32], &[u8], &[u32], &[u8])> {
        match self {
            Self::SplitPacked {
                source_low,
                source_high,
                target_low,
                target_high,
                target_ready: true,
            } if source_low.len() == source_high.len()
                && source_low.len() == target_low.len()
                && source_low.len() == target_high.len() =>
            {
                Some((source_low, source_high, target_low, target_high))
            }
            _ => None,
        }
    }

    fn compact_edges(
        &mut self,
        old_edge_count: usize,
        mut keep: impl FnMut(usize) -> bool,
        synthetic: &[(u64, u64, u64)],
        mut emit: impl FnMut(u64, u64, u64),
    ) {
        match self {
            Self::Compact(values) => {
                compact_interleaved(values, old_edge_count, &mut keep, synthetic, &mut emit)
            }
            Self::SplitCompact { source, target, target_ready } => {
                assert!(*target_ready, "split edge storage is incomplete");
                let mut output = 0;
                for edge in 0..old_edge_count {
                    if !keep(edge) {
                        continue;
                    }
                    let kept_source = source[edge];
                    let kept_target = target[edge];
                    source[output] = kept_source;
                    target[output] = kept_target;
                    emit(edge as u64, kept_source as u64, kept_target as u64);
                    output += 1;
                }
                source.truncate(output);
                target.truncate(output);
                for &(src, dst, virtual_id) in synthetic {
                    source.push(<u32 as PackedNode>::pack(src));
                    target.push(<u32 as PackedNode>::pack(dst));
                    emit(virtual_id, src, dst);
                }
            }
            Self::Packed { low, high } => {
                let mut output = 0;
                for edge in 0..old_edge_count {
                    if !keep(edge) {
                        continue;
                    }
                    let input = edge * 2;
                    let output_index = output * 2;
                    let target_low = low[input];
                    let target_high = high[input];
                    let source_low = low[input + 1];
                    let source_high = high[input + 1];
                    low[output_index] = target_low;
                    high[output_index] = target_high;
                    low[output_index + 1] = source_low;
                    high[output_index + 1] = source_high;
                    emit(
                        edge as u64,
                        source_low as u64 | ((source_high as u64) << 32),
                        target_low as u64 | ((target_high as u64) << 32),
                    );
                    output += 1;
                }
                low.truncate(output * 2);
                high.truncate(output * 2);
                for &(source, target, virtual_id) in synthetic {
                    low.push(target as u32);
                    high.push((target >> 32) as u8);
                    low.push(source as u32);
                    high.push((source >> 32) as u8);
                    emit(virtual_id, source, target);
                }
            }
            Self::SplitPacked {
                source_low,
                source_high,
                target_low,
                target_high,
                target_ready,
            } => {
                assert!(*target_ready, "split edge storage is incomplete");
                let mut output = 0;
                for edge in 0..old_edge_count {
                    if !keep(edge) {
                        continue;
                    }
                    let kept_source_low = source_low[edge];
                    let kept_source_high = source_high[edge];
                    let kept_target_low = target_low[edge];
                    let kept_target_high = target_high[edge];
                    source_low[output] = kept_source_low;
                    source_high[output] = kept_source_high;
                    target_low[output] = kept_target_low;
                    target_high[output] = kept_target_high;
                    emit(
                        edge as u64,
                        kept_source_low as u64 | ((kept_source_high as u64) << 32),
                        kept_target_low as u64 | ((kept_target_high as u64) << 32),
                    );
                    output += 1;
                }
                source_low.truncate(output);
                source_high.truncate(output);
                target_low.truncate(output);
                target_high.truncate(output);
                for &(source, target, virtual_id) in synthetic {
                    source_low.push(source as u32);
                    source_high.push((source >> 32) as u8);
                    target_low.push(target as u32);
                    target_high.push((target >> 32) as u8);
                    emit(virtual_id, source, target);
                }
            }
            Self::Wide(values) => {
                compact_interleaved(values, old_edge_count, &mut keep, synthetic, &mut emit)
            }
        }
        self.shrink_compacted();
    }
}

enum HeadColumn {
    Plain(Vec<u64>),
    Atomic(Vec<AtomicU64>),
}

impl Clone for HeadColumn {
    fn clone(&self) -> Self {
        match self {
            Self::Plain(values) => Self::Plain(values.clone()),
            Self::Atomic(values) => Self::Atomic(
                values
                    .iter()
                    .map(|value| AtomicU64::new(value.load(Ordering::Relaxed)))
                    .collect(),
            ),
        }
    }
}

impl HeadColumn {
    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::Plain(values) => values.len(),
            Self::Atomic(values) => values.len(),
        }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    fn get(&self, index: usize) -> u64 {
        match self {
            Self::Plain(values) => values[index],
            Self::Atomic(values) => values[index].load(Ordering::Relaxed),
        }
    }

    #[inline(always)]
    fn set(&mut self, index: usize, value: u64) {
        match self {
            Self::Plain(values) => values[index] = value,
            Self::Atomic(values) => values[index].store(value, Ordering::Relaxed),
        }
    }

    fn push(&mut self, value: u64) {
        match self {
            Self::Plain(values) => values.push(value),
            Self::Atomic(values) => values.push(AtomicU64::new(value)),
        }
    }

    fn resize(&mut self, len: usize, value: u64) {
        match self {
            Self::Plain(values) => values.resize(len, value),
            Self::Atomic(values) => values.resize_with(len, || AtomicU64::new(value)),
        }
    }

    fn clear(&mut self) {
        *self = Self::Plain(Vec::new());
    }
}

const NEXT_PACKED_MAX: u64 = (1u64 << 34) - 1;

enum NextColumn {
    Plain(Vec<u64>),
    Packed { low: Vec<u32>, high: Vec<AtomicU64> },
}

impl Clone for NextColumn {
    fn clone(&self) -> Self {
        match self {
            Self::Plain(values) => Self::Plain(values.clone()),
            Self::Packed { low, high } => Self::Packed {
                low: low.clone(),
                high: high
                    .iter()
                    .map(|value| AtomicU64::new(value.load(Ordering::Relaxed)))
                    .collect(),
            },
        }
    }
}

impl NextColumn {
    fn with_capacity(num_edges: usize) -> Self {
        let capacity = num_edges.checked_mul(2).expect("wide graph is too large");
        if capacity as u64 > NEXT_PACKED_MAX {
            Self::Plain(Vec::with_capacity(capacity))
        } else if capacity <= u32::MAX as usize {
            Self::Plain(Vec::with_capacity(capacity))
        } else {
            Self::Packed {
                low: Vec::with_capacity(capacity),
                high: Vec::with_capacity(capacity.div_ceil(32)),
            }
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::Plain(values) => values.len(),
            Self::Packed { low, .. } => low.len(),
        }
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    fn get(&self, index: usize) -> u64 {
        match self {
            Self::Plain(values) => values[index],
            Self::Packed { low, high } => {
                let value = low[index] as u64;
                let shift = (index % 32) * 2;
                let high_bits = high[index / 32].load(Ordering::Relaxed) >> shift & 3;
                let value = value | (high_bits << 32);
                if value == NEXT_PACKED_MAX {
                    INVALID
                } else {
                    value
                }
            }
        }
    }

    #[inline(always)]
    fn set(&mut self, index: usize, value: u64) {
        match self {
            Self::Plain(values) => values[index] = value,
            Self::Packed { low, high } => {
                let value = if value == INVALID {
                    NEXT_PACKED_MAX
                } else {
                    value
                };
                low[index] = value as u32;
                debug_assert!(value <= NEXT_PACKED_MAX);
                let shift = (index % 32) * 2;
                let mask = 3u64 << shift;
                let bits = ((value >> 32) & 3) << shift;
                let word = &high[index / 32];
                let mut current = word.load(Ordering::Relaxed);
                loop {
                    let updated = (current & !mask) | bits;
                    match word.compare_exchange_weak(
                        current,
                        updated,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => break,
                        Err(observed) => current = observed,
                    }
                }
            }
        }
    }

    fn push(&mut self, value: u64) {
        if self.len() as u64 >= NEXT_PACKED_MAX {
            self.promote_to_plain();
        }
        match self {
            Self::Plain(values) => values.push(value),
            Self::Packed { low, high } => {
                let value = if value == INVALID {
                    NEXT_PACKED_MAX
                } else {
                    value
                };
                let index = low.len();
                low.push(value as u32);
                if index % 32 == 0 {
                    high.push(AtomicU64::new(0));
                }
                debug_assert!(value <= NEXT_PACKED_MAX);
                high[index / 32]
                    .fetch_or(((value >> 32) & 3) << ((index % 32) * 2), Ordering::Relaxed);
            }
        }
    }

    fn reserve(&mut self, additional_edges: usize) {
        let additional = additional_edges
            .checked_mul(2)
            .expect("wide graph is too large");
        if self.len() as u64 > NEXT_PACKED_MAX.saturating_sub(additional as u64) {
            self.promote_to_plain();
        }
        match self {
            Self::Plain(values) => values.reserve(additional),
            Self::Packed { low, high } => {
                low.reserve(additional);
                high.reserve(additional.div_ceil(32));
            }
        }
    }

    fn promote_to_plain(&mut self) {
        let old = std::mem::replace(self, Self::Plain(Vec::new()));
        *self = match old {
            Self::Plain(values) => Self::Plain(values),
            Self::Packed { low, high } => {
                let packed = Self::Packed { low, high };
                let values = (0..packed.len()).map(|index| packed.get(index)).collect();
                Self::Plain(values)
            }
        };
    }

    fn clear(&mut self) {
        *self = Self::Plain(Vec::new());
    }
}

const U40_MAX: u64 = (1u64 << 40) - 1;
const PAYLOAD_SKELETON_PACK_MIN: usize = 1 << 20;
const PAYLOAD_SKELETON_MIN_SAVINGS: u128 = 256 << 20;
const TREE_PEEL_MIN_NODES: usize = 1 << 28;

trait U64Column: Sized {
    const RADIX_PASSES: usize;
    const VALUE_LIMIT: u64 = INVALID;

    fn with_capacity(capacity: usize) -> Self;
    fn filled(len: usize, value: u64) -> Self;
    fn len(&self) -> usize;
    fn value(&self, index: usize) -> u64;
    fn set_value(&mut self, index: usize, value: u64);
    fn push_value(&mut self, value: u64);
    fn pop_value(&mut self) -> Option<u64>;
    fn last_value(&self) -> Option<u64>;
    fn clear_values(&mut self);
    fn resize_values(&mut self, len: usize, value: u64);
    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl U64Column for Vec<u64> {
    const RADIX_PASSES: usize = 4;

    #[inline]
    fn with_capacity(capacity: usize) -> Self {
        Vec::with_capacity(capacity)
    }

    #[inline]
    fn filled(len: usize, value: u64) -> Self {
        vec![value; len]
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline(always)]
    fn value(&self, index: usize) -> u64 {
        self[index]
    }

    #[inline(always)]
    fn set_value(&mut self, index: usize, value: u64) {
        self[index] = value;
    }

    #[inline(always)]
    fn push_value(&mut self, value: u64) {
        self.push(value);
    }

    #[inline(always)]
    fn pop_value(&mut self) -> Option<u64> {
        self.pop()
    }

    #[inline(always)]
    fn last_value(&self) -> Option<u64> {
        self.last().copied()
    }

    #[inline]
    fn clear_values(&mut self) {
        self.clear();
    }

    #[inline]
    fn resize_values(&mut self, len: usize, value: u64) {
        self.resize(len, value);
    }
}

struct PackedU40Column {
    low: Vec<u32>,
    high: Vec<u8>,
}

impl PackedU40Column {
    #[inline(always)]
    fn encode(value: u64) -> u64 {
        if value == INVALID {
            U40_MAX
        } else {
            assert!(value < U40_MAX, "value does not fit in a 40-bit column");
            value
        }
    }

    #[inline(always)]
    fn decode(value: u64) -> u64 {
        if value == U40_MAX {
            INVALID
        } else {
            value
        }
    }
}

impl U64Column for PackedU40Column {
    const RADIX_PASSES: usize = 3;
    const VALUE_LIMIT: u64 = U40_MAX;

    fn with_capacity(capacity: usize) -> Self {
        Self {
            low: Vec::with_capacity(capacity),
            high: Vec::with_capacity(capacity),
        }
    }

    fn filled(len: usize, value: u64) -> Self {
        let value = Self::encode(value);
        Self {
            low: vec![value as u32; len],
            high: vec![(value >> 32) as u8; len],
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.low.len()
    }

    #[inline(always)]
    fn value(&self, index: usize) -> u64 {
        Self::decode(self.low[index] as u64 | ((self.high[index] as u64) << 32))
    }

    #[inline(always)]
    fn set_value(&mut self, index: usize, value: u64) {
        let value = Self::encode(value);
        self.low[index] = value as u32;
        self.high[index] = (value >> 32) as u8;
    }

    #[inline(always)]
    fn push_value(&mut self, value: u64) {
        let value = Self::encode(value);
        self.low.push(value as u32);
        self.high.push((value >> 32) as u8);
    }

    #[inline(always)]
    fn pop_value(&mut self) -> Option<u64> {
        let high = self.high.pop()?;
        let low = self.low.pop().expect("packed column length mismatch");
        Some(Self::decode(low as u64 | ((high as u64) << 32)))
    }

    #[inline(always)]
    fn last_value(&self) -> Option<u64> {
        (!self.low.is_empty()).then(|| self.value(self.low.len() - 1))
    }

    fn clear_values(&mut self) {
        self.low.clear();
        self.high.clear();
    }

    fn resize_values(&mut self, len: usize, value: u64) {
        let value = Self::encode(value);
        self.low.resize(len, value as u32);
        self.high.resize(len, (value >> 32) as u8);
    }
}

trait NodeMappingStorage: Sized {
    fn empty() -> Self;
    fn node_count(&self) -> usize;
    fn node(&self, index: usize) -> NodeId;
    fn push_node(&mut self, node: NodeId);
}

impl NodeMappingStorage for Vec<NodeId> {
    #[inline]
    fn empty() -> Self {
        Vec::new()
    }

    #[inline(always)]
    fn node_count(&self) -> usize {
        Vec::len(self)
    }

    #[inline(always)]
    fn node(&self, index: usize) -> NodeId {
        self[index]
    }

    #[inline(always)]
    fn push_node(&mut self, node: NodeId) {
        self.push(node);
    }
}

impl NodeMappingStorage for PackedU40Column {
    #[inline]
    fn empty() -> Self {
        Self::with_capacity(0)
    }

    #[inline(always)]
    fn node_count(&self) -> usize {
        self.low.len()
    }

    #[inline(always)]
    fn node(&self, index: usize) -> NodeId {
        NodeId(self.value(index))
    }

    #[inline(always)]
    fn push_node(&mut self, node: NodeId) {
        self.push_value(node.0);
    }
}

trait I64Column: Sized {
    /// False when the column can't hold negative values. Then a bitmap marks visited nodes.
    const SIGNED: bool = true;
    /// True when bit 31 can hold a mark, which needs u32 storage and values below 2^31.
    const MARKABLE: bool = false;

    fn with_capacity(capacity: usize) -> Self;
    fn filled(len: usize, value: i64) -> Self;
    fn len(&self) -> usize;
    fn value(&self, index: usize) -> i64;
    fn set_value(&mut self, index: usize, value: i64);
    fn push_value(&mut self, value: i64);

    #[inline(always)]
    fn add_value(&mut self, index: usize, value: i64) {
        self.set_value(index, self.value(index) + value);
    }

    /// Mark bit of a column that can hold marks in bit 31, always false otherwise.
    #[inline(always)]
    fn is_marked(&self, _index: usize) -> bool {
        false
    }

    /// Sets the mark bit. Don't read `value` for a marked entry.
    #[inline(always)]
    fn mark(&mut self, _index: usize) {
        unreachable!("column has no mark bit")
    }
}

impl I64Column for Vec<i64> {
    #[inline]
    fn with_capacity(capacity: usize) -> Self {
        Vec::with_capacity(capacity)
    }

    #[inline]
    fn filled(len: usize, value: i64) -> Self {
        vec![value; len]
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline(always)]
    fn value(&self, index: usize) -> i64 {
        self[index]
    }

    #[inline(always)]
    fn set_value(&mut self, index: usize, value: i64) {
        self[index] = value;
    }

    #[inline(always)]
    fn push_value(&mut self, value: i64) {
        self.push(value);
    }
}

// DFS ranks and subtree sizes are never negative. Rank n is valid, even u32::MAX
struct CompactRankColumn(Vec<u32>);

impl CompactRankColumn {
    #[inline(always)]
    fn encode(value: i64) -> u32 {
        u32::try_from(value).expect("node rank does not fit in a 32-bit column")
    }
}

impl I64Column for CompactRankColumn {
    const SIGNED: bool = false;
    const MARKABLE: bool = true;

    #[inline(always)]
    fn is_marked(&self, index: usize) -> bool {
        self.0[index] & (1u32 << 31) != 0
    }

    #[inline(always)]
    fn mark(&mut self, index: usize) {
        self.0[index] |= 1u32 << 31;
    }

    #[inline]
    fn with_capacity(capacity: usize) -> Self {
        Self(Vec::with_capacity(capacity))
    }

    #[inline]
    fn filled(len: usize, value: i64) -> Self {
        Self(vec![Self::encode(value); len])
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn value(&self, index: usize) -> i64 {
        self.0[index] as i64
    }

    #[inline(always)]
    fn set_value(&mut self, index: usize, value: i64) {
        self.0[index] = Self::encode(value);
    }

    #[inline(always)]
    fn push_value(&mut self, value: i64) {
        self.0.push(Self::encode(value));
    }
}

struct PackedI40Column {
    low: Vec<u32>,
    high: Vec<u8>,
}

impl PackedI40Column {
    const SIGN: u64 = 1u64 << 39;

    #[inline(always)]
    fn encode(value: i64) -> u64 {
        assert!(
            value >= -(1i64 << 39) && value < (1i64 << 39),
            "value does not fit in a signed 40-bit column"
        );
        (value as u64) & U40_MAX
    }

    #[inline(always)]
    fn decode(value: u64) -> i64 {
        if value & Self::SIGN == 0 {
            value as i64
        } else {
            (value | !U40_MAX) as i64
        }
    }
}

impl I64Column for PackedI40Column {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            low: Vec::with_capacity(capacity),
            high: Vec::with_capacity(capacity),
        }
    }

    fn filled(len: usize, value: i64) -> Self {
        let value = Self::encode(value);
        Self {
            low: vec![value as u32; len],
            high: vec![(value >> 32) as u8; len],
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.low.len()
    }

    #[inline(always)]
    fn value(&self, index: usize) -> i64 {
        Self::decode(self.low[index] as u64 | ((self.high[index] as u64) << 32))
    }

    #[inline(always)]
    fn set_value(&mut self, index: usize, value: i64) {
        let value = Self::encode(value);
        self.low[index] = value as u32;
        self.high[index] = (value >> 32) as u8;
    }

    #[inline(always)]
    fn push_value(&mut self, value: i64) {
        let value = Self::encode(value);
        self.low.push(value as u32);
        self.high.push((value >> 32) as u8);
    }
}

struct CountColumn {
    values: Vec<u8>,
    overflow: HashMap<usize, u64>,
}

impl CountColumn {
    const OVERFLOW: u8 = u8::MAX;

    fn zeros(len: usize) -> Self {
        Self {
            values: vec![0; len],
            overflow: HashMap::new(),
        }
    }

    fn with_capacity(capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
            overflow: HashMap::new(),
        }
    }

    #[inline(always)]
    fn value(&self, index: usize) -> i64 {
        let value = self.values[index];
        if value != Self::OVERFLOW {
            value as i64
        } else {
            i64::try_from(
                *self
                    .overflow
                    .get(&index)
                    .expect("missing count overflow value"),
            )
            .expect("count overflow exceeds i64")
        }
    }

    #[inline(always)]
    fn set_value(&mut self, index: usize, value: i64) {
        assert!(value >= 0, "negative count");
        let value = value as u64;
        if value < Self::OVERFLOW as u64 {
            if self.values[index] == Self::OVERFLOW {
                self.overflow
                    .remove(&index)
                    .expect("missing count overflow value");
            }
            self.values[index] = value as u8;
        } else {
            if self.values[index] == Self::OVERFLOW {
                *self
                    .overflow
                    .get_mut(&index)
                    .expect("missing count overflow value") = value;
            } else {
                self.values[index] = Self::OVERFLOW;
                self.overflow.insert(index, value);
            }
        }
    }

    #[inline(always)]
    fn push_value(&mut self, value: i64) {
        assert!(value >= 0, "negative count");
        let index = self.values.len();
        let value = value as u64;
        if value < Self::OVERFLOW as u64 {
            self.values.push(value as u8);
        } else {
            self.values.push(Self::OVERFLOW);
            self.overflow.insert(index, value);
        }
    }

    #[inline(always)]
    fn add_value(&mut self, index: usize, delta: i64) {
        let value = self.values[index];
        if value != Self::OVERFLOW {
            let updated = (value as i64).checked_add(delta).expect("count overflow");
            assert!(updated >= 0, "negative count");
            if updated < Self::OVERFLOW as i64 {
                self.values[index] = updated as u8;
            } else {
                self.values[index] = Self::OVERFLOW;
                self.overflow.insert(index, updated as u64);
            }
            return;
        }

        let updated;
        {
            let current = self
                .overflow
                .get_mut(&index)
                .expect("missing count overflow value");
            updated = i64::try_from(*current)
                .expect("count overflow exceeds i64")
                .checked_add(delta)
                .expect("count overflow");
            assert!(updated >= 0, "negative count");
            if updated >= Self::OVERFLOW as i64 {
                *current = updated as u64;
                return;
            }
        }
        self.values[index] = updated as u8;
        self.overflow.remove(&index);
    }
}

const STACK_PACKED_MAX: u64 = (1u64 << 40) - 2;
const TRICONN_PACKED_MIN_SAVINGS: u128 = 24u128 << 30;
const COMPONENT_MERGE_PACKED_MIN_SAVINGS: u128 = 8u128 << 30;

enum StackValues {
    Compact(Vec<u32>),
    Plain(Vec<i64>),
    Packed { low: Vec<u32>, high: Vec<u8> },
}

impl StackValues {
    fn new(capacity: usize, node_count: u64) -> Self {
        // stack entries include rank n, and u32::MAX stands for -1
        let mut values = if node_count < u32::MAX as u64 {
            Self::Compact(Vec::with_capacity(capacity.max(1)))
        } else if node_count <= STACK_PACKED_MAX {
            Self::Packed {
                low: Vec::with_capacity(capacity.max(1)),
                high: Vec::with_capacity(capacity.max(1)),
            }
        } else {
            Self::Plain(Vec::with_capacity(capacity.max(1)))
        };
        values.ensure_slot(0);
        values
    }

    #[inline(always)]
    fn ensure_slot(&mut self, index: usize) {
        match self {
            Self::Compact(values) => {
                if values.len() <= index {
                    values.push(0);
                }
            }
            Self::Plain(values) => {
                if values.len() <= index {
                    values.push(0);
                }
            }
            Self::Packed { low, high } => {
                if low.len() <= index {
                    low.push(0);
                    high.push(0);
                }
            }
        }
    }

    #[inline(always)]
    fn get(&self, index: usize) -> i64 {
        match self {
            Self::Compact(values) => {
                let value = values[index];
                if value == u32::MAX {
                    -1
                } else {
                    value as i64
                }
            }
            Self::Plain(values) => values[index],
            Self::Packed { low, high } => {
                let value = low[index] as u64 | ((high[index] as u64) << 32);
                if value == STACK_PACKED_MAX + 1 {
                    -1
                } else {
                    value as i64
                }
            }
        }
    }

    #[inline(always)]
    fn set(&mut self, index: usize, value: i64) {
        match self {
            Self::Compact(values) => {
                values[index] = if value == -1 {
                    u32::MAX
                } else {
                    assert!(
                        value >= 0 && value < u32::MAX as i64,
                        "stack value does not fit beside the 32-bit sentinel"
                    );
                    value as u32
                };
            }
            Self::Plain(values) => values[index] = value,
            Self::Packed { low, high } => {
                let encoded = if value < 0 {
                    STACK_PACKED_MAX + 1
                } else {
                    let encoded = value as u64;
                    debug_assert!(encoded <= STACK_PACKED_MAX);
                    encoded
                };
                low[index] = encoded as u32;
                high[index] = (encoded >> 32) as u8;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Edge {
    pub src: NodeId,
    pub dst: NodeId,
}

/// Receives the labels of the compacted work graph, in work edge order.
trait WorkLabelSink {
    fn begin(&mut self, old_edge_count: usize, retained: usize, total: usize);
    /// `label` is the input edge id for the first `retained` edges, then a new virtual id.
    fn record(&mut self, index: usize, label: u64);
}

struct EagerWorkLabels<L>(L);

impl<L: U64Column> WorkLabelSink for EagerWorkLabels<L> {
    fn begin(&mut self, _old_edge_count: usize, _retained: usize, total: usize) {
        self.0 = L::with_capacity(total);
    }

    #[inline(always)]
    fn record(&mut self, _index: usize, label: u64) {
        self.0.push_value(label);
    }
}

/// New virtual edge ids, in work edge order. They are consecutive, so only the range is kept.
#[derive(Clone, Debug, PartialEq, Eq)]
enum SyntheticLabels {
    Range { first: u64, len: usize },
    List(Vec<u64>),
}

impl SyntheticLabels {
    fn len(&self) -> usize {
        match self {
            Self::Range { len, .. } => *len,
            Self::List(ids) => ids.len(),
        }
    }

    fn push(&mut self, id: u64) {
        match self {
            Self::Range { first, len } => {
                if *len == 0 {
                    *first = id;
                    *len = 1;
                } else if first.checked_add(*len as u64) == Some(id) {
                    *len += 1;
                } else {
                    Self::promote_to_list(self).push(id);
                }
            }
            Self::List(ids) => ids.push(id),
        }
    }

    #[cold]
    fn promote_to_list(&mut self) -> &mut Vec<u64> {
        if let Self::Range { first, len } = *self {
            *self = Self::List((0..len as u64).map(|offset| first + offset).collect());
        }
        match self {
            Self::List(ids) => ids,
            Self::Range { .. } => unreachable!(),
        }
    }
}

/// Work graph labels kept small, as a bitmap of kept input edges plus the range of new ids.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DeferredWorkLabels {
    retained_bits: Vec<u64>,
    retained: usize,
    synthetic: SyntheticLabels,
}

impl DeferredWorkLabels {
    fn empty() -> Self {
        Self {
            retained_bits: Vec::new(),
            retained: 0,
            synthetic: SyntheticLabels::Range { first: 0, len: 0 },
        }
    }

    fn len(&self) -> usize {
        self.retained + self.synthetic.len()
    }

    fn materialize<L: U64Column>(self) -> L {
        let total = self.len();
        let mut labels = L::with_capacity(total);
        for (word_index, &word) in self.retained_bits.iter().enumerate() {
            let base = (word_index as u64) << 6;
            let mut word = word;
            while word != 0 {
                labels.push_value(base | word.trailing_zeros() as u64);
                word &= word - 1;
            }
        }
        assert_eq!(labels.len(), self.retained, "deferred work labels lost an edge");
        drop(self.retained_bits);
        match self.synthetic {
            SyntheticLabels::Range { first, len } => {
                for offset in 0..len as u64 {
                    labels.push_value(first + offset);
                }
            }
            SyntheticLabels::List(ids) => {
                for id in ids {
                    labels.push_value(id);
                }
            }
        }
        debug_assert_eq!(labels.len(), total);
        labels
    }
}

impl WorkLabelSink for DeferredWorkLabels {
    fn begin(&mut self, old_edge_count: usize, retained: usize, _total: usize) {
        self.retained_bits = vec![0u64; old_edge_count.div_ceil(64)];
        self.retained = retained;
        self.synthetic = SyntheticLabels::Range { first: 0, len: 0 };
    }

    #[inline(always)]
    fn record(&mut self, index: usize, label: u64) {
        if index < self.retained {
            // kept input edges come in increasing id order
            self.retained_bits[(label >> 6) as usize] |= 1u64 << (label & 63);
        } else {
            self.synthetic.push(label);
        }
    }
}

/// Labels returned by a work graph, either ready now or computed later.
enum WorkGraphLabels<L> {
    Eager(L),
    Deferred(DeferredWorkLabels),
}

#[inline]
fn deferred_work_labels_admitted() -> bool {
    !triconn_layout_override().eager_labels
}

#[derive(Clone)]
pub struct Graph {
    node_count: usize,
    heads: HeadColumn,
    targets: NodeColumn,
    next: NextColumn,
}

impl Graph {
    pub fn with_capacity(n: usize, m: usize) -> Self {
        Graph {
            node_count: 0,
            heads: HeadColumn::Plain(Vec::with_capacity(n)),
            targets: NodeColumn::with_capacity(n, m),
            next: NextColumn::with_capacity(m),
        }
    }

    pub fn from_edge_arrays(num_nodes: usize, src: &[u64], dst: &[u64]) -> Self {
        debug_assert_eq!(src.len(), dst.len());
        let num_edges = src.len();
        if num_edges >= PARALLEL_GRAPH_MIN_EDGES && spqr_thread_count() > 1 {
            return Self::from_edge_arrays_parallel(num_nodes, src, dst);
        }

        let mut heads = vec![INVALID; num_nodes];
        let mut targets = NodeColumn::with_capacity(num_nodes, num_edges);
        let mut next = NextColumn::with_capacity(num_edges);
        for i in 0..num_edges {
            let u = src[i];
            let v = dst[i];
            let idx_uv = targets.len() as u64;
            let idx_vu = idx_uv + 1;
            targets.push(NodeId(v));
            next.push(heads[u as usize]);
            heads[u as usize] = idx_uv;
            targets.push(NodeId(u));
            next.push(heads[v as usize]);
            heads[v as usize] = idx_vu;
        }
        Graph {
            node_count: num_nodes,
            heads: HeadColumn::Plain(heads),
            targets,
            next,
        }
    }

    fn fill_parallel_targets<T: PackedNode>(
        targets: &mut [T],
        next: &mut [u64],
        src: &[u64],
        dst: &[u64],
        atomic_heads: &[AtomicU64],
    ) {
        let workers = spqr_thread_count().min(src.len()).max(1);
        let edge_chunk_len = src.len().div_ceil(workers);
        thread::scope(|scope| {
            let chunks = src
                .chunks(edge_chunk_len)
                .zip(dst.chunks(edge_chunk_len))
                .zip(targets.chunks_mut(edge_chunk_len * 2))
                .zip(next.chunks_mut(edge_chunk_len * 2));
            for (chunk_index, (((src_chunk, dst_chunk), target_chunk), next_chunk)) in
                chunks.enumerate()
            {
                let edge_start = chunk_index * edge_chunk_len;
                let atomic_heads = &atomic_heads;
                scope.spawn(move || {
                    for (offset, (&u, &v)) in src_chunk.iter().zip(dst_chunk).enumerate() {
                        let uv = offset * 2;
                        let vu = uv + 1;
                        let next_uv = atomic_heads[u as usize]
                            .swap((edge_start * 2 + uv) as u64, Ordering::Relaxed);
                        let next_vu = atomic_heads[v as usize]
                            .swap((edge_start * 2 + vu) as u64, Ordering::Relaxed);
                        target_chunk[uv] = T::pack(v);
                        next_chunk[uv] = next_uv;
                        target_chunk[vu] = T::pack(u);
                        next_chunk[vu] = next_vu;
                    }
                });
            }
        });
    }

    fn fill_parallel_targets_packed<T: PackedNode>(
        targets: &mut [T],
        next: &mut [u32],
        high: &[AtomicU64],
        src: &[u64],
        dst: &[u64],
        atomic_heads: &[AtomicU64],
    ) {
        let workers = spqr_thread_count().min(src.len()).max(1);
        let edge_chunk_len = src.len().div_ceil(workers);
        thread::scope(|scope| {
            let chunks = src
                .chunks(edge_chunk_len)
                .zip(dst.chunks(edge_chunk_len))
                .zip(targets.chunks_mut(edge_chunk_len * 2))
                .zip(next.chunks_mut(edge_chunk_len * 2));
            for (chunk_index, (((src_chunk, dst_chunk), target_chunk), next_chunk)) in
                chunks.enumerate()
            {
                let edge_start = chunk_index * edge_chunk_len;
                let atomic_heads = &atomic_heads;
                let high = &high;
                scope.spawn(move || {
                    for (offset, (&u, &v)) in src_chunk.iter().zip(dst_chunk).enumerate() {
                        let uv = offset * 2;
                        let vu = uv + 1;
                        let global_uv = edge_start * 2 + uv;
                        let global_vu = global_uv + 1;
                        let next_uv =
                            atomic_heads[u as usize].swap(global_uv as u64, Ordering::Relaxed);
                        let next_vu =
                            atomic_heads[v as usize].swap(global_vu as u64, Ordering::Relaxed);
                        target_chunk[uv] = T::pack(v);
                        next_chunk[uv] = next_uv as u32;
                        target_chunk[vu] = T::pack(u);
                        next_chunk[vu] = next_vu as u32;
                        high[global_uv / 32].fetch_or(
                            ((next_uv >> 32) & 3) << ((global_uv % 32) * 2),
                            Ordering::Relaxed,
                        );
                        high[global_vu / 32].fetch_or(
                            ((next_vu >> 32) & 3) << ((global_vu % 32) * 2),
                            Ordering::Relaxed,
                        );
                    }
                });
            }
        });
    }

    fn from_edge_arrays_parallel(num_nodes: usize, src: &[u64], dst: &[u64]) -> Self {
        let num_edges = src.len();
        let atomic_heads: Vec<AtomicU64> =
            (0..num_nodes).map(|_| AtomicU64::new(INVALID)).collect();
        let half_edge_count = num_edges.checked_mul(2).expect("wide graph is too large");
        let mut targets = NodeColumn::with_len(num_nodes, half_edge_count);
        let next = if half_edge_count as u64 > NEXT_PACKED_MAX {
            let mut next = vec![INVALID; half_edge_count];
            match &mut targets {
                NodeColumn::Compact(values) => {
                    Self::fill_parallel_targets(values, &mut next, src, dst, &atomic_heads)
                }
                NodeColumn::Wide(values) => {
                    Self::fill_parallel_targets(values, &mut next, src, dst, &atomic_heads)
                }
                NodeColumn::SplitCompact { .. } | NodeColumn::Packed { .. }
                | NodeColumn::SplitPacked { .. } => unreachable!(),
            }
            NextColumn::Plain(next)
        } else if half_edge_count <= u32::MAX as usize {
            let mut next = vec![INVALID; half_edge_count];
            match &mut targets {
                NodeColumn::Compact(values) => {
                    Self::fill_parallel_targets(values, &mut next, src, dst, &atomic_heads)
                }
                NodeColumn::Wide(values) => {
                    Self::fill_parallel_targets(values, &mut next, src, dst, &atomic_heads)
                }
                NodeColumn::SplitCompact { .. } | NodeColumn::Packed { .. }
                | NodeColumn::SplitPacked { .. } => unreachable!(),
            }
            NextColumn::Plain(next)
        } else {
            let mut next = vec![u32::MAX; half_edge_count];
            let high: Vec<AtomicU64> = (0..half_edge_count.div_ceil(32))
                .map(|_| AtomicU64::new(0))
                .collect();
            match &mut targets {
                NodeColumn::Compact(values) => Self::fill_parallel_targets_packed(
                    values,
                    &mut next,
                    &high,
                    src,
                    dst,
                    &atomic_heads,
                ),
                NodeColumn::Wide(values) => Self::fill_parallel_targets_packed(
                    values,
                    &mut next,
                    &high,
                    src,
                    dst,
                    &atomic_heads,
                ),
                NodeColumn::SplitCompact { .. } | NodeColumn::Packed { .. }
                | NodeColumn::SplitPacked { .. } => unreachable!(),
            }
            NextColumn::Packed { low: next, high }
        };

        Graph {
            node_count: num_nodes,
            heads: HeadColumn::Atomic(atomic_heads),
            targets,
            next,
        }
    }

    pub fn from_edge_pairs(num_nodes: usize, pairs: &[u64]) -> Self {
        debug_assert_eq!(pairs.len() % 2, 0);
        let num_edges = pairs.len() / 2;
        let mut heads = vec![INVALID; num_nodes];
        let mut targets = NodeColumn::with_capacity(num_nodes, num_edges);
        let mut next = NextColumn::with_capacity(num_edges);
        for i in 0..num_edges {
            let u = pairs[i * 2];
            let v = pairs[i * 2 + 1];
            let idx_uv = targets.len() as u64;
            let idx_vu = idx_uv + 1;
            targets.push(NodeId(v));
            next.push(heads[u as usize]);
            heads[u as usize] = idx_uv;
            targets.push(NodeId(u));
            next.push(heads[v as usize]);
            heads[v as usize] = idx_vu;
        }
        Graph {
            node_count: num_nodes,
            heads: HeadColumn::Plain(heads),
            targets,
            next,
        }
    }
    pub fn add_node(&mut self) -> NodeId {
        let id = NodeId(self.node_count as u64);
        self.node_count += 1;
        self.heads.push(INVALID);
        id
    }
    pub fn add_nodes(&mut self, n: usize) -> Vec<NodeId> {
        let start = self.node_count as u64;
        self.node_count += n;
        self.heads.resize(self.heads.len() + n, INVALID);
        (start..start + n as u64).map(NodeId).collect()
    }
    pub fn add_nodes_fast(&mut self, n: usize) {
        self.node_count += n;
        self.heads.resize(self.heads.len() + n, INVALID);
    }
    pub fn add_edges_flat(&mut self, pairs: &[u64]) {
        let num_edges = pairs.len() / 2;
        self.targets.reserve(num_edges);
        self.next.reserve(num_edges);
        for i in 0..num_edges {
            let u = NodeId(pairs[i * 2]);
            let v = NodeId(pairs[i * 2 + 1]);
            let idx_uv = self.targets.len() as u64;
            let idx_vu = idx_uv + 1;
            self.targets.push(v);
            self.next.push(self.heads.get(u.idx()));
            self.heads.set(u.idx(), idx_uv);
            self.targets.push(u);
            self.next.push(self.heads.get(v.idx()));
            self.heads.set(v.idx(), idx_vu);
        }
    }
    pub(crate) fn release_adjacency(&mut self) {
        self.heads.clear();
        self.next.clear();
    }

    /// Compacts the work graph in place (kept input edges first, then new ones) and returns its labels.
    fn compact_work_graph<L: U64Column>(
        &mut self,
        consumed: &[bool],
        self_loops: SelfLoopFlags<'_>,
        synthetic: &[(u64, u64, u64)],
    ) -> L {
        let mut labels = EagerWorkLabels(L::with_capacity(0));
        self.compact_work_graph_with(consumed, self_loops, synthetic, &mut labels);
        labels.0
    }

    /// Same compaction, but returns the labels in the small bitmap form.
    fn compact_work_graph_deferred(
        &mut self,
        consumed: &[bool],
        self_loops: SelfLoopFlags<'_>,
        synthetic: &[(u64, u64, u64)],
    ) -> DeferredWorkLabels {
        let mut labels = DeferredWorkLabels::empty();
        self.compact_work_graph_with(consumed, self_loops, synthetic, &mut labels);
        labels
    }

    fn compact_work_graph_with(
        &mut self,
        consumed: &[bool],
        self_loops: SelfLoopFlags<'_>,
        synthetic: &[(u64, u64, u64)],
        labels: &mut impl WorkLabelSink,
    ) {
        let old_edge_count = self.num_edges();
        assert_eq!(consumed.len(), old_edge_count);
        let retained = (0..old_edge_count)
            .filter(|&edge| !consumed[edge] && !self_loops.is_loop(edge))
            .count();
        let new_edge_count = retained
            .checked_add(synthetic.len())
            .expect("wide graph is too large");
        assert!(new_edge_count <= old_edge_count);

        self.release_adjacency();
        labels.begin(old_edge_count, retained, new_edge_count);
        let mut emitted = 0usize;
        let mut heads = vec![INVALID; self.node_count];
        let mut next = NextColumn::with_capacity(new_edge_count);
        self.targets.compact_edges(
            old_edge_count,
            |edge| !consumed[edge] && !self_loops.is_loop(edge),
            synthetic,
            |label, source, target| {
                let first = emitted
                    .checked_mul(2)
                    .expect("wide graph is too large");
                next.push(heads[source as usize]);
                heads[source as usize] = first as u64;
                next.push(heads[target as usize]);
                heads[target as usize] = first as u64 + 1;
                labels.record(emitted, label);
                emitted += 1;
            },
        );
        assert_eq!(emitted, new_edge_count);
        assert_eq!(self.num_edges(), new_edge_count);
        self.heads = HeadColumn::Plain(heads);
        self.next = next;
    }

    fn release_edge_storage(&mut self) {
        self.targets = NodeColumn::Compact(Vec::new());
    }

    pub(crate) fn packed_edge_storage(&self) -> Option<(&[u32], &[u8])> {
        self.targets.packed_parts()
    }

    pub(crate) fn split_edge_storage_u32(&self) -> Option<(&[u32], &[u32])> {
        self.targets.split_compact_parts()
    }

    pub(crate) fn split_packed_edge_storage(&self) -> Option<(&[u32], &[u8], &[u32], &[u8])> {
        self.targets.split_packed_parts()
    }

    pub(crate) fn with_edge_storage(num_nodes: usize, num_edges: usize) -> Option<Self> {
        let half_edge_count = num_edges.checked_mul(2)?;
        Some(Graph {
            node_count: num_nodes,
            heads: HeadColumn::Plain(Vec::new()),
            targets: NodeColumn::Wide(vec![0; half_edge_count]),
            next: NextColumn::Plain(Vec::new()),
        })
    }

    pub(crate) fn with_packed_edge_storage(num_nodes: usize, num_edges: usize) -> Option<Self> {
        if num_nodes as u64 > NODE_PACKED_MAX {
            return None;
        }
        let half_edge_count = packed_half_edge_count(num_edges)?;
        Some(Graph {
            node_count: num_nodes,
            heads: HeadColumn::Plain(Vec::new()),
            targets: NodeColumn::packed_with_len(half_edge_count),
            next: NextColumn::Plain(Vec::new()),
        })
    }

    pub(crate) fn with_split_edge_storage_u32(
        num_nodes: usize,
        num_edges: usize,
    ) -> Option<Self> {
        // Node ids keep u32::MAX as a marker, edge ids stay 64 bit
        if !split_u32_storage_fits(num_nodes, num_edges) {
            return None;
        }
        Some(Graph {
            node_count: num_nodes,
            heads: HeadColumn::Plain(Vec::new()),
            targets: NodeColumn::split_compact_with_source_len(num_edges),
            next: NextColumn::Plain(Vec::new()),
        })
    }

    pub(crate) fn with_split_packed_edge_storage(
        num_nodes: usize,
        num_edges: usize,
    ) -> Option<Self> {
        if num_nodes as u64 > NODE_PACKED_MAX {
            return None;
        }
        packed_half_edge_count(num_edges)?;
        Some(Graph {
            node_count: num_nodes,
            heads: HeadColumn::Plain(Vec::new()),
            targets: NodeColumn::split_packed_with_source_len(num_edges),
            next: NextColumn::Plain(Vec::new()),
        })
    }

    pub(crate) fn edge_storage_mut(&mut self) -> Option<&mut [u64]> {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return None;
        }
        match &mut self.targets {
            NodeColumn::Wide(values) => Some(values),
            NodeColumn::Compact(_) | NodeColumn::SplitCompact { .. }
            | NodeColumn::Packed { .. } | NodeColumn::SplitPacked { .. } => {
                None
            }
        }
    }

    pub(crate) fn split_edge_storage_source_mut_u32(&mut self) -> Option<&mut [u32]> {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return None;
        }
        self.targets.split_compact_source_mut()
    }

    pub(crate) fn allocate_split_edge_storage_target_u32(&mut self) -> bool {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return false;
        }
        self.targets.allocate_split_compact_target()
    }

    pub(crate) fn split_edge_storage_target_mut_u32(&mut self) -> Option<&mut [u32]> {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return None;
        }
        self.targets.split_compact_target_mut()
    }

    pub(crate) fn packed_edge_storage_low_mut(&mut self) -> Option<&mut [u32]> {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return None;
        }
        match &mut self.targets {
            NodeColumn::Packed { low, .. } => Some(low),
            _ => None,
        }
    }

    pub(crate) fn packed_edge_storage_high_mut(&mut self) -> Option<&mut [u8]> {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return None;
        }
        match &mut self.targets {
            NodeColumn::Packed { high, .. } => Some(high),
            _ => None,
        }
    }

    pub(crate) fn split_packed_edge_storage_source_low_mut(&mut self) -> Option<&mut [u32]> {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return None;
        }
        self.targets.split_packed_source_low_mut()
    }

    pub(crate) fn split_packed_edge_storage_source_high_mut(&mut self) -> Option<&mut [u8]> {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return None;
        }
        self.targets.split_packed_source_high_mut()
    }

    pub(crate) fn allocate_split_packed_edge_storage_target(&mut self) -> bool {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return false;
        }
        self.targets.allocate_split_packed_target()
    }

    pub(crate) fn split_packed_edge_storage_target_low_mut(&mut self) -> Option<&mut [u32]> {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return None;
        }
        self.targets.split_packed_target_low_mut()
    }

    pub(crate) fn split_packed_edge_storage_target_high_mut(&mut self) -> Option<&mut [u8]> {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return None;
        }
        self.targets.split_packed_target_high_mut()
    }

    pub(crate) fn finalize_edge_storage(&mut self) -> bool {
        if !self.heads.is_empty() || !self.next.is_empty() {
            return false;
        }
        if matches!(&self.targets, NodeColumn::SplitCompact { .. })
            && self.targets.split_compact_parts().is_none()
        {
            return false;
        }
        if matches!(&self.targets, NodeColumn::SplitPacked { .. })
            && self.targets.split_packed_parts().is_none()
        {
            return false;
        }
        let Some((heads, next)) = build_wide_adjacency(self.node_count, &self.targets) else {
            return false;
        };
        self.heads = heads;
        self.next = next;
        true
    }
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.node_count
    }
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.targets.len() / 2
    }
    pub fn add_edge(&mut self, u: NodeId, v: NodeId) -> EdgeId {
        let eid = EdgeId(self.num_edges() as u64);
        let idx_uv = self.targets.len() as u64;
        let idx_vu = idx_uv + 1;
        self.targets.push(v);
        self.next.push(self.heads.get(u.idx()));
        self.heads.set(u.idx(), idx_uv);
        self.targets.push(u);
        self.next.push(self.heads.get(v.idx()));
        self.heads.set(v.idx(), idx_vu);
        eid
    }
    #[inline]
    pub fn edge(&self, eid: EdgeId) -> Edge {
        let first = eid.idx() * 2;
        Edge {
            src: self.targets.get(first + 1),
            dst: self.targets.get(first),
        }
    }
    pub fn neighbors(&self, u: NodeId) -> NeighborIter<'_> {
        NeighborIter {
            graph: self,
            current: self.heads.get(u.idx()),
        }
    }
    pub fn degree(&self, u: NodeId) -> usize {
        self.neighbors(u).count()
    }
    /// reverse all adjacency lists so iteration order matches insertion order
    pub fn reverse_adj_lists(&mut self) {
        for v in 0..self.heads.len() {
            let mut prev = INVALID;
            let mut cur = self.heads.get(v);
            while cur != INVALID {
                let next = self.next.get(cur as usize);
                self.next.set(cur as usize, prev);
                prev = cur;
                cur = next;
            }
            self.heads.set(v, prev);
        }
    }
    #[inline(always)]
    pub fn adj_cursor(&self, u: NodeId) -> u64 {
        self.heads.get(u.idx())
    }
    #[inline(always)]
    pub fn adj_next(&self, cursor: u64) -> Option<(NodeId, EdgeId, u64)> {
        if cursor == INVALID {
            return None;
        }
        Some((
            self.targets.get(cursor as usize),
            EdgeId(cursor / 2),
            self.next.get(cursor as usize),
        ))
    }
}

trait TargetColumn: Sync {
    fn len(&self) -> usize;
    fn get(&self, index: usize) -> u64;
}

impl TargetColumn for NodeColumn {
    #[inline(always)]
    fn len(&self) -> usize {
        NodeColumn::len(self)
    }

    #[inline(always)]
    fn get(&self, index: usize) -> u64 {
        NodeColumn::get(self, index).0
    }
}

fn build_wide_adjacency<T: TargetColumn + ?Sized>(
    node_count: usize,
    targets: &T,
) -> Option<(HeadColumn, NextColumn)> {
    if targets.len() % 2 != 0 {
        return None;
    }
    let edge_count = targets.len() / 2;
    let valid = if edge_count >= PARALLEL_GRAPH_MIN_EDGES && spqr_thread_count() > 1 {
        let invalid = AtomicBool::new(false);
        let workers = spqr_thread_count().min(edge_count).max(1);
        let edge_chunk_len = edge_count.div_ceil(workers);
        thread::scope(|scope| {
            for chunk_index in 0..workers {
                let start = chunk_index * edge_chunk_len;
                let end = (start + edge_chunk_len).min(edge_count);
                let invalid = &invalid;
                scope.spawn(move || {
                    if (start..end).any(|edge_id| {
                        let first = edge_id * 2;
                        targets.get(first) >= node_count as u64
                            || targets.get(first + 1) >= node_count as u64
                    }) {
                        invalid.store(true, Ordering::Relaxed);
                    }
                });
            }
        });
        !invalid.load(Ordering::Relaxed)
    } else {
        !(0..edge_count).any(|edge_id| {
            let first = edge_id * 2;
            targets.get(first) >= node_count as u64 || targets.get(first + 1) >= node_count as u64
        })
    };
    if !valid {
        return None;
    }

    if edge_count >= PARALLEL_GRAPH_MIN_EDGES && spqr_thread_count() > 1 {
        let atomic_heads: Vec<AtomicU64> =
            (0..node_count).map(|_| AtomicU64::new(INVALID)).collect();
        let workers = spqr_thread_count().min(edge_count).max(1);
        let edge_chunk_len = edge_count.div_ceil(workers);
        if targets.len() as u64 <= u32::MAX as u64 || targets.len() as u64 > NEXT_PACKED_MAX {
            let mut next = vec![INVALID; targets.len()];
            thread::scope(|scope| {
                for (chunk_index, next_chunk) in next.chunks_mut(edge_chunk_len * 2).enumerate() {
                    let edge_start = chunk_index * edge_chunk_len;
                    let atomic_heads = &atomic_heads;
                    scope.spawn(move || {
                        for (offset, pair_next) in next_chunk.chunks_exact_mut(2).enumerate() {
                            let first = (edge_start + offset) * 2;
                            let dst = targets.get(first);
                            let src = targets.get(first + 1);
                            pair_next[0] =
                                atomic_heads[src as usize].swap(first as u64, Ordering::Relaxed);
                            pair_next[1] = atomic_heads[dst as usize]
                                .swap((first + 1) as u64, Ordering::Relaxed);
                        }
                    });
                }
            });
            Some((HeadColumn::Atomic(atomic_heads), NextColumn::Plain(next)))
        } else {
            let mut next = vec![u32::MAX; targets.len()];
            let high: Vec<AtomicU64> = (0..targets.len().div_ceil(32))
                .map(|_| AtomicU64::new(0))
                .collect();
            thread::scope(|scope| {
                for (chunk_index, next_chunk) in next.chunks_mut(edge_chunk_len * 2).enumerate() {
                    let edge_start = chunk_index * edge_chunk_len;
                    let atomic_heads = &atomic_heads;
                    let high = &high;
                    scope.spawn(move || {
                        for (offset, pair_next) in next_chunk.chunks_exact_mut(2).enumerate() {
                            let first = (edge_start + offset) * 2;
                            let dst = targets.get(first);
                            let src = targets.get(first + 1);
                            let next_uv =
                                atomic_heads[src as usize].swap(first as u64, Ordering::Relaxed);
                            let next_vu = atomic_heads[dst as usize]
                                .swap((first + 1) as u64, Ordering::Relaxed);
                            pair_next[0] = next_uv as u32;
                            pair_next[1] = next_vu as u32;
                            high[first / 32].fetch_or(
                                ((next_uv >> 32) & 3) << ((first % 32) * 2),
                                Ordering::Relaxed,
                            );
                            let reverse = first + 1;
                            high[reverse / 32].fetch_or(
                                ((next_vu >> 32) & 3) << ((reverse % 32) * 2),
                                Ordering::Relaxed,
                            );
                        }
                    });
                }
            });
            Some((
                HeadColumn::Atomic(atomic_heads),
                NextColumn::Packed { low: next, high },
            ))
        }
    } else {
        let mut heads = vec![INVALID; node_count];
        if targets.len() as u64 <= u32::MAX as u64 || targets.len() as u64 > NEXT_PACKED_MAX {
            let mut next = vec![INVALID; targets.len()];
            for edge_id in 0..edge_count {
                let first = edge_id * 2;
                let dst = targets.get(first);
                let src = targets.get(first + 1);
                next[first] = heads[src as usize];
                heads[src as usize] = first as u64;
                next[first + 1] = heads[dst as usize];
                heads[dst as usize] = (first + 1) as u64;
            }
            Some((HeadColumn::Plain(heads), NextColumn::Plain(next)))
        } else {
            let mut next = vec![u32::MAX; targets.len()];
            let high: Vec<AtomicU64> = (0..targets.len().div_ceil(32))
                .map(|_| AtomicU64::new(0))
                .collect();
            for edge_id in 0..edge_count {
                let first = edge_id * 2;
                let dst = targets.get(first);
                let src = targets.get(first + 1);
                let next_uv = heads[src as usize];
                heads[src as usize] = first as u64;
                let next_vu = heads[dst as usize];
                heads[dst as usize] = (first + 1) as u64;
                next[first] = next_uv as u32;
                next[first + 1] = next_vu as u32;
                high[first / 32].fetch_or(
                    ((next_uv >> 32) & 3) << ((first % 32) * 2),
                    Ordering::Relaxed,
                );
                let reverse = first + 1;
                high[reverse / 32].fetch_or(
                    ((next_vu >> 32) & 3) << ((reverse % 32) * 2),
                    Ordering::Relaxed,
                );
            }
            Some((
                HeadColumn::Plain(heads),
                NextColumn::Packed { low: next, high },
            ))
        }
    }
}

trait GraphAccess: Deref<Target = Graph> {
    #[inline(always)]
    fn as_graph(&self) -> &Graph {
        &**self
    }

    fn release_adjacency(&mut self);

    fn release_edge_storage(&mut self) {}

    fn compact_work_graph<L: U64Column>(
        &mut self,
        _consumed: &[bool],
        _self_loops: SelfLoopFlags<'_>,
        _synthetic: &[(u64, u64, u64)],
        _defer_labels: bool,
    ) -> Option<WorkGraphLabels<L>> {
        None
    }
}

struct GraphRef<'a>(&'a Graph);

impl Deref for GraphRef<'_> {
    type Target = Graph;

    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl GraphAccess for GraphRef<'_> {
    #[inline(always)]
    fn release_adjacency(&mut self) {}
}

struct GraphMut<'a, const COMPACT_WORK_GRAPH: bool>(&'a mut Graph);

impl<const COMPACT_WORK_GRAPH: bool> Deref for GraphMut<'_, COMPACT_WORK_GRAPH> {
    type Target = Graph;

    fn deref(&self) -> &Self::Target {
        self.0
    }
}

impl<const COMPACT_WORK_GRAPH: bool> GraphAccess for GraphMut<'_, COMPACT_WORK_GRAPH> {
    #[inline(always)]
    fn release_adjacency(&mut self) {
        self.0.release_adjacency();
    }

    fn release_edge_storage(&mut self) {
        self.0.release_edge_storage();
    }

    fn compact_work_graph<L: U64Column>(
        &mut self,
        consumed: &[bool],
        self_loops: SelfLoopFlags<'_>,
        synthetic: &[(u64, u64, u64)],
        defer_labels: bool,
    ) -> Option<WorkGraphLabels<L>> {
        if !COMPACT_WORK_GRAPH {
            None
        } else if defer_labels {
            Some(WorkGraphLabels::Deferred(
                self.0.compact_work_graph_deferred(consumed, self_loops, synthetic),
            ))
        } else {
            Some(WorkGraphLabels::Eager(
                self.0.compact_work_graph(consumed, self_loops, synthetic),
            ))
        }
    }
}

pub struct NeighborIter<'a> {
    graph: &'a Graph,
    current: u64,
}
impl<'a> Iterator for NeighborIter<'a> {
    type Item = (NodeId, EdgeId);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.current == INVALID {
            return None;
        }
        let edge_id = EdgeId(self.current / 2);
        let target = self.graph.targets.get(self.current as usize);
        self.current = self.graph.next.get(self.current as usize);
        Some((target, edge_id))
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpqrNodeType {
    S,
    P,
    R,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct SkeletonEdge {
    pub src: NodeId,
    pub dst: NodeId,
    pub real_edge: EdgeId,
    pub virtual_id: u64,
    pub twin_tree_node: TreeNodeId,
    pub twin_edge_idx: u64,
}

impl Default for SkeletonEdge {
    fn default() -> Self {
        SkeletonEdge {
            src: NodeId::INVALID,
            dst: NodeId::INVALID,
            real_edge: EdgeId::INVALID,
            virtual_id: INVALID,
            twin_tree_node: TreeNodeId::INVALID,
            twin_edge_idx: INVALID,
        }
    }
}

trait SkeletonEdgeStorage {
    const INLINE_SMALL_MAPPING: bool = false;
    fn with_capacity(capacity: usize) -> Self;
    fn len(&self) -> usize;
    fn push(&mut self, edge: SkeletonEdge);
    fn get(&self, index: usize) -> SkeletonEdge;
    fn pair_virtual(
        &mut self,
        first: usize,
        second: usize,
        first_tree: TreeNodeId,
        first_edge: u64,
        second_tree: TreeNodeId,
        second_edge: u64,
    );
    fn clear_virtual(&mut self, index: usize);
}

impl SkeletonEdgeStorage for Vec<SkeletonEdge> {
    fn with_capacity(capacity: usize) -> Self {
        Vec::with_capacity(capacity)
    }

    #[inline(always)]
    fn len(&self) -> usize {
        Vec::len(self)
    }

    #[inline(always)]
    fn push(&mut self, edge: SkeletonEdge) {
        Vec::push(self, edge);
    }

    #[inline(always)]
    fn get(&self, index: usize) -> SkeletonEdge {
        self[index]
    }

    fn pair_virtual(
        &mut self,
        first: usize,
        second: usize,
        first_tree: TreeNodeId,
        first_edge: u64,
        second_tree: TreeNodeId,
        second_edge: u64,
    ) {
        self[first].twin_tree_node = second_tree;
        self[first].twin_edge_idx = second_edge;
        self[second].twin_tree_node = first_tree;
        self[second].twin_edge_idx = first_edge;
    }

    fn clear_virtual(&mut self, index: usize) {
        self[index].virtual_id = INVALID;
        self[index].twin_tree_node = TreeNodeId::INVALID;
        self[index].twin_edge_idx = INVALID;
    }
}

const SKELETON_EDGE_REAL: u8 = 0;
const SKELETON_EDGE_PENDING: u8 = 1;
const SKELETON_EDGE_FIRST: u8 = 2;
const SKELETON_EDGE_SECOND: u8 = 3;
const SKELETON_EDGE_EMPTY: u8 = 4;

#[repr(C)]
#[derive(Clone, Copy)]
struct PackedPayloadSkeletonEdge {
    low: u64,
    high: u64,
}

const _: () = assert!(std::mem::size_of::<PackedPayloadSkeletonEdge>() == 16);

impl PackedPayloadSkeletonEdge {
    #[inline(always)]
    fn new(edge: SkeletonEdge) -> Self {
        let (identity, kind) = if edge.real_edge.is_valid() {
            assert!(edge.virtual_id == INVALID);
            (edge.real_edge.0, SKELETON_EDGE_REAL)
        } else if edge.virtual_id != INVALID {
            (edge.virtual_id, SKELETON_EDGE_PENDING)
        } else {
            (INVALID, SKELETON_EDGE_EMPTY)
        };
        let src = PackedU40Column::encode(edge.src.0);
        let dst = PackedU40Column::encode(edge.dst.0);
        let identity = PackedU40Column::encode(identity);
        Self {
            low: src | ((dst & 0x00ff_ffff) << 40),
            high: (dst >> 24) | (identity << 16) | ((kind as u64) << 56),
        }
    }

    #[inline(always)]
    fn src(self) -> NodeId {
        NodeId(PackedU40Column::decode(self.low & U40_MAX))
    }

    #[inline(always)]
    fn dst(self) -> NodeId {
        NodeId(PackedU40Column::decode(
            (self.low >> 40) | ((self.high & 0xffff) << 24),
        ))
    }

    #[inline(always)]
    fn identity(self) -> u64 {
        PackedU40Column::decode((self.high >> 16) & U40_MAX)
    }

    #[inline(always)]
    fn kind(self) -> u8 {
        (self.high >> 56) as u8
    }

    #[inline(always)]
    fn set_kind(&mut self, kind: u8) {
        self.high = (self.high & ((1u64 << 56) - 1)) | ((kind as u64) << 56);
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.high = (self.high & !(U40_MAX << 16)) | (U40_MAX << 16);
        self.set_kind(SKELETON_EDGE_EMPTY);
    }
}

struct PackedVirtualPairs {
    first_virtual: u64,
    first_tree: PackedU40Column,
    first_edge: PackedU40Column,
    second_tree: PackedU40Column,
    second_edge: PackedU40Column,
}

impl PackedVirtualPairs {
    fn empty() -> Self {
        Self {
            first_virtual: 0,
            first_tree: PackedU40Column::with_capacity(0),
            first_edge: PackedU40Column::with_capacity(0),
            second_tree: PackedU40Column::with_capacity(0),
            second_edge: PackedU40Column::with_capacity(0),
        }
    }

    #[inline(always)]
    fn index(&self, virtual_id: u64) -> usize {
        let index = usize::try_from(
            virtual_id
                .checked_sub(self.first_virtual)
                .expect("virtual edge is below its pair table"),
        )
        .expect("virtual edge pair index exceeds usize");
        assert!(index < self.first_tree.len());
        index
    }
}

trait PayloadPairColumn: U64Column {
    fn into_payload_pairs(
        first_virtual: u64,
        first_tree: Self,
        first_edge: Self,
        second_tree: Self,
        second_edge: Self,
    ) -> Option<PackedVirtualPairs>;
}

impl PayloadPairColumn for Vec<u64> {
    fn into_payload_pairs(
        _first_virtual: u64,
        _first_tree: Self,
        _first_edge: Self,
        _second_tree: Self,
        _second_edge: Self,
    ) -> Option<PackedVirtualPairs> {
        None
    }
}

impl PayloadPairColumn for PackedU40Column {
    fn into_payload_pairs(
        first_virtual: u64,
        first_tree: Self,
        first_edge: Self,
        second_tree: Self,
        second_edge: Self,
    ) -> Option<PackedVirtualPairs> {
        Some(PackedVirtualPairs {
            first_virtual,
            first_tree,
            first_edge,
            second_tree,
            second_edge,
        })
    }
}

struct PackedSkeletonEdges {
    edges: Vec<PackedPayloadSkeletonEdge>,
}

impl PackedSkeletonEdges {
    #[inline(always)]
    fn edge(&self, index: usize, pairs: Option<&PackedVirtualPairs>) -> SkeletonEdge {
        let edge = self.edges[index];
        let (real_edge, virtual_id, twin_tree_node, twin_edge_idx) = match edge.kind() {
            SKELETON_EDGE_REAL => (
                EdgeId(edge.identity()),
                INVALID,
                TreeNodeId::INVALID,
                INVALID,
            ),
            SKELETON_EDGE_PENDING => (
                EdgeId::INVALID,
                edge.identity(),
                TreeNodeId::INVALID,
                INVALID,
            ),
            SKELETON_EDGE_EMPTY => (EdgeId::INVALID, INVALID, TreeNodeId::INVALID, INVALID),
            SKELETON_EDGE_FIRST | SKELETON_EDGE_SECOND => {
                let pairs = pairs.expect("missing virtual edge pairs");
                let pair = pairs.index(edge.identity());
                if edge.kind() == SKELETON_EDGE_FIRST {
                    (
                        EdgeId::INVALID,
                        edge.identity(),
                        TreeNodeId(pairs.second_tree.value(pair)),
                        pairs.second_edge.value(pair),
                    )
                } else {
                    (
                        EdgeId::INVALID,
                        edge.identity(),
                        TreeNodeId(pairs.first_tree.value(pair)),
                        pairs.first_edge.value(pair),
                    )
                }
            }
            _ => panic!("invalid packed skeleton edge state"),
        };
        SkeletonEdge {
            src: edge.src(),
            dst: edge.dst(),
            real_edge,
            virtual_id,
            twin_tree_node,
            twin_edge_idx,
        }
    }
}

impl SkeletonEdgeStorage for PackedSkeletonEdges {
    const INLINE_SMALL_MAPPING: bool = true;
    fn with_capacity(capacity: usize) -> Self {
        Self {
            edges: Vec::with_capacity(capacity),
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.edges.len()
    }

    #[inline(always)]
    fn push(&mut self, edge: SkeletonEdge) {
        self.edges.push(PackedPayloadSkeletonEdge::new(edge));
    }

    #[inline(always)]
    fn get(&self, index: usize) -> SkeletonEdge {
        self.edge(index, None)
    }

    fn pair_virtual(
        &mut self,
        first: usize,
        second: usize,
        _first_tree: TreeNodeId,
        _first_edge: u64,
        _second_tree: TreeNodeId,
        _second_edge: u64,
    ) {
        assert_eq!(self.edges[first].kind(), SKELETON_EDGE_PENDING);
        assert_eq!(self.edges[second].kind(), SKELETON_EDGE_PENDING);
        assert_eq!(self.edges[first].identity(), self.edges[second].identity());
        self.edges[first].set_kind(SKELETON_EDGE_FIRST);
        self.edges[second].set_kind(SKELETON_EDGE_SECOND);
    }

    fn clear_virtual(&mut self, index: usize) {
        assert_eq!(self.edges[index].kind(), SKELETON_EDGE_PENDING);
        self.edges[index].clear();
    }
}

enum PayloadSkeletonEdges {
    Plain(Vec<SkeletonEdge>),
    Packed {
        edges: PackedSkeletonEdges,
        pairs: PackedVirtualPairs,
    },
}

pub(crate) struct PackedSkeletonColumns<'a> {
    pub edge_words: *const u64,
    pub edge_count: usize,
    pub first_virtual: u64,
    pub first_tree_low: &'a [u32],
    pub first_tree_high: &'a [u8],
    pub first_edge_low: &'a [u32],
    pub first_edge_high: &'a [u8],
    pub second_tree_low: &'a [u32],
    pub second_tree_high: &'a [u8],
    pub second_edge_low: &'a [u32],
    pub second_edge_high: &'a [u8],
}

impl PayloadSkeletonEdges {
    fn len(&self) -> usize {
        match self {
            Self::Plain(edges) => edges.len(),
            Self::Packed { edges, .. } => edges.len(),
        }
    }

    fn get(&self, index: usize) -> SkeletonEdge {
        match self {
            Self::Plain(edges) => edges[index],
            Self::Packed { edges, pairs } => edges.edge(index, Some(pairs)),
        }
    }

    fn plain_ptr(&self) -> *const SkeletonEdge {
        match self {
            Self::Plain(edges) => edges.as_ptr(),
            Self::Packed { .. } => std::ptr::null(),
        }
    }

    fn packed_columns(&self) -> Option<PackedSkeletonColumns<'_>> {
        let Self::Packed { edges, pairs } = self else {
            return None;
        };
        let pair_count = pairs.first_tree.len();
        if pairs.first_tree.high.len() != pair_count
            || pairs.first_edge.len() != pair_count
            || pairs.first_edge.high.len() != pair_count
            || pairs.second_tree.len() != pair_count
            || pairs.second_tree.high.len() != pair_count
            || pairs.second_edge.len() != pair_count
            || pairs.second_edge.high.len() != pair_count
        {
            return None;
        }
        Some(PackedSkeletonColumns {
            edge_words: edges.edges.as_ptr().cast::<u64>(),
            edge_count: edges.edges.len(),
            first_virtual: pairs.first_virtual,
            first_tree_low: &pairs.first_tree.low,
            first_tree_high: &pairs.first_tree.high,
            first_edge_low: &pairs.first_edge.low,
            first_edge_high: &pairs.first_edge.high,
            second_tree_low: &pairs.second_tree.low,
            second_tree_high: &pairs.second_tree.high,
            second_edge_low: &pairs.second_edge.low,
            second_edge_high: &pairs.second_edge.high,
        })
    }
}

enum PayloadNodeMapping {
    Plain(Vec<NodeId>),
    Packed(PackedU40Column),
}

impl PayloadNodeMapping {
    fn len(&self) -> usize {
        match self {
            Self::Plain(values) => values.len(),
            Self::Packed(values) => values.len(),
        }
    }

    fn plain_ptr(&self) -> *const NodeId {
        match self {
            Self::Plain(values) => values.as_ptr(),
            Self::Packed(_) => std::ptr::null(),
        }
    }

    fn packed_parts(&self) -> Option<(&[u32], &[u8])> {
        match self {
            Self::Packed(values) if values.low.len() == values.high.len() => {
                Some((&values.low, &values.high))
            }
            _ => None,
        }
    }

    fn copy_u64(&self, first: usize, out: &mut [u64]) {
        match self {
            Self::Plain(values) => {
                let end = first + out.len();
                for (target, value) in out.iter_mut().zip(&values[first..end]) {
                    *target = value.0;
                }
            }
            Self::Packed(values) => {
                for (offset, target) in out.iter_mut().enumerate() {
                    *target = values.value(first + offset);
                }
            }
        }
    }

    #[cfg(test)]
    fn into_plain(self) -> Vec<NodeId> {
        match self {
            Self::Plain(values) => values,
            Self::Packed(values) => (0..values.len())
                .map(|index| NodeId(values.value(index)))
                .collect(),
        }
    }
}

pub struct SpqrPayloadTree {
    pub(crate) root: TreeNodeId,
    pub(crate) node_types: Vec<SpqrNodeType>,
    pub(crate) node_parents: Vec<TreeNodeId>,
    pub(crate) children_offsets: Vec<u64>,
    pub(crate) children: Vec<TreeNodeId>,
    pub(crate) skeleton_offsets: Vec<u64>,
    skeleton_edges: PayloadSkeletonEdges,
    pub(crate) node_mapping_offsets: Vec<u64>,
    node_mapping: PayloadNodeMapping,
    pub(crate) skeleton_num_nodes: Vec<u64>,
}

impl SpqrPayloadTree {
    // Only the serializer calls this. Each column has its own buffer, so freeing one leaves the others
    pub(crate) fn release_serialized_column(&mut self, column: u32) -> bool {
        match column {
            0 => self.node_types = Vec::new(),
            1 => self.node_parents = Vec::new(),
            2 => self.children_offsets = Vec::new(),
            3 => self.children = Vec::new(),
            4 => self.skeleton_offsets = Vec::new(),
            5 => self.skeleton_num_nodes = Vec::new(),
            6..=9 => {
                if let PayloadSkeletonEdges::Packed { pairs, .. } = &mut self.skeleton_edges {
                    let empty = PackedU40Column::with_capacity(0);
                    match column {
                        6 => pairs.first_tree = empty,
                        7 => pairs.first_edge = empty,
                        8 => pairs.second_tree = empty,
                        9 => pairs.second_edge = empty,
                        _ => unreachable!(),
                    }
                }
            }
            10 => match &mut self.skeleton_edges {
                PayloadSkeletonEdges::Plain(edges) => *edges = Vec::new(),
                PayloadSkeletonEdges::Packed { edges, .. } => edges.edges = Vec::new(),
            },
            11 => self.node_mapping_offsets = Vec::new(),
            12 => match &mut self.node_mapping {
                PayloadNodeMapping::Plain(mapping) => *mapping = Vec::new(),
                PayloadNodeMapping::Packed(mapping) => *mapping = PackedU40Column::with_capacity(0),
            },
            _ => return false,
        }
        true
    }

    pub(crate) fn len(&self) -> usize {
        self.node_types.len()
    }

    pub(crate) fn skeleton_edge_count(&self) -> usize {
        self.skeleton_edges.len()
    }

    pub(crate) fn skeleton_edge(&self, index: usize) -> SkeletonEdge {
        self.skeleton_edges.get(index)
    }

    pub(crate) fn plain_skeleton_edges(&self) -> *const SkeletonEdge {
        self.skeleton_edges.plain_ptr()
    }

    pub(crate) fn packed_skeleton_columns(&self) -> Option<PackedSkeletonColumns<'_>> {
        self.skeleton_edges.packed_columns()
    }

    pub(crate) fn node_mapping_count(&self) -> usize {
        self.node_mapping.len()
    }

    pub(crate) fn plain_node_mapping(&self) -> *const NodeId {
        self.node_mapping.plain_ptr()
    }

    pub(crate) fn packed_node_mapping(&self) -> Option<(&[u32], &[u8])> {
        self.node_mapping.packed_parts()
    }

    pub(crate) fn copy_node_mapping_u64(&self, first: usize, out: &mut [u64]) {
        self.node_mapping.copy_u64(first, out);
    }

    #[cfg(test)]
    pub(crate) fn into_tree(self) -> SpqrTree {
        let skeleton_edges = (0..self.skeleton_edges.len())
            .map(|index| self.skeleton_edges.get(index))
            .collect();
        SpqrTree {
            root: self.root,
            node_types: self.node_types,
            node_parents: self.node_parents,
            children_offsets: self.children_offsets,
            children: self.children,
            skeleton_offsets: self.skeleton_offsets,
            skeleton_edges,
            node_mapping_offsets: self.node_mapping_offsets,
            node_mapping: self.node_mapping.into_plain(),
            skeleton_num_nodes: self.skeleton_num_nodes,
            edge_to_tree_node: Vec::new(),
            min_real_per_node: Vec::new(),
        }
    }
}

pub struct SkeletonView<'a> {
    pub num_nodes: u64,
    pub edges: &'a [SkeletonEdge],
    pub node_to_original: &'a [NodeId],
}

impl<'a> SkeletonView<'a> {
    pub fn poles(&self) -> (NodeId, NodeId) {
        (self.node_to_original[0], self.node_to_original[1])
    }
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }
}

pub struct SpqrTreeNodeView<'a> {
    pub node_type: SpqrNodeType,
    pub skeleton: SkeletonView<'a>,
    pub parent: TreeNodeId,
    pub children: &'a [TreeNodeId],
}

#[derive(Clone, PartialEq, Eq)]
pub struct SpqrTree {
    pub root: TreeNodeId,
    pub node_types: Vec<SpqrNodeType>,
    pub node_parents: Vec<TreeNodeId>,
    pub children_offsets: Vec<u64>,
    pub children: Vec<TreeNodeId>,
    pub skeleton_offsets: Vec<u64>,
    pub skeleton_edges: Vec<SkeletonEdge>,
    pub node_mapping_offsets: Vec<u64>,
    pub node_mapping: Vec<NodeId>,
    pub skeleton_num_nodes: Vec<u64>,
    pub edge_to_tree_node: Vec<TreeNodeId>,
    pub min_real_per_node: Vec<u64>,
}

impl SpqrTree {
    pub fn len(&self) -> usize {
        self.node_types.len()
    }

    pub fn is_empty(&self) -> bool {
        self.node_types.is_empty()
    }

    #[inline]
    pub fn node_type(&self, id: TreeNodeId) -> SpqrNodeType {
        self.node_types[id.idx()]
    }

    #[inline]
    pub fn parent(&self, id: TreeNodeId) -> TreeNodeId {
        self.node_parents[id.idx()]
    }

    #[inline]
    pub fn children_slice(&self, id: TreeNodeId) -> &[TreeNodeId] {
        let start = self.children_offsets[id.idx()] as usize;
        let end = self.children_offsets[id.idx() + 1] as usize;
        &self.children[start..end]
    }

    #[inline]
    pub fn skeleton_edges_slice(&self, id: TreeNodeId) -> &[SkeletonEdge] {
        let start = self.skeleton_offsets[id.idx()] as usize;
        let end = self.skeleton_offsets[id.idx() + 1] as usize;
        &self.skeleton_edges[start..end]
    }

    #[inline]
    pub fn skeleton_edges_slice_mut(&mut self, id: TreeNodeId) -> &mut [SkeletonEdge] {
        let start = self.skeleton_offsets[id.idx()] as usize;
        let end = self.skeleton_offsets[id.idx() + 1] as usize;
        &mut self.skeleton_edges[start..end]
    }

    #[inline]
    pub fn skeleton_edge_mut(
        &mut self,
        tree_node: TreeNodeId,
        edge_idx: usize,
    ) -> &mut SkeletonEdge {
        let start = self.skeleton_offsets[tree_node.idx()] as usize;
        &mut self.skeleton_edges[start + edge_idx]
    }

    #[inline]
    pub fn node_mapping_slice(&self, id: TreeNodeId) -> &[NodeId] {
        let start = self.node_mapping_offsets[id.idx()] as usize;
        let end = self.node_mapping_offsets[id.idx() + 1] as usize;
        &self.node_mapping[start..end]
    }

    #[inline]
    pub fn skeleton_num_nodes(&self, id: TreeNodeId) -> u64 {
        self.skeleton_num_nodes[id.idx()]
    }

    pub fn node(&self, id: TreeNodeId) -> SpqrTreeNodeView<'_> {
        SpqrTreeNodeView {
            node_type: self.node_types[id.idx()],
            skeleton: SkeletonView {
                num_nodes: self.skeleton_num_nodes[id.idx()],
                edges: self.skeleton_edges_slice(id),
                node_to_original: self.node_mapping_slice(id),
            },
            parent: self.node_parents[id.idx()],
            children: self.children_slice(id),
        }
    }

    pub fn tree_node_of_edge(&self, eid: EdgeId) -> TreeNodeId {
        self.edge_to_tree_node[eid.idx()]
    }

    pub fn count_by_type(&self) -> (usize, usize, usize) {
        let (mut s, mut p, mut r) = (0, 0, 0);
        for &t in &self.node_types {
            match t {
                SpqrNodeType::S => s += 1,
                SpqrNodeType::P => p += 1,
                SpqrNodeType::R => r += 1,
            }
        }
        (s, p, r)
    }

    pub fn iter(&self) -> impl Iterator<Item = TreeNodeId> + '_ {
        (0..self.len()).map(|i| TreeNodeId(i as u64))
    }

    fn empty(num_edges: usize) -> Self {
        SpqrTree {
            root: TreeNodeId::INVALID,
            node_types: Vec::new(),
            node_parents: Vec::new(),
            children_offsets: vec![0],
            children: Vec::new(),
            skeleton_offsets: vec![0],
            skeleton_edges: Vec::new(),
            node_mapping_offsets: vec![0],
            node_mapping: Vec::new(),
            skeleton_num_nodes: Vec::new(),
            edge_to_tree_node: vec![TreeNodeId::INVALID; num_edges],
            min_real_per_node: Vec::new(),
        }
    }

    fn single_node(
        num_edges: usize,
        node_type: SpqrNodeType,
        num_skel_nodes: u64,
        edges: Vec<SkeletonEdge>,
        node_to_original: Vec<NodeId>,
        track_edge_mapping: bool,
    ) -> Self {
        let mut edge_to_tree_node = if track_edge_mapping {
            vec![TreeNodeId::INVALID; num_edges]
        } else {
            Vec::new()
        };
        let mut min_real: u64 = u64::MAX;
        for edge in &edges {
            if edge.real_edge.is_valid() {
                if track_edge_mapping {
                    edge_to_tree_node[edge.real_edge.idx()] = TreeNodeId(0);
                }
                if edge.real_edge.0 < min_real {
                    min_real = edge.real_edge.0;
                }
            }
        }

        SpqrTree {
            root: TreeNodeId(0),
            node_types: vec![node_type],
            node_parents: vec![TreeNodeId::INVALID],
            children_offsets: vec![0, 0],
            children: Vec::new(),
            skeleton_offsets: vec![0, edges.len() as u64],
            skeleton_edges: edges,
            node_mapping_offsets: vec![0, node_to_original.len() as u64],
            node_mapping: node_to_original,
            skeleton_num_nodes: vec![num_skel_nodes],
            edge_to_tree_node,
            min_real_per_node: vec![min_real],
        }
    }
}

/// result of an SPQR decomposition.
///
/// any self-loops present in the input graph are collected in self_loops
///
/// for self loop edges, tree.tree_node_of_edge() returns TreeNodeId::INVALID.
pub struct SpqrResult {
    pub tree: SpqrTree,
    /// Selfloop edges (v,v) stripped before decomposition
    pub self_loops: Vec<EdgeId>,
}

pub(crate) struct SpqrPayloadResult {
    pub(crate) tree: SpqrPayloadTree,
}

struct AssembledSpqrTree<E, M> {
    root: TreeNodeId,
    node_types: Vec<SpqrNodeType>,
    node_parents: Vec<TreeNodeId>,
    children_offsets: Vec<u64>,
    children: Vec<TreeNodeId>,
    skeleton_offsets: Vec<u64>,
    skeleton_edges: E,
    node_mapping_offsets: Vec<u64>,
    node_mapping: M,
    skeleton_num_nodes: Vec<u64>,
    edge_to_tree_node: Vec<TreeNodeId>,
    min_real_per_node: Vec<u64>,
    payload_pairs: Option<PackedVirtualPairs>,
}

impl AssembledSpqrTree<Vec<SkeletonEdge>, Vec<NodeId>> {
    fn into_tree(self) -> SpqrTree {
        SpqrTree {
            root: self.root,
            node_types: self.node_types,
            node_parents: self.node_parents,
            children_offsets: self.children_offsets,
            children: self.children,
            skeleton_offsets: self.skeleton_offsets,
            skeleton_edges: self.skeleton_edges,
            node_mapping_offsets: self.node_mapping_offsets,
            node_mapping: self.node_mapping,
            skeleton_num_nodes: self.skeleton_num_nodes,
            edge_to_tree_node: self.edge_to_tree_node,
            min_real_per_node: self.min_real_per_node,
        }
    }

    fn into_payload_tree(self) -> SpqrPayloadTree {
        SpqrPayloadTree {
            root: self.root,
            node_types: self.node_types,
            node_parents: self.node_parents,
            children_offsets: self.children_offsets,
            children: self.children,
            skeleton_offsets: self.skeleton_offsets,
            skeleton_edges: PayloadSkeletonEdges::Plain(self.skeleton_edges),
            node_mapping_offsets: self.node_mapping_offsets,
            node_mapping: PayloadNodeMapping::Plain(self.node_mapping),
            skeleton_num_nodes: self.skeleton_num_nodes,
        }
    }
}

impl AssembledSpqrTree<PackedSkeletonEdges, PackedU40Column> {
    fn into_payload_tree(self) -> SpqrPayloadTree {
        let pairs = self.payload_pairs.unwrap_or_else(PackedVirtualPairs::empty);
        SpqrPayloadTree {
            root: self.root,
            node_types: self.node_types,
            node_parents: self.node_parents,
            children_offsets: self.children_offsets,
            children: self.children,
            skeleton_offsets: self.skeleton_offsets,
            skeleton_edges: PayloadSkeletonEdges::Packed {
                edges: self.skeleton_edges,
                pairs,
            },
            node_mapping_offsets: self.node_mapping_offsets,
            node_mapping: PayloadNodeMapping::Packed(self.node_mapping),
            skeleton_num_nodes: self.skeleton_num_nodes,
        }
    }
}

struct SpqrTreeBuilder<E, M, const TRACK_EDGE_MAPPING: bool, const TRACK_MIN_REAL: bool> {
    node_types: Vec<SpqrNodeType>,
    node_parents: Vec<TreeNodeId>,
    skeleton_num_nodes: Vec<u64>,
    skeleton_offsets: Vec<u64>,
    skeleton_edges: E,
    node_mapping_offsets: Vec<u64>,
    node_mapping: M,
    edge_to_tree_node: Vec<TreeNodeId>,
    min_real_per_node: Vec<u64>,
}

impl<
        E: SkeletonEdgeStorage,
        M: NodeMappingStorage,
        const TRACK_EDGE_MAPPING: bool,
        const TRACK_MIN_REAL: bool,
    > SpqrTreeBuilder<E, M, TRACK_EDGE_MAPPING, TRACK_MIN_REAL>
{
    #[inline]
    fn new(num_edges: usize, node_types: Vec<SpqrNodeType>, skeleton_edges: usize) -> Self {
        let nodes = node_types.len();
        let mut skeleton_offsets = Vec::with_capacity(nodes + 1);
        skeleton_offsets.push(0);
        let mut node_mapping_offsets = Vec::with_capacity(nodes + 1);
        node_mapping_offsets.push(0);
        SpqrTreeBuilder {
            node_types,
            node_parents: Vec::with_capacity(nodes),
            skeleton_num_nodes: Vec::with_capacity(nodes),
            skeleton_offsets,
            skeleton_edges: E::with_capacity(skeleton_edges),
            node_mapping_offsets,
            node_mapping: M::empty(),
            edge_to_tree_node: if TRACK_EDGE_MAPPING {
                vec![TreeNodeId::INVALID; num_edges]
            } else {
                Vec::new()
            },
            min_real_per_node: if TRACK_MIN_REAL {
                Vec::with_capacity(nodes)
            } else {
                Vec::new()
            },
        }
    }

    #[inline(always)]
    fn begin_node(&mut self) -> TreeNodeId {
        let tid = TreeNodeId(self.node_parents.len() as u64);
        self.node_parents.push(TreeNodeId::INVALID);
        self.skeleton_num_nodes.push(0);
        if TRACK_MIN_REAL {
            self.min_real_per_node.push(u64::MAX);
        }
        tid
    }

    #[inline(always)]
    fn push_edge(&mut self, tid: TreeNodeId, edge: SkeletonEdge) {
        if edge.real_edge.is_valid() {
            if TRACK_EDGE_MAPPING {
                self.edge_to_tree_node[edge.real_edge.idx()] = tid;
            }
            if TRACK_MIN_REAL {
                let minimum = &mut self.min_real_per_node[tid.idx()];
                *minimum = (*minimum).min(edge.real_edge.0);
            }
        }
        self.skeleton_edges.push(edge);
    }

    #[inline(always)]
    fn finish_node(&mut self, tid: TreeNodeId, num_nodes: u64) {
        self.skeleton_num_nodes[tid.idx()] = num_nodes;
        self.skeleton_offsets.push(self.skeleton_edges.len() as u64);
        self.node_mapping_offsets
            .push(self.node_mapping.node_count() as u64);
    }

    #[inline(always)]
    fn skeleton_edge(&self, tree_node: TreeNodeId, edge_idx: usize) -> SkeletonEdge {
        let start = self.skeleton_offsets[tree_node.idx()] as usize;
        self.skeleton_edges.get(start + edge_idx)
    }

    fn pair_virtual(
        &mut self,
        first_tree: TreeNodeId,
        first_edge: usize,
        second_tree: TreeNodeId,
        second_edge: usize,
    ) {
        let first = self.skeleton_offsets[first_tree.idx()] as usize + first_edge;
        let second = self.skeleton_offsets[second_tree.idx()] as usize + second_edge;
        self.skeleton_edges.pair_virtual(
            first,
            second,
            first_tree,
            first_edge as u64,
            second_tree,
            second_edge as u64,
        );
    }

    fn clear_virtual(&mut self, tree_node: TreeNodeId, edge_idx: usize) {
        let index = self.skeleton_offsets[tree_node.idx()] as usize + edge_idx;
        self.skeleton_edges.clear_virtual(index);
    }

    #[inline(always)]
    fn skeleton_edges_len(&self, tree_node: TreeNodeId) -> usize {
        let start = self.skeleton_offsets[tree_node.idx()] as usize;
        let end = self.skeleton_offsets[tree_node.idx() + 1] as usize;
        end - start
    }

    #[inline(always)]
    fn num_nodes(&self) -> usize {
        self.node_types.len()
    }

    fn finalize_with_children(
        self,
        root: TreeNodeId,
        children_offsets: Vec<u64>,
        children: Vec<TreeNodeId>,
        payload_pairs: Option<PackedVirtualPairs>,
    ) -> AssembledSpqrTree<E, M> {
        AssembledSpqrTree {
            root,
            node_types: self.node_types,
            node_parents: self.node_parents,
            children_offsets,
            children,
            skeleton_offsets: self.skeleton_offsets,
            skeleton_edges: self.skeleton_edges,
            node_mapping_offsets: self.node_mapping_offsets,
            node_mapping: self.node_mapping,
            skeleton_num_nodes: self.skeleton_num_nodes,
            edge_to_tree_node: self.edge_to_tree_node,
            min_real_per_node: self.min_real_per_node,
            payload_pairs,
        }
    }

    fn finalize_empty(self) -> AssembledSpqrTree<E, M> {
        AssembledSpqrTree {
            root: TreeNodeId::INVALID,
            node_types: Vec::new(),
            node_parents: Vec::new(),
            children_offsets: vec![0],
            children: Vec::new(),
            skeleton_offsets: vec![0],
            skeleton_edges: E::with_capacity(0),
            node_mapping_offsets: vec![0],
            node_mapping: M::empty(),
            skeleton_num_nodes: Vec::new(),
            edge_to_tree_node: self.edge_to_tree_node,
            min_real_per_node: Vec::new(),
            payload_pairs: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StackEdge {
    src: u64,
    dst: u64,
    eid: u64,
}

const STACK_EDGE_PACK_MIN: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PackedStackEdge {
    low: u64,
    high: u64,
}

impl PackedStackEdge {
    #[inline(always)]
    fn encode(value: u64) -> u64 {
        if value == INVALID {
            U40_MAX
        } else {
            assert!(value < U40_MAX, "stack edge value does not fit in 40 bits");
            value
        }
    }

    #[inline(always)]
    fn decode(value: u64) -> u64 {
        if value == U40_MAX {
            INVALID
        } else {
            value
        }
    }

    #[inline(always)]
    fn fits(edge: StackEdge) -> bool {
        [edge.src, edge.dst, edge.eid]
            .into_iter()
            .all(|value| value == INVALID || value < U40_MAX)
    }

    #[inline(always)]
    fn pack(edge: StackEdge) -> Self {
        let src = Self::encode(edge.src);
        let dst = Self::encode(edge.dst);
        let eid = Self::encode(edge.eid);
        Self {
            low: src | ((dst & 0x00ff_ffff) << 40),
            high: (dst >> 24) | (eid << 16),
        }
    }

    #[inline(always)]
    fn unpack(self) -> StackEdge {
        StackEdge {
            src: Self::decode(self.low & U40_MAX),
            dst: Self::decode((self.low >> 40) | ((self.high & 0xffff) << 24)),
            eid: Self::decode((self.high >> 16) & U40_MAX),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum StackEdges {
    Plain(Vec<StackEdge>),
    Packed(Vec<PackedStackEdge>),
}

impl Default for StackEdges {
    fn default() -> Self {
        Self::Plain(Vec::new())
    }
}

impl From<Vec<StackEdge>> for StackEdges {
    fn from(edges: Vec<StackEdge>) -> Self {
        if edges.len() >= STACK_EDGE_PACK_MIN && edges.iter().copied().all(PackedStackEdge::fits) {
            Self::Packed(edges.into_iter().map(PackedStackEdge::pack).collect())
        } else {
            Self::Plain(edges)
        }
    }
}

impl StackEdges {
    #[inline(always)]
    fn len(&self) -> usize {
        match self {
            Self::Plain(edges) => edges.len(),
            Self::Packed(edges) => edges.len(),
        }
    }

    #[inline(always)]
    fn get(&self, index: usize) -> StackEdge {
        match self {
            Self::Plain(edges) => edges[index],
            Self::Packed(edges) => edges[index].unpack(),
        }
    }

    #[inline(always)]
    fn push(&mut self, edge: StackEdge) {
        match self {
            Self::Plain(edges) => edges.push(edge),
            Self::Packed(edges) if PackedStackEdge::fits(edge) => {
                edges.push(PackedStackEdge::pack(edge));
            }
            Self::Packed(_) => {
                let mut plain = self.take_plain();
                plain.push(edge);
                *self = Self::Plain(plain);
            }
        }
    }

    #[inline(always)]
    fn swap_remove(&mut self, index: usize) -> StackEdge {
        match self {
            Self::Plain(edges) => edges.swap_remove(index),
            Self::Packed(edges) => edges.swap_remove(index).unpack(),
        }
    }

    fn retain(&mut self, mut keep: impl FnMut(&StackEdge) -> bool) {
        match self {
            Self::Plain(edges) => edges.retain(keep),
            Self::Packed(edges) => edges.retain(|edge| keep(&edge.unpack())),
        }
    }

    fn map_in_place(&mut self, mut map: impl FnMut(StackEdge) -> StackEdge) {
        match self {
            Self::Plain(edges) => {
                for edge in edges {
                    *edge = map(*edge);
                }
            }
            Self::Packed(edges) => {
                let mut overflow = None;
                for (index, edge) in edges.iter_mut().enumerate() {
                    let mapped = map(edge.unpack());
                    if !PackedStackEdge::fits(mapped) {
                        overflow = Some((index, mapped));
                        break;
                    }
                    *edge = PackedStackEdge::pack(mapped);
                }
                if let Some((index, mapped)) = overflow {
                    let packed = match std::mem::take(self) {
                        Self::Packed(edges) => edges,
                        Self::Plain(_) => unreachable!(),
                    };
                    let mut plain = packed
                        .into_iter()
                        .map(PackedStackEdge::unpack)
                        .collect::<Vec<_>>();
                    plain[index] = mapped;
                    for edge in &mut plain[index + 1..] {
                        *edge = map(*edge);
                    }
                    *self = Self::Plain(plain);
                }
            }
        }
    }

    fn append(&mut self, other: &mut Self) {
        let right = std::mem::take(other);
        match (std::mem::take(self), right) {
            (Self::Plain(mut left), Self::Plain(mut right)) => {
                left.append(&mut right);
                *self = Self::Plain(left);
            }
            (Self::Packed(mut left), Self::Packed(mut right)) => {
                left.append(&mut right);
                *self = Self::Packed(left);
            }
            (Self::Plain(mut left), Self::Packed(right)) => {
                left.extend(right.into_iter().map(PackedStackEdge::unpack));
                *self = Self::Plain(left);
            }
            (Self::Packed(left), Self::Plain(mut right)) => {
                if right.iter().copied().all(PackedStackEdge::fits) {
                    let mut packed = left;
                    packed.extend(right.drain(..).map(PackedStackEdge::pack));
                    *self = Self::Packed(packed);
                } else {
                    let mut plain = left
                        .into_iter()
                        .map(PackedStackEdge::unpack)
                        .collect::<Vec<_>>();
                    plain.append(&mut right);
                    *self = Self::Plain(plain);
                }
            }
        }
    }

    fn compact(&mut self) {
        let should_pack = match self {
            Self::Plain(edges) => {
                edges.len() >= STACK_EDGE_PACK_MIN
                    && edges.iter().copied().all(PackedStackEdge::fits)
            }
            Self::Packed(_) => false,
        };
        if should_pack {
            let plain = self.take_plain();
            *self = Self::Packed(plain.into_iter().map(PackedStackEdge::pack).collect());
        }
    }

    fn take_plain(&mut self) -> Vec<StackEdge> {
        match std::mem::take(self) {
            Self::Plain(edges) => edges,
            Self::Packed(edges) => edges.into_iter().map(PackedStackEdge::unpack).collect(),
        }
    }

    #[inline(always)]
    fn for_each(&self, mut visit: impl FnMut(StackEdge)) {
        match self {
            Self::Plain(edges) => {
                for &edge in edges {
                    visit(edge);
                }
            }
            Self::Packed(edges) => {
                for &edge in edges {
                    visit(edge.unpack());
                }
            }
        }
    }

    #[inline(always)]
    fn for_each_indexed(&self, mut visit: impl FnMut(usize, StackEdge)) {
        match self {
            Self::Plain(edges) => {
                for (index, &edge) in edges.iter().enumerate() {
                    visit(index, edge);
                }
            }
            Self::Packed(edges) => {
                for (index, &edge) in edges.iter().enumerate() {
                    visit(index, edge.unpack());
                }
            }
        }
    }
}

trait ComponentEdges: Clone + fmt::Debug + PartialEq + Eq + Default + Send + Sync {
    const PREFERS_PACKED_REMAINDER: bool;

    fn with_capacity(capacity: usize) -> Self;
    fn from_edges(edges: Vec<StackEdge>) -> Self;
    fn from_packed_edges(edges: Vec<PackedStackEdge>) -> Self;
    fn len(&self) -> usize;
    fn get(&self, index: usize) -> StackEdge;
    fn push(&mut self, edge: StackEdge);
    fn swap_remove(&mut self, index: usize) -> StackEdge;
    fn retain(&mut self, keep: impl FnMut(&StackEdge) -> bool);
    fn map_in_place(&mut self, map: impl FnMut(StackEdge) -> StackEdge);
    fn append(&mut self, other: &mut Self);
    fn compact(&mut self);
    fn for_each(&self, visit: impl FnMut(StackEdge));
    fn for_each_indexed(&self, visit: impl FnMut(usize, StackEdge));

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl ComponentEdges for Vec<StackEdge> {
    const PREFERS_PACKED_REMAINDER: bool = false;

    #[inline]
    fn with_capacity(capacity: usize) -> Self {
        Vec::with_capacity(capacity)
    }

    #[inline(always)]
    fn from_edges(edges: Vec<StackEdge>) -> Self {
        edges
    }

    #[inline(always)]
    fn from_packed_edges(edges: Vec<PackedStackEdge>) -> Self {
        edges.into_iter().map(PackedStackEdge::unpack).collect()
    }

    #[inline(always)]
    fn len(&self) -> usize {
        Vec::len(self)
    }

    #[inline(always)]
    fn get(&self, index: usize) -> StackEdge {
        self[index]
    }

    #[inline(always)]
    fn push(&mut self, edge: StackEdge) {
        Vec::push(self, edge);
    }

    #[inline(always)]
    fn swap_remove(&mut self, index: usize) -> StackEdge {
        Vec::swap_remove(self, index)
    }

    #[inline(always)]
    fn retain(&mut self, keep: impl FnMut(&StackEdge) -> bool) {
        Vec::retain(self, keep);
    }

    #[inline(always)]
    fn map_in_place(&mut self, mut map: impl FnMut(StackEdge) -> StackEdge) {
        for edge in self {
            *edge = map(*edge);
        }
    }

    #[inline(always)]
    fn append(&mut self, other: &mut Self) {
        Vec::append(self, other);
    }

    #[inline(always)]
    fn compact(&mut self) {}

    #[inline(always)]
    fn for_each(&self, mut visit: impl FnMut(StackEdge)) {
        for &edge in self {
            visit(edge);
        }
    }

    #[inline(always)]
    fn for_each_indexed(&self, mut visit: impl FnMut(usize, StackEdge)) {
        for (index, &edge) in self.iter().enumerate() {
            visit(index, edge);
        }
    }
}

impl ComponentEdges for StackEdges {
    const PREFERS_PACKED_REMAINDER: bool = true;

    #[inline]
    fn with_capacity(capacity: usize) -> Self {
        Self::Packed(Vec::with_capacity(capacity))
    }

    #[inline(always)]
    fn from_edges(edges: Vec<StackEdge>) -> Self {
        Self::from(edges)
    }

    #[inline(always)]
    fn from_packed_edges(edges: Vec<PackedStackEdge>) -> Self {
        Self::Packed(edges)
    }

    #[inline(always)]
    fn len(&self) -> usize {
        Self::len(self)
    }

    #[inline(always)]
    fn get(&self, index: usize) -> StackEdge {
        Self::get(self, index)
    }

    #[inline(always)]
    fn push(&mut self, edge: StackEdge) {
        Self::push(self, edge);
    }

    #[inline(always)]
    fn swap_remove(&mut self, index: usize) -> StackEdge {
        Self::swap_remove(self, index)
    }

    #[inline(always)]
    fn retain(&mut self, keep: impl FnMut(&StackEdge) -> bool) {
        Self::retain(self, keep);
    }

    #[inline(always)]
    fn map_in_place(&mut self, map: impl FnMut(StackEdge) -> StackEdge) {
        Self::map_in_place(self, map);
    }

    #[inline(always)]
    fn append(&mut self, other: &mut Self) {
        Self::append(self, other);
    }

    #[inline(always)]
    fn compact(&mut self) {
        Self::compact(self);
    }

    #[inline(always)]
    fn for_each(&self, visit: impl FnMut(StackEdge)) {
        Self::for_each(self, visit);
    }

    #[inline(always)]
    fn for_each_indexed(&self, visit: impl FnMut(usize, StackEdge)) {
        Self::for_each_indexed(self, visit);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SplitComponent<CE: ComponentEdges = Vec<StackEdge>> {
    edges: CE,
    pole_a: u64,
    pole_b: u64,
}

impl<CE: ComponentEdges> SplitComponent<CE> {
    fn new(edges: Vec<StackEdge>, pole_a: u64, pole_b: u64) -> Self {
        Self {
            edges: CE::from_edges(edges),
            pole_a,
            pole_b,
        }
    }

    fn from_array<const N: usize>(edges: [StackEdge; N], pole_a: u64, pole_b: u64) -> Self {
        let mut storage = CE::with_capacity(N);
        for edge in edges {
            storage.push(edge);
        }
        Self {
            edges: storage,
            pole_a,
            pole_b,
        }
    }
}

#[inline]
fn next_virtual_id(next_virtual: &mut u64) -> u64 {
    let vid = *next_virtual;
    assert!(vid != INVALID, "wide SPQR virtual edge id overflow");
    *next_virtual = (*next_virtual)
        .checked_add(1)
        .expect("wide SPQR virtual edge id overflow");
    vid
}

#[derive(Default, Clone, Copy, Debug)]
pub(crate) struct SpqrRawBuildTimings {
    pub t_self_loop_scan_us: u64,
    pub t_tree_total_us: u64,
    pub t_precheck_us: u64,
    pub t_split_multi_edges_us: u64,
    pub t_work_graph_us: u64,
    pub t_triconn_us: u64,
    pub t_relabel_us: u64,
    pub t_combine_us: u64,
    pub t_merge_us: u64,
    pub t_assemble_us: u64,

    pub c_multi_components: u64,
    pub c_triconn_components: u64,
    pub c_precombine_components: u64,
    pub c_combined_components: u64,
    pub c_merged_components: u64,
    pub c_merged_real_edges: u64,
    pub c_merged_virtual_incidences: u64,
    pub c_virtual_id_span: u64,
    pub c_tree_nodes: u64,
    pub c_tree_edges: u64,
    pub c_tree_skeleton_edges: u64,
    pub c_tree_virtual_incidences: u64,
}

#[derive(Clone, Copy)]
struct SelfLoopFlags<'a> {
    flags: Option<&'a [bool]>,
}

impl<'a> SelfLoopFlags<'a> {
    #[inline(always)]
    fn none() -> Self {
        Self { flags: None }
    }

    #[inline(always)]
    fn from_slice(flags: &'a [bool]) -> Self {
        Self { flags: Some(flags) }
    }

    #[inline(always)]
    fn is_loop(self, idx: usize) -> bool {
        match self.flags {
            Some(flags) => flags[idx],
            None => false,
        }
    }

    #[inline]
    fn count(self) -> usize {
        match self.flags {
            Some(flags) => flags.iter().filter(|&&b| b).count(),
            None => 0,
        }
    }

    #[inline]
    fn any(self) -> bool {
        match self.flags {
            Some(flags) => flags.iter().any(|&b| b),
            None => false,
        }
    }
}

trait TreeAssembly {
    type Tree;

    fn from_tree(tree: SpqrTree) -> Self::Tree;
    fn release_input_graph<G: GraphAccess>(_graph: &mut G) {}
    fn release_input_edges<G: GraphAccess>(_graph: &mut G) {}
    fn assemble<CE: ComponentEdges>(
        node_count: usize,
        edge_count: usize,
        components: Vec<SplitComponent<CE>>,
        component_types: Vec<SpqrNodeType>,
        next_virtual: u64,
        track_edge_mapping: bool,
    ) -> Self::Tree;
    fn counts(tree: &Self::Tree) -> (usize, usize, usize, usize);
}

struct GeneralTreeAssembly<const RELEASE_INPUT_EDGES: bool = false>;

impl<const RELEASE_INPUT_EDGES: bool> TreeAssembly for GeneralTreeAssembly<RELEASE_INPUT_EDGES> {
    type Tree = SpqrTree;

    fn from_tree(tree: SpqrTree) -> Self::Tree {
        tree
    }

    fn release_input_graph<G: GraphAccess>(graph: &mut G) {
        if RELEASE_INPUT_EDGES {
            graph.release_adjacency();
            graph.release_edge_storage();
        }
    }

    fn release_input_edges<G: GraphAccess>(graph: &mut G) {
        if RELEASE_INPUT_EDGES {
            graph.release_edge_storage();
        }
    }

    fn assemble<CE: ComponentEdges>(
        node_count: usize,
        edge_count: usize,
        components: Vec<SplitComponent<CE>>,
        component_types: Vec<SpqrNodeType>,
        next_virtual: u64,
        track_edge_mapping: bool,
    ) -> Self::Tree {
        assemble_spqr_tree(
            node_count,
            edge_count,
            components,
            component_types,
            next_virtual,
            track_edge_mapping,
        )
    }

    fn counts(tree: &Self::Tree) -> (usize, usize, usize, usize) {
        (
            tree.len(),
            tree.children.len(),
            tree.skeleton_edges.len(),
            tree.skeleton_edges
                .iter()
                .filter(|edge| edge.virtual_id != INVALID)
                .count(),
        )
    }
}

#[path = "wide_query_core.rs"]
mod query_core;
pub(crate) use query_core::{
    build_spqr_query_core_releasing, PackedQueryCore, PackedQueryCoreResult,
    PackedQueryCoreSkeletons, QueryCoreEdge, QueryCoreRecord, QueryCoreResult,
};

struct PayloadTreeAssembly;

impl TreeAssembly for PayloadTreeAssembly {
    type Tree = SpqrPayloadTree;

    fn from_tree(tree: SpqrTree) -> Self::Tree {
        SpqrPayloadTree {
            root: tree.root,
            node_types: tree.node_types,
            node_parents: tree.node_parents,
            children_offsets: tree.children_offsets,
            children: tree.children,
            skeleton_offsets: tree.skeleton_offsets,
            skeleton_edges: PayloadSkeletonEdges::Plain(tree.skeleton_edges),
            node_mapping_offsets: tree.node_mapping_offsets,
            node_mapping: PayloadNodeMapping::Plain(tree.node_mapping),
            skeleton_num_nodes: tree.skeleton_num_nodes,
        }
    }

    fn release_input_edges<G: GraphAccess>(graph: &mut G) {
        graph.release_edge_storage();
    }

    fn release_input_graph<G: GraphAccess>(graph: &mut G) {
        graph.release_adjacency();
        graph.release_edge_storage();
    }

    fn assemble<CE: ComponentEdges>(
        node_count: usize,
        edge_count: usize,
        components: Vec<SplitComponent<CE>>,
        component_types: Vec<SpqrNodeType>,
        next_virtual: u64,
        track_edge_mapping: bool,
    ) -> Self::Tree {
        debug_assert!(!track_edge_mapping);
        assemble_spqr_payload_tree(
            node_count,
            edge_count,
            components,
            component_types,
            next_virtual,
        )
    }

    fn counts(tree: &Self::Tree) -> (usize, usize, usize, usize) {
        let skeleton_edges = tree.skeleton_edge_count();
        let virtual_edges = (0..skeleton_edges)
            .filter(|&index| tree.skeleton_edge(index).virtual_id != INVALID)
            .count();
        (
            tree.len(),
            tree.children.len(),
            skeleton_edges,
            virtual_edges,
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MultiEdgeMode {
    General,
    KnownSimple,
    Bounded,
}

/// Build an SPQR tree
///
/// we returns here an SpqrResult whose tree is a SPQR tree and whose self_loops contains any (v,v) edges found in the input
pub fn build_spqr(graph: &Graph) -> SpqrResult {
    let m = graph.num_edges();

    let mut self_loops: Vec<EdgeId> = Vec::new();
    let mut is_self_loop = vec![false; m];
    for i in 0..m {
        let e = graph.edge(EdgeId(i as u64));
        if e.src == e.dst {
            is_self_loop[i] = true;
            self_loops.push(EdgeId(i as u64));
        }
    }

    let mut tree = build_spqr_tree_filtered(graph, &is_self_loop);
    tree.canonicalize_root();
    tree.canonicalize_skeleton_node_order();
    tree.canonicalize_skeleton_edge_orientation();
    tree.move_root_to_zero();
    SpqrResult { tree, self_loops }
}

pub(crate) fn build_spqr_releasing<const RELEASE_INPUT_EDGES: bool>(
    graph: &mut Graph,
    track_edge_mapping: bool,
) -> SpqrResult {
    let m = graph.num_edges();
    let mut self_loops = Vec::new();
    let mut is_self_loop = vec![false; m];
    for i in 0..m {
        let e = graph.edge(EdgeId(i as u64));
        if e.src == e.dst {
            is_self_loop[i] = true;
            self_loops.push(EdgeId(i as u64));
        }
    }

    // The stats code reads the input endpoints again later
    let mut view = GraphMut::<RELEASE_INPUT_EDGES>(graph);
    let mut tree = build_spqr_tree_filtered_view::<_, GeneralTreeAssembly<RELEASE_INPUT_EDGES>>(
        &mut view,
        SelfLoopFlags::from_slice(&is_self_loop),
        None,
        MultiEdgeMode::General,
        track_edge_mapping,
    );
    // empty, parallel and simple cycle cases skip the DFS release
    view.release_adjacency();
    tree.canonicalize_root();
    tree.canonicalize_skeleton_node_order();
    tree.canonicalize_skeleton_edge_orientation();
    tree.move_root_to_zero();
    SpqrResult { tree, self_loops }
}

pub(crate) fn build_spqr_payload_releasing(graph: &mut Graph) -> SpqrPayloadResult {
    let m = graph.num_edges();
    let mut is_self_loop = vec![false; m];
    for i in 0..m {
        let edge = graph.edge(EdgeId(i as u64));
        if edge.src == edge.dst {
            is_self_loop[i] = true;
        }
    }

    let tree = build_spqr_payload_tree_filtered_releasing_impl(
        graph,
        SelfLoopFlags::from_slice(&is_self_loop),
        None,
        if m >= PARALLEL_GRAPH_MIN_EDGES {
            MultiEdgeMode::Bounded
        } else {
            MultiEdgeMode::General
        },
    );
    SpqrPayloadResult { tree }
}

pub(crate) fn build_simple_spqr_payload_releasing(graph: &mut Graph) -> SpqrPayloadResult {
    let tree = build_spqr_payload_tree_filtered_releasing_impl(
        graph,
        SelfLoopFlags::none(),
        None,
        MultiEdgeMode::KnownSimple,
    );
    SpqrPayloadResult { tree }
}

pub(crate) fn build_spqr_raw(graph: &Graph) -> SpqrResult {
    let m = graph.num_edges();

    let mut self_loops: Vec<EdgeId> = Vec::new();
    let mut is_self_loop = vec![false; m];
    for i in 0..m {
        let e = graph.edge(EdgeId(i as u64));
        if e.src == e.dst {
            is_self_loop[i] = true;
            self_loops.push(EdgeId(i as u64));
        }
    }

    let tree = build_spqr_tree_filtered(graph, &is_self_loop);
    SpqrResult { tree, self_loops }
}

/// Builds the full core result from a graph only the caller uses, keeping edge ids and order.
/// The caller may skip the reverse edge lookup if it only reads skeletons.
pub(crate) fn build_spqr_raw_core_releasing(
    graph: &mut Graph,
    no_non_loop_parallel: bool,
    has_self_loop: bool,
    track_edge_mapping: bool,
) -> SpqrResult {
    let mut self_loops = Vec::new();
    let mut flags = Vec::new();
    if has_self_loop {
        flags.resize(graph.num_edges(), false);
        for (index, flag) in flags.iter_mut().enumerate() {
            let edge = graph.edge(EdgeId(index as u64));
            if edge.src == edge.dst {
                *flag = true;
                self_loops.push(EdgeId(index as u64));
            }
        }
    }
    let loop_flags = if has_self_loop {
        SelfLoopFlags::from_slice(&flags)
    } else { SelfLoopFlags::none() };
    let tree = build_spqr_tree_filtered_releasing_impl(
        graph, loop_flags, None,
        if no_non_loop_parallel { MultiEdgeMode::KnownSimple }
        else { MultiEdgeMode::General },
        track_edge_mapping,
    );
    SpqrResult { tree, self_loops }
}

pub(crate) fn build_spqr_raw_no_self_loops(graph: &Graph) -> SpqrResult {
    debug_assert!((0..graph.num_edges()).all(|i| {
        let e = graph.edge(EdgeId(i as u64));
        e.src != e.dst
    }));
    let tree =
        build_spqr_tree_filtered_impl(graph, SelfLoopFlags::none(), None, MultiEdgeMode::General);
    SpqrResult {
        tree,
        self_loops: Vec::new(),
    }
}

pub(crate) fn build_spqr_raw_no_multi_edges(graph: &Graph) -> SpqrResult {
    let m = graph.num_edges();
    let mut self_loops: Vec<EdgeId> = Vec::new();
    let mut is_self_loop = vec![false; m];
    for i in 0..m {
        let e = graph.edge(EdgeId(i as u64));
        if e.src == e.dst {
            is_self_loop[i] = true;
            self_loops.push(EdgeId(i as u64));
        }
    }

    let tree = build_spqr_tree_filtered_impl(
        graph,
        SelfLoopFlags::from_slice(&is_self_loop),
        None,
        MultiEdgeMode::KnownSimple,
    );
    SpqrResult { tree, self_loops }
}

pub(crate) fn build_spqr_raw_timed(graph: &Graph) -> (SpqrResult, SpqrRawBuildTimings) {
    let m = graph.num_edges();
    let mut timings = SpqrRawBuildTimings::default();

    let t0 = Instant::now();
    let mut self_loops: Vec<EdgeId> = Vec::new();
    let mut is_self_loop = vec![false; m];
    for i in 0..m {
        let e = graph.edge(EdgeId(i as u64));
        if e.src == e.dst {
            is_self_loop[i] = true;
            self_loops.push(EdgeId(i as u64));
        }
    }
    timings.t_self_loop_scan_us = t0.elapsed().as_micros() as u64;

    let t1 = Instant::now();
    let tree = build_spqr_tree_filtered_impl(
        graph,
        SelfLoopFlags::from_slice(&is_self_loop),
        Some(&mut timings),
        MultiEdgeMode::General,
    );
    timings.t_tree_total_us = t1.elapsed().as_micros() as u64;

    (SpqrResult { tree, self_loops }, timings)
}

pub(crate) fn build_spqr_raw_no_self_loops_timed(
    graph: &Graph,
) -> (SpqrResult, SpqrRawBuildTimings) {
    debug_assert!((0..graph.num_edges()).all(|i| {
        let e = graph.edge(EdgeId(i as u64));
        e.src != e.dst
    }));
    let mut timings = SpqrRawBuildTimings::default();
    let t1 = Instant::now();
    let tree = build_spqr_tree_filtered_impl(
        graph,
        SelfLoopFlags::none(),
        Some(&mut timings),
        MultiEdgeMode::General,
    );
    timings.t_tree_total_us = t1.elapsed().as_micros() as u64;

    (
        SpqrResult {
            tree,
            self_loops: Vec::new(),
        },
        timings,
    )
}

pub(crate) fn build_spqr_raw_no_multi_edges_timed(
    graph: &Graph,
) -> (SpqrResult, SpqrRawBuildTimings) {
    let m = graph.num_edges();
    let mut timings = SpqrRawBuildTimings::default();

    let t0 = Instant::now();
    let mut self_loops: Vec<EdgeId> = Vec::new();
    let mut is_self_loop = vec![false; m];
    for i in 0..m {
        let e = graph.edge(EdgeId(i as u64));
        if e.src == e.dst {
            is_self_loop[i] = true;
            self_loops.push(EdgeId(i as u64));
        }
    }
    timings.t_self_loop_scan_us = t0.elapsed().as_micros() as u64;

    let t1 = Instant::now();
    let tree = build_spqr_tree_filtered_impl(
        graph,
        SelfLoopFlags::from_slice(&is_self_loop),
        Some(&mut timings),
        MultiEdgeMode::KnownSimple,
    );
    timings.t_tree_total_us = t1.elapsed().as_micros() as u64;

    (SpqrResult { tree, self_loops }, timings)
}

/// Build an SPQR tree from a graph known to contain no self loops
///
/// we set panics in debug mode if a self loop is found.  For graphs that may contain self loops, use build_spqr instead.
pub fn build_spqr_tree(graph: &Graph) -> SpqrTree {
    let m = graph.num_edges();
    debug_assert!(
        (0..m).all(|i| {
            let e = graph.edge(EdgeId(i as u64));
            e.src != e.dst
        }),
        "Graph contains self-loops; use build_spqr() instead"
    );
    build_spqr_tree_filtered_impl(graph, SelfLoopFlags::none(), None, MultiEdgeMode::General)
}

fn build_spqr_tree_filtered(graph: &Graph, is_self_loop: &[bool]) -> SpqrTree {
    build_spqr_tree_filtered_impl(
        graph,
        SelfLoopFlags::from_slice(is_self_loop),
        None,
        MultiEdgeMode::General,
    )
}

fn build_spqr_tree_filtered_impl(
    graph: &Graph,
    self_loops: SelfLoopFlags<'_>,
    timings: Option<&mut SpqrRawBuildTimings>,
    multi_edges: MultiEdgeMode,
) -> SpqrTree {
    let mut view = GraphRef(graph);
    build_spqr_tree_filtered_view::<_, GeneralTreeAssembly>(
        &mut view,
        self_loops,
        timings,
        multi_edges,
        true,
    )
}

fn build_spqr_tree_filtered_releasing_impl(
    graph: &mut Graph,
    self_loops: SelfLoopFlags<'_>,
    timings: Option<&mut SpqrRawBuildTimings>,
    multi_edges: MultiEdgeMode,
    track_edge_mapping: bool,
) -> SpqrTree {
    let mut view = GraphMut::<true>(graph);
    build_spqr_tree_filtered_view::<_, GeneralTreeAssembly<true>>(
        &mut view,
        self_loops,
        timings,
        multi_edges,
        track_edge_mapping,
    )
}

fn build_spqr_payload_tree_filtered_releasing_impl(
    graph: &mut Graph,
    self_loops: SelfLoopFlags<'_>,
    timings: Option<&mut SpqrRawBuildTimings>,
    multi_edges: MultiEdgeMode,
) -> SpqrPayloadTree {
    let mut view = GraphMut::<true>(graph);
    build_spqr_tree_filtered_view::<_, PayloadTreeAssembly>(
        &mut view,
        self_loops,
        timings,
        multi_edges,
        false,
    )
}

fn build_spqr_tree_filtered_view<G: GraphAccess, A: TreeAssembly>(
    graph: &mut G,
    self_loops: SelfLoopFlags<'_>,
    timings: Option<&mut SpqrRawBuildTimings>,
    multi_edges: MultiEdgeMode,
    track_edge_mapping: bool,
) -> A::Tree {
    let compact_labels = graph.num_nodes() as u64 <= U40_MAX
        && (graph.num_edges() as u64) <= U40_MAX / 2
        && graph.num_edges() >= PARALLEL_GRAPH_MIN_EDGES;
    let compact_storage = compact_labels
        && (graph.num_edges() > u32::MAX as usize
            || triconn_packed_columns_save_enough(
                graph.num_nodes(),
                graph.num_edges(),
                graph.num_edges() as u64,
            ));
    if compact_storage {
        build_spqr_tree_filtered_view_impl::<G, A, StackEdges, PackedU40Column>(
            graph,
            self_loops,
            timings,
            multi_edges,
            track_edge_mapping,
        )
    } else if graph.num_edges() > u32::MAX as usize {
        build_spqr_tree_filtered_view_impl::<G, A, StackEdges, Vec<u64>>(
            graph,
            self_loops,
            timings,
            multi_edges,
            track_edge_mapping,
        )
    } else {
        build_spqr_tree_filtered_view_impl::<G, A, Vec<StackEdge>, Vec<u64>>(
            graph,
            self_loops,
            timings,
            multi_edges,
            track_edge_mapping,
        )
    }
}

#[inline(always)]
fn finish_spqr_tree<G: GraphAccess, A: TreeAssembly>(graph: &mut G, tree: SpqrTree) -> A::Tree {
    A::release_input_graph(graph);
    A::from_tree(tree)
}

fn build_spqr_tree_filtered_view_impl<
    G: GraphAccess,
    A: TreeAssembly,
    CE: ComponentEdges,
    L: U64Column,
>(
    graph: &mut G,
    self_loops: SelfLoopFlags<'_>,
    mut timings: Option<&mut SpqrRawBuildTimings>,
    multi_edges: MultiEdgeMode,
    track_edge_mapping: bool,
) -> A::Tree {
    macro_rules! add_timing {
        ($field:ident, $start:expr) => {
            if let Some(t) = timings.as_mut() {
                t.$field += $start.elapsed().as_micros() as u64;
            }
        };
    }

    let t_precheck = Instant::now();
    let n = graph.num_nodes();
    let m = graph.num_edges();
    let m_real = m - self_loops.count();

    let mapping_edges = if track_edge_mapping { m } else { 0 };
    if n == 0 || m_real == 0 {
        add_timing!(t_precheck_us, t_precheck);
        return finish_spqr_tree::<G, A>(graph, SpqrTree::empty(mapping_edges));
    }
    if n == 1 {
        add_timing!(t_precheck_us, t_precheck);
        return finish_spqr_tree::<G, A>(graph, SpqrTree::empty(mapping_edges));
    }
    if m_real == 1 {
        let mut eid_real = 0;
        for i in 0..m {
            if !self_loops.is_loop(i) {
                eid_real = i;
                break;
            }
        }
        let e = graph.edge(EdgeId(eid_real as u64));
        let edges = vec![SkeletonEdge {
            src: NodeId(0),
            dst: NodeId(1),
            real_edge: EdgeId(eid_real as u64),
            virtual_id: INVALID,
            twin_tree_node: TreeNodeId::INVALID,
            twin_edge_idx: INVALID,
        }];
        add_timing!(t_precheck_us, t_precheck);
        return finish_spqr_tree::<G, A>(
            graph,
            SpqrTree::single_node(
                m,
                SpqrNodeType::P,
                2,
                edges,
                vec![e.src, e.dst],
                track_edge_mapping,
            ),
        );
    }

    // Count distinct non self loop endpoints
    let mut has_non_loop_node = [false, false];
    let mut all_between_01 = true;
    for i in 0..m {
        if self_loops.is_loop(i) {
            continue;
        }
        let e = graph.edge(EdgeId(i as u64));
        let (a, b) = (e.src.0.min(e.dst.0), e.src.0.max(e.dst.0));
        if a == 0 && b == 1 {
            has_non_loop_node[0] = true;
            has_non_loop_node[1] = true;
        } else {
            all_between_01 = false;
            break;
        }
    }
    if n == 2 || (all_between_01 && has_non_loop_node[0]) {
        add_timing!(t_precheck_us, t_precheck);
        let tree = build_parallel_case(graph.as_graph(), self_loops, track_edge_mapping);
        return finish_spqr_tree::<G, A>(graph, tree);
    }

    if let Some(tree) = try_build_simple_cycle(graph.as_graph(), self_loops, track_edge_mapping) {
        add_timing!(t_precheck_us, t_precheck);
        return finish_spqr_tree::<G, A>(graph, tree);
    }
    add_timing!(t_precheck_us, t_precheck);

    let mut next_virtual = m as u64;
    let multi_comps: Vec<SplitComponent<CE>>;
    let mut owned_wg: Option<Graph> = None;
    let mut weid_to_label = L::with_capacity(0);
    // work graph labels stay a bitmap until the relabel step
    let mut deferred_labels: Option<DeferredWorkLabels> = None;
    let relabel_edges;

    if multi_edges == MultiEdgeMode::KnownSimple && m_real == m {
        multi_comps = Vec::new();
        relabel_edges = false;
    } else {
        let t_split = Instant::now();
        let split = match multi_edges {
            MultiEdgeMode::KnownSimple => MultiEdgeSplit::Simple,
            MultiEdgeMode::Bounded => split_multi_edges_bounded::<CE>(
                graph.as_graph(),
                &mut next_virtual,
            )
            .unwrap_or_else(|| {
                let (components, synthetic, consumed) =
                    split_multi_edges::<CE>(graph.as_graph(), &mut next_virtual, self_loops);
                MultiEdgeSplit::Split(components, synthetic, consumed)
            }),
            MultiEdgeMode::General => {
                let (components, synthetic, consumed) =
                    split_multi_edges::<CE>(graph.as_graph(), &mut next_virtual, self_loops);
                MultiEdgeSplit::Split(components, synthetic, consumed)
            }
        };
        add_timing!(t_split_multi_edges_us, t_split);

        let split = match split {
            MultiEdgeSplit::Simple if m_real == m => None,
            MultiEdgeSplit::Simple => Some((Vec::new(), Vec::new(), vec![false; m])),
            MultiEdgeSplit::Split(components, synthetic, consumed) => {
                Some((components, synthetic, consumed))
            }
        };
        if split.is_none() {
            multi_comps = Vec::new();
            relabel_edges = false;
        } else {
            let (split_multi_comps, synthetic, consumed) = split.unwrap();
            multi_comps = split_multi_comps;
            if let Some(t) = timings.as_mut() {
                t.c_multi_components = multi_comps.len() as u64;
            }
            if m_real == m && multi_comps.is_empty() {
                relabel_edges = false;
            } else {
                let t_work_graph = Instant::now();
                if let Some(labels) = graph.compact_work_graph::<L>(
                    &consumed,
                    self_loops,
                    &synthetic,
                    deferred_work_labels_admitted(),
                ) {
                    match labels {
                        WorkGraphLabels::Eager(labels) => weid_to_label = labels,
                        WorkGraphLabels::Deferred(labels) => {
                            note_triconn_layout(|used| used.deferred_labels += 1);
                            deferred_labels = Some(labels);
                        }
                    }
                } else {
                    // splitting is done reading the input adjacency. From here the DFS reads the work graph
                    graph.release_adjacency();
                    let real_count = (0..m)
                        .filter(|&i| !consumed[i] && !self_loops.is_loop(i))
                        .count();
                    let total = real_count + synthetic.len();
                    let mut work = Graph::with_capacity(n, total);
                    work.add_nodes(n);
                    weid_to_label = L::with_capacity(total);
                    for i in 0..m {
                        if !consumed[i] && !self_loops.is_loop(i) {
                            let e = graph.edge(EdgeId(i as u64));
                            work.add_edge(e.src, e.dst);
                            weid_to_label.push_value(i as u64);
                        }
                    }
                    for &(a, b, vid) in &synthetic {
                        work.add_edge(NodeId(a), NodeId(b));
                        weid_to_label.push_value(vid);
                    }
                    owned_wg = Some(work);
                }
                add_timing!(t_work_graph_us, t_work_graph);
                relabel_edges = true;
            }
        }
    }

    let (wg_m, ref_weid) = {
        let wg = owned_wg.as_ref().unwrap_or(graph.as_graph());
        let wg_m = wg.num_edges();
        let mut found = EdgeId::INVALID;
        for i in 0..wg_m {
            let e = wg.edge(EdgeId(i as u64));
            if e.src != e.dst {
                found = EdgeId(i as u64);
                break;
            }
        }
        (wg_m, found)
    };
    let used_triconn = n >= 3 && wg_m >= 3 && ref_weid.is_valid();

    if owned_wg.is_some() {
        graph.release_adjacency();
        A::release_input_edges(graph);
    }

    let empty_consumed: Vec<bool> = Vec::new();
    let t_triconn = Instant::now();
    let mut wcomps = if used_triconn {
        if let Some(work) = owned_wg.as_mut() {
            let mut work_view = GraphMut::<true>(work);
            triconn_decompose_view::<CE, _>(
                &mut work_view,
                ref_weid,
                &mut next_virtual,
                &empty_consumed,
            )
        } else {
            triconn_decompose_view::<CE, _>(graph, ref_weid, &mut next_virtual, &empty_consumed)
        }
    } else {
        let wg = owned_wg.as_ref().unwrap_or(graph.as_graph());
        let edges: Vec<StackEdge> = (0..wg_m)
            .map(|i| {
                let e = wg.edge(EdgeId(i as u64));
                StackEdge {
                    src: e.src.0,
                    dst: e.dst.0,
                    eid: i as u64,
                }
            })
            .collect();
        if edges.is_empty() {
            Vec::new()
        } else {
            let (pa, pb) = (edges[0].src, edges[0].dst);
            vec![SplitComponent::new(edges, pa, pb)]
        }
    };
    drop(owned_wg);
    if let Some(t) = timings.as_mut() {
        t.c_triconn_components = wcomps.len() as u64;
        t.c_precombine_components = t.c_multi_components.saturating_add(wcomps.len() as u64);
    }
    add_timing!(t_triconn_us, t_triconn);
    // relabeling reads no graph column, so free the edges first to lower peak memory
    A::release_input_edges(graph);

    let t_relabel = Instant::now();
    if let Some(labels) = deferred_labels.take() {
        debug_assert!(relabel_edges);
        weid_to_label = labels.materialize::<L>();
    }
    if relabel_edges {
        for comp in &mut wcomps {
            comp.edges.map_in_place(|mut se| {
                let i = se.eid as usize;
                if i < weid_to_label.len() {
                    se.eid = weid_to_label.value(i);
                }
                se
            });
        }
    }
    drop(weid_to_label);
    add_timing!(t_relabel_us, t_relabel);

    let t_combine = Instant::now();
    let mut all = combine_components(multi_comps, wcomps, &mut next_virtual);
    if let Some(t) = timings.as_mut() {
        t.c_combined_components = all.len() as u64;
    }
    add_timing!(t_combine_us, t_combine);

    let t_merge = Instant::now();
    let component_types = merge_same_type_components(&mut all, n, m);
    if let Some(t) = timings.as_mut() {
        t.c_merged_components = all.len() as u64;
        t.c_virtual_id_span = next_virtual.saturating_sub(m as u64);
        let mut real_edges = 0u64;
        let mut virtual_incidences = 0u64;
        for comp in &all {
            comp.edges.for_each(|e| {
                if (e.eid as usize) < m {
                    real_edges = real_edges.saturating_add(1);
                } else {
                    virtual_incidences = virtual_incidences.saturating_add(1);
                }
            });
        }
        t.c_merged_real_edges = real_edges;
        t.c_merged_virtual_incidences = virtual_incidences;
    }
    add_timing!(t_merge_us, t_merge);

    let t_assemble = Instant::now();
    let tree = A::assemble(n, m, all, component_types, next_virtual, track_edge_mapping);
    if let Some(t) = timings.as_mut() {
        let (nodes, edges, skeleton_edges, virtual_edges) = A::counts(&tree);
        t.c_tree_nodes = nodes as u64;
        t.c_tree_edges = edges as u64;
        t.c_tree_skeleton_edges = skeleton_edges as u64;
        t.c_tree_virtual_incidences = virtual_edges as u64;
    }
    add_timing!(t_assemble_us, t_assemble);
    tree
}

fn build_parallel_case(
    graph: &Graph,
    self_loops: SelfLoopFlags<'_>,
    track_edge_mapping: bool,
) -> SpqrTree {
    let m = graph.num_edges();
    let mut edges = Vec::new();
    let mut edge_to_tree_node = if track_edge_mapping {
        vec![TreeNodeId::INVALID; m]
    } else {
        Vec::new()
    };
    let mut min_real: u64 = u64::MAX;

    for i in 0..m {
        if self_loops.is_loop(i) {
            continue;
        }
        let e = graph.edge(EdgeId(i as u64));
        edges.push(SkeletonEdge {
            src: if e.src == NodeId(0) {
                NodeId(0)
            } else {
                NodeId(1)
            },
            dst: if e.src == NodeId(0) {
                NodeId(1)
            } else {
                NodeId(0)
            },
            real_edge: EdgeId(i as u64),
            virtual_id: INVALID,
            twin_tree_node: TreeNodeId::INVALID,
            twin_edge_idx: INVALID,
        });
        if track_edge_mapping {
            edge_to_tree_node[i] = TreeNodeId(0);
        }
        if (i as u64) < min_real {
            min_real = i as u64;
        }
    }

    SpqrTree {
        root: TreeNodeId(0),
        node_types: vec![SpqrNodeType::P],
        node_parents: vec![TreeNodeId::INVALID],
        children_offsets: vec![0, 0],
        children: Vec::new(),
        skeleton_offsets: vec![0, edges.len() as u64],
        skeleton_edges: edges,
        node_mapping_offsets: vec![0, 2],
        node_mapping: vec![NodeId(0), NodeId(1)],
        skeleton_num_nodes: vec![2],
        edge_to_tree_node,
        min_real_per_node: vec![min_real],
    }
}

pub static FAST_CYCLE_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FAST_CYCLE_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn try_build_simple_cycle(
    graph: &Graph,
    self_loops: SelfLoopFlags<'_>,
    track_edge_mapping: bool,
) -> Option<SpqrTree> {
    FAST_CYCLE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let n = graph.num_nodes();
    let m = graph.num_edges();

    if n < 3 || m != n {
        return None;
    }
    // No self-loops allowed on the simple-cycle path.
    if self_loops.any() {
        return None;
    }
    // Every vertex has degree exactly 2.
    for v in 0..n {
        if graph.degree(NodeId(v as u64)) != 2 {
            return None;
        }
    }

    // walk the cycle starting at vertex 0
    let mut order: Vec<u64> = Vec::with_capacity(n);
    let mut edge_order: Vec<u64> = Vec::with_capacity(n);
    let mut visited = vec![false; n];

    let mut current: u64 = 0;
    let mut prev_edge: u64 = u64::MAX;
    visited[0] = true;
    order.push(0);

    for step in 0..n {
        // Pick the incident edge that isn'tprev_edge
        let mut next_node: u64 = u64::MAX;
        let mut next_edge: u64 = u64::MAX;
        for (nb, eid) in graph.neighbors(NodeId(current)) {
            if eid.0 != prev_edge {
                next_node = nb.0;
                next_edge = eid.0;
                break;
            }
        }
        if next_edge == u64::MAX {
            return None;
        }
        edge_order.push(next_edge);

        if step == n - 1 {
            if next_node != 0 {
                return None;
            }
            break;
        }
        if (next_node as usize) >= n || visited[next_node as usize] {
            return None;
        }
        visited[next_node as usize] = true;
        order.push(next_node);
        prev_edge = next_edge;
        current = next_node;
    }

    debug_assert_eq!(order.len(), n);
    debug_assert_eq!(edge_order.len(), n);

    let mut edges: Vec<SkeletonEdge> = Vec::with_capacity(n);
    for i in 0..n {
        edges.push(SkeletonEdge {
            src: NodeId(i as u64),
            dst: NodeId(((i + 1) % n) as u64),
            real_edge: EdgeId(edge_order[i]),
            virtual_id: INVALID,
            twin_tree_node: TreeNodeId::INVALID,
            twin_edge_idx: INVALID,
        });
    }
    let node_mapping: Vec<NodeId> = order.into_iter().map(NodeId).collect();

    FAST_CYCLE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(SpqrTree::single_node(
        m,
        SpqrNodeType::S,
        n as u64,
        edges,
        node_mapping,
        track_edge_mapping,
    ))
}

trait ParallelPairEdge: Copy + Ord + Eq + Send {
    fn from_edge(a: u64, b: u64, eid: u64) -> Self;
    fn endpoints(self) -> (u64, u64);
    fn eid(self) -> u64;
    fn same_pair(self, other: Self) -> bool;
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ParallelPairRun<R: ParallelPairEdge> {
    first: R,
    chunk: usize,
    start: usize,
    end: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct FullPairEdge {
    key: (u64, u64),
    eid: u64,
}

impl ParallelPairEdge for FullPairEdge {
    #[inline]
    fn from_edge(a: u64, b: u64, eid: u64) -> Self {
        Self {
            key: (a.min(b), a.max(b)),
            eid,
        }
    }

    #[inline]
    fn endpoints(self) -> (u64, u64) {
        self.key
    }

    #[inline]
    fn eid(self) -> u64 {
        self.eid
    }

    #[inline]
    fn same_pair(self, other: Self) -> bool {
        self.key == other.key
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CompactPairEdge {
    key: u64,
    eid: u64,
}

impl ParallelPairEdge for CompactPairEdge {
    #[inline]
    fn from_edge(a: u64, b: u64, eid: u64) -> Self {
        let lo = a.min(b);
        let hi = a.max(b);
        debug_assert!(hi <= u32::MAX as u64);
        Self {
            key: (lo << 32) | hi,
            eid,
        }
    }

    #[inline]
    fn endpoints(self) -> (u64, u64) {
        (self.key >> 32, self.key & u32::MAX as u64)
    }

    #[inline]
    fn eid(self) -> u64 {
        self.eid
    }

    #[inline]
    fn same_pair(self, other: Self) -> bool {
        self.key == other.key
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PackedU40PairEdge(u128);

const _: () = assert!(std::mem::size_of::<PackedU40PairEdge>() == 16);

impl ParallelPairEdge for PackedU40PairEdge {
    #[inline]
    fn from_edge(a: u64, b: u64, eid: u64) -> Self {
        let lo = a.min(b);
        let hi = a.max(b);
        debug_assert!(lo < U40_MAX && hi < U40_MAX && eid < U40_MAX);
        Self(((lo as u128) << 80) | ((hi as u128) << 40) | eid as u128)
    }

    #[inline]
    fn endpoints(self) -> (u64, u64) {
        (
            (self.0 >> 80) as u64,
            ((self.0 >> 40) & U40_MAX as u128) as u64,
        )
    }

    #[inline]
    fn eid(self) -> u64 {
        (self.0 & U40_MAX as u128) as u64
    }

    #[inline]
    fn same_pair(self, other: Self) -> bool {
        self.0 >> 40 == other.0 >> 40
    }
}

#[allow(clippy::type_complexity)]
fn split_multi_edges_with_record<R: ParallelPairEdge, CE: ComponentEdges>(
    graph: &Graph,
    next_virtual: &mut u64,
    self_loops: SelfLoopFlags<'_>,
) -> (Vec<SplitComponent<CE>>, Vec<(u64, u64, u64)>, Vec<bool>) {
    let threads = spqr_thread_count().min(graph.num_edges().max(1));
    split_multi_edges_with_record_threads::<R, CE>(graph, next_virtual, self_loops, threads)
}

#[allow(clippy::type_complexity)]
fn split_multi_edges_with_record_threads<R: ParallelPairEdge, CE: ComponentEdges>(
    graph: &Graph,
    next_virtual: &mut u64,
    self_loops: SelfLoopFlags<'_>,
    threads: usize,
) -> (Vec<SplitComponent<CE>>, Vec<(u64, u64, u64)>, Vec<bool>) {
    fn emit_parallel_group<CE: ComponentEdges>(
        a: u64,
        b: u64,
        eids: impl IntoIterator<Item = u64>,
        edge_count: usize,
        graph: &Graph,
        next_virtual: &mut u64,
        p_comps: &mut Vec<SplitComponent<CE>>,
        consumed: &mut [bool],
        synthetic: &mut Vec<(u64, u64, u64)>,
    ) {
        if edge_count < 2 {
            return;
        }
        let vid = next_virtual_id(next_virtual);
        let mut edges = CE::with_capacity(
            edge_count
                .checked_add(1)
                .expect("parallel edge group is too large"),
        );
        for eid in eids {
            let e = graph.edge(EdgeId(eid));
            edges.push(StackEdge {
                src: e.src.0,
                dst: e.dst.0,
                eid,
            });
            consumed[eid as usize] = true;
        }
        edges.push(StackEdge {
            src: a,
            dst: b,
            eid: vid,
        });
        p_comps.push(SplitComponent {
            edges,
            pole_a: a,
            pole_b: b,
        });
        synthetic.push((a, b, vid));
    }

    let m = graph.num_edges();
    let mut pairs: Vec<R> = Vec::with_capacity(m);
    for i in 0..m {
        if self_loops.is_loop(i) {
            continue;
        }
        let e = graph.edge(EdgeId(i as u64));
        pairs.push(R::from_edge(e.src.0, e.dst.0, i as u64));
    }
    let mut p_comps = Vec::new();
    let mut consumed = vec![false; m];
    let mut synthetic = Vec::new();

    const MIN_PAR_SORT_EDGES: usize = 1_000_000;
    let threads = threads.min(pairs.len().max(1));
    if threads > 1 && pairs.len() >= MIN_PAR_SORT_EDGES {
        let chunk = pairs.len().div_ceil(threads);
        thread::scope(|scope| {
            for chunk_pairs in pairs.chunks_mut(chunk) {
                scope.spawn(move || {
                    chunk_pairs.sort_unstable();
                });
            }
        });

        let mut ranges = Vec::new();
        let mut start = 0usize;
        while start < pairs.len() {
            let end = (start + chunk).min(pairs.len());
            ranges.push((start, end));
            start = end;
        }

        let run_end = |start: usize, end: usize| {
            let pair = pairs[start];
            let mut next = start + 1;
            while next < end && pair.same_pair(pairs[next]) {
                next += 1;
            }
            next
        };

        let mut heap = std::collections::BinaryHeap::new();
        for (chunk_id, &(start, end)) in ranges.iter().enumerate() {
            if start < end {
                heap.push(std::cmp::Reverse(ParallelPairRun {
                    first: pairs[start],
                    chunk: chunk_id,
                    start,
                    end: run_end(start, end),
                }));
            }
        }

        let mut runs = Vec::with_capacity(ranges.len());
        while let Some(std::cmp::Reverse(first)) = heap.peek().copied() {
            runs.clear();
            while let Some(std::cmp::Reverse(run)) = heap.peek().copied() {
                if !first.first.same_pair(run.first) {
                    break;
                }
                runs.push(heap.pop().expect("parallel run heap is empty").0);
            }

            let edge_count = runs
                .iter()
                .try_fold(0usize, |count, run| count.checked_add(run.end - run.start))
                .expect("parallel edge group is too large");
            if edge_count >= 2 {
                let (a, b) = first.first.endpoints();
                emit_parallel_group(
                    a,
                    b,
                    runs.iter()
                        .flat_map(|run| pairs[run.start..run.end].iter().map(|edge| edge.eid())),
                    edge_count,
                    graph,
                    next_virtual,
                    &mut p_comps,
                    &mut consumed,
                    &mut synthetic,
                );
            }

            for run in runs.drain(..) {
                let (_, chunk_end) = ranges[run.chunk];
                if run.end < chunk_end {
                    heap.push(std::cmp::Reverse(ParallelPairRun {
                        first: pairs[run.end],
                        chunk: run.chunk,
                        start: run.end,
                        end: run_end(run.end, chunk_end),
                    }));
                }
            }
        }
    } else {
        pairs.sort_unstable();
        let mut i = 0usize;
        while i < pairs.len() {
            let pair = pairs[i];
            let start = i;
            i += 1;
            while i < pairs.len() && pair.same_pair(pairs[i]) {
                i += 1;
            }
            if i - start >= 2 {
                let (a, b) = pair.endpoints();
                emit_parallel_group(
                    a,
                    b,
                    pairs[start..i].iter().map(|edge| edge.eid()),
                    i - start,
                    graph,
                    next_virtual,
                    &mut p_comps,
                    &mut consumed,
                    &mut synthetic,
                );
            }
        }
    }

    (p_comps, synthetic, consumed)
}

fn split_multi_edges<CE: ComponentEdges>(
    graph: &Graph,
    next_virtual: &mut u64,
    self_loops: SelfLoopFlags<'_>,
) -> (Vec<SplitComponent<CE>>, Vec<(u64, u64, u64)>, Vec<bool>) {
    if graph.num_nodes() <= u32::MAX as usize {
        split_multi_edges_with_record::<CompactPairEdge, CE>(graph, next_virtual, self_loops)
    } else if graph.num_nodes() as u64 <= U40_MAX && graph.num_edges() as u64 <= U40_MAX {
        split_multi_edges_with_record::<PackedU40PairEdge, CE>(graph, next_virtual, self_loops)
    } else {
        split_multi_edges_with_record::<FullPairEdge, CE>(graph, next_virtual, self_loops)
    }
}

enum MultiEdgeSplit<CE: ComponentEdges> {
    Simple,
    Split(Vec<SplitComponent<CE>>, Vec<(u64, u64, u64)>, Vec<bool>),
}

const BOUNDED_MULTI_EDGES_PER_NODE: usize = 4096;

fn bounded_forward_edges(graph: &Graph, node: usize, edges: &mut Vec<(u64, u64)>) -> bool {
    edges.clear();
    for (neighbor, edge) in graph.neighbors(NodeId(node as u64)) {
        if neighbor.0 <= node as u64 {
            continue;
        }
        if edges.len() == BOUNDED_MULTI_EDGES_PER_NODE {
            return false;
        }
        edges.push((neighbor.0, edge.0));
    }
    edges.sort_unstable();
    true
}

fn split_multi_edges_bounded<CE: ComponentEdges>(
    graph: &Graph,
    next_virtual: &mut u64,
) -> Option<MultiEdgeSplit<CE>> {
    let nodes = graph.num_nodes();
    let workers = spqr_thread_count().min(nodes.max(1));
    let base = nodes / workers;
    let extra = nodes % workers;
    let complete = AtomicBool::new(true);
    let mut group_counts = vec![0usize; workers];

    thread::scope(|scope| {
        for (worker, count) in group_counts.iter_mut().enumerate() {
            let complete = &complete;
            scope.spawn(move || {
                let begin = base * worker + worker.min(extra);
                let end = begin + base + usize::from(worker < extra);
                let mut edges = Vec::with_capacity(BOUNDED_MULTI_EDGES_PER_NODE);
                for node in begin..end {
                    if !complete.load(Ordering::Relaxed) {
                        return;
                    }
                    if !bounded_forward_edges(graph, node, &mut edges) {
                        complete.store(false, Ordering::Relaxed);
                        return;
                    }
                    let mut first = 0;
                    while first < edges.len() {
                        let mut last = first + 1;
                        while last < edges.len() && edges[last].0 == edges[first].0 {
                            last += 1;
                        }
                        if last - first > 1 {
                            *count = count.checked_add(1).expect("too many parallel edge groups");
                        }
                        first = last;
                    }
                }
            });
        }
    });
    if !complete.load(Ordering::Relaxed) {
        return None;
    }

    let mut group_total = 0usize;
    let mut first_virtual = Vec::with_capacity(workers);
    for count in &group_counts {
        first_virtual.push(
            (*next_virtual)
                .checked_add(group_total as u64)
                .expect("wide SPQR virtual edge id overflow"),
        );
        group_total = group_total
            .checked_add(*count)
            .expect("too many parallel edge groups");
    }
    if group_total == 0 {
        return Some(MultiEdgeSplit::Simple);
    }
    *next_virtual = (*next_virtual)
        .checked_add(group_total as u64)
        .expect("wide SPQR virtual edge id overflow");

    let mut output: Vec<Option<(Vec<SplitComponent<CE>>, Vec<(u64, u64, u64)>)>> =
        (0..workers).map(|_| None).collect();
    thread::scope(|scope| {
        for (worker, slot) in output.iter_mut().enumerate() {
            let mut virtual_id = first_virtual[worker];
            let expected = group_counts[worker];
            scope.spawn(move || {
                let begin = base * worker + worker.min(extra);
                let end = begin + base + usize::from(worker < extra);
                let mut components = Vec::with_capacity(expected);
                let mut synthetic = Vec::with_capacity(expected);
                let mut edges = Vec::with_capacity(BOUNDED_MULTI_EDGES_PER_NODE);
                for node in begin..end {
                    assert!(bounded_forward_edges(graph, node, &mut edges));
                    let mut first = 0;
                    while first < edges.len() {
                        let mut last = first + 1;
                        while last < edges.len() && edges[last].0 == edges[first].0 {
                            last += 1;
                        }
                        if last - first > 1 {
                            let target = edges[first].0;
                            let mut component_edges = CE::with_capacity(last - first + 1);
                            for &(_, edge_id) in &edges[first..last] {
                                let edge = graph.edge(EdgeId(edge_id));
                                component_edges.push(StackEdge {
                                    src: edge.src.0,
                                    dst: edge.dst.0,
                                    eid: edge_id,
                                });
                            }
                            component_edges.push(StackEdge {
                                src: node as u64,
                                dst: target,
                                eid: virtual_id,
                            });
                            components.push(SplitComponent {
                                edges: component_edges,
                                pole_a: node as u64,
                                pole_b: target,
                            });
                            synthetic.push((node as u64, target, virtual_id));
                            virtual_id += 1;
                        }
                        first = last;
                    }
                }
                debug_assert_eq!(components.len(), expected);
                *slot = Some((components, synthetic));
            });
        }
    });

    let mut components = Vec::with_capacity(group_total);
    let mut synthetic = Vec::with_capacity(group_total);
    for item in output {
        let (mut local_components, mut local_synthetic) = item.unwrap();
        components.append(&mut local_components);
        synthetic.append(&mut local_synthetic);
    }
    let mut consumed = vec![false; graph.num_edges()];
    for component in &components {
        component.edges.for_each_indexed(|_, edge| {
            if edge.eid < graph.num_edges() as u64 {
                consumed[edge.eid as usize] = true;
            }
        });
    }
    Some(MultiEdgeSplit::Split(components, synthetic, consumed))
}

trait VirtualValueColumn: Sized {
    fn virtual_with_capacity(capacity: usize) -> Self;
    fn virtual_value(&self, index: usize) -> u64;
    fn push_virtual_value(&mut self, value: u64);
    fn set_virtual_value(&mut self, index: usize, value: u64);
}

impl VirtualValueColumn for Vec<u32> {
    fn virtual_with_capacity(capacity: usize) -> Self {
        Vec::with_capacity(capacity)
    }

    #[inline(always)]
    fn virtual_value(&self, index: usize) -> u64 {
        if self[index] == u32::MAX {
            INVALID
        } else {
            self[index] as u64
        }
    }

    #[inline(always)]
    fn push_virtual_value(&mut self, value: u64) {
        self.push(if value == INVALID {
            u32::MAX
        } else {
            u32::try_from(value).expect("node id does not fit in compact column")
        });
    }

    #[inline(always)]
    fn set_virtual_value(&mut self, index: usize, value: u64) {
        self[index] = if value == INVALID {
            u32::MAX
        } else {
            u32::try_from(value).expect("node id does not fit in compact column")
        };
    }
}

impl VirtualValueColumn for Vec<u64> {
    fn virtual_with_capacity(capacity: usize) -> Self {
        Vec::with_capacity(capacity)
    }

    #[inline(always)]
    fn virtual_value(&self, index: usize) -> u64 {
        self[index]
    }

    #[inline(always)]
    fn push_virtual_value(&mut self, value: u64) {
        self.push(value);
    }

    #[inline(always)]
    fn set_virtual_value(&mut self, index: usize, value: u64) {
        self[index] = value;
    }
}

impl VirtualValueColumn for PackedU40Column {
    fn virtual_with_capacity(capacity: usize) -> Self {
        U64Column::with_capacity(capacity)
    }

    #[inline(always)]
    fn virtual_value(&self, index: usize) -> u64 {
        U64Column::value(self, index)
    }

    #[inline(always)]
    fn push_virtual_value(&mut self, value: u64) {
        U64Column::push_value(self, value);
    }

    #[inline(always)]
    fn set_virtual_value(&mut self, index: usize, value: u64) {
        U64Column::set_value(self, index, value);
    }
}

fn radix_pass_u64_pairs<C: U64Column>(
    from_keys: &C,
    from_values: &C,
    to_keys: &mut C,
    to_values: &mut C,
    shift: u32,
) {
    const RADIX: usize = 1 << 16;
    let mut counts = [0usize; RADIX];
    for index in 0..from_keys.len() {
        let key = from_keys.value(index);
        counts[((key >> shift) as usize) & (RADIX - 1)] += 1;
    }
    let mut next = 0usize;
    for count in &mut counts {
        let end = next + *count;
        *count = next;
        next = end;
    }
    for index in 0..from_keys.len() {
        let bucket = ((from_keys.value(index) >> shift) as usize) & (RADIX - 1);
        let output = counts[bucket];
        counts[bucket] += 1;
        to_keys.set_value(output, from_keys.value(index));
        to_values.set_value(output, from_values.value(index));
    }
}

fn radix_sort_u64_pairs<C: U64Column>(
    keys: &mut C,
    values: &mut C,
    tmp_keys: &mut C,
    tmp_values: &mut C,
) {
    for pass in 0..C::RADIX_PASSES {
        let shift = (pass * 16) as u32;
        if pass % 2 == 0 {
            radix_pass_u64_pairs(keys, values, tmp_keys, tmp_values, shift);
        } else {
            radix_pass_u64_pairs(tmp_keys, tmp_values, keys, values, shift);
        }
    }
    if C::RADIX_PASSES % 2 != 0 {
        std::mem::swap(keys, tmp_keys);
        std::mem::swap(values, tmp_values);
    }
}

/// Turns the 1 based permutation `values[i] = p(i)` into its 0 based inverse, in place.
/// Signed columns mark done entries by negation. Unsigned ones use a bitmap.
fn invert_permutation<C: I64Column>(values: &mut C) {
    if !C::SIGNED {
        invert_permutation_unsigned(values);
        return;
    }
    for start in 0..values.len() {
        if values.value(start) < 0 {
            continue;
        }
        let mut current = start;
        let mut next = values.value(current) as usize - 1;
        while next != start {
            let next_next = values.value(next) as usize - 1;
            values.set_value(next, -(current as i64) - 1);
            current = next;
            next = next_next;
        }
        values.set_value(start, -(current as i64) - 1);
    }
    for index in 0..values.len() {
        values.set_value(index, -values.value(index) - 1);
    }
}

/// Same as `invert_permutation` without negative marks, and each cycle is walked once.
fn invert_permutation_unsigned<C: I64Column>(values: &mut C) {
    let len = values.len();
    let mut done = vec![0u64; len.div_ceil(64)];
    for start in 0..len {
        if done[start >> 6] >> (start & 63) & 1 != 0 {
            continue;
        }
        let mut current = start;
        let mut next = values.value(current) as usize - 1;
        while next != start {
            let next_next = values.value(next) as usize - 1;
            values.set_value(next, current as i64);
            done[next >> 6] |= 1u64 << (next & 63);
            current = next;
            next = next_next;
        }
        values.set_value(start, current as i64);
        done[start >> 6] |= 1u64 << (start & 63);
    }
}

/// Orders edges by (source, phi, edge id), where phi is the path search sort key.
/// Phi keys reach 3n+2, so they use column `K`, which may be wider than `O`.
fn order_edges_by_source_phi<O: U64Column, K: U64Column>(
    nodes: usize,
    edges: usize,
    offsets: &mut O,
    ordered: &mut O,
    edge_source: impl Fn(usize) -> Option<usize>,
    edge_phi: impl Fn(usize) -> u64,
) -> usize {
    for edge in 0..edges {
        if let Some(source) = edge_source(edge) {
            offsets.set_value(source + 1, offsets.value(source + 1) + 1);
        }
    }
    for source in 0..nodes {
        offsets.set_value(source + 1, offsets.value(source + 1) + offsets.value(source));
    }
    let total = offsets.value(nodes) as usize;
    ordered.resize_values(total, 0);

    // filling backward keeps edge ids increasing per source, so sorting (phi, id) gives the same order
    for edge in (0..edges).rev() {
        if let Some(source) = edge_source(edge) {
            let position = offsets.value(source + 1) - 1;
            offsets.set_value(source + 1, position);
            ordered.set_value(position as usize, edge as u64);
        }
    }
    for source in 1..nodes {
        offsets.set_value(source, offsets.value(source + 1));
    }
    offsets.set_value(nodes, total as u64);

    let mut small = [(0u64, 0u64); 64];
    let mut scratch = Vec::new();
    let mut radix_keys = K::with_capacity(0);
    let mut radix_scratch_keys = K::with_capacity(0);
    let mut radix_scratch_edges = O::with_capacity(0);
    for source in 0..nodes {
        let begin = offsets.value(source) as usize;
        let end = offsets.value(source + 1) as usize;
        let len = end - begin;
        if len < 2 {
            continue;
        }
        if len == 2 {
            let first = ordered.value(begin);
            let second = ordered.value(begin + 1);
            if edge_phi(first as usize) > edge_phi(second as usize) {
                ordered.set_value(begin, second);
                ordered.set_value(begin + 1, first);
            }
            continue;
        }
        if len >= 1 << 14 {
            radix_keys.resize_values(len, 0);
            for index in 0..len {
                radix_keys.set_value(index, edge_phi(ordered.value(begin + index) as usize));
            }
            radix_scratch_keys.resize_values(len, 0);
            radix_scratch_edges.resize_values(len, 0);
            radix_sort_source_range(
                ordered,
                begin,
                &mut radix_keys,
                &mut radix_scratch_keys,
                &mut radix_scratch_edges,
            );
            continue;
        }
        let pairs = if len <= small.len() {
            &mut small[..len]
        } else {
            scratch.resize(len, (0u64, 0u64));
            scratch.as_mut_slice()
        };
        for (offset, pair) in pairs.iter_mut().enumerate() {
            let edge = ordered.value(begin + offset);
            *pair = (edge_phi(edge as usize), edge);
        }
        pairs.sort_unstable();
        for (offset, &(_, edge)) in pairs.iter().enumerate() {
            ordered.set_value(begin + offset, edge);
        }
    }
    total
}

fn radix_sort_source_range<O: U64Column, K: U64Column>(
    ordered: &mut O,
    begin: usize,
    keys: &mut K,
    scratch_keys: &mut K,
    scratch_edges: &mut O,
) {
    const RADIX: usize = 1 << 16;
    let mut counts = [0usize; RADIX];
    for pass in 0..K::RADIX_PASSES {
        counts.fill(0);
        let shift = pass * 16;
        for index in 0..keys.len() {
            let key = if pass & 1 == 0 { keys.value(index) } else { scratch_keys.value(index) };
            counts[((key >> shift) as usize) & (RADIX - 1)] += 1;
        }
        let mut next = 0usize;
        for count in &mut counts {
            let end = next + *count;
            *count = next;
            next = end;
        }
        for index in 0..keys.len() {
            let (key, edge) = if pass & 1 == 0 {
                (keys.value(index), ordered.value(begin + index))
            } else {
                (scratch_keys.value(index), scratch_edges.value(index))
            };
            let bucket = ((key >> shift) as usize) & (RADIX - 1);
            let position = counts[bucket];
            counts[bucket] += 1;
            if pass & 1 == 0 {
                scratch_keys.set_value(position, key);
                scratch_edges.set_value(position, edge);
            } else {
                keys.set_value(position, key);
                ordered.set_value(begin + position, edge);
            }
        }
    }
    if K::RADIX_PASSES & 1 != 0 {
        for index in 0..keys.len() {
            ordered.set_value(begin + index, scratch_edges.value(index));
        }
    }
}

/// Test only switches that force the bigger layouts, while normal runs always use the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TriconnLayoutOverride {
    /// Keep the 40 byte frames even where 12 byte frames would work.
    pub wide_frames: bool,
    /// Keep adjacency links at the width of `C`, even when slot ids fit in 32 bits.
    pub wide_slots: bool,
    /// Build the label column during compaction, not after triconnectivity.
    pub eager_labels: bool,
    /// Keep `hp_deleted` as a separate byte column.
    pub separate_hp_deleted: bool,
}

#[cfg(test)]
thread_local! {
    static TRICONN_LAYOUT_OVERRIDE: std::cell::Cell<TriconnLayoutOverride> =
        const { std::cell::Cell::new(TriconnLayoutOverride {
            wide_frames: false,
            wide_slots: false,
            eager_labels: false,
            separate_hp_deleted: false,
        }) };
}

/// Runs `f` with `layout` forced on this test thread.
#[cfg(test)]
pub(crate) fn with_triconn_layout_override<R>(
    layout: TriconnLayoutOverride,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore(TriconnLayoutOverride);
    impl Drop for Restore {
        fn drop(&mut self) {
            TRICONN_LAYOUT_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(TRICONN_LAYOUT_OVERRIDE.with(|cell| cell.replace(layout)));
    f()
}

/// Counts of the small layouts picked on this thread, for tests only.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TriconnLayoutUse {
    pub compact_frames: u32,
    pub wide_frames: u32,
    pub u32_slots: u32,
    pub folded_hp_deleted: u32,
    pub deferred_labels: u32,
}

#[cfg(test)]
thread_local! {
    static TRICONN_LAYOUT_USE: std::cell::Cell<TriconnLayoutUse> =
        const { std::cell::Cell::new(TriconnLayoutUse {
            compact_frames: 0,
            wide_frames: 0,
            u32_slots: 0,
            folded_hp_deleted: 0,
            deferred_labels: 0,
        }) };
}

#[cfg(test)]
pub(crate) fn take_triconn_layout_use() -> TriconnLayoutUse {
    TRICONN_LAYOUT_USE.with(|cell| cell.replace(TriconnLayoutUse::default()))
}

#[inline(always)]
fn note_triconn_layout(note: impl FnOnce(&mut TriconnLayoutUse)) {
    #[cfg(test)]
    TRICONN_LAYOUT_USE.with(|cell| {
        let mut used = cell.get();
        note(&mut used);
        cell.set(used);
    });
    #[cfg(not(test))]
    let _ = note;
}

#[inline(always)]
fn triconn_layout_override() -> TriconnLayoutOverride {
    #[cfg(test)]
    {
        TRICONN_LAYOUT_OVERRIDE.with(|cell| cell.get())
    }
    #[cfg(not(test))]
    {
        TriconnLayoutOverride::default()
    }
}

/// True when the 32 bit link arrays can be used because every value stays below u32::MAX.
#[inline]
fn triconn_u32_slots_fit(edges: usize) -> bool {
    (edges as u64) < u32::MAX as u64
}

#[inline]
fn triconn_u32_slots_admitted(edges: usize) -> bool {
    triconn_u32_slots_fit(edges) && !triconn_layout_override().wide_slots
}

/// u32 column with `u32::MAX` as INVALID, for values below u32::MAX.
struct U32SlotColumn(Vec<u32>);

impl U32SlotColumn {
    const NONE: u32 = u32::MAX;

    #[inline(always)]
    fn encode(value: u64) -> u32 {
        if value == INVALID {
            Self::NONE
        } else {
            assert!(value < Self::NONE as u64, "value does not fit in a 32-bit slot column");
            value as u32
        }
    }

    #[inline(always)]
    fn decode(value: u32) -> u64 {
        if value == Self::NONE {
            INVALID
        } else {
            value as u64
        }
    }
}

impl U64Column for U32SlotColumn {
    const RADIX_PASSES: usize = 2;
    const VALUE_LIMIT: u64 = u32::MAX as u64;

    #[inline]
    fn with_capacity(capacity: usize) -> Self {
        Self(Vec::with_capacity(capacity))
    }

    #[inline]
    fn filled(len: usize, value: u64) -> Self {
        Self(vec![Self::encode(value); len])
    }

    #[inline(always)]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn value(&self, index: usize) -> u64 {
        Self::decode(self.0[index])
    }

    #[inline(always)]
    fn set_value(&mut self, index: usize, value: u64) {
        self.0[index] = Self::encode(value);
    }

    #[inline(always)]
    fn push_value(&mut self, value: u64) {
        self.0.push(Self::encode(value));
    }

    #[inline(always)]
    fn pop_value(&mut self) -> Option<u64> {
        self.0.pop().map(Self::decode)
    }

    #[inline(always)]
    fn last_value(&self) -> Option<u64> {
        self.0.last().map(|&value| Self::decode(value))
    }

    #[inline]
    fn clear_values(&mut self) {
        self.0.clear();
    }

    #[inline]
    fn resize_values(&mut self, len: usize, value: u64) {
        self.0.resize(len, Self::encode(value));
    }
}

/// Link column for the path search, paired with the slot content column `C` that also holds virtual ids.
trait SlotColumn<C: U64Column>: U64Column {
    /// Used with explicit slots. Turns the per source order column into the identity 0..m.
    fn into_identity_edges(self) -> C;
}

impl SlotColumn<Vec<u64>> for Vec<u64> {
    fn into_identity_edges(mut self) -> Vec<u64> {
        for slot in 0..self.len() {
            self.set_value(slot, slot as u64);
        }
        self
    }
}

impl SlotColumn<PackedU40Column> for PackedU40Column {
    fn into_identity_edges(mut self) -> PackedU40Column {
        for slot in 0..self.len() {
            self.set_value(slot, slot as u64);
        }
        self
    }
}

impl SlotColumn<PackedU40Column> for U32SlotColumn {
    fn into_identity_edges(self) -> PackedU40Column {
        // slot ids fit in u32, so reuse the buffer as `low`, and `high` is all zero
        let mut low = self.0;
        for (slot, value) in low.iter_mut().enumerate() {
            *value = slot as u32;
        }
        let high = vec![0u8; low.len()];
        PackedU40Column { low, high }
    }
}

impl SlotColumn<Vec<u64>> for U32SlotColumn {
    fn into_identity_edges(self) -> Vec<u64> {
        let len = self.0.len();
        drop(self);
        (0..len as u64).collect()
    }
}

/// One frame of the iterative path search (Gutwenger Mutzel `pathSearch`).
/// `ei` is read from slot `cur` once, and not updated if the slot later gets a virtual edge.
trait PathSearchFrame: Copy {
    /// When true, `v` and `cur` are not stored but worked out from `ei` (explicit slots only).
    const DERIVED: bool;
    fn new(v: u64, outv: i64, cur: u64, ei: u64) -> Self;
    fn ei(&self) -> u64;
    fn after(&self) -> bool;
    fn set_after(&mut self, after: bool);
    fn outv(&self) -> i64;
    fn decrement_outv(&mut self);
    fn stored_v(&self) -> u64;
    fn stored_cur(&self) -> u64;
    /// Moves to the next slot, and `after` stays the same.
    fn advance(&mut self, cur: u64, ei: u64);
}

/// The standard 40 byte frame.
#[derive(Clone, Copy)]
struct WidePathFrame {
    v: u64,
    outv: i64,
    cur: u64,
    ei: u64,
    after: bool,
}

impl PathSearchFrame for WidePathFrame {
    const DERIVED: bool = false;

    #[inline(always)]
    fn new(v: u64, outv: i64, cur: u64, ei: u64) -> Self {
        Self {
            v,
            outv,
            cur,
            ei,
            after: false,
        }
    }

    #[inline(always)]
    fn ei(&self) -> u64 {
        self.ei
    }

    #[inline(always)]
    fn after(&self) -> bool {
        self.after
    }

    #[inline(always)]
    fn set_after(&mut self, after: bool) {
        self.after = after;
    }

    #[inline(always)]
    fn outv(&self) -> i64 {
        self.outv
    }

    #[inline(always)]
    fn decrement_outv(&mut self) {
        self.outv -= 1;
    }

    #[inline(always)]
    fn stored_v(&self) -> u64 {
        self.v
    }

    #[inline(always)]
    fn stored_cur(&self) -> u64 {
        self.cur
    }

    #[inline(always)]
    fn advance(&mut self, cur: u64, ei: u64) {
        self.cur = cur;
        self.ei = ei;
    }
}

/// 12 byte frame with `ei` and the `after` bit in one word, plus `outv` as i32.
#[derive(Clone, Copy)]
#[repr(C, packed(4))]
struct CompactPathFrame {
    word: u64,
    outv: i32,
}

const _: () = assert!(std::mem::size_of::<CompactPathFrame>() == 12);
const _: () = assert!(std::mem::size_of::<WidePathFrame>() == 40);

impl CompactPathFrame {
    const AFTER: u64 = 1u64 << 63;
}

impl PathSearchFrame for CompactPathFrame {
    const DERIVED: bool = true;

    #[inline(always)]
    fn new(_v: u64, outv: i64, _cur: u64, ei: u64) -> Self {
        debug_assert!(ei < Self::AFTER);
        debug_assert!(outv >= i32::MIN as i64 && outv <= i32::MAX as i64);
        Self {
            word: ei,
            outv: outv as i32,
        }
    }

    #[inline(always)]
    fn ei(&self) -> u64 {
        self.word & !Self::AFTER
    }

    #[inline(always)]
    fn after(&self) -> bool {
        self.word & Self::AFTER != 0
    }

    #[inline(always)]
    fn set_after(&mut self, after: bool) {
        self.word = (self.word & !Self::AFTER) | ((after as u64) << 63);
    }

    #[inline(always)]
    fn outv(&self) -> i64 {
        self.outv as i64
    }

    #[inline(always)]
    fn decrement_outv(&mut self) {
        self.outv = self.outv - 1;
    }

    #[inline(always)]
    fn stored_v(&self) -> u64 {
        unreachable!("compact path-search frames derive their node")
    }

    #[inline(always)]
    fn stored_cur(&self) -> u64 {
        unreachable!("compact path-search frames derive their slot")
    }

    #[inline(always)]
    fn advance(&mut self, _cur: u64, ei: u64) {
        debug_assert!(ei < Self::AFTER);
        self.word = (self.word & Self::AFTER) | ei;
    }
}

/// 12 byte frames need explicit slots and adjacency counts that fit in i32.
#[inline]
fn compact_path_frames_admitted(explicit_slots: bool, max_adjacency_count: usize) -> bool {
    explicit_slots
        && (max_adjacency_count as u64) <= i32::MAX as u64
        && !triconn_layout_override().wide_frames
}

fn triconn_decompose_view<CE: ComponentEdges, G: GraphAccess>(
    graph: &mut G,
    reference_eid: EdgeId,
    next_virtual: &mut u64,
    consumed: &[bool],
) -> Vec<SplitComponent<CE>> {
    // When node ids fit in u32, DFS numbers and ranks use u32 because values are 1..=n and ids < n
    let compact_nodes = graph.num_nodes() <= u32::MAX as usize;
    let compact_edges = graph.num_edges() <= u32::MAX as usize;
    let u32_slots = triconn_u32_slots_admitted(graph.num_edges());
    note_triconn_layout(|used| used.u32_slots += u32::from(u32_slots && compact_nodes));
    if compact_nodes
        && compact_edges
        && triconn_packed_columns_save_enough(graph.num_nodes(), graph.num_edges(), *next_virtual)
    {
        if u32_slots {
            triconn_decompose_impl::<
                PackedU40Column,
                CompactRankColumn,
                CompactRankColumn,
                Vec<u32>,
                U32SlotColumn,
                CE,
                G,
            >(graph, reference_eid, next_virtual, consumed, true)
        } else {
            triconn_decompose_impl::<
                PackedU40Column,
                CompactRankColumn,
                CompactRankColumn,
                Vec<u32>,
                PackedU40Column,
                CE,
                G,
            >(graph, reference_eid, next_virtual, consumed, true)
        }
    } else if compact_nodes && compact_edges {
        if u32_slots {
            triconn_decompose_impl::<
                Vec<u64>,
                CompactRankColumn,
                CompactRankColumn,
                Vec<u32>,
                U32SlotColumn,
                CE,
                G,
            >(graph, reference_eid, next_virtual, consumed, true)
        } else {
            triconn_decompose_impl::<
                Vec<u64>,
                CompactRankColumn,
                CompactRankColumn,
                Vec<u32>,
                Vec<u64>,
                CE,
                G,
            >(graph, reference_eid, next_virtual, consumed, true)
        }
    } else if compact_nodes && triconn_u40_fits(graph.num_nodes(), graph.num_edges(), *next_virtual)
    {
        triconn_decompose_impl::<
            PackedU40Column,
            CompactRankColumn,
            CompactRankColumn,
            Vec<u32>,
            PackedU40Column,
            CE,
            G,
        >(
            graph,
            reference_eid,
            next_virtual,
            consumed,
            true,
        )
    } else if triconn_u40_fits(graph.num_nodes(), graph.num_edges(), *next_virtual) {
        triconn_decompose_impl::<
            PackedU40Column,
            PackedI40Column,
            PackedI40Column,
            PackedU40Column,
            PackedU40Column,
            CE,
            G,
        >(
            graph,
            reference_eid,
            next_virtual,
            consumed,
            true,
        )
    } else if compact_nodes {
        triconn_decompose_impl::<Vec<u64>, CompactRankColumn, CompactRankColumn, Vec<u32>, Vec<u64>, CE, G>(
            graph,
            reference_eid,
            next_virtual,
            consumed,
            true,
        )
    } else {
        triconn_decompose_impl::<Vec<u64>, Vec<i64>, Vec<i64>, Vec<u64>, Vec<u64>, CE, G>(
            graph,
            reference_eid,
            next_virtual,
            consumed,
            true,
        )
    }
}

fn triconn_u40_fits(nodes: usize, edges: usize, next_virtual: u64) -> bool {
    let Some(work) = nodes
        .checked_add(edges)
        .and_then(|value| value.checked_mul(2))
        .and_then(|value| value.checked_add(2))
    else {
        return false;
    };
    let Some(last_virtual) = next_virtual.checked_add(work as u64) else {
        return false;
    };
    let Some(max_phi) = (nodes as u64)
        .checked_mul(3)
        .and_then(|value| value.checked_add(2))
    else {
        return false;
    };
    (work as u64) < U40_MAX && last_virtual < U40_MAX && max_phi < (1u64 << 39)
}

fn triconn_packed_columns_save_enough(nodes: usize, edges: usize, next_virtual: u64) -> bool {
    if !triconn_u40_fits(nodes, edges, next_virtual) {
        return false;
    }
    // keep this tuned cutoff, because changing it changes the time/space tradeoff for big inputs
    let values = (nodes as u128) * 6 + (edges as u128) * 7;
    values * 3 >= TRICONN_PACKED_MIN_SAVINGS
}

fn triconn_decompose_impl<
    C: U64Column,
    S: I64Column,
    R: I64Column,
    V: VirtualValueColumn,
    A: SlotColumn<C>,
    CE: ComponentEdges,
    G: GraphAccess,
>(
    graph: &mut G,
    reference_eid: EdgeId,
    next_virtual: &mut u64,
    consumed: &[bool],
    use_edge_ids_as_slots: bool,
) -> Vec<SplitComponent<CE>> {
    let n = graph.num_nodes();
    let m = graph.num_edges();
    assert!(reference_eid.is_valid() && reference_eid.idx() < m);

    let mut virtual_src = V::virtual_with_capacity(0);
    let mut virtual_dst = V::virtual_with_capacity(0);
    let mut virtual_orig = C::with_capacity(0);
    // The edge type uses the low two bits, and path start and direction share the same byte,
    // so one flag column is enough
    const EDGE_TYPE: u8 = 3;
    const EDGE_START: u8 = 1 << 2;
    const EDGE_REVERSED: u8 = 1 << 3;
    let mut me_flags = vec![0u8; m];
    let mut virtual_adj_v = V::virtual_with_capacity(0);
    let mut me_adj_p = C::with_capacity(m);
    let mut me_hi_slot = C::with_capacity(m);

    macro_rules! me_src {
        ($edge:expr) => {{
            let edge_index = $edge as usize;
            if edge_index < m {
                let first = edge_index * 2;
                if me_flags[edge_index] & EDGE_REVERSED != 0 {
                    graph.targets.get(first).0
                } else {
                    graph.targets.get(first + 1).0
                }
            } else {
                virtual_src.virtual_value(edge_index - m)
            }
        }};
    }
    macro_rules! me_dst {
        ($edge:expr) => {{
            let edge_index = $edge as usize;
            if edge_index < m {
                let first = edge_index * 2;
                if me_flags[edge_index] & EDGE_REVERSED != 0 {
                    graph.targets.get(first + 1).0
                } else {
                    graph.targets.get(first).0
                }
            } else {
                virtual_dst.virtual_value(edge_index - m)
            }
        }};
    }
    macro_rules! me_orig {
        ($edge:expr) => {{
            let edge_index = $edge as usize;
            if edge_index < m {
                edge_index as u64
            } else {
                virtual_orig.value(edge_index - m)
            }
        }};
    }
    macro_rules! adj_v {
        ($edge:expr) => {{
            let edge_index = $edge as usize;
            if edge_index < m {
                me_src!($edge)
            } else {
                virtual_adj_v.virtual_value(edge_index - m)
            }
        }};
    }

    macro_rules! new_edge {
        ($src:expr, $dst:expr, $orig:expr, $et:expr) => {{
            let i = me_flags.len() as u64;
            debug_assert!(i as usize >= m);
            virtual_src.push_virtual_value($src);
            virtual_dst.push_virtual_value($dst);
            virtual_orig.push_value($orig);
            virtual_adj_v.push_virtual_value(INVALID);
            me_flags.push($et);
            me_adj_p.push_value(INVALID);
            me_hi_slot.push_value(INVALID);
            i
        }};
    }

    // links use `A` (u32 when everything fits), slot contents keep `C` since they hold virtual ids
    let mut al_next = A::with_capacity(m);
    let mut al_prev = A::with_capacity(m);
    let mut hp_values = R::with_capacity(m);
    let mut hp_next = C::with_capacity(m);
    // with u32 ranks and n < 2^31, bit 31 of a value is its deleted flag, else use a byte column
    let fold_hp_deleted = R::MARKABLE
        && (n as u64) < (1u64 << 31)
        && !triconn_layout_override().separate_hp_deleted;
    let mut hp_deleted: Vec<bool> =
        if fold_hp_deleted { Vec::new() } else { Vec::with_capacity(m) };
    note_triconn_layout(|used| used.folded_hp_deleted += u32::from(fold_hp_deleted));

    let mut degree = CountColumn::zeros(n);
    let mut tree_arc = C::filled(n, INVALID);
    let mut newnum = R::filled(n, 0);
    let mut lp1 = R::filled(n, 0);
    let mut lp2 = R::filled(n, 0);
    let mut nd_arr = R::filled(n, 1);

    for v in 0..n {
        degree.set_value(v, graph.degree(NodeId(v as u64)) as i64);
    }
    for i in 0..consumed.len().min(m) {
        if consumed[i] {
            let e = graph.edge(EdgeId(i as u64));
            degree.add_value(e.src.idx(), -1);
            degree.add_value(e.dst.idx(), -1);
        }
    }

    let mut number = S::filled(n, 0);
    {
        let mut nc = 0i64;
        for i in 0..consumed.len().min(m) {
            if consumed[i] {
                me_flags[i] = 3;
            }
        }
        let s0 = 0u64;
        nc += 1;
        number.set_value(s0 as usize, nc);
        lp1.set_value(s0 as usize, nc);
        lp2.set_value(s0 as usize, nc);
        struct F {
            v: u64,
            he: u64,
        }
        let mut stk = vec![F {
            v: s0,
            he: graph.heads.get(s0 as usize),
        }];
        while let Some(fr) = stk.last_mut() {
            let v = fr.v;
            if fr.he == INVALID {
                stk.pop();
                if let Some(p) = stk.last() {
                    let pv = p.v as usize;
                    nd_arr.add_value(pv, nd_arr.value(v as usize));
                    let (a, b) = (lp1.value(v as usize), lp2.value(v as usize));
                    match a.cmp(&lp1.value(pv)) {
                        std::cmp::Ordering::Less => {
                            lp2.set_value(pv, std::cmp::min(lp1.value(pv), b));
                            lp1.set_value(pv, a);
                        }
                        std::cmp::Ordering::Equal => {
                            lp2.set_value(pv, std::cmp::min(lp2.value(pv), b));
                        }
                        std::cmp::Ordering::Greater => {
                            lp2.set_value(pv, std::cmp::min(lp2.value(pv), a));
                        }
                    }
                }
                continue;
            }
            let he_index = fr.he;
            fr.he = graph.next.get(he_index as usize);
            let w = graph.targets.get(he_index as usize).0;
            let ei = (he_index / 2) as usize;
            // zero means not yet visited or excluded
            if me_flags[ei] != 0 {
                continue;
            }
            if number.value(w as usize) == 0 {
                me_flags[ei] = 1;
                nc += 1;
                number.set_value(w as usize, nc);
                lp1.set_value(w as usize, nc);
                lp2.set_value(w as usize, nc);
                tree_arc.set_value(w as usize, ei as u64);
                stk.push(F {
                    v: w,
                    he: graph.heads.get(w as usize),
                });
            } else {
                me_flags[ei] = 2;
                let nw = number.value(w as usize);
                match nw.cmp(&lp1.value(v as usize)) {
                    std::cmp::Ordering::Less => {
                        lp2.set_value(v as usize, lp1.value(v as usize));
                        lp1.set_value(v as usize, nw);
                    }
                    std::cmp::Ordering::Equal => {}
                    std::cmp::Ordering::Greater => {
                        lp2.set_value(v as usize, std::cmp::min(lp2.value(v as usize), nw));
                    }
                }
            }
        }
        assert!(nc as usize == n, "not connected: {} / {}", nc, n);
    }

    for i in 0..m {
        let e = graph.edge(EdgeId(i as u64));
        let up = number.value(e.dst.idx()) > number.value(e.src.idx());
        if (up && me_flags[i] == 2) || (!up && me_flags[i] == 1) {
            me_flags[i] |= EDGE_REVERSED;
        }
    }
    graph.release_adjacency();

    let maxb = 3 * n as i64 + 2;
    let mut oadj_offsets = A::filled(n + 1, 0);
    let edge_source = |i: usize| {
        matches!(me_flags[i] & EDGE_TYPE, 1 | 2).then(|| me_src!(i) as usize)
    };
    let edge_phi = |i: usize| {
        let etype = me_flags[i] & EDGE_TYPE;
        let w = me_dst!(i) as usize;
        let source = me_src!(i) as usize;
        let phi = if etype == 2 {
            3 * number.value(w) + 1
        } else if lp2.value(w) < number.value(source) {
            3 * lp1.value(w)
        } else {
            3 * lp1.value(w) + 2
        };
        // ranks are 1..=n after both DFS passes, so every key is in range
        debug_assert!(phi >= 1 && phi <= maxb);
        phi as u64
    };
    let total_edges = order_edges_by_source_phi::<A, C>(
        n,
        m,
        &mut oadj_offsets,
        &mut al_prev,
        edge_source,
        edge_phi,
    );

    // use edge ids as slots only when every input edge is in the adjacency, else keep the map
    let explicit_slot_base = if use_edge_ids_as_slots && total_edges == m {
        m
    } else {
        0
    };
    if explicit_slot_base == 0 {
        me_adj_p.clear_values();
        me_adj_p.resize_values(me_flags.len(), INVALID);
    }
    me_hi_slot.clear_values();
    me_hi_slot.resize_values(me_flags.len(), INVALID);
    al_next.clear_values();

    let mut hp_head = C::filled(n, INVALID);
    al_next.resize_values(n, INVALID);
    {
        let mut nc = n as i64;
        let mut np = true;
        let s0 = 0u64;
        newnum.set_value(s0 as usize, nc - nd_arr.value(s0 as usize) + 1);
        struct PF {
            v: u64,
            idx: usize,
            pend: bool,
        }
        let mut pfs = vec![PF {
            v: s0,
            idx: 0,
            pend: false,
        }];
        while let Some(fr) = pfs.last_mut() {
            if fr.pend {
                fr.pend = false;
                nc -= 1;
            }
            let v = fr.v as usize;
            let oadj_len = (oadj_offsets.value(v + 1) - oadj_offsets.value(v)) as usize;
            if fr.idx >= oadj_len {
                pfs.pop();
                continue;
            }
            let ei = al_prev.value(oadj_offsets.value(v) as usize + fr.idx) as usize;
            fr.idx += 1;
            let w = me_dst!(ei);
            if np {
                np = false;
                me_flags[ei] |= EDGE_START;
            }
            if me_flags[ei] & EDGE_TYPE == 1 {
                fr.pend = true;
                newnum.set_value(w as usize, nc - nd_arr.value(w as usize) + 1);
                pfs.push(PF {
                    v: w,
                    idx: 0,
                    pend: false,
                });
            } else {
                let slot = hp_values.len() as u64;
                hp_values.push_value(newnum.value(fr.v as usize));
                hp_next.push_value(INVALID);
                if !fold_hp_deleted {
                    hp_deleted.push(false);
                }
                let heap_node = w as usize;
                let tail = al_next.value(heap_node);
                if tail != INVALID {
                    hp_next.set_value(tail as usize, slot);
                } else {
                    hp_head.set_value(heap_node, slot);
                }
                al_next.set_value(heap_node, slot);
                me_hi_slot.set_value(ei, slot);
                np = true;
            }
        }
    }
    al_next.clear_values();

    invert_permutation(&mut number);
    macro_rules! node_at {
        ($rank:expr) => {
            number.value(($rank as usize) - 1) as u64
        };
    }
    macro_rules! father_of {
        ($node:expr) => {{
            let edge = tree_arc.value($node as usize);
            if edge == INVALID {
                -1i64
            } else {
                me_src!(edge) as i64
            }
        }};
    }
    let mut ah_count = CountColumn::with_capacity(n);
    for v in 0..n {
        let first = newnum.value(node_at!(lp1.value(v)) as usize);
        let second = newnum.value(node_at!(lp2.value(v)) as usize);
        lp1.set_value(v, first);
        lp2.set_value(v, second);
    }
    for v in 0..n {
        number.set_value(newnum.value(v) as usize - 1, v as i64);
    }
    let mut ah_head = A::filled(n, INVALID);
    let mut al_edge: C;
    // largest starting adjacency count. Counts only go down after
    let mut max_adjacency_count = 0usize;
    if explicit_slot_base != 0 {
        // allocate the back links only after the second DFS. The ordered edges become the slot contents
        let ordered_edges = std::mem::replace(&mut al_prev, A::with_capacity(0));
        me_adj_p = C::with_capacity(0);
        al_prev.resize_values(m, INVALID);
        al_next.resize_values(m, INVALID);
        for v in 0..n {
            let begin = oadj_offsets.value(v) as usize;
            let end = oadj_offsets.value(v + 1) as usize;
            max_adjacency_count = max_adjacency_count.max(end - begin);
            ah_count.push_value((end - begin) as i64);
            let mut tail = INVALID;
            for index in begin..end {
                let slot = ordered_edges.value(index);
                al_prev.set_value(slot as usize, tail);
                if tail != INVALID {
                    al_next.set_value(tail as usize, slot);
                } else {
                    ah_head.set_value(v, slot);
                }
                tail = slot;
            }
        }
        debug_assert_eq!(ordered_edges.len(), m);
        al_edge = ordered_edges.into_identity_edges();
    } else {
        al_edge = C::with_capacity(m);
        for v in 0..n {
            let begin = oadj_offsets.value(v) as usize;
            let end = oadj_offsets.value(v + 1) as usize;
            max_adjacency_count = max_adjacency_count.max(end - begin);
            ah_count.push_value((end - begin) as i64);
            let mut tail = INVALID;
            for idx in begin..end {
                let ei = al_prev.value(idx);
                let slot = al_edge.len() as u64;
                al_edge.push_value(ei);
                al_next.push_value(INVALID);
                al_prev.set_value(idx, tail);
                if tail != INVALID {
                    al_next.set_value(tail as usize, slot);
                } else {
                    ah_head.set_value(v, slot);
                }
                tail = slot;
                if ei >= m as u64 {
                    virtual_adj_v.set_virtual_value(ei as usize - m, v as u64);
                }
                me_adj_p.set_value(ei as usize, slot);
            }
        }
    }
    drop(oadj_offsets);

    macro_rules! high {
        ($v:expr) => {{
            let __vi = $v as usize;
            loop {
                let __head = hp_head.value(__vi);
                if __head == INVALID
                    || !(if fold_hp_deleted {
                        hp_values.is_marked(__head as usize)
                    } else {
                        hp_deleted[__head as usize]
                    })
                {
                    break;
                }
                hp_head.set_value(__vi, hp_next.value(__head as usize));
            }
            let __head = hp_head.value(__vi);
            if __head == INVALID {
                0i64
            } else {
                hp_values.value(__head as usize)
            }
        }};
    }

    macro_rules! adj_front {
        ($v:expr) => {{
            let h = ah_head.value($v as usize);
            if h == INVALID {
                None
            } else {
                Some((al_edge.value(h as usize), h))
            }
        }};
    }
    macro_rules! adj_count {
        ($v:expr) => {
            ah_count.value($v as usize)
        };
    }
    macro_rules! next_slot {
        ($after:expr) => {{
            let ns = al_next.value($after as usize);
            if ns == INVALID {
                None
            } else {
                let __ei = al_edge.value(ns as usize);
                Some((ns, __ei))
            }
        }};
    }

    macro_rules! adjacency_slot {
        ($eid:expr) => {{
            let index = ($eid) as usize;
            if index < explicit_slot_base {
                index as u64
            } else {
                me_adj_p.value(index - explicit_slot_base)
            }
        }};
    }
    macro_rules! del_adj {
        ($ei:expr) => {
            let __s = adjacency_slot!($ei);
            if __s != INVALID {
                let __v = adj_v!($ei) as usize;
                let __prev = al_prev.value(__s as usize);
                let __next = al_next.value(__s as usize);
                if __prev != INVALID {
                    al_next.set_value(__prev as usize, __next);
                } else {
                    ah_head.set_value(__v, __next);
                }
                if __next != INVALID {
                    al_prev.set_value(__next as usize, __prev);
                }
                ah_count.add_value(__v, -1);
            }
        };
    }
    macro_rules! del_adj_slot {
        ($v:expr, $slot:expr) => {{
            let __v2 = $v as usize;
            let __s2 = $slot as usize;
            let __prev = al_prev.value(__s2);
            let __next = al_next.value(__s2);
            if __prev != INVALID {
                al_next.set_value(__prev as usize, __next);
            } else {
                ah_head.set_value(__v2, __next);
            }
            if __next != INVALID {
                al_prev.set_value(__next as usize, __prev);
            }
            ah_count.add_value(__v2, -1);
        }};
    }
    macro_rules! del_high {
        ($ei:expr) => {
            let slot = me_hi_slot.value($ei as usize);
            if slot != INVALID && (slot as usize) < hp_values.len() {
                if fold_hp_deleted {
                    hp_values.mark(slot as usize);
                } else {
                    hp_deleted[slot as usize] = true;
                }
            }
        };
    }
    macro_rules! replace_adj {
        ($v:expr, $slot:expr, $new_ei:expr) => {{
            let slot = $slot;
            let edge = $new_ei;
            al_edge.set_value(slot as usize, edge);
            virtual_adj_v.set_virtual_value(edge as usize - m, $v);
            me_adj_p.set_value(edge as usize - explicit_slot_base, slot);
        }};
    }
    macro_rules! se {
        ($ei:expr) => {
            StackEdge {
                src: me_src!($ei),
                dst: me_dst!($ei),
                eid: me_orig!($ei),
            }
        };
    }

    let tsz = 2 * (m + n) + 2;
    let initial_stack = tsz.min(1 << 20);
    let mut th = StackValues::new(initial_stack, n as u64);
    let mut ta = StackValues::new(initial_stack, n as u64);
    let mut tb = StackValues::new(initial_stack, n as u64);
    let mut top: usize = 0;
    ta.set(0, -1);

    macro_rules! push_stack_slot {
        () => {{
            if top + 1 >= tsz {
                panic!("SPQR stack is too large");
            }
            top += 1;
            th.ensure_slot(top);
            ta.ensure_slot(top);
            tb.ensure_slot(top);
        }};
    }

    let mut estack = C::with_capacity(m + n);
    let mut comps: Vec<SplitComponent<CE>> = Vec::new();

    let s0 = 0u64;

    // 12 byte frames store only ei, after and outv. v and cur are worked out from ei
    // This works because a slot only gets new edges with the same source, and only with explicit slots
    let compact_frames =
        compact_path_frames_admitted(explicit_slot_base != 0, max_adjacency_count);
    note_triconn_layout(|used| {
        used.compact_frames += u32::from(compact_frames);
        used.wide_frames += u32::from(!compact_frames);
    });

    macro_rules! path_search {
        ($Frame:ty) => {{
            const DERIVED: bool = <$Frame as PathSearchFrame>::DERIVED;
            const SHADOW: bool = DERIVED && cfg!(debug_assertions);
            let mut shadow: Vec<(u64, u64)> = Vec::new();
            let (fei, fpos) = adj_front!(s0).expect("start vertex has no adj");
            let mut cs: Vec<$Frame> =
                vec![<$Frame as PathSearchFrame>::new(s0, adj_count!(s0), fpos, fei)];
            if SHADOW {
                shadow.push((s0, fpos));
            }

            while !cs.is_empty() {
                let idx = cs.len() - 1;

                if !cs[idx].after() && me_flags[cs[idx].ei() as usize] & EDGE_TYPE == 1 {
                    let ei = cs[idx].ei();
                    let w = me_dst!(ei);
                    let fv = if DERIVED { me_src!(ei) } else { cs[idx].stored_v() };
                    if SHADOW {
                        assert_eq!(fv, shadow[idx].0, "derived path-search node");
                    }
                    let vn = newnum.value(fv as usize);
                    if me_flags[ei as usize] & EDGE_START != 0 {
                        if ta.get(top) > lp1.value(w as usize) {
                            let mut y = 0i64;
                            let mut bv;
                            loop {
                                y = std::cmp::max(y, th.get(top));
                                bv = tb.get(top);
                                top -= 1;
                                if ta.get(top) <= lp1.value(w as usize) {
                                    break;
                                }
                            }
                            push_stack_slot!();
                            th.set(top, y);
                            ta.set(top, lp1.value(w as usize));
                            tb.set(top, bv);
                        } else {
                            push_stack_slot!();
                            th.set(top, newnum.value(w as usize) + nd_arr.value(w as usize) - 1);
                            ta.set(top, lp1.value(w as usize));
                            tb.set(top, vn);
                        }
                        push_stack_slot!();
                        ta.set(top, -1);
                    }
                    cs[idx].set_after(true);
                    if let Some((ce, cp)) = adj_front!(w) {
                        cs.push(<$Frame as PathSearchFrame>::new(w, adj_count!(w), cp, ce));
                        if SHADOW {
                            shadow.push((w, cp));
                        }
                    }
                    continue;
                } else if cs[idx].after() {
                    let tei = cs[idx].ei();
                    let v = if DERIVED { me_src!(tei) } else { cs[idx].stored_v() };
                    let vn = newnum.value(v as usize);
                    let itp = if DERIVED { adjacency_slot!(tei) } else { cs[idx].stored_cur() };
                    if SHADOW {
                        assert_eq!((v, itp), shadow[idx], "derived path-search frame");
                    }
                    let mut w = me_dst!(tei);
                    let mut wn = newnum.value(w as usize);

                    estack.push_value(tree_arc.value(w as usize));

                    while vn != 1
                        && (ta.get(top) == vn
                            || (degree.value(w as usize) == 2
                                && adj_front!(w)
                                    .map_or(false, |(fe, _)| newnum.value(me_dst!(fe) as usize) > wn)))
                    {
                        let a = ta.get(top);
                        let b = tb.get(top);
                        if a == vn && father_of!(node_at!(b)) == node_at!(a) as i64 {
                            top -= 1;
                        } else {
                            let mut eab: Option<u64> = None;

                            if degree.value(w as usize) == 2
                                && adj_front!(w)
                                    .map_or(false, |(fe, _)| newnum.value(me_dst!(fe) as usize) > wn)
                            {
                                let e1 = estack.pop_value().unwrap();
                                let e2 = estack.pop_value().unwrap();
                                del_adj!(e2);
                                let x = me_dst!(e2);
                                degree.add_value(x as usize, -1);
                                degree.add_value(v as usize, -1);
                                let vid = next_virtual_id(next_virtual);
                                let ev = new_edge!(v, x, vid, 1);
                                comps.push(SplitComponent::from_array(
                                    [
                                        se!(e1),
                                        se!(e2),
                                        StackEdge {
                                            src: v,
                                            dst: x,
                                            eid: vid,
                                        },
                                    ],
                                    v,
                                    x,
                                ));
                                if let Some(et) = estack.last_value() {
                                    if me_src!(et) == x && me_dst!(et) == v {
                                        let eab2 = estack.pop_value().unwrap();
                                        del_adj!(eab2);
                                        del_high!(eab2);
                                        eab = Some(eab2);
                                    }
                                }
                                let mut cur_virt = ev;
                                let cur_vid = vid;
                                if let Some(eab_v) = eab {
                                    let vid2 = next_virtual_id(next_virtual);
                                    let nv2 = new_edge!(v, x, vid2, 1);
                                    comps.push(SplitComponent::from_array(
                                        [
                                            se!(eab_v),
                                            StackEdge {
                                                src: v,
                                                dst: x,
                                                eid: cur_vid,
                                            },
                                            StackEdge {
                                                src: v,
                                                dst: x,
                                                eid: vid2,
                                            },
                                        ],
                                        v,
                                        x,
                                    ));
                                    degree.add_value(x as usize, -1);
                                    degree.add_value(v as usize, -1);
                                    cur_virt = nv2;
                                }
                                estack.push_value(cur_virt);
                                replace_adj!(v, itp, cur_virt);
                                degree.add_value(x as usize, 1);
                                degree.add_value(v as usize, 1);
                                tree_arc.set_value(x as usize, cur_virt);
                                me_flags[cur_virt as usize] = (me_flags[cur_virt as usize] & !EDGE_TYPE) | 1;
                                w = x;
                                wn = newnum.value(w as usize);
                            } else {
                                let h = th.get(top);
                                top -= 1;
                                let mut ce = CE::with_capacity(0);
                                while let Some(et) = estack.last_value() {
                                    let nx = newnum.value(me_src!(et) as usize);
                                    let ny = newnum.value(me_dst!(et) as usize);
                                    if !(a <= nx && nx <= h && a <= ny && ny <= h) {
                                        break;
                                    }
                                    if (nx == a && ny == b) || (ny == a && nx == b) {
                                        let eab2 = estack.pop_value().unwrap();
                                        del_adj!(eab2);
                                        del_high!(eab2);
                                        eab = Some(eab2);
                                    } else {
                                        let eh = estack.pop_value().unwrap();
                                        if !(adj_v!(eh) == v && adjacency_slot!(eh) == itp) {
                                            del_adj!(eh);
                                            del_high!(eh);
                                        }
                                        ce.push(se!(eh));
                                        degree.add_value(me_src!(eh) as usize, -1);
                                        degree.add_value(me_dst!(eh) as usize, -1);
                                    }
                                }
                                let pa = node_at!(a);
                                let pb = node_at!(b);
                                let vid = next_virtual_id(next_virtual);
                                let ev = new_edge!(pa, pb, vid, 1);
                                ce.push(StackEdge {
                                    src: pa,
                                    dst: pb,
                                    eid: vid,
                                });
                                comps.push(SplitComponent {
                                    edges: ce,
                                    pole_a: pa,
                                    pole_b: pb,
                                });
                                let x = pb;
                                let mut cur_virt = ev;
                                let cur_vid = vid;
                                if let Some(eab_v) = eab {
                                    let vid2 = next_virtual_id(next_virtual);
                                    let nv2 = new_edge!(v, x, vid2, 1);
                                    comps.push(SplitComponent::from_array(
                                        [
                                            se!(eab_v),
                                            StackEdge {
                                                src: v,
                                                dst: x,
                                                eid: cur_vid,
                                            },
                                            StackEdge {
                                                src: v,
                                                dst: x,
                                                eid: vid2,
                                            },
                                        ],
                                        v,
                                        x,
                                    ));
                                    degree.add_value(x as usize, -1);
                                    degree.add_value(v as usize, -1);
                                    cur_virt = nv2;
                                }
                                estack.push_value(cur_virt);
                                replace_adj!(v, itp, cur_virt);
                                degree.add_value(x as usize, 1);
                                degree.add_value(v as usize, 1);
                                tree_arc.set_value(x as usize, cur_virt);
                                me_flags[cur_virt as usize] = (me_flags[cur_virt as usize] & !EDGE_TYPE) | 1;
                                w = x;
                                wn = newnum.value(w as usize);
                            }
                        }
                    }

                    if lp2.value(w as usize) >= vn
                        && lp1.value(w as usize) < vn
                        && (father_of!(v) != s0 as i64 || cs[idx].outv() >= 2)
                    {
                        let l1 = lp1.value(w as usize);
                        let mut ce = CE::with_capacity(0);
                        let mut xx = 0i64;
                        let mut yy = 0i64;
                        while let Some(et) = estack.last_value() {
                            xx = newnum.value(me_src!(et) as usize);
                            yy = newnum.value(me_dst!(et) as usize);
                            let descendants = nd_arr.value(w as usize);
                            if !((wn <= xx && xx < wn + descendants) || (wn <= yy && yy < wn + descendants))
                            {
                                break;
                            }
                            let eh = estack.pop_value().unwrap();
                            del_high!(eh);
                            ce.push(se!(eh));
                            degree.add_value(node_at!(xx) as usize, -1);
                            degree.add_value(node_at!(yy) as usize, -1);
                        }
                        let pl = node_at!(l1);
                        let vid = next_virtual_id(next_virtual);
                        let mut ev = new_edge!(v, pl, vid, 1);
                        let cur_vid = vid;
                        ce.push(StackEdge {
                            src: v,
                            dst: pl,
                            eid: vid,
                        });
                        comps.push(SplitComponent {
                            edges: ce,
                            pole_a: v,
                            pole_b: pl,
                        });

                        if (xx == vn && yy == l1) || (yy == vn && xx == l1) {
                            if let Some(eh) = estack.pop_value() {
                                if !(adj_v!(eh) == v && adjacency_slot!(eh) == itp) {
                                    del_adj!(eh);
                                }
                                let vid2 = next_virtual_id(next_virtual);
                                let nv2 = new_edge!(v, pl, vid2, 1);
                                comps.push(SplitComponent::from_array(
                                    [
                                        se!(eh),
                                        StackEdge {
                                            src: v,
                                            dst: pl,
                                            eid: cur_vid,
                                        },
                                        StackEdge {
                                            src: v,
                                            dst: pl,
                                            eid: vid2,
                                        },
                                    ],
                                    v,
                                    pl,
                                ));
                                me_hi_slot.set_value(nv2 as usize, me_hi_slot.value(eh as usize));
                                degree.add_value(v as usize, -1);
                                degree.add_value(pl as usize, -1);
                                ev = nv2;
                                me_flags[nv2 as usize] = (me_flags[nv2 as usize] & !EDGE_TYPE) | 1;
                            }
                        }

                        if pl as i64 != father_of!(v) {
                            estack.push_value(ev);
                            replace_adj!(v, itp, ev);
                            if me_hi_slot.value(ev as usize) == INVALID && high!(pl) < vn {
                                let slot = hp_values.len() as u64;
                                hp_values.push_value(vn);
                                hp_next.push_value(hp_head.value(pl as usize));
                                if !fold_hp_deleted {
                                    hp_deleted.push(false);
                                }
                                hp_head.set_value(pl as usize, slot);
                                me_hi_slot.set_value(ev as usize, slot);
                            }
                            degree.add_value(v as usize, 1);
                            degree.add_value(pl as usize, 1);
                        } else {
                            del_adj_slot!(v, itp);
                            let tav = tree_arc.value(v as usize);
                            let vid2 = next_virtual_id(next_virtual);
                            let nv2 = new_edge!(pl, v, vid2, 1);
                            comps.push(SplitComponent::from_array(
                                [
                                    StackEdge {
                                        src: v,
                                        dst: pl,
                                        eid: cur_vid,
                                    },
                                    StackEdge {
                                        src: pl,
                                        dst: v,
                                        eid: vid2,
                                    },
                                    se!(tav),
                                ],
                                pl,
                                v,
                            ));
                            tree_arc.set_value(v as usize, nv2);
                            me_flags[nv2 as usize] = (me_flags[nv2 as usize] & !EDGE_TYPE) | 1;
                            if adj_v!(tav) != INVALID {
                                replace_adj!(adj_v!(tav), adjacency_slot!(tav), nv2);
                            }
                        }
                    }

                    if me_flags[tei as usize] & EDGE_START != 0 {
                        while ta.get(top) != -1 {
                            top -= 1;
                        }
                        top -= 1;
                    }
                    while ta.get(top) != -1 && tb.get(top) != vn && high!(v) > th.get(top) {
                        top -= 1;
                    }

                    cs[idx].decrement_outv();
                    cs[idx].set_after(false);
                } else {
                    let ei = cs[idx].ei();
                    let fv = if DERIVED { me_src!(ei) } else { cs[idx].stored_v() };
                    if SHADOW {
                        assert_eq!(fv, shadow[idx].0, "derived path-search node");
                    }
                    let vn = newnum.value(fv as usize);
                    let wn = newnum.value(me_dst!(ei) as usize);
                    if me_flags[ei as usize] & EDGE_START != 0 {
                        if ta.get(top) > wn {
                            let mut y = 0i64;
                            let mut bv;
                            loop {
                                y = std::cmp::max(y, th.get(top));
                                bv = tb.get(top);
                                top -= 1;
                                if ta.get(top) <= wn {
                                    break;
                                }
                            }
                            push_stack_slot!();
                            th.set(top, y);
                            ta.set(top, wn);
                            tb.set(top, bv);
                        } else {
                            push_stack_slot!();
                            th.set(top, vn);
                            ta.set(top, wn);
                            tb.set(top, vn);
                        }
                    }
                    estack.push_value(ei);
                }

                let idx = cs.len() - 1;
                let cur = if DERIVED { adjacency_slot!(cs[idx].ei()) } else { cs[idx].stored_cur() };
                if SHADOW {
                    assert_eq!(cur, shadow[idx].1, "derived path-search slot");
                }
                if let Some((np, ne)) = next_slot!(cur) {
                    cs[idx].advance(np, ne);
                    if SHADOW {
                        shadow[idx].1 = np;
                    }
                } else {
                    cs.pop();
                    if SHADOW {
                        shadow.pop();
                    }
                }
            }
            drop(cs);
            drop(shadow);
        }};
    }

    if compact_frames {
        path_search!(CompactPathFrame);
    } else {
        path_search!(WidePathFrame);
    }

    drop(number);
    drop(th);
    drop(ta);
    drop(tb);

    drop(virtual_adj_v);
    drop(me_adj_p);
    drop(me_hi_slot);
    drop(al_edge);
    drop(al_next);
    drop(al_prev);
    drop(hp_values);
    drop(hp_next);
    drop(hp_deleted);
    drop(degree);
    drop(tree_arc);
    drop(newnum);
    drop(lp1);
    drop(lp2);
    drop(nd_arr);
    drop(hp_head);
    drop(ah_count);
    drop(ah_head);

    if !estack.is_empty() {
        let first = se!(estack.last_value().expect("empty SPQR remainder"));
        let (pa, pb) = (first.src, first.dst);
        let edges = if CE::PREFERS_PACKED_REMAINDER {
            let mut packed = Vec::with_capacity(estack.len());
            let mut plain: Option<Vec<StackEdge>> = None;
            while let Some(ei) = estack.pop_value() {
                let edge = se!(ei);
                if let Some(edges) = plain.as_mut() {
                    edges.push(edge);
                } else if PackedStackEdge::fits(edge) {
                    packed.push(PackedStackEdge::pack(edge));
                } else {
                    let mut edges: Vec<StackEdge> = std::mem::take(&mut packed)
                        .into_iter()
                        .map(PackedStackEdge::unpack)
                        .collect();
                    edges.push(edge);
                    plain = Some(edges);
                }
            }
            match plain {
                Some(edges) => CE::from_edges(edges),
                None => CE::from_packed_edges(packed),
            }
        } else {
            let mut edges = Vec::with_capacity(estack.len());
            while let Some(ei) = estack.pop_value() {
                edges.push(se!(ei));
            }
            CE::from_edges(edges)
        };
        comps.push(SplitComponent {
            edges,
            pole_a: pa,
            pole_b: pb,
        });
    }

    comps
}

fn combine_components<CE: ComponentEdges>(
    multi: Vec<SplitComponent<CE>>,
    work: Vec<SplitComponent<CE>>,
    next_virtual: &mut u64,
) -> Vec<SplitComponent<CE>> {
    combine_components_parallel(multi, work, next_virtual)
}

#[cfg(test)]
fn combine_one_component<CE: ComponentEdges>(
    comp: SplitComponent<CE>,
    next_virtual: &mut u64,
) -> Vec<SplitComponent<CE>> {
    let mut parts = split_internal_parallels(comp, next_virtual);
    parts.reverse();
    parts
}

struct CombinedComponentBatch<CE: ComponentEdges> {
    index: usize,
    parts: Vec<SplitComponent<CE>>,
    local_virtuals: u64,
}

fn combine_components_parallel<CE: ComponentEdges>(
    multi: Vec<SplitComponent<CE>>,
    work: Vec<SplitComponent<CE>>,
    next_virtual: &mut u64,
) -> Vec<SplitComponent<CE>> {
    combine_components_with_threads(multi, work, next_virtual, spqr_thread_count())
}

fn combine_components_with_threads<CE: ComponentEdges>(
    multi: Vec<SplitComponent<CE>>,
    mut work: Vec<SplitComponent<CE>>,
    next_virtual: &mut u64,
    threads: usize,
) -> Vec<SplitComponent<CE>> {
    const MIN_PAR_COMBINE_COMPONENTS: usize = 1024;

    let n = work.len();
    let threads = threads.min(n.max(1));
    if threads <= 1 || n < MIN_PAR_COMBINE_COMPONENTS {
        let mut out = multi;
        for mut comp in work.into_iter().rev() {
            if let Some(parts) = split_internal_parallels_in_place(&mut comp, next_virtual) {
                out.extend(parts.into_iter().rev());
            } else {
                out.push(comp);
            }
        }
        return out;
    }

    let chunk = n.div_ceil(threads);
    let local_base = *next_virtual;
    let mut joined = Vec::with_capacity(threads);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (chunk_index, chunk_jobs) in work.chunks_mut(chunk).enumerate() {
            handles.push(scope.spawn(move || {
                // components that did not split stay put, and only real splits need a record
                let mut local_results = Vec::new();
                for (offset, comp) in chunk_jobs.iter_mut().enumerate() {
                    let mut local_next = local_base;
                    if let Some(parts) = split_internal_parallels_in_place(comp, &mut local_next) {
                        local_results.push(CombinedComponentBatch {
                            index: chunk_index * chunk + offset,
                            parts,
                            local_virtuals: local_next - local_base,
                        });
                    }
                }
                local_results
            }));
        }
        for handle in handles {
            joined.push(
                handle
                    .join()
                    .expect("parallel SPQR combine worker panicked"),
            );
        }
    });

    let mut next = *next_virtual;
    let mut extra_parts = 0usize;
    for run in joined.iter_mut().rev() {
        for batch in run.iter_mut().rev() {
            let base = next;
            next = next
                .checked_add(batch.local_virtuals)
                .expect("wide SPQR local virtual id remap overflow");
            extra_parts += batch.parts.len() - 1;
            if base != local_base {
                for comp in &mut batch.parts {
                    comp.edges.map_in_place(|mut edge| {
                        if edge.eid >= local_base {
                            edge.eid = base
                                .checked_add(edge.eid - local_base)
                                .expect("wide SPQR local virtual id remap overflow");
                        }
                        edge
                    });
                }
            }
        }
    }
    *next_virtual = next;

    work.reverse();
    let output_len = n + multi.len() + extra_parts;
    if output_len == n {
        return work;
    }
    work.resize_with(output_len, || SplitComponent {
        edges: CE::default(),
        pole_a: 0,
        pole_b: 0,
    });
    let mut source_end = n;
    let mut output_end = output_len;
    // Sources grow from run to run, so their places in the reversed array go down. Fill backward
    for batch in joined.into_iter().flatten() {
        let source = n - 1 - batch.index;
        for index in (source + 1..source_end).rev() {
            output_end -= 1;
            work.swap(index, output_end);
        }
        for part in batch.parts {
            output_end -= 1;
            work[output_end] = part;
        }
        source_end = source;
    }
    for index in (0..source_end).rev() {
        output_end -= 1;
        work.swap(index, output_end);
    }
    debug_assert_eq!(output_end, multi.len());
    for (slot, comp) in work.iter_mut().zip(multi) {
        *slot = comp;
    }
    work
}

#[cfg(test)]
fn split_internal_parallels<CE: ComponentEdges>(
    mut comp: SplitComponent<CE>,
    next_virtual: &mut u64,
) -> Vec<SplitComponent<CE>> {
    split_internal_parallels_in_place(&mut comp, next_virtual).unwrap_or_else(|| vec![comp])
}

fn split_internal_parallels_in_place<CE: ComponentEdges>(
    comp: &mut SplitComponent<CE>,
    next_virtual: &mut u64,
) -> Option<Vec<SplitComponent<CE>>> {
    if comp.edges.len() <= 2 {
        return None;
    }
    if comp.edges.len() <= 64 {
        let mut verts = [0u64; 3];
        let mut vert_len = 0usize;
        let mut pairs = [(0u64, 0u64, 0usize); 64];
        comp.edges.for_each_indexed(|idx, e| {
            for vertex in [e.src, e.dst] {
                if vert_len < verts.len() && !verts[..vert_len].contains(&vertex) {
                    verts[vert_len] = vertex;
                    vert_len += 1;
                }
            }
            pairs[idx] = (e.src.min(e.dst), e.src.max(e.dst), idx);
        });
        if vert_len <= 2 {
            return None;
        }

        let pair_slice = &mut pairs[..comp.edges.len()];
        // the input index breaks ties like the stable radix sort
        pair_slice.sort_unstable();
        let first_parallel = pair_slice
            .windows(2)
            .position(|w| (w[0].0, w[0].1) == (w[1].0, w[1].1))?;
        return Some(split_internal_parallels_with_order(
            comp,
            next_virtual,
            |index| pair_slice[index].2,
            first_parallel,
        ));
    }

    let mut vertices = [0u64; 3];
    let mut vertex_count = 0usize;
    let mut max_endpoint = 0u64;
    comp.edges.for_each(|e| {
        max_endpoint = max_endpoint.max(e.src).max(e.dst);
        for vertex in [e.src, e.dst] {
            if vertex_count < vertices.len() && !vertices[..vertex_count].contains(&vertex) {
                vertices[vertex_count] = vertex;
                vertex_count += 1;
            }
        }
    });
    if vertex_count <= 2 {
        return None;
    }

    let endpoint_passes = endpoint_radix_passes(max_endpoint);
    if (comp.edges.len() as u64) < U40_MAX {
        split_internal_parallels_sorted_in_place::<PackedU40Column, CE>(
            comp,
            next_virtual,
            endpoint_passes,
        )
    } else {
        split_internal_parallels_sorted_in_place::<Vec<u64>, CE>(
            comp,
            next_virtual,
            endpoint_passes,
        )
    }
}

fn endpoint_radix_passes(max_endpoint: u64) -> usize {
    if max_endpoint <= u32::MAX as u64 {
        2
    } else if max_endpoint <= U40_MAX {
        3
    } else {
        4
    }
}

fn radix_pass_component_indices<C: U64Column, CE: ComponentEdges>(
    comp: &SplitComponent<CE>,
    from: &C,
    to: &mut C,
    shift: u32,
    use_max_endpoint: bool,
) {
    const RADIX: usize = 1 << 16;
    let mut counts = [0usize; RADIX];
    for index in 0..from.len() {
        let edge = comp.edges.get(from.value(index) as usize);
        let endpoint = if use_max_endpoint {
            edge.src.max(edge.dst)
        } else {
            edge.src.min(edge.dst)
        };
        counts[((endpoint >> shift) as usize) & (RADIX - 1)] += 1;
    }
    let mut next = 0usize;
    for count in &mut counts {
        let end = next + *count;
        *count = next;
        next = end;
    }
    for index in 0..from.len() {
        let edge = comp.edges.get(from.value(index) as usize);
        let endpoint = if use_max_endpoint {
            edge.src.max(edge.dst)
        } else {
            edge.src.min(edge.dst)
        };
        let bucket = ((endpoint >> shift) as usize) & (RADIX - 1);
        let output = counts[bucket];
        counts[bucket] += 1;
        to.set_value(output, from.value(index));
    }
}

fn radix_sort_component_indices<C: U64Column, CE: ComponentEdges>(
    comp: &SplitComponent<CE>,
    order: &mut C,
    scratch: &mut C,
    endpoint_passes: usize,
) {
    debug_assert!((2..=4).contains(&endpoint_passes));
    let mut in_order = true;
    for use_max_endpoint in [true, false] {
        for pass in 0..endpoint_passes {
            let shift = (pass * 16) as u32;
            if in_order {
                radix_pass_component_indices(comp, order, scratch, shift, use_max_endpoint);
            } else {
                radix_pass_component_indices(comp, scratch, order, shift, use_max_endpoint);
            }
            in_order = !in_order;
        }
    }
    debug_assert!(in_order);
}

#[cfg(test)]
fn split_internal_parallels_sorted<C: U64Column, CE: ComponentEdges>(
    mut comp: SplitComponent<CE>,
    next_virtual: &mut u64,
    endpoint_passes: usize,
) -> Vec<SplitComponent<CE>> {
    split_internal_parallels_sorted_in_place::<C, CE>(&mut comp, next_virtual, endpoint_passes)
        .unwrap_or_else(|| vec![comp])
}

fn split_internal_parallels_sorted_in_place<C: U64Column, CE: ComponentEdges>(
    comp: &mut SplitComponent<CE>,
    next_virtual: &mut u64,
    endpoint_passes: usize,
) -> Option<Vec<SplitComponent<CE>>> {
    let edge_count = comp.edges.len();
    if edge_count <= 1 {
        return None;
    }
    let mut order = C::filled(edge_count, 0);
    let mut scratch = C::filled(edge_count, 0);
    for index in 0..edge_count {
        order.set_value(index, index as u64);
    }
    radix_sort_component_indices(&comp, &mut order, &mut scratch, endpoint_passes);

    let first = comp.edges.get(order.value(0) as usize);
    let mut previous_pair = (first.src.min(first.dst), first.src.max(first.dst));
    let mut first_parallel = None;
    for index in 1..edge_count {
        let edge = comp.edges.get(order.value(index) as usize);
        let pair = (edge.src.min(edge.dst), edge.src.max(edge.dst));
        if previous_pair == pair {
            first_parallel = Some(index - 1);
            break;
        }
        previous_pair = pair;
    }
    let first_parallel = first_parallel?;

    drop(scratch);
    Some(split_internal_parallels_with_order(
        comp,
        next_virtual,
        |index| order.value(index) as usize,
        first_parallel,
    ))
}

fn split_internal_parallels_with_order<CE: ComponentEdges>(
    comp: &mut SplitComponent<CE>,
    next_virtual: &mut u64,
    edge_index: impl Fn(usize) -> usize,
    first_parallel: usize,
) -> Vec<SplitComponent<CE>> {
    let edge_count = comp.edges.len();
    let mut result: Vec<SplitComponent<CE>> = Vec::new();
    let mut remainder_edges = CE::with_capacity(edge_count);
    for index in 0..first_parallel {
        remainder_edges.push(comp.edges.get(edge_index(index)));
    }
    let mut pos = first_parallel;
    while pos < edge_count {
        let first = comp.edges.get(edge_index(pos));
        let a = first.src.min(first.dst);
        let b = first.src.max(first.dst);
        let mut end = pos + 1;
        while end < edge_count {
            let edge = comp.edges.get(edge_index(end));
            if edge.src.min(edge.dst) != a || edge.src.max(edge.dst) != b {
                break;
            }
            end += 1;
        }
        if end - pos >= 2 {
            let vid = next_virtual_id(next_virtual);
            let mut bond_edges = CE::with_capacity(end - pos + 1);
            for index in pos..end {
                bond_edges.push(comp.edges.get(edge_index(index)));
            }
            bond_edges.push(StackEdge {
                src: a,
                dst: b,
                eid: vid,
            });
            result.push(SplitComponent {
                edges: bond_edges,
                pole_a: a,
                pole_b: b,
            });
            remainder_edges.push(StackEdge {
                src: a,
                dst: b,
                eid: vid,
            });
        } else {
            remainder_edges.push(first);
        }
        pos = end;
    }
    result.push(SplitComponent {
        edges: remainder_edges,
        pole_a: comp.pole_a,
        pole_b: comp.pole_b,
    });
    comp.edges = CE::default();
    result
}

const CLASSIFY_HASH_NODE_BUDGET: usize = 32 * 1024 * 1024;
const CLASSIFY_HASH_NODE_LIMIT: usize = 1024 * 1024;
const DENSE_DEGREE_MASK: u8 = 0b11;
const DENSE_GENERATION_LIMIT: u8 = 0b0011_1111;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ComponentClass {
    Known(SpqrNodeType),
    NeedsDense,
}

fn classify_component_info<CE: ComponentEdges>(
    comp: &SplitComponent<CE>,
    real_edge_count: u64,
) -> (SpqrNodeType, Option<u64>) {
    let mut max_virtual = None;
    if comp.edges.len() <= 64 {
        let mut deg = [(0u64, 0u64); 128];
        let mut deg_len = 0usize;
        comp.edges.for_each(|e| {
            if e.eid >= real_edge_count {
                max_virtual = Some(max_virtual.map_or(e.eid, |value: u64| value.max(e.eid)));
            }
            for node in [e.src, e.dst] {
                if let Some(pos) = deg[..deg_len].iter().position(|&(v, _)| v == node) {
                    deg[pos].1 = deg[pos].1.saturating_add(1);
                } else {
                    deg[deg_len] = (node, 1);
                    deg_len += 1;
                }
            }
        });
        let v = deg_len;
        let e = comp.edges.len();
        if v == 2 && e >= 2 {
            return (SpqrNodeType::P, max_virtual);
        }
        if e == v && e >= 3 && deg[..deg_len].iter().all(|&(_, d)| d == 2) {
            return (SpqrNodeType::S, max_virtual);
        }
        return (SpqrNodeType::R, max_virtual);
    }

    let mut deg = Some(HashMap::<u64, u64>::new());
    let mut high_degree = false;
    for index in 0..comp.edges.len() {
        let edge = comp.edges.get(index);
        if edge.eid >= real_edge_count {
            max_virtual = Some(max_virtual.map_or(edge.eid, |value: u64| value.max(edge.eid)));
        }
        if let Some(degrees) = deg.as_mut() {
            for node in [edge.src, edge.dst] {
                let degree = degrees.entry(node).or_default();
                *degree += 1;
                high_degree |= *degree > 2;
            }
            if high_degree && degrees.len() > 2 {
                deg = None;
            }
        }
    }
    let Some(deg) = deg else {
        return (SpqrNodeType::R, max_virtual);
    };
    let v = deg.len();
    let e = comp.edges.len();
    if v == 2 && e >= 2 {
        return (SpqrNodeType::P, max_virtual);
    }
    if e == v && e >= 3 && deg.values().all(|&d| d == 2) {
        return (SpqrNodeType::S, max_virtual);
    }
    (SpqrNodeType::R, max_virtual)
}

fn classify_component_info_bounded<CE: ComponentEdges>(
    comp: &SplitComponent<CE>,
    real_edge_count: u64,
    hash_node_limit: usize,
) -> (ComponentClass, Option<u64>) {
    if comp.edges.len() <= hash_node_limit / 2 {
        let (node_type, max_virtual) = classify_component_info(comp, real_edge_count);
        return (ComponentClass::Known(node_type), max_virtual);
    }

    let mut max_virtual = None;
    let mut deg = Some(HashMap::<u64, u64>::new());
    let mut high_degree = false;
    let mut needs_dense = false;
    for index in 0..comp.edges.len() {
        let edge = comp.edges.get(index);
        if edge.eid >= real_edge_count {
            max_virtual = Some(max_virtual.map_or(edge.eid, |value: u64| value.max(edge.eid)));
        }
        let mut discard_degrees = false;
        if let Some(degrees) = deg.as_mut() {
            for node in [edge.src, edge.dst] {
                if let Some(degree) = degrees.get_mut(&node) {
                    *degree += 1;
                    high_degree |= *degree > 2;
                } else if high_degree && degrees.len() >= 2 {
                    discard_degrees = true;
                    break;
                } else if degrees.len() == hash_node_limit {
                    needs_dense = true;
                    discard_degrees = true;
                    break;
                } else {
                    degrees.insert(node, 1);
                }
            }
            if high_degree && degrees.len() > 2 {
                discard_degrees = true;
            }
        }
        if discard_degrees {
            deg = None;
        }
    }
    if needs_dense {
        return (ComponentClass::NeedsDense, max_virtual);
    }
    let Some(deg) = deg else {
        return (ComponentClass::Known(SpqrNodeType::R), max_virtual);
    };
    let v = deg.len();
    let e = comp.edges.len();
    if v == 2 && e >= 2 {
        return (ComponentClass::Known(SpqrNodeType::P), max_virtual);
    }
    if e == v && e >= 3 && deg.values().all(|&d| d == 2) {
        return (ComponentClass::Known(SpqrNodeType::S), max_virtual);
    }
    (ComponentClass::Known(SpqrNodeType::R), max_virtual)
}

fn classify_deferred_components<CE: ComponentEdges>(
    comps: &[SplitComponent<CE>],
    node_count: usize,
    deferred: &[usize],
    out: &mut [SpqrNodeType],
) {
    let mut marks = Vec::new();
    marks
        .try_reserve_exact(node_count)
        .expect("cannot allocate dense SPQR classifier");
    marks.resize(node_count, 0u8);

    let mut generation = 1u8;
    for &component_index in deferred {
        if generation > DENSE_GENERATION_LIMIT {
            marks.fill(0);
            generation = 1;
        }
        let stamp = generation << 2;
        let mut nodes = 0usize;
        let mut nodes_not_degree_two = 0usize;
        let comp = &comps[component_index];
        comp.edges.for_each(|edge| {
            for node in [edge.src, edge.dst] {
                let node = node as usize;
                debug_assert!(node < node_count);
                let mark = &mut marks[node];
                if *mark >> 2 != generation {
                    *mark = stamp | 1;
                    nodes += 1;
                    nodes_not_degree_two += 1;
                } else {
                    match *mark & DENSE_DEGREE_MASK {
                        1 => {
                            *mark = stamp | 2;
                            nodes_not_degree_two -= 1;
                        }
                        2 => {
                            *mark = stamp | 3;
                            nodes_not_degree_two += 1;
                        }
                        _ => {}
                    }
                }
            }
        });
        out[component_index] = if nodes == 2 && comp.edges.len() >= 2 {
            SpqrNodeType::P
        } else if comp.edges.len() == nodes && nodes >= 3 && nodes_not_degree_two == 0 {
            SpqrNodeType::S
        } else {
            SpqrNodeType::R
        };
        generation += 1;
    }
}

fn classify_components_parallel<CE: ComponentEdges>(
    comps: &[SplitComponent<CE>],
    node_count: usize,
    real_edge_count: usize,
) -> (Vec<SpqrNodeType>, Option<u64>) {
    const MIN_PAR_COMPONENTS: usize = 4096;
    let n = comps.len();
    let threads = spqr_thread_count().min(n.max(1));
    let hash_node_limit = (CLASSIFY_HASH_NODE_BUDGET / threads).clamp(2, CLASSIFY_HASH_NODE_LIMIT);
    let mut out = vec![SpqrNodeType::R; n];
    let mut deferred = Vec::new();
    let mut max_virtual = None;
    if threads <= 1 || n < MIN_PAR_COMPONENTS {
        for (index, comp) in comps.iter().enumerate() {
            let (classification, component_max) =
                classify_component_info_bounded(comp, real_edge_count as u64, hash_node_limit);
            match classification {
                ComponentClass::Known(node_type) => out[index] = node_type,
                ComponentClass::NeedsDense => deferred.push(index),
            }
            if let Some(value) = component_max {
                max_virtual = Some(max_virtual.map_or(value, |current: u64| current.max(value)));
            }
        }
    } else {
        let chunk = n.div_ceil(threads);
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for (chunk_index, (out_chunk, comp_chunk)) in
                out.chunks_mut(chunk).zip(comps.chunks(chunk)).enumerate()
            {
                let first = chunk_index * chunk;
                handles.push(scope.spawn(move || {
                    let mut local_deferred = Vec::new();
                    let mut local_max = None;
                    for (offset, (dst, comp)) in
                        out_chunk.iter_mut().zip(comp_chunk.iter()).enumerate()
                    {
                        let (classification, component_max) = classify_component_info_bounded(
                            comp,
                            real_edge_count as u64,
                            hash_node_limit,
                        );
                        match classification {
                            ComponentClass::Known(node_type) => *dst = node_type,
                            ComponentClass::NeedsDense => local_deferred.push(first + offset),
                        }
                        if let Some(value) = component_max {
                            local_max =
                                Some(local_max.map_or(value, |current: u64| current.max(value)));
                        }
                    }
                    (local_deferred, local_max)
                }));
            }
            for handle in handles {
                let (local_deferred, local_max) = handle
                    .join()
                    .expect("parallel SPQR classification worker panicked");
                deferred.extend(local_deferred);
                if let Some(value) = local_max {
                    max_virtual =
                        Some(max_virtual.map_or(value, |current: u64| current.max(value)));
                }
            }
        });
    }
    if !deferred.is_empty() {
        classify_deferred_components(comps, node_count, &deferred, &mut out);
    }
    (out, max_virtual)
}

fn merge_same_type_components<CE: ComponentEdges>(
    comps: &mut Vec<SplitComponent<CE>>,
    node_count: usize,
    m: usize,
) -> Vec<SpqrNodeType> {
    let (ctype, max_virtual_eid) = classify_components_parallel(comps, node_count, m);

    let Some(max_virtual_eid) = max_virtual_eid else {
        return compact_components_in_place(comps, ctype);
    };

    let virtual_count = (max_virtual_eid as usize) - m + 1;
    let compact_columns = (comps.len() as u64) < U40_MAX
        && (virtual_count as u64) < U40_MAX
        && (m > u32::MAX as usize
            || (virtual_count as u128) * 6 >= COMPONENT_MERGE_PACKED_MIN_SAVINGS);
    if compact_columns {
        if comps.len() as u64 <= PackedComponentOwners::MAX_COMPONENTS {
            merge_same_type_components_impl::<PackedU40Column, CE, true>(
                comps, m, ctype, virtual_count)
        } else {
            merge_same_type_components_impl::<PackedU40Column, CE, false>(
                comps, m, ctype, virtual_count)
        }
    } else {
        merge_same_type_components_impl::<Vec<u64>, CE, false>(comps, m, ctype, virtual_count)
    }
}

// Each virtual edge id belongs to up to two components, stored as their XOR so one gives the other.
// Ids use 38 bits, bit 38 marks a pair and bit 39 marks empty
struct PackedComponentOwners {
    low: Vec<u32>,
    high: Vec<u8>,
}

impl PackedComponentOwners {
    const MAX_COMPONENTS: u64 = 1u64 << 38;
    const EMPTY: u8 = 128;
    const PAIR: u8 = 64;

    fn empty(len: usize) -> Self {
        Self { low: vec![0; len], high: vec![Self::EMPTY; len] }
    }

    fn record(&mut self, id: usize, owner: u64) -> bool {
        debug_assert!(owner < Self::MAX_COMPONENTS);
        let high = self.high[id];
        if high == Self::EMPTY {
            self.low[id] = owner as u32;
            self.high[id] = (owner >> 32) as u8;
            true
        } else if high & Self::PAIR == 0 {
            self.low[id] ^= owner as u32;
            self.high[id] = high ^ (owner >> 32) as u8 ^ Self::PAIR;
            true
        } else {
            false
        }
    }

    #[inline(always)]
    fn neighbor(&self, id: usize, owner: usize) -> Option<usize> {
        let high = self.high[id];
        (high & Self::PAIR != 0).then(|| {
            (self.low[id] as usize | (usize::from(high & !Self::PAIR) << 32)) ^ owner
        })
    }

    #[inline(always)]
    fn replace_incidence(&mut self, id: usize, old: usize, new: usize) {
        debug_assert!(self.high[id] != Self::EMPTY);
        debug_assert!((old as u64) < Self::MAX_COMPONENTS);
        debug_assert!((new as u64) < Self::MAX_COMPONENTS);
        let changed = old ^ new;
        self.low[id] ^= changed as u32;
        self.high[id] ^= (changed >> 32) as u8;
    }
}

fn merge_same_type_components_impl<
    C: U64Column,
    CE: ComponentEdges,
    const XOR_OWNERS: bool,
>(
    comps: &mut Vec<SplitComponent<CE>>,
    m: usize,
    ctype: Vec<SpqrNodeType>,
    virtual_count: usize,
) -> Vec<SpqrNodeType> {
    let mut comp1 = if XOR_OWNERS {
        C::with_capacity(0)
    } else {
        C::filled(virtual_count, INVALID)
    };
    let mut comp2 = if XOR_OWNERS {
        C::with_capacity(0)
    } else {
        C::filled(virtual_count, INVALID)
    };
    let mut owners = PackedComponentOwners::empty(
        if XOR_OWNERS { virtual_count } else { 0 });
    let mut more_than_two = false;

    for (ci, comp) in comps.iter().enumerate() {
        comp.edges.for_each(|e| {
            if (e.eid as usize) >= m {
                let idx = (e.eid as usize) - m;
                if XOR_OWNERS {
                    more_than_two |= !owners.record(idx, ci as u64);
                } else if comp1.value(idx) == INVALID {
                    comp1.set_value(idx, ci as u64);
                } else {
                    comp2.set_value(idx, ci as u64);
                }
            }
        });
    }
    if XOR_OWNERS && more_than_two {
        drop(owners);
        return merge_same_type_components_impl::<C, CE, false>(
            comps, m, ctype, virtual_count);
    }

    let mut visited = vec![false; comps.len()];

    for i in 0..comps.len() {
        visited[i] = true;
        if comps[i].edges.is_empty() {
            continue;
        }

        let ti = ctype[i];
        if ti != SpqrNodeType::P && ti != SpqrNodeType::S {
            continue;
        }

        let mut ei = 0;
        while ei < comps[i].edges.len() {
            let eid = comps[i].edges.get(ei).eid;
            if (eid as usize) < m {
                ei += 1;
                continue;
            }
            let vidx = (eid as usize) - m;
            if vidx >= virtual_count {
                ei += 1;
                continue;
            }

            let j = if XOR_OWNERS {
                match owners.neighbor(vidx, i) {
                    Some(owner) if !visited[owner] => owner,
                    _ => {
                        ei += 1;
                        continue;
                    }
                }
            } else {
                let c1 = comp1.value(vidx);
                let c2 = comp2.value(vidx);
                let j = match (c1, c2) {
                    (a, b)
                        if a != INVALID && b != INVALID && a as usize == i && !visited[b as usize] =>
                    {
                        b as usize
                    }
                    (a, b)
                        if a != INVALID && b != INVALID && b as usize == i && !visited[a as usize] =>
                    {
                        a as usize
                    }
                    _ => {
                        ei += 1;
                        continue;
                    }
                };
                j
            };

            if comps[j].edges.is_empty() || ctype[j] != ti {
                ei += 1;
                continue;
            }

            visited[j] = true;

            let mut j_edges = std::mem::take(&mut comps[j].edges);
            j_edges.retain(|e| e.eid != eid);

            j_edges.for_each(|e| {
                if (e.eid as usize) >= m {
                    let idx = (e.eid as usize) - m;
                    if idx < virtual_count {
                        if XOR_OWNERS {
                            // once per edge end, and two equal owners cancel out in the XOR
                            owners.replace_incidence(idx, j, i);
                        } else {
                            if comp1.value(idx) == j as u64 {
                                comp1.set_value(idx, i as u64);
                            }
                            if comp2.value(idx) == j as u64 {
                                comp2.set_value(idx, i as u64);
                            }
                        }
                    }
                }
            });

            comps[i].edges.swap_remove(ei);
            comps[i].edges.append(&mut j_edges);
        }
    }

    drop(owners);
    drop(comp1);
    drop(comp2);
    drop(visited);
    compact_components_in_place(comps, ctype)
}

fn compact_components_in_place<CE: ComponentEdges>(
    comps: &mut Vec<SplitComponent<CE>>,
    ctype: Vec<SpqrNodeType>,
) -> Vec<SpqrNodeType> {
    debug_assert_eq!(comps.len(), ctype.len());
    let mut new_types = Vec::with_capacity(comps.len());
    let mut types = ctype.into_iter();
    // keep the same buffer, because a new full copy would cost tens of GiB on huge inputs
    comps.retain_mut(|comp| {
        let ty = types.next().expect("missing SPQR component type");
        if comp.edges.is_empty() {
            return false;
        }
        comp.edges.compact();
        new_types.push(ty);
        true
    });
    let capacity = comps.capacity();
    let excess_bytes = capacity
        .saturating_sub(comps.len())
        .saturating_mul(std::mem::size_of::<SplitComponent<CE>>());
    // free a mostly empty tail before building the final tree. Normal cases keep the buffer
    if comps.len() <= capacity / 2 && excess_bytes >= 256 << 20 {
        comps.shrink_to_fit();
    }
    new_types
}

fn assemble_spqr_tree<CE: ComponentEdges>(
    node_count: usize,
    edge_count: usize,
    components: Vec<SplitComponent<CE>>,
    component_types: Vec<SpqrNodeType>,
    next_virtual: u64,
    track_edge_mapping: bool,
) -> SpqrTree {
    let skeleton_edges = components
        .iter()
        .try_fold(0usize, |total, component| {
            total.checked_add(component.edges.len())
        })
        .expect("too many SPQR skeleton edges");
    assemble_counted_spqr_tree(
        node_count,
        edge_count,
        components,
        component_types,
        next_virtual,
        track_edge_mapping,
        skeleton_edges,
    )
}

fn assemble_counted_spqr_tree<CE: ComponentEdges>(
    node_count: usize,
    edge_count: usize,
    components: Vec<SplitComponent<CE>>,
    component_types: Vec<SpqrNodeType>,
    next_virtual: u64,
    track_edge_mapping: bool,
    skeleton_edges: usize,
) -> SpqrTree {
    if (node_count <= u32::MAX as usize && edge_count <= u32::MAX as usize)
        || components.len() as u64 >= U40_MAX
    {
        if track_edge_mapping {
            assemble_counted_spqr_tree_impl::<Vec<u64>, Vec<SkeletonEdge>, Vec<NodeId>, true, true, CE>(
                node_count,
                edge_count,
                components,
                component_types,
                next_virtual,
                skeleton_edges,
                None,
            )
            .into_tree()
        } else {
            assemble_counted_spqr_tree_impl::<Vec<u64>, Vec<SkeletonEdge>, Vec<NodeId>, false, true, CE>(
                node_count,
                edge_count,
                components,
                component_types,
                next_virtual,
                skeleton_edges,
                None,
            )
            .into_tree()
        }
    } else if track_edge_mapping {
        assemble_counted_spqr_tree_impl::<PackedU40Column, Vec<SkeletonEdge>, Vec<NodeId>, true, true, CE>(
            node_count,
            edge_count,
            components,
            component_types,
            next_virtual,
            skeleton_edges,
            None,
        )
        .into_tree()
    } else {
        assemble_counted_spqr_tree_impl::<PackedU40Column, Vec<SkeletonEdge>, Vec<NodeId>, false, true, CE>(
            node_count,
            edge_count,
            components,
            component_types,
            next_virtual,
            skeleton_edges,
            None,
        )
        .into_tree()
    }
}

fn compact_payload_saves_enough(
    edge_count: usize,
    skeleton_edges: usize,
    next_virtual: u64,
) -> bool {
    let virtual_ids = next_virtual.saturating_sub(edge_count as u64) as u128;
    let plain = 48u128 * skeleton_edges as u128;
    let packed = 16u128 * skeleton_edges as u128 + 20u128 * virtual_ids;
    plain.saturating_sub(packed) >= PAYLOAD_SKELETON_MIN_SAVINGS
}

fn assemble_spqr_payload_tree<CE: ComponentEdges>(
    node_count: usize,
    edge_count: usize,
    components: Vec<SplitComponent<CE>>,
    component_types: Vec<SpqrNodeType>,
    next_virtual: u64,
) -> SpqrPayloadTree {
    let skeleton_edges = components
        .iter()
        .try_fold(0usize, |total, component| {
            total.checked_add(component.edges.len())
        })
        .expect("too many SPQR skeleton edges");
    const U40_MAX_USIZE: usize = U40_MAX as usize;
    const PACKED_LIMIT: usize = U40_MAX_USIZE - 1;
    if node_count < PACKED_LIMIT
        && edge_count < PACKED_LIMIT
        && components.len() < PACKED_LIMIT
        && skeleton_edges < PACKED_LIMIT
        && skeleton_edges >= PAYLOAD_SKELETON_PACK_MIN
        && compact_payload_saves_enough(edge_count, skeleton_edges, next_virtual)
        && next_virtual < U40_MAX
    {
        assemble_spqr_tree_impl::<PackedU40Column, PackedSkeletonEdges, PackedU40Column, false, false, CE>(
            node_count,
            edge_count,
            components,
            component_types,
            next_virtual,
        )
        .into_payload_tree()
    } else {
        assemble_spqr_tree_impl::<Vec<u64>, Vec<SkeletonEdge>, Vec<NodeId>, false, false, CE>(
            node_count,
            edge_count,
            components,
            component_types,
            next_virtual,
        )
        .into_payload_tree()
    }
}

const INLINE_SKELETON_EDGES: usize = 4;
const INLINE_SKELETON_NODES: usize = 2 * INLINE_SKELETON_EDGES + 2;

#[inline(always)]
fn inline_local_node<M: NodeMappingStorage>(
    node: u64,
    originals: &mut [u64; INLINE_SKELETON_NODES],
    mapping: &mut M,
    count: &mut u64,
) -> u64 {
    let len = *count as usize;
    if let Some(index) = originals[..len].iter().position(|&original| original == node) {
        return index as u64;
    }
    originals[len] = node;
    *count += 1;
    mapping.push_node(NodeId(node));
    len as u64
}

#[inline(always)]
fn local_node<C: U64Column, M: NodeMappingStorage, const ABSOLUTE: bool>(
    node: u64,
    local: &mut C,
    mapping_start: usize,
    mapping: &mut M,
    node_count: &mut u64,
) -> u64 {
    let index = node as usize;
    if index < local.len() {
        let candidate = local.value(index);
        if ABSOLUTE {
            // positions are stored plus one, so zero means fresh, and they also mark the current component
            if candidate > mapping_start as u64 {
                return candidate - mapping_start as u64 - 1;
            }
        } else {
            // Keep relative indices when the full mapping may not fit. The inverse map catches stale entries
            if candidate < *node_count
                && mapping.node(mapping_start + candidate as usize) == NodeId(node)
            {
                return candidate;
            }
        }
    }
    let result = *node_count;
    *node_count += 1;
    if index < local.len() {
        let cached = if ABSOLUTE {
            mapping_start as u64 + result + 1
        } else {
            result
        };
        local.set_value(index, cached);
    }
    mapping.push_node(NodeId(node));
    result
}

fn absolute_mapping_indices_fit<C: U64Column>(edges: usize, components: usize) -> bool {
    // each component adds two poles plus two endpoints per edge
    2 * (edges as u128 + components as u128) < C::VALUE_LIMIT as u128
}

#[cfg(test)]
thread_local! {
    static FORCE_RELATIVE_SKELETON_MAPPING: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Lets tests reach the relative mapping cache without 2^39 skeleton edges.
#[inline(always)]
fn relative_skeleton_mapping_forced() -> bool {
    #[cfg(test)]
    {
        FORCE_RELATIVE_SKELETON_MAPPING.with(|forced| forced.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

fn peel_component_tree<C: U64Column>(
    num_nodes: usize,
    pair_count: usize,
    first_tree: &C,
    second_tree: &C,
    parents: &mut [TreeNodeId],
) -> Option<(C, C)> {
    peel_component_tree_with_min_nodes(
        num_nodes,
        pair_count,
        first_tree,
        second_tree,
        parents,
        TREE_PEEL_MIN_NODES,
    )
}

fn peel_component_tree_with_min_nodes<C: U64Column>(
    num_nodes: usize,
    pair_count: usize,
    first_tree: &C,
    second_tree: &C,
    parents: &mut [TreeNodeId],
    min_nodes: usize,
) -> Option<(C, C)> {
    if num_nodes < min_nodes
        || num_nodes >= U40_MAX as usize
        || pair_count.checked_add(1) != Some(num_nodes)
    {
        return None;
    }

    parents.fill(TreeNodeId(0));
    let mut degree = C::filled(num_nodes, 0);
    for pair in 0..second_tree.len() {
        if second_tree.value(pair) == INVALID {
            continue;
        }
        let first = first_tree.value(pair) as usize;
        let second = second_tree.value(pair) as usize;
        if first >= num_nodes || second >= num_nodes || first == second {
            parents.fill(TreeNodeId::INVALID);
            return None;
        }
        let Some(first_degree) = degree.value(first).checked_add(1) else {
            parents.fill(TreeNodeId::INVALID);
            return None;
        };
        let Some(second_degree) = degree.value(second).checked_add(1) else {
            parents.fill(TreeNodeId::INVALID);
            return None;
        };
        degree.set_value(first, first_degree);
        degree.set_value(second, second_degree);
        parents[first].0 ^= second as u64;
        parents[second].0 ^= first as u64;
    }

    let mut leaves = C::with_capacity(num_nodes.min(1 << 20));
    for node in 1..num_nodes {
        if degree.value(node) == 1 {
            leaves.push_value(node as u64);
        }
    }

    let mut removed = 0usize;
    while let Some(node) = leaves.pop_value() {
        let node = node as usize;
        if node >= num_nodes || degree.value(node) != 1 {
            parents.fill(TreeNodeId::INVALID);
            return None;
        }
        let parent = parents[node].0 as usize;
        if parent >= num_nodes || parent == node {
            parents.fill(TreeNodeId::INVALID);
            return None;
        }
        let parent_degree = degree.value(parent);
        if parent_degree == 0 {
            parents.fill(TreeNodeId::INVALID);
            return None;
        }
        degree.set_value(node, 0);
        degree.set_value(parent, parent_degree - 1);
        parents[parent].0 ^= node as u64;
        parents[node] = TreeNodeId(parent as u64);
        removed += 1;
        if parent != 0 && parent_degree == 2 {
            leaves.push_value(parent as u64);
        }
    }

    if removed != pair_count || degree.value(0) != 0 {
        parents.fill(TreeNodeId::INVALID);
        return None;
    }
    parents[0] = TreeNodeId::INVALID;
    Some((degree, leaves))
}

fn assemble_spqr_tree_impl<
    C: U64Column + PayloadPairColumn,
    E: SkeletonEdgeStorage,
    M: NodeMappingStorage,
    const TRACK_EDGE_MAPPING: bool,
    const TRACK_MIN_REAL: bool,
    CE: ComponentEdges,
>(
    node_count: usize,
    edge_count: usize,
    components: Vec<SplitComponent<CE>>,
    component_types: Vec<SpqrNodeType>,
    next_virtual: u64,
) -> AssembledSpqrTree<E, M> {
    let (skeleton_edges, last_dense) = components
        .iter()
        .enumerate()
        .try_fold((0usize, None), |(total, last_dense), (index, component)| {
            let count = component.edges.len();
            let last_dense = if E::INLINE_SMALL_MAPPING && count > INLINE_SKELETON_EDGES {
                Some(index)
            } else {
                last_dense
            };
            total.checked_add(count).map(|total| (total, last_dense))
        })
        .expect("too many SPQR skeleton edges");
    assemble_counted_spqr_tree_impl::<C, E, M, TRACK_EDGE_MAPPING, TRACK_MIN_REAL, CE>(
        node_count,
        edge_count,
        components,
        component_types,
        next_virtual,
        skeleton_edges,
        last_dense,
    )
}

/// Same assembly, for a caller that already counted the component rows, so they are not walked twice.
fn assemble_counted_spqr_tree_impl<
    C: U64Column + PayloadPairColumn,
    E: SkeletonEdgeStorage,
    M: NodeMappingStorage,
    const TRACK_EDGE_MAPPING: bool,
    const TRACK_MIN_REAL: bool,
    CE: ComponentEdges,
>(
    node_count: usize,
    edge_count: usize,
    components: Vec<SplitComponent<CE>>,
    component_types: Vec<SpqrNodeType>,
    next_virtual: u64,
    skeleton_edges: usize,
    last_dense: Option<usize>,
) -> AssembledSpqrTree<E, M> {
    let m = edge_count;
    let base = m as u64;

    debug_assert_eq!(
        Some(skeleton_edges),
        components.iter().try_fold(0usize, |total, component| {
            total.checked_add(component.edges.len())
        })
    );
    assert_eq!(component_types.len(), components.len());
    let mut builder = SpqrTreeBuilder::<E, M, TRACK_EDGE_MAPPING, TRACK_MIN_REAL>::new(
        m,
        component_types,
        skeleton_edges,
    );
    let absolute = absolute_mapping_indices_fit::<C>(skeleton_edges, components.len())
        && !relative_skeleton_mapping_forced();
    macro_rules! append_component {
        ($comp:ident, $lookup:ident) => {{
            let mut component_nodes = 0;
            $lookup($comp.pole_a, &mut builder.node_mapping, &mut component_nodes);
            $lookup($comp.pole_b, &mut builder.node_mapping, &mut component_nodes);
            let tid = builder.begin_node();
            $comp.edges.for_each(|edge| {
                let src = $lookup(edge.src, &mut builder.node_mapping, &mut component_nodes);
                let dst = $lookup(edge.dst, &mut builder.node_mapping, &mut component_nodes);
                let is_real = (edge.eid as usize) < m;
                builder.push_edge(
                    tid,
                    SkeletonEdge {
                        src: NodeId(src),
                        dst: NodeId(dst),
                        real_edge: if is_real { EdgeId(edge.eid) } else { EdgeId::INVALID },
                        virtual_id: if is_real { INVALID } else { edge.eid },
                        twin_tree_node: TreeNodeId::INVALID,
                        twin_edge_idx: INVALID,
                    },
                );
            });
            builder.finish_node(tid, component_nodes);
        }};
    }
    macro_rules! append_components {
        ($absolute:literal) => {{
            if E::INLINE_SMALL_MAPPING {
                // Small skeletons (at most ten ends) use a stack array. Bigger ones share one big array
                let mut dense_local = None;
                let mut originals = [0; INLINE_SKELETON_NODES];
                for (index, comp) in components.into_iter().enumerate() {
                    if comp.edges.len() <= INLINE_SKELETON_EDGES {
                        let mut lookup = |node, mapping: &mut M, count: &mut u64| {
                            inline_local_node(node, &mut originals, mapping, count)
                        };
                        append_component!(comp, lookup);
                    } else {
                        let dense = dense_local.get_or_insert_with(|| C::filled(node_count, 0));
                        let start = builder.node_mapping.node_count();
                        let mut lookup = |node, mapping: &mut M, count: &mut u64| {
                            local_node::<C, M, $absolute>(node, dense, start, mapping, count)
                        };
                        append_component!(comp, lookup);
                        if Some(index) == last_dense {
                            dense_local = None;
                        }
                    }
                }
            } else {
                let mut dense_local = C::filled(node_count, 0);

                for comp in components {
                    let mut component_nodes = 0;
                    let mapping_start = builder.node_mapping.node_count();
                    local_node::<C, M, $absolute>(
                        comp.pole_a,
                        &mut dense_local,
                        mapping_start,
                        &mut builder.node_mapping,
                        &mut component_nodes,
                    );
                    local_node::<C, M, $absolute>(
                        comp.pole_b,
                        &mut dense_local,
                        mapping_start,
                        &mut builder.node_mapping,
                        &mut component_nodes,
                    );
                    let tid = builder.begin_node();
                    comp.edges.for_each(|edge| {
                        let ls_val = local_node::<C, M, $absolute>(
                            edge.src,
                            &mut dense_local,
                            mapping_start,
                            &mut builder.node_mapping,
                            &mut component_nodes,
                        );
                        let ld_val = local_node::<C, M, $absolute>(
                            edge.dst,
                            &mut dense_local,
                            mapping_start,
                            &mut builder.node_mapping,
                            &mut component_nodes,
                        );
                        let ls = NodeId(ls_val);
                        let ld = NodeId(ld_val);
                        let is_real = (edge.eid as usize) < m;
                        builder.push_edge(
                            tid,
                            SkeletonEdge {
                                src: ls,
                                dst: ld,
                                real_edge: if is_real {
                                    EdgeId(edge.eid)
                                } else {
                                    EdgeId::INVALID
                                },
                                virtual_id: if is_real { INVALID } else { edge.eid },
                                twin_tree_node: TreeNodeId::INVALID,
                                twin_edge_idx: INVALID,
                            },
                        );
                    });
                    builder.finish_node(tid, component_nodes);
                }

                drop(dense_local);
            }
        }};
    }
    if absolute {
        append_components!(true);
    } else {
        append_components!(false);
    }

    let num_nodes = builder.num_nodes();
    if num_nodes == 0 {
        return builder.finalize_empty();
    }

    let num_virtual = next_virtual.saturating_sub(base) as usize;
    let mut first_tree = C::filled(num_virtual, INVALID);
    let mut first_edge = C::filled(num_virtual, INVALID);
    let mut second_tree = C::filled(num_virtual, INVALID);
    let mut second_edge = C::filled(num_virtual, INVALID);

    for ti in 0..num_nodes {
        for ei in 0..builder.skeleton_edges_len(TreeNodeId(ti as u64)) {
            let vid = builder.skeleton_edge(TreeNodeId(ti as u64), ei).virtual_id;
            if vid == INVALID {
                continue;
            }
            assert!(vid >= base, "virtual_id {} < base {}", vid, base);
            let idx = (vid - base) as usize;
            assert!(idx < num_virtual, "virtual_id {} out of range", vid);
            let tj = first_tree.value(idx);
            if tj != INVALID {
                assert_eq!(
                    second_tree.value(idx),
                    INVALID,
                    "virtual edge appears more than twice"
                );
                let ej = first_edge.value(idx);
                let ta = TreeNodeId(ti as u64);
                let tb = TreeNodeId(tj);
                second_tree.set_value(idx, ti as u64);
                second_edge.set_value(idx, ei as u64);
                builder.pair_virtual(tb, ej as usize, ta, ei);
            } else {
                first_tree.set_value(idx, ti as u64);
                first_edge.set_value(idx, ei as u64);
            }
        }
    }

    let mut pair_count = 0usize;
    for idx in 0..num_virtual {
        if first_tree.value(idx) != INVALID && second_tree.value(idx) == INVALID {
            let tree_node = TreeNodeId(first_tree.value(idx));
            let edge_index = first_edge.value(idx) as usize;
            builder.clear_virtual(tree_node, edge_index);
        } else if second_tree.value(idx) != INVALID {
            assert_ne!(first_tree.value(idx), INVALID);
            pair_count += 1;
        }
    }

    let root = TreeNodeId(0);
    let peeled = peel_component_tree(
        num_nodes,
        pair_count,
        &first_tree,
        &second_tree,
        &mut builder.node_parents,
    );
    if peeled.is_none() {
        let mut tree_adj_count = C::filled(num_nodes, 0);
        for pair in 0..num_virtual {
            let second = second_tree.value(pair);
            if second == INVALID {
                continue;
            }
            let first = first_tree.value(pair) as usize;
            tree_adj_count.set_value(first, tree_adj_count.value(first) + 1);
            tree_adj_count.set_value(second as usize, tree_adj_count.value(second as usize) + 1);
        }
        let mut tree_adj_offsets: Vec<u64> = vec![0; num_nodes + 1];
        for i in 0..num_nodes {
            tree_adj_offsets[i + 1] = tree_adj_offsets[i] + tree_adj_count.value(i);
        }
        let tree_adj_total = tree_adj_offsets[num_nodes] as usize;
        let mut tree_adj_flat = C::filled(tree_adj_total, INVALID);
        let mut tree_adj_write = C::with_capacity(num_nodes);
        for &offset in &tree_adj_offsets[..num_nodes] {
            tree_adj_write.push_value(offset);
        }
        for pair in 0..num_virtual {
            if second_tree.value(pair) == INVALID {
                continue;
            }
            let first = first_tree.value(pair) as usize;
            let second = second_tree.value(pair) as usize;
            assert!(first != second);
            tree_adj_flat.set_value(tree_adj_write.value(first) as usize, second as u64);
            tree_adj_write.set_value(first, tree_adj_write.value(first) + 1);
            tree_adj_flat.set_value(tree_adj_write.value(second) as usize, first as u64);
            tree_adj_write.set_value(second, tree_adj_write.value(second) + 1);
        }
        drop(tree_adj_write);
        drop(tree_adj_count);

        let parents = &mut builder.node_parents;
        let mut st = vec![root];
        parents[0] = root;
        while let Some(v) = st.pop() {
            for idx in tree_adj_offsets[v.idx()] as usize..tree_adj_offsets[v.idx() + 1] as usize {
                let u = TreeNodeId(tree_adj_flat.value(idx));
                if parents[u.idx()].is_valid() {
                    continue;
                }
                parents[u.idx()] = v;
                st.push(u);
            }
        }
        drop(st);
        drop(tree_adj_flat);
        drop(tree_adj_offsets);

        for parent in parents.iter_mut() {
            if !parent.is_valid() {
                *parent = root;
            }
        }
        parents[0] = TreeNodeId::INVALID;
    }

    let payload_pairs =
        C::into_payload_pairs(base, first_tree, first_edge, second_tree, second_edge);
    let (mut children_count, mut children_write) = match peeled {
        Some((counts, mut scratch)) => {
            scratch.clear_values();
            (counts, scratch)
        }
        None => (C::filled(num_nodes, 0), C::with_capacity(num_nodes)),
    };
    for &parent in &builder.node_parents {
        if parent.is_valid() {
            let index = parent.idx();
            children_count.set_value(index, children_count.value(index) + 1);
        }
    }
    let mut children_offsets: Vec<u64> = vec![0; num_nodes + 1];
    for i in 0..num_nodes {
        children_offsets[i + 1] = children_offsets[i] + children_count.value(i);
        children_write.push_value(children_offsets[i]);
    }
    drop(children_count);
    let mut children_flat: Vec<TreeNodeId> =
        vec![TreeNodeId::INVALID; children_offsets[num_nodes] as usize];
    for (node, &parent) in builder.node_parents.iter().enumerate() {
        if parent.is_valid() {
            let index = parent.idx();
            children_flat[children_write.value(index) as usize] = TreeNodeId(node as u64);
            children_write.set_value(index, children_write.value(index) + 1);
        }
    }

    builder.finalize_with_children(root, children_offsets, children_flat, payload_pairs)
}

#[inline]
fn mix64(state: u64, x: u64) -> u64 {
    let mut h = state ^ x;
    h = h.wrapping_mul(0x100000001b3);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc2b2ae3d27d4eb4f);
    h ^= h >> 29;
    h
}

/// Rotates big skeleton records by swapping whole blocks, and a short rest uses memmove.
fn rotate_skeleton_edges_left(mut edges: &mut [SkeletonEdge], mut mid: usize) {
    const SCRATCH_EDGES: usize = 64 * 1024 / std::mem::size_of::<SkeletonEdge>();
    debug_assert!(mid <= edges.len());
    while mid != 0 && mid != edges.len() {
        let right = edges.len() - mid;
        if mid.min(right) <= SCRATCH_EDGES {
            if mid <= right {
                let saved = edges[..mid].to_vec();
                edges.copy_within(mid.., 0);
                edges[right..].copy_from_slice(&saved);
            } else {
                let saved = edges[mid..].to_vec();
                edges.copy_within(..mid, right);
                edges[..right].copy_from_slice(&saved);
            }
            return;
        }
        let (left_edges, right_edges) = edges.split_at_mut(mid);
        if mid <= right {
            left_edges.swap_with_slice(&mut right_edges[..mid]);
            // the first `mid` records are done, so rotate the rest
            edges = &mut edges[mid..];
        } else {
            left_edges[mid - right..].swap_with_slice(right_edges);
            // the last `right` records are done. Rotate the rest
            edges = &mut edges[..mid];
            mid -= right;
        }
    }
}

fn swap_skeleton_csr_first_with(edges: &mut [SkeletonEdge], offsets: &mut [u64], root: usize) {
    let first_len = offsets[1] as usize;
    let root_start = offsets[root] as usize;
    let root_end = offsets[root + 1] as usize;
    let root_len = root_end - root_start;
    if first_len == root_len {
        crate::swap_csr_first_with(edges, offsets, root);
        return;
    }

    let common = first_len.min(root_len);
    let (before_root, root_and_after) = edges.split_at_mut(root_start);
    before_root[..common].swap_with_slice(&mut root_and_after[..common]);
    let remaining = &mut edges[common..root_end];
    if first_len < root_len {
        let shift = root_len - first_len;
        let mid = remaining.len() - shift;
        rotate_skeleton_edges_left(remaining, mid);
        for offset in &mut offsets[1..=root] {
            *offset += shift as u64;
        }
    } else {
        let shift = first_len - root_len;
        rotate_skeleton_edges_left(remaining, shift);
        for offset in &mut offsets[1..=root] {
            *offset -= shift as u64;
        }
    }
}

/// Marks a twin slot that points at a skipped edge header. Real indexes never use bit 63.
const MERGED_TWIN_SKIP_TAG: u64 = 1 << 63;

/// Local index of edge `edge` of node `node` after `rebuild_with_merges`, or `None` if it was dropped.
#[inline]
fn merged_twin_edge_idx(
    offsets: &[u64],
    slots: &[u64],
    skipped: &[u64],
    node: usize,
    edge: u64,
) -> Option<u64> {
    let start = offsets[node] as usize;
    let end = offsets[node + 1] as usize;
    if edge >= end.saturating_sub(start) as u64 {
        return None;
    }
    let slot = slots[node];
    if slot & MERGED_TWIN_SKIP_TAG == 0 {
        return Some(slot + edge);
    }
    let header = (slot & !MERGED_TWIN_SKIP_TAG) as usize;
    let count = skipped[header + 1] as usize;
    match skipped[header + 2..header + 2 + count].binary_search(&edge) {
        Ok(_) => None,
        Err(before) => Some(skipped[header] + (edge - before as u64)),
    }
}

/// Group value for a new node made of one old node, which keeps its numbering.
const UNGROUPED_VERTICES: u64 = u64::MAX;

/// True if `originals` has a vertex twice. Long lists are sorted in a reused buffer.
fn has_repeated_original(originals: &[NodeId], scratch: &mut Vec<u64>) -> bool {
    if originals.len() <= 16 {
        return (1..originals.len()).any(|j| originals[..j].contains(&originals[j]));
    }
    if originals.windows(2).all(|pair| pair[0] < pair[1]) {
        return false;
    }
    scratch.clear();
    scratch.extend(originals.iter().map(|v| v.0));
    scratch.sort_unstable();
    scratch.windows(2).any(|pair| pair[0] == pair[1])
}

impl SpqrTree {
    pub fn canonicalize_skeleton_node_order(&mut self) {
        let n = self.len();
        if n == 0 {
            return;
        }
        for tn in 0..n {
            let nm_s = self.node_mapping_offsets[tn] as usize;
            let nm_e = self.node_mapping_offsets[tn + 1] as usize;
            let k = nm_e - nm_s;
            if k <= 1 {
                continue;
            }
            let mut perm: Vec<u64> = (0..k as u64).collect();
            perm.sort_by_key(|&old_local| self.node_mapping[nm_s + old_local as usize].0);
            let mut inv = vec![0u64; k];
            for new_local in 0..k {
                inv[perm[new_local] as usize] = new_local as u64;
            }
            if (0..k).all(|i| perm[i] == i as u64) {
                continue;
            }
            let new_nm: Vec<NodeId> = (0..k)
                .map(|new_local| self.node_mapping[nm_s + perm[new_local] as usize])
                .collect();
            self.node_mapping[nm_s..(nm_s + k)].copy_from_slice(&new_nm[..k]);
            let s = self.skeleton_offsets[tn] as usize;
            let e = self.skeleton_offsets[tn + 1] as usize;
            for i in s..e {
                let edge = &mut self.skeleton_edges[i];
                edge.src = NodeId(inv[edge.src.0 as usize]);
                edge.dst = NodeId(inv[edge.dst.0 as usize]);
            }
        }
    }

    pub fn canonicalize_skeleton_edge_orientation(&mut self) {
        for edge in &mut self.skeleton_edges {
            if edge.src.0 > edge.dst.0 {
                std::mem::swap(&mut edge.src, &mut edge.dst);
            }
        }
    }

    pub fn move_root_to_zero(&mut self) {
        let n = self.len();
        if n == 0 {
            return;
        }
        let r = self.root.idx();
        if r == 0 {
            return;
        }
        self.node_types.swap(0, r);
        self.skeleton_num_nodes.swap(0, r);
        if self.min_real_per_node.len() == n {
            self.min_real_per_node.swap(0, r);
        }

        crate::swap_csr_first_with(&mut self.node_mapping, &mut self.node_mapping_offsets, r);
        swap_skeleton_csr_first_with(&mut self.skeleton_edges, &mut self.skeleton_offsets, r);
        crate::swap_csr_first_with(&mut self.children, &mut self.children_offsets, r);

        self.node_parents.swap(0, r);
        for p in &mut self.node_parents {
            if !p.is_valid() {
                continue;
            }
            let pi = p.idx();
            if pi == 0 {
                *p = TreeNodeId(r as u64);
            } else if pi == r {
                *p = TreeNodeId(0);
            }
        }

        for c in &mut self.children {
            if !c.is_valid() {
                continue;
            }
            let ci = c.idx();
            if ci == 0 {
                *c = TreeNodeId(r as u64);
            } else if ci == r {
                *c = TreeNodeId(0);
            }
        }

        for e in &mut self.skeleton_edges {
            if !e.twin_tree_node.is_valid() {
                continue;
            }
            let ti = e.twin_tree_node.idx();
            if ti == 0 {
                e.twin_tree_node = TreeNodeId(r as u64);
            } else if ti == r {
                e.twin_tree_node = TreeNodeId(0);
            }
        }

        for tn in &mut self.edge_to_tree_node {
            if !tn.is_valid() {
                continue;
            }
            let ti = tn.idx();
            if ti == 0 {
                *tn = TreeNodeId(r as u64);
            } else if ti == r {
                *tn = TreeNodeId(0);
            }
        }

        self.root = TreeNodeId(0);
    }

    pub fn recompute_min_real_per_node(&mut self) {
        let n = self.len();
        self.min_real_per_node = vec![u64::MAX; n];
        for tn in 0..n {
            let s = self.skeleton_offsets[tn] as usize;
            let e = self.skeleton_offsets[tn + 1] as usize;
            let mut local_min = u64::MAX;
            for i in s..e {
                let re = self.skeleton_edges[i].real_edge;
                if re.is_valid() && re.0 < local_min {
                    local_min = re.0;
                }
            }
            self.min_real_per_node[tn] = local_min;
        }
    }

    fn reroot(&mut self, new_root: TreeNodeId) {
        let n = self.len();
        let mut current = new_root;
        let mut parent = TreeNodeId::INVALID;
        loop {
            let old_parent = self.node_parents[current.idx()];
            self.node_parents[current.idx()] = parent;
            if !old_parent.is_valid() || old_parent == current {
                break;
            }
            parent = current;
            current = old_parent;
        }
        self.root = new_root;

        let mut write = vec![0u64; n];
        for tn in 0..n {
            let parent = self.node_parents[tn];
            if parent.is_valid() {
                write[parent.idx()] += 1;
            }
        }
        self.children_offsets.resize(n + 1, 0);
        self.children_offsets[0] = 0;
        for i in 0..n {
            self.children_offsets[i + 1] = self.children_offsets[i] + write[i];
        }
        self.children
            .resize(self.children_offsets[n] as usize, TreeNodeId::INVALID);
        write.copy_from_slice(&self.children_offsets[..n]);
        for tn in 0..n {
            let parent = self.node_parents[tn];
            if parent.is_valid() {
                self.children[write[parent.idx()] as usize] = TreeNodeId(tn as u64);
                write[parent.idx()] += 1;
            }
        }
    }

    pub fn canonicalize_root(&mut self) {
        if !CANONICALIZE_ROOT_ENABLED.load(Ordering::Relaxed) {
            return;
        }
        let n = self.len();
        if n == 0 {
            return;
        }

        let min_real: &[u64] = if self.min_real_per_node.len() == n {
            &self.min_real_per_node
        } else {
            self.recompute_min_real_per_node();
            &self.min_real_per_node
        };

        let mut new_root = 0usize;
        for tn in 1..n {
            if min_real[tn] < min_real[new_root]
                || (min_real[tn] == min_real[new_root] && tn < new_root)
            {
                new_root = tn;
            }
        }

        let new_root_id = TreeNodeId(new_root as u64);
        if self.root == new_root_id {
            return;
        }

        self.reroot(new_root_id);

        self.canonicalize_skeleton_edge_order();
    }

    fn canonicalize_skeleton_edge_order(&mut self) {
        let n = self.len();
        if n == 0 {
            return;
        }

        for _iter in 0..32 {
            let hashes = self.compute_canonical_hashes();

            let mut any_change = false;
            for tn in 0..n {
                let s = self.skeleton_offsets[tn] as usize;
                let e = self.skeleton_offsets[tn + 1] as usize;
                let k = e - s;
                if k <= 1 {
                    continue;
                }

                #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
                struct Key {
                    is_virtual: u8,
                    a: u64,
                    b: u64,
                }
                let mut keyed: Vec<(u64, Key)> = (0..k as u64)
                    .map(|i| {
                        let edge = &self.skeleton_edges[s + i as usize];
                        let key = if edge.real_edge.is_valid() {
                            Key {
                                is_virtual: 0,
                                a: edge.real_edge.0,
                                b: 0,
                            }
                        } else {
                            Key {
                                is_virtual: 1,
                                a: hashes[edge.twin_tree_node.idx()],
                                b: edge.twin_edge_idx,
                            }
                        };
                        (i, key)
                    })
                    .collect();
                keyed.sort_by_key(|(_, k)| *k);

                let mut new_pos = vec![0u64; k];
                for (new_idx, (old_idx, _)) in keyed.iter().enumerate() {
                    new_pos[*old_idx as usize] = new_idx as u64;
                }
                let is_identity = (0..k).all(|i| new_pos[i] == i as u64);
                if is_identity {
                    continue;
                }
                any_change = true;

                let new_edges: Vec<SkeletonEdge> = keyed
                    .iter()
                    .map(|(old_idx, _)| self.skeleton_edges[s + *old_idx as usize])
                    .collect();
                self.skeleton_edges[s..(s + k)].copy_from_slice(&new_edges[..k]);

                for new_idx in 0..k {
                    let edge = self.skeleton_edges[s + new_idx];
                    if !edge.real_edge.is_valid() {
                        let twin_tn = edge.twin_tree_node.idx();
                        let twin_idx = edge.twin_edge_idx as usize;
                        let twin_so = self.skeleton_offsets[twin_tn] as usize;
                        self.skeleton_edges[twin_so + twin_idx].twin_edge_idx = new_idx as u64;
                    }
                }
            }
            if !any_change {
                break;
            }
        }
    }

    fn compute_canonical_hashes(&self) -> Vec<u64> {
        let n = self.len();
        let mut hashes: Vec<u64> = vec![0u64; n];

        for tn in 0..n {
            let s = self.skeleton_offsets[tn] as usize;
            let e = self.skeleton_offsets[tn + 1] as usize;
            let mut real_eids: Vec<u64> = Vec::new();
            let mut n_virt: u64 = 0;
            for i in s..e {
                let ed = &self.skeleton_edges[i];
                if ed.real_edge.is_valid() {
                    real_eids.push(ed.real_edge.0);
                } else {
                    n_virt += 1;
                }
            }
            real_eids.sort();
            let mut h: u64 = 0xcbf29ce484222325;
            let ty_byte = match self.node_types[tn] {
                SpqrNodeType::S => 0u8,
                SpqrNodeType::P => 1,
                SpqrNodeType::R => 2,
            };
            h = mix64(h, ty_byte as u64);
            h = mix64(h, n_virt);
            for r in &real_eids {
                h = mix64(h, *r);
            }
            hashes[tn] = h;
        }

        for _iter in 0..16 {
            let mut new_hashes = hashes.clone();
            for tn in 0..n {
                let s = self.skeleton_offsets[tn] as usize;
                let e = self.skeleton_offsets[tn + 1] as usize;
                let mut neigh_hashes: Vec<u64> = Vec::new();
                for i in s..e {
                    let ed = &self.skeleton_edges[i];
                    if !ed.real_edge.is_valid() {
                        neigh_hashes.push(hashes[ed.twin_tree_node.idx()]);
                    }
                }
                neigh_hashes.sort();
                let mut h = hashes[tn];
                for nh in &neigh_hashes {
                    h = mix64(h, *nh);
                }
                new_hashes[tn] = h;
            }
            if new_hashes == hashes {
                break;
            }
            hashes = new_hashes;
        }
        hashes
    }

    pub fn normalize(&mut self) {
        let n = self.len();
        if n == 0 {
            return;
        }

        let has_merge_candidate = (0..n).any(|i| {
            let parent = self.node_parents[i];
            parent.is_valid()
                && parent.idx() != i
                && matches!(self.node_types[i], SpqrNodeType::S | SpqrNodeType::P)
                && self.node_types[parent.idx()] == self.node_types[i]
                && self.skeleton_offsets[i + 1] != self.skeleton_offsets[i]
                && self.skeleton_offsets[parent.idx() + 1] != self.skeleton_offsets[parent.idx()]
        });
        if !has_merge_candidate {
            return;
        }

        let mut parent_set: Vec<u64> = (0..n as u64).collect();

        fn find(p: &mut [u64], x: u64) -> u64 {
            let mut r = x;
            while p[r as usize] != r {
                r = p[r as usize];
            }
            let mut cur = x;
            while p[cur as usize] != r {
                let next = p[cur as usize];
                p[cur as usize] = r;
                cur = next;
            }
            r
        }

        for i in 0..n {
            let p_id = self.node_parents[i];
            if !p_id.is_valid() || p_id.idx() == i {
                continue;
            }
            let pi = p_id.idx();

            let t = self.node_types[i];
            if t != SpqrNodeType::S && t != SpqrNodeType::P {
                continue;
            }
            if self.node_types[pi] != t {
                continue;
            }

            let i_num = self.skeleton_offsets[i + 1] - self.skeleton_offsets[i];
            if i_num == 0 {
                continue;
            }
            let p_num = self.skeleton_offsets[pi + 1] - self.skeleton_offsets[pi];
            if p_num == 0 {
                continue;
            }

            let r_x = find(&mut parent_set, i as u64);
            let r_p = find(&mut parent_set, pi as u64);
            if r_x != r_p {
                parent_set[r_x as usize] = r_p;
            }
        }

        let mut absorbed_into: Vec<Option<TreeNodeId>> = vec![None; n];
        let mut any_absorbed = false;
        for i in 0..n {
            let r = find(&mut parent_set, i as u64) as usize;
            if r != i {
                absorbed_into[i] = Some(TreeNodeId(r as u64));
                any_absorbed = true;
            }
        }
        // the union find is no longer needed once every root is found
        drop(parent_set);

        if !any_absorbed {
            return;
        }

        self.rebuild_with_merges(&absorbed_into);
    }

    fn rebuild_with_merges(&mut self, absorbed_into: &[Option<TreeNodeId>]) {
        let n = self.len();

        let mut old_to_new: Vec<TreeNodeId> = vec![TreeNodeId::INVALID; n];
        let mut new_idx = 0u64;
        for i in 0..n {
            if absorbed_into[i].is_none() {
                old_to_new[i] = TreeNodeId(new_idx);
                new_idx += 1;
            }
        }

        for i in 0..n {
            if let Some(parent) = absorbed_into[i] {
                old_to_new[i] = old_to_new[parent.idx()];
            }
        }

        let new_count = new_idx as usize;
        if new_count == n {
            return;
        }

        // Renumber local vertices. An old node alone in its group with distinct vertices keeps its numbers.
        // Others get numbers in first seen order, going through old nodes in order
        let mut vertex_group: Vec<u64> = vec![UNGROUPED_VERTICES; new_count];
        let mut group_count = 0usize;
        for i in 0..n {
            if absorbed_into[i].is_some() {
                let new_i = old_to_new[i].idx();
                if vertex_group[new_i] == UNGROUPED_VERTICES {
                    vertex_group[new_i] = group_count as u64;
                    group_count += 1;
                }
            }
        }
        let mut remapped_vertices = 0usize;
        {
            let mut scratch: Vec<u64> = Vec::new();
            for i in 0..n {
                let new_i = old_to_new[i].idx();
                let map_start = self.node_mapping_offsets[i] as usize;
                let map_end = self.node_mapping_offsets[i + 1] as usize;
                if vertex_group[new_i] == UNGROUPED_VERTICES {
                    let originals = &self.node_mapping[map_start..map_end];
                    if !has_repeated_original(originals, &mut scratch) {
                        continue;
                    }
                    vertex_group[new_i] = group_count as u64;
                    group_count += 1;
                }
                remapped_vertices += map_end - map_start;
            }
        }

        let mut vertex_maps: Vec<std::collections::HashMap<u64, u64>> =
            vec![std::collections::HashMap::new(); group_count];
        let mut vertex_remap: Vec<u64> = Vec::with_capacity(remapped_vertices);
        for i in 0..n {
            let group = vertex_group[old_to_new[i].idx()];
            if group == UNGROUPED_VERTICES {
                continue;
            }
            let map = &mut vertex_maps[group as usize];
            let map_start = self.node_mapping_offsets[i] as usize;
            let map_end = self.node_mapping_offsets[i + 1] as usize;

            for local_idx in 0..(map_end - map_start) {
                let orig_node = self.node_mapping[map_start + local_idx].0;
                let next_idx = map.len() as u64;
                vertex_remap.push(*map.entry(orig_node).or_insert(next_idx));
            }
        }

        let mut edge_counts: Vec<u64> = vec![0; new_count];
        let mut child_counts: Vec<u64> = vec![0; new_count];
        // For each old node, the edges dropped because their twin is in the same merged node
        // Used again below
        let mut twin_slots: Vec<u64> = vec![0; n];
        let mut skipped_words = 0usize;

        for i in 0..n {
            let new_i = old_to_new[i].idx();

            let edge_start = self.skeleton_offsets[i] as usize;
            let edge_end = self.skeleton_offsets[i + 1] as usize;
            let mut skipped = 0u64;
            for ei in edge_start..edge_end {
                let e = &self.skeleton_edges[ei];
                if e.twin_tree_node.is_valid() {
                    let twin_new = old_to_new[e.twin_tree_node.idx()];
                    if twin_new == TreeNodeId(new_i as u64) {
                        skipped += 1;
                        continue;
                    }
                }
                edge_counts[new_i] += 1;
            }
            if skipped != 0 {
                twin_slots[i] = skipped;
                skipped_words += 2 + skipped as usize;
            }

            if absorbed_into[i].is_none() {
                let cs = self.children_offsets[i] as usize;
                let ce = self.children_offsets[i + 1] as usize;
                for ci in cs..ce {
                    let child = self.children[ci];
                    if child.is_valid() && absorbed_into[child.idx()].is_none() {
                        child_counts[new_i] += 1;
                    }
                }
            }
        }

        for j in 0..n {
            if let Some(parent_tid) = absorbed_into[j] {
                let new_i = old_to_new[parent_tid.idx()].idx();
                let cs = self.children_offsets[j] as usize;
                let ce = self.children_offsets[j + 1] as usize;
                for ci in cs..ce {
                    let child = self.children[ci];
                    if child.is_valid() && absorbed_into[child.idx()].is_none() {
                        child_counts[new_i] += 1;
                    }
                }
            }
        }

        let total_edges: usize = edge_counts.iter().map(|&x| x as usize).sum();
        let total_children: usize = child_counts.iter().map(|&x| x as usize).sum();

        let mut new_skeleton_offsets: Vec<u64> = Vec::with_capacity(new_count + 1);
        let mut new_children_offsets: Vec<u64> = Vec::with_capacity(new_count + 1);
        let mut new_mapping_offsets: Vec<u64> = Vec::with_capacity(new_count + 1);

        new_skeleton_offsets.push(0);
        new_children_offsets.push(0);
        new_mapping_offsets.push(0);

        for i in 0..new_count {
            new_skeleton_offsets.push(new_skeleton_offsets[i] + edge_counts[i]);
            new_children_offsets.push(new_children_offsets[i] + child_counts[i]);
        }
        // kept old nodes come in new node order
        for i in 0..n {
            if absorbed_into[i].is_some() {
                continue;
            }
            let new_i = old_to_new[i].idx();
            let group = vertex_group[new_i];
            let vertices = if group == UNGROUPED_VERTICES {
                self.node_mapping_offsets[i + 1] - self.node_mapping_offsets[i]
            } else {
                vertex_maps[group as usize].len() as u64
            };
            new_mapping_offsets.push(new_mapping_offsets[new_i] + vertices);
        }

        let total_mapping = new_mapping_offsets[new_count] as usize;

        let mut new_node_types: Vec<SpqrNodeType> = vec![SpqrNodeType::R; new_count];
        let mut new_node_parents: Vec<TreeNodeId> = vec![TreeNodeId::INVALID; new_count];
        let mut new_skeleton_num_nodes: Vec<u64> = vec![0; new_count];

        let mut new_skeleton_edges: Vec<SkeletonEdge> = vec![SkeletonEdge::default(); total_edges];
        let mut new_children: Vec<TreeNodeId> = vec![TreeNodeId::INVALID; total_children];
        let mut new_node_mapping: Vec<NodeId> = vec![NodeId::INVALID; total_mapping];

        let mut edge_write_pos: Vec<u64> = new_skeleton_offsets[..new_count].to_vec();
        let mut child_write_pos: Vec<u64> = new_children_offsets[..new_count].to_vec();

        // kept edge `l` of node `t` moves to base + l minus the skipped edges before l,
        // so store `base`, or a tagged header with the sorted skipped positions
        let mut twin_skipped: Vec<u64> = Vec::with_capacity(skipped_words);
        {
            let mut counters: Vec<u64> = vec![0u64; new_count];
            for i in 0..n {
                let new_i = old_to_new[i].idx();
                let edge_start = self.skeleton_offsets[i] as usize;
                let edge_end = self.skeleton_offsets[i + 1] as usize;
                let skipped = twin_slots[i];
                if skipped == 0 {
                    twin_slots[i] = counters[new_i];
                } else {
                    twin_slots[i] = MERGED_TWIN_SKIP_TAG | twin_skipped.len() as u64;
                    twin_skipped.push(counters[new_i]);
                    twin_skipped.push(skipped);
                    for ei in edge_start..edge_end {
                        let e = &self.skeleton_edges[ei];
                        if e.twin_tree_node.is_valid()
                            && old_to_new[e.twin_tree_node.idx()] == TreeNodeId(new_i as u64)
                        {
                            twin_skipped.push((ei - edge_start) as u64);
                        }
                    }
                }
                counters[new_i] += edge_end.saturating_sub(edge_start) as u64 - skipped;
            }
        }

        for i in 0..n {
            if absorbed_into[i].is_some() {
                continue;
            }
            let new_i = old_to_new[i].idx();
            let map_start = new_mapping_offsets[new_i] as usize;
            let group = vertex_group[new_i];
            if group == UNGROUPED_VERTICES {
                let old_start = self.node_mapping_offsets[i] as usize;
                let old_end = self.node_mapping_offsets[i + 1] as usize;
                let originals = &self.node_mapping[old_start..old_end];
                new_node_mapping[map_start..map_start + originals.len()].copy_from_slice(originals);
                new_skeleton_num_nodes[new_i] = originals.len() as u64;
            } else {
                // local indices of one map are 0..len, with no gaps
                let map = &vertex_maps[group as usize];
                for (&orig_node, &new_local) in map {
                    new_node_mapping[map_start + new_local as usize] = NodeId(orig_node);
                }
                new_skeleton_num_nodes[new_i] = map.len() as u64;
            }
        }
        drop(vertex_maps);

        for i in 0..n {
            if absorbed_into[i].is_some() {
                continue;
            }

            let new_i = old_to_new[i].idx();

            new_node_types[new_i] = self.node_types[i];
            let parent = self.node_parents[i];
            new_node_parents[new_i] = if parent.is_valid() {
                old_to_new[parent.idx()]
            } else {
                TreeNodeId::INVALID
            };

            let cs = self.children_offsets[i] as usize;
            let ce = self.children_offsets[i + 1] as usize;
            for ci in cs..ce {
                let child = self.children[ci];
                if child.is_valid() && absorbed_into[child.idx()].is_none() {
                    let pos = child_write_pos[new_i] as usize;
                    new_children[pos] = old_to_new[child.idx()];
                    child_write_pos[new_i] += 1;
                }
            }
        }

        for j in 0..n {
            if let Some(parent_tid) = absorbed_into[j] {
                let new_i = old_to_new[parent_tid.idx()].idx();
                let cs = self.children_offsets[j] as usize;
                let ce = self.children_offsets[j + 1] as usize;
                for ci in cs..ce {
                    let child = self.children[ci];
                    if child.is_valid() && absorbed_into[child.idx()].is_none() {
                        let pos = child_write_pos[new_i] as usize;
                        new_children[pos] = old_to_new[child.idx()];
                        child_write_pos[new_i] += 1;
                    }
                }
            }
        }

        let mut remap_end = 0usize;
        for i in 0..n {
            let new_i = old_to_new[i].idx();
            let edge_start = self.skeleton_offsets[i] as usize;
            let edge_end = self.skeleton_offsets[i + 1] as usize;
            // with no renumbering, every pole stays as it is
            let renumbered = vertex_group[new_i] != UNGROUPED_VERTICES;
            let remap: &[u64] = if renumbered {
                let remap_start = remap_end;
                remap_end +=
                    (self.node_mapping_offsets[i + 1] - self.node_mapping_offsets[i]) as usize;
                &vertex_remap[remap_start..remap_end]
            } else {
                &[]
            };

            for ei in edge_start..edge_end {
                let mut e = self.skeleton_edges[ei];

                if e.twin_tree_node.is_valid() {
                    let twin_new = old_to_new[e.twin_tree_node.idx()];
                    if twin_new == TreeNodeId(new_i as u64) {
                        continue;
                    }
                    e.twin_tree_node = twin_new;

                    let twin_old_tid = self.skeleton_edges[ei].twin_tree_node.idx();
                    let twin_old_eidx = self.skeleton_edges[ei].twin_edge_idx;
                    if let Some(new_eidx) = merged_twin_edge_idx(
                        &self.skeleton_offsets,
                        &twin_slots,
                        &twin_skipped,
                        twin_old_tid,
                        twin_old_eidx,
                    ) {
                        e.twin_edge_idx = new_eidx;
                    }
                }

                if renumbered {
                    let old_src = e.src.0 as usize;
                    let old_dst = e.dst.0 as usize;
                    if old_src < remap.len() && old_dst < remap.len() {
                        e.src = NodeId(remap[old_src]);
                        e.dst = NodeId(remap[old_dst]);
                    }
                }

                let pos = edge_write_pos[new_i] as usize;
                new_skeleton_edges[pos] = e;
                edge_write_pos[new_i] += 1;
            }
        }

        for tn in &mut self.edge_to_tree_node {
            if tn.is_valid() {
                *tn = old_to_new[tn.idx()];
            }
        }

        if self.root.is_valid() {
            self.root = old_to_new[self.root.idx()];
        }

        self.node_types = new_node_types;
        self.node_parents = new_node_parents;
        self.skeleton_offsets = new_skeleton_offsets;
        self.skeleton_edges = new_skeleton_edges;
        self.node_mapping_offsets = new_mapping_offsets;
        self.node_mapping = new_node_mapping;
        self.skeleton_num_nodes = new_skeleton_num_nodes;
        self.children_offsets = new_children_offsets;
        self.children = new_children;

        self.recompute_min_real_per_node();
    }

    pub fn compact(&mut self) {
        let n = self.len();
        if n == 0 {
            return;
        }

        let mut is_alive: Vec<bool> = vec![false; n];
        for i in 0..n {
            let num_edges = self.skeleton_offsets[i + 1] - self.skeleton_offsets[i];
            is_alive[i] = num_edges > 0;
        }

        let mut old_to_new: Vec<TreeNodeId> = vec![TreeNodeId::INVALID; n];
        let mut new_idx = 0u64;
        for i in 0..n {
            if is_alive[i] {
                old_to_new[i] = TreeNodeId(new_idx);
                new_idx += 1;
            }
        }

        if new_idx as usize == n {
            return;
        }

        let new_count = new_idx as usize;

        let mut new_node_types: Vec<SpqrNodeType> = Vec::with_capacity(new_count);
        let mut new_node_parents: Vec<TreeNodeId> = Vec::with_capacity(new_count);
        let mut new_skeleton_num_nodes: Vec<u64> = Vec::with_capacity(new_count);
        let mut new_skeleton_offsets: Vec<u64> = vec![0];
        let mut new_skeleton_edges: Vec<SkeletonEdge> = Vec::new();
        let mut new_node_mapping_offsets: Vec<u64> = vec![0];
        let mut new_node_mapping: Vec<NodeId> = Vec::new();
        let mut new_children_offsets: Vec<u64> = vec![0];
        let mut new_children: Vec<TreeNodeId> = Vec::new();

        for i in 0..n {
            if !is_alive[i] {
                continue;
            }

            new_node_types.push(self.node_types[i]);

            let parent = self.node_parents[i];
            new_node_parents.push(if parent.is_valid() {
                old_to_new[parent.idx()]
            } else {
                TreeNodeId::INVALID
            });

            new_skeleton_num_nodes.push(self.skeleton_num_nodes[i]);

            let edge_start = self.skeleton_offsets[i] as usize;
            let edge_end = self.skeleton_offsets[i + 1] as usize;
            for ei in edge_start..edge_end {
                let mut e = self.skeleton_edges[ei];
                if e.twin_tree_node.is_valid() {
                    e.twin_tree_node = old_to_new[e.twin_tree_node.idx()];
                }
                new_skeleton_edges.push(e);
            }
            new_skeleton_offsets.push(new_skeleton_edges.len() as u64);

            let map_start = self.node_mapping_offsets[i] as usize;
            let map_end = self.node_mapping_offsets[i + 1] as usize;
            new_node_mapping.extend_from_slice(&self.node_mapping[map_start..map_end]);
            new_node_mapping_offsets.push(new_node_mapping.len() as u64);

            let children_start = self.children_offsets[i] as usize;
            let children_end = self.children_offsets[i + 1] as usize;
            for ci in children_start..children_end {
                let child = self.children[ci];
                if child.is_valid() && is_alive[child.idx()] {
                    new_children.push(old_to_new[child.idx()]);
                }
            }
            new_children_offsets.push(new_children.len() as u64);
        }

        for tn in &mut self.edge_to_tree_node {
            if tn.is_valid() && old_to_new[tn.idx()].is_valid() {
                *tn = old_to_new[tn.idx()];
            } else if tn.is_valid() {
                *tn = TreeNodeId::INVALID;
            }
        }

        if self.root.is_valid() {
            self.root = old_to_new[self.root.idx()];
        }

        self.node_types = new_node_types;
        self.node_parents = new_node_parents;
        self.skeleton_num_nodes = new_skeleton_num_nodes;
        self.skeleton_offsets = new_skeleton_offsets;
        self.skeleton_edges = new_skeleton_edges;
        self.node_mapping_offsets = new_node_mapping_offsets;
        self.node_mapping = new_node_mapping;
        self.children_offsets = new_children_offsets;
        self.children = new_children;
    }
}

impl fmt::Display for SpqrTree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "SPQR Tree ({} nodes):", self.len())?;
        for i in 0..self.len() {
            let t = match self.node_types[i] {
                SpqrNodeType::S => "S",
                SpqrNodeType::P => "P",
                SpqrNodeType::R => "R",
            };
            let num_edges = self.skeleton_offsets[i + 1] - self.skeleton_offsets[i];
            let num_children = self.children_offsets[i + 1] - self.children_offsets[i];
            let map_start = self.node_mapping_offsets[i] as usize;
            let map_end = self.node_mapping_offsets[i + 1] as usize;
            let poles = if map_end - map_start >= 2 {
                (
                    self.node_mapping[map_start],
                    self.node_mapping[map_start + 1],
                )
            } else {
                (NodeId::INVALID, NodeId::INVALID)
            };
            writeln!(
                f,
                "  [{}] {}: {} edges, {} children, poles={:?}",
                i, t, num_edges, num_children, poles
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod stack_tests {
    use super::*;

    fn rotation_fixture_edges(len: usize) -> Vec<SkeletonEdge> {
        (0..len)
            .map(|i| {
                let value = (1u64 << 40) + i as u64;
                SkeletonEdge {
                    src: NodeId(value),
                    dst: NodeId(value + 1),
                    real_edge: EdgeId(value + 2),
                    virtual_id: value + 3,
                    twin_tree_node: TreeNodeId(value + 4),
                    twin_edge_idx: value + 5,
                }
            })
            .collect()
    }

    #[test]
    fn contiguous_skeleton_rotation_matches_materialized_order() {
        let cap = 64 * 1024 / std::mem::size_of::<SkeletonEdge>();
        for len in [
            0,
            1,
            2,
            3,
            7,
            31,
            64,
            cap,
            cap + 1,
            2 * cap,
            2 * cap + 1,
            4093,
            10007,
            65537,
            121393,
        ] {
            let original = rotation_fixture_edges(len);
            let mut shifts = if len <= 64 {
                (0..=len).collect::<Vec<_>>()
            } else {
                vec![
                    0,
                    1,
                    len,
                    len / 2,
                    cap.min(len),
                    (cap + 1).min(len),
                    len.saturating_sub(cap),
                    len.saturating_sub(cap + 1),
                    46368.min(len),
                    75025.min(len),
                ]
            };
            shifts.sort_unstable();
            shifts.dedup();
            for mid in shifts {
                let expected = original[mid..]
                    .iter()
                    .chain(&original[..mid])
                    .copied()
                    .collect::<Vec<_>>();
                let mut actual = original.clone();
                rotate_skeleton_edges_left(&mut actual, mid);
                assert_eq!(actual, expected, "len={len} mid={mid}");
            }
        }
    }

    #[test]
    fn contiguous_skeleton_root_swap_matches_materialized_ranges() {
        for [first, middle, root] in [
            [0, 0, 0],
            [0, 8099, 4093],
            [4093, 8191, 0],
            [1365, 65537, 2731],
            [4093, 50021, 60817],
            [75025, 17, 46368],
            [46368, 17, 75025],
            [5003, 20011, 5003],
            [1, 3, 65537],
            [65537, 1, 1],
        ] {
            let offsets = [
                0,
                first,
                first + middle / 2,
                first + middle,
                first + middle + root,
                first + middle + root + 11,
            ];
            let original = rotation_fixture_edges(offsets[5]);
            let mut expected = Vec::with_capacity(original.len());
            let mut expected_offsets = vec![0u64];
            for node in [3, 1, 2, 0, 4] {
                expected.extend_from_slice(&original[offsets[node]..offsets[node + 1]]);
                expected_offsets.push(expected.len() as u64);
            }
            let mut actual = original;
            let mut actual_offsets = offsets.map(|offset| offset as u64);
            swap_skeleton_csr_first_with(&mut actual, &mut actual_offsets, 3);
            assert_eq!(
                actual, expected,
                "first={first} middle={middle} root={root}"
            );
            assert_eq!(actual_offsets.as_slice(), expected_offsets);
        }
    }

    #[test]
    fn sp_compress_owned_wide_raw_core_preserves_complete_tree_and_mapping() {
        fn graph(n: usize, edges: &[(u64,u64)]) -> Graph {
            let mut g = Graph::with_capacity(n, edges.len());
            g.add_nodes_fast(n);
            for &(u,v) in edges { g.add_edge(NodeId(u), NodeId(v)); }
            g
        }
        for seed in 0..192usize {
            let n = 3 + seed % 16;
            let mut edges: Vec<_> = (0..n).map(|i|
                (i as u64, ((i + 1) % n) as u64)).collect();
            for i in 0..n {
                if (seed + i) % 3 == 0 {
                    let v = (i + 2 + seed % (n - 2)) % n;
                    if i != v { edges.push((i as u64, v as u64)); }
                }
            }
            if seed % 2 == 0 { edges.push(edges[0]); }
            if seed % 5 == 0 { edges.push((0,0)); edges.push((0,0)); }
            let len = edges.len();
            edges.rotate_left(seed % len);
            if seed % 4 == 0 { edges.reverse(); }
            for (i,edge) in edges.iter_mut().enumerate() {
                if (seed + i) % 2 == 0 { std::mem::swap(&mut edge.0, &mut edge.1); }
            }
            let mut seen = std::collections::BTreeSet::new();
            let simple = edges.iter().filter(|(u,v)| u != v)
                .all(|&(u,v)| seen.insert((u.min(v),u.max(v))));
            let loops = edges.iter().any(|(u,v)| u == v);
            let original = graph(n, &edges);
            let expected = if simple { build_spqr_raw_no_multi_edges(&original) }
                else if loops { build_spqr_raw(&original) }
                else { build_spqr_raw_no_self_loops(&original) };
            let mut owned = graph(n, &edges);
            let result = build_spqr_raw_core_releasing(&mut owned, simple, loops, true);
            assert!(expected.tree == result.tree, "raw tree differs at seed {}", seed);
            assert_eq!(expected.self_loops, result.self_loops);
            assert_eq!(result.tree.edge_to_tree_node.len(), edges.len());
            let mut expected_without_owners = expected.tree;
            expected_without_owners.edge_to_tree_node.clear();
            let mut owned = graph(n, &edges);
            let result = build_spqr_raw_core_releasing(&mut owned, simple, loops, false);
            assert!(result.tree == expected_without_owners, "query core differs at seed {}", seed);
            assert_eq!(expected.self_loops, result.self_loops);
        }
        for n in 0..3usize {
            for edges in [vec![], if n > 0 { vec![(0,0)] } else { vec![] }] {
                let original = graph(n,&edges);
                let expected = build_spqr_raw_no_multi_edges(&original);
                let mut owned = graph(n,&edges);
                let result = build_spqr_raw_core_releasing(&mut owned,true,!edges.is_empty(),true);
                assert!(expected.tree == result.tree);
                assert_eq!(expected.self_loops,result.self_loops);
            }
        }
    }

    fn assert_split_work_graph_is_simple(
        graph: &Graph,
        synthetic: &[(u64, u64, u64)],
        consumed: &[bool],
        self_loops: SelfLoopFlags<'_>,
    ) {
        let mut pairs = std::collections::BTreeSet::new();
        for edge in 0..graph.num_edges() {
            if consumed[edge] || self_loops.is_loop(edge) {
                continue;
            }
            let edge = graph.edge(EdgeId(edge as u64));
            assert_ne!(edge.src, edge.dst);
            assert!(pairs.insert((edge.src.0.min(edge.dst.0), edge.src.0.max(edge.dst.0))));
        }
        for &(src, dst, _) in synthetic {
            assert_ne!(src, dst);
            assert!(pairs.insert((src.min(dst), src.max(dst))));
        }
    }

    #[test]
    fn packed_stack_values_round_trip() {
        let mut values = StackValues::new(2, STACK_PACKED_MAX);
        values.ensure_slot(1);
        values.set(0, -1);
        values.set(1, STACK_PACKED_MAX as i64);
        assert_eq!(values.get(0), -1);
        assert_eq!(values.get(1), STACK_PACKED_MAX as i64);
    }

    #[test]
    fn stack_width_keeps_rank_n_beside_its_sentinel() {
        for nodes in [
            u32::MAX as u64 - 1,
            u32::MAX as u64,
            u32::MAX as u64 + 1,
            STACK_PACKED_MAX,
            STACK_PACKED_MAX + 1,
        ] {
            let mut values = StackValues::new(2, nodes);
            assert_eq!(
                matches!(values, StackValues::Compact(_)),
                nodes < u32::MAX as u64,
            );
            assert_eq!(
                matches!(values, StackValues::Packed { .. }),
                nodes >= u32::MAX as u64 && nodes <= STACK_PACKED_MAX,
            );
            values.ensure_slot(1);
            values.set(0, -1);
            values.set(1, nodes as i64);
            assert_eq!(values.get(0), -1);
            assert_eq!(values.get(1), nodes as i64);
            values.set(0, 0);
            assert_eq!(values.get(0), 0);
        }
    }

    #[test]
    #[should_panic(expected = "stack value does not fit beside the 32-bit sentinel")]
    fn compact_stack_rejects_a_rank_that_aliases_its_sentinel() {
        let mut values = StackValues::new(1, u32::MAX as u64 - 1);
        values.set(0, u32::MAX as i64);
    }

    #[test]
    fn compact_rank_column_keeps_the_full_unsigned_domain() {
        let input = [0, 1, i32::MAX as i64 + 1, u32::MAX as i64];
        let mut values = CompactRankColumn::with_capacity(input.len());
        for value in input {
            values.push_value(value);
        }
        for (index, expected) in input.into_iter().enumerate() {
            assert_eq!(values.value(index), expected);
        }
        values.add_value(1, u32::MAX as i64 - 1);
        assert_eq!(values.value(1), u32::MAX as i64);
        let values = CompactRankColumn::filled(2, u32::MAX as i64);
        assert_eq!(values.value(0), u32::MAX as i64);
        assert_eq!(values.value(1), u32::MAX as i64);
    }

    #[test]
    #[should_panic(expected = "node rank does not fit in a 32-bit column")]
    fn compact_rank_column_rejects_signed_permutation_markers() {
        let _ = CompactRankColumn::filled(1, -1);
    }

    #[test]
    #[should_panic(expected = "node rank does not fit in a 32-bit column")]
    fn compact_rank_column_rejects_rank_overflow() {
        let _ = CompactRankColumn::filled(1, u32::MAX as i64 + 1);
    }

    #[test]
    fn packed_next_column_round_trip() {
        let mut values = NextColumn::Packed {
            low: vec![u32::MAX; 33],
            high: (0..2).map(|_| AtomicU64::new(u64::MAX)).collect(),
        };
        values.set(0, (1u64 << 32) + 7);
        values.set(1, (3u64 << 32) + 9);
        values.set(32, INVALID);
        assert_eq!(values.get(0), (1u64 << 32) + 7);
        assert_eq!(values.get(1), (3u64 << 32) + 9);
        assert_eq!(values.get(32), INVALID);
    }

    #[test]
    fn packed_u40_column_round_trip() {
        let input = [0, u32::MAX as u64, (1u64 << 39) + 17, U40_MAX - 1, INVALID];
        let mut values = PackedU40Column::with_capacity(input.len());
        for value in input {
            values.push_value(value);
        }
        for (index, expected) in input.into_iter().enumerate() {
            assert_eq!(values.value(index), expected);
        }
        values.set_value(1, (1u64 << 38) + 9);
        assert_eq!(values.value(1), (1u64 << 38) + 9);
        assert_eq!(values.last_value(), Some(INVALID));
        assert_eq!(values.pop_value(), Some(INVALID));
        values.resize_values(8, INVALID);
        assert_eq!(values.value(7), INVALID);
    }

    #[test]
    fn work_graph_compaction_keeps_storage_and_edge_order() {
        let sources = vec![0, 0, 2, 3, 4, 5, 1, 6];
        let targets = vec![1, 1, 2, 4, 5, 3, 6, 0];
        let mut interleaved = Vec::new();
        for (&source, &target) in sources.iter().zip(&targets) {
            interleaved.push(target);
            interleaved.push(source);
        }
        let packed_low = interleaved.iter().map(|&node| node as u32).collect();
        let packed_high = interleaved.iter().map(|&node| (node >> 32) as u8).collect();
        let storages = vec![
            NodeColumn::Compact(interleaved.iter().map(|&node| node as u32).collect()),
            NodeColumn::SplitCompact {
                source: sources.iter().map(|&node| node as u32).collect(),
                target: targets.iter().map(|&node| node as u32).collect(),
                target_ready: true,
            },
            NodeColumn::Packed {
                low: packed_low,
                high: packed_high,
            },
            NodeColumn::SplitPacked {
                source_low: sources.iter().map(|&node| node as u32).collect(),
                source_high: sources.iter().map(|&node| (node >> 32) as u8).collect(),
                target_low: targets.iter().map(|&node| node as u32).collect(),
                target_high: targets.iter().map(|&node| (node >> 32) as u8).collect(),
                target_ready: true,
            },
            NodeColumn::Wide(interleaved),
        ];

        let consumed = [true, true, false, false, false, false, false, false];
        let loops = [false, false, true, false, false, false, false, false];
        let synthetic = [(0, 1, 8)];
        let expected = [(3, 4), (4, 5), (5, 3), (1, 6), (6, 0), (0, 1)];

        for storage in storages {
            let storage_kind = std::mem::discriminant(&storage);
            let mut graph = Graph {
                node_count: 7,
                heads: HeadColumn::Plain(Vec::new()),
                targets: storage,
                next: NextColumn::Plain(Vec::new()),
            };
            assert!(graph.finalize_edge_storage());
            let labels = graph.compact_work_graph::<Vec<u64>>(
                &consumed,
                SelfLoopFlags::from_slice(&loops),
                &synthetic,
            );

            assert_eq!(labels, vec![3, 4, 5, 6, 7, 8]);
            assert_eq!(std::mem::discriminant(&graph.targets), storage_kind);
            assert_eq!(graph.num_edges(), expected.len());
            for (edge_id, &(source, target)) in expected.iter().enumerate() {
                let edge = graph.edge(EdgeId(edge_id as u64));
                assert_eq!((edge.src.0, edge.dst.0), (source, target));
                assert!(graph
                    .neighbors(edge.src)
                    .any(|(node, eid)| node == edge.dst && eid.0 == edge_id as u64));
                assert!(graph
                    .neighbors(edge.dst)
                    .any(|(node, eid)| node == edge.src && eid.0 == edge_id as u64));
            }
        }
    }

    #[test]
    fn leaf_peeling_orients_only_trees() {
        let first = vec![0, 1, 1, 3];
        let second = vec![1, 2, 3, 4];
        let mut parents = vec![TreeNodeId::INVALID; 5];
        let (degree, leaves) =
            peel_component_tree_with_min_nodes(5, 4, &first, &second, &mut parents, 1).unwrap();
        assert_eq!(
            parents,
            vec![
                TreeNodeId::INVALID,
                TreeNodeId(0),
                TreeNodeId(1),
                TreeNodeId(1),
                TreeNodeId(3),
            ]
        );
        assert!((0..5).all(|node| degree.value(node) == 0));
        assert!(leaves.is_empty());

        let mut parents = vec![TreeNodeId::INVALID; 4];
        assert!(peel_component_tree_with_min_nodes(
            4,
            3,
            &vec![0, 1, 2],
            &vec![1, 2, 0],
            &mut parents,
            1,
        )
        .is_none());
        assert!(parents.iter().all(|parent| !parent.is_valid()));
    }

    #[test]
    fn leaf_peeling_skips_unused_virtual_ids() {
        let first = vec![INVALID, 0, INVALID, 1, 1, INVALID, 3];
        let second = vec![INVALID, 1, INVALID, 2, 3, INVALID, 4];
        let mut parents = vec![TreeNodeId::INVALID; 5];
        let result = peel_component_tree_with_min_nodes(5, 4, &first, &second, &mut parents, 1);
        assert!(result.is_some());
        assert_eq!(
            parents,
            vec![
                TreeNodeId::INVALID,
                TreeNodeId(0),
                TreeNodeId(1),
                TreeNodeId(1),
                TreeNodeId(3),
            ]
        );
    }

    #[test]
    fn packed_stack_edges_round_trip() {
        assert_eq!(std::mem::size_of::<PackedStackEdge>(), 16);
        let input = (0..STACK_EDGE_PACK_MIN.max(3))
            .map(|i| StackEdge {
                src: (1u64 << 39) + i as u64,
                dst: (1u64 << 38) + i as u64,
                eid: (1u64 << 37) + i as u64,
            })
            .collect::<Vec<_>>();
        let mut edges = StackEdges::from(input.clone());
        assert!(matches!(edges, StackEdges::Packed(_)));
        let mut round_trip = Vec::new();
        edges.for_each(|edge| round_trip.push(edge));
        assert_eq!(round_trip, input);

        edges.map_in_place(|mut edge| {
            edge.eid += 1;
            edge
        });
        assert_eq!(edges.get(0).eid, input[0].eid + 1);
        assert_eq!(edges.swap_remove(1).eid, input[1].eid + 1);
        edges.retain(|edge| edge.src & 1 == 0);
        edges.for_each(|edge| assert!(PackedStackEdge::fits(edge)));

        let fallback = StackEdges::from(vec![
            StackEdge {
                src: U40_MAX,
                dst: 0,
                eid: 0,
            };
            STACK_EDGE_PACK_MIN
        ]);
        assert!(matches!(fallback, StackEdges::Plain(_)));
    }

    #[test]
    fn internal_parallel_split_keeps_pair_order() {
        let edge = |src, dst, eid| StackEdge { src, dst, eid };
        let input = vec![edge(2, 3, 0), edge(0, 1, 1), edge(3, 2, 2), edge(0, 1, 3)];
        let mut next_virtual = 10;
        let parts = split_internal_parallels(
            SplitComponent::<Vec<StackEdge>>::new(input.clone(), 0, 3),
            &mut next_virtual,
        );
        let combined_input = input.clone();
        let mut packed_next_virtual = 10;
        let packed_parts = split_internal_parallels(
            SplitComponent::<StackEdges>::new(input, 0, 3),
            &mut packed_next_virtual,
        )
        .into_iter()
        .map(|part| SplitComponent {
            edges: (0..part.edges.len())
                .map(|index| part.edges.get(index))
                .collect(),
            pole_a: part.pole_a,
            pole_b: part.pole_b,
        })
        .collect::<Vec<SplitComponent>>();

        assert_eq!(next_virtual, 12);
        assert_eq!(packed_next_virtual, next_virtual);
        assert_eq!(packed_parts, parts);
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].edges.get(0).eid, 1);
        assert_eq!(parts[0].edges.get(1).eid, 3);
        assert_eq!(parts[0].edges.get(2).eid, 10);
        assert_eq!(parts[1].edges.get(0).eid, 0);
        assert_eq!(parts[1].edges.get(1).eid, 2);
        assert_eq!(parts[1].edges.get(2).eid, 11);
        assert_eq!(parts[2].edges.get(0).eid, 10);
        assert_eq!(parts[2].edges.get(1).eid, 11);

        let mut combined_next_virtual = 10;
        let combined = combine_one_component(
            SplitComponent::<Vec<StackEdge>>::new(combined_input, 0, 3),
            &mut combined_next_virtual,
        );
        let mut expected = parts;
        expected.reverse();
        assert_eq!(combined_next_virtual, 12);
        assert_eq!(combined, expected);
    }

    #[test]
    fn internal_parallel_split_handles_wide_endpoints() {
        let base = U40_MAX + 1;
        let edge = |src, dst, eid| StackEdge { src, dst, eid };
        let input = vec![
            edge(base + 2, base + 3, 0),
            edge(base, base + 1, 1),
            edge(base + 3, base + 2, 2),
            edge(base, base + 1, 3),
        ];
        let mut next_virtual = 10;
        let parts = split_internal_parallels(
            SplitComponent::<StackEdges>::new(input, base, base + 3),
            &mut next_virtual,
        );
        assert_eq!(next_virtual, 12);
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0].edges.get(0).eid, 1);
        assert_eq!(parts[0].edges.get(1).eid, 3);
        assert_eq!(parts[1].edges.get(0).eid, 0);
        assert_eq!(parts[1].edges.get(1).eid, 2);
        assert_eq!(parts[2].edges.get(0).eid, 10);
        assert_eq!(parts[2].edges.get(1).eid, 11);
    }

    #[test]
    fn internal_parallel_split_handles_large_component() {
        let mut edges = Vec::with_capacity(65);
        for node in 0..63 {
            edges.push(StackEdge {
                src: node,
                dst: node + 1,
                eid: node,
            });
        }
        edges.push(StackEdge {
            src: 0,
            dst: 1,
            eid: 63,
        });
        edges.push(StackEdge {
            src: 1,
            dst: 0,
            eid: 64,
        });

        let mut next_virtual = 100;
        let parts = split_internal_parallels(
            SplitComponent::<Vec<StackEdge>>::new(edges, 0, 63),
            &mut next_virtual,
        );
        assert_eq!(next_virtual, 101);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].edges.len(), 4);
        assert_eq!(parts[0].edges.get(0).eid, 0);
        assert_eq!(parts[0].edges.get(1).eid, 63);
        assert_eq!(parts[0].edges.get(2).eid, 64);
        assert_eq!(parts[0].edges.get(3).eid, 100);
        assert_eq!(parts[1].edges.len(), 63);
        assert_eq!(parts[1].edges.get(0).eid, 100);
    }

    fn reference_internal_parallel_parts(
        comp: SplitComponent,
        next_virtual: &mut u64,
    ) -> Vec<SplitComponent> {
        let mut vertices = std::collections::BTreeSet::new();
        let mut pairs = std::collections::BTreeMap::<(u64, u64), Vec<StackEdge>>::new();
        for edge in &comp.edges {
            vertices.extend([edge.src, edge.dst]);
            pairs
                .entry((edge.src.min(edge.dst), edge.src.max(edge.dst)))
                .or_default()
                .push(*edge);
        }
        if vertices.len() <= 2 || pairs.values().all(|edges| edges.len() == 1) {
            return vec![comp];
        }
        let mut parts = Vec::new();
        let mut remainder = Vec::new();
        for ((a, b), mut edges) in pairs {
            if edges.len() == 1 {
                remainder.push(edges[0]);
            } else {
                let eid = *next_virtual;
                *next_virtual += 1;
                let virtual_edge = StackEdge {
                    src: a,
                    dst: b,
                    eid,
                };
                edges.push(virtual_edge);
                parts.push(SplitComponent::new(edges, a, b));
                remainder.push(virtual_edge);
            }
        }
        parts.push(SplitComponent::new(remainder, comp.pole_a, comp.pole_b));
        parts
    }

    fn plain_component_parts<CE: ComponentEdges>(
        components: Vec<SplitComponent<CE>>,
    ) -> Vec<SplitComponent> {
        components
            .into_iter()
            .map(|comp| {
                SplitComponent::new(
                    (0..comp.edges.len())
                        .map(|index| comp.edges.get(index))
                        .collect(),
                    comp.pole_a,
                    comp.pole_b,
                )
            })
            .collect()
    }

    #[test]
    fn internal_parallel_split_matches_ordered_map_reference() {
        let pairs = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1), (0, 0)];
        for base in [0, u32::MAX as u64, U40_MAX + 1] {
            for len in 0..=80 {
                for seed in 0..7 {
                    let edges = (0..len)
                        .map(|index| {
                            let (src, dst) = pairs[(index * (seed + 1) + index / 5) % pairs.len()];
                            StackEdge {
                                src: base + src,
                                dst: base + dst,
                                eid: index as u64,
                            }
                        })
                        .collect::<Vec<_>>();
                    let mut expected_next = U40_MAX - 2;
                    let expected = reference_internal_parallel_parts(
                        SplitComponent::new(edges.clone(), base + 2, base),
                        &mut expected_next,
                    );
                    let mut next = U40_MAX - 2;
                    let parts = split_internal_parallels(
                        SplitComponent::<Vec<StackEdge>>::new(edges.clone(), base + 2, base),
                        &mut next,
                    );
                    assert_eq!(parts, expected, "base={base}, len={len}, seed={seed}");
                    assert_eq!(next, expected_next);
                    let mut next = U40_MAX - 2;
                    let packed = split_internal_parallels(
                        SplitComponent::<StackEdges>::new(edges, base + 2, base),
                        &mut next,
                    );
                    assert_eq!(plain_component_parts(packed), expected);
                    assert_eq!(next, expected_next);
                }
            }
        }
    }

    #[test]
    fn parallel_combine_keeps_unchanged_header_and_edge_allocations() {
        let n = 1031;
        let work = (0..n)
            .map(|index| {
                let a = index as u64 * 3;
                SplitComponent::<StackEdges>::new(
                    vec![
                        StackEdge {
                            src: a,
                            dst: a + 1,
                            eid: a,
                        },
                        StackEdge {
                            src: a + 1,
                            dst: a + 2,
                            eid: a + 1,
                        },
                        StackEdge {
                            src: a + 2,
                            dst: a,
                            eid: a + 2,
                        },
                    ],
                    a,
                    a + 1,
                )
            })
            .collect::<Vec<_>>();
        let headers = work.as_ptr();
        let edge_allocations = work
            .iter()
            .map(|comp| match &comp.edges {
                StackEdges::Packed(edges) => edges.as_ptr(),
                StackEdges::Plain(_) => panic!("expected packed input"),
            })
            .collect::<Vec<_>>();
        let mut next = 10_000;
        let out = combine_components_with_threads(Vec::new(), work, &mut next, 7);
        assert_eq!(next, 10_000);
        assert_eq!(out.as_ptr(), headers);
        for (index, comp) in out.iter().enumerate() {
            assert_eq!(comp.pole_a, (n - 1 - index) as u64 * 3);
            match &comp.edges {
                StackEdges::Packed(edges) => {
                    assert_eq!(edges.as_ptr(), edge_allocations[n - 1 - index]);
                }
                StackEdges::Plain(_) => panic!("unchanged input lost its packed allocation"),
            }
        }
    }

    #[test]
    fn parallel_combine_matches_serial_order_and_virtual_ids() {
        for n in [0, 1, 7, 1023, 1024, 1031] {
            for stride in [1, 31, usize::MAX] {
                for base in [0, U40_MAX + 1] {
                    let multi = vec![SplitComponent::new(
                        vec![StackEdge {
                            src: base + 8,
                            dst: base + 9,
                            eid: 999_999,
                        }],
                        base + 8,
                        base + 9,
                    )];
                    let work = (0..n)
                        .map(|index| {
                            let a = base + index as u64 * 100;
                            let eid = index as u64 * 100;
                            let pairs = if index % stride == 0 || index + 1 == n {
                                vec![
                                    (a + 2, a + 3),
                                    (a, a + 1),
                                    (a + 3, a + 2),
                                    (a, a + 1),
                                    (a + 1, a + 2),
                                ]
                            } else {
                                vec![(a + 2, a), (a, a + 1), (a + 1, a + 2)]
                            };
                            SplitComponent::new(
                                pairs
                                    .into_iter()
                                    .enumerate()
                                    .map(|(offset, (src, dst))| StackEdge {
                                        src,
                                        dst,
                                        eid: eid + offset as u64,
                                    })
                                    .collect(),
                                a + 3,
                                a,
                            )
                        })
                        .collect::<Vec<_>>();
                    let mut expected_next = U40_MAX - 2;
                    let mut expected = multi.clone();
                    for comp in work.iter().rev() {
                        expected.extend(
                            reference_internal_parallel_parts(comp.clone(), &mut expected_next)
                                .into_iter()
                                .rev(),
                        );
                    }
                    for threads in [1, 2, 7] {
                        let mut next = U40_MAX - 2;
                        let actual = combine_components_with_threads(
                            multi.clone(),
                            work.clone(),
                            &mut next,
                            threads,
                        );
                        assert_eq!(
                            actual, expected,
                            "n={n}, stride={stride}, base={base}, threads={threads}"
                        );
                        assert_eq!(next, expected_next);
                        let convert = |comps: Vec<SplitComponent>| {
                            comps
                                .into_iter()
                                .map(|comp| {
                                    SplitComponent::<StackEdges>::new(
                                        comp.edges,
                                        comp.pole_a,
                                        comp.pole_b,
                                    )
                                })
                                .collect()
                        };
                        let mut next = U40_MAX - 2;
                        let actual = combine_components_with_threads(
                            convert(multi.clone()),
                            convert(work.clone()),
                            &mut next,
                            threads,
                        );
                        assert_eq!(plain_component_parts(actual), expected);
                        assert_eq!(next, expected_next);
                    }
                }
            }
        }
    }

    #[test]
    fn packed_skeleton_edges_keep_virtual_pairs() {
        let virtual_id = U40_MAX - 2;
        let real = SkeletonEdge {
            src: NodeId(1),
            dst: NodeId(2),
            real_edge: EdgeId(U40_MAX - 1),
            virtual_id: INVALID,
            twin_tree_node: TreeNodeId::INVALID,
            twin_edge_idx: INVALID,
        };
        let virtual_edge = |src, dst| SkeletonEdge {
            src: NodeId(src),
            dst: NodeId(dst),
            real_edge: EdgeId::INVALID,
            virtual_id,
            twin_tree_node: TreeNodeId::INVALID,
            twin_edge_idx: INVALID,
        };
        let mut edges = PackedSkeletonEdges::with_capacity(4);
        edges.push(real);
        edges.push(virtual_edge(3, 4));
        edges.push(virtual_edge(5, 6));
        edges.push(virtual_edge(7, 8));
        edges.pair_virtual(1, 2, TreeNodeId(9), 10, TreeNodeId(11), 12);
        edges.clear_virtual(3);
        let pairs = PackedVirtualPairs {
            first_virtual: virtual_id,
            first_tree: PackedU40Column::filled(1, 9),
            first_edge: PackedU40Column::filled(1, 10),
            second_tree: PackedU40Column::filled(1, 11),
            second_edge: PackedU40Column::filled(1, 12),
        };
        let edge_words = edges.edges.as_ptr().cast::<u64>();
        let edges = PayloadSkeletonEdges::Packed { edges, pairs };
        let columns = edges.packed_columns().unwrap();
        assert_eq!(columns.edge_words, edge_words);
        assert_eq!(columns.edge_count, 4);
        assert_eq!(columns.first_virtual, virtual_id);
        assert_eq!(columns.first_tree_low, &[9]);
        assert_eq!(columns.second_edge_low, &[12]);
        assert_eq!(edges.get(0), real);
        assert_eq!(
            edges.get(1),
            SkeletonEdge {
                twin_tree_node: TreeNodeId(11),
                twin_edge_idx: 12,
                ..virtual_edge(3, 4)
            }
        );
        assert_eq!(
            edges.get(2),
            SkeletonEdge {
                twin_tree_node: TreeNodeId(9),
                twin_edge_idx: 10,
                ..virtual_edge(5, 6)
            }
        );
        let unmatched = edges.get(3);
        assert_eq!(unmatched.src, NodeId(7));
        assert_eq!(unmatched.dst, NodeId(8));
        assert_eq!(unmatched.real_edge, EdgeId::INVALID);
        assert_eq!(unmatched.virtual_id, INVALID);
    }

    #[test]
    fn compact_payload_requires_a_real_memory_gain() {
        assert!(!compact_payload_saves_enough(
            1_000_000, 1_000_000, 1_000_000
        ));
        assert!(compact_payload_saves_enough(
            10_000_000, 10_000_000, 10_000_000,
        ));
        assert!(!compact_payload_saves_enough(
            1_000_000, 10_000_000, 11_000_000,
        ));
    }

    #[test]
    fn large_component_classification_keeps_p_and_s_exact() {
        let parallel: Vec<StackEdge> = (0..100)
            .map(|eid| StackEdge {
                src: 0,
                dst: 1,
                eid,
            })
            .collect();
        assert_eq!(
            classify_component_info_bounded(
                &SplitComponent::<Vec<StackEdge>>::new(parallel, 0, 1),
                u64::MAX,
                usize::MAX,
            )
            .0,
            ComponentClass::Known(SpqrNodeType::P)
        );

        let cycle: Vec<StackEdge> = (0..100)
            .map(|node| StackEdge {
                src: node,
                dst: (node + 1) % 100,
                eid: node,
            })
            .collect();
        assert_eq!(
            classify_component_info_bounded(
                &SplitComponent::<Vec<StackEdge>>::new(cycle, 0, 1),
                u64::MAX,
                usize::MAX,
            )
            .0,
            ComponentClass::Known(SpqrNodeType::S)
        );

        let mut rigid: Vec<StackEdge> = Vec::with_capacity(100);
        rigid.push(StackEdge {
            src: 0,
            dst: 1,
            eid: 0,
        });
        rigid.push(StackEdge {
            src: 0,
            dst: 1,
            eid: 1,
        });
        rigid.push(StackEdge {
            src: 0,
            dst: 2,
            eid: 2,
        });
        for node in 3..100 {
            rigid.push(StackEdge {
                src: node - 1,
                dst: node,
                eid: node,
            });
        }
        let rigid = SplitComponent::<Vec<StackEdge>>::new(rigid, 0, 1);
        assert_eq!(
            classify_component_info_bounded(&rigid, 50, usize::MAX),
            (ComponentClass::Known(SpqrNodeType::R), Some(99))
        );
    }

    #[test]
    fn bounded_component_classification_matches_dense_fallback() {
        fn classify<CE: ComponentEdges>(
            comps: &[SplitComponent<CE>],
            node_count: usize,
            real_edge_count: u64,
            hash_node_limit: usize,
        ) -> (Vec<SpqrNodeType>, Option<u64>) {
            let mut out = vec![SpqrNodeType::R; comps.len()];
            let mut deferred = Vec::new();
            let mut max_virtual = None;
            for (index, comp) in comps.iter().enumerate() {
                let (classification, component_max) =
                    classify_component_info_bounded(comp, real_edge_count, hash_node_limit);
                match classification {
                    ComponentClass::Known(node_type) => out[index] = node_type,
                    ComponentClass::NeedsDense => deferred.push(index),
                }
                if let Some(value) = component_max {
                    max_virtual =
                        Some(max_virtual.map_or(value, |current: u64| current.max(value)));
                }
            }
            if !deferred.is_empty() {
                classify_deferred_components(comps, node_count, &deferred, &mut out);
            }
            (out, max_virtual)
        }

        fn check<CE: ComponentEdges>() {
            let parallel = (0..100)
                .map(|eid| StackEdge {
                    src: 0,
                    dst: 1,
                    eid,
                })
                .collect();
            let cycle = (0..100)
                .map(|node| StackEdge {
                    src: node + 2,
                    dst: (node + 1) % 100 + 2,
                    eid: node + 100,
                })
                .collect();
            let path = (0..100)
                .map(|node| StackEdge {
                    src: node + 102,
                    dst: node + 103,
                    eid: node + 200,
                })
                .collect();
            let comps: Vec<SplitComponent<CE>> = vec![
                SplitComponent::new(parallel, 0, 1),
                SplitComponent::new(cycle, 2, 3),
                SplitComponent::new(path, 102, 103),
            ];
            let expected = classify(&comps, 203, 10, usize::MAX);
            assert_eq!(
                expected,
                (
                    vec![SpqrNodeType::P, SpqrNodeType::S, SpqrNodeType::R],
                    Some(299)
                )
            );
            for limit in [1, 2, 4, 8] {
                assert_eq!(classify(&comps, 203, 10, limit), expected);
            }
        }

        check::<Vec<StackEdge>>();
        check::<StackEdges>();
    }

    #[test]
    fn dense_component_classification_reuses_marks_after_generation_wrap() {
        let mut comps = Vec::new();
        for component in 0..130u64 {
            let first = component * 65;
            let edges = (0..65)
                .map(|node| StackEdge {
                    src: first + node,
                    dst: first + (node + 1) % 65,
                    eid: first + node,
                })
                .collect();
            comps.push(SplitComponent::<Vec<StackEdge>>::new(
                edges,
                first,
                first + 1,
            ));
        }
        let mut out = vec![SpqrNodeType::R; comps.len()];
        let mut deferred = Vec::new();
        for (index, comp) in comps.iter().enumerate() {
            assert_eq!(
                classify_component_info_bounded(comp, u64::MAX, 1).0,
                ComponentClass::NeedsDense
            );
            deferred.push(index);
        }
        classify_deferred_components(&comps, 130 * 65, &deferred, &mut out);
        assert!(out.iter().all(|&node_type| node_type == SpqrNodeType::S));
    }

    #[test]
    fn bounded_parallel_edge_split_matches_general_split() {
        let triangle = Graph::from_edge_arrays(3, &[0, 1, 2, 0], &[1, 2, 0, 0]);
        let mut next_virtual = triangle.num_edges() as u64;
        assert!(matches!(
            split_multi_edges_bounded::<Vec<StackEdge>>(&triangle, &mut next_virtual),
            Some(MultiEdgeSplit::Simple)
        ));

        let source = [2, 0, 1, 3, 1, 2, 4];
        let target = [0, 2, 3, 1, 3, 4, 4];
        let graph = Graph::from_edge_arrays(5, &source, &target);
        let loops = [false, false, false, false, false, false, true];
        let mut bounded_next = graph.num_edges() as u64;
        let bounded =
            split_multi_edges_bounded::<Vec<StackEdge>>(&graph, &mut bounded_next).unwrap();
        let mut general_next = graph.num_edges() as u64;
        let general = split_multi_edges::<Vec<StackEdge>>(
            &graph,
            &mut general_next,
            SelfLoopFlags::from_slice(&loops),
        );
        match bounded {
            MultiEdgeSplit::Simple => panic!("parallel edges were not found"),
            MultiEdgeSplit::Split(components, synthetic, consumed) => {
                assert_eq!(components, general.0);
                assert_eq!(synthetic, general.1);
                assert_eq!(consumed, general.2);
                assert_split_work_graph_is_simple(
                    &graph,
                    &synthetic,
                    &consumed,
                    SelfLoopFlags::from_slice(&loops),
                );
            }
        }
        assert_eq!(bounded_next, general_next);

        let mut source = Vec::new();
        let mut target = Vec::new();
        for node in 1..=BOUNDED_MULTI_EDGES_PER_NODE as u64 + 1 {
            source.push(0);
            target.push(node);
        }
        let graph = Graph::from_edge_arrays(BOUNDED_MULTI_EDGES_PER_NODE + 2, &source, &target);
        let mut next_virtual = graph.num_edges() as u64;
        assert!(split_multi_edges_bounded::<Vec<StackEdge>>(&graph, &mut next_virtual,).is_none());
    }

    #[test]
    fn packed_relabel_columns_match_plain_tree() {
        fn build<C: U64Column>(graph: &Graph) -> SpqrTree {
            let mut view = GraphRef(graph);
            build_spqr_tree_filtered_view_impl::<_, GeneralTreeAssembly, Vec<StackEdge>, C>(
                &mut view,
                SelfLoopFlags::none(),
                None,
                MultiEdgeMode::General,
                true,
            )
        }

        let graph =
            Graph::from_edge_arrays(4, &[0, 0, 0, 1, 2, 3, 0, 1], &[1, 1, 2, 2, 3, 0, 3, 3]);
        assert!(build::<PackedU40Column>(&graph) == build::<Vec<u64>>(&graph));
    }

    #[test]
    fn parallel_pair_runs_match_serial_split() {
        fn check<CE: ComponentEdges>(graph: &Graph) {
            let mut serial_next = graph.num_edges() as u64;
            let serial = split_multi_edges_with_record_threads::<PackedU40PairEdge, CE>(
                graph,
                &mut serial_next,
                SelfLoopFlags::none(),
                1,
            );
            let mut parallel_next = graph.num_edges() as u64;
            let parallel = split_multi_edges_with_record_threads::<PackedU40PairEdge, CE>(
                graph,
                &mut parallel_next,
                SelfLoopFlags::none(),
                3,
            );
            assert_eq!(parallel, serial);
            assert_eq!(parallel_next, serial_next);
            assert_split_work_graph_is_simple(
                graph,
                &parallel.1,
                &parallel.2,
                SelfLoopFlags::none(),
            );
        }

        const EDGE_COUNT: usize = 1_000_032;
        let pairs = [(0, 1), (2, 0), (1, 3), (4, 2), (3, 5)];
        let mut source = Vec::with_capacity(EDGE_COUNT);
        let mut target = Vec::with_capacity(EDGE_COUNT);
        for edge in 0..EDGE_COUNT {
            let (a, b) = pairs[edge % pairs.len()];
            if edge & 1 == 0 {
                source.push(a);
                target.push(b);
            } else {
                source.push(b);
                target.push(a);
            }
        }
        let graph = Graph::from_edge_arrays(6, &source, &target);
        check::<Vec<StackEdge>>(&graph);
        check::<StackEdges>(&graph);
    }

    #[test]
    fn compact_counts_keep_overflow_updates_exact() {
        let mut counts = CountColumn::zeros(3);
        counts.set_value(0, 254);
        counts.add_value(0, 1);
        counts.set_value(1, 500);
        counts.add_value(1, -200);
        assert_eq!(counts.value(0), 255);
        assert_eq!(counts.value(1), 300);
        assert_eq!(counts.overflow.len(), 2);

        counts.add_value(0, -1);
        counts.add_value(1, -46);
        assert_eq!(counts.value(0), 254);
        assert_eq!(counts.value(1), 254);
        assert!(counts.overflow.is_empty());

        let mut pushed = CountColumn::with_capacity(2);
        pushed.push_value(7);
        pushed.push_value(255);
        assert_eq!(pushed.value(0), 7);
        assert_eq!(pushed.value(1), 255);
    }

    #[test]
    #[should_panic(expected = "negative count")]
    fn compact_counts_reject_underflow() {
        let mut counts = CountColumn::zeros(1);
        counts.add_value(0, -1);
    }

    #[test]
    fn packed_parallel_pairs_keep_tuple_order() {
        let input = [
            ((1u64 << 32) + 9, 7, 5),
            (U40_MAX - 2, (1u64 << 39) + 3, U40_MAX - 4),
            (17, 3, 8),
            (3, 17, 2),
            ((1u64 << 39) + 1, (1u64 << 39) + 2, 0),
        ];
        let mut expected = input
            .into_iter()
            .map(|(a, b, eid)| (a.min(b), a.max(b), eid))
            .collect::<Vec<_>>();
        expected.sort_unstable();

        let mut packed = input
            .into_iter()
            .map(|(a, b, eid)| PackedU40PairEdge::from_edge(a, b, eid))
            .collect::<Vec<_>>();
        packed.sort_unstable();
        let decoded = packed
            .into_iter()
            .map(|edge| {
                let (a, b) = edge.endpoints();
                (a, b, edge.eid())
            })
            .collect::<Vec<_>>();

        assert_eq!(decoded, expected);
        assert_eq!(std::mem::size_of::<CompactPairEdge>(), 16);
        assert_eq!(std::mem::size_of::<PackedU40PairEdge>(), 16);
        assert_eq!(std::mem::size_of::<FullPairEdge>(), 24);
    }

    #[test]
    fn packed_i40_column_round_trip() {
        let input = [-(1i64 << 39), -9, -1, 0, 1, (1i64 << 39) - 1];
        let mut values = PackedI40Column::with_capacity(input.len());
        for value in input {
            values.push_value(value);
        }
        for (index, expected) in input.into_iter().enumerate() {
            assert_eq!(values.value(index), expected);
        }
        values.add_value(3, -7);
        assert_eq!(values.value(3), -7);
    }

    #[test]
    fn packed_radix_pairs_match_plain_pairs() {
        let keys = vec![(1u64 << 39) + 5, 7, (1u64 << 32) + 1, 7, U40_MAX - 2, 0];
        let values = vec![3, 4, (1u64 << 33) + 8, 2, 1, 9];
        let mut plain_keys = keys.clone();
        let mut plain_values = values.clone();
        let mut plain_tmp_keys = vec![0; keys.len()];
        let mut plain_tmp_values = vec![0; keys.len()];
        radix_sort_u64_pairs(
            &mut plain_keys,
            &mut plain_values,
            &mut plain_tmp_keys,
            &mut plain_tmp_values,
        );

        let mut packed_keys = PackedU40Column::with_capacity(keys.len());
        let mut packed_values = PackedU40Column::with_capacity(keys.len());
        for &value in &keys {
            packed_keys.push_value(value);
        }
        for &value in &values {
            packed_values.push_value(value);
        }
        let mut packed_tmp_keys = PackedU40Column::filled(packed_keys.len(), 0);
        let mut packed_tmp_values = PackedU40Column::filled(packed_values.len(), 0);
        radix_sort_u64_pairs(
            &mut packed_keys,
            &mut packed_values,
            &mut packed_tmp_keys,
            &mut packed_tmp_values,
        );

        for index in 0..plain_keys.len() {
            assert_eq!(packed_keys.value(index), plain_keys[index]);
            assert_eq!(packed_values.value(index), plain_values[index]);
        }
    }

    #[test]
    fn component_radix_width_follows_endpoints_independently_of_indices() {
        fn sorted_indices<C: U64Column>(comp: &SplitComponent, passes: usize) -> Vec<u64> {
            let mut order = C::filled(comp.edges.len(), 0);
            let mut scratch = C::filled(comp.edges.len(), 0);
            for index in 0..comp.edges.len() {
                order.set_value(index, index as u64);
            }
            radix_sort_component_indices(comp, &mut order, &mut scratch, passes);
            (0..order.len()).map(|index| order.value(index)).collect()
        }

        for (max_endpoint, passes) in [
            (u32::MAX as u64 - 1, 2),
            (u32::MAX as u64, 2),
            (u32::MAX as u64 + 1, 3),
            (U40_MAX - 1, 3),
            (U40_MAX, 3),
            (U40_MAX + 1, 4),
            (u64::MAX - 1, 4),
        ] {
            assert_eq!(endpoint_radix_passes(max_endpoint), passes);
            let pairs = [
                (max_endpoint, 0),
                (1, max_endpoint),
                (max_endpoint, 1),
                (0, max_endpoint),
                (max_endpoint / 2, max_endpoint / 2 + 1),
                (3, 2),
                (1, 0),
                (max_endpoint, max_endpoint - 1),
            ];
            let edges = (0..80)
                .map(|index| {
                    let (src, dst) = pairs[index % pairs.len()];
                    StackEdge {
                        src,
                        dst,
                        // edge ids don't decide the index or key width either
                        eid: (1u64 << 55) + index as u64,
                    }
                })
                .collect();
            let comp = SplitComponent::<Vec<StackEdge>>::new(edges, 0, 1);
            let mut expected = (0..comp.edges.len() as u64).collect::<Vec<_>>();
            expected.sort_by_key(|&index| {
                let edge = comp.edges[index as usize];
                (edge.src.min(edge.dst), edge.src.max(edge.dst))
            });
            assert_eq!(sorted_indices::<PackedU40Column>(&comp, passes), expected);
            assert_eq!(sorted_indices::<Vec<u64>>(&comp, passes), expected);

            let mut next = 1u64 << 56;
            let mut reference_next = next;
            let expected_split = split_internal_parallels_sorted::<Vec<u64>, _>(
                comp.clone(),
                &mut reference_next,
                4,
            );
            let split = split_internal_parallels(comp, &mut next);
            assert_eq!(split, expected_split);
            assert_eq!(next, reference_next);
        }
    }

    fn triconn_with_columns<C: SlotColumn<C>, S: I64Column, V: VirtualValueColumn>(
        graph: &Graph,
        consumed: &[bool],
        use_edge_ids_as_slots: bool,
    ) -> (Vec<SplitComponent>, u64) {
        triconn_with_rank_columns::<C, S, S, V>(graph, consumed, use_edge_ids_as_slots)
    }

    fn triconn_with_rank_columns<
        C: SlotColumn<C>,
        S: I64Column,
        R: I64Column,
        V: VirtualValueColumn,
    >(
        graph: &Graph,
        consumed: &[bool],
        use_edge_ids_as_slots: bool,
    ) -> (Vec<SplitComponent>, u64) {
        triconn_with_slot_columns::<C, S, R, V, C>(graph, consumed, use_edge_ids_as_slots)
    }

    fn triconn_with_slot_columns<
        C: U64Column,
        S: I64Column,
        R: I64Column,
        V: VirtualValueColumn,
        A: SlotColumn<C>,
    >(
        graph: &Graph,
        consumed: &[bool],
        use_edge_ids_as_slots: bool,
    ) -> (Vec<SplitComponent>, u64) {
        let mut graph = graph.clone();
        let mut next_virtual = graph.num_edges() as u64;
        let reference = EdgeId(0);
        let mut view = GraphMut::<true>(&mut graph);
        let components = triconn_decompose_impl::<C, S, R, V, A, Vec<StackEdge>, _>(
            &mut view,
            reference,
            &mut next_virtual,
            consumed,
            use_edge_ids_as_slots,
        );
        (components, next_virtual)
    }

    #[test]
    fn local_nodes_reject_stale_component_indices() {
        fn check<C: U64Column, M: NodeMappingStorage, const ABSOLUTE: bool>() {
            let mut local = C::filled(8, 0);
            let mut mapping = M::empty();
            let mut expected_mapping = Vec::new();
            for nodes in [
                &[0, 2, 4, 0, 2][..],
                &[4, 0, 1, 2, 4][..],
                &[7, 6, 5, 4, 3, 2, 1, 0, 7][..],
                &[1, 0, 1][..],
                &[][..],
                &[0, 7, 0, 7][..],
            ] {
                let start = mapping.node_count();
                let mut count = 0;
                let mut expected = Vec::new();
                for &node in nodes {
                    let want = match expected.iter().position(|&value| value == node) {
                        Some(index) => index,
                        None => {
                            expected.push(node);
                            expected.len() - 1
                        }
                    };
                    assert_eq!(
                        local_node::<C, M, ABSOLUTE>(node, &mut local, start, &mut mapping, &mut count),
                        want as u64,
                    );
                }
                assert_eq!(count as usize, expected.len());
                expected_mapping.extend(expected.into_iter().map(NodeId));
                assert_eq!(mapping.node_count(), expected_mapping.len());
                for (index, &node) in expected_mapping.iter().enumerate() {
                    assert_eq!(mapping.node(index), node);
                }
            }
        }
        check::<Vec<u64>, Vec<NodeId>, false>();
        check::<PackedU40Column, Vec<NodeId>, false>();
        check::<Vec<u64>, PackedU40Column, false>();
        check::<PackedU40Column, PackedU40Column, false>();
        check::<Vec<u64>, Vec<NodeId>, true>();
        check::<PackedU40Column, Vec<NodeId>, true>();
        check::<Vec<u64>, PackedU40Column, true>();
        check::<PackedU40Column, PackedU40Column, true>();
    }

    #[test]
    fn absolute_mapping_indices_keep_column_boundaries() {
        for (edges, components, fits) in [
            (0, 0, true),
            (U40_MAX as usize / 2, 0, true),
            (U40_MAX as usize / 2, 1, false),
            (0, U40_MAX as usize / 2 + 1, false),
            (usize::MAX, usize::MAX, false),
        ] {
            assert_eq!(
                absolute_mapping_indices_fit::<PackedU40Column>(edges, components),
                fits,
            );
        }
        assert!(absolute_mapping_indices_fit::<Vec<u64>>(
            U40_MAX as usize,
            U40_MAX as usize,
        ));
        assert!(!absolute_mapping_indices_fit::<Vec<u64>>(usize::MAX, usize::MAX));
    }

    #[test]
    fn packed_triconn_columns_match_plain_columns() {
        let check = |graph: &Graph| {
            let plain = triconn_with_columns::<Vec<u64>, Vec<i64>, Vec<u32>>(graph, &[], true);
            let packed =
                triconn_with_columns::<PackedU40Column, PackedI40Column, PackedU40Column>(graph, &[], true);
            assert_eq!(packed, plain);
            let packed_u32 =
                triconn_with_columns::<PackedU40Column, PackedI40Column, Vec<u32>>(graph, &[], true);
            assert_eq!(packed_u32, plain);
            let compact_ranks = triconn_with_rank_columns::<
                Vec<u64>,
                Vec<i64>,
                CompactRankColumn,
                Vec<u32>,
            >(graph, &[], true);
            assert_eq!(compact_ranks, plain);
            let packed_compact_ranks = triconn_with_rank_columns::<
                PackedU40Column,
                PackedI40Column,
                CompactRankColumn,
                Vec<u32>,
            >(graph, &[], true);
            assert_eq!(packed_compact_ranks, plain);
            let explicit = triconn_with_columns::<Vec<u64>, Vec<i64>, Vec<u32>>(graph, &[], false);
            assert_eq!(plain, explicit);
            let explicit_packed =
                triconn_with_columns::<PackedU40Column, PackedI40Column, PackedU40Column>(
                    graph, &[], false,
                );
            assert_eq!(packed, explicit_packed);
            let component_types =
                classify_components_parallel(&plain.0, graph.num_nodes(), graph.num_edges()).0;

            let plain_tree = assemble_spqr_tree_impl::<
                Vec<u64>,
                Vec<SkeletonEdge>,
                Vec<NodeId>,
                true,
                true,
                Vec<StackEdge>,
            >(
                graph.num_nodes(),
                graph.num_edges(),
                plain.0.clone(),
                component_types.clone(),
                plain.1,
            )
            .into_tree();
            let packed_tree = assemble_spqr_tree_impl::<
                PackedU40Column,
                Vec<SkeletonEdge>,
                Vec<NodeId>,
                true,
                true,
                Vec<StackEdge>,
            >(
                graph.num_nodes(),
                graph.num_edges(),
                plain.0.clone(),
                component_types.clone(),
                plain.1,
            )
            .into_tree();
            assert!(packed_tree == plain_tree);

            let payload_plain = assemble_spqr_tree_impl::<
                PackedU40Column,
                Vec<SkeletonEdge>,
                Vec<NodeId>,
                false,
                false,
                Vec<StackEdge>,
            >(
                graph.num_nodes(),
                graph.num_edges(),
                plain.0.clone(),
                component_types.clone(),
                plain.1,
            )
            .into_payload_tree()
            .into_tree();
            let payload_packed = assemble_spqr_tree_impl::<
                PackedU40Column,
                PackedSkeletonEdges,
                PackedU40Column,
                false,
                false,
                Vec<StackEdge>,
            >(
                graph.num_nodes(),
                graph.num_edges(),
                plain.0.clone(),
                component_types.clone(),
                plain.1,
            )
            .into_payload_tree();
            assert!(payload_packed.plain_node_mapping().is_null());
            let payload_packed = payload_packed.into_tree();
            assert!(payload_packed == payload_plain);
        };

        for nodes in 3usize..16 {
            let mut src = Vec::new();
            let mut dst = Vec::new();
            for node in 0..nodes {
                src.push(node as u64);
                dst.push(((node + 1) % nodes) as u64);
            }
            for left in 0..nodes {
                for right in left + 2..nodes {
                    if left == 0 && right + 1 == nodes {
                        continue;
                    }
                    if (left * 17 + right * 31 + nodes) % 5 == 0 {
                        src.push(left as u64);
                        dst.push(right as u64);
                    }
                }
            }
            let graph = Graph::from_edge_arrays(nodes, &src, &dst);
            check(&graph);
        }

        let mut state = 0x9e3779b97f4a7c15u64;
        for _ in 0..512 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let nodes = 3 + (state as usize % 18);
            let mut src = Vec::new();
            let mut dst = Vec::new();
            for node in 0..nodes {
                src.push(node as u64);
                dst.push(((node + 1) % nodes) as u64);
            }
            for left in 0..nodes {
                for right in left + 2..nodes {
                    if left == 0 && right + 1 == nodes {
                        continue;
                    }
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    if state & 3 == 0 {
                        src.push(left as u64);
                        dst.push(right as u64);
                    }
                }
            }
            check(&Graph::from_edge_arrays(nodes, &src, &dst));
        }
    }

    #[test]
    fn missing_work_edge_uses_explicit_adjacency_slots() {
        let graph = Graph::from_edge_arrays(
            5,
            &[0, 1, 2, 3, 4, 0, 1],
            &[1, 2, 3, 4, 0, 2, 3],
        );
        let consumed = [false, false, false, false, false, true, false];
        let result =
            triconn_with_columns::<Vec<u64>, Vec<i64>, Vec<u32>>(&graph, &consumed, true);
        let explicit =
            triconn_with_columns::<Vec<u64>, Vec<i64>, Vec<u32>>(&graph, &consumed, false);
        assert_eq!(result, explicit);
        assert!(result.0.iter().all(|component| {
            component.edges.iter().all(|edge| edge.eid != 5)
        }));
    }

    #[test]
    fn packed_remainder_matches_plain_triconn() {
        let check = |graph: &Graph| {
            let plain =
                triconn_with_columns::<PackedU40Column, PackedI40Column, PackedU40Column>(graph, &[], true);

            let mut graph = graph.clone();
            let mut next_virtual = graph.num_edges() as u64;
            let mut view = GraphMut::<true>(&mut graph);
            let packed = triconn_decompose_impl::<
                PackedU40Column,
                PackedI40Column,
                PackedI40Column,
                PackedU40Column,
                PackedU40Column,
                StackEdges,
                _,
            >(&mut view, EdgeId(0), &mut next_virtual, &[], true);
            let unpacked = packed
                .into_iter()
                .map(|component| SplitComponent {
                    edges: (0..component.edges.len())
                        .map(|index| component.edges.get(index))
                        .collect(),
                    pole_a: component.pole_a,
                    pole_b: component.pole_b,
                })
                .collect::<Vec<SplitComponent>>();

            assert_eq!(unpacked, plain.0);
            assert_eq!(next_virtual, plain.1);
        };

        let graphs = [
            Graph::from_edge_arrays(4, &[0, 1, 2, 3, 0, 1], &[1, 2, 3, 0, 2, 3]),
            Graph::from_edge_arrays(
                6,
                &[0, 1, 2, 3, 4, 5, 0, 1, 2, 3],
                &[1, 2, 3, 4, 5, 0, 3, 4, 5, 0],
            ),
        ];
        for graph in &graphs {
            check(graph);
        }
    }

    #[test]
    fn source_phi_order_matches_global_stable_order_with_ties_and_gaps() {
        fn check<C: U64Column>(nodes: usize, input: &[Option<(usize, u64)>]) {
            let mut expected_offsets = C::filled(nodes + 1, 0);
            let mut keys = C::with_capacity(input.len());
            let mut edges = C::with_capacity(input.len());
            for (edge, &entry) in input.iter().enumerate() {
                if let Some((source, phi)) = entry {
                    keys.push_value(phi);
                    edges.push_value(edge as u64);
                    expected_offsets.set_value(source + 1, expected_offsets.value(source + 1) + 1);
                }
            }
            for source in 0..nodes {
                expected_offsets.set_value(
                    source + 1,
                    expected_offsets.value(source + 1) + expected_offsets.value(source),
                );
            }
            let count = edges.len();
            let mut expected = C::filled(count, 0);
            let mut scratch = C::filled(count, 0);
            radix_sort_u64_pairs(&mut keys, &mut edges, &mut expected, &mut scratch);
            for index in (0..count).rev() {
                let edge = edges.value(index);
                let source = input[edge as usize].unwrap().0;
                let position = expected_offsets.value(source + 1) - 1;
                expected_offsets.set_value(source + 1, position);
                expected.set_value(position as usize, edge);
            }
            for source in 1..nodes {
                expected_offsets.set_value(source, expected_offsets.value(source + 1));
            }
            expected_offsets.set_value(nodes, count as u64);

            let mut offsets = C::filled(nodes + 1, 0);
            let mut ordered = C::with_capacity(0);
            assert_eq!(
                order_edges_by_source_phi::<C, C>(
                    nodes, input.len(), &mut offsets, &mut ordered,
                    |edge| input[edge].map(|(source, _)| source),
                    |edge| input[edge].unwrap().1,
                ),
                count,
            );
            for index in 0..=nodes {
                assert_eq!(offsets.value(index), expected_offsets.value(index));
            }
            for index in 0..count {
                assert_eq!(ordered.value(index), expected.value(index));
            }

            // u32 offsets and edge ids with `C` phi keys
            let mut offsets = U32SlotColumn::filled(nodes + 1, 0);
            let mut ordered = U32SlotColumn::with_capacity(0);
            assert_eq!(
                order_edges_by_source_phi::<U32SlotColumn, C>(
                    nodes, input.len(), &mut offsets, &mut ordered,
                    |edge| input[edge].map(|(source, _)| source),
                    |edge| input[edge].unwrap().1,
                ),
                count,
            );
            for index in 0..=nodes {
                assert_eq!(offsets.value(index), expected_offsets.value(index));
            }
            for index in 0..count {
                assert_eq!(ordered.value(index), expected.value(index));
            }
        }

        check::<Vec<u64>>(0, &[]);
        check::<PackedU40Column>(0, &[]);
        let mut state = 0x346aaf53d32904b7u64;
        for nodes in [1, 2, 7, 65, 257] {
            for count in [0, 1, 2, 64, 65, 1025, 8193, 65537] {
                let input = (0..count).map(|edge| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    if state % 7 == 0 {
                        None
                    } else {
                        let source = if edge % 3 == 0 { 0 } else { state as usize % nodes };
                        let phi = if edge % 5 == 0 { (state % 11) + 1 } else { (state >> 27) + 1 };
                        Some((source, phi))
                    }
                }).collect::<Vec<_>>();
                check::<Vec<u64>>(nodes, &input);
                check::<PackedU40Column>(nodes, &input);
            }
        }
        check::<Vec<u64>>(2, &[Some((0, u64::MAX - 1)), None, Some((0, 1u64 << 57)), Some((0, 1))]);
    }

    #[test]
    fn component_compaction_keeps_headers_and_types_in_place() {
        let edge = |eid| StackEdge { src: 0, dst: 1, eid };
        let mut comps = vec![
            SplitComponent::<StackEdges>::new(Vec::new(), 0, 1),
            SplitComponent { edges: StackEdges::Plain(vec![edge(0), edge(1)]), pole_a: 0, pole_b: 1 },
            SplitComponent::<StackEdges>::new(Vec::new(), 2, 3),
            SplitComponent { edges: StackEdges::Plain(vec![edge(2)]), pole_a: 4, pole_b: 5 },
        ];
        let pointer = comps.as_ptr();
        let capacity = comps.capacity();
        let kinds = compact_components_in_place(
            &mut comps,
            vec![SpqrNodeType::R, SpqrNodeType::P, SpqrNodeType::S, SpqrNodeType::R],
        );
        assert_eq!(comps.as_ptr(), pointer);
        assert_eq!(comps.capacity(), capacity);
        assert_eq!(kinds, [SpqrNodeType::P, SpqrNodeType::R]);
        assert_eq!(comps.len(), 2);
        assert_eq!((comps[0].pole_a, comps[1].pole_a), (0, 4));
        assert!(comps.iter().all(|comp| matches!(comp.edges, StackEdges::Packed(_))));
        assert_eq!(comps[0].edges.get(1), edge(1));

        let mut no_virtual = vec![
            SplitComponent::<Vec<StackEdge>>::new(Vec::new(), 0, 1),
            SplitComponent::<Vec<StackEdge>>::new(vec![edge(0), edge(1)], 0, 1),
            SplitComponent::<Vec<StackEdge>>::new(Vec::new(), 2, 3),
        ];
        let pointer = no_virtual.as_ptr();
        assert_eq!(merge_same_type_components(&mut no_virtual, 4, 2), [SpqrNodeType::P]);
        assert_eq!(no_virtual.as_ptr(), pointer);
        assert_eq!(no_virtual.len(), 1);
    }

    #[test]
    fn packed_component_merge_matches_plain_merge() {
        let edge = |src, dst, eid| StackEdge { src, dst, eid };
        let input = vec![
            SplitComponent::new(vec![edge(0, 1, 0), edge(0, 1, 1), edge(0, 1, 10)], 0, 1),
            SplitComponent::new(vec![edge(0, 1, 2), edge(0, 1, 3), edge(0, 1, 10)], 0, 1),
            SplitComponent::new(vec![edge(1, 2, 4), edge(2, 3, 5), edge(3, 1, 6)], 1, 2),
        ];
        let types = classify_components_parallel(&input, 4, 10).0;
        let mut plain = input.clone();
        let mut packed = input;
        let plain_types = merge_same_type_components_impl::<Vec<u64>, Vec<StackEdge>, false>(
            &mut plain,
            10,
            types.clone(),
            1,
        );
        let packed_types = merge_same_type_components_impl::<PackedU40Column, Vec<StackEdge>, true>(
            &mut packed,
            10,
            types,
            1,
        );
        assert_eq!(packed, plain);
        assert_eq!(packed_types, plain_types);
    }

    #[test]
    fn payload_tree_canonicalizes_to_the_same_tree() {
        let mut state = 0x6a09e667f3bcc909u64;
        for _ in 0..512 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let nodes = 4 + state as usize % 17;
            let mut sources = Vec::new();
            let mut targets = Vec::new();
            for node in 0..nodes {
                sources.push(node as u64);
                targets.push(((node + 1) % nodes) as u64);
            }
            for left in 0..nodes {
                for right in left + 2..nodes {
                    if left == 0 && right + 1 == nodes {
                        continue;
                    }
                    state = state
                        .wrapping_mul(2862933555777941757)
                        .wrapping_add(3037000493);
                    if state % 4 == 0 {
                        sources.push(left as u64);
                        targets.push(right as u64);
                    }
                }
            }

            let graph = Graph::from_edge_arrays(nodes, &sources, &targets);
            let normal = build_spqr(&graph).tree;
            let mut releasing_graph = graph.clone();
            let mut payload = build_spqr_payload_releasing(&mut releasing_graph)
                .tree
                .into_tree();
            assert!(payload.edge_to_tree_node.is_empty());
            assert!(payload.min_real_per_node.is_empty());

            payload.recompute_min_real_per_node();
            payload.canonicalize_root();
            payload.canonicalize_skeleton_node_order();
            payload.canonicalize_skeleton_edge_orientation();
            payload.move_root_to_zero();
            payload.edge_to_tree_node = normal.edge_to_tree_node.clone();
            payload.min_real_per_node = normal.min_real_per_node.clone();
            assert!(payload == normal);
        }
    }

    #[test]
    fn releasing_work_graph_matches_the_copying_path() {
        fn endpoint_bytes(column: &NodeColumn) -> Vec<u8> {
            let u32_bytes = |values: &[u32]| {
                values.iter().flat_map(|value| value.to_ne_bytes()).collect::<Vec<_>>()
            };
            match column {
                NodeColumn::Compact(values) => u32_bytes(values),
                NodeColumn::SplitCompact { source, target, .. } => {
                    [u32_bytes(source), u32_bytes(target)].concat()
                }
                NodeColumn::Wide(values) => {
                    values.iter().flat_map(|value| value.to_ne_bytes()).collect()
                }
                NodeColumn::Packed { low, high } => {
                    [u32_bytes(low), high.clone()].concat()
                }
                NodeColumn::SplitPacked {
                    source_low, source_high, target_low, target_high, ..
                } => [
                    u32_bytes(source_low), source_high.clone(),
                    u32_bytes(target_low), target_high.clone(),
                ].concat(),
            }
        }

        let graph = Graph::from_edge_arrays(
            6,
            &[0, 0, 1, 2, 3, 4, 5, 0, 1, 3, 4],
            &[1, 1, 2, 3, 4, 5, 0, 3, 4, 3, 1],
        );
        let expected = build_spqr(&graph);
        let endpoints = (0..graph.targets.len())
            .map(|index| graph.targets.get(index).0)
            .collect::<Vec<_>>();
        let storages = [
            graph.targets.clone(),
            NodeColumn::SplitCompact {
                source: endpoints.iter().skip(1).step_by(2).map(|&node| node as u32).collect(),
                target: endpoints.iter().step_by(2).map(|&node| node as u32).collect(),
                target_ready: true,
            },
            NodeColumn::Wide(endpoints.clone()),
            NodeColumn::Packed {
                low: endpoints.iter().map(|&node| node as u32).collect(),
                high: vec![0; endpoints.len()],
            },
            NodeColumn::SplitPacked {
                source_low: endpoints.iter().skip(1).step_by(2).map(|&node| node as u32).collect(),
                source_high: vec![0; graph.num_edges()],
                target_low: endpoints.iter().step_by(2).map(|&node| node as u32).collect(),
                target_high: vec![0; graph.num_edges()],
                target_ready: true,
            },
        ];
        for storage in storages {
            let kind = std::mem::discriminant(&storage);
            let bytes = endpoint_bytes(&storage);
            let mut releasing_graph = graph.clone();
            let mut consuming_graph = graph.clone();
            consuming_graph.targets = storage.clone();
            releasing_graph.targets = storage;
            let actual = build_spqr_releasing::<false>(&mut releasing_graph, true);
            assert!(actual.tree == expected.tree);
            assert_eq!(actual.self_loops, expected.self_loops);
            assert_eq!(releasing_graph.num_nodes(), graph.num_nodes());
            assert_eq!(releasing_graph.num_edges(), graph.num_edges());
            assert_eq!(std::mem::discriminant(&releasing_graph.targets), kind);
            assert_eq!(endpoint_bytes(&releasing_graph.targets), bytes);
            assert!(releasing_graph.heads.is_empty());
            assert!(releasing_graph.next.is_empty());

            let consumed = build_spqr_releasing::<true>(&mut consuming_graph, true);
            assert!(consumed.tree == expected.tree);
            assert_eq!(consumed.self_loops, expected.self_loops);
            assert_eq!(consuming_graph.num_nodes(), graph.num_nodes());
            assert_eq!(consuming_graph.num_edges(), 0);
            assert!(consuming_graph.heads.is_empty());
            assert!(consuming_graph.next.is_empty());
        }
    }

    #[test]
    fn releasing_payload_work_graph_matches_the_copying_path() {
        let graph = Graph::from_edge_arrays(
            6,
            &[0, 0, 1, 2, 3, 4, 5, 0, 1, 3, 4],
            &[1, 1, 2, 3, 4, 5, 0, 3, 4, 3, 1],
        );
        let self_loops = (0..graph.num_edges())
            .map(|edge| {
                let edge = graph.edge(EdgeId(edge as u64));
                edge.src == edge.dst
            })
            .collect::<Vec<_>>();
        let mut view = GraphRef(&graph);
        let expected =
            build_spqr_tree_filtered_view_impl::<_, PayloadTreeAssembly, Vec<StackEdge>, Vec<u64>>(
                &mut view,
                SelfLoopFlags::from_slice(&self_loops),
                None,
                MultiEdgeMode::General,
                false,
            );
        let mut releasing_graph = graph.clone();
        let actual = build_spqr_payload_releasing(&mut releasing_graph).tree;
        assert!(actual.into_tree() == expected.into_tree());
    }

    #[test]
    fn payload_tree_keeps_small_skeleton_edges_plain() {
        let sources = [0, 0, 0, 1, 1, 2];
        let targets = [1, 2, 3, 2, 3, 3];
        let mut graph = Graph::from_edge_arrays(4, &sources, &targets);
        let payload = build_spqr_payload_releasing(&mut graph).tree;
        assert!(matches!(
            payload.skeleton_edges,
            PayloadSkeletonEdges::Plain(_)
        ));
    }

    #[test]
    fn payload_fast_paths_release_the_input_graph() {
        let mut graphs = [
            Graph::from_edge_arrays(0, &[], &[]),
            Graph::from_edge_arrays(2, &[0], &[1]),
            Graph::from_edge_arrays(2, &[0, 0, 0], &[1, 1, 1]),
            Graph::from_edge_arrays(4, &[0, 1, 2, 3], &[1, 2, 3, 0]),
        ];
        for graph in &mut graphs {
            let _ = build_spqr_payload_releasing(graph);
            assert_eq!(graph.num_edges(), 0);
        }
    }

    #[test]
    fn in_place_reroot_matches_bfs() {
        let make_tree = |parents: Vec<TreeNodeId>| {
            let n = parents.len();
            let mut offsets = vec![0u64; n + 1];
            for parent in &parents {
                if parent.is_valid() {
                    offsets[parent.idx() + 1] += 1;
                }
            }
            for i in 0..n {
                offsets[i + 1] += offsets[i];
            }
            let mut children = vec![TreeNodeId::INVALID; offsets[n] as usize];
            let mut write = offsets[..n].to_vec();
            for node in 0..n {
                let parent = parents[node];
                if parent.is_valid() {
                    children[write[parent.idx()] as usize] = TreeNodeId(node as u64);
                    write[parent.idx()] += 1;
                }
            }
            SpqrTree {
                root: TreeNodeId(0),
                node_types: vec![SpqrNodeType::R; n],
                node_parents: parents,
                children_offsets: offsets,
                children,
                skeleton_offsets: vec![0; n + 1],
                skeleton_edges: Vec::new(),
                node_mapping_offsets: vec![0; n + 1],
                node_mapping: Vec::new(),
                skeleton_num_nodes: vec![0; n],
                edge_to_tree_node: Vec::new(),
                min_real_per_node: vec![u64::MAX; n],
            }
        };

        let mut state = 0xbb67ae8584caa73bu64;
        for n in 2usize..128 {
            for _ in 0..32 {
                let mut parents = vec![TreeNodeId::INVALID; n];
                for node in 1..n {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    parents[node] = TreeNodeId((state as usize % node) as u64);
                }
                let mut tree = make_tree(parents.clone());
                state = state
                    .wrapping_mul(2862933555777941757)
                    .wrapping_add(3037000493);
                let root = state as usize % n;

                let mut adjacency = vec![Vec::new(); n];
                for node in 1..n {
                    let parent = parents[node].idx();
                    adjacency[node].push(parent);
                    adjacency[parent].push(node);
                }
                let mut expected = vec![TreeNodeId::INVALID; n];
                let mut stack = vec![root];
                while let Some(node) = stack.pop() {
                    for &next in &adjacency[node] {
                        if next != root && !expected[next].is_valid() {
                            expected[next] = TreeNodeId(node as u64);
                            stack.push(next);
                        }
                    }
                }

                tree.reroot(TreeNodeId(root as u64));
                assert_eq!(tree.node_parents, expected);
                let expected_tree = make_tree(expected);
                assert_eq!(tree.children_offsets, expected_tree.children_offsets);
                assert_eq!(tree.children, expected_tree.children);
            }
        }
    }

    #[test]
    fn c888_triconn_columns_fit_u40() {
        assert!(triconn_u40_fits(
            4_589_000_000,
            7_105_000_000,
            7_105_000_000,
        ));
        assert!(!triconn_u40_fits(
            (1usize << 39) / 3,
            7_105_000_000,
            7_105_000_000,
        ));
    }

    #[test]
    fn packed_triconn_columns_need_a_large_saving() {
        assert!(!triconn_packed_columns_save_enough(
            100_000_000,
            100_000_000,
            100_000_000,
        ));
        assert!(triconn_packed_columns_save_enough(
            955_000_000,
            1_107_000_000,
            1_107_000_000,
        ));
    }

    #[test]
    fn packed_edge_storage_builds_the_same_graph() {
        let mut graph = Graph::with_packed_edge_storage(3, 3).unwrap();
        {
            let low = graph.packed_edge_storage_low_mut().unwrap();
            for (edge, (&src, &dst)) in [0u32, 1, 2].iter().zip([1u32, 2, 0].iter()).enumerate() {
                low[edge * 2] = dst;
                low[edge * 2 + 1] = src;
            }
        }
        graph.packed_edge_storage_high_mut().unwrap().fill(0);
        assert!(graph.finalize_edge_storage());
        assert_eq!(graph.num_edges(), 3);
        assert_eq!(graph.edge(EdgeId(0)).src.0, 0);
        assert_eq!(graph.edge(EdgeId(0)).dst.0, 1);
        assert_eq!(graph.edge(EdgeId(2)).src.0, 2);
        assert_eq!(graph.edge(EdgeId(2)).dst.0, 0);
    }

    #[test]
    fn split_u32_edge_storage_keeps_wide_edge_ids_and_compact_endpoints() {
        assert!(split_u32_storage_fits(u32::MAX as usize, 4_589_000_000));
        assert!(!split_u32_storage_fits(u32::MAX as usize + 1, 0));
        assert!(!split_u32_storage_fits(4, usize::MAX / 2 + 1));
        assert!(!split_u32_storage_fits(4, isize::MAX as usize / 4 + 1));

        let mut graph = Graph::with_split_edge_storage_u32(4, 4).unwrap();
        assert!(graph.split_edge_storage_u32().is_none());
        assert!(graph.split_edge_storage_target_mut_u32().is_none());
        assert!(!graph.finalize_edge_storage());
        graph.split_edge_storage_source_mut_u32().unwrap().copy_from_slice(&[0, 1, 2, 3]);
        assert!(graph.allocate_split_edge_storage_target_u32());
        assert!(!graph.allocate_split_edge_storage_target_u32());
        graph.split_edge_storage_target_mut_u32().unwrap().copy_from_slice(&[1, 2, 3, 0]);
        let (source, target) = graph.split_edge_storage_u32().unwrap();
        assert_eq!((source.len() + target.len()) * std::mem::size_of::<u32>(), 8 * 4);
        assert!(graph.split_packed_edge_storage().is_none());
        assert!(graph.finalize_edge_storage());
        assert!(graph.split_edge_storage_source_mut_u32().is_none());
        assert!(graph.split_edge_storage_target_mut_u32().is_none());

        let wide_label = u32::MAX as u64 + 37;
        let labels = graph.compact_work_graph::<Vec<u64>>(
            &[true, true, false, false],
            SelfLoopFlags::from_slice(&[false; 4]),
            &[(0, 2, wide_label)],
        );
        assert_eq!(labels, vec![2, 3, wide_label]);
        let (source, target) = graph.split_edge_storage_u32().unwrap();
        assert_eq!(source, &[2, 3, 0]);
        assert_eq!(target, &[3, 0, 2]);
    }

    #[test]
    fn split_packed_edge_storage_keeps_u40_values() {
        let mut targets = NodeColumn::split_packed_with_source_len(2);
        let sources = [(1u64 << 32) + 5, (17u64 << 32) + 7];
        let destinations = [(3u64 << 32) + 9, (29u64 << 32) + 11];
        {
            let low = targets.split_packed_source_low_mut().unwrap();
            for (index, value) in sources.iter().enumerate() {
                low[index] = *value as u32;
            }
        }
        {
            let high = targets.split_packed_source_high_mut().unwrap();
            for (index, value) in sources.iter().enumerate() {
                high[index] = (value >> 32) as u8;
            }
        }
        assert!(targets.allocate_split_packed_target());
        {
            let low = targets.split_packed_target_low_mut().unwrap();
            for (index, value) in destinations.iter().enumerate() {
                low[index] = *value as u32;
            }
        }
        {
            let high = targets.split_packed_target_high_mut().unwrap();
            for (index, value) in destinations.iter().enumerate() {
                high[index] = (value >> 32) as u8;
            }
        }
        let (source_low, source_high, target_low, target_high) =
            targets.split_packed_parts().unwrap();
        assert_eq!(source_low.len(), sources.len());
        assert_eq!(source_high.len(), sources.len());
        assert_eq!(target_low.len(), destinations.len());
        assert_eq!(target_high.len(), destinations.len());
        for edge in 0..sources.len() {
            assert_eq!(targets.get(edge * 2), NodeId(destinations[edge]));
            assert_eq!(targets.get(edge * 2 + 1), NodeId(sources[edge]));
        }
    }

    struct SkeletonMappingOracle {
        edge_count: usize,
        skeleton_offsets: Vec<u64>,
        mapping_offsets: Vec<u64>,
        mapping: Vec<NodeId>,
        num_nodes: Vec<u64>,
        edges: Vec<(u64, u64, u64)>,
    }

    impl SkeletonMappingOracle {
        // Simple reference version of the dense cache, numbering nodes in the order first seen
        fn new<CE: ComponentEdges>(edge_count: usize, components: &[SplitComponent<CE>]) -> Self {
            fn intern(local: &mut Vec<u64>, node: u64) -> u64 {
                match local.iter().position(|&seen| seen == node) {
                    Some(index) => index as u64,
                    None => {
                        local.push(node);
                        local.len() as u64 - 1
                    }
                }
            }
            let mut oracle = Self {
                edge_count,
                skeleton_offsets: vec![0],
                mapping_offsets: vec![0],
                mapping: Vec::new(),
                num_nodes: Vec::new(),
                edges: Vec::new(),
            };
            for component in components {
                let mut local = Vec::new();
                intern(&mut local, component.pole_a);
                intern(&mut local, component.pole_b);
                component.edges.for_each(|edge| {
                    let src = intern(&mut local, edge.src);
                    let dst = intern(&mut local, edge.dst);
                    oracle.edges.push((src, dst, edge.eid));
                });
                oracle.num_nodes.push(local.len() as u64);
                oracle.mapping.extend(local.into_iter().map(NodeId));
                oracle.mapping_offsets.push(oracle.mapping.len() as u64);
                oracle.skeleton_offsets.push(oracle.edges.len() as u64);
            }
            oracle
        }

        fn check(&self, tree: &SpqrTree) {
            assert_eq!(tree.skeleton_offsets, self.skeleton_offsets);
            assert_eq!(tree.node_mapping_offsets, self.mapping_offsets);
            assert_eq!(tree.node_mapping, self.mapping);
            assert_eq!(tree.skeleton_num_nodes, self.num_nodes);
            assert_eq!(tree.skeleton_edges.len(), self.edges.len());
            for (edge, &(src, dst, eid)) in tree.skeleton_edges.iter().zip(&self.edges) {
                assert_eq!((edge.src, edge.dst), (NodeId(src), NodeId(dst)));
                if (eid as usize) < self.edge_count {
                    assert_eq!(edge.real_edge, EdgeId(eid));
                    assert_eq!(edge.virtual_id, INVALID);
                } else {
                    assert_eq!(edge.real_edge, EdgeId::INVALID);
                    assert!(edge.virtual_id == eid || edge.virtual_id == INVALID);
                }
            }
        }
    }

    thread_local! {
        static INLINE_MAPPING_COVERAGE: std::cell::Cell<[usize; 4]> =
            const { std::cell::Cell::new([0; 4]) };
    }

    fn record_inline_mapping_coverage<CE: ComponentEdges>(components: &[SplitComponent<CE>]) {
        let large = |component: &SplitComponent<CE>| component.edges.len() > INLINE_SKELETON_EDGES;
        let first = components.iter().position(large);
        let last = components.iter().rposition(large);
        INLINE_MAPPING_COVERAGE.with(|coverage| {
            let mut counts = coverage.get();
            counts[0] += 1;
            if let (Some(first), Some(last)) = (first, last) {
                let small_before = components[..first].iter().any(|c| !large(c));
                let small_between = components[first..last].iter().any(|c| !large(c));
                let small_after = components[last + 1..].iter().any(|c| !large(c));
                counts[1] += usize::from(small_before && small_after);
                counts[2] += usize::from(small_between);
                counts[3] += usize::from(first != last);
            }
            coverage.set(counts);
        });
    }

    /// Builds the same components with both dense and packed storage, in absolute and relative mode.
    fn assemble_skeleton_mapping_variants<CE: ComponentEdges>(
        node_count: usize,
        edge_count: usize,
        components: &[SplitComponent<CE>],
        component_types: &[SpqrNodeType],
        next_virtual: u64,
    ) -> SpqrTree {
        record_inline_mapping_coverage(components);
        let oracle = SkeletonMappingOracle::new(edge_count, components);
        let mut reference: Option<SpqrTree> = None;
        for relative in [false, true] {
            FORCE_RELATIVE_SKELETON_MAPPING.with(|forced| forced.set(relative));
            let dense64 = assemble_spqr_tree_impl::<
                Vec<u64>,
                Vec<SkeletonEdge>,
                Vec<NodeId>,
                false,
                false,
                CE,
            >(
                node_count,
                edge_count,
                components.to_vec(),
                component_types.to_vec(),
                next_virtual,
            )
            .into_payload_tree()
            .into_tree();
            let dense40 = assemble_spqr_tree_impl::<
                PackedU40Column,
                Vec<SkeletonEdge>,
                Vec<NodeId>,
                false,
                false,
                CE,
            >(
                node_count,
                edge_count,
                components.to_vec(),
                component_types.to_vec(),
                next_virtual,
            )
            .into_payload_tree()
            .into_tree();
            let packed = assemble_spqr_tree_impl::<
                PackedU40Column,
                PackedSkeletonEdges,
                PackedU40Column,
                false,
                false,
                CE,
            >(
                node_count,
                edge_count,
                components.to_vec(),
                component_types.to_vec(),
                next_virtual,
            )
            .into_payload_tree()
            .into_tree();
            oracle.check(&dense64);
            assert!(dense40 == dense64);
            assert!(packed == dense64);
            match &reference {
                Some(tree) => assert!(*tree == dense64),
                None => reference = Some(dense64),
            }
        }
        FORCE_RELATIVE_SKELETON_MAPPING.with(|forced| forced.set(false));
        reference.unwrap()
    }

    struct SkeletonMappingRng(u64);

    impl SkeletonMappingRng {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut value = self.0;
            value ^= value >> 33;
            value = value.wrapping_mul(0xff51afd7ed558ccd);
            value ^ (value >> 33)
        }

        fn below(&mut self, bound: usize) -> usize {
            (self.next() % bound as u64) as usize
        }

        fn shuffle<T>(&mut self, values: &mut [T]) {
            for index in (1..values.len()).rev() {
                values.swap(index, self.below(index + 1));
            }
        }
    }

    /// Tree shaped split components of the given sizes. Each virtual id appears twice.
    fn synthetic_skeleton_components(
        rng: &mut SkeletonMappingRng,
        sizes: &[usize],
        node_count: usize,
    ) -> (Vec<SplitComponent>, Vec<SpqrNodeType>, usize, u64) {
        let count = sizes.len();
        let mut parent = vec![usize::MAX; count];
        let mut links = vec![0usize; count];
        for child in 1..count {
            let capacity = |node: usize, links: &[usize]| {
                let parent_link = usize::from(node > 0);
                sizes[node].saturating_sub(parent_link) > links[node] - parent_link
            };
            let recent = child.saturating_sub(16);
            let mut chosen = None;
            for _ in 0..8 {
                let candidate = recent + rng.below(child - recent);
                if capacity(candidate, &links) {
                    chosen = Some(candidate);
                    break;
                }
            }
            let chosen = chosen
                .or_else(|| (0..child).rev().find(|&node| capacity(node, &links)))
                .unwrap_or(child - 1);
            parent[child] = chosen;
            links[chosen] += 1;
            links[child] += 1;
        }
        let real_counts = (0..count)
            .map(|index| sizes[index].max(links[index]).max(1) - links[index])
            .collect::<Vec<_>>();
        let edge_count = real_counts.iter().sum::<usize>();
        let mut real_ids = (0..edge_count as u64).collect::<Vec<_>>();
        rng.shuffle(&mut real_ids);
        let mut real_ids = real_ids.into_iter();

        let mut poles = Vec::with_capacity(count);
        for _ in 0..count {
            let a = rng.below(node_count) as u64;
            let mut b = rng.below(node_count) as u64;
            if node_count > 1 && b == a {
                b = (a + 1) % node_count as u64;
            }
            poles.push((a, b));
        }
        let mut edges = vec![Vec::new(); count];
        for child in 1..count {
            let vid = edge_count as u64 + child as u64 - 1;
            let (a, b) = poles[child];
            edges[child].push(StackEdge { src: a, dst: b, eid: vid });
            edges[parent[child]].push(StackEdge { src: b, dst: a, eid: vid });
        }
        for index in 0..count {
            let (a, b) = poles[index];
            let style = rng.below(4);
            let mut previous = a;
            for step in 0..real_counts[index] {
                let (src, dst) = match style {
                    // bond where every endpoint is a pole
                    0 => (a, b),
                    // path from one pole to the other
                    1 => {
                        let next = if step + 1 == real_counts[index] {
                            b
                        } else {
                            rng.below(node_count) as u64
                        };
                        let edge = (previous, next);
                        previous = next;
                        edge
                    }
                    // new endpoints where possible
                    2 => (rng.below(node_count) as u64, rng.below(node_count) as u64),
                    // mostly repeated endpoints in the component
                    _ => {
                        let pick = |rng: &mut SkeletonMappingRng| match rng.below(3) {
                            0 => a,
                            1 => b,
                            _ => rng.below(node_count) as u64,
                        };
                        (pick(rng), pick(rng))
                    }
                };
                edges[index].push(StackEdge {
                    src,
                    dst,
                    eid: real_ids.next().unwrap(),
                });
            }
            rng.shuffle(&mut edges[index]);
        }
        let types = (0..count)
            .map(|_| match rng.below(3) {
                0 => SpqrNodeType::S,
                1 => SpqrNodeType::P,
                _ => SpqrNodeType::R,
            })
            .collect();
        let components = edges
            .into_iter()
            .zip(poles)
            .map(|(edges, (a, b))| SplitComponent::new(edges, a, b))
            .collect();
        let next_virtual = edge_count as u64 + count.saturating_sub(1) as u64;
        (components, types, edge_count, next_virtual)
    }

    fn check_synthetic_skeleton_mapping(
        rng: &mut SkeletonMappingRng,
        sizes: &[usize],
        node_count: usize,
    ) {
        let (components, types, edge_count, next_virtual) =
            synthetic_skeleton_components(rng, sizes, node_count);
        let plain = assemble_skeleton_mapping_variants(
            node_count,
            edge_count,
            &components,
            &types,
            next_virtual,
        );
        let packed_edges = components
            .iter()
            .map(|component| SplitComponent::<StackEdges>::new(
                component.edges.clone(),
                component.pole_a,
                component.pole_b,
            ))
            .collect::<Vec<_>>();
        assert!(packed_edges
            .iter()
            .all(|component| matches!(component.edges, StackEdges::Packed(_))));
        let stack = assemble_skeleton_mapping_variants(
            node_count,
            edge_count,
            &packed_edges,
            &types,
            next_virtual,
        );
        assert!(stack == plain);
        let plain_edges = components
            .iter()
            .map(|component| SplitComponent {
                edges: StackEdges::Plain(component.edges.clone()),
                pole_a: component.pole_a,
                pole_b: component.pole_b,
            })
            .collect::<Vec<_>>();
        let unpacked = assemble_skeleton_mapping_variants(
            node_count,
            edge_count,
            &plain_edges,
            &types,
            next_virtual,
        );
        assert!(unpacked == plain);
    }

    #[test]
    fn inline_skeleton_mapping_matches_dense_reference_on_mixed_sizes() {
        let mut rng = SkeletonMappingRng(0x5eed_1a7e_c0de_0001);
        let fixed: [&[usize]; 12] = [
            &[1],
            &[4],
            &[5],
            &[2, 3, 4, 1, 3, 7, 4, 3, 2, 12, 3, 4, 4],
            &[9, 3, 4, 2, 4, 3, 1, 2],
            &[3, 4, 2, 4, 3, 1, 2, 10],
            &[4, 5, 4, 5, 4],
            &[5, 4, 5, 4, 5],
            &[3, 3, 3, 3, 6, 6, 6, 3, 3, 3],
            &[4, 4, 4, 4, 4, 4, 4, 4],
            &[8, 9, 10, 11, 12, 13],
            &[2, 2, 40, 2, 2, 2, 40, 2, 2],
        ];
        for node_count in [3usize, 10, 37, 1000, 100_000] {
            for sizes in fixed {
                check_synthetic_skeleton_mapping(&mut rng, sizes, node_count);
            }
            for round in 0..24 {
                let large_per_mille = [0, 30, 300, 700, 1000][round % 5];
                let count = 1 + rng.below(if round % 3 == 0 { 300 } else { 40 });
                let sizes = (0..count)
                    .map(|_| {
                        if rng.below(1000) < large_per_mille {
                            let span = if rng.below(8) == 0 { 60 } else { 8 };
                            5 + rng.below(span)
                        } else {
                            1 + rng.below(4)
                        }
                    })
                    .collect::<Vec<_>>();
                check_synthetic_skeleton_mapping(&mut rng, &sizes, node_count);
            }
        }
        let coverage = INLINE_MAPPING_COVERAGE.with(|coverage| coverage.get());
        assert!(coverage[1] > 50, "{coverage:?}");
        assert!(coverage[2] > 50, "{coverage:?}");
        assert!(coverage[3] > 50, "{coverage:?}");
    }

    #[test]
    fn inline_skeleton_mapping_keeps_ten_distinct_small_endpoints() {
        let edges = vec![
            StackEdge { src: 2, dst: 3, eid: 0 },
            StackEdge { src: 4, dst: 5, eid: 1 },
            StackEdge { src: 6, dst: 7, eid: 2 },
            StackEdge { src: 8, dst: 9, eid: 4 },
        ];
        let large = vec![
            StackEdge { src: 9, dst: 0, eid: 3 },
            StackEdge { src: 0, dst: 1, eid: 5 },
            StackEdge { src: 1, dst: 2, eid: 6 },
            StackEdge { src: 2, dst: 9, eid: 7 },
            StackEdge { src: 9, dst: 8, eid: 4 },
        ];
        let tail = vec![
            StackEdge { src: 8, dst: 9, eid: 8 },
            StackEdge { src: 8, dst: 9, eid: 9 },
            StackEdge { src: 8, dst: 9, eid: 10 },
        ];
        let components = vec![
            SplitComponent::<Vec<StackEdge>>::new(edges, 0, 1),
            SplitComponent::new(large, 9, 0),
            SplitComponent::new(tail, 9, 8),
        ];
        let types = vec![SpqrNodeType::R, SpqrNodeType::R, SpqrNodeType::P];
        let tree = assemble_skeleton_mapping_variants(10, 4, &components, &types, 11);
        assert_eq!(tree.skeleton_num_nodes, vec![10, 5, 2]);
        assert_eq!(&tree.node_mapping[..10], &(0..10).map(NodeId).collect::<Vec<_>>()[..]);
    }

    struct InlineMappingParityAssembly;

    impl TreeAssembly for InlineMappingParityAssembly {
        type Tree = SpqrTree;

        fn from_tree(tree: SpqrTree) -> Self::Tree {
            tree
        }

        fn assemble<CE: ComponentEdges>(
            node_count: usize,
            edge_count: usize,
            components: Vec<SplitComponent<CE>>,
            component_types: Vec<SpqrNodeType>,
            next_virtual: u64,
            _track_edge_mapping: bool,
        ) -> Self::Tree {
            assemble_skeleton_mapping_variants(
                node_count,
                edge_count,
                &components,
                &component_types,
                next_virtual,
            )
        }

        fn counts(tree: &Self::Tree) -> (usize, usize, usize, usize) {
            (tree.len(), tree.children.len(), tree.skeleton_edges.len(), 0)
        }
    }

    /// A ring of gadgets with bonds, triangles, wheels, long paths and parallel bundles in one block.
    fn skeleton_gadget_ring(rng: &mut SkeletonMappingRng, gadgets: usize, shuffle: bool) -> Graph {
        let mut src = Vec::new();
        let mut dst = Vec::new();
        let mut next_node = gadgets as u64;
        let mut fresh = || {
            next_node += 1;
            next_node - 1
        };
        for gadget in 0..gadgets {
            let a = gadget as u64;
            let b = ((gadget + 1) % gadgets) as u64;
            let mut edge = |x: u64, y: u64| {
                src.push(x);
                dst.push(y);
            };
            match rng.below(7) {
                0 => edge(a, b),
                1 => {
                    for _ in 0..2 + rng.below(4) {
                        edge(a, b);
                    }
                }
                2 => {
                    let x = fresh();
                    edge(a, x);
                    edge(x, b);
                    edge(a, b);
                }
                3 => {
                    let center = fresh();
                    let rim = (0..4 + rng.below(6)).map(|_| fresh()).collect::<Vec<_>>();
                    for (index, &node) in rim.iter().enumerate() {
                        edge(center, node);
                        edge(node, rim[(index + 1) % rim.len()]);
                    }
                    edge(a, rim[0]);
                    edge(b, rim[rim.len() / 2]);
                    edge(a, center);
                    edge(b, rim[1]);
                }
                4 => {
                    let mut previous = a;
                    for _ in 0..3 + rng.below(8) {
                        let next = fresh();
                        edge(previous, next);
                        previous = next;
                    }
                    edge(previous, b);
                    edge(a, b);
                }
                5 => {
                    for _ in 0..2 + rng.below(6) {
                        let x = fresh();
                        edge(a, x);
                        edge(x, b);
                    }
                }
                _ => {
                    let x = fresh();
                    let y = fresh();
                    for (p, q) in [(a, x), (a, y), (a, b), (x, y), (x, b), (y, b)] {
                        edge(p, q);
                    }
                    if rng.below(2) == 0 {
                        edge(x, y);
                    }
                }
            }
        }
        let node_count = next_node as usize;
        if shuffle {
            let mut labels = (0..node_count as u64).collect::<Vec<_>>();
            rng.shuffle(&mut labels);
            for node in src.iter_mut().chain(dst.iter_mut()) {
                *node = labels[*node as usize];
            }
            let mut order = (0..src.len()).collect::<Vec<_>>();
            rng.shuffle(&mut order);
            let reordered_src = order.iter().map(|&index| src[index]).collect::<Vec<_>>();
            let reordered_dst = order.iter().map(|&index| dst[index]).collect::<Vec<_>>();
            src = reordered_src;
            dst = reordered_dst;
        }
        Graph::from_edge_arrays(node_count, &src, &dst)
    }

    #[test]
    fn inline_skeleton_mapping_matches_dense_payload_after_merge() {
        let mut rng = SkeletonMappingRng(0x1a7e_5ca1_ab1e_0002);
        let run = |graph: &Graph| {
            let self_loops = vec![false; graph.num_edges()];
            for mode in [MultiEdgeMode::General, MultiEdgeMode::Bounded] {
                let mut view = GraphRef(graph);
                let plain = build_spqr_tree_filtered_view_impl::<
                    _,
                    InlineMappingParityAssembly,
                    Vec<StackEdge>,
                    Vec<u64>,
                >(&mut view, SelfLoopFlags::from_slice(&self_loops), None, mode, false);
                let mut view = GraphRef(graph);
                let stack = build_spqr_tree_filtered_view_impl::<
                    _,
                    InlineMappingParityAssembly,
                    StackEdges,
                    PackedU40Column,
                >(&mut view, SelfLoopFlags::from_slice(&self_loops), None, mode, false);
                assert!(plain == stack);
                let mut view = GraphRef(graph);
                let payload = build_spqr_tree_filtered_view_impl::<
                    _,
                    PayloadTreeAssembly,
                    Vec<StackEdge>,
                    Vec<u64>,
                >(&mut view, SelfLoopFlags::from_slice(&self_loops), None, mode, false);
                // fast paths return before assembly, so normalize them the same way
                let expected = PayloadTreeAssembly::from_tree(plain).into_tree();
                assert!(payload.into_tree() == expected);
            }
        };
        INLINE_MAPPING_COVERAGE.with(|coverage| coverage.set([0; 4]));
        for round in 0..48 {
            let gadgets = 3 + rng.below(if round % 4 == 0 { 120 } else { 24 });
            run(&skeleton_gadget_ring(&mut rng, gadgets, round % 2 == 1));
        }
        for _ in 0..64 {
            let nodes = 4 + rng.below(16);
            let mut src = Vec::new();
            let mut dst = Vec::new();
            for node in 0..nodes {
                src.push(node as u64);
                dst.push(((node + 1) % nodes) as u64);
            }
            for _ in 0..rng.below(2 * nodes) {
                let a = rng.below(nodes) as u64;
                let b = rng.below(nodes) as u64;
                if a != b {
                    src.push(a);
                    dst.push(b);
                }
            }
            run(&Graph::from_edge_arrays(nodes, &src, &dst));
        }
        let coverage = INLINE_MAPPING_COVERAGE.with(|coverage| coverage.get());
        assert!(coverage[1] > 20, "{coverage:?}");
        assert!(coverage[2] > 20, "{coverage:?}");
    }
}

#[cfg(test)]
mod packed_component_owner_tests {
    use super::*;

    fn next(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn owner_encoding_preserves_boundary_ids_and_self_pairs() {
        let maximum = PackedComponentOwners::MAX_COMPONENTS - 1;
        for a in [0, 1, (1u64 << 32) - 1, 1u64 << 32, maximum] {
            for b in [0, 1, (1u64 << 32) - 1, 1u64 << 32, maximum] {
                let mut owners = PackedComponentOwners::empty(2);
                assert_eq!(owners.neighbor(0, a as usize), None);
                assert!(owners.record(0, a));
                assert_eq!(owners.neighbor(0, a as usize), None);
                assert!(owners.record(0, b));
                assert_eq!(owners.neighbor(0, a as usize), Some(b as usize));
                assert_eq!(owners.neighbor(0, b as usize), Some(a as usize));
                assert!(!owners.record(0, 0));
                owners.replace_incidence(0, a as usize, 0);
                assert_eq!(owners.neighbor(0, 0), Some(b as usize));
                owners.replace_incidence(0, b as usize, maximum as usize);
                assert_eq!(owners.neighbor(0, 0), Some(maximum as usize));
            }
        }
    }

    #[test]
    fn owner_merge_preserves_full_components_with_holes_singletons_and_duplicates() {
        let mut seed = 42u64;
        for case in 0..5000 {
            let size = (next(&mut seed) % 25 + 1) as usize;
            let virtual_count = (next(&mut seed) % 70) as usize;
            let m = 100u64;
            let mut comps: Vec<SplitComponent<Vec<StackEdge>>> = (0..size).map(|i| {
                SplitComponent {
                    edges: vec![StackEdge { src: i as u64, dst: 0, eid: i as u64 }],
                    pole_a: i as u64,
                    pole_b: 0,
                }
            }).collect();
            let ctype: Vec<_> = (0..size).map(|_| match next(&mut seed) % 3 {
                0 => SpqrNodeType::S,
                1 => SpqrNodeType::P,
                _ => SpqrNodeType::R,
            }).collect();
            for id in 0..virtual_count {
                let copies = if case % 17 == 0 { next(&mut seed) % 4 } else { next(&mut seed) % 3 };
                for _ in 0..copies {
                    let owner = (next(&mut seed) % size as u64) as usize;
                    comps[owner].edges.push(StackEdge {
                        src: (next(&mut seed) % size as u64),
                        dst: (next(&mut seed) % size as u64),
                        eid: m + id as u64,
                    });
                }
            }
            let mut reference = comps.clone();
            let expected = merge_same_type_components_impl::<PackedU40Column, Vec<StackEdge>, false>(
                &mut reference, m as usize, ctype.clone(), virtual_count);
            let actual = merge_same_type_components_impl::<PackedU40Column, Vec<StackEdge>, true>(
                &mut comps, m as usize, ctype, virtual_count);
            assert_eq!(actual, expected, "type ordering in case {case}");
            assert_eq!(comps, reference, "complete components in case {case}");
        }
    }
}

#[cfg(test)]
mod triconn_layout_tests {
    //! Tests for the triconnectivity memory savings. Each small layout must match the full one.
    use super::*;

    const ALL_OLD: TriconnLayoutOverride = TriconnLayoutOverride {
        wide_frames: true,
        wide_slots: true,
        eager_labels: true,
        separate_hp_deleted: true,
    };
    const ALL_NEW: TriconnLayoutOverride = TriconnLayoutOverride {
        wide_frames: false,
        wide_slots: false,
        eager_labels: false,
        separate_hp_deleted: false,
    };

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 17
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound.max(1)
        }
    }

    fn graph_of(n: usize, edges: &[(u64, u64)]) -> Graph {
        let src: Vec<u64> = edges.iter().map(|e| e.0).collect();
        let dst: Vec<u64> = edges.iter().map(|e| e.1).collect();
        Graph::from_edge_arrays(n, &src, &dst)
    }

    /// Random biconnected multigraphs with a Hamiltonian cycle plus chords, parallel copies and loops.
    fn random_multigraph(rng: &mut Lcg, n: usize, chords: usize, parallel: usize, loops: usize) -> Graph {
        let mut perm: Vec<u64> = (0..n as u64).collect();
        for i in (1..n).rev() {
            perm.swap(i, rng.below(i as u64 + 1) as usize);
        }
        let mut edges = Vec::new();
        for i in 0..n {
            edges.push((perm[i], perm[(i + 1) % n]));
        }
        for _ in 0..chords {
            let (a, b) = (rng.below(n as u64), rng.below(n as u64));
            if a != b {
                edges.push((a, b));
            }
        }
        for _ in 0..parallel {
            let e = edges[rng.below(edges.len() as u64) as usize];
            for _ in 0..1 + rng.below(3) {
                edges.push(if rng.below(2) == 0 { e } else { (e.1, e.0) });
            }
        }
        for _ in 0..loops {
            let v = rng.below(n as u64);
            edges.insert(rng.below(edges.len() as u64) as usize, (v, v));
        }
        for i in (1..edges.len()).rev() {
            edges.swap(i, rng.below(i as u64 + 1) as usize);
        }
        graph_of(n, &edges)
    }

    /// Long cycle with a few far chords, so deep DFS and many degree 2 vertices.
    fn deep_cycle(rng: &mut Lcg, n: usize, chords: usize) -> Graph {
        let mut edges: Vec<(u64, u64)> = (0..n as u64).map(|v| (v, (v + 1) % n as u64)).collect();
        for _ in 0..chords {
            let a = rng.below(n as u64);
            let b = (a + 2 + rng.below(n as u64 - 3)) % n as u64;
            edges.push((a, b));
        }
        graph_of(n, &edges)
    }

    /// r x c grid (R inside, S corners), with optional diagonals and doubled edges (P nodes).
    fn grid(rng: &mut Lcg, r: usize, c: usize, diagonals: bool, doubled: usize) -> Graph {
        let id = |i: usize, j: usize| (i * c + j) as u64;
        let mut edges = Vec::new();
        for i in 0..r {
            for j in 0..c {
                if j + 1 < c {
                    edges.push((id(i, j), id(i, j + 1)));
                }
                if i + 1 < r {
                    edges.push((id(i, j), id(i + 1, j)));
                }
                if diagonals && i + 1 < r && j + 1 < c && rng.below(2) == 0 {
                    edges.push((id(i, j), id(i + 1, j + 1)));
                }
            }
        }
        for _ in 0..doubled {
            let e = edges[rng.below(edges.len() as u64) as usize];
            edges.push(e);
        }
        graph_of(r * c, &edges)
    }

    /// Random series parallel graph plus a few chords, giving mixed S/P/R trees.
    fn series_parallel(rng: &mut Lcg, steps: usize, chords: usize) -> Graph {
        let mut n = 2u64;
        let mut edges = vec![(0u64, 1u64), (0, 1), (1, 0)];
        for _ in 0..steps {
            let i = rng.below(edges.len() as u64) as usize;
            let (u, v) = edges[i];
            if rng.below(3) != 0 {
                let w = n;
                n += 1;
                edges[i] = (u, w);
                edges.push((w, v));
            } else {
                edges.push((u, v));
            }
        }
        for _ in 0..chords {
            let (a, b) = (rng.below(n), rng.below(n));
            if a != b {
                edges.push((a, b));
            }
        }
        graph_of(n as usize, &edges)
    }

    /// Wheel with subdivided spokes, doubled rim edges and a hub bundle.
    fn wheel(rim: u64, subdivide: u64, doubled: bool) -> Graph {
        let mut edges = Vec::new();
        let mut next = rim + 1;
        for v in 1..=rim {
            let w = if v == rim { 1 } else { v + 1 };
            edges.push((v, w));
            if doubled && v % 3 == 0 {
                edges.push((w, v));
            }
            let mut previous = 0;
            for _ in 0..subdivide {
                edges.push((previous, next));
                previous = next;
                next += 1;
            }
            edges.push((previous, v));
        }
        graph_of(next as usize, &edges)
    }

    fn corpus() -> Vec<(String, Graph)> {
        let mut rng = Lcg(0x5eed_7a1c_0de5_2026);
        let mut graphs = Vec::new();
        for (n, chords, parallel, loops) in [
            (3usize, 0usize, 2usize, 0usize),
            (5, 3, 1, 1),
            (12, 10, 3, 0),
            (40, 60, 6, 2),
            (200, 300, 20, 0),
            (1000, 900, 60, 3),
            (3000, 1500, 200, 0),
            (4000, 6000, 0, 0),
        ] {
            for variant in 0..2 {
                graphs.push((
                    format!("random n={n} chords={chords} parallel={parallel} loops={loops} v{variant}"),
                    random_multigraph(&mut rng, n, chords, parallel, loops),
                ));
            }
        }
        for (n, chords) in [(50, 3), (2000, 5), (5000, 2), (5000, 40)] {
            graphs.push((format!("deep cycle n={n} chords={chords}"), deep_cycle(&mut rng, n, chords)));
        }
        for (r, c, diagonals, doubled) in [(3, 3, false, 0), (8, 9, false, 4), (30, 40, true, 10), (60, 60, false, 0)] {
            graphs.push((format!("grid {r}x{c} diag={diagonals} doubled={doubled}"), grid(&mut rng, r, c, diagonals, doubled)));
        }
        for (steps, chords) in [(10, 0), (200, 2), (3000, 6), (5000, 0), (5000, 40)] {
            graphs.push((format!("series-parallel steps={steps} chords={chords}"), series_parallel(&mut rng, steps, chords)));
        }
        for (rim, subdivide, doubled) in [(3, 0, false), (7, 2, true), (64, 1, true), (500, 3, false)] {
            graphs.push((format!("wheel rim={rim} sub={subdivide} doubled={doubled}"), wheel(rim, subdivide, doubled)));
        }
        graphs
    }

    fn loop_flags(graph: &Graph) -> Vec<bool> {
        (0..graph.num_edges())
            .map(|i| {
                let e = graph.edge(EdgeId(i as u64));
                e.src == e.dst
            })
            .collect()
    }

    /// Builds the unsorted tree from the normal entry point,
    /// on its own compacted copy of the graph or on a borrowed one.
    fn raw_tree<CE: ComponentEdges, L: U64Column, const COMPACT: bool>(
        graph: &Graph,
        mode: MultiEdgeMode,
        layout: TriconnLayoutOverride,
    ) -> SpqrTree {
        with_triconn_layout_override(layout, || {
            let flags = loop_flags(graph);
            let loops = if flags.iter().any(|&f| f) {
                SelfLoopFlags::from_slice(&flags)
            } else {
                SelfLoopFlags::none()
            };
            if COMPACT {
                let mut owned = graph.clone();
                let mut view = GraphMut::<true>(&mut owned);
                build_spqr_tree_filtered_view_impl::<_, GeneralTreeAssembly<true>, CE, L>(
                    &mut view, loops, None, mode, true,
                )
            } else {
                let mut view = GraphRef(graph);
                build_spqr_tree_filtered_view_impl::<_, GeneralTreeAssembly, CE, L>(
                    &mut view, loops, None, mode, true,
                )
            }
        })
    }

    fn assert_trees_equal(name: &str, what: &str, a: &SpqrTree, b: &SpqrTree) {
        assert!(a == b, "{name}: {what} differs from the established layout");
    }

    #[test]
    fn reduced_layouts_build_the_established_raw_trees() {
        let mut used = TriconnLayoutUse::default();
        let singles = [
            TriconnLayoutOverride { wide_frames: true, ..ALL_NEW },
            TriconnLayoutOverride { wide_slots: true, ..ALL_NEW },
            TriconnLayoutOverride { eager_labels: true, ..ALL_NEW },
            TriconnLayoutOverride { separate_hp_deleted: true, ..ALL_NEW },
            TriconnLayoutOverride { wide_frames: false, ..ALL_OLD },
        ];
        let mut compared = 0;
        for (name, graph) in corpus() {
            for mode in [MultiEdgeMode::General, MultiEdgeMode::Bounded] {
                take_triconn_layout_use();
                let old = raw_tree::<Vec<StackEdge>, Vec<u64>, true>(&graph, mode, ALL_OLD);
                let old_use = take_triconn_layout_use();
                assert_eq!(old_use.compact_frames + old_use.u32_slots + old_use.deferred_labels, 0);
                assert_eq!(old_use.folded_hp_deleted, 0);

                let new = raw_tree::<Vec<StackEdge>, Vec<u64>, true>(&graph, mode, ALL_NEW);
                let new_use = take_triconn_layout_use();
                used.compact_frames += new_use.compact_frames;
                used.wide_frames += new_use.wide_frames;
                used.u32_slots += new_use.u32_slots;
                used.folded_hp_deleted += new_use.folded_hp_deleted;
                used.deferred_labels += new_use.deferred_labels;
                assert_trees_equal(&name, "all reduced layouts", &old, &new);

                let packed = raw_tree::<StackEdges, PackedU40Column, true>(&graph, mode, ALL_NEW);
                assert_trees_equal(&name, "packed labels/components", &old, &packed);
                let packed_old = raw_tree::<StackEdges, PackedU40Column, true>(&graph, mode, ALL_OLD);
                assert_trees_equal(&name, "packed established", &old, &packed_old);

                let borrowed = raw_tree::<Vec<StackEdge>, Vec<u64>, false>(&graph, mode, ALL_NEW);
                let borrowed_old = raw_tree::<Vec<StackEdge>, Vec<u64>, false>(&graph, mode, ALL_OLD);
                assert_trees_equal(&name, "borrowed work graph", &borrowed_old, &borrowed);
                assert_trees_equal(&name, "borrowed vs owned", &old, &borrowed);

                if mode == MultiEdgeMode::General {
                    for layout in singles {
                        let mixed = raw_tree::<Vec<StackEdge>, Vec<u64>, true>(&graph, mode, layout);
                        assert_trees_equal(&name, &format!("{layout:?}"), &old, &mixed);
                    }
                }
                compared += 1;
            }
        }
        take_triconn_layout_use();
        assert!(compared >= 50, "compared={compared}");
        // every small layout was really used by the test cases
        assert!(used.compact_frames > 40, "{used:?}");
        assert!(used.u32_slots > 40, "{used:?}");
        assert!(used.folded_hp_deleted > 40, "{used:?}");
        assert!(used.deferred_labels > 20, "{used:?}");
    }

    /// The small column types for giant cores (u40 edges, u32 ranks and links) give the same result as the u64 ones.
    #[test]
    fn giant_core_column_types_match_the_established_triconn() {
        fn run<S: I64Column, A: SlotColumn<PackedU40Column>>(
            graph: &Graph,
            consumed: &[bool],
            explicit: bool,
            layout: TriconnLayoutOverride,
        ) -> (Vec<SplitComponent<StackEdges>>, u64) {
            with_triconn_layout_override(layout, || {
                let mut owned = graph.clone();
                let mut next_virtual = owned.num_edges() as u64;
                let reference = (0..owned.num_edges())
                    .find(|&i| {
                        let e = owned.edge(EdgeId(i as u64));
                        e.src != e.dst && !consumed.get(i).copied().unwrap_or(false)
                    })
                    .map(|i| EdgeId(i as u64))
                    .unwrap();
                let mut view = GraphMut::<true>(&mut owned);
                let components = triconn_decompose_impl::<
                    PackedU40Column,
                    S,
                    CompactRankColumn,
                    Vec<u32>,
                    A,
                    StackEdges,
                    _,
                >(&mut view, reference, &mut next_virtual, consumed, explicit);
                (components, next_virtual)
            })
        }
        let mut checked = 0;
        for (name, graph) in corpus() {
            if loop_flags(&graph).iter().any(|&f| f) {
                continue;
            }
            // the multi edge split removes repeated pairs first, so the simple copy has no gaps
            let mut seen = std::collections::HashSet::new();
            let consumed_parallel: Vec<bool> = (0..graph.num_edges())
                .map(|i| {
                    let e = graph.edge(EdgeId(i as u64));
                    !seen.insert((e.src.0.min(e.dst.0), e.src.0.max(e.dst.0)))
                })
                .collect();
            let simple: Vec<(u64, u64)> = (0..graph.num_edges())
                .filter(|&i| !consumed_parallel[i])
                .map(|i| {
                    let e = graph.edge(EdgeId(i as u64));
                    (e.src.0, e.dst.0)
                })
                .collect();
            let work = graph_of(graph.num_nodes(), &simple);
            let no_gaps = vec![false; work.num_edges()];
            let mut cases: Vec<(&Graph, &[bool])> = vec![(&work, &no_gaps)];
            if consumed_parallel.iter().any(|&c| c) {
                cases.push((&graph, &consumed_parallel));
            }
            for (g, consumed) in cases {
                for explicit in [true, false] {
                    take_triconn_layout_use();
                    let old = run::<PackedI40Column, PackedU40Column>(g, consumed, explicit, ALL_OLD);
                    let new = run::<CompactRankColumn, U32SlotColumn>(g, consumed, explicit, ALL_NEW);
                    let used = take_triconn_layout_use();
                    let gaps = consumed.iter().any(|&c| c);
                    assert_eq!(used.compact_frames, u32::from(explicit && !gaps), "{name}");
                    assert_eq!(used.folded_hp_deleted, 1, "{name}");
                    assert!(old == new, "{name}: giant core column types differ");
                    let mixed = run::<CompactRankColumn, PackedU40Column>(g, consumed, explicit, ALL_NEW);
                    assert!(old == mixed, "{name}: u32 numbering differs");
                    checked += 1;
                }
            }
        }
        assert!(checked > 40, "checked={checked}");
    }

    #[test]
    fn unsigned_permutation_inversion_matches_the_signed_inversion() {
        let mut rng = Lcg(0x1a7e_2b3c);
        for len in [0usize, 1, 2, 3, 63, 64, 65, 1000, 4097] {
            for _ in 0..4 {
                let mut perm: Vec<i64> = (1..=len as i64).collect();
                for i in (1..len).rev() {
                    perm.swap(i, rng.below(i as u64 + 1) as usize);
                }
                let mut signed = perm.clone();
                invert_permutation(&mut signed);
                let mut compact = CompactRankColumn(perm.iter().map(|&v| v as u32).collect());
                invert_permutation(&mut compact);
                for i in 0..len {
                    assert_eq!(compact.value(i), signed[i]);
                    assert_eq!(perm[signed[i] as usize] as usize, i + 1);
                }
            }
        }
    }

    #[test]
    fn deferred_work_labels_materialize_the_eager_column() {
        let mut rng = Lcg(0x1abe_15);
        for (n, chords, parallel, loops) in [(4usize, 2usize, 2usize, 1usize), (100, 150, 30, 3), (2000, 3000, 300, 10)] {
            let graph = random_multigraph(&mut rng, n, chords, parallel, loops);
            let m = graph.num_edges();
            let flags = loop_flags(&graph);
            let loops = SelfLoopFlags::from_slice(&flags);
            let mut next_virtual = m as u64;
            let (_, synthetic, consumed) =
                split_multi_edges::<Vec<StackEdge>>(&graph, &mut next_virtual, loops);
            let mut gapped = synthetic.clone();
            // ids that are not consecutive use the list fallback
            for (k, entry) in gapped.iter_mut().enumerate() {
                entry.2 += 2 * k as u64 + (k as u64 % 3);
            }
            for synthetic in [&synthetic, &gapped] {
                let mut eager_graph = graph.clone();
                let eager = eager_graph.compact_work_graph::<Vec<u64>>(&consumed, loops, synthetic);
                let mut eager_packed_graph = graph.clone();
                let eager_packed =
                    eager_packed_graph.compact_work_graph::<PackedU40Column>(&consumed, loops, synthetic);
                let mut deferred_graph = graph.clone();
                let deferred = deferred_graph.compact_work_graph_deferred(&consumed, loops, synthetic);
                assert_eq!(deferred.len(), eager.len());
                assert_eq!(deferred.retained_bits.len(), m.div_ceil(64));
                let consecutive = synthetic.windows(2).all(|w| w[1].2 == w[0].2 + 1);
                assert_eq!(matches!(deferred.synthetic, SyntheticLabels::Range { .. }), consecutive);
                let packed = deferred.clone().materialize::<PackedU40Column>();
                let plain = deferred.materialize::<Vec<u64>>();
                assert_eq!(plain, eager);
                assert_eq!(packed.len(), eager_packed.len());
                for i in 0..plain.len() {
                    assert_eq!(packed.value(i), eager_packed.value(i));
                }
                assert_eq!(deferred_graph.num_edges(), eager_graph.num_edges());
                for e in 0..eager_graph.num_edges() {
                    let (a, b) = (deferred_graph.edge(EdgeId(e as u64)), eager_graph.edge(EdgeId(e as u64)));
                    assert_eq!((a.src, a.dst), (b.src, b.dst));
                }
                for v in 0..n {
                    let a: Vec<_> = deferred_graph.neighbors(NodeId(v as u64)).collect();
                    let b: Vec<_> = eager_graph.neighbors(NodeId(v as u64)).collect();
                    assert_eq!(a, b);
                }
            }
        }
    }

    #[test]
    fn reduced_layout_element_sizes() {
        // bytes per path search frame, which matters at the memory peak on a huge core
        assert_eq!(std::mem::size_of::<WidePathFrame>(), 40);
        assert_eq!(std::mem::size_of::<CompactPathFrame>(), 12);
        assert_eq!(std::mem::align_of::<CompactPathFrame>(), 4);
        let slots = U32SlotColumn::filled(1000, INVALID);
        assert_eq!(std::mem::size_of_val(slots.0.as_slice()), 4 * 1000);
        assert_eq!(slots.value(999), INVALID);
        let ranks = CompactRankColumn::filled(1000, 0);
        assert_eq!(std::mem::size_of_val(ranks.0.as_slice()), 4 * 1000);
        // 40 bit link columns cost 5 bytes per element
        let wide = PackedU40Column::filled(1000, INVALID);
        assert_eq!(wide.low.len() * 4 + wide.high.len(), 5 * 1000);
    }

    #[test]
    fn compact_frame_and_slot_column_round_trip() {
        let mut frame = <CompactPathFrame as PathSearchFrame>::new(7, i32::MAX as i64, 9, (1u64 << 63) - 1);
        assert_eq!(frame.ei(), (1u64 << 63) - 1);
        assert!(!frame.after());
        assert_eq!(frame.outv(), i32::MAX as i64);
        frame.set_after(true);
        assert!(frame.after());
        assert_eq!(frame.ei(), (1u64 << 63) - 1);
        frame.advance(0, 5);
        assert!(frame.after());
        assert_eq!(frame.ei(), 5);
        frame.set_after(false);
        frame.decrement_outv();
        assert_eq!(frame.outv(), i32::MAX as i64 - 1);
        assert!(!frame.after());
        let mut low = <CompactPathFrame as PathSearchFrame>::new(0, 0, 0, 0);
        low.decrement_outv();
        assert_eq!(low.outv(), -1);

        let mut column = U32SlotColumn::with_capacity(0);
        for value in [0, 1, u32::MAX as u64 - 1, INVALID] {
            column.push_value(value);
            assert_eq!(column.last_value(), Some(value));
        }
        assert_eq!(column.pop_value(), Some(INVALID));
        assert_eq!(column.pop_value(), Some(u32::MAX as u64 - 1));
        column.resize_values(5, INVALID);
        assert_eq!(column.value(4), INVALID);
        column.set_value(4, 3);
        assert_eq!(column.value(4), 3);
        assert!(triconn_u32_slots_fit(u32::MAX as usize - 1));
        assert!(!triconn_u32_slots_fit(u32::MAX as usize));
        assert!(compact_path_frames_admitted(true, i32::MAX as usize));
        assert!(!compact_path_frames_admitted(true, i32::MAX as usize + 1));
        assert!(!compact_path_frames_admitted(false, 3));
    }

    #[test]
    #[should_panic(expected = "value does not fit in a 32-bit slot column")]
    fn u32_slot_column_rejects_its_sentinel_value() {
        let mut column = U32SlotColumn::with_capacity(1);
        column.push_value(u32::MAX as u64);
    }

    #[test]
    fn identity_slot_contents_match_for_every_link_width() {
        for len in [0usize, 1, 5, 1000] {
            let expected: Vec<u64> = (0..len as u64).collect();
            let from_u32: PackedU40Column =
                SlotColumn::<PackedU40Column>::into_identity_edges(U32SlotColumn::filled(len, 7));
            let from_u40: PackedU40Column =
                SlotColumn::<PackedU40Column>::into_identity_edges(PackedU40Column::filled(len, 7));
            let plain: Vec<u64> = SlotColumn::<Vec<u64>>::into_identity_edges(U32SlotColumn::filled(len, 7));
            let plain_old: Vec<u64> = SlotColumn::<Vec<u64>>::into_identity_edges(vec![7u64; len]);
            assert_eq!(plain, expected);
            assert_eq!(plain_old, expected);
            for i in 0..len {
                assert_eq!(from_u32.value(i), i as u64);
                assert_eq!(from_u40.value(i), i as u64);
            }
            assert_eq!(from_u32.low, from_u40.low);
            assert_eq!(from_u32.high, from_u40.high);
        }
    }

    /// Many small dense multigraphs. A few (about 1 in 2000) only pass if deleted high points are skipped.
    #[test]
    fn small_dense_multigraphs_match_including_deleted_high_points() {
        let mut compared = 0;
        let mut used = TriconnLayoutUse::default();
        for seed in 0..24000u64 {
            let mut rng = Lcg(seed.wrapping_mul(0x9e3779b97f4a7c15) ^ 0x1234);
            let n = 4 + rng.below(14) as usize;
            let chords = rng.below(3 * n as u64) as usize;
            let parallel = rng.below(3) as usize;
            let graph = random_multigraph(&mut rng, n, chords, parallel, 0);
            let old = raw_tree::<Vec<StackEdge>, Vec<u64>, true>(&graph, MultiEdgeMode::General, ALL_OLD);
            take_triconn_layout_use();
            let new = raw_tree::<Vec<StackEdge>, Vec<u64>, true>(&graph, MultiEdgeMode::General, ALL_NEW);
            let new_use = take_triconn_layout_use();
            used.folded_hp_deleted += new_use.folded_hp_deleted;
            used.compact_frames += new_use.compact_frames;
            assert_trees_equal(&format!("seed {seed}"), "all reduced layouts", &old, &new);
            if seed % 8 == 0 {
                let separate = TriconnLayoutOverride { separate_hp_deleted: true, ..ALL_NEW };
                let mixed = raw_tree::<Vec<StackEdge>, Vec<u64>, true>(&graph, MultiEdgeMode::General, separate);
                assert_trees_equal(&format!("seed {seed}"), "separate hp_deleted", &old, &mixed);
            }
            compared += 1;
        }
        assert_eq!(compared, 24000);
        assert!(used.folded_hp_deleted > 20000 && used.compact_frames > 20000, "{used:?}");
    }
}
