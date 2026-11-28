//! Biconnected blocks for graphs with u64 node and edge ids.
//! Set `BF_SPQR_SERIAL_PACKED_CSR=1` to use smaller serial edge ids.

use crate::spqr_thread_count;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::thread;

const PARALLEL_CSR_MIN_EDGES: usize = 4_000_000;
const PARALLEL_CSR_EDGES_PER_WORKER: usize = 2_000_000;
const DFS_PACKED_MAX: u64 = (1u64 << 40) - 1;
const CSR_PACKED_MAX: u64 = (1u64 << 33) - 1;
const NARROW_DFS_MIN_SAVINGS: u128 = 3 << 30;
const U33_MAX: u64 = (1u64 << 33) - 1;
const U34_MAX: u64 = (1u64 << 34) - 1;

#[derive(Clone, Debug, Default)]
struct PackedU40 {
    low: Vec<u32>,
    high: Vec<u8>,
}

impl PackedU40 {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            low: Vec::with_capacity(capacity),
            high: Vec::with_capacity(capacity),
        }
    }

    fn with_len(len: usize) -> Self {
        Self {
            low: vec![0; len],
            high: vec![0; len],
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.low.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.low.is_empty()
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.low.capacity().min(self.high.capacity())
    }

    fn try_reserve(&mut self, additional: usize) {
        let _ = self.low.try_reserve(additional);
        let _ = self.high.try_reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: u64) {
        debug_assert!(value <= DFS_PACKED_MAX);
        self.low.push(value as u32);
        self.high.push((value >> 32) as u8);
    }

    #[inline]
    fn get(&self, index: usize) -> u64 {
        self.low[index] as u64 | ((self.high[index] as u64) << 32)
    }

    #[inline]
    fn set(&mut self, index: usize, value: u64) {
        debug_assert!(value <= DFS_PACKED_MAX);
        self.low[index] = value as u32;
        self.high[index] = (value >> 32) as u8;
    }

    #[inline]
    fn pop(&mut self) -> u64 {
        let index = self.len() - 1;
        let value = self.get(index);
        self.low.pop();
        self.high.pop();
        value
    }

    #[inline]
    fn first(&self) -> Option<u64> {
        (!self.is_empty()).then(|| self.get(0))
    }

    fn reverse(&mut self) {
        self.low.reverse();
        self.high.reverse();
    }
}

#[derive(Clone, Debug, Default)]
struct PackedU32Tail<const HIGH_BITS: usize> {
    low: Vec<u32>,
    high: Vec<u64>,
    tail: u64,
    tail_len: usize,
}

impl<const HIGH_BITS: usize> PackedU32Tail<HIGH_BITS> {
    const VALUES_PER_WORD: usize = 64 / HIGH_BITS;
    const HIGH_MASK: u64 = (1u64 << HIGH_BITS) - 1;
    const MAX_VALUE: u64 = (1u64 << (32 + HIGH_BITS)) - 1;

    #[inline]
    fn len(&self) -> usize {
        self.low.len()
    }

    #[cfg(test)]
    #[inline]
    fn get(&self, index: usize) -> u64 {
        let word = index / Self::VALUES_PER_WORD;
        let tail_start = self.low.len() - self.tail_len;
        let high = if index < tail_start {
            self.high[word]
        } else {
            self.tail
        };
        let shift = (index % Self::VALUES_PER_WORD) * HIGH_BITS;
        self.low[index] as u64 | ((high >> shift & Self::HIGH_MASK) << 32)
    }

    #[inline]
    fn last(&self) -> u64 {
        let high = if self.tail_len == 0 {
            *self.high.last().expect("packed tail is empty")
        } else {
            self.tail
        };
        let tail_len = if self.tail_len == 0 {
            Self::VALUES_PER_WORD
        } else {
            self.tail_len
        };
        let shift = (tail_len - 1) * HIGH_BITS;
        self.low.last().copied().expect("packed tail is empty") as u64
            | ((high >> shift & Self::HIGH_MASK) << 32)
    }

    #[inline]
    fn push(&mut self, value: u64) {
        debug_assert!(value <= Self::MAX_VALUE);
        self.low.push(value as u32);
        self.tail |= (value >> 32) << (self.tail_len * HIGH_BITS);
        self.tail_len += 1;
        if self.tail_len == Self::VALUES_PER_WORD {
            self.high.push(self.tail);
            self.tail = 0;
            self.tail_len = 0;
        }
    }

    #[inline]
    fn pop(&mut self) -> u64 {
        if self.tail_len == 0 {
            self.tail = self.high.pop().expect("packed tail is empty");
            self.tail_len = Self::VALUES_PER_WORD;
        }
        let shift = (self.tail_len - 1) * HIGH_BITS;
        let value = self.low.last().copied().expect("packed tail is empty") as u64
            | ((self.tail >> shift & Self::HIGH_MASK) << 32);
        self.tail &= !(Self::HIGH_MASK << shift);
        self.tail_len -= 1;
        self.low.pop();
        value
    }
}

fn uses_narrow_dfs(max_value: u64, length: usize, high_bits: usize) -> bool {
    let maximum = match high_bits {
        1 => U33_MAX,
        2 => U34_MAX,
        _ => return false,
    };
    if max_value > maximum {
        return false;
    }
    let values = length as u128;
    let values_per_word = (64 / high_bits) as u128;
    let narrow = values * 4 + (values + values_per_word - 1) / values_per_word * 8;
    values * 5 >= narrow && values * 5 - narrow >= NARROW_DFS_MIN_SAVINGS
}

#[derive(Clone, Debug)]
enum IdVec {
    Plain(Vec<u64>),
    Packed(PackedU40),
}

impl IdVec {
    fn new(packed: bool) -> Self {
        if packed {
            Self::Packed(PackedU40::default())
        } else {
            Self::Plain(Vec::new())
        }
    }

    fn with_capacity(packed: bool, capacity: usize) -> Self {
        if packed {
            Self::Packed(PackedU40::with_capacity(capacity))
        } else {
            Self::Plain(Vec::with_capacity(capacity))
        }
    }

    fn try_reserve(&mut self, additional: usize) {
        match self {
            Self::Plain(values) => {
                let _ = values.try_reserve(additional);
            }
            Self::Packed(values) => values.try_reserve(additional),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Plain(values) => values.len(),
            Self::Packed(values) => values.len(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn capacity(&self) -> usize {
        match self {
            Self::Plain(values) => values.capacity(),
            Self::Packed(values) => values.capacity(),
        }
    }

    #[inline]
    fn push(&mut self, value: u64) {
        match self {
            Self::Plain(values) => values.push(value),
            Self::Packed(values) => values.push(value),
        }
    }

    #[inline]
    fn get(&self, index: usize) -> u64 {
        match self {
            Self::Plain(values) => values[index],
            Self::Packed(values) => values.get(index),
        }
    }

    #[inline]
    fn pop(&mut self) -> Option<u64> {
        match self {
            Self::Plain(values) => values.pop(),
            Self::Packed(values) => (!values.is_empty()).then(|| values.pop()),
        }
    }

    #[inline]
    fn first(&self) -> Option<u64> {
        match self {
            Self::Plain(values) => values.first().copied(),
            Self::Packed(values) => values.first(),
        }
    }

    fn reverse(&mut self) {
        match self {
            Self::Plain(values) => values.reverse(),
            Self::Packed(values) => values.reverse(),
        }
    }

    fn plain(&self) -> Option<&[u64]> {
        match self {
            Self::Plain(values) => Some(values),
            Self::Packed(_) => None,
        }
    }

    fn packed(&self) -> Option<(&[u32], &[u8])> {
        match self {
            Self::Plain(_) => None,
            Self::Packed(values) => Some((&values.low, &values.high)),
        }
    }
}

#[derive(Debug)]
enum DenseU40 {
    Plain(Vec<u64>),
    Packed(PackedU40),
    U32(Vec<u32>),
}

impl DenseU40 {
    fn zeroed(len: usize) -> Self {
        // discovery ranks are 1..=n, and zero means unvisited
        if len as u64 <= u32::MAX as u64 {
            Self::U32(vec![0; len])
        } else if len as u64 <= DFS_PACKED_MAX {
            Self::Packed(PackedU40::with_len(len))
        } else {
            Self::Plain(vec![0; len])
        }
    }

    fn from_offsets(values: Vec<u64>) -> Self {
        if values.last().copied().unwrap_or(0) > DFS_PACKED_MAX {
            return Self::Plain(values);
        }
        let mut packed = PackedU40::with_len(values.len());
        for (index, value) in values.into_iter().enumerate() {
            packed.set(index, value);
        }
        Self::Packed(packed)
    }

    #[inline]
    fn get(&self, index: usize) -> u64 {
        match self {
            Self::Plain(values) => values[index],
            Self::Packed(values) => values.get(index),
            Self::U32(values) => values[index] as u64,
        }
    }

    #[inline]
    fn set(&mut self, index: usize, value: u64) {
        match self {
            Self::Plain(values) => values[index] = value,
            Self::Packed(values) => values.set(index, value),
            Self::U32(values) => {
                debug_assert!(value <= u32::MAX as u64);
                values[index] = value as u32;
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum EdgeColumn<'a> {
    Plain(&'a [u64]),
    U32(&'a [u32]),
    Packed { low: &'a [u32], high: &'a [u8] },
}

impl EdgeColumn<'_> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::Plain(values) => values.len(),
            Self::U32(values) => values.len(),
            Self::Packed { low, high } => low.len().min(high.len()),
        }
    }

    #[inline]
    fn get(self, index: usize) -> u64 {
        match self {
            Self::Plain(values) => values[index],
            Self::U32(values) => values[index] as u64,
            Self::Packed { low, high } => low[index] as u64 | ((high[index] as u64) << 32),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WideBCTreeError {
    EdgeArrayLengthMismatch,
    NodeCountTooLarge,
    TooManyIncidences,
    EndpointOutOfRange { edge: u64, node: u64 },
}

#[derive(Debug)]
enum CsrColumn {
    Plain(Vec<u64>),
    Atomic32(Vec<AtomicU32>),
    AtomicPacked {
        low: Vec<AtomicU32>,
        high: Vec<AtomicU64>,
    },
}

impl CsrColumn {
    fn zeroed_serial(len: usize, edge_count: usize) -> Self {
        let maximum_edge = edge_count.saturating_sub(1) as u64;
        if maximum_edge <= u32::MAX as u64 {
            Self::Atomic32((0..len).map(|_| AtomicU32::new(0)).collect())
        } else if maximum_edge <= CSR_PACKED_MAX {
            Self::AtomicPacked {
                low: (0..len).map(|_| AtomicU32::new(0)).collect(),
                high: (0..len.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            }
        } else {
            Self::Plain(vec![0; len])
        }
    }

    // pick the layout once, so each fill loop does plain writes
    fn fill_serial(
        &mut self,
        num_nodes: u64,
        offsets: &mut [u64],
        src: EdgeColumn<'_>,
        dst: EdgeColumn<'_>,
    ) -> Result<(), WideBCTreeError> {
        match self {
            Self::Plain(values) => {
                fill_serial_adjacency(num_nodes, offsets, src, dst, |index, edge| {
                    values[index] = edge;
                })
            }
            Self::Atomic32(values) => {
                fill_serial_adjacency(num_nodes, offsets, src, dst, |index, edge| {
                    write_serial_u32(values, index, edge);
                })
            }
            Self::AtomicPacked { low, high } => {
                fill_serial_adjacency(num_nodes, offsets, src, dst, |index, edge| {
                    write_serial_packed(low, high, index, edge);
                })
            }
        }
    }

    #[cfg(test)]
    fn write_serial(&mut self, index: usize, value: u64) {
        match self {
            Self::Plain(values) => values[index] = value,
            Self::Atomic32(values) => write_serial_u32(values, index, value),
            Self::AtomicPacked { low, high } => write_serial_packed(low, high, index, value),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Plain(values) => values.len(),
            Self::Atomic32(values) => values.len(),
            Self::AtomicPacked { low, .. } => low.len(),
        }
    }

    #[inline]
    fn get(&self, index: usize) -> u64 {
        match self {
            Self::Plain(values) => values[index],
            Self::Atomic32(values) => values[index].load(Ordering::Relaxed) as u64,
            Self::AtomicPacked { low, high } => {
                let value = low[index].load(Ordering::Relaxed) as u64;
                let high_bit = high[index / 64].load(Ordering::Relaxed) >> (index % 64) & 1;
                value | (high_bit << 32)
            }
        }
    }

    fn set_atomic(&self, index: usize, value: u64) {
        match self {
            Self::Plain(_) => unreachable!("plain CSR column is sorted directly"),
            Self::Atomic32(values) => values[index].store(value as u32, Ordering::Relaxed),
            Self::AtomicPacked { low, high } => {
                low[index].store(value as u32, Ordering::Relaxed);
                let mask = 1u64 << (index % 64);
                if value > u32::MAX as u64 {
                    high[index / 64].fetch_or(mask, Ordering::Relaxed);
                } else {
                    high[index / 64].fetch_and(!mask, Ordering::Relaxed);
                }
            }
        }
    }

    fn swap_atomic(&self, left: usize, right: usize) {
        if left == right {
            return;
        }
        let left_value = self.get(left);
        let right_value = self.get(right);
        self.set_atomic(left, right_value);
        self.set_atomic(right, left_value);
    }

    fn sort_adjacency(&mut self, offsets: &DenseU40, nodes: usize, workers: usize) {
        if let Self::Plain(values) = self {
            for node in 0..nodes {
                let begin = offsets.get(node) as usize;
                let end = offsets.get(node + 1) as usize;
                values[begin..end].sort_unstable();
            }
            return;
        }

        let column: &CsrColumn = self;
        let workers = workers.min(nodes).max(1);
        if workers == 1 {
            sort_atomic_adjacency_range(column, offsets, 0, nodes);
            return;
        }
        thread::scope(|scope| {
            for worker in 0..workers {
                let begin = nodes * worker / workers;
                let end = nodes * (worker + 1) / workers;
                scope.spawn(move || sort_atomic_adjacency_range(column, offsets, begin, end));
            }
        });
    }
}

fn sort_atomic_adjacency_range(column: &CsrColumn, offsets: &DenseU40, begin: usize, end: usize) {
    for node in begin..end {
        let first = offsets.get(node) as usize;
        let length = offsets.get(node + 1) as usize - first;
        heap_sort_atomic(column, first, length);
    }
}

fn heap_sort_atomic(column: &CsrColumn, begin: usize, length: usize) {
    if length < 2 {
        return;
    }
    for root in (0..length / 2).rev() {
        sift_down_atomic(column, begin, root, length);
    }
    for end in (1..length).rev() {
        column.swap_atomic(begin, begin + end);
        sift_down_atomic(column, begin, 0, end);
    }
}

fn sift_down_atomic(column: &CsrColumn, begin: usize, mut root: usize, length: usize) {
    loop {
        let left = root * 2 + 1;
        if left >= length {
            return;
        }
        let right = left + 1;
        let child = if right < length && column.get(begin + left) < column.get(begin + right) {
            right
        } else {
            left
        };
        if column.get(begin + root) >= column.get(begin + child) {
            return;
        }
        column.swap_atomic(begin + root, begin + child);
        root = child;
    }
}

#[derive(Debug)]
pub struct WideCsrGraph<'a> {
    num_nodes: u64,
    offsets: DenseU40,
    edge_ids: CsrColumn,
    src: EdgeColumn<'a>,
    dst: EdgeColumn<'a>,
}

impl<'a> WideCsrGraph<'a> {
    pub fn from_edge_arrays(
        num_nodes: u64,
        src: &'a [u64],
        dst: &'a [u64],
    ) -> Result<Self, WideBCTreeError> {
        let workers = if src.len() < PARALLEL_CSR_MIN_EDGES {
            1
        } else {
            csr_worker_count(src.len(), spqr_thread_count())
        };
        Self::from_columns(
            num_nodes,
            EdgeColumn::Plain(src),
            EdgeColumn::Plain(dst),
            workers,
        )
    }

    #[cfg(test)]
    fn from_edge_arrays_with_workers(
        num_nodes: u64,
        src: &'a [u64],
        dst: &'a [u64],
        workers: usize,
    ) -> Result<Self, WideBCTreeError> {
        Self::from_columns(
            num_nodes,
            EdgeColumn::Plain(src),
            EdgeColumn::Plain(dst),
            workers,
        )
    }

    pub(crate) fn from_u32_edge_arrays(
        num_nodes: u64,
        src: &'a [u32],
        dst: &'a [u32],
        workers: usize,
    ) -> Result<Self, WideBCTreeError> {
        let workers = csr_worker_count(src.len(), workers);
        Self::from_columns(num_nodes, EdgeColumn::U32(src), EdgeColumn::U32(dst), workers)
    }

    pub(crate) fn from_packed_edge_arrays(
        num_nodes: u64,
        src_low: &'a [u32],
        src_high: &'a [u8],
        dst_low: &'a [u32],
        dst_high: &'a [u8],
        workers: usize,
    ) -> Result<Self, WideBCTreeError> {
        let workers = csr_worker_count(src_low.len(), workers);
        Self::from_columns(
            num_nodes,
            EdgeColumn::Packed {
                low: src_low,
                high: src_high,
            },
            EdgeColumn::Packed {
                low: dst_low,
                high: dst_high,
            },
            workers,
        )
    }

    fn from_edge_arrays_ordered(
        num_nodes: u64,
        src: &'a [u64],
        dst: &'a [u64],
    ) -> Result<Self, WideBCTreeError> {
        let workers = csr_worker_count(src.len(), spqr_thread_count());
        let mut graph = Self::from_columns(
            num_nodes,
            EdgeColumn::Plain(src),
            EdgeColumn::Plain(dst),
            workers,
        )?;
        graph.sort_adjacency_by_edge_id(workers);
        Ok(graph)
    }

    fn from_packed_edge_arrays_ordered(
        num_nodes: u64,
        src_low: &'a [u32],
        src_high: &'a [u8],
        dst_low: &'a [u32],
        dst_high: &'a [u8],
        workers: usize,
    ) -> Result<Self, WideBCTreeError> {
        let workers = csr_worker_count(src_low.len(), workers);
        let mut graph = Self::from_columns(
            num_nodes,
            EdgeColumn::Packed {
                low: src_low,
                high: src_high,
            },
            EdgeColumn::Packed {
                low: dst_low,
                high: dst_high,
            },
            workers,
        )?;
        graph.sort_adjacency_by_edge_id(workers);
        Ok(graph)
    }

    fn sort_adjacency_by_edge_id(&mut self, workers: usize) {
        // one worker always uses the serial fill, which keeps edges in input order per row
        if workers <= 1 {
            return;
        }
        self.edge_ids
            .sort_adjacency(&self.offsets, self.num_nodes as usize, workers);
    }

    fn from_columns(
        num_nodes: u64,
        src: EdgeColumn<'a>,
        dst: EdgeColumn<'a>,
        workers: usize,
    ) -> Result<Self, WideBCTreeError> {
        if src.len() != dst.len() {
            return Err(WideBCTreeError::EdgeArrayLengthMismatch);
        }

        let node_count =
            usize::try_from(num_nodes).map_err(|_| WideBCTreeError::NodeCountTooLarge)?;
        let workers = workers.min(src.len().max(1));
        if workers <= 1 {
            return Self::from_edge_arrays_serial(num_nodes, node_count, src, dst);
        }
        Self::from_edge_arrays_parallel(num_nodes, node_count, src, dst, workers)
    }

    fn from_edge_arrays_serial(
        num_nodes: u64,
        node_count: usize,
        src: EdgeColumn<'a>,
        dst: EdgeColumn<'a>,
    ) -> Result<Self, WideBCTreeError> {
        let packed = std::env::var_os("BF_SPQR_SERIAL_PACKED_CSR")
            .is_some_and(|value| value == "1");
        Self::from_edge_arrays_serial_with_packing(num_nodes, node_count, src, dst, packed)
    }

    fn from_edge_arrays_serial_with_packing(
        num_nodes: u64,
        node_count: usize,
        src: EdgeColumn<'a>,
        dst: EdgeColumn<'a>,
        packed: bool,
    ) -> Result<Self, WideBCTreeError> {
        let offset_len = node_count
            .checked_add(1)
            .ok_or(WideBCTreeError::NodeCountTooLarge)?;
        let mut offsets = vec![0u64; offset_len];

        for edge_idx in 0..src.len() {
            let u = src.get(edge_idx);
            let v = dst.get(edge_idx);
            let edge = edge_idx as u64;
            let u_idx = checked_node_index(num_nodes, edge, u)?;
            let v_idx = checked_node_index(num_nodes, edge, v)?;
            if u_idx == v_idx {
                continue;
            }
            offsets[u_idx + 1] = offsets[u_idx + 1]
                .checked_add(1)
                .ok_or(WideBCTreeError::TooManyIncidences)?;
            offsets[v_idx + 1] = offsets[v_idx + 1]
                .checked_add(1)
                .ok_or(WideBCTreeError::TooManyIncidences)?;
        }

        for node in 1..offsets.len() {
            offsets[node] = offsets[node]
                .checked_add(offsets[node - 1])
                .ok_or(WideBCTreeError::TooManyIncidences)?;
        }

        let adjacency_len =
            usize::try_from(offsets[node_count]).map_err(|_| WideBCTreeError::TooManyIncidences)?;
        let mut edge_ids = if packed {
            CsrColumn::zeroed_serial(adjacency_len, src.len())
        } else {
            CsrColumn::Plain(vec![0; adjacency_len])
        };

        edge_ids.fill_serial(num_nodes, &mut offsets, src, dst)?;
        // each cursor now holds its row's end, shift right to get the row starts back
        offsets.copy_within(..node_count, 1);
        offsets[0] = 0;

        let offsets = DenseU40::from_offsets(offsets);
        Ok(Self {
            num_nodes,
            offsets,
            edge_ids,
            src,
            dst,
        })
    }

    fn from_edge_arrays_parallel(
        num_nodes: u64,
        node_count: usize,
        src: EdgeColumn<'a>,
        dst: EdgeColumn<'a>,
        workers: usize,
    ) -> Result<Self, WideBCTreeError> {
        let counts: Vec<AtomicU32> = (0..node_count).map(|_| AtomicU32::new(0)).collect();
        let first_invalid = AtomicUsize::new(usize::MAX);
        let degree_overflow = AtomicUsize::new(0);
        let edge_chunk_len = src.len().div_ceil(workers);

        thread::scope(|scope| {
            for chunk_index in 0..workers {
                let edge_start = chunk_index * edge_chunk_len;
                let edge_end = (edge_start + edge_chunk_len).min(src.len());
                if edge_start == edge_end {
                    continue;
                }
                let src = src;
                let dst = dst;
                let counts = &counts;
                let first_invalid = &first_invalid;
                let degree_overflow = &degree_overflow;
                scope.spawn(move || {
                    for edge_index in edge_start..edge_end {
                        let u = src.get(edge_index);
                        let v = dst.get(edge_index);
                        if u >= num_nodes || v >= num_nodes {
                            first_invalid.fetch_min(edge_index, Ordering::Relaxed);
                            break;
                        }
                        if u == v {
                            continue;
                        }
                        if counts[u as usize].fetch_add(1, Ordering::Relaxed) == u32::MAX {
                            degree_overflow.store(1, Ordering::Relaxed);
                        }
                        if counts[v as usize].fetch_add(1, Ordering::Relaxed) == u32::MAX {
                            degree_overflow.store(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });

        let invalid_edge = first_invalid.load(Ordering::Relaxed);
        if invalid_edge != usize::MAX {
            return Err(invalid_endpoint_error(num_nodes, src, dst, invalid_edge));
        }
        if degree_overflow.load(Ordering::Relaxed) != 0 {
            drop(counts);
            return Self::from_edge_arrays_parallel_wide(num_nodes, node_count, src, dst, workers);
        }

        if src.len() as u64 > CSR_PACKED_MAX {
            drop(counts);
            return Self::from_edge_arrays_serial(num_nodes, node_count, src, dst);
        }
        let (offsets, adjacency_len) = prefix_counts_parallel_u32(&counts, workers)?;

        if src.len() <= u32::MAX as usize {
            let edge_ids: Vec<AtomicU32> = (0..adjacency_len).map(|_| AtomicU32::new(0)).collect();
            thread::scope(|scope| {
                for chunk_index in 0..workers {
                    let edge_start = chunk_index * edge_chunk_len;
                    let edge_end = (edge_start + edge_chunk_len).min(src.len());
                    if edge_start == edge_end {
                        continue;
                    }
                    let src = src;
                    let dst = dst;
                    let counts = &counts;
                    let offsets = &offsets;
                    let edge_ids = &edge_ids;
                    scope.spawn(move || {
                        for edge_index in edge_start..edge_end {
                            let u = src.get(edge_index);
                            let v = dst.get(edge_index);
                            if u == v {
                                continue;
                            }
                            let edge = edge_index as u64;
                            write_atomic_adjacency_u32(counts, offsets, edge_ids, u as usize, edge);
                            write_atomic_adjacency_u32(counts, offsets, edge_ids, v as usize, edge);
                        }
                    });
                }
            });
            drop(counts);
            return Ok(Self {
                num_nodes,
                offsets: DenseU40::Packed(offsets),
                edge_ids: CsrColumn::Atomic32(edge_ids),
                src,
                dst,
            });
        }

        let edge_ids: Vec<AtomicU32> = (0..adjacency_len).map(|_| AtomicU32::new(0)).collect();
        let high: Vec<AtomicU64> = (0..adjacency_len.div_ceil(64))
            .map(|_| AtomicU64::new(0))
            .collect();
        thread::scope(|scope| {
            for chunk_index in 0..workers {
                let edge_start = chunk_index * edge_chunk_len;
                let edge_end = (edge_start + edge_chunk_len).min(src.len());
                if edge_start == edge_end {
                    continue;
                }
                let src = src;
                let dst = dst;
                let counts = &counts;
                let offsets = &offsets;
                let edge_ids = &edge_ids;
                let high = &high;
                scope.spawn(move || {
                    for edge_index in edge_start..edge_end {
                        let u = src.get(edge_index);
                        let v = dst.get(edge_index);
                        if u == v {
                            continue;
                        }
                        let edge = edge_index as u64;
                        write_atomic_adjacency_u32_packed(
                            counts, offsets, edge_ids, high, u as usize, edge,
                        );
                        write_atomic_adjacency_u32_packed(
                            counts, offsets, edge_ids, high, v as usize, edge,
                        );
                    }
                });
            }
        });
        drop(counts);
        Ok(Self {
            num_nodes,
            offsets: DenseU40::Packed(offsets),
            edge_ids: CsrColumn::AtomicPacked {
                low: edge_ids,
                high,
            },
            src,
            dst,
        })
    }

    fn from_edge_arrays_parallel_wide(
        num_nodes: u64,
        node_count: usize,
        src: EdgeColumn<'a>,
        dst: EdgeColumn<'a>,
        workers: usize,
    ) -> Result<Self, WideBCTreeError> {
        let counts: Vec<AtomicU64> = (0..node_count).map(|_| AtomicU64::new(0)).collect();
        let edge_chunk_len = src.len().div_ceil(workers);

        thread::scope(|scope| {
            for chunk_index in 0..workers {
                let edge_start = chunk_index * edge_chunk_len;
                let edge_end = (edge_start + edge_chunk_len).min(src.len());
                if edge_start == edge_end {
                    continue;
                }
                let src = src;
                let dst = dst;
                let counts = &counts;
                scope.spawn(move || {
                    for edge_index in edge_start..edge_end {
                        let u = src.get(edge_index);
                        let v = dst.get(edge_index);
                        if u == v {
                            continue;
                        }
                        counts[u as usize].fetch_add(1, Ordering::Relaxed);
                        counts[v as usize].fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });

        let (offsets, adjacency_len) = prefix_counts_parallel(&counts, workers)?;
        if src.len() as u64 > CSR_PACKED_MAX {
            drop(counts);
            return Self::from_edge_arrays_serial(num_nodes, node_count, src, dst);
        }
        if src.len() <= u32::MAX as usize {
            let edge_ids: Vec<AtomicU32> = (0..adjacency_len).map(|_| AtomicU32::new(0)).collect();
            thread::scope(|scope| {
                for chunk_index in 0..workers {
                    let edge_start = chunk_index * edge_chunk_len;
                    let edge_end = (edge_start + edge_chunk_len).min(src.len());
                    if edge_start == edge_end {
                        continue;
                    }
                    let src = src;
                    let dst = dst;
                    let counts = &counts;
                    let edge_ids = &edge_ids;
                    scope.spawn(move || {
                        for edge_index in edge_start..edge_end {
                            let u = src.get(edge_index);
                            let v = dst.get(edge_index);
                            if u == v {
                                continue;
                            }
                            let edge = edge_index as u64;
                            write_atomic_adjacency(counts, edge_ids, u as usize, edge);
                            write_atomic_adjacency(counts, edge_ids, v as usize, edge);
                        }
                    });
                }
            });
            drop(counts);
            let offsets = DenseU40::from_offsets(offsets);
            return Ok(Self {
                num_nodes,
                offsets,
                edge_ids: CsrColumn::Atomic32(edge_ids),
                src,
                dst,
            });
        }

        let edge_ids: Vec<AtomicU32> = (0..adjacency_len).map(|_| AtomicU32::new(0)).collect();
        let high: Vec<AtomicU64> = (0..adjacency_len.div_ceil(64))
            .map(|_| AtomicU64::new(0))
            .collect();
        thread::scope(|scope| {
            for chunk_index in 0..workers {
                let edge_start = chunk_index * edge_chunk_len;
                let edge_end = (edge_start + edge_chunk_len).min(src.len());
                if edge_start == edge_end {
                    continue;
                }
                let src = src;
                let dst = dst;
                let counts = &counts;
                let edge_ids = &edge_ids;
                let high = &high;
                scope.spawn(move || {
                    for edge_index in edge_start..edge_end {
                        let u = src.get(edge_index);
                        let v = dst.get(edge_index);
                        if u == v {
                            continue;
                        }
                        let edge = edge_index as u64;
                        write_atomic_adjacency_packed(counts, edge_ids, high, u as usize, edge);
                        write_atomic_adjacency_packed(counts, edge_ids, high, v as usize, edge);
                    }
                });
            }
        });
        drop(counts);
        let offsets = DenseU40::from_offsets(offsets);
        Ok(Self {
            num_nodes,
            offsets,
            edge_ids: CsrColumn::AtomicPacked {
                low: edge_ids,
                high,
            },
            src,
            dst,
        })
    }

    #[inline]
    pub fn num_nodes(&self) -> u64 {
        self.num_nodes
    }

    #[inline]
    pub fn num_edges(&self) -> u64 {
        self.src.len() as u64
    }

    #[inline]
    pub(crate) fn adjacency_range(&self, node: usize) -> Range<usize> {
        let start = usize::try_from(self.offsets.get(node)).expect("CSR offset exceeds usize");
        let end = usize::try_from(self.offsets.get(node + 1)).expect("CSR offset exceeds usize");
        start..end
    }

    #[inline]
    pub(crate) fn adjacency_at(&self, node: usize, index: usize) -> (u64, u64) {
        let edge = self.edge_ids.get(index);
        let (source, target) = self.edge_endpoints(edge);
        let node = node as u64;
        (if source == node { target } else { source }, edge)
    }

    #[inline]
    pub(crate) fn edge_endpoints(&self, edge: u64) -> (u64, u64) {
        let index = usize::try_from(edge).expect("edge ID exceeds usize");
        (self.src.get(index), self.dst.get(index))
    }

    #[inline]
    fn non_loop_edge_count(&self) -> usize {
        self.edge_ids.len() / 2
    }
}

fn csr_worker_count(edge_count: usize, configured_workers: usize) -> usize {
    if edge_count < PARALLEL_CSR_MIN_EDGES {
        return 1;
    }
    configured_workers
        .min(edge_count.div_ceil(PARALLEL_CSR_EDGES_PER_WORKER))
        .max(1)
}

fn invalid_endpoint_error(
    num_nodes: u64,
    src: EdgeColumn<'_>,
    dst: EdgeColumn<'_>,
    edge: usize,
) -> WideBCTreeError {
    let node = if src.get(edge) >= num_nodes {
        src.get(edge)
    } else {
        dst.get(edge)
    };
    WideBCTreeError::EndpointOutOfRange {
        edge: edge as u64,
        node,
    }
}

fn prefix_counts_parallel(
    counts: &[AtomicU64],
    workers: usize,
) -> Result<(Vec<u64>, usize), WideBCTreeError> {
    let node_count = counts.len();
    let offset_len = node_count
        .checked_add(1)
        .ok_or(WideBCTreeError::NodeCountTooLarge)?;
    let mut offsets = vec![0u64; offset_len];
    if node_count == 0 {
        return Ok((offsets, 0));
    }

    let workers = workers.min(node_count);
    let chunk_len = node_count.div_ceil(workers);
    let mut partials = Vec::with_capacity(workers);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (chunk_index, offset_chunk) in offsets[..node_count].chunks_mut(chunk_len).enumerate() {
            let count_start = chunk_index * chunk_len;
            let count_chunk = &counts[count_start..count_start + offset_chunk.len()];
            handles.push(scope.spawn(move || {
                let mut total = 0u64;
                for (offset, count) in offset_chunk.iter_mut().zip(count_chunk) {
                    let degree = count.load(Ordering::Relaxed);
                    *offset = total;
                    total = total
                        .checked_add(degree)
                        .ok_or(WideBCTreeError::TooManyIncidences)?;
                }
                Ok::<_, WideBCTreeError>(total)
            }));
        }
        for handle in handles {
            partials.push(handle.join().expect("CSR prefix worker panicked")?);
        }
        Ok::<_, WideBCTreeError>(())
    })?;

    let mut bases = Vec::with_capacity(partials.len());
    let mut total = 0u64;
    for chunk_total in partials {
        bases.push(total);
        total = total
            .checked_add(chunk_total)
            .ok_or(WideBCTreeError::TooManyIncidences)?;
    }

    thread::scope(|scope| {
        for ((offset_chunk, count_chunk), base) in offsets[..node_count]
            .chunks_mut(chunk_len)
            .zip(counts.chunks(chunk_len))
            .zip(bases)
        {
            scope.spawn(move || {
                for (offset, count) in offset_chunk.iter_mut().zip(count_chunk) {
                    *offset += base;
                    count.store(*offset, Ordering::Relaxed);
                }
            });
        }
    });
    offsets[node_count] = total;

    let adjacency_len = usize::try_from(total).map_err(|_| WideBCTreeError::TooManyIncidences)?;
    Ok((offsets, adjacency_len))
}

fn prefix_counts_parallel_u32(
    counts: &[AtomicU32],
    workers: usize,
) -> Result<(PackedU40, usize), WideBCTreeError> {
    let node_count = counts.len();
    let offset_len = node_count
        .checked_add(1)
        .ok_or(WideBCTreeError::NodeCountTooLarge)?;
    let mut offsets = PackedU40::with_len(offset_len);
    if node_count == 0 {
        return Ok((offsets, 0));
    }

    let workers = workers.min(node_count).max(1);
    let chunk_len = node_count.div_ceil(workers);
    let mut partials = Vec::with_capacity(workers);
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for (chunk_index, (low_chunk, high_chunk)) in offsets.low[..node_count]
            .chunks_mut(chunk_len)
            .zip(offsets.high[..node_count].chunks_mut(chunk_len))
            .enumerate()
        {
            let count_start = chunk_index * chunk_len;
            let count_chunk = &counts[count_start..count_start + low_chunk.len()];
            handles.push(scope.spawn(move || {
                let mut total = 0u64;
                for ((low, high), count) in low_chunk.iter_mut().zip(high_chunk).zip(count_chunk) {
                    *low = total as u32;
                    *high = (total >> 32) as u8;
                    total = total
                        .checked_add(u64::from(count.load(Ordering::Relaxed)))
                        .ok_or(WideBCTreeError::TooManyIncidences)?;
                }
                Ok::<_, WideBCTreeError>(total)
            }));
        }
        for handle in handles {
            partials.push(handle.join().expect("CSR prefix worker panicked")?);
        }
        Ok::<_, WideBCTreeError>(())
    })?;

    let mut bases = Vec::with_capacity(partials.len());
    let mut total = 0u64;
    for chunk_total in partials {
        bases.push(total);
        total = total
            .checked_add(chunk_total)
            .ok_or(WideBCTreeError::TooManyIncidences)?;
    }

    thread::scope(|scope| {
        for ((low_chunk, high_chunk), base) in offsets.low[..node_count]
            .chunks_mut(chunk_len)
            .zip(offsets.high[..node_count].chunks_mut(chunk_len))
            .zip(bases)
        {
            scope.spawn(move || {
                for (low, high) in low_chunk.iter_mut().zip(high_chunk) {
                    let offset = u64::from(*low) | (u64::from(*high) << 32);
                    let offset = offset + base;
                    *low = offset as u32;
                    *high = (offset >> 32) as u8;
                }
            });
        }
    });
    offsets.set(node_count, total);

    let adjacency_len = usize::try_from(total).map_err(|_| WideBCTreeError::TooManyIncidences)?;
    Ok((offsets, adjacency_len))
}

fn checked_node_index(num_nodes: u64, edge: u64, node: u64) -> Result<usize, WideBCTreeError> {
    if node >= num_nodes {
        return Err(WideBCTreeError::EndpointOutOfRange { edge, node });
    }
    usize::try_from(node).map_err(|_| WideBCTreeError::NodeCountTooLarge)
}

fn fill_serial_adjacency<F>(
    num_nodes: u64,
    offsets: &mut [u64],
    src: EdgeColumn<'_>,
    dst: EdgeColumn<'_>,
    mut write: F,
) -> Result<(), WideBCTreeError>
where
    F: FnMut(usize, u64),
{
    for edge_idx in 0..src.len() {
        let u = src.get(edge_idx);
        let v = dst.get(edge_idx);
        let edge = edge_idx as u64;
        let u_idx = checked_node_index(num_nodes, edge, u)?;
        let v_idx = checked_node_index(num_nodes, edge, v)?;
        if u_idx == v_idx {
            continue;
        }
        write_adjacency(offsets, &mut write, u_idx, edge);
        write_adjacency(offsets, &mut write, v_idx, edge);
    }
    Ok(())
}

#[inline]
fn write_adjacency<F>(next: &mut [u64], write: &mut F, node: usize, edge: u64)
where
    F: FnMut(usize, u64),
{
    let index = usize::try_from(next[node]).expect("CSR offset exceeds usize");
    write(index, edge);
    next[node] += 1;
}

#[inline]
fn write_serial_u32(values: &mut [AtomicU32], index: usize, edge: u64) {
    debug_assert!(edge <= u32::MAX as u64);
    *values[index].get_mut() = edge as u32;
}

// each slot is written once, so high bits only need setting for ids >= 2^32
#[inline]
fn write_serial_packed(
    low: &mut [AtomicU32],
    high: &mut [AtomicU64],
    index: usize,
    edge: u64,
) {
    debug_assert!(edge <= CSR_PACKED_MAX);
    *low[index].get_mut() = edge as u32;
    if edge > u32::MAX as u64 {
        *high[index / 64].get_mut() |= 1u64 << (index % 64);
    }
}

fn write_atomic_adjacency(cursors: &[AtomicU64], edge_ids: &[AtomicU32], node: usize, edge: u64) {
    let index = usize::try_from(cursors[node].fetch_add(1, Ordering::Relaxed))
        .expect("CSR offset exceeds usize");
    edge_ids[index].store(edge as u32, Ordering::Relaxed);
}

fn write_atomic_adjacency_u32(
    cursors: &[AtomicU32],
    offsets: &PackedU40,
    edge_ids: &[AtomicU32],
    node: usize,
    edge: u64,
) {
    let remaining = cursors[node].fetch_sub(1, Ordering::Relaxed);
    debug_assert!(remaining != 0);
    let index = usize::try_from(offsets.get(node) + u64::from(remaining - 1))
        .expect("CSR offset exceeds usize");
    edge_ids[index].store(edge as u32, Ordering::Relaxed);
}

fn write_atomic_adjacency_packed(
    cursors: &[AtomicU64],
    edge_ids: &[AtomicU32],
    high: &[AtomicU64],
    node: usize,
    edge: u64,
) {
    let index = usize::try_from(cursors[node].fetch_add(1, Ordering::Relaxed))
        .expect("CSR offset exceeds usize");
    edge_ids[index].store(edge as u32, Ordering::Relaxed);
    if edge > u32::MAX as u64 {
        high[index / 64].fetch_or(1u64 << (index % 64), Ordering::Relaxed);
    }
}

fn write_atomic_adjacency_u32_packed(
    cursors: &[AtomicU32],
    offsets: &PackedU40,
    edge_ids: &[AtomicU32],
    high: &[AtomicU64],
    node: usize,
    edge: u64,
) {
    let remaining = cursors[node].fetch_sub(1, Ordering::Relaxed);
    debug_assert!(remaining != 0);
    let index = usize::try_from(offsets.get(node) + u64::from(remaining - 1))
        .expect("CSR offset exceeds usize");
    edge_ids[index].store(edge as u32, Ordering::Relaxed);
    if edge > u32::MAX as u64 {
        high[index / 64].fetch_or(1u64 << (index % 64), Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WideBlock {
    pub node_start: u64,
    pub node_count: u64,
    pub edge_start: u64,
    pub edge_count: u64,
}

#[derive(Clone, Debug)]
pub struct WideBCTree {
    blocks: Vec<WideBlock>,
    block_nodes_flat: Option<IdVec>,
    identity_node_prefix: u64,
    block_edges_flat: IdVec,
    identity_edge_prefix: u64,
    cut_vertices: Vec<u64>,
    is_cut: Vec<u64>,
    num_nodes: u64,
    pub num_components: u64,
}

impl WideBCTree {
    pub(crate) fn release_block_memberships(&mut self) {
        self.block_nodes_flat = None;
        self.block_edges_flat = IdVec::new(false);
        self.identity_node_prefix = 0;
        self.identity_edge_prefix = 0;
    }

    pub fn build(graph: &WideCsrGraph<'_>) -> Self {
        Self::build_with_storage(graph, false, true, false, false)
    }

    fn build_with_storage(
        graph: &WideCsrGraph<'_>,
        packed: bool,
        store_block_nodes: bool,
        preserve_edge_order: bool,
        skip_bridges: bool,
    ) -> Self {
        if graph.num_nodes == 0 {
            return Self {
                blocks: Vec::new(),
                block_nodes_flat: store_block_nodes.then(|| IdVec::new(packed)),
                identity_node_prefix: 0,
                block_edges_flat: IdVec::new(packed),
                identity_edge_prefix: 0,
                cut_vertices: Vec::new(),
                is_cut: Vec::new(),
                num_nodes: 0,
                num_components: 0,
            };
        }

        let mut builder = WideBCTreeBuilder::new(
            graph,
            packed,
            store_block_nodes,
            preserve_edge_order,
            skip_bridges,
        );
        builder.build();
        builder.into_tree()
    }

    pub fn from_edge_arrays(
        num_nodes: u64,
        src: &[u64],
        dst: &[u64],
    ) -> Result<Self, WideBCTreeError> {
        let graph = WideCsrGraph::from_edge_arrays(num_nodes, src, dst)?;
        Ok(Self::build(&graph))
    }

    pub(crate) fn from_edge_arrays_ordered(
        num_nodes: u64,
        src: &[u64],
        dst: &[u64],
    ) -> Result<Self, WideBCTreeError> {
        let graph = WideCsrGraph::from_edge_arrays_ordered(num_nodes, src, dst)?;
        Ok(Self::build_with_storage(&graph, false, true, true, false))
    }

    pub(crate) fn from_u32_edge_arrays(
        num_nodes: u64,
        src: &[u32],
        dst: &[u32],
        workers: usize,
        compact: bool,
        ordered: bool,
        cyclic: bool,
    ) -> Result<Self, WideBCTreeError> {
        let mut graph = WideCsrGraph::from_u32_edge_arrays(num_nodes, src, dst, workers)?;
        if ordered {
            graph.sort_adjacency_by_edge_id(csr_worker_count(src.len(), workers));
        }
        // Endpoints are stored as u32. Edge positions and output stay 64 bit
        let packed = num_nodes <= DFS_PACKED_MAX && graph.num_edges() <= DFS_PACKED_MAX;
        Ok(Self::build_with_storage(&graph, packed, !compact, ordered, cyclic))
    }

    pub(crate) fn from_packed_edge_arrays(
        num_nodes: u64,
        src_low: &[u32],
        src_high: &[u8],
        dst_low: &[u32],
        dst_high: &[u8],
        workers: usize,
    ) -> Result<Self, WideBCTreeError> {
        let graph = WideCsrGraph::from_packed_edge_arrays(
            num_nodes, src_low, src_high, dst_low, dst_high, workers,
        )?;
        let packed = num_nodes <= DFS_PACKED_MAX && graph.num_edges() <= DFS_PACKED_MAX;
        Ok(Self::build_with_storage(&graph, packed, true, false, false))
    }

    pub(crate) fn from_packed_edge_arrays_ordered(
        num_nodes: u64,
        src_low: &[u32],
        src_high: &[u8],
        dst_low: &[u32],
        dst_high: &[u8],
        workers: usize,
    ) -> Result<Self, WideBCTreeError> {
        let graph = WideCsrGraph::from_packed_edge_arrays_ordered(
            num_nodes, src_low, src_high, dst_low, dst_high, workers,
        )?;
        let packed = num_nodes <= DFS_PACKED_MAX && graph.num_edges() <= DFS_PACKED_MAX;
        Ok(Self::build_with_storage(&graph, packed, true, true, false))
    }

    pub(crate) fn from_packed_edge_arrays_compact(
        num_nodes: u64,
        src_low: &[u32],
        src_high: &[u8],
        dst_low: &[u32],
        dst_high: &[u8],
        workers: usize,
    ) -> Result<Self, WideBCTreeError> {
        let graph = WideCsrGraph::from_packed_edge_arrays(
            num_nodes, src_low, src_high, dst_low, dst_high, workers,
        )?;
        let packed = num_nodes <= DFS_PACKED_MAX && graph.num_edges() <= DFS_PACKED_MAX;
        Ok(Self::build_with_storage(
            &graph, packed, false, false, false,
        ))
    }

    pub(crate) fn from_edge_arrays_cyclic(
        num_nodes: u64,
        src: &[u64],
        dst: &[u64],
    ) -> Result<Self, WideBCTreeError> {
        let graph = WideCsrGraph::from_edge_arrays(num_nodes, src, dst)?;
        Ok(Self::build_with_storage(&graph, false, true, false, true))
    }

    pub(crate) fn from_packed_edge_arrays_cyclic_compact(
        num_nodes: u64,
        src_low: &[u32],
        src_high: &[u8],
        dst_low: &[u32],
        dst_high: &[u8],
        workers: usize,
    ) -> Result<Self, WideBCTreeError> {
        let graph = WideCsrGraph::from_packed_edge_arrays(
            num_nodes, src_low, src_high, dst_low, dst_high, workers,
        )?;
        let packed = num_nodes <= DFS_PACKED_MAX && graph.num_edges() <= DFS_PACKED_MAX;
        Ok(Self::build_with_storage(&graph, packed, false, false, true))
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn num_cut_vertices(&self) -> usize {
        self.cut_vertices.len()
    }

    #[inline]
    pub fn is_biconnected(&self) -> bool {
        self.num_components == 1 && self.blocks.len() == 1 && self.cut_vertices.is_empty()
    }

    #[inline]
    pub fn is_cut_vertex(&self, node: u64) -> bool {
        let Ok(node) = usize::try_from(node) else {
            return false;
        };
        if node >= self.num_nodes as usize {
            return false;
        }
        let word = node / 64;
        let bit = node % 64;
        (self.is_cut[word] & (1u64 << bit)) != 0
    }

    #[inline]
    pub fn block(&self, index: usize) -> &WideBlock {
        &self.blocks[index]
    }

    #[inline]
    pub fn block_nodes(&self, index: usize) -> &[u64] {
        let block = self.block(index);
        let start = block.node_start as usize;
        let end = start + block.node_count as usize;
        &self
            .block_nodes_flat
            .as_ref()
            .expect("compact BC-tree does not store block nodes")
            .plain()
            .expect("packed BC-tree nodes do not have a u64 slice")[start..end]
    }

    #[inline]
    pub fn block_edges(&self, index: usize) -> &[u64] {
        let block = self.block(index);
        let start = block.edge_start as usize;
        let end = start + block.edge_count as usize;
        &self
            .block_edges_flat
            .plain()
            .expect("packed BC-tree edges do not have a u64 slice")[start..end]
    }

    #[inline]
    pub fn cut_vertices(&self) -> &[u64] {
        &self.cut_vertices
    }

    #[inline]
    pub fn total_block_nodes(&self) -> u64 {
        self.blocks
            .last()
            .map_or(0, |block| block.node_start + block.node_count)
    }

    #[inline]
    pub fn total_block_edges(&self) -> u64 {
        self.identity_edge_prefix + self.block_edges_flat.len() as u64
    }

    #[inline]
    pub fn block_node_offset(&self, index: usize) -> u64 {
        if index == self.blocks.len() {
            self.total_block_nodes()
        } else {
            self.blocks[index].node_start
        }
    }

    #[inline]
    pub fn block_edge_offset(&self, index: usize) -> u64 {
        if index == self.blocks.len() {
            self.total_block_edges()
        } else {
            self.blocks[index].edge_start
        }
    }

    #[inline]
    pub fn nodes_flat(&self) -> &[u64] {
        self.block_nodes_flat
            .as_ref()
            .expect("compact BC-tree does not store block nodes")
            .plain()
            .expect("packed BC-tree nodes do not have a u64 slice")
    }

    #[inline]
    pub fn edges_flat(&self) -> &[u64] {
        self.block_edges_flat
            .plain()
            .expect("packed BC-tree edges do not have a u64 slice")
    }

    #[inline]
    pub(crate) fn node_at(&self, index: usize) -> u64 {
        let index = index as u64;
        if index < self.identity_node_prefix {
            index
        } else {
            self.block_nodes_flat
                .as_ref()
                .expect("compact BC-tree does not store block nodes")
                .get((index - self.identity_node_prefix) as usize)
        }
    }

    #[inline]
    pub(crate) fn edge_at(&self, index: usize) -> u64 {
        let index = index as u64;
        if index < self.identity_edge_prefix {
            index
        } else {
            self.block_edges_flat
                .get((index - self.identity_edge_prefix) as usize)
        }
    }

    pub(crate) fn nodes_flat_u64(&self) -> Option<&[u64]> {
        let nodes = self.block_nodes_flat.as_ref()?;
        (self.identity_node_prefix == 0)
            .then(|| nodes.plain())
            .flatten()
    }

    #[inline]
    pub(crate) fn stores_block_nodes(&self) -> bool {
        self.block_nodes_flat.is_some()
    }

    pub(crate) fn edges_flat_u64(&self) -> Option<&[u64]> {
        (self.identity_edge_prefix == 0)
            .then(|| self.block_edges_flat.plain())
            .flatten()
    }

    pub(crate) fn nodes_flat_u40(&self) -> Option<(&[u32], &[u8])> {
        self.block_nodes_flat.as_ref()?.packed()
    }

    pub(crate) fn identity_node_prefix(&self) -> u64 {
        self.identity_node_prefix
    }

    pub(crate) fn identity_edge_prefix(&self) -> u64 {
        self.identity_edge_prefix
    }

    pub(crate) fn edges_flat_u40(&self) -> Option<(&[u32], &[u8])> {
        self.block_edges_flat.packed()
    }
}

#[derive(Clone, Copy)]
struct DfsFrame {
    node: usize,
    next: usize,
    parent_edge: u64,
    low: u64,
}

#[derive(Clone, Copy)]
struct DfsAncestor {
    next: usize,
    low: u64,
}

enum DfsStack {
    Plain(Vec<DfsAncestor>),
    PackedU40 {
        next: PackedU40,
        low: PackedU40,
    },
    PackedU33 {
        next: PackedU32Tail<1>,
        low: PackedU32Tail<1>,
    },
    PackedU34 {
        next: PackedU32Tail<2>,
        low: PackedU32Tail<1>,
    },
}

impl DfsStack {
    fn new(graph: &WideCsrGraph<'_>) -> Self {
        let packed =
            graph.num_nodes <= DFS_PACKED_MAX && graph.edge_ids.len() as u64 <= DFS_PACKED_MAX;
        if !packed {
            return Self::Plain(Vec::new());
        }
        let maximum_length = graph.num_nodes as usize;
        if uses_narrow_dfs(graph.num_nodes, maximum_length, 1) {
            if uses_narrow_dfs(graph.edge_ids.len() as u64, maximum_length, 1) {
                return Self::PackedU33 {
                    next: PackedU32Tail::default(),
                    low: PackedU32Tail::default(),
                };
            }
            if uses_narrow_dfs(graph.edge_ids.len() as u64, maximum_length, 2) {
                return Self::PackedU34 {
                    next: PackedU32Tail::default(),
                    low: PackedU32Tail::default(),
                };
            }
        }
        Self::PackedU40 {
            next: PackedU40::default(),
            low: PackedU40::default(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        match self {
            Self::Plain(values) => values.is_empty(),
            Self::PackedU40 { next, .. } => next.is_empty(),
            Self::PackedU33 { next, .. } => next.len() == 0,
            Self::PackedU34 { next, .. } => next.len() == 0,
        }
    }

    #[inline]
    fn last_next(&self) -> usize {
        match self {
            Self::Plain(values) => values.last().expect("DFS stack is empty").next,
            Self::PackedU40 { next, .. } => next.get(next.len() - 1) as usize,
            Self::PackedU33 { next, .. } => next.last() as usize,
            Self::PackedU34 { next, .. } => next.last() as usize,
        }
    }

    #[inline]
    fn push(&mut self, frame: DfsAncestor) {
        match self {
            Self::Plain(values) => values.push(frame),
            Self::PackedU40 { next, low } => {
                next.push(frame.next as u64);
                low.push(frame.low);
            }
            Self::PackedU33 { next, low } => {
                next.push(frame.next as u64);
                low.push(frame.low);
            }
            Self::PackedU34 { next, low } => {
                next.push(frame.next as u64);
                low.push(frame.low);
            }
        }
    }

    #[inline]
    fn pop(&mut self) -> DfsAncestor {
        match self {
            Self::Plain(values) => values.pop().expect("DFS stack is empty"),
            Self::PackedU40 { next, low } => DfsAncestor {
                next: next.pop() as usize,
                low: low.pop(),
            },
            Self::PackedU33 { next, low } => DfsAncestor {
                next: next.pop() as usize,
                low: low.pop(),
            },
            Self::PackedU34 { next, low } => DfsAncestor {
                next: next.pop() as usize,
                low: low.pop(),
            },
        }
    }
}

struct WideBCTreeBuilder<'graph, 'edges> {
    graph: &'graph WideCsrGraph<'edges>,
    disc: DenseU40,
    time: u64,
    edge_stack: IdVec,
    blocks: Vec<WideBlock>,
    block_nodes_flat: Option<IdVec>,
    pending_block_nodes: u64,
    identity_node_prefix: u64,
    block_edges_flat: IdVec,
    identity_edge_prefix: u64,
    is_cut: Vec<u64>,
    node_marks: Vec<u64>,
    num_components: u64,
    packed: bool,
    preserve_edge_order: bool,
    skip_bridges: bool,
}

impl<'graph, 'edges> WideBCTreeBuilder<'graph, 'edges> {
    fn new(
        graph: &'graph WideCsrGraph<'edges>,
        packed: bool,
        store_block_nodes: bool,
        preserve_edge_order: bool,
        skip_bridges: bool,
    ) -> Self {
        let node_count = graph.num_nodes as usize;
        let edge_count = graph.num_edges() as usize;
        let blocks = Vec::new();
        let mut block_nodes_flat = store_block_nodes.then(|| IdVec::new(packed));
        let mut block_edges_flat = IdVec::new(packed);
        if let Some(nodes) = block_nodes_flat.as_mut() {
            nodes.try_reserve(
                node_count
                    .saturating_add(edge_count)
                    .min(edge_count.saturating_mul(2)),
            );
        }
        block_edges_flat.try_reserve(edge_count);
        Self {
            graph,
            disc: DenseU40::zeroed(node_count),
            time: 1,
            edge_stack: IdVec::with_capacity(packed, graph.non_loop_edge_count().min(1 << 20)),
            blocks,
            block_nodes_flat,
            pending_block_nodes: 0,
            identity_node_prefix: 0,
            block_edges_flat,
            identity_edge_prefix: 0,
            is_cut: vec![0; node_count.div_ceil(64)],
            node_marks: vec![0; node_count.div_ceil(64)],
            num_components: 0,
            packed,
            preserve_edge_order,
            skip_bridges,
        }
    }

    fn build(&mut self) {
        for root in 0..self.graph.num_nodes as usize {
            if self.disc.get(root) != 0 {
                continue;
            }
            self.num_components += 1;
            let visited_all_nodes = self.dfs_iterative(root);
            debug_assert!(self.edge_stack.is_empty());
            if visited_all_nodes {
                break;
            }
            if self.edge_stack.capacity() > 1 << 20 {
                self.edge_stack = IdVec::with_capacity(self.packed, 1 << 20);
            }
        }
        self.disc = DenseU40::Plain(Vec::new());
        self.node_marks = Vec::new();
        self.append_self_loop_blocks();
    }

    fn dfs_iterative(&mut self, root: usize) -> bool {
        self.visit(root);
        let range = self.graph.adjacency_range(root);
        let mut end = range.end;
        let mut stack = DfsStack::new(self.graph);
        let mut frame = DfsFrame {
            node: root,
            next: range.start,
            parent_edge: u64::MAX,
            low: self.disc.get(root),
        };
        let mut root_children = 0u64;

        loop {
            if frame.next < end {
                let u = frame.node;
                let parent_edge = frame.parent_edge;
                let (v, edge) = self.graph.adjacency_at(u, frame.next);
                frame.next += 1;
                let v = v as usize;

                if u == v {
                    continue;
                }
                let disc_v = self.disc.get(v);
                if disc_v == 0 {
                    self.edge_stack.push(edge);
                    self.visit(v);
                    if parent_edge == u64::MAX {
                        root_children += 1;
                    }
                    stack.push(DfsAncestor {
                        next: frame.next,
                        low: frame.low,
                    });
                    let range = self.graph.adjacency_range(v);
                    frame = DfsFrame {
                        node: v,
                        next: range.start,
                        parent_edge: edge,
                        low: self.disc.get(v),
                    };
                    end = range.end;
                } else if edge != parent_edge && disc_v < self.disc.get(u) {
                    frame.low = frame.low.min(disc_v);
                    self.edge_stack.push(edge);
                }
                continue;
            }

            let u = frame.node;
            if frame.parent_edge == u64::MAX {
                if root_children > 1 {
                    self.mark_cut(u);
                }
                break;
            }

            let child_edge = frame.parent_edge;
            let (edge_u, edge_v) = self.graph.edge_endpoints(child_edge);
            let parent = if edge_u as usize == u {
                edge_v as usize
            } else {
                debug_assert_eq!(edge_v as usize, u);
                edge_u as usize
            };
            let parent_frame = stack.pop();
            let parent_edge = if stack.is_empty() {
                u64::MAX
            } else {
                self.graph.edge_ids.get(stack.last_next() - 1)
            };
            let parent_is_root = parent_edge == u64::MAX;
            let low = frame.low;
            let separates_block = low >= self.disc.get(parent);
            frame = DfsFrame {
                node: parent,
                next: parent_frame.next,
                parent_edge,
                low: parent_frame.low.min(low),
            };
            end = usize::try_from(self.graph.offsets.get(parent + 1))
                .expect("CSR offset exceeds usize");
            if separates_block {
                let can_finish_with_one_block = parent_is_root
                    && root_children == 1
                    && self.num_components == 1
                    && self.blocks.is_empty()
                    && self.block_edges_flat.is_empty()
                    && self.edge_stack.first() == Some(child_edge)
                    && self.time.checked_sub(1) == Some(self.graph.num_nodes)
                    && !self.preserve_edge_order
                    && (!self.skip_bridges || self.edge_stack.len() > 1)
                    // skipped bridges may have seen vertices outside this block, so keep them out of its identity maps
                    && (!self.skip_bridges
                        || self.edge_stack.len() == self.graph.non_loop_edge_count())
                    && (frame.next..end).all(|index| {
                        let (neighbor, _) = self.graph.adjacency_at(parent, index);
                        self.disc.get(neighbor as usize) != 0
                    });
                if can_finish_with_one_block {
                    drop(stack);
                    self.disc = DenseU40::Plain(Vec::new());
                    if self.packed {
                        self.node_marks = Vec::new();
                        self.extract_complete_packed_block(child_edge);
                    } else {
                        self.extract_block(child_edge);
                    }
                    return true;
                }
                self.extract_block(child_edge);
                if !parent_is_root {
                    self.mark_cut(parent);
                }
            }
        }
        false
    }

    fn visit(&mut self, node: usize) {
        self.disc.set(node, self.time);
        self.time = self.time.checked_add(1).expect("DFS timestamp overflow");
    }

    #[inline(always)]
    fn push_finished_block(&mut self, node_start: u64, edge_start: u64) {
        let node_count = self.current_block_node_count(node_start);
        let block = self.blocks.len() as u64;
        self.blocks.push(WideBlock {
            node_start,
            node_count,
            edge_start,
            edge_count: self.total_block_edges() - edge_start,
        });
        self.finish_block_nodes(node_start, block);
    }

    fn extract_block(&mut self, tree_edge: u64) {
        if self.skip_bridges
            && !self.edge_stack.is_empty()
            && self.edge_stack.get(self.edge_stack.len() - 1) == tree_edge
        {
            self.edge_stack.pop();
            return;
        }
        let node_start = self.total_block_nodes();
        let edge_start = self.total_block_edges();
        debug_assert_eq!(self.pending_block_nodes, 0);

        if self.blocks.is_empty()
            && self.block_edges_flat.is_empty()
            && self.edge_stack.first() == Some(tree_edge)
        {
            std::mem::swap(&mut self.edge_stack, &mut self.block_edges_flat);
            self.block_edges_flat.reverse();
            let edge_end = self.block_edges_flat.len();
            for index in edge_start as usize..edge_end {
                let edge = self.block_edges_flat.get(index);
                let (u, v) = self.graph.edge_endpoints(edge);
                self.collect_block_node(u as usize);
                self.collect_block_node(v as usize);
            }
            self.push_finished_block(node_start, edge_start);
            return;
        }

        loop {
            let edge = self.edge_stack.pop().expect("missing DFS tree edge");
            self.block_edges_flat.push(edge);
            let (u, v) = self.graph.edge_endpoints(edge);
            self.collect_block_node(u as usize);
            self.collect_block_node(v as usize);
            if edge == tree_edge {
                break;
            }
        }

        self.push_finished_block(node_start, edge_start);
    }

    fn extract_complete_packed_block(&mut self, tree_edge: u64) {
        let edge_start = self.total_block_edges();
        debug_assert!(self.blocks.is_empty());
        debug_assert!(self.block_nodes_flat.as_ref().map_or(true, IdVec::is_empty));
        debug_assert_eq!(self.pending_block_nodes, 0);
        debug_assert_eq!(self.identity_node_prefix, 0);
        debug_assert_eq!(self.edge_stack.first(), Some(tree_edge));

        self.identity_node_prefix = self.graph.num_nodes;
        if self.graph.non_loop_edge_count() as u64 == self.graph.num_edges() {
            self.edge_stack = IdVec::new(self.packed);
            self.block_edges_flat = IdVec::new(self.packed);
            self.identity_edge_prefix = self.graph.num_edges();
            self.blocks.push(WideBlock {
                node_start: 0,
                node_count: self.graph.num_nodes,
                edge_start,
                edge_count: self.graph.num_edges(),
            });
            return;
        }

        std::mem::swap(&mut self.edge_stack, &mut self.block_edges_flat);
        self.block_edges_flat.reverse();
        self.blocks.push(WideBlock {
            node_start: 0,
            node_count: self.graph.num_nodes,
            edge_start,
            edge_count: self.total_block_edges() - edge_start,
        });
    }

    fn append_self_loop_blocks(&mut self) {
        for edge in 0..self.graph.num_edges() {
            let (u, v) = self.graph.edge_endpoints(edge);
            if u != v {
                continue;
            }
            let node_start = self.total_block_nodes();
            let edge_start = self.total_block_edges();
            if let Some(nodes) = self.block_nodes_flat.as_mut() {
                nodes.push(u);
            }
            self.block_edges_flat.push(edge);
            self.blocks.push(WideBlock {
                node_start,
                node_count: 1,
                edge_start,
                edge_count: 1,
            });
        }
    }

    #[inline]
    fn mark_cut(&mut self, node: usize) {
        self.is_cut[node / 64] |= 1u64 << (node % 64);
    }

    #[inline]
    fn collect_block_node(&mut self, node: usize) {
        let word = node / 64;
        let mask = 1u64 << (node % 64);
        if self.node_marks[word] & mask != 0 {
            return;
        }
        self.node_marks[word] |= mask;
        self.pending_block_nodes += 1;
        if let Some(nodes) = self.block_nodes_flat.as_mut() {
            nodes.push(node as u64);
        }
    }

    fn total_block_nodes(&self) -> u64 {
        self.blocks
            .last()
            .map_or(0, |block| block.node_start + block.node_count)
    }

    fn total_block_edges(&self) -> u64 {
        self.identity_edge_prefix + self.block_edges_flat.len() as u64
    }

    fn current_block_node_count(&self, node_start: u64) -> u64 {
        self.block_nodes_flat
            .as_ref()
            .map_or(self.pending_block_nodes, |nodes| {
                self.identity_node_prefix + nodes.len() as u64 - node_start
            })
    }

    fn finish_block_nodes(&mut self, node_start: u64, block: u64) {
        let stored_start = usize::try_from(node_start - self.identity_node_prefix)
            .expect("block node offset exceeds usize");
        let node_count = self.current_block_node_count(node_start) as usize;
        if self.block_nodes_flat.is_some() {
            for local_node in 0..node_count {
                let node = self
                    .block_nodes_flat
                    .as_ref()
                    .expect("missing BC-tree block nodes")
                    .get(stored_start + local_node) as usize;
                self.clear_block_node(node);
            }
        } else {
            let block_record = self.blocks[block as usize];
            let edge_end = block_record.edge_start + block_record.edge_count;
            // counts vertices. Blocks with 64 bit ids can have more than i32::MAX of them
            let mut local_node: usize = 0;
            for index in block_record.edge_start..edge_end {
                let edge = self.block_edge_at(index);
                let (source, target) = self.graph.edge_endpoints(edge);
                for node in [source as usize, target as usize] {
                    if self.clear_block_node(node) {
                        local_node += 1;
                    }
                }
            }
            assert_eq!(
                local_node, node_count,
                "BC-tree block node count changed"
            );
        }
        self.pending_block_nodes = 0;
    }

    #[inline]
    fn clear_block_node(&mut self, node: usize) -> bool {
        let word = node / 64;
        let mask = 1u64 << (node % 64);
        if self.node_marks[word] & mask == 0 {
            return false;
        }
        self.node_marks[word] &= !mask;
        true
    }

    #[inline]
    fn block_edge_at(&self, index: u64) -> u64 {
        if index < self.identity_edge_prefix {
            index
        } else {
            self.block_edges_flat
                .get((index - self.identity_edge_prefix) as usize)
        }
    }

    fn into_tree(self) -> WideBCTree {
        let mut cut_vertices = Vec::new();
        for (word_index, &word) in self.is_cut.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                cut_vertices.push((word_index * 64 + bit) as u64);
                word &= word - 1;
            }
        }

        WideBCTree {
            blocks: self.blocks,
            block_nodes_flat: self.block_nodes_flat,
            identity_node_prefix: self.identity_node_prefix,
            block_edges_flat: self.block_edges_flat,
            identity_edge_prefix: self.identity_edge_prefix,
            cut_vertices,
            is_cut: self.is_cut,
            num_nodes: self.graph.num_nodes,
            num_components: self.num_components,
        }
    }
}

#[cfg(test)]
mod tests {
    mod cyclic_identity_regression {
        include!("wide_cyclic_identity_regression.rs");
    }
    use super::*;

    fn edge_sets(tree: &WideBCTree) -> Vec<Vec<u64>> {
        let mut sets: Vec<Vec<u64>> = (0..tree.num_blocks())
            .map(|block| {
                let block = tree.block(block);
                let mut edges = (block.edge_start..block.edge_start + block.edge_count)
                    .map(|edge| tree.edge_at(edge as usize))
                    .collect::<Vec<_>>();
                edges.sort_unstable();
                edges
            })
            .collect();
        sets.sort_unstable();
        sets
    }

    fn random_u64(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    fn component_count_without_node(
        node_count: usize,
        src: &[u64],
        dst: &[u64],
        removed: Option<usize>,
    ) -> usize {
        let mut seen = vec![false; node_count];
        let mut components = 0;
        for start in 0..node_count {
            if seen[start] || removed == Some(start) {
                continue;
            }
            components += 1;
            seen[start] = true;
            let mut stack = vec![start];
            while let Some(node) = stack.pop() {
                for (&u, &v) in src.iter().zip(dst) {
                    let u = u as usize;
                    let v = v as usize;
                    let next = if u == node {
                        v
                    } else if v == node {
                        u
                    } else {
                        continue;
                    };
                    if removed == Some(next) || seen[next] {
                        continue;
                    }
                    seen[next] = true;
                    stack.push(next);
                }
            }
        }
        components
    }

    #[test]
    fn triangle_is_one_block() {
        let tree = WideBCTree::from_edge_arrays(3, &[0, 1, 2], &[1, 2, 0]).unwrap();
        assert_eq!(tree.num_components, 1);
        assert_eq!(tree.num_blocks(), 1);
        assert!(tree.is_biconnected());
        assert_eq!(tree.block_nodes(0).len(), 3);
        assert_eq!(tree.block_edges(0), &[2, 1, 0]);
        assert_eq!(edge_sets(&tree), vec![vec![0, 1, 2]]);
    }

    #[test]
    fn u32_endpoints_preserve_packed_block_order() {
        let mut state = 0x0e32_1d40_5eed_u64;
        for fixture in 0..128 {
            let node_count = 1 + (random_u64(&mut state) % 12);
            let edge_count = if fixture == 0 { 0 } else { random_u64(&mut state) % 48 };
            let src: Vec<u32> = (0..edge_count)
                .map(|_| (random_u64(&mut state) % node_count) as u32).collect();
            let dst: Vec<u32> = (0..edge_count)
                .map(|_| (random_u64(&mut state) % node_count) as u32).collect();
            let high = vec![0u8; src.len()];
            for (compact, ordered, cyclic) in [
                (false, false, false), (false, true, false),
                (true, false, false), (true, false, true),
            ] {
                let narrow = WideBCTree::from_u32_edge_arrays(
                    node_count, &src, &dst, 4, compact, ordered, cyclic,
                ).unwrap();
                let packed = if cyclic {
                    WideBCTree::from_packed_edge_arrays_cyclic_compact(
                        node_count, &src, &high, &dst, &high, 4)
                } else if ordered {
                    WideBCTree::from_packed_edge_arrays_ordered(
                        node_count, &src, &high, &dst, &high, 4)
                } else if compact {
                    WideBCTree::from_packed_edge_arrays_compact(
                        node_count, &src, &high, &dst, &high, 4)
                } else {
                    WideBCTree::from_packed_edge_arrays(
                        node_count, &src, &high, &dst, &high, 4)
                }.unwrap();
                assert_eq!(narrow.blocks, packed.blocks);
                assert_eq!(narrow.num_components, packed.num_components);
                assert_eq!(narrow.cut_vertices(), packed.cut_vertices());
                assert_eq!(narrow.identity_node_prefix(), packed.identity_node_prefix());
                assert_eq!(narrow.identity_edge_prefix(), packed.identity_edge_prefix());
                assert_eq!(narrow.edges_flat_u40(), packed.edges_flat_u40());
                assert_eq!(narrow.nodes_flat_u40(), packed.nodes_flat_u40());
                for index in 0..narrow.total_block_edges() as usize {
                    assert_eq!(narrow.edge_at(index), packed.edge_at(index));
                }
                if !compact {
                    for index in 0..narrow.total_block_nodes() as usize {
                        assert_eq!(narrow.node_at(index), packed.node_at(index));
                    }
                }
            }
        }
        let values = [u32::MAX, 7];
        assert_eq!(EdgeColumn::U32(&values).get(0), u32::MAX as u64);
        assert_eq!(EdgeColumn::U32(&values).get(1), 7);
        assert_eq!(WideCsrGraph::from_u32_edge_arrays(2, &[0], &[], 1).unwrap_err(),
            WideBCTreeError::EdgeArrayLengthMismatch);
        assert_eq!(WideCsrGraph::from_u32_edge_arrays(2, &[u32::MAX], &[0], 1).unwrap_err(),
            WideBCTreeError::EndpointOutOfRange { edge: 0, node: u32::MAX as u64 });
    }

    #[test]
    fn packed_biconnected_block_keeps_implicit_nodes() {
        let src = [0u64, 1, 2, 1];
        let dst = [1u64, 2, 0, 1];
        let src_low = src.iter().map(|node| *node as u32).collect::<Vec<_>>();
        let dst_low = dst.iter().map(|node| *node as u32).collect::<Vec<_>>();
        let high = vec![0u8; src.len()];
        let tree =
            WideBCTree::from_packed_edge_arrays(3, &src_low, &high, &dst_low, &high, 1).unwrap();

        assert_eq!(tree.identity_node_prefix(), 3);
        assert_eq!(tree.total_block_nodes(), 4);
        assert_eq!(tree.block_node_offset(0), 0);
        assert_eq!(tree.block_node_offset(1), 3);
        assert_eq!(tree.block_node_offset(2), 4);
        assert_eq!(
            (0..4).map(|node| tree.node_at(node)).collect::<Vec<_>>(),
            [0, 1, 2, 1]
        );
        let (low, high) = tree.nodes_flat_u40().unwrap();
        assert_eq!(low, [1]);
        assert_eq!(high, [0]);
    }

    #[test]
    fn packed_complete_block_keeps_implicit_edges() {
        let src = [0u64, 1, 2];
        let dst = [1u64, 2, 0];
        let src_low = src.iter().map(|node| *node as u32).collect::<Vec<_>>();
        let dst_low = dst.iter().map(|node| *node as u32).collect::<Vec<_>>();
        let high = vec![0u8; src.len()];
        let tree =
            WideBCTree::from_packed_edge_arrays(3, &src_low, &high, &dst_low, &high, 1).unwrap();

        assert_eq!(tree.identity_node_prefix(), 3);
        assert_eq!(tree.identity_edge_prefix(), 3);
        assert_eq!(tree.total_block_edges(), 3);
        assert_eq!(tree.block_edge_offset(0), 0);
        assert_eq!(tree.block_edge_offset(1), 3);
        assert_eq!(
            (0..3).map(|edge| tree.edge_at(edge)).collect::<Vec<_>>(),
            [0, 1, 2]
        );
        let (low, high) = tree.edges_flat_u40().unwrap();
        assert!(low.is_empty());
        assert!(high.is_empty());
    }

    #[test]
    fn packed_complete_block_with_loop_keeps_explicit_edges() {
        let src = [0u64, 0, 1, 2];
        let dst = [1u64, 0, 2, 0];
        let src_low = src.iter().map(|node| *node as u32).collect::<Vec<_>>();
        let dst_low = dst.iter().map(|node| *node as u32).collect::<Vec<_>>();
        let high = vec![0u8; src.len()];
        let tree =
            WideBCTree::from_packed_edge_arrays(3, &src_low, &high, &dst_low, &high, 1).unwrap();

        assert_eq!(tree.identity_edge_prefix(), 0);
        let mut edges = (0..tree.total_block_edges() as usize)
            .map(|edge| tree.edge_at(edge))
            .collect::<Vec<_>>();
        edges.sort_unstable();
        assert_eq!(edges, [0, 1, 2, 3]);
    }

    #[test]
    fn compact_blocks_keep_offsets() {
        let src = [0u64, 1, 2, 2, 3, 4];
        let dst = [1u64, 2, 0, 3, 4, 2];
        let src_low = src.iter().map(|node| *node as u32).collect::<Vec<_>>();
        let dst_low = dst.iter().map(|node| *node as u32).collect::<Vec<_>>();
        let high = vec![0u8; src.len()];
        let full =
            WideBCTree::from_packed_edge_arrays(5, &src_low, &high, &dst_low, &high, 1).unwrap();
        let compact =
            WideBCTree::from_packed_edge_arrays_compact(5, &src_low, &high, &dst_low, &high, 1)
                .unwrap();

        assert_eq!(compact.blocks, full.blocks);
        assert_eq!(compact.cut_vertices(), &[2]);
        assert!(compact.block_nodes_flat.is_none());
        assert_eq!(compact.total_block_nodes(), full.total_block_nodes());
        assert_eq!(edge_sets(&compact), edge_sets(&full));
    }

    #[test]
    fn biconnected_graph_with_a_loop_keeps_both_blocks() {
        let tree = WideBCTree::from_edge_arrays(3, &[0, 1, 2, 1], &[1, 2, 0, 1]).unwrap();
        assert_eq!(tree.num_components, 1);
        assert_eq!(tree.num_blocks(), 2);
        assert_eq!(tree.block_edges(0), &[2, 1, 0]);
        assert_eq!(tree.block_edges(1), &[3]);
        assert!(tree.cut_vertices().is_empty());
    }

    #[test]
    fn root_with_multiple_children_keeps_separate_blocks() {
        let tree = WideBCTree::from_edge_arrays(3, &[0, 0], &[1, 2]).unwrap();
        assert_eq!(tree.num_components, 1);
        assert_eq!(edge_sets(&tree), vec![vec![0], vec![1]]);
        assert_eq!(tree.cut_vertices(), &[0]);
    }

    #[test]
    fn packed_edge_columns_match_plain_columns() {
        let src = [0u64, 1, 2];
        let dst = [1u64, 2, 0];
        let src_low = src.iter().map(|value| *value as u32).collect::<Vec<_>>();
        let dst_low = dst.iter().map(|value| *value as u32).collect::<Vec<_>>();
        let src_high = vec![0u8; src.len()];
        let dst_high = vec![0u8; dst.len()];
        let plain = WideBCTree::from_edge_arrays(3, &src, &dst).unwrap();
        let packed =
            WideBCTree::from_packed_edge_arrays(3, &src_low, &src_high, &dst_low, &dst_high, 1)
                .unwrap();
        assert_eq!(edge_sets(&packed), edge_sets(&plain));
        assert_eq!(packed.cut_vertices(), plain.cut_vertices());
    }

    #[test]
    fn disconnected_graph_counts_isolates() {
        let tree =
            WideBCTree::from_edge_arrays(8, &[0, 1, 2, 3, 4, 5], &[1, 2, 0, 4, 5, 3]).unwrap();
        assert_eq!(tree.num_components, 4);
        assert_eq!(tree.num_blocks(), 2);
        assert!(!tree.is_biconnected());
        assert!(tree.cut_vertices().is_empty());
    }

    #[test]
    fn parallel_edges_form_one_block() {
        let tree = WideBCTree::from_edge_arrays(3, &[0, 0, 1, 1], &[1, 1, 2, 2]).unwrap();
        assert_eq!(tree.num_components, 1);
        assert_eq!(tree.num_blocks(), 2);
        assert_eq!(edge_sets(&tree), vec![vec![0, 1], vec![2, 3]]);
        assert_eq!(tree.cut_vertices(), &[1]);
        assert!(tree.is_cut_vertex(1));
    }

    #[test]
    fn loops_are_single_edge_blocks_without_changing_cuts() {
        let tree = WideBCTree::from_edge_arrays(3, &[0, 0, 1, 1, 2], &[0, 1, 2, 1, 2]).unwrap();
        assert_eq!(tree.num_components, 1);
        assert_eq!(tree.num_blocks(), 5);
        assert_eq!(
            edge_sets(&tree),
            vec![vec![0], vec![1], vec![2], vec![3], vec![4]]
        );
        assert_eq!(tree.cut_vertices(), &[1]);

        for block in 0..tree.num_blocks() {
            let edges = tree.block_edges(block);
            if edges[0] == 0 || edges[0] == 3 || edges[0] == 4 {
                assert_eq!(tree.block_nodes(block).len(), 1);
            }
        }
    }

    #[test]
    fn cyclic_tree_skips_bridges() {
        let tree = WideBCTree::from_edge_arrays_cyclic(4, &[0, 1, 2], &[1, 2, 3]).unwrap();
        assert_eq!(tree.num_components, 1);
        assert_eq!(tree.num_blocks(), 0);
        assert_eq!(tree.cut_vertices(), &[1, 2]);
    }

    #[test]
    fn cyclic_blocks_keep_loops_parallel_edges_and_cuts() {
        let src = [0, 0, 1, 2, 2, 4];
        let dst = [1, 1, 2, 0, 3, 4];
        let tree = WideBCTree::from_edge_arrays_cyclic(5, &src, &dst).unwrap();
        assert_eq!(edge_sets(&tree), vec![vec![0, 1, 2, 3], vec![5]]);
        assert_eq!(tree.cut_vertices(), &[2]);
    }

    #[test]
    fn packed_compact_cyclic_matches_plain_cyclic() {
        let src = [0u64, 0, 1, 2, 2, 3, 4, 4];
        let dst = [1u64, 1, 2, 0, 3, 4, 2, 4];
        let low_src = src.iter().map(|&node| node as u32).collect::<Vec<_>>();
        let low_dst = dst.iter().map(|&node| node as u32).collect::<Vec<_>>();
        let high = vec![0u8; src.len()];
        let plain = WideBCTree::from_edge_arrays_cyclic(6, &src, &dst).unwrap();
        let packed = WideBCTree::from_packed_edge_arrays_cyclic_compact(
            6, &low_src, &high, &low_dst, &high, 1,
        )
        .unwrap();
        assert_eq!(edge_sets(&packed), edge_sets(&plain));
        assert_eq!(packed.cut_vertices(), plain.cut_vertices());
        assert_eq!(packed.num_components, plain.num_components);
    }

    #[test]
    fn cyclic_decomposition_matches_filtered_full_decomposition() {
        let mut state = 37u64;
        for case_index in 0..256 {
            let node_count = 1 + (random_u64(&mut state) % 8) as usize;
            let edge_count = (random_u64(&mut state) % 24) as usize;
            let mut src = Vec::with_capacity(edge_count);
            let mut dst = Vec::with_capacity(edge_count);
            for _ in 0..edge_count {
                src.push(random_u64(&mut state) % node_count as u64);
                dst.push(random_u64(&mut state) % node_count as u64);
            }
            let full = WideBCTree::from_edge_arrays(node_count as u64, &src, &dst).unwrap();
            let cyclic =
                WideBCTree::from_edge_arrays_cyclic(node_count as u64, &src, &dst).unwrap();
            let expected = edge_sets(&full)
                .into_iter()
                .filter(|edges| edges.len() > 1 || src[edges[0] as usize] == dst[edges[0] as usize])
                .collect::<Vec<_>>();
            assert_eq!(edge_sets(&cyclic), expected, "blocks in case {case_index}");
            assert_eq!(
                cyclic.cut_vertices(),
                full.cut_vertices(),
                "cuts in case {case_index}"
            );
            assert_eq!(
                cyclic.num_components, full.num_components,
                "components in case {case_index}"
            );
        }
    }

    #[test]
    fn deep_path_uses_an_explicit_stack() {
        let nodes = 20_000usize;
        let src: Vec<u64> = (0..nodes - 1).map(|node| node as u64).collect();
        let dst: Vec<u64> = (1..nodes).map(|node| node as u64).collect();
        let tree = WideBCTree::from_edge_arrays(nodes as u64, &src, &dst).unwrap();
        assert_eq!(tree.num_blocks(), nodes - 1);
        assert_eq!(tree.num_cut_vertices(), nodes - 2);
        assert_eq!(tree.num_components, 1);
    }

    #[test]
    fn invalid_edge_endpoint_is_rejected() {
        let src = [0, 1, 0, 2];
        let dst = [1, 0, 1, 0];
        let expected = WideBCTreeError::EndpointOutOfRange { edge: 3, node: 2 };
        assert_eq!(
            WideCsrGraph::from_edge_arrays_with_workers(2, &src, &dst, 1).unwrap_err(),
            expected
        );
        assert_eq!(
            WideCsrGraph::from_edge_arrays_with_workers(2, &src, &dst, 2).unwrap_err(),
            expected
        );
    }

    #[test]
    fn small_csr_keeps_the_sequential_path() {
        assert_eq!(csr_worker_count(PARALLEL_CSR_MIN_EDGES - 1, 32), 1);
        assert_eq!(csr_worker_count(PARALLEL_CSR_MIN_EDGES, 1), 1);
        assert_eq!(csr_worker_count(PARALLEL_CSR_MIN_EDGES, 32), 2);
    }

    #[test]
    fn serial_csr_reused_offsets_preserve_every_incidence_in_order() {
        let mut state = 743u64;
        for case_index in 0..512 {
            let node_count = case_index % 31;
            let edge_count = if node_count == 0 {
                0
            } else {
                (random_u64(&mut state) % 97) as usize
            };
            let mut src = Vec::with_capacity(edge_count);
            let mut dst = Vec::with_capacity(edge_count);
            let mut rows = vec![Vec::new(); node_count];
            for edge in 0..edge_count {
                let u = random_u64(&mut state) as usize % node_count;
                let v = random_u64(&mut state) as usize % node_count;
                src.push(u as u64);
                dst.push(v as u64);
                if u != v {
                    rows[u].push(edge as u64);
                    rows[v].push(edge as u64);
                }
            }
            for packed in [false, true] {
                let graph = WideCsrGraph::from_edge_arrays_serial_with_packing(
                    node_count as u64,
                    node_count,
                    EdgeColumn::Plain(&src),
                    EdgeColumn::Plain(&dst),
                    packed,
                )
                .unwrap();
                let mut expected_offsets = vec![0];
                let mut expected_edges = Vec::new();
                for (node, row) in rows.iter().enumerate() {
                    let range = graph.adjacency_range(node);
                    let actual = range
                        .map(|index| graph.edge_ids.get(index))
                        .collect::<Vec<_>>();
                    assert_eq!(&actual, row, "row {node} in case {case_index}");
                    expected_edges.extend_from_slice(row);
                    expected_offsets.push(expected_edges.len() as u64);
                }
                assert_eq!(graph.offsets.get(node_count), expected_edges.len() as u64);
                if packed {
                    assert!(matches!(graph.edge_ids, CsrColumn::Atomic32(_)));
                } else {
                    assert!(matches!(graph.edge_ids, CsrColumn::Plain(_)));
                }
                let reference = WideCsrGraph {
                    num_nodes: node_count as u64,
                    offsets: DenseU40::from_offsets(expected_offsets),
                    edge_ids: CsrColumn::Plain(expected_edges),
                    src: EdgeColumn::Plain(&src),
                    dst: EdgeColumn::Plain(&dst),
                };
                let tree = WideBCTree::build(&graph);
                let expected = WideBCTree::build(&reference);
                assert_eq!(tree.blocks, expected.blocks);
                assert_eq!(tree.nodes_flat(), expected.nodes_flat());
                assert_eq!(tree.edges_flat(), expected.edges_flat());
                assert_eq!(tree.cut_vertices(), expected.cut_vertices());
                assert_eq!(tree.num_components, expected.num_components);
            }
        }
    }

    #[test]
    fn serial_csr_packing_preserves_id_boundaries() {
        for maximum_edge in [0, u32::MAX as u64, 1u64 << 32, CSR_PACKED_MAX, 1u64 << 33] {
            let Ok(edge_count) = usize::try_from(maximum_edge + 1) else {
                continue;
            };
            let mut column = CsrColumn::zeroed_serial(66, edge_count);
            match &column {
                CsrColumn::Atomic32(_) => assert!(maximum_edge <= u32::MAX as u64),
                CsrColumn::AtomicPacked { high, .. } => {
                    assert!(maximum_edge > u32::MAX as u64 && maximum_edge <= CSR_PACKED_MAX);
                    assert_eq!(high.len(), 2);
                }
                CsrColumn::Plain(_) => assert!(maximum_edge > CSR_PACKED_MAX),
            }
            for index in [0, 63, 64, 65] {
                column.write_serial(index, maximum_edge);
                assert_eq!(column.get(index), maximum_edge);
            }
            assert_eq!(column.get(1), 0);
            assert_eq!(column.get(62), 0);
        }
    }

    #[test]
    fn discovery_ranks_fit_u32_including_the_largest_rank() {
        let mut ranks = DenseU40::zeroed(3);
        assert!(matches!(ranks, DenseU40::U32(_)));
        assert_eq!(ranks.get(0), 0);
        ranks.set(0, 1);
        ranks.set(2, u32::MAX as u64);
        assert_eq!(ranks.get(0), 1);
        assert_eq!(ranks.get(1), 0);
        assert_eq!(ranks.get(2), u32::MAX as u64);
    }

    #[test]
    fn packed_csr_edge_ids_keep_the_high_bit() {
        let cursors = [AtomicU64::new(0)];
        let low: Vec<AtomicU32> = (0..2).map(|_| AtomicU32::new(0)).collect();
        let high: Vec<AtomicU64> = (0..1).map(|_| AtomicU64::new(0)).collect();
        write_atomic_adjacency_packed(&cursors, &low, &high, 0, (1u64 << 32) + 7);
        write_atomic_adjacency_packed(&cursors, &low, &high, 0, 11);
        let column = CsrColumn::AtomicPacked { low, high };
        assert_eq!(column.get(0), (1u64 << 32) + 7);
        assert_eq!(column.get(1), 11);
    }

    #[test]
    fn ordered_csr_sorts_parallel_adjacency() {
        let offsets = DenseU40::from_offsets(vec![0, 3, 5]);
        let mut column =
            CsrColumn::Atomic32([4, 1, 3, 2, 0].into_iter().map(AtomicU32::new).collect());
        column.sort_adjacency(&offsets, 2, 2);
        assert_eq!(
            (0..column.len())
                .map(|index| column.get(index))
                .collect::<Vec<_>>(),
            [1, 3, 4, 0, 2]
        );
    }

    #[test]
    fn ordered_packed_blocks_keep_explicit_edges() {
        let src = [0u64, 1, 2];
        let dst = [1u64, 2, 0];
        let src_low = src.iter().map(|node| *node as u32).collect::<Vec<_>>();
        let dst_low = dst.iter().map(|node| *node as u32).collect::<Vec<_>>();
        let high = vec![0u8; src.len()];
        let tree =
            WideBCTree::from_packed_edge_arrays_ordered(3, &src_low, &high, &dst_low, &high, 1)
                .unwrap();
        assert_eq!(tree.identity_edge_prefix(), 0);
        assert_eq!(tree.total_block_edges(), 3);
    }

    #[test]
    fn packed_dfs_stack_keeps_wide_values() {
        let mut stack = DfsStack::PackedU40 {
            next: PackedU40::default(),
            low: PackedU40::default(),
        };
        stack.push(DfsAncestor {
            next: (1usize << 32) + 5,
            low: (1u64 << 32) + 7,
        });
        let frame = stack.pop();
        assert_eq!(frame.next, (1usize << 32) + 5);
        assert_eq!(frame.low, (1u64 << 32) + 7);
    }

    #[test]
    fn packed_u32_tails_keep_values_after_pop() {
        let mut u33 = PackedU32Tail::<1>::default();
        let mut u34 = PackedU32Tail::<2>::default();
        let values33: Vec<u64> = (0..130)
            .map(|index| ((index & 1) as u64) << 32 | index as u64)
            .collect();
        let values34: Vec<u64> = (0..130)
            .map(|index| ((index & 3) as u64) << 32 | index as u64)
            .collect();
        for (index, &value) in values33.iter().enumerate() {
            u33.push(value);
            if (index + 1) % PackedU32Tail::<1>::VALUES_PER_WORD == 0 {
                assert_eq!(u33.last(), value);
            }
        }
        for (index, &value) in values34.iter().enumerate() {
            u34.push(value);
            if (index + 1) % PackedU32Tail::<2>::VALUES_PER_WORD == 0 {
                assert_eq!(u34.last(), value);
            }
        }
        for (index, &value) in values33.iter().enumerate() {
            assert_eq!(u33.get(index), value);
        }
        for (index, &value) in values34.iter().enumerate() {
            assert_eq!(u34.get(index), value);
        }
        for &value in values33.iter().rev() {
            assert_eq!(u33.pop(), value);
        }
        for &value in values34.iter().rev() {
            assert_eq!(u34.pop(), value);
        }
        u33.push((1u64 << 32) + 7);
        u34.push((2u64 << 32) + 9);
        assert_eq!(u33.pop(), (1u64 << 32) + 7);
        assert_eq!(u34.pop(), (2u64 << 32) + 9);
    }

    #[test]
    fn dfs_stack_uses_narrow_columns_only_for_large_graphs() {
        assert!(!uses_narrow_dfs(U33_MAX, 3, 1));
        assert!(!uses_narrow_dfs(U33_MAX, 1 << 20, 1));
        assert!(uses_narrow_dfs(U33_MAX, 1usize << 32, 1));
        assert!(uses_narrow_dfs(U34_MAX, 1usize << 32, 2));
    }

    #[test]
    fn parallel_csr_matches_the_serial_decomposition() {
        let node_count = 4_096usize;
        let edge_count = 200_000usize;
        let mut state = 101u64;
        let mut src = Vec::with_capacity(edge_count);
        let mut dst = Vec::with_capacity(edge_count);
        for edge in 0..edge_count {
            let u = random_u64(&mut state) % node_count as u64;
            let v = if edge % 19 == 0 {
                u
            } else {
                random_u64(&mut state) % node_count as u64
            };
            src.push(u);
            dst.push(v);
        }

        let serial =
            WideCsrGraph::from_edge_arrays_with_workers(node_count as u64, &src, &dst, 1).unwrap();
        let expected_tree = WideBCTree::build(&serial);
        let expected_edges = edge_sets(&expected_tree);

        for workers in [2, 4, 8] {
            for _ in 0..3 {
                let parallel = WideCsrGraph::from_edge_arrays_with_workers(
                    node_count as u64,
                    &src,
                    &dst,
                    workers,
                )
                .unwrap();

                let tree = WideBCTree::build(&parallel);
                assert_eq!(tree.num_components, expected_tree.num_components);
                assert_eq!(tree.cut_vertices(), expected_tree.cut_vertices());
                assert_eq!(
                    edge_sets(&tree),
                    expected_edges,
                    "blocks with {workers} workers"
                );
            }
        }
    }

    #[test]
    fn matches_the_u32_bc_tree_on_small_multigraphs() {
        let mut state = 7u64;
        for case_index in 0..128 {
            let node_count = 2 + (random_u64(&mut state) % 6) as usize;
            let edge_count = 1 + (random_u64(&mut state) % 16) as usize;
            let mut src = Vec::with_capacity(edge_count);
            let mut dst = Vec::with_capacity(edge_count);
            let mut graph = crate::Graph::with_capacity(node_count, edge_count);
            graph.add_nodes_fast(node_count);

            for _ in 0..edge_count {
                let u = (random_u64(&mut state) % node_count as u64) as u32;
                let mut v = (random_u64(&mut state) % node_count as u64) as u32;
                if u == v {
                    v = (v + 1) % node_count as u32;
                }
                src.push(u as u64);
                dst.push(v as u64);
                graph.add_edge(crate::NodeId(u), crate::NodeId(v));
            }

            let wide = WideBCTree::from_edge_arrays(node_count as u64, &src, &dst).unwrap();
            let narrow = crate::BCTree::build(&graph);
            let mut narrow_edges: Vec<Vec<u64>> = (0..narrow.num_blocks())
                .map(|block| {
                    let mut edges: Vec<u64> = narrow
                        .block_edges(block)
                        .iter()
                        .map(|edge| edge.0 as u64)
                        .collect();
                    edges.sort_unstable();
                    edges
                })
                .collect();
            narrow_edges.sort_unstable();
            let narrow_cuts: Vec<u64> = narrow
                .cut_vertices()
                .iter()
                .map(|node| node.0 as u64)
                .collect();

            assert_eq!(
                edge_sets(&wide),
                narrow_edges,
                "edge blocks in case {case_index}"
            );
            assert_eq!(
                wide.cut_vertices(),
                narrow_cuts,
                "cut vertices in case {case_index}"
            );
        }
    }

    #[test]
    fn loops_keep_the_edge_partition_and_cut_vertices() {
        let mut state = 19u64;
        for case_index in 0..128 {
            let node_count = 1 + (random_u64(&mut state) % 7) as usize;
            let edge_count = (random_u64(&mut state) % 18) as usize;
            let mut src = Vec::with_capacity(edge_count);
            let mut dst = Vec::with_capacity(edge_count);
            for _ in 0..edge_count {
                src.push(random_u64(&mut state) % node_count as u64);
                dst.push(random_u64(&mut state) % node_count as u64);
            }

            let tree = WideBCTree::from_edge_arrays(node_count as u64, &src, &dst).unwrap();
            let mut edge_uses = vec![0u8; edge_count];
            for block in 0..tree.num_blocks() {
                for &edge in tree.block_edges(block) {
                    edge_uses[edge as usize] += 1;
                }
            }
            assert!(
                edge_uses.iter().all(|&uses| uses == 1),
                "edge partition in case {case_index}"
            );

            let initial_components = component_count_without_node(node_count, &src, &dst, None);
            let expected_cuts: Vec<u64> = (0..node_count)
                .filter(|&node| {
                    component_count_without_node(node_count, &src, &dst, Some(node))
                        > initial_components
                })
                .map(|node| node as u64)
                .collect();
            assert_eq!(
                tree.cut_vertices(),
                expected_cuts,
                "cut vertices in case {case_index}"
            );
        }
    }
}
