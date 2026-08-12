use crate::NodeId;

pub type PairKey = u64;

#[inline(always)]
pub fn make_pair_key(a: NodeId, b: NodeId) -> PairKey {
    let (lo, hi) = if a.0 <= b.0 { (a.0, b.0) } else { (b.0, a.0) };
    ((lo as u64) << 32) | (hi as u64)
}

#[inline(always)]
pub fn pair_first(k: PairKey) -> NodeId {
    NodeId((k >> 32) as u32)
}

#[inline(always)]
pub fn pair_second(k: PairKey) -> NodeId {
    NodeId((k & 0xFFFF_FFFF) as u32)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Bucket {
    pub head: u32,
    pub count: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Slot {
    pub key: u64,
    pub value: u32,
}

const INVALID_REF: u32 = u32::MAX;
const LEAF_FLAG: u32 = 0x8000_0000;
const REF_PAYLOAD: u32 = 0x7FFF_FFFF;

#[derive(Clone, Copy, Debug)]
struct Branch {
    // bits are counted from the top, so they grow along each path, and a lookup takes at most 64 steps
    bit: u8,
    child: [u32; 2],
}

impl Default for Branch {
    fn default() -> Self {
        Self {
            bit: 0,
            child: [INVALID_REF; 2],
        }
    }
}

pub struct FlatPairMap {
    // Flat list, used once by reduction32 to start the parallel pair worklist. Lookups use the tree
    pub slots: Vec<Slot>,
    pub buckets: Vec<Bucket>,
    pub free_buckets: Vec<u32>,
    pub live: usize,

    root: u32,
    branches: Vec<Branch>,
    free_branches: Vec<u32>,
    free_slots: Vec<u32>,
}

impl Default for FlatPairMap {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            buckets: Vec::new(),
            free_buckets: Vec::new(),
            live: 0,
            root: INVALID_REF,
            branches: Vec::new(),
            free_branches: Vec::new(),
            free_slots: Vec::new(),
        }
    }
}

impl FlatPairMap {
    pub const TOMBSTONE: u32 = u32::MAX - 1;
    pub const INDIRECT_FLAG: u32 = 0x8000_0000;
    pub const PAYLOAD_MASK: u32 = 0x7FFF_FFFF;

    #[inline(always)]
    pub fn is_indirect(v: u32) -> bool {
        v != Self::TOMBSTONE && (v & Self::INDIRECT_FLAG) != 0
    }

    #[inline(always)]
    pub fn is_single(v: u32) -> bool {
        v != Self::TOMBSTONE && (v & Self::INDIRECT_FLAG) == 0
    }

    #[inline(always)]
    pub fn single_edge(v: u32) -> u32 {
        v
    }

    #[inline(always)]
    pub fn bucket_index(v: u32) -> u32 {
        v & Self::PAYLOAD_MASK
    }

    #[inline(always)]
    pub fn pack_indirect(bid: u32) -> u32 {
        bid | Self::INDIRECT_FLAG
    }

    pub fn init(&mut self, expected_max_pairs: usize) {
        self.slots.clear();
        self.slots.reserve(expected_max_pairs);
        self.buckets.clear();
        self.free_buckets.clear();
        self.live = 0;
        self.root = INVALID_REF;
        self.branches.clear();
        self.branches.reserve(expected_max_pairs.saturating_sub(1));
        self.free_branches.clear();
        self.free_slots.clear();
    }

    #[inline(always)]
    fn is_leaf(reference: u32) -> bool {
        (reference & LEAF_FLAG) != 0
    }

    #[inline(always)]
    fn leaf_ref(slot: u32) -> u32 {
        debug_assert!(slot < REF_PAYLOAD);
        LEAF_FLAG | slot
    }

    #[inline(always)]
    fn leaf_slot(reference: u32) -> usize {
        (reference & REF_PAYLOAD) as usize
    }

    #[inline(always)]
    fn direction(key: PairKey, bit: u8) -> usize {
        ((key >> (63 - bit)) & 1) as usize
    }

    fn find_slot(&self, key: PairKey) -> Option<usize> {
        let mut current = self.root;
        if current == INVALID_REF {
            return None;
        }
        while !Self::is_leaf(current) {
            let branch = self.branches[current as usize];
            current = branch.child[Self::direction(key, branch.bit)];
        }
        let slot = Self::leaf_slot(current);
        (self.slots[slot].key == key).then_some(slot)
    }

    fn alloc_slot(&mut self, key: PairKey, value: u32) -> u32 {
        if let Some(slot) = self.free_slots.pop() {
            self.slots[slot as usize] = Slot { key, value };
            return slot;
        }
        let slot = self.slots.len();
        assert!(slot < REF_PAYLOAD as usize, "too many pair-map entries");
        self.slots.push(Slot { key, value });
        slot as u32
    }

    fn alloc_branch(&mut self, branch: Branch) -> u32 {
        if let Some(index) = self.free_branches.pop() {
            self.branches[index as usize] = branch;
            return index;
        }
        let index = self.branches.len();
        assert!(index < LEAF_FLAG as usize, "too many pair-map branches");
        self.branches.push(branch);
        index as u32
    }

    fn insert_new(&mut self, key: PairKey, value: u32) {
        let slot = self.alloc_slot(key, value);
        let new_leaf = Self::leaf_ref(slot);
        if self.root == INVALID_REF {
            self.root = new_leaf;
            self.live = 1;
            return;
        }

        let mut existing = self.root;
        while !Self::is_leaf(existing) {
            let branch = self.branches[existing as usize];
            existing = branch.child[Self::direction(key, branch.bit)];
        }
        let existing_key = self.slots[Self::leaf_slot(existing)].key;
        debug_assert_ne!(existing_key, key);
        let critical_bit = (existing_key ^ key).leading_zeros() as u8;

        let mut parent = INVALID_REF;
        let mut parent_direction = 0usize;
        let mut current = self.root;
        while !Self::is_leaf(current) {
            let branch = self.branches[current as usize];
            if branch.bit >= critical_bit {
                break;
            }
            parent = current;
            parent_direction = Self::direction(key, branch.bit);
            current = branch.child[parent_direction];
        }

        let new_direction = Self::direction(key, critical_bit);
        let mut children = [INVALID_REF; 2];
        children[new_direction] = new_leaf;
        children[1 - new_direction] = current;
        let new_branch = self.alloc_branch(Branch {
            bit: critical_bit,
            child: children,
        });
        if parent == INVALID_REF {
            self.root = new_branch;
        } else {
            self.branches[parent as usize].child[parent_direction] = new_branch;
        }
        self.live += 1;
    }

    fn detach(&mut self, key: PairKey) -> Option<usize> {
        let mut current = self.root;
        if current == INVALID_REF {
            return None;
        }

        let mut parent = INVALID_REF;
        let mut parent_direction = 0usize;
        let mut grandparent = INVALID_REF;
        let mut grandparent_direction = 0usize;
        while !Self::is_leaf(current) {
            grandparent = parent;
            grandparent_direction = parent_direction;
            parent = current;
            let branch = self.branches[current as usize];
            parent_direction = Self::direction(key, branch.bit);
            current = branch.child[parent_direction];
        }

        let slot = Self::leaf_slot(current);
        if self.slots[slot].key != key {
            return None;
        }

        if parent == INVALID_REF {
            self.root = INVALID_REF;
        } else {
            let sibling = self.branches[parent as usize].child[1 - parent_direction];
            if grandparent == INVALID_REF {
                self.root = sibling;
            } else {
                self.branches[grandparent as usize].child[grandparent_direction] = sibling;
            }
            self.free_branches.push(parent);
        }
        self.live -= 1;
        Some(slot)
    }
}

pub enum OnSeenResult {
    SingleStored,
    InsertedFirst {
        bucket_next: u32,
    },
    PromotedAndInserted {
        promoted_edge: u32,
        bucket_next: u32,
    },
}

impl FlatPairMap {
    #[inline]
    pub fn on_seen(&mut self, key: PairKey, edge_idx: u32) -> OnSeenResult {
        let Some(slot_index) = self.find_slot(key) else {
            self.insert_new(key, edge_idx);
            return OnSeenResult::SingleStored;
        };

        let value = self.slots[slot_index].value;
        if Self::is_single(value) {
            let bid = if let Some(bucket) = self.free_buckets.pop() {
                self.buckets[bucket as usize] = Bucket::default();
                bucket
            } else {
                let bucket = self.buckets.len() as u32;
                self.buckets.push(Bucket::default());
                bucket
            };
            let bucket = &mut self.buckets[bid as usize];
            bucket.head = edge_idx;
            bucket.count = 2;
            self.slots[slot_index].value = Self::pack_indirect(bid);
            OnSeenResult::PromotedAndInserted {
                promoted_edge: Self::single_edge(value),
                bucket_next: Self::single_edge(value),
            }
        } else {
            debug_assert!(Self::is_indirect(value));
            let bucket = &mut self.buckets[Self::bucket_index(value) as usize];
            let bucket_next = bucket.head;
            bucket.head = edge_idx;
            bucket.count += 1;
            OnSeenResult::InsertedFirst { bucket_next }
        }
    }

    #[inline]
    pub fn find_bucket(&self, key: PairKey) -> Option<u32> {
        let slot = self.find_slot(key)?;
        let value = self.slots[slot].value;
        Self::is_indirect(value).then(|| Self::bucket_index(value))
    }

    #[inline]
    pub fn erase_pair(&mut self, key: PairKey) {
        let Some(slot) = self.detach(key) else {
            return;
        };
        let value = self.slots[slot].value;
        if Self::is_indirect(value) {
            self.free_buckets.push(Self::bucket_index(value));
        }
        self.slots[slot].value = Self::TOMBSTONE;
        self.free_slots.push(slot as u32);
    }

    pub fn drop_storage(&mut self) {
        self.slots = Vec::new();
        self.buckets = Vec::new();
        self.free_buckets = Vec::new();
        self.branches = Vec::new();
        self.free_branches = Vec::new();
        self.free_slots = Vec::new();
        self.root = INVALID_REF;
        self.live = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NodeId;
    use std::collections::BTreeMap;

    #[test]
    fn pair_key_canonical() {
        let k1 = make_pair_key(NodeId(3), NodeId(7));
        let k2 = make_pair_key(NodeId(7), NodeId(3));
        assert_eq!(k1, k2);
        assert_eq!(pair_first(k1), NodeId(3));
        assert_eq!(pair_second(k1), NodeId(7));
    }

    #[test]
    fn single_promotion_and_erase() {
        let mut pm = FlatPairMap::default();
        pm.init(16);
        let k = make_pair_key(NodeId(0), NodeId(1));
        let r1 = pm.on_seen(k, 0);
        assert!(matches!(r1, OnSeenResult::SingleStored));
        assert_eq!(pm.buckets.len(), 0);
        assert!(pm.find_bucket(k).is_none());

        let r2 = pm.on_seen(k, 1);
        assert!(matches!(
            r2,
            OnSeenResult::PromotedAndInserted {
                promoted_edge: 0,
                ..
            }
        ));

        assert_eq!(pm.buckets.len(), 1);
        let bid = pm.find_bucket(k).expect("must be indirect");
        let b = &pm.buckets[bid as usize];
        assert_eq!(b.count, 2);

        let r3 = pm.on_seen(k, 2);
        assert!(matches!(r3, OnSeenResult::InsertedFirst { .. }));
        let bid = pm.find_bucket(k).unwrap();
        let b = &pm.buckets[bid as usize];
        assert_eq!(b.count, 3);

        pm.erase_pair(k);
        assert_eq!(pm.free_buckets.len(), 1);
        assert!(pm.find_bucket(k).is_none());
    }

    #[test]
    fn patricia_matches_an_ordered_reference_through_reuse() {
        let mut pm = FlatPairMap::default();
        pm.init(4096);
        let mut reference = BTreeMap::new();
        let mut state = 0x1234_5678_9abc_def0u64;

        for edge in 0..20_000u32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let a = (state as u32) & 0x3ff;
            let b = ((state >> 32) as u32 & 0x3ff) | 0x400;
            let key = make_pair_key(NodeId(a), NodeId(b));
            let old_count = reference.entry(key).or_insert(0u32);
            let result = pm.on_seen(key, edge);
            match *old_count {
                0 => assert!(matches!(result, OnSeenResult::SingleStored)),
                1 => assert!(matches!(result, OnSeenResult::PromotedAndInserted { .. })),
                _ => assert!(matches!(result, OnSeenResult::InsertedFirst { .. })),
            }
            *old_count += 1;

            if edge % 17 == 0 {
                let erased = key ^ (1u64 << ((edge / 17) % 63));
                pm.erase_pair(erased);
                reference.remove(&erased);
            }
        }

        for (&key, &count) in &reference {
            assert_eq!(pm.find_bucket(key).is_some(), count >= 2);
        }
        assert_eq!(pm.live, reference.len());
    }

    #[test]
    fn shared_prefixes_never_exceed_word_depth() {
        let mut pm = FlatPairMap::default();
        pm.init(65);
        for bit in 0..64 {
            pm.on_seen(1u64 << bit, bit);
        }
        pm.on_seen(0, 64);

        for key in std::iter::once(0).chain((0..64).map(|bit| 1u64 << bit)) {
            let mut steps = 0;
            let mut current = pm.root;
            while !FlatPairMap::is_leaf(current) {
                let branch = pm.branches[current as usize];
                current = branch.child[FlatPairMap::direction(key, branch.bit)];
                steps += 1;
            }
            assert!(steps <= 64);
            assert_eq!(pm.slots[FlatPairMap::leaf_slot(current)].key, key);
        }
    }
}
