//! Walks the SPQR tree of an SP reduced block without building a full SpqrTree.
//! Builds one skeleton at a time in reused scratch space.

use crate::sp_compress::integration::CompressAndSpqrResult;
use crate::sp_compress::types::{
    child_as_edge, child_as_macro, child_is_macro, SP_KIND_PARALLEL,
    SP_KIND_SERIES,
};
use crate::{NodeId, SpqrNodeType, SpqrResult, INVALID};
use std::collections::VecDeque;
use std::sync::atomic::Ordering;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LogicalSkeletonEdge {
    pub source: u32,
    pub target: u32,
    pub real_edge: u32,
    pub neighbor_tree_node: u32,
}

#[derive(Clone, Copy, Debug)]
enum RawRecipe {
    Core { core_node: u32 },
    Macro {
        macro_id: u64,
        pole_a: u32,
        pole_b: u32,
        has_parent: bool,
    },
    RootSeriesCycle { macro_id: u64, pole: u32 },
    RootTwoBranchCycle {
        macro_id: u64,
        pole_a: u32,
        pole_b: u32,
    },
}

#[derive(Clone, Copy, Debug)]
struct RawNode {
    node_type: SpqrNodeType,
    parent: u32,
    recipe: RawRecipe,
    attachment_begin: u32,
    attachment_count: u32,
    nonempty: bool,
}

#[derive(Clone, Copy, Debug)]
struct Attachment {
    edge_index: u32,
    child_raw_node: u32,
}

#[derive(Clone, Copy, Debug)]
struct RawEdge {
    source_original: u32,
    target_original: u32,
    real_edge: u32,
    neighbor_raw_node: u32,
}

#[derive(Clone, Copy, Debug)]
struct ChainSegment {
    source: u32,
    target: u32,
    real_edge: u32,
    macro_id: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
enum LogicalChild {
    Edge(u32),
    Macro(u64),
}

#[derive(Clone, Copy, Debug)]
struct LogicalSpNode {
    kind: u8,
    left: u32,
    right: u32,
    children_offset: u64,
    children_count: u64,
}

#[derive(Clone, Copy, Debug)]
struct LogicalCoreEdge {
    u: u32,
    v: u32,
    child: LogicalChild,
}

#[derive(Clone, Copy)]
enum LogicalChildren<'a> {
    Wide(&'a [crate::sp_compress::types::ChildRef]),
    Compact(&'a [crate::sp_compress::types32::ChildRef]),
}

impl<'a> LogicalChildren<'a> {
    fn len(self) -> usize {
        match self {
            Self::Wide(values) => values.len(),
            Self::Compact(values) => values.len(),
        }
    }

    fn get(self, index: usize) -> Option<LogicalChild> {
        match self {
            Self::Wide(values) => values.get(index).copied().map(logical_wide_child),
            Self::Compact(values) => values.get(index).copied().map(logical_compact_child),
        }
    }

    fn iter(self) -> LogicalChildrenIter<'a> {
        LogicalChildrenIter { children: self, index: 0 }
    }
}

struct LogicalChildrenIter<'a> {
    children: LogicalChildren<'a>,
    index: usize,
}

impl Iterator for LogicalChildrenIter<'_> {
    type Item = LogicalChild;

    fn next(&mut self) -> Option<Self::Item> {
        let value = self.children.get(self.index)?;
        self.index += 1;
        Some(value)
    }
}

fn logical_wide_child(child: crate::sp_compress::types::ChildRef) -> LogicalChild {
    if child_is_macro(child) {
        LogicalChild::Macro(child_as_macro(child))
    } else {
        LogicalChild::Edge(child_as_edge(child).0)
    }
}

fn logical_compact_child(
    child: crate::sp_compress::types32::ChildRef,
) -> LogicalChild {
    if crate::sp_compress::types32::child_is_macro(child) {
        LogicalChild::Macro(u64::from(
            crate::sp_compress::types32::child_as_macro(child),
        ))
    } else {
        LogicalChild::Edge(
            crate::sp_compress::types32::child_as_edge(child).0,
        )
    }
}

struct CompactPlanResult {
    macro_tree: crate::sp_compress::types32::SpTree,
    core_spqr: Option<SpqrResult>,
}

enum PlanBacking {
    Wide(Box<CompressAndSpqrResult>),
    Compact(Box<CompactPlanResult>),
}

impl PlanBacking {
    fn stats(&self) -> &crate::sp_compress::types::CompressionStats {
        match self {
            Self::Wide(result) => &result.macro_tree.stats,
            Self::Compact(result) => &result.macro_tree.stats,
        }
    }

    fn input_endpoints(&self) -> &[[u32; 2]] {
        match self {
            Self::Wide(result) => &result.macro_tree.input_endpoints,
            Self::Compact(result) => &result.macro_tree.input_endpoints,
        }
    }

    fn core_spqr(&self) -> Option<&SpqrResult> {
        match self {
            Self::Wide(result) => result.core_spqr.as_ref(),
            Self::Compact(result) => result.core_spqr.as_ref(),
        }
    }

    fn core_nodes(&self) -> &[NodeId] {
        match self {
            Self::Wide(result) if !result.core_node_inv.is_empty() => {
                &result.core_node_inv
            }
            Self::Wide(result) => &result.macro_tree.core_nodes,
            Self::Compact(result) => &result.macro_tree.core_nodes,
        }
    }

    fn core_edge(&self, index: usize) -> Option<LogicalCoreEdge> {
        match self {
            Self::Wide(result) => result
                .macro_tree
                .core_edges
                .get(index)
                .map(|edge| LogicalCoreEdge {
                    u: edge.u,
                    v: edge.v,
                    child: logical_wide_child(edge.child),
                }),
            Self::Compact(result) => result
                .macro_tree
                .core_edges
                .get(index)
                .map(|edge| LogicalCoreEdge {
                    u: edge.u,
                    v: edge.v,
                    child: logical_compact_child(edge.child),
                }),
        }
    }

    fn core_edge_count(&self) -> usize {
        match self {
            Self::Wide(result) => result.macro_tree.core_edges.len(),
            Self::Compact(result) => result.macro_tree.core_edges.len(),
        }
    }

    fn macro_node(&self, macro_id: u64) -> Option<LogicalSpNode> {
        let index = usize::try_from(macro_id).ok()?;
        match self {
            Self::Wide(result) => result.macro_tree.macros.get(index).map(|node| {
                LogicalSpNode {
                    kind: node.kind,
                    left: node.left,
                    right: node.right,
                    children_offset: node.children_offset,
                    children_count: node.children_count,
                }
            }),
            Self::Compact(result) => result.macro_tree.macros.get(index).map(|node| {
                LogicalSpNode {
                    kind: node.kind,
                    left: node.left,
                    right: node.right,
                    children_offset: u64::from(node.children_offset),
                    children_count: u64::from(node.children_count),
                }
            }),
        }
    }

    fn macro_children(&self, node: LogicalSpNode) -> Option<LogicalChildren<'_>> {
        let begin = usize::try_from(node.children_offset).ok()?;
        let count = usize::try_from(node.children_count).ok()?;
        let end = begin.checked_add(count)?;
        match self {
            Self::Wide(result) => Some(LogicalChildren::Wide(
                result.macro_tree.children.get(begin..end)?,
            )),
            Self::Compact(result) => Some(LogicalChildren::Compact(
                result.macro_tree.children.get(begin..end)?,
            )),
        }
    }
}

pub struct LogicalPlan {
    result: PlanBacking,
    raw_nodes: Vec<RawNode>,
    attachments: Vec<Attachment>,
    old_to_precanonical: Vec<u32>,
    member_offsets: Vec<u32>,
    members: Vec<u32>,
    final_to_precanonical: Vec<u32>,
    precanonical_to_final: Vec<u32>,
    node_types: Vec<u8>,
    node_parents: Vec<u32>,
    child_offsets: Vec<u32>,
    children: Vec<u32>,
    scratch_mapping: Vec<u32>,
    scratch_raw_edges: Vec<RawEdge>,
    scratch_edges: Vec<LogicalSkeletonEdge>,
}

impl LogicalPlan {
    pub fn from_result(result: Box<CompressAndSpqrResult>) -> Option<Self> {
        Self::from_backing(PlanBacking::Wide(result))
    }

    pub(crate) fn from_compact_result(
        macro_tree: crate::sp_compress::types32::SpTree,
        core_spqr: Option<SpqrResult>,
    ) -> Option<Self> {
        Self::from_backing(PlanBacking::Compact(Box::new(
            CompactPlanResult { macro_tree, core_spqr },
        )))
    }

    fn from_backing(result: PlanBacking) -> Option<Self> {
        let (raw_nodes, attachments) = RawPlanBuilder::new(&result).build()?;
        if raw_nodes.is_empty() {
            return None;
        }

        let normalized = normalize_raw_tree(&raw_nodes)?;
        let node_count = normalized.node_types.len();
        if node_count == 0 || node_count > u32::MAX as usize {
            return None;
        }

        let mut min_real_per_node = vec![u32::MAX; node_count];
        for (raw_index, &raw_node) in raw_nodes.iter().enumerate() {
            let pre_node = *normalized
                .old_to_precanonical
                .get(raw_index)? as usize;
            let local_min = raw_recipe_min_real_edge(&result, raw_node)?;
            let accumulated = min_real_per_node.get_mut(pre_node)?;
            *accumulated = (*accumulated).min(local_min);
        }

        let mut plan = Self {
            result,
            raw_nodes,
            attachments,
            old_to_precanonical: normalized.old_to_precanonical,
            member_offsets: normalized.member_offsets,
            members: normalized.members,
            final_to_precanonical: (0..node_count as u32).collect(),
            precanonical_to_final: (0..node_count as u32).collect(),
            node_types: normalized.node_types,
            node_parents: normalized.node_parents,
            child_offsets: vec![0; node_count + 1],
            children: Vec::new(),
            scratch_mapping: Vec::new(),
            scratch_raw_edges: Vec::new(),
            scratch_edges: Vec::new(),
        };

        let original_root = plan
            .node_parents
            .iter()
            .enumerate()
            .filter_map(|(node, &parent)| (parent == INVALID).then_some(node as u32))
            .min()?;

        let mut canonical_root = original_root;
        if crate::CANONICALIZE_ROOT_ENABLED.load(Ordering::Relaxed) {
            let mut best_real = u32::MAX;
            for node in 0..node_count as u32 {
                let local_min = min_real_per_node[node as usize];
                if local_min < best_real
                    || (local_min == best_real && node < canonical_root)
                {
                    best_real = local_min;
                    canonical_root = node;
                }
            }
        }

        let rerooted_parents = reroot_tree(&plan.node_parents, canonical_root)?;
        let (pre_child_offsets, pre_children) =
            children_from_parents(&rerooted_parents)?;
        plan.apply_root_zero_permutation(
            canonical_root,
            &rerooted_parents,
            &pre_child_offsets,
            &pre_children,
        )?;
        plan.scratch_mapping.clear();
        plan.scratch_raw_edges.clear();
        plan.scratch_edges.clear();
        Some(plan)
    }

    pub fn root(&self) -> u32 {
        0
    }

    pub fn node_types(&self) -> &[u8] {
        &self.node_types
    }

    pub fn node_parents(&self) -> &[u32] {
        &self.node_parents
    }

    pub fn child_offsets(&self) -> &[u32] {
        &self.child_offsets
    }

    pub fn children(&self) -> &[u32] {
        &self.children
    }

    pub fn scratch_mapping(&self) -> &[u32] {
        &self.scratch_mapping
    }

    pub fn scratch_edges(&self) -> &[LogicalSkeletonEdge] {
        &self.scratch_edges
    }

    pub fn materialize_skeleton(&mut self, final_node: u32) -> bool {
        let Some(&pre_node) = self.final_to_precanonical.get(final_node as usize)
        else {
            return false;
        };
        if self.materialize_precanonical(pre_node).is_none() {
            return false;
        }
        for edge in &mut self.scratch_edges {
            if edge.neighbor_tree_node != INVALID {
                let Some(&mapped) = self
                    .precanonical_to_final
                    .get(edge.neighbor_tree_node as usize)
                else {
                    return false;
                };
                edge.neighbor_tree_node = mapped;
            }
        }
        true
    }

    fn apply_root_zero_permutation(
        &mut self,
        root: u32,
        pre_parents: &[u32],
        pre_child_offsets: &[u32],
        pre_children: &[u32],
    ) -> Option<()> {
        let n = self.node_types.len();
        if root as usize >= n
            || pre_parents.len() != n
            || pre_child_offsets.len() != n + 1
        {
            return None;
        }
        let pre_types = self.node_types.clone();
        let permute = |node: u32| -> u32 {
            if node == 0 {
                root
            } else if node == root {
                0
            } else {
                node
            }
        };

        self.final_to_precanonical = (0..n as u32).map(permute).collect();
        self.precanonical_to_final = (0..n as u32).map(permute).collect();
        self.node_types.clear();
        self.node_types.reserve(n);
        self.node_parents.clear();
        self.node_parents.reserve(n);
        self.child_offsets.clear();
        self.child_offsets.reserve(n + 1);
        self.children.clear();
        self.children.reserve(pre_children.len());
        self.child_offsets.push(0);

        for final_node in 0..n as u32 {
            let pre_node = permute(final_node);
            self.node_types.push(pre_types[pre_node as usize]);
            let parent = pre_parents[pre_node as usize];
            self.node_parents.push(if parent == INVALID {
                INVALID
            } else {
                permute(parent)
            });
            let begin = pre_child_offsets[pre_node as usize] as usize;
            let end = pre_child_offsets[pre_node as usize + 1] as usize;
            if begin > end || end > pre_children.len() {
                return None;
            }
            self.children
                .extend(pre_children[begin..end].iter().map(|&child| permute(child)));
            self.child_offsets
                .push(u32::try_from(self.children.len()).ok()?);
        }
        (self.node_parents.first().copied() == Some(INVALID)).then_some(())
    }

    fn materialize_precanonical(&mut self, pre_node: u32) -> Option<()> {
        let begin = *self.member_offsets.get(pre_node as usize)? as usize;
        let end = *self.member_offsets.get(pre_node as usize + 1)? as usize;
        if begin >= end || end > self.members.len() {
            return None;
        }
        self.scratch_mapping.clear();
        self.scratch_raw_edges.clear();
        self.scratch_edges.clear();

        for member_index in begin..end {
            emit_raw_recipe(
                &self.result,
                &self.raw_nodes,
                &self.attachments,
                self.members[member_index],
                &mut self.scratch_mapping,
                &mut self.scratch_raw_edges,
            )?;
        }

        self.scratch_mapping.sort_unstable();
        self.scratch_mapping.dedup();
        if self.scratch_mapping.is_empty() {
            return None;
        }

        for edge in self.scratch_raw_edges.iter().copied() {
            let neighbor_pre = if edge.neighbor_raw_node == INVALID {
                INVALID
            } else {
                *self
                    .old_to_precanonical
                    .get(edge.neighbor_raw_node as usize)?
            };
            if (edge.real_edge == INVALID) == (neighbor_pre == INVALID) {
                return None;
            }
            if neighbor_pre == pre_node {
                continue;
            }
            let mut source = u32::try_from(
                self.scratch_mapping
                    .binary_search(&edge.source_original)
                    .ok()?,
            )
            .ok()?;
            let mut target = u32::try_from(
                self.scratch_mapping
                    .binary_search(&edge.target_original)
                    .ok()?,
            )
            .ok()?;
            if source > target {
                std::mem::swap(&mut source, &mut target);
            }
            self.scratch_edges.push(LogicalSkeletonEdge {
                source,
                target,
                real_edge: edge.real_edge,
                neighbor_tree_node: neighbor_pre,
            });
        }
        (!self.scratch_edges.is_empty()).then_some(())
    }
}

struct NormalizedTree {
    old_to_precanonical: Vec<u32>,
    member_offsets: Vec<u32>,
    members: Vec<u32>,
    node_types: Vec<u8>,
    node_parents: Vec<u32>,
}

fn node_type_byte(node_type: SpqrNodeType) -> u8 {
    match node_type {
        SpqrNodeType::S => crate::ffi::SPQR_NODE_TYPE_S,
        SpqrNodeType::P => crate::ffi::SPQR_NODE_TYPE_P,
        SpqrNodeType::R => crate::ffi::SPQR_NODE_TYPE_R,
    }
}

fn normalize_raw_tree(raw_nodes: &[RawNode]) -> Option<NormalizedTree> {
    let n = raw_nodes.len();
    if n == 0 || n > u32::MAX as usize {
        return None;
    }
    let mut union: Vec<u32> = (0..n as u32).collect();

    fn find(union: &mut [u32], value: u32) -> u32 {
        let mut root = value;
        while union[root as usize] != root {
            root = union[root as usize];
        }
        let mut cursor = value;
        while union[cursor as usize] != root {
            let next = union[cursor as usize];
            union[cursor as usize] = root;
            cursor = next;
        }
        root
    }

    for node in 0..n as u32 {
        let raw = raw_nodes[node as usize];
        if raw.parent == INVALID || !raw.nonempty {
            continue;
        }
        let parent = *raw_nodes.get(raw.parent as usize)?;
        if !parent.nonempty || raw.node_type != parent.node_type {
            continue;
        }
        if !matches!(raw.node_type, SpqrNodeType::S | SpqrNodeType::P) {
            continue;
        }
        let child_root = find(&mut union, node);
        let parent_root = find(&mut union, raw.parent);
        if child_root != parent_root {
            union[child_root as usize] = parent_root;
        }
    }

    let mut representative = vec![0u32; n];
    for node in 0..n as u32 {
        representative[node as usize] = find(&mut union, node);
    }

    let mut old_to_precanonical = vec![INVALID; n];
    let mut survivor_count = 0u32;
    for node in 0..n as u32 {
        if representative[node as usize] == node {
            old_to_precanonical[node as usize] = survivor_count;
            survivor_count = survivor_count.checked_add(1)?;
        }
    }
    for node in 0..n as u32 {
        let rep = representative[node as usize];
        old_to_precanonical[node as usize] =
            old_to_precanonical[rep as usize];
    }

    let group_count = usize::try_from(survivor_count).ok()?;
    let mut group_sizes = vec![0u32; group_count];
    for node in 0..n as u32 {
        let group = *old_to_precanonical.get(node as usize)? as usize;
        let size = group_sizes.get_mut(group)?;
        *size = size.checked_add(1)?;
    }

    let mut member_offsets =
        Vec::with_capacity(group_count.checked_add(1)?);
    member_offsets.push(0u32);
    for &size in &group_sizes {
        member_offsets.push(member_offsets.last()?.checked_add(size)?);
    }
    if member_offsets.last().copied()? as usize != n {
        return None;
    }

    let mut members = vec![INVALID; n];
    let mut cursors = member_offsets[..group_count].to_vec();
    for survivor in 0..n as u32 {
        if representative[survivor as usize] != survivor {
            continue;
        }
        let group = old_to_precanonical[survivor as usize] as usize;
        let destination = cursors.get_mut(group)?;
        *members.get_mut(*destination as usize)? = survivor;
        *destination = destination.checked_add(1)?;
    }
    for node in 0..n as u32 {
        if representative[node as usize] == node {
            continue;
        }
        let group = old_to_precanonical[node as usize] as usize;
        let destination = cursors.get_mut(group)?;
        *members.get_mut(*destination as usize)? = node;
        *destination = destination.checked_add(1)?;
    }
    if cursors.as_slice() != &member_offsets[1..] {
        return None;
    }

    let mut node_types = Vec::with_capacity(group_count);
    let mut node_parents = Vec::with_capacity(group_count);
    for survivor in 0..n as u32 {
        if representative[survivor as usize] != survivor {
            continue;
        }
        node_types.push(node_type_byte(
            raw_nodes[survivor as usize].node_type,
        ));
        let raw_parent = raw_nodes[survivor as usize].parent;
        let parent = if raw_parent == INVALID {
            INVALID
        } else {
            old_to_precanonical[raw_parent as usize]
        };
        if parent == old_to_precanonical[survivor as usize] {
            node_parents.push(INVALID);
        } else {
            node_parents.push(parent);
        }
    }

    if node_types.len() != survivor_count as usize
        || member_offsets.len() != node_types.len() + 1
    {
        return None;
    }
    Some(NormalizedTree {
        old_to_precanonical,
        member_offsets,
        members,
        node_types,
        node_parents,
    })
}

fn reroot_tree(parents: &[u32], root: u32) -> Option<Vec<u32>> {
    let n = parents.len();
    if root as usize >= n {
        return None;
    }
    let mut counts = vec![0u32; n];
    for (node, &parent) in parents.iter().enumerate() {
        if parent == INVALID {
            continue;
        }
        if parent as usize >= n || parent as usize == node {
            return None;
        }
        counts[node] = counts[node].checked_add(1)?;
        counts[parent as usize] = counts[parent as usize].checked_add(1)?;
    }
    let mut offsets = vec![0u32; n + 1];
    for node in 0..n {
        offsets[node + 1] = offsets[node].checked_add(counts[node])?;
    }
    let mut adjacency = vec![INVALID; offsets[n] as usize];
    let mut cursor = offsets[..n].to_vec();
    for (node, &parent) in parents.iter().enumerate() {
        if parent == INVALID {
            continue;
        }
        adjacency[cursor[node] as usize] = parent;
        cursor[node] += 1;
        adjacency[cursor[parent as usize] as usize] = node as u32;
        cursor[parent as usize] += 1;
    }

    let mut output = vec![INVALID; n];
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    visited[root as usize] = true;
    queue.push_back(root);
    while let Some(node) = queue.pop_front() {
        let begin = offsets[node as usize] as usize;
        let end = offsets[node as usize + 1] as usize;
        for &neighbor in &adjacency[begin..end] {
            if neighbor == INVALID || visited[neighbor as usize] {
                continue;
            }
            visited[neighbor as usize] = true;
            output[neighbor as usize] = node;
            queue.push_back(neighbor);
        }
    }
    visited.iter().all(|&seen| seen).then_some(output)
}

fn children_from_parents(
    parents: &[u32],
) -> Option<(Vec<u32>, Vec<u32>)> {
    let n = parents.len();
    let mut counts = vec![0u32; n];
    for &parent in parents {
        if parent == INVALID {
            continue;
        }
        if parent as usize >= n {
            return None;
        }
        counts[parent as usize] =
            counts[parent as usize].checked_add(1)?;
    }
    let mut offsets = vec![0u32; n + 1];
    for node in 0..n {
        offsets[node + 1] = offsets[node].checked_add(counts[node])?;
    }
    let mut children = vec![INVALID; offsets[n] as usize];
    let mut cursor = offsets[..n].to_vec();
    for (node, &parent) in parents.iter().enumerate() {
        if parent == INVALID {
            continue;
        }
        children[cursor[parent as usize] as usize] = node as u32;
        cursor[parent as usize] += 1;
    }
    Some((offsets, children))
}

struct RawPlanBuilder<'a> {
    result: &'a PlanBacking,
    raw_nodes: Vec<RawNode>,
    attachments: Vec<Attachment>,
}

impl<'a> RawPlanBuilder<'a> {
    fn new(result: &'a PlanBacking) -> Self {
        Self {
            result,
            raw_nodes: Vec::new(),
            attachments: Vec::new(),
        }
    }

    fn build(mut self) -> Option<(Vec<RawNode>, Vec<Attachment>)> {
        if self.result.input_endpoints().len()
            != self.result.stats().input_edges as usize
        {
            return None;
        }

        let use_residual_core =
            self.result.stats().fully_sp_reducible == 0
                && self.result.core_spqr()
                    .is_some_and(|core| !core.tree.is_empty());
        if use_residual_core {
            self.add_residual_core()?;
            return Some((self.raw_nodes, self.attachments));
        }

        let edge = {
            if self.result.core_edge_count() != 1 {
                return None;
            }
            self.result.core_edge(0)?
        };
        let LogicalChild::Macro(macro_id) = edge.child else {
            return None;
        };
        self.add_macro_root(macro_id, edge.u, edge.v)?;
        Some((self.raw_nodes, self.attachments))
    }

    fn add_raw(
        &mut self,
        node_type: SpqrNodeType,
        parent: u32,
        recipe: RawRecipe,
        nonempty: bool,
    ) -> Option<u32> {
        let id = u32::try_from(self.raw_nodes.len()).ok()?;
        self.raw_nodes.push(RawNode {
            node_type,
            parent,
            recipe,
            attachment_begin: 0,
            attachment_count: 0,
            nonempty,
        });
        Some(id)
    }

    fn finish_attachments(
        &mut self,
        raw: u32,
        values: Vec<Attachment>,
    ) -> Option<()> {
        let begin = u32::try_from(self.attachments.len()).ok()?;
        let count = u32::try_from(values.len()).ok()?;
        self.attachments.extend(values);
        let node = self.raw_nodes.get_mut(raw as usize)?;
        node.attachment_begin = begin;
        node.attachment_count = count;
        Some(())
    }

    fn add_residual_core(&mut self) -> Option<()> {
        let core_len = self.result.core_spqr()?.tree.len();
        if core_len > u32::MAX as usize {
            return None;
        }

        for core_node in 0..core_len as u32 {
            let tree_node = crate::TreeNodeId(core_node);
            let (node_type, nonempty) = {
                let core = &self.result.core_spqr()?.tree;
                (
                    core.node_type(tree_node),
                    !core.skeleton_edges_slice(tree_node).is_empty(),
                )
            };
            let raw = self.add_raw(
                node_type,
                INVALID,
                RawRecipe::Core { core_node },
                nonempty,
            )?;
            if raw != core_node {
                return None;
            }
        }
        for core_node in 0..core_len as u32 {
            let parent = self.result.core_spqr()?.tree.node_parents
                [core_node as usize];
            if parent.is_valid() && parent.0 != core_node {
                self.raw_nodes[core_node as usize].parent = parent.0;
            }
        }

        for core_node in 0..core_len as u32 {
            let tree_node = crate::TreeNodeId(core_node);
            let (core_edges, core_mapping) = {
                let core = &self.result.core_spqr()?.tree;
                (
                    core.skeleton_edges_slice(tree_node).to_vec(),
                    core.node_mapping_slice(tree_node).to_vec(),
                )
            };
            let mut values = Vec::new();
            for (edge_index, edge) in core_edges.into_iter().enumerate() {
                if !edge.real_edge.is_valid() {
                    continue;
                }
                let compressed_edge = self.result.core_edge(edge.real_edge.idx())?;
                let LogicalChild::Macro(macro_id) = compressed_edge.child else {
                    continue;
                };
                let source_core = *core_mapping.get(edge.src.idx())?;
                let target_core = *core_mapping.get(edge.dst.idx())?;
                let (source, target) = {
                    let inverse = self.result.core_nodes();
                    (
                        inverse.get(source_core.idx())?.0,
                        inverse.get(target_core.idx())?.0,
                    )
                };
                let child = self.add_macro_subtree(
                    macro_id,
                    source,
                    target,
                    core_node,
                )?;
                values.push(Attachment {
                    edge_index: u32::try_from(edge_index).ok()?,
                    child_raw_node: child,
                });
            }
            self.finish_attachments(core_node, values)?;
        }
        Some(())
    }

    fn add_macro_root(
        &mut self,
        macro_id: u64,
        pole_a: u32,
        pole_b: u32,
    ) -> Option<u32> {
        let node = self.result.macro_node(macro_id)?;
        if node.kind == SP_KIND_PARALLEL && node.children_count == 2 {
            return self.add_root_two_branch_cycle(
                macro_id, pole_a, pole_b,
            );
        }
        if node.kind == SP_KIND_SERIES && pole_a == pole_b {
            return self.add_root_series_cycle(macro_id, pole_a);
        }
        if node.kind == SP_KIND_SERIES {
            // same unsupported case as expand_series(has_parent=false)
            return None;
        }
        self.add_standard_macro(
            macro_id, pole_a, pole_b, INVALID, false,
        )
    }

    fn add_macro_subtree(
        &mut self,
        macro_id: u64,
        pole_a: u32,
        pole_b: u32,
        parent: u32,
    ) -> Option<u32> {
        self.add_standard_macro(
            macro_id, pole_a, pole_b, parent, true,
        )
    }

    fn add_standard_macro(
        &mut self,
        macro_id: u64,
        pole_a: u32,
        pole_b: u32,
        parent: u32,
        has_parent: bool,
    ) -> Option<u32> {
        let node = self.result.macro_node(macro_id)?;
        let node_type = match node.kind {
            SP_KIND_SERIES => SpqrNodeType::S,
            SP_KIND_PARALLEL => SpqrNodeType::P,
            _ => return None,
        };
        let children: Vec<LogicalChild> =
            macro_children(self.result, node)?.iter().collect();
        let chain = if node.kind == SP_KIND_SERIES {
            Some(series_chain(
                self.result,
                node,
                pole_a,
                pole_b,
            )?)
        } else {
            None
        };
        let raw = self.add_raw(
            node_type,
            parent,
            RawRecipe::Macro {
                macro_id,
                pole_a,
                pole_b,
                has_parent,
            },
            node.children_count != 0 || has_parent,
        )?;
        let mut values = Vec::new();

        if let Some(chain) = chain {
            for (edge_index, (child_index, source, target))
                in chain.into_iter().enumerate()
            {
                let child_ref = children[child_index];
                if let LogicalChild::Macro(child_macro) = child_ref {
                    let child = self.add_macro_subtree(
                        child_macro,
                        source,
                        target,
                        raw,
                    )?;
                    values.push(Attachment {
                        edge_index: u32::try_from(edge_index).ok()?,
                        child_raw_node: child,
                    });
                }
            }
        } else {
            for (edge_index, child_ref)
                in children.into_iter().enumerate()
            {
                if let LogicalChild::Macro(child_macro) = child_ref {
                    let child = self.add_macro_subtree(
                        child_macro,
                        pole_a,
                        pole_b,
                        raw,
                    )?;
                    values.push(Attachment {
                        edge_index: u32::try_from(edge_index).ok()?,
                        child_raw_node: child,
                    });
                }
            }
        }
        self.finish_attachments(raw, values)?;
        Some(raw)
    }

    fn add_root_series_cycle(
        &mut self,
        macro_id: u64,
        pole: u32,
    ) -> Option<u32> {
        let node = self.result.macro_node(macro_id)?;
        let raw = self.add_raw(
            SpqrNodeType::S,
            INVALID,
            RawRecipe::RootSeriesCycle { macro_id, pole },
            node.children_count != 0,
        )?;
        let segments = root_series_cycle_segments(
            self.result,
            node,
            pole,
        )?;
        let mut values = Vec::new();
        for (edge_index, segment) in segments.into_iter().enumerate() {
            if let Some(child_macro) = segment.macro_id {
                let child = self.add_macro_subtree(
                    child_macro,
                    segment.source,
                    segment.target,
                    raw,
                )?;
                values.push(Attachment {
                    edge_index: u32::try_from(edge_index).ok()?,
                    child_raw_node: child,
                });
            }
        }
        self.finish_attachments(raw, values)?;
        Some(raw)
    }

    fn add_root_two_branch_cycle(
        &mut self,
        macro_id: u64,
        pole_a: u32,
        pole_b: u32,
    ) -> Option<u32> {
        let node = self.result.macro_node(macro_id)?;
        let raw = self.add_raw(
            SpqrNodeType::S,
            INVALID,
            RawRecipe::RootTwoBranchCycle {
                macro_id,
                pole_a,
                pole_b,
            },
            true,
        )?;
        let children: Vec<LogicalChild> =
            macro_children(self.result, node)?.iter().collect();
        if children.len() != 2 {
            return None;
        }
        let first = branch_to_segments(
            self.result,
            children[0],
            pole_a,
            pole_b,
        )?;
        let second = branch_to_segments(
            self.result,
            children[1],
            pole_a,
            pole_b,
        )?;
        let first_len = first.len();
        let mut values = Vec::new();

        for (edge_index, segment) in first.into_iter().enumerate() {
            if let Some(child_macro) = segment.macro_id {
                let child = self.add_macro_subtree(
                    child_macro,
                    segment.source,
                    segment.target,
                    raw,
                )?;
                values.push(Attachment {
                    edge_index: u32::try_from(edge_index).ok()?,
                    child_raw_node: child,
                });
            }
        }
        for (offset, segment) in second.into_iter().rev().enumerate() {
            if let Some(child_macro) = segment.macro_id {
                let child = self.add_macro_subtree(
                    child_macro,
                    segment.target,
                    segment.source,
                    raw,
                )?;
                values.push(Attachment {
                    edge_index: u32::try_from(
                        first_len.checked_add(offset)?,
                    )
                    .ok()?,
                    child_raw_node: child,
                });
            }
        }
        values.sort_by_key(|attachment| attachment.edge_index);
        self.finish_attachments(raw, values)?;
        Some(raw)
    }
}

fn macro_children(
    result: &PlanBacking,
    node: LogicalSpNode,
) -> Option<LogicalChildren<'_>> {
    result.macro_children(node)
}

fn child_endpoints(
    result: &PlanBacking,
    child: LogicalChild,
) -> Option<(u32, u32)> {
    match child {
        LogicalChild::Macro(macro_id) => {
            let node = result.macro_node(macro_id)?;
            Some((node.left, node.right))
        }
        LogicalChild::Edge(edge) => {
            let endpoints = *result.input_endpoints().get(edge as usize)?;
            Some((endpoints[0], endpoints[1]))
        }
    }
}

fn accumulate_child_min_real_edge(minimum: &mut u32, child: LogicalChild) {
    if let LogicalChild::Edge(edge) = child {
        *minimum = (*minimum).min(edge);
    }
}

fn raw_recipe_min_real_edge(
    result: &PlanBacking,
    raw_node: RawNode,
) -> Option<u32> {
    let mut minimum = u32::MAX;
    match raw_node.recipe {
        RawRecipe::Core { core_node } => {
            let core = &result.core_spqr()?.tree;
            let tree_node = crate::TreeNodeId(core_node);
            for edge in core.skeleton_edges_slice(tree_node) {
                if !edge.real_edge.is_valid() {
                    continue;
                }
                let compressed = result.core_edge(edge.real_edge.idx())?;
                accumulate_child_min_real_edge(
                    &mut minimum,
                    compressed.child,
                );
            }
        }
        RawRecipe::Macro { macro_id, .. }
        | RawRecipe::RootSeriesCycle { macro_id, .. } => {
            let node = result.macro_node(macro_id)?;
            for child in macro_children(result, node)?.iter() {
                accumulate_child_min_real_edge(&mut minimum, child);
            }
        }
        RawRecipe::RootTwoBranchCycle {
            macro_id,
            pole_a,
            pole_b,
        } => {
            let node = result.macro_node(macro_id)?;
            let children = macro_children(result, node)?;
            if children.len() != 2 {
                return None;
            }
            for child in children.iter() {
                for segment in branch_to_segments(
                    result,
                    child,
                    pole_a,
                    pole_b,
                )? {
                    minimum = minimum.min(segment.real_edge);
                }
            }
        }
    }
    Some(minimum)
}

fn series_chain(
    result: &PlanBacking,
    node: LogicalSpNode,
    pole_a: u32,
    pole_b: u32,
) -> Option<Vec<(usize, u32, u32)>> {
    let children = macro_children(result, node)?;
    let forward = pole_a == node.left && pole_b == node.right;
    let backward = pole_a == node.right && pole_b == node.left;
    if !forward && !backward {
        return None;
    }

    let mut output = Vec::with_capacity(children.len());
    let mut current = pole_a;
    for position in 0..children.len() {
        let child_index = if forward {
            position
        } else {
            children.len() - 1 - position
        };
        let (first, second) =
            child_endpoints(result, children.get(child_index)?)?;
        let next = if first == current {
            second
        } else if second == current {
            first
        } else {
            return None;
        };
        output.push((child_index, current, next));
        current = next;
    }
    (current == pole_b).then_some(output)
}

fn branch_to_segments(
    result: &PlanBacking,
    child: LogicalChild,
    from: u32,
    to: u32,
) -> Option<Vec<ChainSegment>> {
    let LogicalChild::Macro(macro_id) = child else {
        let LogicalChild::Edge(edge) = child else { unreachable!() };
        return Some(vec![ChainSegment {
            source: from,
            target: to,
            real_edge: edge,
            macro_id: None,
        }]);
    };

    let node = result.macro_node(macro_id)?;
    if node.kind != SP_KIND_SERIES {
        return Some(vec![ChainSegment {
            source: from,
            target: to,
            real_edge: INVALID,
            macro_id: Some(macro_id),
        }]);
    }

    let chain = series_chain(result, node, from, to)?;
    let children = macro_children(result, node)?;
    let mut output = Vec::with_capacity(chain.len());
    for (child_index, source, target) in chain {
        let inner = children.get(child_index)?;
        output.push(match inner {
            LogicalChild::Macro(inner_macro) => ChainSegment {
                source,
                target,
                real_edge: INVALID,
                macro_id: Some(inner_macro),
            },
            LogicalChild::Edge(edge) => ChainSegment {
                source,
                target,
                real_edge: edge,
                macro_id: None,
            },
        });
    }
    Some(output)
}

fn root_series_cycle_segments(
    result: &PlanBacking,
    node: LogicalSpNode,
    pole: u32,
) -> Option<Vec<ChainSegment>> {
    let children = macro_children(result, node)?;
    if children.len() < 2 {
        return None;
    }
    let mut output = Vec::with_capacity(children.len());
    let mut current = pole;
    for child in children.iter() {
        let (first, second) = child_endpoints(result, child)?;
        let next = if first == current {
            second
        } else if second == current {
            first
        } else {
            return None;
        };
        output.push(ChainSegment {
            source: current,
            target: next,
            real_edge: match child {
                LogicalChild::Macro(_) => INVALID,
                LogicalChild::Edge(edge) => edge,
            },
            macro_id: match child {
                LogicalChild::Macro(macro_id) => Some(macro_id),
                LogicalChild::Edge(_) => None,
            },
        });
        current = next;
    }
    (current == pole).then_some(output)
}

fn attachment_child(
    raw_nodes: &[RawNode],
    attachments: &[Attachment],
    raw: u32,
    edge_index: u32,
) -> Option<u32> {
    let node = *raw_nodes.get(raw as usize)?;
    let begin = node.attachment_begin as usize;
    let end = begin.checked_add(node.attachment_count as usize)?;
    let slice = attachments.get(begin..end)?;
    let index = slice
        .binary_search_by_key(&edge_index, |value| value.edge_index)
        .ok()?;
    Some(slice[index].child_raw_node)
}

fn emit_raw_recipe(
    result: &PlanBacking,
    raw_nodes: &[RawNode],
    attachments: &[Attachment],
    raw: u32,
    mapping: &mut Vec<u32>,
    edges: &mut Vec<RawEdge>,
) -> Option<()> {
    let raw_node = *raw_nodes.get(raw as usize)?;
    match raw_node.recipe {
        RawRecipe::Core { core_node } => {
            let core = &result.core_spqr()?.tree;
            let inverse = result.core_nodes();
            let tree_node = crate::TreeNodeId(core_node);
            let core_mapping = core.node_mapping_slice(tree_node);
            let mut original_mapping =
                Vec::with_capacity(core_mapping.len());
            for &core_local in core_mapping {
                let original = inverse.get(core_local.idx())?.0;
                mapping.push(original);
                original_mapping.push(original);
            }

            for (edge_index, edge) in core
                .skeleton_edges_slice(tree_node)
                .iter()
                .copied()
                .enumerate()
            {
                let source = *original_mapping.get(edge.src.idx())?;
                let target = *original_mapping.get(edge.dst.idx())?;
                if edge.real_edge.is_valid() {
                    let compressed = result.core_edge(edge.real_edge.idx())?;
                    edges.push(match compressed.child {
                        LogicalChild::Macro(_) => RawEdge {
                            source_original: source,
                            target_original: target,
                            real_edge: INVALID,
                            neighbor_raw_node: attachment_child(
                                raw_nodes,
                                attachments,
                                raw,
                                u32::try_from(edge_index).ok()?,
                            )?,
                        },
                        LogicalChild::Edge(real_edge) => RawEdge {
                            source_original: source,
                            target_original: target,
                            real_edge,
                            neighbor_raw_node: INVALID,
                        },
                    });
                } else {
                    if !edge.twin_tree_node.is_valid() {
                        return None;
                    }
                    edges.push(RawEdge {
                        source_original: source,
                        target_original: target,
                        real_edge: INVALID,
                        neighbor_raw_node: edge.twin_tree_node.0,
                    });
                }
            }
        }
        RawRecipe::Macro {
            macro_id,
            pole_a,
            pole_b,
            has_parent,
        } => {
            let node = result.macro_node(macro_id)?;
            let children = macro_children(result, node)?;
            if node.kind == SP_KIND_SERIES {
                let chain = series_chain(
                    result,
                    node,
                    pole_a,
                    pole_b,
                )?;
                mapping.push(pole_a);
                for &(_, _, target) in &chain {
                    mapping.push(target);
                }
                for (edge_index, &(child_index, source, target))
                    in chain.iter().enumerate()
                {
                    let child = children.get(child_index)?;
                    edges.push(match child {
                        LogicalChild::Macro(_) => RawEdge {
                            source_original: source,
                            target_original: target,
                            real_edge: INVALID,
                            neighbor_raw_node: attachment_child(
                                raw_nodes,
                                attachments,
                                raw,
                                u32::try_from(edge_index).ok()?,
                            )?,
                        },
                        LogicalChild::Edge(real_edge) => RawEdge {
                            source_original: source,
                            target_original: target,
                            real_edge,
                            neighbor_raw_node: INVALID,
                        },
                    });
                }
                if has_parent {
                    edges.push(RawEdge {
                        source_original: pole_b,
                        target_original: pole_a,
                        real_edge: INVALID,
                        neighbor_raw_node: raw_node.parent,
                    });
                }
            } else if node.kind == SP_KIND_PARALLEL {
                mapping.extend([pole_a, pole_b]);
                for (edge_index, child)
                    in children.iter().enumerate()
                {
                    edges.push(match child {
                        LogicalChild::Macro(_) => RawEdge {
                            source_original: pole_a,
                            target_original: pole_b,
                            real_edge: INVALID,
                            neighbor_raw_node: attachment_child(
                                raw_nodes,
                                attachments,
                                raw,
                                u32::try_from(edge_index).ok()?,
                            )?,
                        },
                        LogicalChild::Edge(real_edge) => RawEdge {
                            source_original: pole_a,
                            target_original: pole_b,
                            real_edge,
                            neighbor_raw_node: INVALID,
                        },
                    });
                }
                if has_parent {
                    edges.push(RawEdge {
                        source_original: pole_a,
                        target_original: pole_b,
                        real_edge: INVALID,
                        neighbor_raw_node: raw_node.parent,
                    });
                }
            } else {
                return None;
            }
        }
        RawRecipe::RootSeriesCycle { macro_id, pole } => {
            let node = result.macro_node(macro_id)?;
            let segments = root_series_cycle_segments(
                result,
                node,
                pole,
            )?;
            for segment in &segments {
                mapping.push(segment.source);
            }
            for (edge_index, segment)
                in segments.into_iter().enumerate()
            {
                edges.push(RawEdge {
                    source_original: segment.source,
                    target_original: segment.target,
                    real_edge: segment.real_edge,
                    neighbor_raw_node: if segment.macro_id.is_some() {
                        attachment_child(
                            raw_nodes,
                            attachments,
                            raw,
                            u32::try_from(edge_index).ok()?,
                        )?
                    } else {
                        INVALID
                    },
                });
            }
        }
        RawRecipe::RootTwoBranchCycle {
            macro_id,
            pole_a,
            pole_b,
        } => {
            let node = result.macro_node(macro_id)?;
            let children = macro_children(result, node)?;
            if children.len() != 2 {
                return None;
            }
            let first = branch_to_segments(
                result,
                children.get(0)?,
                pole_a,
                pole_b,
            )?;
            let second = branch_to_segments(
                result,
                children.get(1)?,
                pole_a,
                pole_b,
            )?;

            mapping.push(pole_a);
            for segment in &first {
                mapping.push(segment.target);
            }
            for segment in second.iter().rev() {
                mapping.push(segment.source);
            }
            if mapping.last().copied() != Some(pole_a) {
                return None;
            }
            mapping.pop();

            let first_len = first.len();
            for (edge_index, segment)
                in first.into_iter().enumerate()
            {
                edges.push(RawEdge {
                    source_original: segment.source,
                    target_original: segment.target,
                    real_edge: segment.real_edge,
                    neighbor_raw_node: if segment.macro_id.is_some() {
                        attachment_child(
                            raw_nodes,
                            attachments,
                            raw,
                            u32::try_from(edge_index).ok()?,
                        )?
                    } else {
                        INVALID
                    },
                });
            }
            for (offset, segment)
                in second.into_iter().rev().enumerate()
            {
                let edge_index = first_len.checked_add(offset)?;
                edges.push(RawEdge {
                    source_original: segment.target,
                    target_original: segment.source,
                    real_edge: segment.real_edge,
                    neighbor_raw_node: if segment.macro_id.is_some() {
                        attachment_child(
                            raw_nodes,
                            attachments,
                            raw,
                            u32::try_from(edge_index).ok()?,
                        )?
                    } else {
                        INVALID
                    },
                });
            }
        }
    }
    Some(())
}
