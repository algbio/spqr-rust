//! Walks the SPQR tree of a series parallel reduced block without building a full SpqrTree.
//! Builds one skeleton at a time in reused scratch space.

use crate::sp_compress::ffi::CompressAndWideSpqrResult as CompressAndSpqrResult;
use crate::sp_compress::wide::{
    child_as_edge, child_as_macro, child_is_macro, SP_KIND_PARALLEL,
    SP_KIND_SERIES,
};
use crate::INVALID;
use crate::wide::{NodeId, SpqrResult, SpqrNodeType};
const NO_EDGE: u64 = u64::MAX;
fn vertex32(v:u64)->Option<u32>{ u32::try_from(v).ok().filter(|&x|x!=INVALID) }
fn tree32(v:u64)->Option<u32>{if v==u64::MAX {Some(INVALID)}else{vertex32(v)}}
#[cfg(test)]
#[path="logical_plan64_tests.rs"]
mod tests;
use std::sync::atomic::Ordering;

#[path = "logical_members.rs"]
mod logical_members;
use logical_members::NormalizedMembers;

#[path = "native_rigid_reader64.rs"]
pub(crate) mod native_rigid_reader;





#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LogicalSkeletonEdge {
    pub source: u32,
    pub target: u32,
    pub real_edge: u64,
    pub neighbor_tree_node: u32,
    pub neighbor_edge_index: u32,
}

#[derive(Clone, Copy, Debug)]
enum RawRecipe {
    Core { core_node: u32 },
    // Checked when the tree is built. It fits in the fixed size node description, so no new column is needed
    LeafSeries { pole_a: u32, middle: u32, pole_b: u32, first: u64, second: u64 },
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
    real_edge: u64,
    neighbor_raw_node: u32,
}

#[derive(Clone, Copy, Debug)]
struct ChainSegment {
    source: u32,
    target: u32,
    real_edge: u64,
    macro_id: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
enum LogicalChild {
    Edge(u64),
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
struct LogicalChildren<'a>(&'a [crate::sp_compress::wide::ChildRef]);
impl<'a> LogicalChildren<'a> {
    fn len(self)->usize{self.0.len()}
    fn get(self,index:usize)->Option<LogicalChild>{self.0.get(index).copied().map(logical_wide_child)}
    fn iter(self)->impl Iterator<Item=LogicalChild>+'a{self.0.iter().copied().map(logical_wide_child)}
}
fn logical_wide_child(child:crate::sp_compress::wide::ChildRef)->LogicalChild{
    if child_is_macro(child){LogicalChild::Macro(child_as_macro(child))}
    else{LogicalChild::Edge(child_as_edge(child).0)}
}
struct WideBacking { value:CompressAndSpqrResult,endpoints:Vec<u64> }
impl std::ops::Deref for WideBacking{type Target=CompressAndSpqrResult;fn deref(&self)->&Self::Target{&self.value}}
impl std::ops::DerefMut for WideBacking{fn deref_mut(&mut self)->&mut Self::Target{&mut self.value}}
enum PlanBacking { Wide(Box<WideBacking>) }
impl PlanBacking {
    fn backing(&self)->&CompressAndSpqrResult{let Self::Wide(r)=self;r}
    fn stats(&self)->&crate::sp_compress::wide::CompressionStats{&self.backing().macro_tree.stats}
    fn input_endpoints(&self)->&[u64]{let Self::Wide(r)=self;&r.endpoints}
    fn endpoint_heap_bytes(&self)->u64{let Self::Wide(r)=self;vec_bytes(&r.endpoints)}
    fn input_edge_endpoints(&self,index:usize)->Option<[u32;2]>{let p=*self.input_endpoints().get(index)?;Some([p as u32,(p>>32) as u32])}
    fn core_spqr(&self)->Option<&SpqrResult>{self.backing().core_spqr.as_ref()}
    fn core_nodes(&self)->&[NodeId]{let r=self.backing();if r.core_node_inv.is_empty(){&r.macro_tree.core_nodes}else{&r.core_node_inv}}
    fn core_edge(&self,index:usize)->Option<LogicalCoreEdge>{let e=self.backing().macro_tree.core_edges.get(index)?;Some(LogicalCoreEdge{u:vertex32(e.u)?,v:vertex32(e.v)?,child:logical_wide_child(e.child)})}
    fn core_edge_count(&self)->usize{self.backing().macro_tree.core_edges.len()}
    fn macro_node(&self,id:u64)->Option<LogicalSpNode>{let n=self.backing().macro_tree.macros.get(usize::try_from(id).ok()?)?;Some(LogicalSpNode{kind:n.kind,left:vertex32(n.left)?,right:vertex32(n.right)?,children_offset:n.children_offset,children_count:n.children_count})}
    fn macro_children(&self,node:LogicalSpNode)->Option<LogicalChildren<'_>>{let b=usize::try_from(node.children_offset).ok()?;let e=b.checked_add(usize::try_from(node.children_count).ok()?)?;Some(LogicalChildren(self.backing().macro_tree.children.get(b..e)?))}
}

/// Scratch space for one worker. No tree data is copied into it.
#[derive(Default)]
pub struct LogicalSkeletonScratch {
    mapping: Vec<u32>,
    raw_edges: Vec<RawEdge>,
    edges: Vec<LogicalSkeletonEdge>,
}

impl LogicalSkeletonScratch {
    pub fn mapping(&self) -> &[u32] {
        &self.mapping
    }

    pub fn edges(&self) -> &[LogicalSkeletonEdge] {
        &self.edges
    }

    fn clear(&mut self) {
        self.mapping.clear();
        self.raw_edges.clear();
        self.edges.clear();
    }
}

// normalizing only swaps root and zero, and the swap undoes itself, so no arrays are needed
#[derive(Clone, Copy, Default)]
struct RootSwap {
    root: u32,
    len: usize,
}

impl RootSwap {
    fn get(&self, index: usize) -> Option<u32> {
        if index >= self.len { return None; }
        let node = u32::try_from(index).ok()?;
        Some(if node == 0 { self.root } else if node == self.root { 0 } else { node })
    }
}

pub struct LogicalPlan {
    result: PlanBacking,
    raw_nodes: Vec<RawNode>,
    attachments: Vec<Attachment>,
    old_to_precanonical: Vec<u32>,
    members: NormalizedMembers,
    final_to_precanonical: RootSwap,
    precanonical_to_final: RootSwap,
    node_types: Vec<u8>,
    node_parents: Vec<u32>,
    child_offsets: Vec<u32>,
    children: Vec<u32>,
    scratch_mapping: Vec<u32>,
    scratch_raw_edges: Vec<RawEdge>,
    scratch_edges: Vec<LogicalSkeletonEdge>,
    // twin indices belong to the tree, not to one skeleton, so build them once, on first use
    virtual_edge_to_parent: Vec<u32>,
    virtual_edge_from_parent: Vec<u32>,
    real_edge_in_s: Vec<u8>,
    real_incidences:u64,
}

fn vec_bytes<T>(v: &Vec<T>) -> u64 {
    (std::mem::size_of::<T>() * v.capacity()) as u64
}

fn spqr_result_heap_bytes(result: &SpqrResult) -> u64 {
    let t = &result.tree;
    vec_bytes(&t.node_types) + vec_bytes(&t.node_parents) + vec_bytes(&t.children_offsets)
        + vec_bytes(&t.children) + vec_bytes(&t.skeleton_offsets) + vec_bytes(&t.skeleton_edges)
        + vec_bytes(&t.node_mapping_offsets) + vec_bytes(&t.node_mapping)
        + vec_bytes(&t.skeleton_num_nodes) + vec_bytes(&t.edge_to_tree_node)
        + vec_bytes(&t.min_real_per_node) + vec_bytes(&result.self_loops)
}

impl LogicalPlan {
    /// Heap bytes kept by this plan, counted at capacity. Only used to pick the cheaper form.
    pub(crate) fn heap_bytes(&self) -> u64 {
        let r=self.result.backing(); let t=&r.macro_tree;
        let backing=std::mem::size_of::<WideBacking>() as u64+self.result.endpoint_heap_bytes()
            +vec_bytes(&t.macros)+vec_bytes(&t.children)+vec_bytes(&t.core_edges)
            +vec_bytes(&t.core_nodes)+vec_bytes(&t.input_endpoints)
            +r.core_spqr.as_ref().map_or(0,spqr_result_heap_bytes)+vec_bytes(&r.core_node_inv);
        std::mem::size_of::<Self>() as u64 + backing
            + vec_bytes(&self.raw_nodes) + vec_bytes(&self.attachments)
            + vec_bytes(&self.old_to_precanonical) + self.members.heap_bytes()
            + vec_bytes(&self.node_types) + vec_bytes(&self.node_parents)
            + vec_bytes(&self.child_offsets) + vec_bytes(&self.children)
            + vec_bytes(&self.scratch_mapping) + vec_bytes(&self.scratch_raw_edges)
            + vec_bytes(&self.scratch_edges) + vec_bytes(&self.virtual_edge_to_parent)
            + vec_bytes(&self.virtual_edge_from_parent) + vec_bytes(&self.real_edge_in_s)
    }

    // helper for one query, not a result. A series part right under a P node has the same poles
    pub(crate) fn native_macro_p_owners(&self, out: &mut [u32]) -> Option<()> {
        if out.len() != self.result.stats().macro_count as usize { return None; }
        out.fill(INVALID);
        for (raw_id, raw) in self.raw_nodes.iter().enumerate() {
            if raw.node_type != SpqrNodeType::P { continue; }
            let pre = *self.old_to_precanonical.get(raw_id)?;
            let owner = self.precanonical_to_final.get(pre as usize)?;
            let mut assign_series = |child| -> Option<()> {
                if let LogicalChild::Macro(id) = child {
                    if self.result.macro_node(id)?.kind == SP_KIND_SERIES {
                        *out.get_mut(usize::try_from(id).ok()?)? = owner;
                    }
                }
                Some(())
            };
            match raw.recipe {
                RawRecipe::Macro {macro_id, ..} => {
                    let m = self.result.macro_node(macro_id)?;
                    for child in macro_children(&self.result, m)?.iter() { assign_series(child)?; }
                    *out.get_mut(usize::try_from(macro_id).ok()?)? = owner;
                }
                RawRecipe::Core {core_node} => {
                    let core = &self.result.core_spqr()?.tree;
                    for e in core.skeleton_edges_slice(crate::wide::TreeNodeId(u64::from(core_node))) {
                        if e.real_edge.is_valid() { assign_series(self.result.core_edge(e.real_edge.idx())?.child)?; }
                    }
                }
                _ => return None,
            }
        }
        Some(())
    }
    pub(crate) fn native_wide_backing(&self) -> Option<&CompressAndSpqrResult> {
        match &self.result { PlanBacking::Wide(r) => Some(r) }
    }

    /// Frees the lookup from edges to their tree node, before readers are shared.
    /// Only for queries that use the tree alone, never when the full tree is exported.
    pub(crate) fn release_core_owner_index_for_consuming_query(&mut self) -> u64 {
        if !self.virtual_edge_to_parent.is_empty() || !self.virtual_edge_from_parent.is_empty() {
            return 0;
        }
        let core=match &mut self.result {PlanBacking::Wide(r)=>&mut r.core_spqr};
        let Some(core) = core else { return 0; };
        let Some(bytes) = core.tree.edge_to_tree_node.len()
            .checked_mul(std::mem::size_of::<crate::wide::TreeNodeId>()) else { return 0; };
        core.tree.edge_to_tree_node = Vec::new();
        bytes as u64
    }

    pub fn from_result(mut result:Box<CompressAndSpqrResult>)->Option<Self>{
        if result.macro_tree.stats.input_nodes>=u32::MAX as u64{return None;}
        // Keep only the mapping that core_nodes() uses. Dropping the other vector frees its memory
        if !result.core_node_inv.is_empty(){result.macro_tree.core_nodes=Vec::new();}
        // Only queries use this handle, and they never read the edge to tree node table
        if let Some(core)=&mut result.core_spqr {core.tree.edge_to_tree_node=Vec::new();}
        let endpoints=super::ffi_logical64::pack_endpoints(std::mem::take(&mut result.macro_tree.input_endpoints))?;
        Self::from_backing(PlanBacking::Wide(Box::new(WideBacking{value:*result,endpoints})))
    }
    pub(crate) fn input_counts(&self)->(u64,u64){(self.result.stats().input_nodes,self.result.stats().input_edges)}
    pub(crate) fn leaf_recipe64(&self,node:u32)->Option<(u32,u32,u32,u64,u64,u32,u32,u64)>{
        let pre=self.final_to_precanonical.get(node as usize)?;
        let(a,m,b,first,second,neighbor,twin)=self.leaf_triangle_recipe(node,pre)?;
        let virtual_id=if self.node_parents[node as usize]==neighbor{node}else if self.node_parents.get(neighbor as usize).copied()==Some(node){neighbor}else{return None;};
        Some((a,m,b,first,second,neighbor,twin,u64::from(virtual_id)))
    }

    fn from_backing(result: PlanBacking) -> Option<Self> {
        let (raw_nodes, attachments) = RawPlanBuilder::new(&result).build()?;
        if raw_nodes.is_empty() {
            return None;
        }

        // The sparse map also works for u64 edge ids. The dense form is kept when many nodes merge
        let normalized = normalize_raw_tree(&raw_nodes, true)?;
        let node_count = normalized.node_types.len();
        if node_count == 0 || node_count >= u32::MAX as usize {
            return None;
        }

        // min over groups equals min over their members, so keep only the winner
        let mut minimum_real_owner = (u64::MAX, u32::MAX);
        for (raw_index, &raw_node) in raw_nodes.iter().enumerate() {
            let pre_node = *normalized
                .old_to_precanonical
                .get(raw_index)? as usize;
            let local_min = raw_recipe_min_real_edge(&result, raw_node)?;
            if pre_node >= node_count { return None; }
            minimum_real_owner = minimum_real_owner.min((local_min, pre_node as u32));
        }

        let mut plan = Self {
            result,
            raw_nodes,
            attachments,
            old_to_precanonical: normalized.old_to_precanonical,
            members: normalized.members,
            final_to_precanonical: RootSwap::default(),
            precanonical_to_final: RootSwap::default(),
            node_types: normalized.node_types,
            node_parents: normalized.node_parents,
            child_offsets: Vec::new(),
            children: Vec::new(),
            scratch_mapping: Vec::new(),
            scratch_raw_edges: Vec::new(),
            scratch_edges: Vec::new(),
            virtual_edge_to_parent: Vec::new(),
            virtual_edge_from_parent: Vec::new(),
            real_edge_in_s: Vec::new(),
            real_incidences:0,
        };

        let original_root = plan
            .node_parents
            .iter()
            .enumerate()
            .filter_map(|(node, &parent)| (parent == INVALID).then_some(node as u32))
            .min()?;

        let canonical_root = if crate::CANONICALIZE_ROOT_ENABLED.load(Ordering::Relaxed) {
            minimum_real_owner.1
        } else { original_root };

        let rerooted_parents = reroot_tree(std::mem::take(&mut plan.node_parents), canonical_root)?;
        let (pre_child_offsets, pre_children) =
            children_from_parents(&rerooted_parents)?;
        plan.apply_root_zero_permutation(
            canonical_root,
            rerooted_parents,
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

    pub fn parent_edges(&self) -> &[u32] {
        &self.virtual_edge_to_parent
    }

    pub fn parent_twin_edges(&self) -> &[u32] {
        &self.virtual_edge_from_parent
    }

    pub fn real_edge_s_memberships(&self) -> &[u8] {
        &self.real_edge_in_s
    }
    pub(crate) fn real_incidences(&self)->u64{self.real_incidences}

    pub fn scratch_mapping(&self) -> &[u32] {
        &self.scratch_mapping
    }

    pub fn scratch_edges(&self) -> &[LogicalSkeletonEdge] {
        &self.scratch_edges
    }

    /// Builds the twin columns. Call it before sharing the compressed tree with readers.
    pub fn prepare_readers(&mut self) -> bool {
        if self.ensure_virtual_twin_indices().is_none() {
            return false;
        }
        // readers don't use this scratch. Free it before sharing
        self.scratch_mapping = Vec::new();
        self.scratch_raw_edges = Vec::new();
        self.scratch_edges = Vec::new();
        true
    }

    fn ensure_virtual_twin_indices(&mut self) -> Option<()> {
        let node_count = self.node_types.len();
        if self.virtual_edge_to_parent.len() == node_count
            && self.virtual_edge_from_parent.len() == node_count
        {
            return Some(());
        }
        if node_count == 0 {
            return None;
        }

        let final_node_count = u32::try_from(node_count).ok()?;
        let mut to_parent = vec![INVALID; node_count];
        let mut from_parent = vec![INVALID; node_count];
        let mut real_edge_in_s = vec![0u8; self.result.input_endpoints().len()];
        let mut virtual_incidences = 0usize;
        let mut real_incidences=0u64;

        // build twin indices straight from the stored node descriptions, and only edge ids and order are needed
        for final_node in 0..final_node_count {
            let pre_node = self.final_to_precanonical.get(final_node as usize)?;
            // an edge's two ends share an S node when its node is S, or a P next to an S
            let mut shared_s = self.node_types[final_node as usize] == 0;
            if self.node_types[final_node as usize] == 1 {
                let parent = self.node_parents[final_node as usize];
                shared_s |= parent != INVALID && self.node_types[parent as usize] == 0;
                let begin = self.child_offsets[final_node as usize] as usize;
                let end = self.child_offsets[final_node as usize + 1] as usize;
                shared_s |= self.children[begin..end].iter().any(|&v| self.node_types[v as usize] == 0);
            }
            #[cfg(test)] let mut direct = Vec::new();
            let mut local_count = 0u32;
            let mut visit = |real_edge: u64, neighbor_raw: u32| -> Option<()> {
                let neighbor_pre = if neighbor_raw == INVALID { INVALID }
                    else { *self.old_to_precanonical.get(neighbor_raw as usize)? };
                if (real_edge == NO_EDGE) == (neighbor_pre == INVALID) { return None; }
                if neighbor_pre == pre_node { return Some(()); }
                #[cfg(test)] direct.push((real_edge, neighbor_pre));
                let local_edge = local_count;
                local_count = local_count.checked_add(1)?;
                if real_edge != NO_EDGE {
                    real_incidences=real_incidences.checked_add(1)?;
                    *real_edge_in_s.get_mut(real_edge as usize)? = u8::from(shared_s);
                    return Some(());
                }
                let neighbor_final = self.precanonical_to_final.get(neighbor_pre as usize)?;
                virtual_incidences = virtual_incidences.checked_add(1)?;

                if *self.node_parents.get(final_node as usize)? == neighbor_final {
                    let slot = to_parent.get_mut(final_node as usize)?;
                    if *slot != INVALID {
                        return None;
                    }
                    *slot = local_edge;
                } else if *self.node_parents.get(neighbor_final as usize)? == final_node {
                    let slot = from_parent.get_mut(neighbor_final as usize)?;
                    if *slot != INVALID {
                        return None;
                    }
                    *slot = local_edge;
                } else {
                    return None;
                }
                Some(())
            };
            for &raw in self.members.get(pre_node as usize)? {
                visit_raw_recipe_edges(&self.result, &self.raw_nodes, &self.attachments, raw, &mut visit)?;
            }
            if local_count == 0 { return None; }
            #[cfg(test)] {
                self.materialize_precanonical_twin_order(pre_node)?;
                let reference: Vec<_> = self.scratch_edges.iter()
                    .map(|e| (e.real_edge, e.neighbor_tree_node)).collect();
                assert_eq!(direct, reference, "direct macro incidence order");
            }
        }

        let expected_incidences = node_count.checked_sub(1)?.checked_mul(2)?;
        if virtual_incidences != expected_incidences {
            return None;
        }

        let mut roots = 0usize;
        for node in 0..node_count {
            let parent = *self.node_parents.get(node)?;
            if parent == INVALID {
                roots = roots.checked_add(1)?;
                if u32::try_from(node).ok()? != self.root()
                    || to_parent[node] != INVALID
                    || from_parent[node] != INVALID
                {
                    return None;
                }
            } else if parent as usize >= node_count
                || to_parent[node] == INVALID
                || from_parent[node] == INVALID
            {
                return None;
            }
        }
        if roots != 1 {
            return None;
        }

        self.virtual_edge_to_parent = to_parent;
        self.virtual_edge_from_parent = from_parent;
        self.real_edge_in_s = real_edge_in_s;
        self.real_incidences=real_incidences;
        self.scratch_mapping.clear();
        self.scratch_raw_edges.clear();
        self.scratch_edges.clear();
        Some(())
    }

    pub fn materialize_skeleton(&mut self, final_node: u32) -> bool {
        if final_node as usize >= self.node_types.len()
            || self.ensure_virtual_twin_indices().is_none()
        {
            return false;
        }
        let Some(pre_node) = self.final_to_precanonical.get(final_node as usize)
        else {
            return false;
        };
        if self.materialize_precanonical(pre_node).is_none() {
            return false;
        }

        Self::canonicalize_skeleton_edges(
            final_node,
            &self.node_parents,
            &self.precanonical_to_final,
            &self.virtual_edge_to_parent,
            &self.virtual_edge_from_parent,
            &mut self.scratch_edges,
        )
    }

    /// Builds a skeleton using only the plan and the worker's scratch.
    /// Call `prepare_readers` before sharing the plan across threads.
    pub fn materialize_skeleton_into(
        &self,
        final_node: u32,
        scratch: &mut LogicalSkeletonScratch,
    ) -> bool {
        scratch.clear();
        let node_count = self.node_types.len();
        if final_node as usize >= node_count
            || self.virtual_edge_to_parent.len() != node_count
            || self.virtual_edge_from_parent.len() != node_count
        {
            return false;
        }
        let Some(pre_node) = self.final_to_precanonical.get(final_node as usize)
        else {
            return false;
        };
        if self.materialize_leaf_triangle(final_node, pre_node, scratch) {
            return true;
        }
        if self.materialize_rigid_core(final_node, pre_node, scratch).is_some() {
            #[cfg(test)] {
                let mut reference = LogicalSkeletonScratch::default();
                assert!(Self::materialize_precanonical_impl(
                    &self.result, &self.raw_nodes, &self.attachments,
                    &self.old_to_precanonical, &self.members,
                    pre_node, &mut reference.mapping, &mut reference.raw_edges,
                    &mut reference.edges).is_some());
                assert!(Self::canonicalize_skeleton_edges(final_node,
                    &self.node_parents, &self.precanonical_to_final,
                    &self.virtual_edge_to_parent, &self.virtual_edge_from_parent,
                    &mut reference.edges));
                assert_eq!(scratch.mapping, reference.mapping);
                assert_eq!(scratch.edges, reference.edges);
                assert!(scratch.raw_edges.is_empty());
            }
            return true;
        }
        if self.materialize_parallel_macro(final_node, pre_node, scratch).is_some() {
            // test builds also check against the reference, but production does not
            #[cfg(test)] {
                let mut reference = LogicalSkeletonScratch::default();
                assert!(Self::materialize_precanonical_impl(
                    &self.result, &self.raw_nodes, &self.attachments,
                    &self.old_to_precanonical, &self.members,
                    pre_node, &mut reference.mapping, &mut reference.raw_edges,
                    &mut reference.edges).is_some());
                assert!(Self::canonicalize_skeleton_edges(final_node,
                    &self.node_parents, &self.precanonical_to_final,
                    &self.virtual_edge_to_parent, &self.virtual_edge_from_parent,
                    &mut reference.edges));
                assert_eq!(scratch.mapping, reference.mapping);
                assert_eq!(scratch.edges, reference.edges);
                assert_eq!(self.parallel_poles(final_node).as_ref().map(|v| &v[..]),
                           Some(reference.mapping.as_slice()));
            }
            return true;
        }
        let valid = Self::materialize_precanonical_impl(
            &self.result,
            &self.raw_nodes,
            &self.attachments,
            &self.old_to_precanonical,
            &self.members,
            pre_node,
            &mut scratch.mapping,
            &mut scratch.raw_edges,
            &mut scratch.edges,
        ).is_some() && Self::canonicalize_skeleton_edges(
            final_node,
            &self.node_parents,
            &self.precanonical_to_final,
            &self.virtual_edge_to_parent,
            &self.virtual_edge_from_parent,
            &mut scratch.edges,
        );
        if !valid {
            scratch.clear();
        }
        valid
    }

    /// Numbers the cycle of one ordered series part, for queries only. Vertices follow the stored chain.
    pub fn materialize_series_cycle_into(
        &self, final_node: u32, scratch: &mut LogicalSkeletonScratch,
    ) -> bool {
        scratch.clear();
        let build = |scratch: &mut LogicalSkeletonScratch| -> Option<()> {
            if self.node_types.get(final_node as usize).copied()? != crate::ffi::SPQR_NODE_TYPE_S
                || self.virtual_edge_to_parent.len() != self.node_types.len()
                || self.virtual_edge_from_parent.len() != self.node_types.len() { return None; }
            let pre = self.final_to_precanonical.get(final_node as usize)?;
            let raw = self.members.single(pre as usize)?;
            let recipe = *self.raw_nodes.get(raw as usize)?;
            let (macro_id, start, finish, parent) = match recipe.recipe {
                RawRecipe::Macro { macro_id, pole_a, pole_b, has_parent: true } =>
                    (macro_id,pole_a,pole_b,Some(recipe.parent)),
                RawRecipe::RootSeriesCycle { macro_id, pole } => (macro_id,pole,pole,None),
                _ => return None,
            };
            let node = self.result.macro_node(macro_id)?;
            if node.kind != SP_KIND_SERIES { return None; }
            let children = macro_children(&self.result,node)?;
            let count = children.len().checked_add(usize::from(parent.is_some()))?;
            if count < 3 || count > u32::MAX as usize { return None; }
            let forward = parent.is_none() || (start == node.left && finish == node.right);
            if !forward && !(start == node.right && finish == node.left) { return None; }
            let mut current = start;
            let mut attachment = 0usize;
            for i in 0..children.len() {
                scratch.mapping.push(current);
                let child = children.get(if forward { i } else { children.len()-1-i })?;
                let (a,b) = child_endpoints(&self.result,child)?;
                let next = if a == current { b } else if b == current { a } else { return None; };
                let (real_edge,neighbor_raw) = match child {
                    LogicalChild::Edge(real) => (real,INVALID),
                    LogicalChild::Macro(_) => (NO_EDGE,attachment_child(&self.raw_nodes,
                        &self.attachments,raw,u32::try_from(i).ok()?,&mut attachment)?),
                };
                let neighbor = if neighbor_raw == INVALID { INVALID }
                    else { *self.old_to_precanonical.get(neighbor_raw as usize)? };
                if neighbor == pre || (real_edge == NO_EDGE) == (neighbor == INVALID) { return None; }
                let to = if i+1 == count { 0 } else { i as u32+1 };
                scratch.edges.push(LogicalSkeletonEdge { source:(i as u32).min(to),
                    target:(i as u32).max(to),real_edge,neighbor_tree_node:neighbor,
                    neighbor_edge_index:INVALID });
                current=next;
            }
            if current != finish { return None; }
            if let Some(parent_raw) = parent {
                scratch.mapping.push(current);
                let neighbor = *self.old_to_precanonical.get(parent_raw as usize)?;
                if neighbor == pre || neighbor == INVALID { return None; }
                scratch.edges.push(LogicalSkeletonEdge { source:0,target:count as u32-1,
                    real_edge:NO_EDGE,neighbor_tree_node:neighbor,neighbor_edge_index:INVALID });
            }
            if scratch.mapping.len() != count || scratch.edges.len() != count { return None; }
            // check cycle vertices are distinct without sorting, and sparse big ids fall back
            if count <= 16 {
                for i in 0..count {
                    if scratch.mapping[..i].contains(&scratch.mapping[i]) { return None; }
                }
            } else {
                let low = *scratch.mapping.iter().min()?;
                let high = *scratch.mapping.iter().max()?;
                let span = u64::from(high)-u64::from(low)+1;
                if span > (count as u64).checked_mul(64)? { return None; }
                let mut seen=vec![0u64;usize::try_from((span+63)/64).ok()?];
                for &vertex in &scratch.mapping {
                    let index=(vertex-low) as usize;
                    let mask=1u64 << (index%64);
                    let word=seen.get_mut(index/64)?;
                    if *word & mask != 0 { return None; }
                    *word |= mask;
                }
            }
            Self::canonicalize_skeleton_edges(final_node,&self.node_parents,
                &self.precanonical_to_final,&self.virtual_edge_to_parent,
                &self.virtual_edge_from_parent,&mut scratch.edges).then_some(())
        };
        if build(scratch).is_none() { scratch.clear(); return false; }
        #[cfg(test)] {
            let mut reference=LogicalSkeletonScratch::default();
            assert!(self.materialize_skeleton_into(final_node,&mut reference));
            assert_eq!(scratch.mapping.len(),reference.mapping.len());
            assert_eq!(scratch.edges.len(),reference.edges.len());
            for (actual,expected) in scratch.edges.iter().zip(&reference.edges) {
                let mut a=[scratch.mapping[actual.source as usize],scratch.mapping[actual.target as usize]];
                let mut b=[reference.mapping[expected.source as usize],reference.mapping[expected.target as usize]];
                a.sort_unstable(); b.sort_unstable(); assert_eq!(a,b);
                assert_eq!((actual.real_edge,actual.neighbor_tree_node,actual.neighbor_edge_index),
                           (expected.real_edge,expected.neighbor_tree_node,expected.neighbor_edge_index));
            }
            assert!(scratch.raw_edges.is_empty());
        }
        true
    }

    // R nodes are never merged, so map their local ends once and stream the edges
    fn materialize_rigid_core(
        &self, final_node: u32, pre_node: u32, scratch: &mut LogicalSkeletonScratch,
    ) -> Option<()> {
        if self.node_types.get(final_node as usize).copied()? != crate::ffi::SPQR_NODE_TYPE_R {
            return None;
        }
        let raw = self.members.single(pre_node as usize)?;
        let raw_node = self.raw_nodes.get(raw as usize)?;
        let RawRecipe::Core { core_node } = raw_node.recipe else { return None; };
        let core = &self.result.core_spqr()?.tree;
        let tree_node = crate::wide::TreeNodeId(u64::from(core_node));
        let core_mapping = core.node_mapping_slice(tree_node);
        let inverse = self.result.core_nodes();
        scratch.mapping.clear();
        scratch.edges.clear();
        for &local in core_mapping {
            scratch.mapping.push(vertex32(inverse.get(local.idx())?.0)?);
        }
        if scratch.mapping.is_empty() { return None; }
        let mut local_to_sorted = Vec::<u32>::new();
        if !scratch.mapping.windows(2).all(|pair| pair[0] < pair[1]) {
            // sort vertices, never edges, so local edge numbers match the generic builder
            let mut order: Vec<u32> = (0..u32::try_from(core_mapping.len()).ok()?).collect();
            order.sort_unstable_by_key(|&local| scratch.mapping[local as usize]);
            local_to_sorted.resize(core_mapping.len(), INVALID);
            let mut previous = None;
            for (rank, &local) in order.iter().enumerate() {
                let original = vertex32(inverse.get(core_mapping.get(local as usize)?.idx())?.0)?;
                if previous == Some(original) { return None; }
                scratch.mapping[rank] = original;
                local_to_sorted[local as usize] = u32::try_from(rank).ok()?;
                previous = Some(original);
            }
        }
        let project = |local: usize| -> Option<u32> {
            if local >= core_mapping.len() { return None; }
            if local_to_sorted.is_empty() { u32::try_from(local).ok() }
            else { local_to_sorted.get(local).copied() }
        };
        let mut next_attachment = 0usize;
        for (index, edge) in core.skeleton_edges_slice(tree_node).iter().enumerate() {
            let (real_edge, neighbor_raw) = if edge.real_edge.is_valid() {
                match self.result.core_edge(edge.real_edge.idx())?.child {
                    LogicalChild::Edge(real) => (real, INVALID),
                    LogicalChild::Macro(_) => (NO_EDGE, attachment_child(
                        &self.raw_nodes, &self.attachments, raw,
                        u32::try_from(index).ok()?, &mut next_attachment)?),
                }
            } else {
                if !edge.twin_tree_node.is_valid() { return None; }
                (NO_EDGE, tree32(edge.twin_tree_node.0)?)
            };
            let neighbor = if neighbor_raw == INVALID { INVALID }
                else { *self.old_to_precanonical.get(neighbor_raw as usize)? };
            if (real_edge == NO_EDGE) == (neighbor == INVALID) || neighbor == pre_node {
                return None;
            }
            let a = project(edge.src.idx())?;
            let b = project(edge.dst.idx())?;
            scratch.edges.push(LogicalSkeletonEdge {
                source: a.min(b), target: a.max(b), real_edge,
                neighbor_tree_node: neighbor, neighbor_edge_index: INVALID,
            });
        }
        if scratch.edges.is_empty() { return None; }
        Self::canonicalize_skeleton_edges(final_node, &self.node_parents,
            &self.precanonical_to_final, &self.virtual_edge_to_parent,
            &self.virtual_edge_from_parent, &mut scratch.edges).then_some(())
    }

    // The common S leaf is two input edges plus its parent edge. Decode it straight into scratch
    fn materialize_leaf_triangle(
        &self, final_node: u32, pre_node: u32, scratch: &mut LogicalSkeletonScratch,
    ) -> bool {
        let Some((pole_a, middle, pole_b, first, second, neighbor, twin)) =
            self.leaf_triangle_recipe(final_node, pre_node) else { return false; };
        let mut mapping = [pole_a, middle, pole_b];
        mapping.sort_unstable();
        scratch.mapping.extend(mapping);
        let local = |x| u32::from(mapping[0] < x) + u32::from(mapping[1] < x);
        let a = local(pole_a); let m = local(middle); let b = local(pole_b);
        scratch.edges.extend([
            LogicalSkeletonEdge { source: a.min(m), target: a.max(m), real_edge: first,
                neighbor_tree_node: INVALID, neighbor_edge_index: INVALID },
            LogicalSkeletonEdge { source: m.min(b), target: m.max(b), real_edge: second,
                neighbor_tree_node: INVALID, neighbor_edge_index: INVALID },
            LogicalSkeletonEdge { source: a.min(b), target: a.max(b), real_edge: NO_EDGE,
                neighbor_tree_node: neighbor, neighbor_edge_index: twin },
        ]);
        true
    }

    // A P node has two poles, so stream its edges straight into scratch without extra vectors
    fn materialize_parallel_macro(
        &self, final_node: u32, pre_node: u32, scratch: &mut LogicalSkeletonScratch,
    ) -> Option<()> {
        if self.node_types.get(final_node as usize).copied()? != crate::ffi::SPQR_NODE_TYPE_P {
            return None;
        }
        let members = self.members.get(pre_node as usize)?;
        if members.is_empty() { return None; }
        let mut poles = None;
        let mut check_poles = |a: u32, b: u32| -> Option<()> {
            if a == b { return None; }
            let pair = [a.min(b), a.max(b)];
            match poles {
                Some(previous) if previous != pair => return None,
                None => poles = Some(pair),
                _ => {},
            }
            Some(())
        };
        let mut append = |real_edge, neighbor_raw: u32| -> Option<()> {
            let neighbor_pre = if neighbor_raw == INVALID { INVALID }
                else { *self.old_to_precanonical.get(neighbor_raw as usize)? };
            if (real_edge == NO_EDGE) == (neighbor_pre == INVALID) { return None; }
            if neighbor_pre != pre_node {
                scratch.edges.push(LogicalSkeletonEdge {
                    source: 0, target: 1, real_edge,
                    neighbor_tree_node: neighbor_pre, neighbor_edge_index: INVALID,
                });
            }
            Some(())
        };
        for &raw in members {
            let raw_node = self.raw_nodes.get(raw as usize)?;
            if raw_node.node_type != SpqrNodeType::P { return None; }
            let mut next_attachment = 0usize;
            match raw_node.recipe {
                RawRecipe::Macro { macro_id, pole_a, pole_b, has_parent } => {
                    let node = self.result.macro_node(macro_id)?;
                    if node.kind != SP_KIND_PARALLEL { return None; }
                    check_poles(pole_a, pole_b)?;
                    for (i, child) in macro_children(&self.result, node)?.iter().enumerate() {
                        match child {
                            LogicalChild::Edge(edge) => append(edge, INVALID)?,
                            LogicalChild::Macro(_) => append(NO_EDGE, attachment_child(
                                &self.raw_nodes, &self.attachments, raw,
                                u32::try_from(i).ok()?, &mut next_attachment)?)?,
                        }
                    }
                    if has_parent { append(NO_EDGE, raw_node.parent)?; }
                }
                RawRecipe::Core { core_node } => {
                    let core = &self.result.core_spqr()?.tree;
                    let id = crate::wide::TreeNodeId(u64::from(core_node));
                    let mapping = core.node_mapping_slice(id);
                    if mapping.len() != 2 { return None; }
                    let inverse = self.result.core_nodes();
                    check_poles(vertex32(inverse.get(mapping[0].idx())?.0)?,
                                vertex32(inverse.get(mapping[1].idx())?.0)?)?;
                    for (i, edge) in core.skeleton_edges_slice(id).iter().enumerate() {
                        if edge.src.idx() >= 2 || edge.dst.idx() >= 2 || edge.src == edge.dst {
                            return None;
                        }
                        if edge.real_edge.is_valid() {
                            match self.result.core_edge(edge.real_edge.idx())?.child {
                                LogicalChild::Edge(real) => append(real, INVALID)?,
                                LogicalChild::Macro(_) => append(NO_EDGE, attachment_child(
                                    &self.raw_nodes, &self.attachments, raw,
                                    u32::try_from(i).ok()?, &mut next_attachment)?)?,
                            }
                        } else {
                            if !edge.twin_tree_node.is_valid() { return None; }
                            append(NO_EDGE, tree32(edge.twin_tree_node.0)?)?;
                        }
                    }
                }
                _ => return None,
            }
        }
        scratch.mapping.extend(poles?);
        Self::canonicalize_skeleton_edges(
            final_node, &self.node_parents, &self.precanonical_to_final,
            &self.virtual_edge_to_parent, &self.virtual_edge_from_parent,
            &mut scratch.edges).then_some(())
    }

    /// Returns the poles of a P node without decoding its branches. The first recipe has them sorted.
    pub fn parallel_poles(&self, final_node: u32) -> Option<[u32; 2]> {
        if self.node_types.get(final_node as usize).copied()? != crate::ffi::SPQR_NODE_TYPE_P {
            return None;
        }
        let pre = self.final_to_precanonical.get(final_node as usize)? as usize;
        let raw = self.raw_nodes.get(*self.members.get(pre)?.first()? as usize)?;
        let (a, b) = match raw.recipe {
            RawRecipe::Macro { pole_a, pole_b, .. } => (pole_a, pole_b),
            RawRecipe::Core { core_node } => {
                let core = &self.result.core_spqr()?.tree;
                let mapping = core.node_mapping_slice(crate::wide::TreeNodeId(u64::from(core_node)));
                if mapping.len() != 2 { return None; }
                let inverse = self.result.core_nodes();
                (vertex32(inverse.get(mapping[0].idx())?.0)?, vertex32(inverse.get(mapping[1].idx())?.0)?)
            }
            _ => return None,
        };
        if a == b { return None; }
        Some([a.min(b), a.max(b)])
    }

    /// Fixed size description of an S leaf with three edges, with no allocation.
    /// The vertices are in cycle order, and edge numbers match the generic skeleton.


    fn leaf_triangle_recipe(&self, final_node: u32, pre_node: u32) -> Option<(u32,u32,u32,u64,u64,u32,u32)> {
        if self.node_types.get(final_node as usize).copied()? != crate::ffi::SPQR_NODE_TYPE_S {
            return None;
        }
        let raw = self.members.single(pre_node as usize)?;
        let raw_node = self.raw_nodes.get(raw as usize)?;
        if let RawRecipe::LeafSeries { pole_a, middle, pole_b, first, second } = raw_node.recipe {
            // a single leaf has only one neighbor, its parent, so read it directly
            if raw_node.attachment_count == 0 {
                let parent = *self.node_parents.get(final_node as usize)?;
                let (neighbor, twin) = if parent != INVALID {
                    (parent, *self.virtual_edge_from_parent.get(final_node as usize)?)
                } else {
                    let begin = *self.child_offsets.get(final_node as usize)? as usize;
                    let end = *self.child_offsets.get(final_node as usize + 1)? as usize;
                    if end != begin.checked_add(1)? { return None; }
                    let child = *self.children.get(begin)?;
                    if self.node_parents.get(child as usize).copied() != Some(final_node) { return None; }
                    (child, *self.virtual_edge_to_parent.get(child as usize)?)
                };
                #[cfg(test)] {
                    let old_pre = *self.old_to_precanonical.get(raw_node.parent as usize)?;
                    assert_eq!(Some(neighbor), self.precanonical_to_final.get(old_pre as usize));
                }
                return (neighbor != final_node && twin != INVALID)
                    .then_some((pole_a, middle, pole_b, first, second, neighbor, twin));
            }
            let &neighbor_pre = self.old_to_precanonical.get(raw_node.parent as usize)?;
            let neighbor = self.precanonical_to_final.get(neighbor_pre as usize)?;
            let twin = if self.node_parents.get(final_node as usize).copied() == Some(neighbor) {
                *self.virtual_edge_from_parent.get(final_node as usize)?
            } else if self.node_parents.get(neighbor as usize).copied() == Some(final_node) {
                *self.virtual_edge_to_parent.get(neighbor as usize)?
            } else { return None; };
            return (neighbor != final_node && twin != INVALID)
                .then_some((pole_a, middle, pole_b, first, second, neighbor, twin));
        }
        let RawRecipe::Macro { macro_id, pole_a, pole_b, has_parent: true } = raw_node.recipe
            else { return None; };
        let node = self.result.macro_node(macro_id)?;
        if node.kind != SP_KIND_SERIES || node.children_count != 2 || pole_a == pole_b {
            return None;
        }
        let children = macro_children(&self.result, node)?;
        let forward = pole_a == node.left && pole_b == node.right;
        if !forward && !(pole_a == node.right && pole_b == node.left) { return None; }
        let LogicalChild::Edge(first) = children.get(if forward { 0 } else { 1 })? else { return None; };
        let LogicalChild::Edge(second) = children.get(if forward { 1 } else { 0 })? else { return None; };
        let [u, v] = self.result.input_edge_endpoints(first as usize)?;
        let middle = if u == pole_a { v } else if v == pole_a { u } else { return None; };
        if middle == pole_a || middle == pole_b { return None; }
        let ends = self.result.input_edge_endpoints(second as usize)?;
        if ends != [middle, pole_b] && ends != [pole_b, middle] { return None; }
        let &neighbor_pre = self.old_to_precanonical.get(raw_node.parent as usize)?;
        let neighbor = self.precanonical_to_final.get(neighbor_pre as usize)?;
        if neighbor == final_node { return None; }
        let twin = if self.node_parents[final_node as usize] == neighbor {
            self.virtual_edge_from_parent[final_node as usize]
        } else if self.node_parents.get(neighbor as usize).copied() == Some(final_node) {
            self.virtual_edge_to_parent[neighbor as usize]
        } else { return None; };
        if twin == INVALID { return None; }
        Some((pole_a, middle, pole_b, first, second, neighbor, twin))
    }

    /// Three edge P node from one series parallel group. Each edge is (neighbor, twin) or (INVALID, input id).
    /// The byte is 1 + the parent edge index (4 = root).


    fn canonicalize_skeleton_edges(
        final_node: u32,
        parents: &[u32],
        precanonical_to_final: &RootSwap,
        to_parent: &[u32],
        from_parent: &[u32],
        edges: &mut [LogicalSkeletonEdge],
    ) -> bool {
        let final_parent = parents[final_node as usize];

        for edge in edges {
            let neighbor_pre = edge.neighbor_tree_node;
            if neighbor_pre == INVALID {
                edge.neighbor_edge_index = INVALID;
                continue;
            }
            let Some(neighbor_final) =
                precanonical_to_final.get(neighbor_pre as usize)
            else {
                return false;
            };

            let reciprocal = if final_parent == neighbor_final {
                from_parent[final_node as usize]
            } else if parents.get(neighbor_final as usize).copied()
                == Some(final_node)
            {
                to_parent[neighbor_final as usize]
            } else {
                return false;
            };
            if reciprocal == INVALID {
                return false;
            }
            edge.neighbor_tree_node = neighbor_final;
            edge.neighbor_edge_index = reciprocal;
        }
        true
    }

    fn apply_root_zero_permutation(
        &mut self,
        root: u32,
        mut pre_parents: Vec<u32>,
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
        let permute = |node: u32| -> u32 {
            if node == 0 {
                root
            } else if node == root {
                0
            } else {
                node
            }
        };

        self.final_to_precanonical = RootSwap { root, len: n };
        self.precanonical_to_final = self.final_to_precanonical;
        self.node_types.swap(0, root as usize);
        pre_parents.swap(0, root as usize);
        for parent in &mut pre_parents {
            if *parent != INVALID { *parent = permute(*parent); }
        }
        self.node_parents = pre_parents;
        self.child_offsets.clear();
        self.child_offsets.reserve(n + 1);
        self.children.clear();
        self.children.reserve(pre_children.len());
        self.child_offsets.push(0);

        for final_node in 0..n as u32 {
            let pre_node = permute(final_node);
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
        Self::materialize_precanonical_impl(
            &self.result,
            &self.raw_nodes,
            &self.attachments,
            &self.old_to_precanonical,
            &self.members,
            pre_node,
            &mut self.scratch_mapping,
            &mut self.scratch_raw_edges,
            &mut self.scratch_edges,
        )
    }

    #[cfg(test)]
    fn materialize_precanonical_twin_order(&mut self, pre_node: u32) -> Option<()> {
        let members = self.members.get(pre_node as usize)?;
        if members.is_empty() { return None; }
        self.scratch_mapping.clear();
        self.scratch_raw_edges.clear();
        self.scratch_edges.clear();
        for &raw in members {
            emit_raw_recipe(
                &self.result, &self.raw_nodes, &self.attachments,
                raw, &mut self.scratch_mapping,
                &mut self.scratch_raw_edges,
            )?;
        }
        if self.scratch_mapping.is_empty() {
            return None;
        }
        for edge in &self.scratch_raw_edges {
            let neighbor_pre = if edge.neighbor_raw_node == INVALID {
                INVALID
            } else {
                *self.old_to_precanonical.get(edge.neighbor_raw_node as usize)?
            };
            if (edge.real_edge == NO_EDGE) == (neighbor_pre == INVALID) {
                return None;
            }
            if neighbor_pre != pre_node {
                self.scratch_edges.push(LogicalSkeletonEdge {
                    source: 0,
                    target: 0,
                    real_edge: edge.real_edge,
                    neighbor_tree_node: neighbor_pre,
                    neighbor_edge_index: INVALID,
                });
            }
        }
        (!self.scratch_edges.is_empty()).then_some(())
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_precanonical_impl(
        result: &PlanBacking,
        raw_nodes: &[RawNode],
        attachments: &[Attachment],
        old_to_precanonical: &[u32],
        membership: &NormalizedMembers,
        pre_node: u32,
        mapping: &mut Vec<u32>,
        raw_edges: &mut Vec<RawEdge>,
        output_edges: &mut Vec<LogicalSkeletonEdge>,
    ) -> Option<()> {
        let members = membership.get(pre_node as usize)?;
        if members.is_empty() { return None; }
        mapping.clear();
        raw_edges.clear();
        output_edges.clear();

        for &raw in members {
            emit_raw_recipe(
                result,
                raw_nodes,
                attachments,
                raw,
                mapping,
                raw_edges,
            )?;
        }

        mapping.sort_unstable();
        mapping.dedup();
        if mapping.is_empty() {
            return None;
        }

        // giant R skeletons use a direct table instead of two binary searches per edge,
        // but only if it costs at most four words per vertex
        let first = mapping[0];
        let span = (*mapping.last()? as u64 + 1).checked_sub(first as u64)?;
        let inverse = if mapping.len() >= 4096 && span <= mapping.len() as u64 * 4 {
            let mut inverse = vec![INVALID; usize::try_from(span).ok()?];
            for (local, &original) in mapping.iter().enumerate() {
                inverse[(original - first) as usize] = u32::try_from(local).ok()?;
            }
            inverse
        } else {
            Vec::new()
        };
        let project = |original: u32| -> Option<u32> {
            if inverse.is_empty() {
                u32::try_from(mapping.binary_search(&original).ok()?).ok()
            } else {
                let offset = original.checked_sub(first)? as usize;
                let local = *inverse.get(offset)?;
                (local != INVALID).then_some(local)
            }
        };

        for edge in raw_edges.iter().copied() {
            let neighbor_pre = if edge.neighbor_raw_node == INVALID {
                INVALID
            } else {
                *old_to_precanonical.get(edge.neighbor_raw_node as usize)?
            };
            if (edge.real_edge == NO_EDGE) == (neighbor_pre == INVALID) {
                return None;
            }
            if neighbor_pre == pre_node {
                continue;
            }
            let mut source = project(edge.source_original)?;
            let mut target = project(edge.target_original)?;
            if source > target {
                std::mem::swap(&mut source, &mut target);
            }
            output_edges.push(LogicalSkeletonEdge {
                source,
                target,
                real_edge: edge.real_edge,
                neighbor_tree_node: neighbor_pre,
                neighbor_edge_index: INVALID,
            });
        }
        (!output_edges.is_empty()).then_some(())
    }

}

struct NormalizedTree {
    old_to_precanonical: Vec<u32>,
    members: NormalizedMembers,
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

fn normalize_raw_tree(raw_nodes: &[RawNode], compact_members: bool) -> Option<NormalizedTree> {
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

    for node in 0..n as u32 {
        find(&mut union, node);
    }
    // find already pointed every visited node at its root
    let representative = union;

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
    let sparse = if compact_members {
        NormalizedMembers::sparse(&representative, &old_to_precanonical, group_count)
    } else { None };
    let members = if let Some(sparse) = sparse { sparse } else {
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
    NormalizedMembers::dense(member_offsets, members)?
    };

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
        || members.len() != node_types.len()
    {
        return None;
    }
    Some(NormalizedTree {
        old_to_precanonical,
        members,
        node_types,
        node_parents,
    })
}



fn reroot_tree(mut parents: Vec<u32>, root: u32) -> Option<Vec<u32>> {
    let n = parents.len();
    if root as usize >= n {
        return None;
    }
    let mut roots = 0usize;
    for (node, &parent) in parents.iter().enumerate() {
        if parent == INVALID {
            roots += 1;
            continue;
        }
        if parent as usize >= n || parent as usize == node {
            return None;
        }
    }
    if roots != 1 { return None; }
    // check the parent graph is connected with no cycles, and each node is seen at most twice
    let mut state = vec![0u8; n];
    for start in 0..n as u32 {
        if state[start as usize] != 0 { continue; }
        let mut node = start;
        while node != INVALID && state[node as usize] == 0 {
            state[node as usize] = 1;
            node = parents[node as usize];
        }
        if node != INVALID && state[node as usize] == 1 { return None; }
        node = start;
        while node != INVALID && state[node as usize] == 1 {
            state[node as usize] = 2;
            node = parents[node as usize];
        }
    }
    // Only the parent links on this path to the root flip, so reuse the column
    let mut previous = INVALID;
    let mut node = root;
    while node != INVALID {
        let next = parents[node as usize];
        parents[node as usize] = previous;
        previous = node;
        node = next;
    }
    Some(parents)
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
            let tree_node = crate::wide::TreeNodeId(u64::from(core_node));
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
            if parent.is_valid() && parent.0 != u64::from(core_node) {
                self.raw_nodes[core_node as usize].parent = tree32(parent.0)?;
            }
        }

        for core_node in 0..core_len as u32 {
            let tree_node = crate::wide::TreeNodeId(u64::from(core_node));
            // End the shared borrow before adding the description of a series parallel part.
            // Copy one edge at a time, never a whole skeleton
            let edge_count=self.result.core_spqr()?.tree.skeleton_edges_slice(tree_node).len();
            let mut values = Vec::new();
            for edge_index in 0..edge_count {
                let edge=self.result.core_spqr()?.tree.skeleton_edges_slice(tree_node)[edge_index];
                if !edge.real_edge.is_valid() {
                    continue;
                }
                let compressed_edge = self.result.core_edge(edge.real_edge.idx())?;
                let LogicalChild::Macro(macro_id) = compressed_edge.child else {
                    continue;
                };
                let core_mapping=self.result.core_spqr()?.tree.node_mapping_slice(tree_node);
                let source_core = *core_mapping.get(edge.src.idx())?;
                let target_core = *core_mapping.get(edge.dst.idx())?;
                let (source, target) = {
                    let inverse = self.result.core_nodes();
                    (
                        vertex32(inverse.get(source_core.idx())?.0)?,
                        vertex32(inverse.get(target_core.idx())?.0)?,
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
        if has_parent && node.kind == SP_KIND_SERIES && node.children_count == 2 && pole_a != pole_b {
            let forward = pole_a == node.left && pole_b == node.right;
            let backward = pole_a == node.right && pole_b == node.left;
            if !forward && !backward { return None; }
            let children = macro_children(self.result, node)?;
            if let (LogicalChild::Edge(first), LogicalChild::Edge(second)) = (
                children.get(if forward { 0 } else { 1 })?,
                children.get(if forward { 1 } else { 0 })?,
            ) {
                let [u, v] = self.result.input_edge_endpoints(first as usize)?;
                let middle = if u == pole_a { v } else if v == pole_a { u } else { return None; };
                let ends = self.result.input_edge_endpoints(second as usize)?;
                if middle != pole_a && middle != pole_b &&
                    (ends == [middle, pole_b] || ends == [pole_b, middle]) {
                    let raw = self.add_raw(node_type, parent,
                        RawRecipe::LeafSeries { pole_a, middle, pole_b, first, second }, true)?;
                    self.finish_attachments(raw, Vec::new())?;
                    return Some(raw);
                }
            }
        }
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
            let endpoints = result.input_edge_endpoints(edge as usize)?;
            Some((endpoints[0], endpoints[1]))
        }
    }
}

fn accumulate_child_min_real_edge(minimum: &mut u64, child: LogicalChild) {
    if let LogicalChild::Edge(edge) = child {
        *minimum = (*minimum).min(edge);
    }
}

fn raw_recipe_min_real_edge(
    result: &PlanBacking,
    raw_node: RawNode,
) -> Option<u64> {
    let mut minimum = u64::MAX;
    match raw_node.recipe {
        RawRecipe::LeafSeries { first, second, .. } => {
            minimum = first.min(second);
        }
        RawRecipe::Core { core_node } => {
            let core = &result.core_spqr()?.tree;
            let tree_node = crate::wide::TreeNodeId(u64::from(core_node));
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
            real_edge: NO_EDGE,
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
                real_edge: NO_EDGE,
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
                LogicalChild::Macro(_) => NO_EDGE,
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
    next_attachment: &mut usize,
) -> Option<u32> {
    let node = *raw_nodes.get(raw as usize)?;
    let begin = node.attachment_begin as usize;
    let end = begin.checked_add(node.attachment_count as usize)?;
    let slice = attachments.get(begin..end)?;
    // attachments are used once, in order, so step forward instead of binary searching each edge
    let value = slice.get(*next_attachment)?;
    if value.edge_index != edge_index {
        return None;
    }
    *next_attachment += 1;
    Some(value.child_raw_node)
}

// stream only what the twin table needs. Endpoints are still checked, but no vectors are built
fn visit_raw_recipe_edges(
    result: &PlanBacking,
    raw_nodes: &[RawNode],
    attachments: &[Attachment],
    raw: u32,
    visit: &mut impl FnMut(u64, u32) -> Option<()>,
) -> Option<()> {
    let raw_node = *raw_nodes.get(raw as usize)?;
    let mut next_attachment = 0usize;
    match raw_node.recipe {
        RawRecipe::LeafSeries { first, second, .. } => {
            visit(first, INVALID)?;
            visit(second, INVALID)?;
            visit(NO_EDGE, raw_node.parent)?;
        }
        RawRecipe::Core { core_node } => {
            let core = &result.core_spqr()?.tree;
            let tree_node = crate::wide::TreeNodeId(u64::from(core_node));
            let mapping = core.node_mapping_slice(tree_node);
            let inverse = result.core_nodes();
            for &v in mapping { inverse.get(v.idx())?; }
            for (index, edge) in core.skeleton_edges_slice(tree_node).iter().enumerate() {
                mapping.get(edge.src.idx())?;
                mapping.get(edge.dst.idx())?;
                if edge.real_edge.is_valid() {
                    match result.core_edge(edge.real_edge.idx())?.child {
                        LogicalChild::Edge(real) => visit(real, INVALID)?,
                        LogicalChild::Macro(_) => visit(NO_EDGE, attachment_child(
                            raw_nodes, attachments, raw, u32::try_from(index).ok()?,
                            &mut next_attachment)?)?,
                    }
                } else {
                    if !edge.twin_tree_node.is_valid() { return None; }
                    visit(NO_EDGE, tree32(edge.twin_tree_node.0)?)?;
                }
            }
        }
        RawRecipe::Macro { macro_id, pole_a, pole_b, has_parent } => {
            let node = result.macro_node(macro_id)?;
            let children = macro_children(result, node)?;
            let series = node.kind == SP_KIND_SERIES;
            if !series && node.kind != SP_KIND_PARALLEL { return None; }
            let forward = pole_a == node.left && pole_b == node.right;
            if series && !forward && !(pole_a == node.right && pole_b == node.left) {
                return None;
            }
            let mut source = pole_a;
            for index in 0..children.len() {
                let child_index = if series && !forward { children.len() - 1 - index } else { index };
                let child = children.get(child_index)?;
                if series {
                    let (a,b) = child_endpoints(result, child)?;
                    source = if source == a { b } else if source == b { a } else { return None; };
                }
                match child {
                    LogicalChild::Edge(real) => visit(real, INVALID)?,
                    LogicalChild::Macro(_) => visit(NO_EDGE, attachment_child(
                        raw_nodes, attachments, raw, u32::try_from(index).ok()?,
                        &mut next_attachment)?)?,
                }
            }
            if series && source != pole_b { return None; }
            if has_parent { visit(NO_EDGE, raw_node.parent)?; }
        }
        RawRecipe::RootSeriesCycle { .. } | RawRecipe::RootTwoBranchCycle { .. } => {
            // These rare root cases can hold a whole branch, and they occur at most once
            let mut mapping = Vec::new();
            let mut edges = Vec::new();
            emit_raw_recipe(result, raw_nodes, attachments, raw, &mut mapping, &mut edges)?;
            if mapping.is_empty() { return None; }
            for edge in edges { visit(edge.real_edge, edge.neighbor_raw_node)?; }
        }
    }
    Some(())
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
    let mut next_attachment = 0usize;
    match raw_node.recipe {
        RawRecipe::LeafSeries { pole_a, middle, pole_b, first, second } => {
            mapping.extend([pole_a, middle, pole_b]);
            edges.extend([
                RawEdge { source_original: pole_a, target_original: middle,
                    real_edge: first, neighbor_raw_node: INVALID },
                RawEdge { source_original: middle, target_original: pole_b,
                    real_edge: second, neighbor_raw_node: INVALID },
                RawEdge { source_original: pole_b, target_original: pole_a,
                    real_edge: NO_EDGE, neighbor_raw_node: raw_node.parent },
            ]);
        }
        RawRecipe::Core { core_node } => {
            let core = &result.core_spqr()?.tree;
            let inverse = result.core_nodes();
            let tree_node = crate::wide::TreeNodeId(u64::from(core_node));
            let core_mapping = core.node_mapping_slice(tree_node);
            let mut original_mapping =
                Vec::with_capacity(core_mapping.len());
            for &core_local in core_mapping {
                let original = vertex32(inverse.get(core_local.idx())?.0)?;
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
                            real_edge: NO_EDGE,
                            neighbor_raw_node: attachment_child(
                                raw_nodes,
                                attachments,
                                raw,
                                u32::try_from(edge_index).ok()?,
                                &mut next_attachment,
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
                        real_edge: NO_EDGE,
                        neighbor_raw_node: tree32(edge.twin_tree_node.0)?,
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
                // Visit the merged node's children directly. Building a chain on each visit would waste memory
                let forward = pole_a == node.left && pole_b == node.right;
                let backward = pole_a == node.right && pole_b == node.left;
                if !forward && !backward { return None; }
                mapping.push(pole_a);
                let mut source = pole_a;
                for edge_index in 0..children.len() {
                    let child_index = if forward { edge_index }
                        else { children.len() - 1 - edge_index };
                    let child = children.get(child_index)?;
                    let (first, second) = child_endpoints(result, child)?;
                    let target = if first == source { second }
                        else if second == source { first }
                        else { return None; };
                    mapping.push(target);
                    edges.push(match child {
                        LogicalChild::Macro(_) => RawEdge {
                            source_original: source,
                            target_original: target,
                            real_edge: NO_EDGE,
                            neighbor_raw_node: attachment_child(
                                raw_nodes,
                                attachments,
                                raw,
                                u32::try_from(edge_index).ok()?,
                                &mut next_attachment,
                            )?,
                        },
                        LogicalChild::Edge(real_edge) => RawEdge {
                            source_original: source,
                            target_original: target,
                            real_edge,
                            neighbor_raw_node: INVALID,
                        },
                    });
                    source = target;
                }
                if source != pole_b { return None; }
                if has_parent {
                    edges.push(RawEdge {
                        source_original: pole_b,
                        target_original: pole_a,
                        real_edge: NO_EDGE,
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
                            real_edge: NO_EDGE,
                            neighbor_raw_node: attachment_child(
                                raw_nodes,
                                attachments,
                                raw,
                                u32::try_from(edge_index).ok()?,
                                &mut next_attachment,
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
                        real_edge: NO_EDGE,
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
                            &mut next_attachment,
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
                            &mut next_attachment,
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
                            &mut next_attachment,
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
