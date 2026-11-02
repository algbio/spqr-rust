//! Reads R nodes straight from the core SPQR result.
//! The query structure must stay alive while this reader is used.
use super::{LogicalPlan, RawRecipe, LogicalChild, INVALID, NO_EDGE, vertex32, tree32};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NativeRigidEdge {
    pub source: u32,
    pub target: u32,
    pub real_edge: u64,
    pub virtual_id: u64,
    pub twin_tree_node: u32,
    pub twin_edge_index: u32,
}

pub(crate) struct NativeRigidReader {
    pub(crate) mapping: Vec<u32>,
    pub(crate) edge_count: u32,
    final_node: u32,
    pre_node: u32,
    core_node: u32,
    attachment_begin: usize,
    native_to_sorted: Vec<u32>,
    attachment_bits: Vec<u64>,
    attachment_prefix: Vec<u32>,
}

impl NativeRigidReader {
    pub(crate) fn new(plan: &LogicalPlan, final_node: u32) -> Option<Self> {
        // The plan with 64 bit edges keeps its core tree, so R nodes read their edges from it
        if plan.node_types.get(final_node as usize).copied()?
                != crate::ffi::SPQR_NODE_TYPE_R
            || plan.virtual_edge_to_parent.len() != plan.node_types.len()
            || plan.virtual_edge_from_parent.len() != plan.node_types.len()
        { return None; }
        let pre_node=plan.final_to_precanonical.get(final_node as usize)?;
        let raw=plan.members.single(pre_node as usize)?;
        let recipe=plan.raw_nodes.get(raw as usize)?;
        let RawRecipe::Core { core_node }=recipe.recipe else { return None; };
        let tree=&plan.result.core_spqr()?.tree;
        let node=crate::wide::TreeNodeId(u64::from(core_node));
        let core_mapping=tree.node_mapping_slice(node);
        let edges=tree.skeleton_edges_slice(node);
        let edge_count=u32::try_from(edges.len()).ok()?;
        u32::try_from(core_mapping.len()).ok()?;
        if core_mapping.is_empty() || edge_count==0 { return None; }
        let inverse=plan.result.core_nodes();
        let mut mapping=Vec::with_capacity(core_mapping.len());
        for v in core_mapping { mapping.push(vertex32(inverse.get(v.idx())?.0)?); }
        let mut native_to_sorted=Vec::new();
        if !mapping.windows(2).all(|v|v[0]<v[1]) {
            let mut order: Vec<u32>=(0..u32::try_from(mapping.len()).ok()?).collect();
            order.sort_unstable_by_key(|&i|mapping[i as usize]);
            native_to_sorted.resize(mapping.len(),INVALID);
            let mut previous=None;
            for (rank,&local) in order.iter().enumerate() {
                let original=vertex32(inverse.get(core_mapping.get(local as usize)?.idx())?.0)?;
                if previous==Some(original) { return None; }
                mapping[rank]=original;
                native_to_sorted[local as usize]=u32::try_from(rank).ok()?;
                previous=Some(original);
            }
        }
        let begin=recipe.attachment_begin as usize;
        let end=begin.checked_add(recipe.attachment_count as usize)?;
        let attachments=plan.attachments.get(begin..end)?;
        let mut bits=Vec::new();let mut prefix=Vec::new();
        if !attachments.is_empty() {
            bits.resize(edges.len().div_ceil(64),0u64);
            let mut previous=None;
            for attachment in attachments {
                let e=attachment.edge_index as usize;
                if e>=edges.len() || previous.is_some_and(|p|p>=e) { return None; }
                bits[e/64]|=1u64<<(e%64);previous=Some(e);
            }
            prefix.reserve(bits.len()+1);prefix.push(0u32);
            for word in &bits {
                prefix.push(prefix.last()?.checked_add(word.count_ones())?);
            }
            if prefix.last().copied()? as usize!=attachments.len() { return None; }
        }
        Some(Self { mapping,edge_count,final_node,pre_node,core_node,
            attachment_begin:begin,native_to_sorted,attachment_bits:bits,attachment_prefix:prefix })
    }

    fn project(&self,index:usize)->Option<u32> {
        if index>=self.mapping.len() { return None; }
        if self.native_to_sorted.is_empty() { u32::try_from(index).ok() }
        else { self.native_to_sorted.get(index).copied() }
    }

    pub(crate) fn edge(&self,plan:&LogicalPlan,index:u32)->Option<NativeRigidEdge> {
        if index>=self.edge_count { return None; }
        let tree=&plan.result.core_spqr()?.tree;
        let edge=tree.skeleton_edges_slice(crate::wide::TreeNodeId(u64::from(self.core_node))).get(index as usize)?;
        let (real,neighbor_raw)=if edge.real_edge.is_valid() {
            match plan.result.core_edge(edge.real_edge.idx())?.child {
                LogicalChild::Edge(real)=>(real,INVALID),
                LogicalChild::Macro(_)=>{
                    let i=index as usize;let word=*self.attachment_bits.get(i/64)?;
                    if word&(1u64<<(i%64))==0 { return None; }
                    let rank=self.attachment_prefix.get(i/64)?.checked_add(
                        (word&((1u64<<(i%64))-1u64)).count_ones())? as usize;
                    let a=plan.attachments.get(self.attachment_begin.checked_add(rank)?)?;
                    if a.edge_index!=index { return None; }
                    (NO_EDGE,a.child_raw_node)
                }
            }
        } else {
            if !edge.twin_tree_node.is_valid() { return None; }
            (NO_EDGE,tree32(edge.twin_tree_node.0)?)
        };
        let (neighbor,twin,virtual_id)=if neighbor_raw==INVALID {
            if real==NO_EDGE { return None; }
            (INVALID,INVALID,NO_EDGE)
        } else {
            if real!=NO_EDGE { return None; }
            let pre=*plan.old_to_precanonical.get(neighbor_raw as usize)?;
            if pre==self.pre_node { return None; }
            let neighbor=plan.precanonical_to_final.get(pre as usize)?;
            let parent=*plan.node_parents.get(self.final_node as usize)?;
            let (twin,id)=if parent==neighbor {
                (*plan.virtual_edge_from_parent.get(self.final_node as usize)?,self.final_node)
            } else if plan.node_parents.get(neighbor as usize).copied()==Some(self.final_node) {
                (*plan.virtual_edge_to_parent.get(neighbor as usize)?,neighbor)
            } else { return None; };
            if twin==INVALID { return None; }
            (neighbor,twin,u64::from(id))
        };
        let a=self.project(edge.src.idx())?;let b=self.project(edge.dst.idx())?;
        Some(NativeRigidEdge { source:a.min(b),target:a.max(b),real_edge:real,
            virtual_id,twin_tree_node:neighbor,twin_edge_index:twin })
    }
}

