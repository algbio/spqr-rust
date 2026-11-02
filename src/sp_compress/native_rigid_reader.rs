//! Reads R nodes directly from the core tree data. The LogicalPlan must outlive this reader.
use super::{LogicalPlan, PlanBacking, RawRecipe, LogicalChild, INVALID};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NativeRigidEdge {
    pub source: u32,
    pub target: u32,
    pub real_edge: u32,
    pub virtual_id: u32,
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
        // Only the 64 bit layouts keep the core R nodes here. The 31 bit compressed form has its own R reader
        if !matches!(&plan.result, PlanBacking::Wide(_) | PlanBacking::PackedWide(_))
            || plan.node_types.get(final_node as usize).copied()?
                != crate::ffi::SPQR_NODE_TYPE_R
            || plan.virtual_edge_to_parent.len() != plan.node_types.len()
            || plan.virtual_edge_from_parent.len() != plan.node_types.len()
        { return None; }
        let pre_node=plan.final_to_precanonical.get(final_node as usize)?;
        let raw=plan.members.single(pre_node as usize)?;
        let recipe=plan.raw_nodes.get(raw as usize)?;
        let RawRecipe::Core { core_node }=recipe.recipe else { return None; };
        let tree=&plan.result.core_spqr()?.tree;
        let node=crate::TreeNodeId(core_node);
        let core_mapping=tree.node_mapping_slice(node);
        let edges=tree.skeleton_edges_slice(node);
        let edge_count=u32::try_from(edges.len()).ok()?;
        u32::try_from(core_mapping.len()).ok()?;
        if core_mapping.is_empty() || edge_count==0 { return None; }
        let inverse=plan.result.core_nodes();
        let mut mapping=Vec::with_capacity(core_mapping.len());
        for v in core_mapping { mapping.push(inverse.get(v.idx())?.0); }
        let mut native_to_sorted=Vec::new();
        if !mapping.windows(2).all(|v|v[0]<v[1]) {
            let mut order: Vec<u32>=(0..u32::try_from(mapping.len()).ok()?).collect();
            order.sort_unstable_by_key(|&i|mapping[i as usize]);
            native_to_sorted.resize(mapping.len(),INVALID);
            let mut previous=None;
            for (rank,&local) in order.iter().enumerate() {
                let original=inverse.get(core_mapping.get(local as usize)?.idx())?.0;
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
        let edge=tree.skeleton_edges_slice(crate::TreeNodeId(self.core_node)).get(index as usize)?;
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
                    (INVALID,a.child_raw_node)
                }
            }
        } else {
            if !edge.twin_tree_node.is_valid() { return None; }
            (INVALID,edge.twin_tree_node.0)
        };
        let (neighbor,twin,virtual_id)=if neighbor_raw==INVALID {
            if real==INVALID { return None; }
            (INVALID,INVALID,INVALID)
        } else {
            if real!=INVALID { return None; }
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
            (neighbor,twin,id)
        };
        let a=self.project(edge.src.idx())?;let b=self.project(edge.dst.idx())?;
        Some(NativeRigidEdge { source:a.min(b),target:a.max(b),real_edge:real,
            virtual_id,twin_tree_node:neighbor,twin_edge_index:twin })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sp_compress::types::{CompressionInput,InputEdge};
    use crate::{EdgeId,NodeId};

    fn check(mut n:u32,base:&[(u32,u32)],variant:usize)->usize {
        let mut pairs=Vec::new();
        for (i,&(a,b)) in base.iter().enumerate() {
            if (i+variant)%3==0 {
                let middle=n;n+=1;pairs.push((a,middle));pairs.push((middle,b));
            } else { pairs.push((a,b)); }
        }
        if variant&1!=0 {for (a,b) in &mut pairs {*a=n-1-*a;*b=n-1-*b;}}
        let rotate=variant%pairs.len();pairs.rotate_left(rotate);
        let mut degrees=vec![0u32;n as usize];
        let edges=pairs.iter().enumerate().map(|(i,&(mut a,mut b))| {
            if variant&2!=0 {std::mem::swap(&mut a,&mut b);}
            degrees[a as usize]+=1;degrees[b as usize]+=1;
            InputEdge {u:NodeId(a),v:NodeId(b),original_edge_id:EdgeId(i as u32)}
        }).collect();
        let input=CompressionInput { n_nodes:n,edges,
            contractible:degrees.iter().map(|&d|u8::from(d==2)).collect() };
        let result=crate::sp_compress::integration::compress_and_build_spqr(&input);
        let mut plan=LogicalPlan::from_result(Box::new(result)).expect("valid native plan");
        assert!(plan.prepare_readers());
        let mut checked=0;
        for node in 0..plan.node_types.len() as u32 {
            let native=NativeRigidReader::new(&plan,node);
            if plan.node_types[node as usize]!=crate::ffi::SPQR_NODE_TYPE_R {
                assert!(native.is_none());continue;
            }
            let native=native.expect("R view should be admitted");
            let mut reference=super::super::LogicalSkeletonScratch::default();
            assert!(plan.materialize_skeleton_into(node,&mut reference));
            assert_eq!(native.mapping,reference.mapping);
            assert_eq!(native.edge_count as usize,reference.edges.len());
            for (i,want) in reference.edges.iter().enumerate() {
                let got=native.edge(&plan,i as u32).expect("valid native edge");
                assert_eq!((got.source,got.target,got.real_edge,got.twin_tree_node,got.twin_edge_index),
                    (want.source,want.target,want.real_edge,want.neighbor_tree_node,want.neighbor_edge_index));
                let id=if want.neighbor_tree_node==INVALID {INVALID}
                    else if plan.node_parents[node as usize]==want.neighbor_tree_node {node}
                    else {want.neighbor_tree_node};
                assert_eq!(got.virtual_id,id);
            }
            assert!(native.edge(&plan,native.edge_count).is_none());
            checked+=1;
        }
        checked
    }

    #[test]
    fn native_rigid_views_match_materialized_mapping_edges_and_reciprocal_twins() {
        let mut checked=0;
        for rim in [4u32,7,19,41,67,137] {
            let mut base=Vec::new();
            for i in 0..rim {base.push((1+i,1+(i+1)%rim));base.push((0,1+i));}
            for variant in 0..8 {checked+=check(rim+1,&base,variant);}
        }
        let mut base=Vec::new();
        for vertices in [[0,1,2,3],[0,1,4,5]] {
            for i in 0..4 {for j in i+1..4 {
                let edge=(vertices[i],vertices[j]);if !base.contains(&edge) {base.push(edge);}
            }}
        }
        for variant in 0..8 {checked+=check(6,&base,variant);}
        assert!(checked>=64,"must cover native virtual core edges as well as macro attachments");
    }
}
