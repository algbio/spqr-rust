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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

// A leaf stores its poles, middle and two edge ids.
// The high edge bit marks a leaf, so no padding is needed.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RawNode {
    first:u64,
    second:u64,
    poles:[u32;2],
    parent:u32,
    auxiliary:u32,
}
const _:()=assert!(std::mem::size_of::<RawNode>()==32);
impl RawNode {
    const LEAF:u64=1u64<<63;
    const PAYLOAD:u64=(1u64<<60)-1;
    fn new(node_type:SpqrNodeType,parent:u32,recipe:RawRecipe,nonempty:bool)->Option<Self> {
        let mut r=Self{first:0,second:0,poles:[0;2],parent,auxiliary:u32::from(nonempty)};
        match recipe {
            RawRecipe::LeafSeries{pole_a,middle,pole_b,first,second}=>{
                if node_type!=SpqrNodeType::S || !nonempty || first>=Self::LEAF || second>=Self::LEAF{return None;}
                r.first=Self::LEAF|first;r.second=second;r.poles=[pole_a,pole_b];r.auxiliary=middle;
            }
            RawRecipe::Core{core_node}=>r.first=u64::from(core_node)|((node_type as u64)<<32)|((nonempty as u64)<<34),
            RawRecipe::Macro{macro_id,pole_a,pole_b,has_parent}=>{
                if macro_id>Self::PAYLOAD || node_type==SpqrNodeType::R{return None;}
                r.first=(((node_type as u64)+1)<<60)|macro_id;r.poles=[pole_a,pole_b];
                r.auxiliary|=u32::from(has_parent)<<1;
            }
            RawRecipe::RootSeriesCycle{macro_id,pole}=>{
                if macro_id>Self::PAYLOAD || node_type!=SpqrNodeType::S{return None;}
                r.first=(3u64<<60)|macro_id;r.poles=[pole,pole];
            }
            RawRecipe::RootTwoBranchCycle{macro_id,pole_a,pole_b}=>{
                if macro_id>Self::PAYLOAD || node_type!=SpqrNodeType::S{return None;}
                r.first=(4u64<<60)|macro_id;r.poles=[pole_a,pole_b];
            }
        }
        Some(r)
    }
    fn leaf(self)->bool{self.first&Self::LEAF!=0}
    #[inline(always)]
    fn recipe(self)->RawRecipe {
        if self.leaf(){return RawRecipe::LeafSeries{pole_a:self.poles[0],middle:self.auxiliary,pole_b:self.poles[1],first:self.first&!Self::LEAF,second:self.second};}
        let macro_id=self.first&Self::PAYLOAD;
        match self.first>>60 {
            0=>RawRecipe::Core{core_node:self.first as u32},
            1|2=>RawRecipe::Macro{macro_id,pole_a:self.poles[0],pole_b:self.poles[1],has_parent:self.auxiliary&2!=0},
            3=>RawRecipe::RootSeriesCycle{macro_id,pole:self.poles[0]},
            4=>RawRecipe::RootTwoBranchCycle{macro_id,pole_a:self.poles[0],pole_b:self.poles[1]},
            _=>unreachable!("checked raw recipe tag"),
        }
    }
    fn node_type(self)->SpqrNodeType {
        if self.leaf(){return SpqrNodeType::S;}
        match self.first>>60 {
            0=>match (self.first>>32)&3 {0=>SpqrNodeType::S,1=>SpqrNodeType::P,2=>SpqrNodeType::R,_=>unreachable!("checked core kind")},
            2=>SpqrNodeType::P,
            _=>SpqrNodeType::S,
        }
    }
    fn nonempty(self)->bool {
        if self.leaf(){true}else if self.first>>60==0{self.first&(1u64<<34)!=0}else{self.auxiliary&1!=0}
    }
    fn attachment_begin(self)->u32{if self.leaf(){0}else{self.second as u32}}
    fn attachment_count(self)->u32{if self.leaf(){0}else{(self.second>>32) as u32}}
    fn set_attachments(&mut self,begin:u32,count:u32)->Option<()> {
        if self.leaf(){return (count==0).then_some(());}
        self.second=u64::from(begin)|(u64::from(count)<<32);Some(())
    }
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
enum LogicalChildren<'a> {
    Slice(&'a [crate::sp_compress::wide::ChildRef]), Leaf([u64;2]),
    // `len` children of a stored group, read from packed 40 bit cells
    Packed{cells:&'a super::parked_catalogue::PackedChildren40,begin:usize,len:usize},
}
impl<'a> LogicalChildren<'a> {
    fn len(self)->usize{match self{Self::Slice(v)=>v.len(),Self::Leaf(_)=>2,Self::Packed{len,..}=>len}}
    fn get(self,index:usize)->Option<LogicalChild>{match self{Self::Slice(v)=>v.get(index).copied().map(logical_wide_child),Self::Leaf(v)=>v.get(index).copied().map(LogicalChild::Edge),
        Self::Packed{cells,begin,len}=>if index<len{cells.get(begin+index).map(logical_wide_child)}else{None}}}
    fn iter(self)->impl Iterator<Item=LogicalChild>+'a{(0..self.len()).filter_map(move|i|self.get(i))}
}

#[derive(Clone)]
enum RawNodes { Owned(Vec<RawNode>), Shared(std::sync::Arc<Vec<RawNode>>) }
impl std::ops::Deref for RawNodes {
    type Target=[RawNode];
    fn deref(&self)->&Self::Target {match self{Self::Owned(v)=>v,Self::Shared(v)=>v}}
}
impl std::ops::DerefMut for RawNodes {
    fn deref_mut(&mut self)->&mut Self::Target {match self{Self::Owned(v)=>v,Self::Shared(v)=>std::sync::Arc::make_mut(v).as_mut_slice()}}
}
impl RawNodes {
    fn heap_bytes(&self)->u64 {match self{Self::Owned(v)=>vec_bytes(v),Self::Shared(v)=>vec_bytes(v)+40}}
    fn share(&mut self)->std::sync::Arc<Vec<RawNode>> {
        if let Self::Shared(v)=self{return v.clone();}
        let Self::Owned(v)=std::mem::replace(self,Self::Owned(Vec::new())) else{unreachable!()};
        let v=std::sync::Arc::new(v);*self=Self::Shared(v.clone());v
    }
}
#[repr(C)]
struct CompactMacroNode {left:u32,right:u32,offset:u32,count:u32,kind:u8,padding:[u8;3]}
const _:()=assert!(std::mem::size_of::<CompactMacroNode>()==20);
struct CompactMacros {
    directory:Vec<u32>,nodes:Vec<CompactMacroNode>,children:Vec<u64>,
    raw_nodes:std::sync::Arc<Vec<RawNode>>,
}
impl CompactMacros {
    const NONLEAF:u32=1u32<<31;
    fn heap_bytes(&self)->u64 {vec_bytes(&self.directory)+vec_bytes(&self.nodes)+vec_bytes(&self.children)}
    fn node(&self,id:u64)->Option<LogicalSpNode> {
        let entry=*self.directory.get(usize::try_from(id).ok()?)?;
        if entry&Self::NONLEAF==0 {
            let RawRecipe::LeafSeries{pole_a,pole_b,..}=self.raw_nodes.get(entry as usize)?.recipe() else{return None;};
            return Some(LogicalSpNode{kind:SP_KIND_SERIES,left:pole_a,right:pole_b,children_offset:(1u64<<63)|u64::from(entry),children_count:2});
        }
        let n=self.nodes.get((entry&!Self::NONLEAF) as usize)?;
        Some(LogicalSpNode{kind:n.kind,left:n.left,right:n.right,children_offset:u64::from(n.offset),children_count:u64::from(n.count)})
    }
}
fn compact_macro_recipes_enabled()->bool {
    static ENABLED:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *ENABLED.get_or_init(||std::env::var_os("BF_DIAGNOSTIC_WIDE64_NO_MACRO_RECIPES").is_none())
}
fn logical_wide_child(child:crate::sp_compress::wide::ChildRef)->LogicalChild{
    if child_is_macro(child){LogicalChild::Macro(child_as_macro(child))}
    else{LogicalChild::Edge(child_as_edge(child).0)}
}
// a query only needs the input edge id or the tree neighbor, the top bit says which
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CoreRecipeEdge { source:u32, target:u32, identity:u64 }
const _: () = assert!(std::mem::size_of::<CoreRecipeEdge>() == 16);
const _: () = assert!(std::mem::size_of::<crate::wide::SkeletonEdge>() == 48);
const _: () = assert!(std::mem::align_of::<crate::wide::SkeletonEdge>() == std::mem::align_of::<CoreRecipeEdge>());
const _: () = assert!(std::mem::align_of::<CoreRecipeEdge>() == 8);
// Safe because repr(C) has two u32 and one u64 with no padding, so any bits form a valid node description
#[allow(unsafe_code)]
unsafe impl crate::wide::QueryCoreRecord for CoreRecipeEdge {}

pub(crate) fn compact_core_recipes_enabled()->bool {
    static ENABLED:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *ENABLED.get_or_init(||std::env::var_os("BF_DIAGNOSTIC_WIDE64_NO_CORE_RECIPES").is_none())
}
impl CoreRecipeEdge {
    fn real(self)->u64 { if self.identity & (1u64<<63) == 0 {self.identity} else {NO_EDGE} }
    fn neighbor(self)->u32 { if self.identity & (1u64<<63) == 0 {INVALID} else {self.identity as u32} }
    fn new(source:u32,target:u32,real:u64,neighbor:u32)->Option<Self> {
        let identity=if neighbor==INVALID {
            if real>=1u64<<63{return None;} real
        } else {
            if real!=NO_EDGE{return None;} (1u64<<63)|u64::from(neighbor)
        };
        Some(Self{source,target,identity})
    }
}
#[derive(Clone,Copy)]
enum CoreEdges<'a> {
    Raw(&'a [crate::wide::SkeletonEdge]),
    Recipes(&'a [CoreRecipeEdge]),
}
impl<'a> CoreEdges<'a> {
    fn len(self)->usize {match self {Self::Raw(v)=>v.len(),Self::Recipes(v)=>v.len()}}
    fn get(self,index:usize)->Option<CoreRecipeEdge> {
        match self {
            Self::Recipes(v)=>v.get(index).copied(),
            Self::Raw(v)=>{
                let e=*v.get(index)?;
                CoreRecipeEdge::new(vertex32(e.src.0)?,vertex32(e.dst.0)?,e.real_edge.0,tree32(e.twin_tree_node.0)?)
            }
        }
    }
    fn fused(self)->bool {matches!(self,Self::Recipes(_))}
}

#[derive(Clone,Copy)]
enum CoreMapping<'a> {
    Raw{nodes:&'a [NodeId],inverse:&'a [NodeId]},
    Canonical(&'a [u32]),
}
impl<'a> CoreMapping<'a> {
    fn len(self)->usize {match self{Self::Raw{nodes,..}=>nodes.len(),Self::Canonical(v)=>v.len()}}
    fn original(self,index:usize)->Option<u32> {match self{Self::Raw{nodes,inverse}=>vertex32(inverse.get(nodes.get(index)?.idx())?.0),Self::Canonical(v)=>v.get(index).copied()}}
    fn canonical(self)->Option<&'a [u32]> {match self{Self::Canonical(v)=>Some(v),_=>None}}
}
pub(crate) fn compact_core_mapping_enabled()->bool {
    static ENABLED:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    *ENABLED.get_or_init(||std::env::var_os("BF_DIAGNOSTIC_WIDE64_NO_CORE_MAPPING").is_none())
}
/// Whether the core may drop its 24 byte rows, which is off in diagnostic modes or when its own switch is set.
pub(crate) fn consuming_core_children_enabled()->bool {
    static ENABLED:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
    compact_core_recipes_enabled() && compact_core_mapping_enabled()
        && *ENABLED.get_or_init(||std::env::var_os("BF_DISABLE_WIDE_CORE_CHILD_CONSUME").is_none())
}

struct WideBacking {
    value:CompressAndSpqrResult,
    endpoints:super::ffi_logical64::LogicalInputEndpoints64,
    core_recipes:Option<Vec<CoreRecipeEdge>>,
    core_mapping:Option<Vec<u64>>,
    compact_macros:Option<Box<CompactMacros>>,
    // Merged nodes and their children for a packed query, kept packed until compact_macros runs
    parked_macros:Option<super::parked_catalogue::ParkedMacroCatalogue>,
    // Packed core rows, kept only until the pass that writes node descriptions replaces them.
    // After that the core tree has no rows
    packed_core:Option<crate::wide::PackedQueryCoreSkeletons>,
}
impl std::ops::Deref for WideBacking{type Target=CompressAndSpqrResult;fn deref(&self)->&Self::Target{&self.value}}
impl std::ops::DerefMut for WideBacking{fn deref_mut(&mut self)->&mut Self::Target{&mut self.value}}
enum PlanBacking { Wide(Box<WideBacking>) }
impl PlanBacking {
    fn backing(&self)->&CompressAndSpqrResult{let Self::Wide(r)=self;r}
    fn stats(&self)->&crate::sp_compress::wide::CompressionStats{&self.backing().macro_tree.stats}
    fn input_endpoints(&self)->&super::ffi_logical64::LogicalInputEndpoints64{let Self::Wide(r)=self;&r.endpoints}
    fn endpoint_heap_bytes(&self)->u64{self.input_endpoints().heap_bytes()}
    fn input_edge_endpoints(&self,index:usize)->Option<[u32;2]>{self.input_endpoints().get(index)}
    fn core_spqr(&self)->Option<&SpqrResult>{self.backing().core_spqr.as_ref()}
    fn core_nodes(&self)->&[NodeId]{let r=self.backing();if r.core_node_inv.is_empty(){&r.macro_tree.core_nodes}else{&r.core_node_inv}}
    // Endpoint rows, empty once freed. Only a root that is a one edge cycle reads them, and it keeps them
    fn core_edge(&self,index:usize)->Option<LogicalCoreEdge>{let e=self.backing().macro_tree.core_edges.get(index)?;Some(LogicalCoreEdge{u:vertex32(e.u)?,v:vertex32(e.v)?,child:logical_wide_child(e.child)})}
    fn core_edge_count(&self)->usize{self.backing().macro_tree.core_edges.len()}
    // child of core edge `index`, from the 8 byte column if set, else from the full rows
    #[inline]
    fn core_child(&self,index:usize)->Option<LogicalChild>{
        let r=self.backing();
        let child=if r.core_edges_consumed(){*r.core_children.get(index)?}else{r.macro_tree.core_edges.get(index)?.child};
        Some(logical_wide_child(child))
    }
    // core edge rows (48 bytes each, or packed), used only by the build passes
    fn core_edge_range(&self,node:u32)->Option<(usize,usize)> {
        let t=&self.core_spqr()?.tree;
        let begin=usize::try_from(*t.skeleton_offsets.get(node as usize)?).ok()?;
        let end=usize::try_from(*t.skeleton_offsets.get(node as usize+1)?).ok()?;
        (begin<=end).then_some((begin,end))
    }
    #[inline]
    fn core_raw_edge(&self,index:usize)->Option<crate::wide::QueryCoreEdge> {
        let Self::Wide(r)=self;
        match &r.packed_core {
            Some(rows)=>rows.edge(index),
            None=>r.core_spqr.as_ref()?.tree.skeleton_edges.get(index).map(crate::wide::QueryCoreEdge::from_skeleton),
        }
    }
    // Write the node description over row `index` in place. That row was already read
    #[allow(unsafe_code)]
    #[inline]
    fn write_core_recipe(&mut self,index:usize,recipe:CoreRecipeEdge)->Option<()> {
        let Self::Wide(r)=self;
        if let Some(rows)=&mut r.packed_core {return rows.consume_next(index,recipe);}
        let old=&mut r.value.core_spqr.as_mut()?.tree.skeleton_edges;
        if index>=old.len(){return None;}
        // Safe because index < len, same alignment, integer only fields, and 16 <= 48,
        // so the write stays inside rows already read
        unsafe{old.as_mut_ptr().cast::<CoreRecipeEdge>().add(index).write(recipe);}
        Some(())
    }
    fn core_skeleton_edges(&self,node:u32)->Option<CoreEdges<'_>> {
        let Self::Wide(r)=self;
        // Packed rows are only for the build. Readers use the node descriptions
        if r.packed_core.is_some(){return None;}
        let t=&r.core_spqr.as_ref()?.tree;
        let begin=usize::try_from(*t.skeleton_offsets.get(node as usize)?).ok()?;
        let end=usize::try_from(*t.skeleton_offsets.get(node as usize+1)?).ok()?;
        match &r.core_recipes {
            Some(edges)=>Some(CoreEdges::Recipes(edges.get(begin..end)?)),
            None=>Some(CoreEdges::Raw(t.skeleton_edges.get(begin..end)?)),
        }
    }
    #[allow(unsafe_code)]
    fn core_mapping(&self,node:u32)->Option<CoreMapping<'_>> {
        let Self::Wide(r)=self;let tree=&r.core_spqr.as_ref()?.tree;
        let begin=usize::try_from(*tree.node_mapping_offsets.get(node as usize)?).ok()?;
        let end=usize::try_from(*tree.node_mapping_offsets.get(node as usize+1)?).ok()?;
        if let Some(words)=&r.core_mapping {
            if end<begin || end>words.len().checked_mul(2)?{return None;}
            // Safe because the mapping pass set every u32, and the u64 buffer keeps the alignment
            let values=unsafe{std::slice::from_raw_parts(words.as_ptr().cast::<u32>().add(begin),end-begin)};
            return Some(CoreMapping::Canonical(values));
        }
        Some(CoreMapping::Raw{nodes:tree.node_mapping.get(begin..end)?,inverse:self.core_nodes()})
    }
    fn macro_node(&self,id:u64)->Option<LogicalSpNode>{
        let Self::Wide(r)=self;if let Some(macros)=&r.compact_macros{return macros.node(id);}
        if let Some(parked)=&r.parked_macros{
            let n=parked.node(usize::try_from(id).ok()?)?;
            return Some(LogicalSpNode{kind:n.kind,left:vertex32(u64::from(n.left))?,right:vertex32(u64::from(n.right))?,children_offset:n.children_offset,children_count:n.children_count});
        }
        let n=r.macro_tree.macros.get(usize::try_from(id).ok()?)?;Some(LogicalSpNode{kind:n.kind,left:vertex32(n.left)?,right:vertex32(n.right)?,children_offset:n.children_offset,children_count:n.children_count})
    }
    fn macro_children(&self,node:LogicalSpNode)->Option<LogicalChildren<'_>>{
        let Self::Wide(r)=self;
        if let Some(macros)=&r.compact_macros {
            if node.children_offset&(1u64<<63)!=0 {
                let raw=(node.children_offset&!(1u64<<63)) as usize;
                let RawRecipe::LeafSeries{first,second,..}=macros.raw_nodes.get(raw)?.recipe() else{return None;};
                return Some(LogicalChildren::Leaf([first,second]));
            }
            let b=usize::try_from(node.children_offset).ok()?;let e=b.checked_add(usize::try_from(node.children_count).ok()?)?;
            return Some(LogicalChildren::Slice(macros.children.get(b..e)?));
        }
        let b=usize::try_from(node.children_offset).ok()?;let e=b.checked_add(usize::try_from(node.children_count).ok()?)?;
        if let Some(parked)=&r.parked_macros{
            let cells=parked.children();
            if e>cells.len(){return None;}
            return Some(LogicalChildren::Packed{cells,begin:b,len:e-b});
        }
        Some(LogicalChildren::Slice(r.macro_tree.children.get(b..e)?))
    }
    fn macro_count(&self)->usize{let Self::Wide(r)=self;r.parked_macros.as_ref().map_or(r.macro_tree.macros.len(),|p|p.len())}
    fn macro_children_len(&self)->usize{let Self::Wide(r)=self;r.parked_macros.as_ref().map_or(r.macro_tree.children.len(),|p|p.children().len())}
    fn compact_macros(&mut self,raw_nodes:&mut RawNodes,directory:Vec<u32>)->Option<()> {
        let parked={let Self::Wide(r)=&*self;r.parked_macros.is_some()};
        if parked{return self.compact_parked_macros(raw_nodes,directory);}
        self.compact_full_macros(raw_nodes,directory)
    }
    // Same as compact_full_macros, but reads the S/P pieces from their packed form
    fn compact_parked_macros(&mut self,raw_nodes:&mut RawNodes,mut directory:Vec<u32>)->Option<()> {
        let Self::Wide(r)=self;let parked=r.parked_macros.as_ref()?;
        let leaves=directory.iter().filter(|&&entry|entry!=INVALID).count();
        if directory.len()!=parked.len() || leaves<directory.len()/2 || leaves==0{return Some(());}
        let children_len=parked.children().len();
        let mut retained=0usize;
        for id in 0..parked.len() {
            let n=parked.node(id)?;
            let b=usize::try_from(n.children_offset).ok()?;let e=b.checked_add(usize::try_from(n.children_count).ok()?)?;
            if e>children_len || e>u32::MAX as usize || vertex32(u64::from(n.left)).is_none() || vertex32(u64::from(n.right)).is_none(){return Some(());}
            if directory[id]==INVALID{retained+=e-b;}
        }
        let mut nodes=Vec::with_capacity(directory.len()-leaves);
        let mut children=Vec::with_capacity(retained);
        for id in 0..parked.len() {
            if directory[id]!=INVALID {continue;}
            let n=parked.node(id)?;
            let index=u32::try_from(nodes.len()).ok()?;
            directory[id]=CompactMacros::NONLEAF|index;
            nodes.push(CompactMacroNode{left:n.left,right:n.right,offset:children.len() as u32,count:n.children_count as u32,kind:n.kind,padding:[0;3]});
            let b=n.children_offset as usize;
            for c in b..b+n.children_count as usize {children.push(parked.children().get(c)?);}
        }
        debug_assert_eq!(children.len(),retained);
        r.parked_macros=None;
        r.compact_macros=Some(Box::new(CompactMacros{directory,nodes,children,raw_nodes:raw_nodes.share()}));
        Some(())
    }
    fn compact_full_macros(&mut self,raw_nodes:&mut RawNodes,mut directory:Vec<u32>)->Option<()> {
        let Self::Wide(r)=self;let tree=&mut r.value.macro_tree;
        let leaves=directory.iter().filter(|&&entry|entry!=INVALID).count();
        if directory.len()!=tree.macros.len() || leaves<directory.len()/2 || leaves==0{return Some(());}
        let mut previous=0usize;
        for n in &tree.macros {
            let b=usize::try_from(n.children_offset).ok()?;let count=usize::try_from(n.children_count).ok()?;
            let e=b.checked_add(count)?;
            if b<previous || e>tree.children.len() || e>u32::MAX as usize || vertex32(n.left).is_none() || vertex32(n.right).is_none(){return Some(());}
            previous=e;
        }
        let mut nodes=Vec::with_capacity(directory.len()-leaves);
        let macros=std::mem::take(&mut tree.macros);let mut children=std::mem::take(&mut tree.children);
        let mut output=0usize;
        for (id,n) in macros.into_iter().enumerate() {
            if directory[id]!=INVALID {continue;}
            let begin=n.children_offset as usize;let end=begin+n.children_count as usize;
            let index=u32::try_from(nodes.len()).ok()?;
            directory[id]=CompactMacros::NONLEAF|index;
            nodes.push(CompactMacroNode{left:n.left as u32,right:n.right as u32,offset:output as u32,count:n.children_count as u32,kind:n.kind,padding:[0;3]});
            children.copy_within(begin..end,output);output+=end-begin;
        }
        children.truncate(output);children.shrink_to_fit();
        r.compact_macros=Some(Box::new(CompactMacros{directory,nodes,children,raw_nodes:raw_nodes.share()}));
        Some(())
    }
}

fn core_edge_identity(result:&PlanBacking,edges:CoreEdges<'_>,edge:CoreRecipeEdge,
    raw_nodes:&[RawNode],attachments:&[Attachment],raw:u32,index:u32,
    next_attachment:&mut usize)->Option<(u64,u32)> {
    if edges.fused() || edge.real()==NO_EDGE {return Some((edge.real(),edge.neighbor()));}
    match result.core_child(usize::try_from(edge.real()).ok()?)? {
        LogicalChild::Edge(real)=>Some((real,INVALID)),
        LogicalChild::Macro(_)=>Some((NO_EDGE,attachment_child(raw_nodes,attachments,raw,index,next_attachment)?)),
    }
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
    raw_nodes: RawNodes,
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

// Only when the input is freed as it goes. Free unused core columns before the walk order is built,
// and the parent links before normalization, to lower peak memory
fn release_dead_core_query_metadata(result: &mut PlanBacking, parents_copied: bool) -> u64 {
    let PlanBacking::Wide(backing) = result;
    let Some(core) = &mut backing.value.core_spqr else { return 0; };
    let tree = &mut core.tree;
    let mut released = vec_bytes(&tree.children_offsets) + vec_bytes(&tree.children)
        + vec_bytes(&tree.skeleton_num_nodes) + vec_bytes(&tree.min_real_per_node)
        + vec_bytes(&core.self_loops);
    tree.children_offsets = Vec::new();
    tree.children = Vec::new();
    tree.skeleton_num_nodes = Vec::new();
    tree.min_real_per_node = Vec::new();
    core.self_loops = Vec::new();
    if parents_copied {
        released += vec_bytes(&tree.node_parents);
        tree.node_parents = Vec::new();
    }
    released
}

// Optional memory checkpoints while building. Test builds may record them per phase
#[inline]
fn profile_plan_memory(phase: &'static str, nodes: u64, edges: u64) {
    super::ffi::profile_large_query_memory(phase, nodes, edges);
    #[cfg(test)]
    tests::early_normalization_tests::observe_plan_phase(phase);
}

#[cfg(test)]
thread_local! {
    /// Test only. Normalizes before the recipe scan, to compare both orders.
    /// BF_TEST_PLAN_NORMALIZE_BEFORE_PACKING turns it on for a whole test run.
    static NORMALIZE_BEFORE_PACKING_FOR_TEST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn normalize_before_packing_for_test() -> bool {
    NORMALIZE_BEFORE_PACKING_FOR_TEST.with(|cell| cell.get()).unwrap_or_else(|| {
        static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENV.get_or_init(|| std::env::var_os("BF_TEST_PLAN_NORMALIZE_BEFORE_PACKING").is_some())
    })
}

#[cfg(test)]
pub(crate) fn with_normalize_before_packing<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            NORMALIZE_BEFORE_PACKING_FOR_TEST.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(NORMALIZE_BEFORE_PACKING_FOR_TEST.with(|cell| cell.replace(Some(enabled))));
    run()
}

/// Tracks which nodes hold the smallest real edge, to pick the root group at the end.
/// Ties go to the smallest group, and with no real edge, group 0 wins.
struct RawMinimumOwner {
    edge: u64,
    raw: u32,
    ties: Vec<u32>,
}

impl RawMinimumOwner {
    fn new() -> Self {
        Self { edge: NO_EDGE, raw: INVALID, ties: Vec::new() }
    }

    #[inline]
    fn offer(&mut self, edge: u64, raw: u32) {
        if edge < self.edge {
            self.edge = edge;
            self.raw = raw;
            self.ties.clear();
        } else if edge == self.edge && edge != NO_EDGE {
            self.ties.push(raw);
        }
    }

    fn group(&self, old_to_precanonical: &[u32], node_count: usize) -> Option<u32> {
        if self.edge == NO_EDGE {
            return (node_count != 0).then_some(0);
        }
        let mut group = *old_to_precanonical.get(self.raw as usize)?;
        for &raw in &self.ties {
            group = group.min(*old_to_precanonical.get(raw as usize)?);
        }
        ((group as usize) < node_count).then_some(group)
    }
}

impl LogicalPlan {
    /// Heap bytes kept by this plan, counted at capacity. Only used to pick the cheaper form.
    pub(crate) fn heap_bytes(&self) -> u64 {
        let PlanBacking::Wide(r)=&self.result; let t=&r.macro_tree;
        let backing=std::mem::size_of::<WideBacking>() as u64+self.result.endpoint_heap_bytes()
            +vec_bytes(&t.macros)+vec_bytes(&t.children)+vec_bytes(&t.core_edges)+vec_bytes(&r.core_children)
            +vec_bytes(&t.core_nodes)+vec_bytes(&t.input_endpoints)
            +r.core_spqr.as_ref().map_or(0,spqr_result_heap_bytes)+vec_bytes(&r.core_node_inv)
            +r.core_recipes.as_ref().map_or(0,vec_bytes)
            +r.core_mapping.as_ref().map_or(0,vec_bytes)
            +r.packed_core.as_ref().map_or(0,|rows|rows.heap_bytes())
            +r.compact_macros.as_ref().map_or(0,|m|m.heap_bytes()+std::mem::size_of::<CompactMacros>() as u64)
            +r.parked_macros.as_ref().map_or(0,|m|m.heap_bytes());
        std::mem::size_of::<Self>() as u64 + backing
            + self.raw_nodes.heap_bytes() + vec_bytes(&self.attachments)
            + vec_bytes(&self.old_to_precanonical) + self.members.heap_bytes()
            + vec_bytes(&self.node_types) + vec_bytes(&self.node_parents)
            + vec_bytes(&self.child_offsets) + vec_bytes(&self.children)
            + vec_bytes(&self.scratch_mapping) + vec_bytes(&self.scratch_raw_edges)
            + vec_bytes(&self.scratch_edges) + vec_bytes(&self.virtual_edge_to_parent)
            + vec_bytes(&self.virtual_edge_from_parent) + vec_bytes(&self.real_edge_in_s)
    }

    // helper for one query, not a result. A series part right under a P node has the same poles
    pub(crate) fn native_macro_p_owners(&self, out: &mut [u32]) -> Option<()> {
        let PlanBacking::Wide(backing)=&self.result;
        if backing.core_recipes.is_some(){return None;}
        if out.len() != self.result.stats().macro_count as usize { return None; }
        out.fill(INVALID);
        for (raw_id, raw) in self.raw_nodes.iter().enumerate() {
            if raw.node_type() != SpqrNodeType::P { continue; }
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
            match raw.recipe() {
                RawRecipe::Macro {macro_id, ..} => {
                    let m = self.result.macro_node(macro_id)?;
                    for child in macro_children(&self.result, m)?.iter() { assign_series(child)?; }
                    *out.get_mut(usize::try_from(macro_id).ok()?)? = owner;
                }
                RawRecipe::Core {core_node} => {
                    let (begin, end) = self.result.core_edge_range(core_node)?;
                    for index in begin..end {
                        let e = self.result.core_raw_edge(index)?;
                        if e.real_edge.is_valid() { assign_series(self.result.core_child(e.real_edge.idx())?)?; }
                    }
                }
                _ => return None,
            }
        }
        Some(())
    }
    pub(crate) fn native_wide_backing(&self) -> Option<&CompressAndSpqrResult> {
        match &self.result { PlanBacking::Wide(r) if r.core_recipes.is_none() && r.core_mapping.is_none() && r.compact_macros.is_none() && r.parked_macros.is_none() && !r.core_edges_consumed() && r.packed_core.is_none() => Some(r), _=>None }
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
        let endpoints=super::ffi_logical64::LogicalInputEndpoints64::Owned(
            super::ffi_logical64::pack_endpoints(std::mem::take(&mut result.macro_tree.input_endpoints))?);
        Self::from_result_endpoints(result,endpoints,compact_core_recipes_enabled())
    }
    pub(super) fn from_borrowed_endpoints(result:Box<CompressAndSpqrResult>,
        endpoints:super::ffi_logical64::BorrowedInputEndpoints64)->Option<Self> {
        if !result.macro_tree.input_endpoints.is_empty(){return None;}
        Self::from_result_endpoints(result,
            super::ffi_logical64::LogicalInputEndpoints64::Borrowed(endpoints),
            compact_core_recipes_enabled())
    }
    fn from_result_endpoints(result:Box<CompressAndSpqrResult>,
        endpoints:super::ffi_logical64::LogicalInputEndpoints64,compact_core:bool)->Option<Self>{
        Self::from_result_endpoints_policies(result,endpoints,compact_core,compact_macro_recipes_enabled(),compact_core_mapping_enabled())
    }
    fn from_result_endpoints_policies(result:Box<CompressAndSpqrResult>,
        endpoints:super::ffi_logical64::LogicalInputEndpoints64,compact_core:bool,compact_macros:bool,compact_mapping:bool)->Option<Self>{
        Self::from_value_endpoints_policies(*result,None,None,endpoints,compact_core,compact_macros,compact_mapping)
    }
    /// Builds a plan from a packed query core and keeps its rows packed until they are read.
    pub(super) fn from_packed_query_result(mut result:Box<super::ffi::CompressAndWideQueryCoreResult>)->Option<Self>{
        let endpoints=super::ffi_logical64::LogicalInputEndpoints64::Owned(
            super::ffi_logical64::pack_endpoints(std::mem::take(&mut result.macro_tree.input_endpoints))?);
        Self::from_packed_query_endpoints_policies(result,endpoints,compact_core_recipes_enabled(),
            compact_macro_recipes_enabled(),compact_core_mapping_enabled())
    }
    pub(super) fn from_borrowed_packed_query_endpoints(result:Box<super::ffi::CompressAndWideQueryCoreResult>,
        endpoints:super::ffi_logical64::BorrowedInputEndpoints64)->Option<Self> {
        if !result.macro_tree.input_endpoints.is_empty(){return None;}
        Self::from_packed_query_endpoints_policies(result,
            super::ffi_logical64::LogicalInputEndpoints64::Borrowed(endpoints),
            compact_core_recipes_enabled(),compact_macro_recipes_enabled(),compact_core_mapping_enabled())
    }
    fn from_packed_query_endpoints_policies(result:Box<super::ffi::CompressAndWideQueryCoreResult>,
        endpoints:super::ffi_logical64::LogicalInputEndpoints64,compact_core:bool,compact_macros:bool,compact_mapping:bool)->Option<Self>{
        let super::ffi::CompressAndWideQueryCoreResult{macro_tree,core,core_children,parked_macros}=*result;
        let crate::wide::PackedQueryCoreResult{core:crate::wide::PackedQueryCore{tree,skeletons},self_loops}=core;
        // the query builder used core_nodes as its inverse
        let value=CompressAndSpqrResult{macro_tree,core_spqr:Some(SpqrResult{tree,self_loops}),core_node_inv:Vec::new(),core_children};
        Self::from_value_endpoints_policies(value,Some(skeletons),parked_macros,endpoints,compact_core,compact_macros,compact_mapping)
    }
    fn from_value_endpoints_policies(mut result:CompressAndSpqrResult,
        packed_core:Option<crate::wide::PackedQueryCoreSkeletons>,
        parked_macros:Option<super::parked_catalogue::ParkedMacroCatalogue>,
        endpoints:super::ffi_logical64::LogicalInputEndpoints64,compact_core:bool,compact_macros:bool,compact_mapping:bool)->Option<Self>{
        if result.macro_tree.stats.input_nodes>=u32::MAX as u64{return None;}
        if endpoints.len()!=usize::try_from(result.macro_tree.stats.input_edges).ok()?{return None;}
        // Packed rows only exist to become node descriptions, so a mode that keeps the plain rows cannot use them
        if packed_core.is_some() && (!compact_core
            || result.core_spqr.as_ref().is_none_or(|core|!core.tree.skeleton_edges.is_empty())) {return None;}
        // Keep only the mapping that core_nodes() uses. Dropping the other vector frees its memory
        if !result.core_node_inv.is_empty(){result.macro_tree.core_nodes=Vec::new();}
        // Only queries use this handle, and they never read the edge to tree node table
        if let Some(core)=&mut result.core_spqr {core.tree.edge_to_tree_node=Vec::new();}
        // The packed list of merged S/P parts replaces their usual arrays, which must be empty
        if let Some(parked)=&parked_macros {
            if !result.macro_tree.macros.is_empty() || !result.macro_tree.children.is_empty()
                || parked.len() as u64!=result.macro_tree.stats.macro_count {return None;}
        }
        Self::from_backing(PlanBacking::Wide(Box::new(WideBacking{value:result,endpoints,core_recipes:None,core_mapping:None,compact_macros:None,parked_macros,packed_core})),compact_core,compact_macros,compact_mapping)
    }
    pub(crate) fn input_counts(&self)->(u64,u64){(self.result.stats().input_nodes,self.result.stats().input_edges)}
    pub(crate) fn leaf_recipe64(&self,node:u32)->Option<(u32,u32,u32,u64,u64,u32,u32,u64)>{
        let pre=self.final_to_precanonical.get(node as usize)?;
        let(a,m,b,first,second,neighbor,twin)=self.leaf_triangle_recipe(node,pre)?;
        let virtual_id=if self.node_parents[node as usize]==neighbor{node}else if self.node_parents.get(neighbor as usize).copied()==Some(node){neighbor}else{return None;};
        Some((a,m,b,first,second,neighbor,twin,u64::from(virtual_id)))
    }

    fn from_backing(mut result: PlanBacking,compact_core:bool,compact_macros:bool,compact_mapping:bool) -> Option<Self> {
        #[cfg(test)]
        if normalize_before_packing_for_test() {
            return tests::early_normalization_tests::from_backing_normalize_first(
                result,compact_core,compact_macros,compact_mapping);
        }
        let (profile_nodes, profile_edges) = (result.stats().input_nodes, result.stats().input_edges);
        if compact_core && compact_mapping {
            release_dead_core_query_metadata(&mut result, false);
        }
        let (mut raw_nodes, mut attachments, leaf_directory) = RawPlanBuilder::new(&result,compact_macros).build()?;
        if compact_core && compact_mapping {
            release_dead_core_query_metadata(&mut result, true);
        }
        profile_plan_memory("logical_raw_built", profile_nodes, profile_edges);
        // normalize_raw_tree takes 1 to u32::MAX nodes, so refuse other counts before any change
        if raw_nodes.is_empty() || raw_nodes.len() > u32::MAX as usize {
            return None;
        }

        // Do all node and core writes in this one scan, before normalization allocates,
        // so the new arrays are never in memory together with the old ones
        let mut minimum_real_owner = RawMinimumOwner::new();
        let mut packed_core_edges=0usize;
        let mut packed_mapping=0usize;
        let compact_mapping=compact_core && compact_mapping;
        let mut core_attachment_cuts=None;
        for raw_index in 0..raw_nodes.len() {
            if compact_core && core_attachment_cuts.is_none() && !matches!(raw_nodes[raw_index].recipe(),RawRecipe::Core{..}) {
                core_attachment_cuts=Some(remove_core_attachment_spans(&mut raw_nodes,&mut attachments)?);
            }
            if let Some(cuts)=&core_attachment_cuts {
                let node=&mut raw_nodes[raw_index];
                if node.attachment_count()!=0 && !cuts.is_empty(){
                    let begin=node.attachment_begin();
                    let before=cuts.partition_point(|&(end,_)|end<=begin);
                    let removed=if before==0{0}else{cuts[before-1].1};
                    node.set_attachments(begin.checked_sub(removed)?,node.attachment_count())?;
                }
            }
            let raw_node=raw_nodes[raw_index];
            let local_min = if compact_core && matches!(raw_node.recipe(),RawRecipe::Core{..}) {
                pack_core_recipe_min_real_edge(&mut result,&raw_nodes,&attachments,raw_index,raw_node,&mut packed_core_edges,compact_mapping,&mut packed_mapping)?
            } else {raw_recipe_min_real_edge(&result, raw_node)?};
            minimum_real_owner.offer(local_min, u32::try_from(raw_index).ok()?);
        }
        if compact_core {
            if core_attachment_cuts.is_none(){remove_core_attachment_spans(&mut raw_nodes,&mut attachments)?;}
            finish_core_recipe_packing(&mut result,packed_core_edges,compact_mapping,packed_mapping)?;
        }
        drop(core_attachment_cuts);
        profile_plan_memory("logical_core_recipes_packed", profile_nodes, profile_edges);
        let mut raw_nodes=RawNodes::Owned(raw_nodes);
        if !leaf_directory.is_empty(){result.compact_macros(&mut raw_nodes,leaf_directory)?;}

        profile_plan_memory("logical_macros_compact", profile_nodes, profile_edges);

        // The sparse map also works for u64 edge ids. The dense form is kept when many nodes merge.
        // The scan above only touched attachment spans, so the groups are the same
        let normalized = normalize_raw_tree(&raw_nodes, true)?;
        profile_plan_memory("logical_normalized", profile_nodes, profile_edges);
        let node_count = normalized.node_types.len();
        if node_count == 0 || node_count >= u32::MAX as usize {
            return None;
        }
        // Group ids are ranks among the kept nodes, so they are always < node_count
        debug_assert!(normalized.old_to_precanonical.len() == raw_nodes.len()
            && normalized.old_to_precanonical.iter().all(|&group| (group as usize) < node_count));
        let canonical_owner = minimum_real_owner.group(&normalized.old_to_precanonical, node_count)?;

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
            canonical_owner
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
            let (macro_id, start, finish, parent) = match recipe.recipe() {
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
        let RawRecipe::Core { core_node } = raw_node.recipe() else { return None; };
        let core_mapping=self.result.core_mapping(core_node)?;
        scratch.mapping.clear();
        scratch.edges.clear();
        for i in 0..core_mapping.len(){scratch.mapping.push(core_mapping.original(i)?);}
        if scratch.mapping.is_empty() { return None; }
        let mut local_to_sorted = Vec::<u32>::new();
        if !scratch.mapping.windows(2).all(|pair| pair[0] < pair[1]) {
            // sort vertices, never edges, so local edge numbers match the generic builder
            let mut order: Vec<u32> = (0..u32::try_from(core_mapping.len()).ok()?).collect();
            order.sort_unstable_by_key(|&local| scratch.mapping[local as usize]);
            local_to_sorted.resize(core_mapping.len(), INVALID);
            let mut previous = None;
            for (rank, &local) in order.iter().enumerate() {
                let original = core_mapping.original(local as usize)?;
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
        let core_edges=self.result.core_skeleton_edges(core_node)?;
        for index in 0..core_edges.len() {
            let edge=core_edges.get(index)?;
            let (real_edge,neighbor_raw)=core_edge_identity(&self.result,core_edges,edge,
                &self.raw_nodes,&self.attachments,raw,u32::try_from(index).ok()?,&mut next_attachment)?;
            let neighbor = if neighbor_raw == INVALID { INVALID }
                else { *self.old_to_precanonical.get(neighbor_raw as usize)? };
            if (real_edge == NO_EDGE) == (neighbor == INVALID) || neighbor == pre_node {
                return None;
            }
            let a = project(edge.source as usize)?;
            let b = project(edge.target as usize)?;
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
            if raw_node.node_type() != SpqrNodeType::P { return None; }
            let mut next_attachment = 0usize;
            match raw_node.recipe() {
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
                    let mapping=self.result.core_mapping(core_node)?;
                    if mapping.len()!=2{return None;}
                    check_poles(mapping.original(0)?,mapping.original(1)?)?;
                    let core_edges=self.result.core_skeleton_edges(core_node)?;
                    for i in 0..core_edges.len() {
                        let edge=core_edges.get(i)?;
                        if edge.source>=2 || edge.target>=2 || edge.source==edge.target{return None;}
                        let(real,neighbor)=core_edge_identity(&self.result,core_edges,edge,
                            &self.raw_nodes,&self.attachments,raw,u32::try_from(i).ok()?,&mut next_attachment)?;
                        append(real,neighbor)?;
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
        let (a, b) = match raw.recipe() {
            RawRecipe::Macro { pole_a, pole_b, .. } => (pole_a, pole_b),
            RawRecipe::Core { core_node } => {
                let mapping=self.result.core_mapping(core_node)?;
                if mapping.len()!=2{return None;}
                (mapping.original(0)?,mapping.original(1)?)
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
        if let RawRecipe::LeafSeries { pole_a, middle, pole_b, first, second } = raw_node.recipe() {
            // a single leaf has only one neighbor, its parent, so read it directly
            if raw_node.attachment_count() == 0 {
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
        let RawRecipe::Macro { macro_id, pole_a, pole_b, has_parent: true } = raw_node.recipe()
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
        if raw.parent == INVALID || !raw.nonempty() {
            continue;
        }
        let parent = *raw_nodes.get(raw.parent as usize)?;
        if !parent.nonempty() || raw.node_type() != parent.node_type() {
            continue;
        }
        if !matches!(raw.node_type(), SpqrNodeType::S | SpqrNodeType::P) {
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
            raw_nodes[survivor as usize].node_type(),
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
    leaf_directory:Vec<u32>,
}

impl<'a> RawPlanBuilder<'a> {
    fn new(result: &'a PlanBacking,compact_macros:bool) -> Self {
        let count=result.macro_count();
        let admitted=compact_macros && count>=32 && count<CompactMacros::NONLEAF as usize
            && result.macro_children_len()<=u32::MAX as usize;
        Self {
            result,
            raw_nodes: Vec::new(),
            attachments: Vec::new(),
            leaf_directory:if admitted{vec![INVALID;count]}else{Vec::new()},
        }
    }

    fn build(mut self) -> Option<(Vec<RawNode>, Vec<Attachment>,Vec<u32>)> {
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
            return Some((self.raw_nodes, self.attachments,self.leaf_directory));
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
        Some((self.raw_nodes, self.attachments,self.leaf_directory))
    }

    fn add_raw(
        &mut self,
        node_type: SpqrNodeType,
        parent: u32,
        recipe: RawRecipe,
        nonempty: bool,
    ) -> Option<u32> {
        let id = u32::try_from(self.raw_nodes.len()).ok()?;
        self.raw_nodes.push(RawNode::new(node_type,parent,recipe,nonempty)?);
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
        node.set_attachments(begin,count)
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
                let (begin, end) = self.result.core_edge_range(core_node)?;
                (core.node_type(tree_node), begin != end)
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
            let (begin, end) = self.result.core_edge_range(core_node)?;
            let mut values = Vec::new();
            for edge_index in 0..end - begin {
                let edge = self.result.core_raw_edge(begin + edge_index)?;
                if !edge.real_edge.is_valid() {
                    continue;
                }
                let LogicalChild::Macro(macro_id) = self.result.core_child(edge.real_edge.idx())? else {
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
                    if raw<CompactMacros::NONLEAF {
                        if let Some(entry)=self.leaf_directory.get_mut(usize::try_from(macro_id).ok()?){*entry=raw;}
                    }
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

// Core nodes already store their neighbor, so drop their attachment ranges and shift the rest forward.
// Returns a small table to fix the other offsets
fn remove_core_attachment_spans(raw_nodes:&mut [RawNode],attachments:&mut Vec<Attachment>)->Option<Vec<(u32,u32)>> {
    let mut cuts=Vec::new();let mut read=0usize;let mut write=0usize;let mut removed=0u32;
    for node in raw_nodes.iter_mut() {
        if !matches!(node.recipe(),RawRecipe::Core{..}){break;}
        let count=node.attachment_count();let begin=node.attachment_begin() as usize;
        node.set_attachments(0,0)?;
        if count==0{continue;}
        let end=begin.checked_add(count as usize)?;
        if begin<read || end>attachments.len(){return None;}
        attachments.copy_within(read..begin,write);write+=begin-read;read=end;
        removed=removed.checked_add(count)?;
        cuts.push((u32::try_from(end).ok()?,removed));
    }
    if cuts.is_empty(){return Some(cuts);}
    attachments.copy_within(read..,write);write+=attachments.len()-read;
    attachments.truncate(write);attachments.shrink_to_fit();Some(cuts)
}

// sort each core node's vertex list once, in the same pass, so readers can use the sorted u32 rows directly
#[allow(unsafe_code)]
fn pack_core_mapping_node(result:&mut PlanBacking,node:u32,written:&mut usize)->Option<Vec<u32>> {
    let mapping=result.core_mapping(node)?;
    let count=mapping.len();let mut sorted=Vec::with_capacity(count);
    for i in 0..count{sorted.push(mapping.original(i)?);}
    let mut permutation=Vec::new();
    if !sorted.windows(2).all(|v|v[0]<v[1]) {
        let mut order:Vec<u32>=(0..u32::try_from(count).ok()?).collect();
        order.sort_unstable_by_key(|&i|sorted[i as usize]);
        permutation.resize(count,INVALID);
        let mut previous=None;
        for(rank,&local)in order.iter().enumerate(){
            let original=mapping.original(local as usize)?;
            if previous==Some(original){return None;}
            sorted[rank]=original;permutation[local as usize]=rank as u32;previous=Some(original);
        }
    }
    let PlanBacking::Wide(r)=result;let tree=&mut r.value.core_spqr.as_mut()?.tree;
    let begin=usize::try_from(*tree.node_mapping_offsets.get(node as usize)?).ok()?;
    if begin!=*written{return None;}
    for(i,&value)in sorted.iter().enumerate(){
        // Safe because this node's values were copied above. Forward 4 byte writes can't reach later rows
        unsafe{tree.node_mapping.as_mut_ptr().cast::<u32>().add(begin+i).write(value);}
    }
    *written=begin.checked_add(count)?;
    Some(permutation)
}

// Finds the smallest real edge of each node and writes its packed record while the edge is at hand
// Rows come in core order, so forward writes never overwrite unread rows
fn pack_core_recipe_min_real_edge(result:&mut PlanBacking,raw_nodes:&[RawNode],
    attachments:&[Attachment],raw_index:usize,raw_node:RawNode,packed_edges:&mut usize,
    compact_mapping:bool,packed_mapping:&mut usize)->Option<u64> {
    let RawRecipe::Core{core_node}=raw_node.recipe() else{return None;};
    if core_node as usize!=raw_index{return None;}
    let permutation=if compact_mapping{pack_core_mapping_node(result,core_node,packed_mapping)?}else{Vec::new()};
    let (begin,end)=result.core_edge_range(core_node)?;
    if begin!=*packed_edges || end<begin{return None;}
    let mut minimum=NO_EDGE;let mut next_attachment=0;
    for index in begin..end {
        let edge=result.core_raw_edge(index)?;
        let (real,neighbor)=if edge.real_edge.is_valid() {
            match result.core_child(edge.real_edge.idx())? {
                LogicalChild::Edge(real)=>(real,INVALID),
                LogicalChild::Macro(_)=>(NO_EDGE,attachment_child(raw_nodes,attachments,
                    core_node,u32::try_from(index-begin).ok()?,&mut next_attachment)?),
            }
        } else {(NO_EDGE,tree32(edge.twin_tree_node.0)?)};
        let mut source=vertex32(edge.src.0)?;let mut target=vertex32(edge.dst.0)?;
        if !permutation.is_empty(){source=*permutation.get(source as usize)?;target=*permutation.get(target as usize)?;}
        let packed=CoreRecipeEdge::new(source,target,real,neighbor)?;
        minimum=minimum.min(real);
        result.write_core_recipe(index,packed)?;
    }
    *packed_edges=end;
    Some(minimum)
}

#[allow(unsafe_code)]
fn finish_core_recipe_packing(result:&mut PlanBacking,packed_edges:usize,compact_mapping:bool,packed_mapping:usize)->Option<()> {
    let PlanBacking::Wide(r)=result;
    let Some(core)=&mut r.value.core_spqr else{return r.packed_core.is_none().then_some(());};
    if let Some(rows)=r.packed_core.take() {
        // Same buffer, now read as node descriptions since every row holds one
        if !core.tree.skeleton_edges.is_empty() || rows.len()!=packed_edges{return None;}
        let mut packed=rows.into_records::<CoreRecipeEdge>()?;
        packed.shrink_to_fit();
        r.core_recipes=Some(packed);
    } else {
        if core.tree.skeleton_edges.len()!=packed_edges{return None;}
        let old=std::mem::take(&mut core.tree.skeleton_edges);
        debug_assert_eq!(std::mem::align_of::<crate::wide::SkeletonEdge>(),std::mem::align_of::<CoreRecipeEdge>());
        debug_assert_eq!(std::mem::size_of::<crate::wide::SkeletonEdge>(),3*std::mem::size_of::<CoreRecipeEdge>());
        let len=old.len();let capacity=old.capacity().checked_mul(3)?;
        let mut old=std::mem::ManuallyDrop::new(old);
        // Safe because each kept element was written by the scan, with the same alignment and byte size
        let mut packed=unsafe{Vec::from_raw_parts(old.as_mut_ptr().cast::<CoreRecipeEdge>(),len,capacity)};
        packed.shrink_to_fit();
        r.core_recipes=Some(packed);
    }
    if compact_mapping {
        if core.tree.node_mapping.len()!=packed_mapping{return None;}
        let old=std::mem::take(&mut core.tree.node_mapping);
        let len=old.len();let capacity=old.capacity();let mut old=std::mem::ManuallyDrop::new(old);
        // Safe because NodeId is a plain u64. Keep the 8 byte alignment
        // and read the u32s through checked slices
        let mut words=unsafe{Vec::from_raw_parts(old.as_mut_ptr().cast::<u64>(),len,capacity)};
        words.truncate((len+1)/2);words.shrink_to_fit();r.core_mapping=Some(words);
        r.value.core_node_inv=Vec::new();r.value.macro_tree.core_nodes=Vec::new();
        core.tree.node_parents=Vec::new();core.tree.children_offsets=Vec::new();core.tree.children=Vec::new();
        core.tree.skeleton_num_nodes=Vec::new();core.tree.min_real_per_node=Vec::new();
    }
    // Each child now has its own description and its endpoints come from the mappings, so free these
    r.value.macro_tree.core_edges=Vec::new();
    r.value.core_children=Vec::new();
    Some(())
}

fn raw_recipe_min_real_edge(
    result: &PlanBacking,
    raw_node: RawNode,
) -> Option<u64> {
    let mut minimum = u64::MAX;
    match raw_node.recipe() {
        RawRecipe::LeafSeries { first, second, .. } => {
            minimum = first.min(second);
        }
        RawRecipe::Core { core_node } => {
            let (begin, end) = result.core_edge_range(core_node)?;
            for index in begin..end {
                let edge = result.core_raw_edge(index)?;
                if !edge.real_edge.is_valid() {
                    continue;
                }
                accumulate_child_min_real_edge(
                    &mut minimum,
                    result.core_child(edge.real_edge.idx())?,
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
    let begin = node.attachment_begin() as usize;
    let end = begin.checked_add(node.attachment_count() as usize)?;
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
    match raw_node.recipe() {
        RawRecipe::LeafSeries { first, second, .. } => {
            visit(first, INVALID)?;
            visit(second, INVALID)?;
            visit(NO_EDGE, raw_node.parent)?;
        }
        RawRecipe::Core { core_node } => {
            let mapping=result.core_mapping(core_node)?;
            for i in 0..mapping.len(){mapping.original(i)?;}
            let core_edges=result.core_skeleton_edges(core_node)?;
            for index in 0..core_edges.len() {
                let edge=core_edges.get(index)?;
                if edge.source as usize>=mapping.len() || edge.target as usize>=mapping.len(){return None;}
                let(real,neighbor)=core_edge_identity(result,core_edges,edge,raw_nodes,
                    attachments,raw,u32::try_from(index).ok()?,&mut next_attachment)?;
                visit(real,neighbor)?;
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
    match raw_node.recipe() {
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
            let core_mapping=result.core_mapping(core_node)?;
            let mut original_mapping=Vec::with_capacity(core_mapping.len());
            for i in 0..core_mapping.len(){let original=core_mapping.original(i)?;mapping.push(original);original_mapping.push(original);}

            let core_edges=result.core_skeleton_edges(core_node)?;
            for edge_index in 0..core_edges.len() {
                let edge=core_edges.get(edge_index)?;
                let source=*original_mapping.get(edge.source as usize)?;
                let target=*original_mapping.get(edge.target as usize)?;
                let(real,neighbor)=core_edge_identity(result,core_edges,edge,raw_nodes,
                    attachments,raw,u32::try_from(edge_index).ok()?,&mut next_attachment)?;
                edges.push(RawEdge{source_original:source,target_original:target,
                    real_edge:real,neighbor_raw_node:neighbor});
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
