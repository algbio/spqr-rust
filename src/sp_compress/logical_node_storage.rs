//! Compact storage for simple series nodes, used only by queries. Ids and order stay the same.
use super::{RawNode,RawRecipe,SpqrNodeType};

pub(super) struct RawNodes {
    compact: bool,
    general: Vec<RawNode>,
    // parent, pole_a, middle, pole_b, first, second, attachment_begin
    leaves: Vec<[u32;7]>,
    order: Vec<u32>,
    leaf_bits: Vec<u64>,
    // Each leaf holds parent, piece id with orientation, middle, and attachment start
    // The middle node uses a spare word
    native_leaves: Vec<[u32;4]>,
    native_bits: Vec<u64>,
    backing: Option<std::sync::Arc<super::super::types32::SpTree>>,
}
impl RawNodes {
    pub(super) fn new(compact:bool)->Self {
        Self{compact,general:Vec::new(),leaves:Vec::new(),order:Vec::new(),leaf_bits:Vec::new(),
            native_leaves:Vec::new(),native_bits:Vec::new(),backing:None}
    }
    pub(super) fn with_backing(backing:std::sync::Arc<super::super::types32::SpTree>)->Self {
        let mut result=Self::new(true);result.backing=Some(backing);result
    }
    fn is_native(&self,i:usize)->bool {
        self.native_bits.get(i/64).copied().unwrap_or(0)&(1u64<<(i%64))!=0
    }
    pub(super) fn metadata(&self,i:usize)->Option<(SpqrNodeType,u32,bool)> {
        if !self.compact {return self.general.get(i).map(|n|(n.node_type,n.parent,n.nonempty));}
        let slot=*self.order.get(i)? as usize;
        if !self.is_leaf(i) {return self.general.get(slot).map(|n|(n.node_type,n.parent,n.nonempty));}
        let parent=if self.is_native(i) {self.native_leaves.get(slot)?[0]} else {self.leaves.get(slot)?[0]};
        Some((SpqrNodeType::S,parent,true))
    }
    #[inline]
    fn decode_native(&self,record:[u32;4])->Option<RawNode> {
        use super::super::types32::{child_as_edge,PAYLOAD_MASK};
        let [parent,tagged_macro,middle,attachment_begin]=record;
        let reverse=(tagged_macro>>31) as usize;
        let tree=self.backing.as_ref()?;let m=tree.macros.get((tagged_macro&PAYLOAD_MASK) as usize)?;
        // push_native_leaf checks shape, types and endpoints before adding the row
        let children=tree.children.get(m.children_offset as usize..m.children_offset as usize+2)?;
        let first=child_as_edge(children[reverse]).0;
        let second=child_as_edge(children[1-reverse]).0;
        let (pole_a,pole_b)=if reverse==0 {(m.left,m.right)} else {(m.right,m.left)};
        Some(RawNode{node_type:SpqrNodeType::S,parent,
            recipe:RawRecipe::LeafSeries{pole_a,middle,pole_b,first,second},
            attachment_begin,attachment_count:0,nonempty:true})
    }
    pub(super) fn push_native_leaf(&mut self,node:RawNode,macro_id:u64)->Option<()> {
        if !self.compact || self.backing.is_none() {self.push(node);return Some(());}
        let RawRecipe::LeafSeries{pole_a,middle,pole_b,first,second}=node.recipe else {return None;};
        use super::super::types32::{child_is_macro,SP_KIND_SERIES,PAYLOAD_MASK};
        let mid=u32::try_from(macro_id).ok()?;
        if mid>PAYLOAD_MASK {return None;}
        let tree=self.backing.as_ref()?;let m=tree.macros.get(mid as usize)?;
        if m.kind!=SP_KIND_SERIES || m.children_count!=2 || m.left==m.right {return None;}
        let children=tree.children.get(m.children_offset as usize..m.children_offset as usize+2)?;
        if children.iter().any(|&c|child_is_macro(c)) {return None;}
        let e0=tree.input_endpoints.get(first as usize)?;
        let e1=tree.input_endpoints.get(second as usize)?;
        if middle==pole_a || middle==pole_b ||
            (*e0!=[pole_a,middle] && *e0!=[middle,pole_a]) ||
            (*e1!=[pole_b,middle] && *e1!=[middle,pole_b]) {return None;}
        let reverse=if pole_a==m.left && pole_b==m.right {0} else if pole_a==m.right && pole_b==m.left {1} else {return None;};
        let record=[node.parent,mid|(reverse<<31),middle,node.attachment_begin];
        let checked=self.decode_native(record)?;
        let RawRecipe::LeafSeries{middle:z,first:e0,second:e1,..}=checked.recipe else {return None;};
        if z!=middle || e0!=first || e1!=second || node.node_type!=SpqrNodeType::S || !node.nonempty || node.attachment_count!=0 {return None;}
        let id=self.order.len();
        self.order.push(u32::try_from(self.native_leaves.len()).ok()?);
        self.leaf_bits.resize((id+1).div_ceil(64),0);self.leaf_bits[id/64]|=1u64<<(id%64);
        self.native_bits.resize((id+1).div_ceil(64),0);self.native_bits[id/64]|=1u64<<(id%64);
        self.native_leaves.push(record);Some(())
    }
    pub(super) fn native_min_real_edge(&self,i:usize)->Option<u32> {
        use super::super::types32::{child_as_edge,PAYLOAD_MASK};
        if !self.is_native(i) {return None;}
        let slot=*self.order.get(i)? as usize;
        let record=self.native_leaves.get(slot)?;
        let tree=self.backing.as_ref()?;
        let m=tree.macros.get((record[1]&PAYLOAD_MASK) as usize)?;
        let children=tree.children.get(m.children_offset as usize..m.children_offset as usize+2)?;
        Some(child_as_edge(children[0]).0.min(child_as_edge(children[1]).0))
    }
    pub(super) fn len(&self)->usize {if self.compact {self.order.len()} else {self.general.len()}}
    pub(super) fn is_empty(&self)->bool {self.len()==0}
    fn is_leaf(&self,i:usize)->bool {self.compact && self.leaf_bits[i/64]&(1u64<<(i%64))!=0}
    pub(super) fn push(&mut self,node:RawNode) {
        if !self.compact {self.general.push(node);return;}
        let id=self.order.len();
        self.leaf_bits.resize((id+1).div_ceil(64),0);
        if let RawRecipe::LeafSeries{pole_a,middle,pole_b,first,second}=node.recipe {
            if node.nonempty && node.node_type==SpqrNodeType::S && node.attachment_count==0 {
                self.order.push(u32::try_from(self.leaves.len()).expect("raw leaf index checked by builder"));
                self.leaf_bits[id/64]|=1u64<<(id%64);
                self.leaves.push([node.parent,pole_a,middle,pole_b,first,second,node.attachment_begin]);return;
            }
        }
        self.order.push(u32::try_from(self.general.len()).expect("raw node index checked by builder"));
        self.general.push(node);
    }
    pub(super) fn get(&self,i:usize)->Option<RawNode> {
        if !self.compact {return self.general.get(i).copied();}
        let slot=*self.order.get(i)? as usize;
        if !self.is_leaf(i) {return self.general.get(slot).copied();}
        if self.is_native(i) {return self.decode_native(*self.native_leaves.get(slot)?);}
        let &[parent,pole_a,middle,pole_b,first,second,attachment_begin]=self.leaves.get(slot)?;
        Some(RawNode{node_type:SpqrNodeType::S,parent,
            recipe:RawRecipe::LeafSeries{pole_a,middle,pole_b,first,second},
            attachment_begin,attachment_count:0,nonempty:true})
    }
    pub(super) fn iter(&self)->impl Iterator<Item=RawNode>+'_ {
        (0..self.len()).map(|i|self.get(i).expect("constructed raw-node slot"))
    }
    pub(super) fn set_parent(&mut self,i:usize,parent:u32)->Option<()> {
        if !self.compact {self.general.get_mut(i)?.parent=parent;return Some(());}
        let slot=*self.order.get(i)? as usize;
        if self.is_native(i) {self.native_leaves.get_mut(slot)?[0]=parent;}
        else if self.is_leaf(i) {self.leaves.get_mut(slot)?[0]=parent;}
        else {self.general.get_mut(slot)?.parent=parent;}
        Some(())
    }
    pub(super) fn set_attachments(&mut self,i:usize,begin:u32,count:u32)->Option<()> {
        if !self.compact {
            let node=self.general.get_mut(i)?;node.attachment_begin=begin;node.attachment_count=count;
            return Some(());
        }
        let slot=*self.order.get(i)? as usize;
        if self.is_native(i) {
            if count!=0 {return None;}
            self.native_leaves.get_mut(slot)?[3]=begin;
        } else if self.is_leaf(i) {
            if count!=0 {return None;}
            self.leaves.get_mut(slot)?[6]=begin;
        } else {
            let node=self.general.get_mut(slot)?;node.attachment_begin=begin;node.attachment_count=count;
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_leaves_borrow_immutable_macro_recipes() {
        use super::super::super::types32::{SpTree,SpNode,SP_KIND_SERIES};
        let mut tree=SpTree::default();
        tree.input_endpoints=vec![[10,20],[20,30]];
        tree.children=vec![0,1];
        tree.macros.push(SpNode{kind:SP_KIND_SERIES,_pad:[0;3],left:10,right:30,
                               children_offset:0,children_count:2});
        let owner=std::sync::Arc::new(tree);
        let mut rows=RawNodes::with_backing(std::sync::Arc::clone(&owner));
        let mut expected=Vec::new();
        for i in 0..513u32 {
            let (pole_a,pole_b,first,second)=if i%2==0 {(10,30,0,1)} else {(30,10,1,0)};
            let node=RawNode{node_type:SpqrNodeType::S,parent:i,
                recipe:RawRecipe::LeafSeries{pole_a,middle:20,pole_b,first,second},
                attachment_begin:3*i,attachment_count:0,nonempty:true};
            rows.push_native_leaf(node,0).unwrap();expected.push(node);
        }
        drop(owner); // Lifetime is held by the recipe table, not a raw pointer.
        assert!(rows.leaves.is_empty());assert!(rows.general.is_empty());
        assert_eq!(rows.native_leaves.len(),513);
        for i in 0..expected.len() {
            rows.set_parent(i,71).unwrap();expected[i].parent=71;
            rows.set_attachments(i,23,0).unwrap();expected[i].attachment_begin=23;
            assert_eq!(format!("{:?}",rows.get(i).unwrap()),format!("{:?}",expected[i]));
            assert_eq!(rows.metadata(i),Some((SpqrNodeType::S,71,true)));
            assert_eq!(rows.native_min_real_edge(i),Some(0));
        }
        let bad=RawNode {node_type:SpqrNodeType::S,parent:0,
            recipe:RawRecipe::LeafSeries{pole_a:10,middle:21,pole_b:30,first:0,second:1},
            attachment_begin:0,attachment_count:0,nonempty:true};
        assert!(rows.push_native_leaf(bad,0).is_none());
        assert!(rows.push_native_leaf(expected[0],1u64<<31).is_none());
        assert!(rows.get(513).is_none());
        assert!(rows.set_attachments(0,0,1).is_none());
        assert_eq!(rows.len(),513);
    }
    #[test]
    fn raw_native_storage_preserves_every_recipe_field() {
        let mut expected=Vec::new();let mut packed=RawNodes::new(true);let mut wide=RawNodes::new(false);
        for i in 0..513u32 {
            let leaf=i%3!=0;
            let node=RawNode {parent:i.saturating_sub(1),node_type:if leaf {SpqrNodeType::S} else {SpqrNodeType::R},
                recipe:if leaf {RawRecipe::LeafSeries{pole_a:i,middle:i+1,pole_b:i+2,first:2*i,second:2*i+1}}
                    else {RawRecipe::Core{core_node:i}},attachment_begin:3*i,attachment_count:0,nonempty:true};
            expected.push(node);packed.push(node);wide.push(node);
        }
        for i in 0..expected.len() {
            expected[i].parent=19;expected[i].attachment_begin=71;
            packed.set_parent(i,19).unwrap();wide.set_parent(i,19).unwrap();
            packed.set_attachments(i,71,0).unwrap();wide.set_attachments(i,71,0).unwrap();
            assert_eq!(format!("{:?}",packed.get(i).unwrap()),format!("{:?}",expected[i]));
            assert_eq!(format!("{:?}",wide.get(i).unwrap()),format!("{:?}",expected[i]));
        }
        assert_eq!(packed.len(),expected.len());assert!(packed.get(expected.len()).is_none());
        assert_eq!(packed.iter().count(),wide.iter().count());
        assert!(std::mem::size_of::<RawNode>()>std::mem::size_of::<[u32;7]>()+4);
    }
}
