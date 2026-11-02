//! Reduces series and parallel parts for one query, with the same rules as direct.rs.
//! Uses 32 bit ids and stores nothing.
use super::types32::{SpTree, SpNode, CoreEdge, ChildRef, InputEdge,
    make_child_macro, SP_KIND_SERIES, SP_KIND_PARALLEL, PAYLOAD_MASK};
use crate::NodeId;

#[derive(Clone, Copy)]
struct Item { u:u32, v:u32, child:ChildRef, first:u32, kind:u8 }
fn push(tree:&mut SpTree, kind:u8, left:u32, right:u32, children:&[ChildRef]) -> Option<ChildRef> {
    let mid=u32::try_from(tree.macros.len()).ok()?;
    if mid>PAYLOAD_MASK { return None; }
    let off=u32::try_from(tree.children.len()).ok()?;
    let count=u32::try_from(children.len()).ok()?;
    off.checked_add(count)?;
    tree.children.extend_from_slice(children);
    tree.macros.push(SpNode{kind,_pad:[0;3],left,right,children_offset:off,children_count:count});
    Some(make_child_macro(mid))
}
fn marked(bits:&[u64], e:usize)->bool { bits[e/64] & (1u64<<(e%64)) != 0 }
fn mark(bits:&mut [u64], e:usize) { bits[e/64] |= 1u64<<(e%64); }

pub(crate) fn try_input(n_nodes:u32, input:&[InputEdge], contractible:&[u8]) -> Option<SpTree> {
    let n=n_nodes as usize; let m=input.len();
    if contractible.len()<n || m>PAYLOAD_MASK as usize+1 || n>m.saturating_mul(3).max(4096) {
        return None; // Preserve sparse-domain handling in the original reducer.
    }
    let mut degree=vec![0u8;n];
    for e in input {
        let (u,v)=(e.u.0 as usize,e.v.0 as usize);
        if u>=n || v>=n || e.original_edge_id.0>PAYLOAD_MASK || (u==v && contractible[u]!=0) { return None; }
        degree[u]=degree[u].saturating_add(1).min(3);
        degree[v]=degree[v].saturating_add(1).min(3);
    }
    let mut marked_nodes=0usize; let mut unmarked=false;
    for v in 0..n {
        if degree[v]==0 {continue;}
        if (degree[v]==2)!=(contractible[v]!=0) {return None;}
        if contractible[v]!=0 {marked_nodes+=1;} else {unmarked=true;}
    }
    let mut inc=if marked_nodes==0 {Vec::new()} else {vec![[u32::MAX;2];n]};
    for (i,e) in input.iter().enumerate() {
        if e.u==e.v {continue;}
        for v in [e.u.0,e.v.0] {
            if contractible[v as usize]==0 {continue;}
            let pair=&mut inc[v as usize];
            if pair[0]==u32::MAX {pair[0]=i as u32;}
            else if pair[1]==u32::MAX {pair[1]=i as u32;} else {return None;}
        }
    }
    let mut tree=SpTree::default();
    tree.stats.input_nodes=n_nodes;tree.stats.input_edges=m as u32;tree.stats.iterations=1;
    let mut visited=vec![0u64;m.div_ceil(64)];let mut visited_count=0usize;
    let mut path=Vec::<ChildRef>::with_capacity(16);
    if m!=0 && !unmarked {
        if m<2 {return None;}
        let pole=degree.iter().position(|&d|d!=0)? as u32;
        let pair=*inc.get(pole as usize)?;
        let mut edge=if (input[pair[0] as usize].original_edge_id.0,pair[0]) <
                       (input[pair[1] as usize].original_edge_id.0,pair[1]) {pair[0]} else {pair[1]};
        let mut current=pole;
        loop {
            let i=edge as usize;if i>=m || marked(&visited,i) {return None;}
            mark(&mut visited,i);visited_count+=1;path.push(input[i].original_edge_id.0);
            let e=input[i];
            let next=if e.u.0==current {e.v.0} else if e.v.0==current {e.u.0} else {return None;};
            if next==pole {break;}
            let pair=*inc.get(next as usize)?;
            edge=if pair[0]==edge {pair[1]} else if pair[1]==edge {pair[0]} else {return None;};
            current=next;
        }
        if visited_count!=m {return None;}
        let child=push(&mut tree,SP_KIND_SERIES,pole,pole,&path)?;
        tree.core_nodes.push(NodeId(pole));tree.core_edges.push(CoreEdge{u:pole,v:pole,child});
        tree.stats.series_reductions=(m-1) as u32;tree.update_stats();tree.set_input_edges(input);
        return Some(tree);
    }
    drop(degree);
    let mut items=Vec::<Item>::with_capacity(m.saturating_sub(marked_nodes).max(1));
    for i in 0..m {
        if marked(&visited,i) {continue;}
        let (u,v)=(input[i].u.0,input[i].v.0);
        if u==v {
            mark(&mut visited,i);visited_count+=1;
            items.push(Item{u,v,child:input[i].original_edge_id.0,first:input[i].original_edge_id.0,kind:0});continue;
        }
        let (cu,cv)=(contractible[u as usize]!=0,contractible[v as usize]!=0);
        if cu && cv {continue;}
        let start=if !cu {u} else {v};let mut current=start;let mut edge=i as u32;path.clear();
        loop {
            let j=edge as usize;if j>=m || marked(&visited,j) {return None;}
            mark(&mut visited,j);visited_count+=1;path.push(input[j].original_edge_id.0);
            let e=input[j];
            let next=if e.u.0==current {e.v.0} else if e.v.0==current {e.u.0} else {return None;};
            if contractible[next as usize]==0 {
                let (mut left,mut right)=(start,next);
                let (child,first,kind)=if path.len()==1 {(path[0],path[0],0)} else {
                    if left>right || (left==right && path.last()<path.first()) {
                        path.reverse();std::mem::swap(&mut left,&mut right);
                    }
                    let child=push(&mut tree,SP_KIND_SERIES,left,right,&path)?;
                    tree.stats.series_reductions+=(path.len()-1) as u32;
                    (child,path[0],SP_KIND_SERIES)
                };
                items.push(Item{u:start.min(next),v:start.max(next),child,first,kind});break;
            }
            let pair=*inc.get(next as usize)?;
            edge=if pair[0]==edge {pair[1]} else if pair[1]==edge {pair[0]} else {return None;};
            current=next;
        }
    }
    if visited_count!=m {return None;}
    drop(inc);drop(visited);
    items.sort_unstable_by_key(|e|((e.u as u64)<<32)|e.v as u64);
    let mut i=0usize;
    while i<items.len() {
        let (u,v)=(items[i].u,items[i].v);let mut j=i+1;
        while j<items.len() && items[j].u==u && items[j].v==v {j+=1;}
        if j-i>=2 {items[i..j].sort_unstable_by_key(|e|(e.kind,e.first,e.child));}
        if u!=v && j-i>=2 {
            path.clear();path.extend(items[i..j].iter().map(|e|e.child));
            let child=push(&mut tree,SP_KIND_PARALLEL,u,v,&path)?;
            tree.core_edges.push(CoreEdge{u,v,child});
            tree.stats.parallel_reductions+=(j-i-1) as u32;
        } else {
            tree.core_edges.extend(items[i..j].iter().map(|e|CoreEdge{u:e.u,v:e.v,child:e.child}));
        }
        i=j;
    }
    let mut bits=vec![0u64;n.div_ceil(64)];
    for e in &tree.core_edges {mark(&mut bits,e.u as usize);mark(&mut bits,e.v as usize);}
    for (word,mut value) in bits.into_iter().enumerate() {
        while value!=0 {
            let bit=value.trailing_zeros() as usize;tree.core_nodes.push(NodeId((word*64+bit) as u32));
            value&=value-1;
        }
    }
    tree.stats.fully_sp_reducible=u8::from(tree.core_edges.len()==1 && tree.core_edges[0].u!=tree.core_edges[0].v);
    tree.update_stats();tree.set_input_edges(input);
    Some(tree)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EdgeId,NodeId};
    fn compare(n:u32, ends:&[(u32,u32)]) {
        let input:Vec<_>=ends.iter().enumerate().map(|(i,&(u,v))|InputEdge{
            u:NodeId(u),v:NodeId(v),original_edge_id:EdgeId(i as u32)}).collect();
        let mut degrees=vec![0usize;n as usize];
        for &(u,v) in ends {degrees[u as usize]+=1;degrees[v as usize]+=1;}
        let mask:Vec<_>=degrees.iter().map(|&d|u8::from(d==2)).collect();
        let old=crate::sp_compress::direct::try_compress_degree2_direct_input_edges(n,&input,&mask);
        let new=try_input(n,&input,&mask);
        assert_eq!(new.is_some(),old.is_some(),"acceptance: {ends:?}");
        let (Some(new),Some(old))=(new,old) else {return;};
        let old=old.tree;
        let widen=|c:u32|if c&0x80000000!=0 {(1u64<<63)|(c&0x7fffffff) as u64} else {c as u64};
        assert_eq!(format!("{:?}",new.stats),format!("{:?}",old.stats));
        assert_eq!(new.core_nodes,old.core_nodes);
        assert_eq!(new.input_endpoints,old.input_endpoints);
        assert_eq!(new.children.iter().map(|&c|widen(c)).collect::<Vec<_>>(),old.children);
        assert_eq!(new.macros.iter().map(|m|(m.kind,m.left,m.right,m.children_offset as u64,m.children_count as u64)).collect::<Vec<_>>(),
                   old.macros.iter().map(|m|(m.kind,m.left,m.right,m.children_offset,m.children_count)).collect::<Vec<_>>());
        assert_eq!(new.core_edges.iter().map(|e|(e.u,e.v,widen(e.child))).collect::<Vec<_>>(),
                   old.core_edges.iter().map(|e|(e.u,e.v,e.child)).collect::<Vec<_>>());
    }
    #[test]
    fn exact_native_compact_reducer_differential() {
        compare(0,&[]);compare(3,&[(0,1),(1,2),(2,0)]);
        compare(4,&[(0,1),(0,1),(1,2),(2,3),(3,0)]);
        for seed in 0..256u64 {
            let n=3+(seed%29) as u32;let mut x=seed+17;let mut edges=Vec::new();
            for i in 0..n {edges.push((i,(i+1)%n));}
            for _ in 0..(seed%43) {
                x=x.wrapping_mul(6364136223846793005).wrapping_add(1);let u=(x>>32) as u32%n;
                x=x.wrapping_mul(6364136223846793005).wrapping_add(1);let v=(x>>32) as u32%n;
                edges.push((u,v));
            }
            for i in (1..edges.len()).rev() {
                x=x.wrapping_mul(6364136223846793005).wrapping_add(1);
                edges.swap(i,(x as usize)%(i+1));
            }
            compare(n,&edges);
        }
    }
}
