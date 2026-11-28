//! C interface to the query structure with 64 bit edge ids.
//! It and its handle must stay alive while anything reads from them.
use super::ffi::{SpCompressHandle,SpCompressLogicalPlanView};
use super::logical_plan64::{LogicalPlan,LogicalSkeletonEdge,LogicalSkeletonScratch};
use super::logical_plan64::native_rigid_reader::{NativeRigidReader,NativeRigidEdge};
use std::ptr::{self, NonNull};

/// Packs rows of two u64 into a flat u64 list in the same buffer, then gives back unused space.
pub(super) fn pack_endpoints(input:Vec<[u64;2]>)->Option<Vec<u64>>{
    let count=input.len();let capacity=input.capacity().checked_mul(2)?;let length=count.checked_mul(2)?;
    let mut input=std::mem::ManuallyDrop::new(input);
    let mut words=unsafe{Vec::from_raw_parts(input.as_mut_ptr().cast::<u64>(),length,capacity)};
    for i in 0..count{
        let a=u32::try_from(words[2*i]).ok()?;let b=u32::try_from(words[2*i+1]).ok()?;
        if a==u32::MAX||b==u32::MAX{return None;}
        words[i]=u64::from(a)|(u64::from(b)<<32);
    }
    words.truncate(count);words.shrink_to_fit();Some(words)
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SpCompressInputEndpoint64 {
    source: u32,
    target: u32,
}

pub(super) struct BorrowedInputEndpoints64 {
    rows: NonNull<SpCompressInputEndpoint64>,
    len: usize,
}

// the handle keeps these rows set and unchanged until all readers and the plan are dropped
unsafe impl Send for BorrowedInputEndpoints64 {}
unsafe impl Sync for BorrowedInputEndpoints64 {}

impl BorrowedInputEndpoints64 {
    pub(super) fn len(&self) -> usize {
        self.len
    }
}

pub(super) enum LogicalInputEndpoints64 {
    Owned(Vec<u64>),
    Borrowed(BorrowedInputEndpoints64),
}

impl LogicalInputEndpoints64 {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Owned(rows) => rows.len(),
            Self::Borrowed(rows) => rows.len(),
        }
    }

    pub(super) fn heap_bytes(&self) -> u64 {
        match self {
            Self::Owned(rows) => (rows.capacity() * std::mem::size_of::<u64>()) as u64,
            Self::Borrowed(_) => 0,
        }
    }

    #[inline]
    pub(super) fn get(&self, index: usize) -> Option<[u32; 2]> {
        match self {
            Self::Owned(rows) => {
                let packed = *rows.get(index)?;
                Some([packed as u32, (packed >> 32) as u32])
            }
            Self::Borrowed(rows) if index < rows.len => {
                // Safe because the FFI handle keeps this range alive and unchanged
                let row = unsafe { rows.rows.as_ptr().add(index).read() };
                Some([row.source, row.target])
            }
            Self::Borrowed(_) => None,
        }
    }
}

pub struct SpCompressLogicalPlan64 { plan:LogicalPlan }

/// Turns a pointer from one of the constructors back into a plan (tests only).
#[cfg(test)]
pub(super) unsafe fn into_plan_for_test(p:*mut SpCompressLogicalPlan64)->LogicalPlan{
    Box::from_raw(p).plan
}
pub struct SpCompressLogicalReader64 { scratch:LogicalSkeletonScratch }
pub struct SpCompressNativeRigidReader64 { plan:*const SpCompressLogicalPlan64,reader:NativeRigidReader }
#[repr(C)]
pub struct SpCompressLogicalSkeletonView64 {
    node_count:u32,mapping_ptr:*const u32,mapping_len:u32,
    edges_ptr:*const LogicalSkeletonEdge,edges_len:u32,cyclic_order:u8,
}
#[repr(C)]
pub struct SpCompressLogicalIndexes64 {
    parent_edges_ptr:*const u32,parent_twin_edges_ptr:*const u32,parent_len:u32,
    edge_in_s_ptr:*const u8,edge_in_s_len:u64,real_incidences:u64,
}
#[repr(C)]
pub struct SpCompressNativeRigidView64 {node_count:u32,mapping_ptr:*const u32,edge_count:u32}
#[repr(C)]
pub struct SpCompressLeafRecipe64 {pole_a:u32,middle:u32,pole_b:u32,first:u64,second:u64,neighbor:u32,twin:u32,virtual_id:u64}

fn empty_view()->SpCompressLogicalPlanView{
    SpCompressLogicalPlanView{root:u32::MAX,node_count:0,node_types_ptr:ptr::null(),node_types_len:0,
        node_parents_ptr:ptr::null(),node_parents_len:0,child_offsets_ptr:ptr::null(),child_offsets_len:0,
        children_ptr:ptr::null(),children_len:0}
}
fn empty_skeleton()->SpCompressLogicalSkeletonView64{
    SpCompressLogicalSkeletonView64{node_count:0,mapping_ptr:ptr::null(),mapping_len:0,edges_ptr:ptr::null(),edges_len:0,cyclic_order:0}
}

/// Turns the handle into an SpCompressLogicalPlan64 and always frees the handle, with no fallback.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_handle_into_logical_plan_ffi_u64(h:*mut SpCompressHandle)->*mut SpCompressLogicalPlan64{
    if h.is_null(){return ptr::null_mut();}
    let plan=match *Box::from_raw(h){
        SpCompressHandle::WideWithSpqr(result)=>LogicalPlan::from_result(result),
        SpCompressHandle::WideQueryPackedCore(result)=>LogicalPlan::from_packed_query_result(result),
        _=>None,
    };
    let Some(plan)=plan else{return ptr::null_mut();};
    Box::into_raw(Box::new(SpCompressLogicalPlan64{plan}))
}

/// Like the call above, but borrows the caller's checked endpoints, in input edge order.
/// # Safety
/// The endpoints must stay unchanged until the compressed tree is freed. The handle is always freed.
#[no_mangle]
pub unsafe extern "C" fn sp_compress_handle_into_borrowed_logical_plan_ffi_u64(
    handle: *mut SpCompressHandle,
    rows: *const SpCompressInputEndpoint64,
    row_count: u64,
) -> *mut SpCompressLogicalPlan64 {
    if handle.is_null() {
        return ptr::null_mut();
    }
    // free the handle on every path, even with bad rows
    let handle = *Box::from_raw(handle);
    let (Some(rows), Ok(len)) = (NonNull::new(rows.cast_mut()), usize::try_from(row_count)) else {
        return ptr::null_mut();
    };
    if rows.as_ptr().align_offset(std::mem::align_of::<SpCompressInputEndpoint64>()) != 0
        || len > isize::MAX as usize / std::mem::size_of::<SpCompressInputEndpoint64>()
    {
        return ptr::null_mut();
    }
    let endpoints = BorrowedInputEndpoints64 { rows, len };
    let plan = match handle {
        SpCompressHandle::WideWithSpqr(result) => LogicalPlan::from_borrowed_endpoints(result, endpoints),
        SpCompressHandle::WideQueryPackedCore(result) => {
            LogicalPlan::from_borrowed_packed_query_endpoints(result, endpoints)
        }
        _ => None,
    };
    let Some(plan) = plan else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(SpCompressLogicalPlan64 { plan }))
}

#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_free_u64(p:*mut SpCompressLogicalPlan64){if !p.is_null(){drop(Box::from_raw(p));}}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_prepare_readers_ffi_u64(p:*mut SpCompressLogicalPlan64)->bool{
    if p.is_null(){return false;}(*p).plan.prepare_readers()
}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_get_view_u64(p:*const SpCompressLogicalPlan64)->SpCompressLogicalPlanView{
    if p.is_null(){return empty_view();}let p=&(*p).plan;
    let(Ok(n),Ok(offsets),Ok(children))=(u32::try_from(p.node_types().len()),u32::try_from(p.child_offsets().len()),u32::try_from(p.children().len()))else{return empty_view();};
    if n==0||n==u32::MAX||offsets!=n+1||p.node_parents().len()!=n as usize{return empty_view();}
    SpCompressLogicalPlanView{root:p.root(),node_count:n,node_types_ptr:p.node_types().as_ptr(),node_types_len:n,
        node_parents_ptr:p.node_parents().as_ptr(),node_parents_len:n,
        child_offsets_ptr:p.child_offsets().as_ptr(),child_offsets_len:offsets,
        children_ptr:p.children().as_ptr(),children_len:children}
}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_input_counts_ffi_u64(p:*const SpCompressLogicalPlan64,n:*mut u64,e:*mut u64)->bool{
    if p.is_null()||n.is_null()||e.is_null(){return false;}let counts=(*p).plan.input_counts();*n=counts.0;*e=counts.1;true
}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_indexes_ffi_u64(p:*const SpCompressLogicalPlan64)->SpCompressLogicalIndexes64{
    let empty=SpCompressLogicalIndexes64{parent_edges_ptr:ptr::null(),parent_twin_edges_ptr:ptr::null(),parent_len:0,edge_in_s_ptr:ptr::null(),edge_in_s_len:0,real_incidences:0};
    if p.is_null(){return empty;}let p=&(*p).plan;
    let(Ok(n),Ok(other))=(u32::try_from(p.parent_edges().len()),u32::try_from(p.parent_twin_edges().len()))else{return empty;};
    if n!=other||n as usize!=p.node_types().len(){return empty;}
    SpCompressLogicalIndexes64{parent_edges_ptr:p.parent_edges().as_ptr(),parent_twin_edges_ptr:p.parent_twin_edges().as_ptr(),parent_len:n,
        edge_in_s_ptr:p.real_edge_s_memberships().as_ptr(),edge_in_s_len:p.real_edge_s_memberships().len() as u64,real_incidences:p.real_incidences()}
}
#[no_mangle]
pub extern "C" fn sp_compress_logical_reader_create_ffi_u64()->*mut SpCompressLogicalReader64{
    Box::into_raw(Box::new(SpCompressLogicalReader64{scratch:LogicalSkeletonScratch::default()}))
}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_reader_free_ffi_u64(p:*mut SpCompressLogicalReader64){if !p.is_null(){drop(Box::from_raw(p));}}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_reader_skeleton_ffi_u64(p:*const SpCompressLogicalPlan64,r:*mut SpCompressLogicalReader64,node:u32)->SpCompressLogicalSkeletonView64{
    if p.is_null()||r.is_null(){return empty_skeleton();}
    let scratch=&mut(*r).scratch;
    let cycle=(*p).plan.materialize_series_cycle_into(node,scratch);
    if !cycle&&!(*p).plan.materialize_skeleton_into(node,scratch){return empty_skeleton();}
    let(Ok(nodes),Ok(edges))=(u32::try_from(scratch.mapping().len()),u32::try_from(scratch.edges().len()))else{return empty_skeleton();};
    SpCompressLogicalSkeletonView64{node_count:nodes,mapping_ptr:scratch.mapping().as_ptr(),mapping_len:nodes,edges_ptr:scratch.edges().as_ptr(),edges_len:edges,cyclic_order:u8::from(cycle)}
}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_leaf_recipe_ffi_u64(p:*const SpCompressLogicalPlan64,node:u32,out:*mut SpCompressLeafRecipe64)->bool{
    if p.is_null()||out.is_null(){return false;}
    let Some((pole_a,middle,pole_b,first,second,neighbor,twin,virtual_id))=(*p).plan.leaf_recipe64(node)else{return false;};
    *out=SpCompressLeafRecipe64{pole_a,middle,pole_b,first,second,neighbor,twin,virtual_id};true
}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_parallel_poles_ffi_u64(p:*const SpCompressLogicalPlan64,node:u32,out:*mut u32)->bool{
    if p.is_null()||out.is_null(){return false;}let Some(poles)=(*p).plan.parallel_poles(node)else{return false;};*out=poles[0];*out.add(1)=poles[1];true
}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_logical_plan_heap_bytes_u64(p:*const SpCompressLogicalPlan64)->u64{
    if p.is_null(){return 0;}(*p).plan.heap_bytes()
}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_native_rigid_reader_create_ffi_u64(p:*const SpCompressLogicalPlan64,node:u32)->*mut SpCompressNativeRigidReader64{
    if p.is_null(){return ptr::null_mut();}
    let Some(reader)=NativeRigidReader::new(&(*p).plan,node)else{return ptr::null_mut();};
    Box::into_raw(Box::new(SpCompressNativeRigidReader64{plan:p,reader}))
}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_native_rigid_reader_free_ffi_u64(p:*mut SpCompressNativeRigidReader64){if !p.is_null(){drop(Box::from_raw(p));}}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_native_rigid_reader_view_ffi_u64(p:*const SpCompressNativeRigidReader64)->SpCompressNativeRigidView64{
    if p.is_null(){return SpCompressNativeRigidView64{node_count:0,mapping_ptr:ptr::null(),edge_count:0};}
    let r=&(*p).reader;
    SpCompressNativeRigidView64{node_count:r.mapping.len() as u32,mapping_ptr:r.mapping.as_ptr(),edge_count:r.edge_count}
}
#[no_mangle]
pub unsafe extern "C" fn sp_compress_native_rigid_reader_edge_ffi_u64(p:*const SpCompressNativeRigidReader64,index:u32,out:*mut NativeRigidEdge)->bool{
    if p.is_null()||out.is_null(){return false;}let p=&*p;
    let Some(e)=p.reader.edge(&(*p.plan).plan,index)else{return false;};*out=e;true
}
