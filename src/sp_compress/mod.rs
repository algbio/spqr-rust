pub mod adj;
pub mod arena;
pub mod direct;
pub(crate) mod direct_compact_query;
pub(crate) mod direct_wide;
#[allow(unsafe_code)]
pub mod ffi;
pub mod integration;
pub mod iso;
#[allow(unsafe_code)]
pub(crate) mod parked_catalogue;
pub mod logical_plan;
pub mod logical_plan64;
#[allow(unsafe_code)]
pub mod ffi_logical64;
pub mod pmap;
pub(crate) mod pmap32;
pub mod reconstruct;
pub mod reconstruct_wide;
pub mod reduction;
pub(crate) mod reduction32;
pub mod types;
pub(crate) mod types32;

pub use integration::{
    compress_and_build_spqr, compress_and_build_spqr_borrowed, CompressAndSpqrResult,
};
pub use reduction::{compress, compress_borrowed};
pub use types::{
    child_as_edge, child_as_macro, child_is_edge, child_is_macro, make_child_edge,
    make_child_macro, ChildRef, CompressionInput, CompressionResult, CompressionStats, CoreEdge,
    InputEdge, SpNode, SpNodeId, SpTree, INVALID_SP_NODE, SP_KIND_PARALLEL, SP_KIND_SERIES,
};
pub mod wide;
