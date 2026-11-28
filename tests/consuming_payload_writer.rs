//! Tests on a small graph that the SPQR writer frees its arrays one at a time and refuses old views after that.
use spqr_rust::ffi::*;
use std::{mem::MaybeUninit, ptr};

unsafe fn result() -> *mut SpqrPayloadResult64 {
    let src = [0u64, 0, 0, 1, 1, 2];
    let dst = [1u64, 2, 3, 2, 3, 3];
    let graph = spqr_graph_from_arrays_u64(4, src.as_ptr(), dst.as_ptr(), 6);
    assert!(!graph.is_null());
    let result = spqr_build_u64_simple_payload_releasing(graph);
    spqr_graph_free_u64(graph);
    assert!(!result.is_null());
    result
}

#[test]
fn consuming_writer_rejects_stale_views_and_preserves_independent_columns() {
    unsafe {
        let writer = spqr_payload_result_into_writer_u64(result());
        let mut snapshot = MaybeUninit::<SpqrPayloadWriterView64>::uninit();
        assert!(!spqr_payload_writer_view_u64(writer, ptr::null_mut()));
        assert!(!spqr_payload_writer_view_u64(ptr::null(), snapshot.as_mut_ptr()));
        assert!(spqr_payload_writer_view_u64(writer, snapshot.as_mut_ptr()));
        let snapshot = snapshot.assume_init();
        assert_eq!(snapshot.flags & 1, 0);
        let count = snapshot.columns.skeleton_edges;
        let mut edges = vec![MaybeUninit::<spqr_rust::wide::SkeletonEdge>::uninit(); count as usize];
        assert!(!spqr_payload_writer_release_u64(writer, 1));
        assert!(!spqr_payload_writer_release_u64(writer, 99));
        for column in 0..6 {
            assert!(spqr_payload_writer_release_u64(writer, column));
            assert!(!spqr_payload_writer_release_u64(writer, column));
        }
        let mut stale = MaybeUninit::<SpqrPayloadWriterView64>::uninit();
        assert!(!spqr_payload_writer_view_u64(writer, stale.as_mut_ptr()));
        assert!(spqr_payload_writer_copy_skeleton_edges_u64(writer, 0, edges.as_mut_ptr().cast(), count));
        // the fallback must finish decoding before it can drop the twin tables
        assert!(!spqr_payload_writer_release_u64(writer, 6));
        assert!(spqr_payload_writer_release_u64(writer, 10));
        assert!(!spqr_payload_writer_copy_skeleton_edges_u64(writer, 0, ptr::null_mut(), 0));
        for column in 6..10 {
            assert!(spqr_payload_writer_release_u64(writer, column));
        }
        assert!(spqr_payload_writer_release_u64(writer, 11));
        let mut mapping = vec![u64::MAX; snapshot.columns.node_mapping as usize];
        assert!(spqr_payload_writer_copy_node_mapping_u64(writer, 0, mapping.as_mut_ptr(), mapping.len() as u64));
        assert!(mapping.iter().all(|&node| node < 4));
        assert!(spqr_payload_writer_release_u64(writer, 12));
        assert!(!spqr_payload_writer_copy_node_mapping_u64(writer, 0, ptr::null_mut(), 0));
        spqr_payload_writer_free_u64(writer);
    }
}

#[test]
fn consuming_writer_can_drop_after_every_partial_raw_write() {
    unsafe {
        let order = [0, 1, 2, 3, 4, 5, 10, 6, 7, 8, 9, 11, 12];
        for count in 0..=order.len() {
            let writer = spqr_payload_result_into_writer_u64(result());
            for &column in &order[..count] {
                assert!(spqr_payload_writer_release_u64(writer, column));
            }
            spqr_payload_writer_free_u64(writer);
        }
        assert!(spqr_payload_result_into_writer_u64(ptr::null_mut()).is_null());
        assert!(!spqr_payload_writer_release_u64(ptr::null_mut(), 0));
        spqr_payload_writer_free_u64(ptr::null_mut());
    }
}
