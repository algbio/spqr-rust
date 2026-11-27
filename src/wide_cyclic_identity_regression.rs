//! Tests that bridges skipped by the cyclic block builder do not add vertices to the block.
use super::super::WideBCTree;

#[test]
fn skipped_bridges_do_not_become_cyclic_block_vertices() {
    for (nodes, src, dst, block_nodes, block_edges, cuts) in [
        (4, vec![0u64, 0, 1, 2], vec![1u64, 1, 2, 3], 2, 2, vec![1u64, 2]),
        (5, vec![0, 1, 2, 2, 3], vec![1, 2, 0, 3, 4], 3, 3, vec![2, 3]),
        (2, vec![0, 0], vec![1, 1], 2, 2, vec![]),
        (3, vec![0, 1, 2], vec![1, 2, 0], 3, 3, vec![]),
    ] {
        let low_src: Vec<u32> = src.iter().map(|&v| v as u32).collect();
        let low_dst: Vec<u32> = dst.iter().map(|&v| v as u32).collect();
        let high = vec![0u8; src.len()];
        for workers in [1, 16] {
            let tree = WideBCTree::from_packed_edge_arrays_cyclic_compact(
                nodes, &low_src, &high, &low_dst, &high, workers,
            ).unwrap();
            assert_eq!(tree.num_blocks(), 1);
            assert_eq!(tree.block(0).node_count, block_nodes);
            assert_eq!(tree.block(0).edge_count, block_edges);
            assert_eq!(tree.cut_vertices(), cuts);
            let plain = WideBCTree::from_edge_arrays_cyclic(nodes, &src, &dst).unwrap();
            assert_eq!(plain.block(0).node_count, block_nodes);
            assert_eq!(plain.block(0).edge_count, block_edges);
            assert_eq!(tree.cut_vertices(), plain.cut_vertices());
        }
    }
}
