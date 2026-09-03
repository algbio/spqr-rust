//! Small benchmark of SP compression on one block. Not a measure of a real run.

use spqr_rust::sp_compress::ffi::{sp_compress_reconstruct_ffi, sp_compress_reconstruct_graph_ffi};
use spqr_rust::sp_compress::InputEdge;
use spqr_rust::{EdgeId, Graph, NodeId};
use std::hint::black_box;
use std::time::Instant;

const EDGES: [(u32, u32); 8] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (0, 4),
    (4, 3),
    (0, 3),
    (0, 3),
    (0, 3),
];
const CONTRACTIBLE: [u8; 5] = [0, 1, 1, 0, 1];

fn inputs() -> (Graph, Vec<InputEdge>) {
    let mut graph = Graph::with_capacity(5, EDGES.len());
    graph.add_nodes_fast(5);
    let mut edges = Vec::with_capacity(EDGES.len());
    for (i, &(u, v)) in EDGES.iter().enumerate() {
        graph.add_edge(NodeId(u), NodeId(v));
        edges.push(InputEdge {
            u: NodeId(u),
            v: NodeId(v),
            original_edge_id: EdgeId(i as u32),
        });
    }
    (graph, edges)
}

fn run_legacy(iterations: usize, edges: &[InputEdge]) -> (u128, usize) {
    let start = Instant::now();
    let mut checksum = 0usize;
    for _ in 0..iterations {
        unsafe {
            let result = sp_compress_reconstruct_ffi(
                5,
                edges.as_ptr(),
                edges.len() as u32,
                edges.len() as u32 - 1,
                CONTRACTIBLE.as_ptr(),
                CONTRACTIBLE.len() as u32,
            );
            assert!(!result.is_null());
            checksum = checksum.wrapping_add((*result).tree.len());
            spqr_rust::ffi::spqr_result_free(result);
        }
    }
    (start.elapsed().as_nanos(), checksum)
}

fn run_borrowed(iterations: usize, graph: &Graph) -> (u128, usize) {
    let start = Instant::now();
    let mut checksum = 0usize;
    for _ in 0..iterations {
        unsafe {
            let result = sp_compress_reconstruct_graph_ffi(
                graph,
                CONTRACTIBLE.as_ptr(),
                CONTRACTIBLE.len() as u32,
            );
            assert!(!result.is_null());
            checksum = checksum.wrapping_add((*result).tree.len());
            spqr_rust::ffi::spqr_result_free(result);
        }
    }
    (start.elapsed().as_nanos(), checksum)
}

fn main() {
    let iterations = std::env::args()
        .nth(1)
        .map(|arg| arg.parse::<usize>().expect("iterations must be an integer"))
        .unwrap_or(200_000);
    let (graph, edges) = inputs();
    black_box(run_legacy(5_000, &edges));
    black_box(run_borrowed(5_000, &graph));
    for sample in 0..7 {
        let (legacy_ns, legacy_checksum) = run_legacy(iterations, &edges);
        let (borrowed_ns, borrowed_checksum) = run_borrowed(iterations, &graph);
        assert_eq!(legacy_checksum, borrowed_checksum);
        println!(
            "sample={sample} iterations={iterations} legacy_ns={legacy_ns} borrowed_ns={borrowed_ns} speedup={:.6} checksum={legacy_checksum}",
            legacy_ns as f64 / borrowed_ns as f64,
        );
    }
}
