//! Optional A/B benchmark of the core build. It never runs in CI
//! Choose the variant and shapes with BF_CORE_CHILD_BENCH_VARIANT and BF_CORE_CHILD_BENCH_SHAPES
use super::*;
use std::time::Instant;

fn status_kib(field: &str) -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status.lines().find(|l| l.starts_with(field))
        .and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Copy of the skeleton view layout, since its fields are private.
#[repr(C)]
struct SkeletonViewMirror {
    node_count: u32,
    mapping_ptr: *const u32,
    mapping_len: u32,
    edges_ptr: *const crate::sp_compress::logical_plan64::LogicalSkeletonEdge,
    edges_len: u32,
    cyclic_order: u8,
}
const _: () = assert!(std::mem::size_of::<SkeletonViewMirror>()
    == std::mem::size_of::<crate::sp_compress::ffi_logical64::SpCompressLogicalSkeletonView64>());

struct Shape { nodes: u32, src: Vec<u32>, dst: Vec<u32> }

impl Shape {
    fn new() -> Self { Self { nodes: 0, src: Vec::new(), dst: Vec::new() } }
    fn node(&mut self) -> u32 { self.nodes += 1; self.nodes - 1 }
    fn edge(&mut self, a: u32, b: u32) { self.src.push(a); self.dst.push(b); }
    /// Series parallel gadget between a and b, with `paths` parallel paths of `len` edges each.
    fn gadget(&mut self, a: u32, b: u32, paths: u32, len: u32) {
        for _ in 0..paths {
            let mut prev = a;
            for _ in 1..len { let x = self.node(); self.edge(prev, x); prev = x; }
            self.edge(prev, b);
        }
    }
}

/// Test shapes with 0.7M to 1M input edges each, such as grid, wheel, SP wheel,
/// ring of K4 bricks, P of R branches.
fn shape(name: &str) -> Shape {
    let mut s = Shape::new();
    match name {
        "grid" => {
            let w = 600u32;
            for _ in 0..w * w { s.node(); }
            for y in 0..w { for x in 0..w {
                let v = y * w + x;
                if x + 1 < w { s.edge(v, v + 1); }
                if y + 1 < w { s.edge(v, v + w); }
            } }
        }
        "wheel" => {
            let rim = 300_000u32;
            let hub = s.node();
            let first = s.nodes;
            for _ in 0..rim { s.node(); }
            for v in 0..rim {
                s.edge(first + v, first + (v + 1) % rim);
                let mid = s.node();
                s.edge(hub, mid); s.edge(mid, first + v);
            }
        }
        "sp" => {
            let rim = 50_000u32;
            let hub = s.node();
            let first = s.nodes;
            for _ in 0..rim { s.node(); }
            for v in 0..rim {
                let (a, b) = (first + v, first + (v + 1) % rim);
                s.gadget(a, b, 3, 3);
                s.gadget(hub, a, 2, 2 + v % 3);
            }
        }
        "bricks" => {
            let bricks = 140_000u32;
            for _ in 0..bricks { s.node(); }
            for i in 0..bricks {
                let (a, b) = (i, (i + 1) % bricks);
                let (x, y) = (s.node(), s.node());
                s.edge(a, x); s.edge(a, y); s.edge(b, x); s.edge(b, y); s.edge(x, y); s.edge(a, b);
                if i % 7 == 0 { s.edge(a, b); }
            }
        }
        "branches" => {
            let branches = 180_000u32;
            let (a, b) = (s.node(), s.node());
            for _ in 0..branches {
                let (x, y) = (s.node(), s.node());
                s.edge(a, x); s.edge(a, y); s.edge(x, y); s.edge(x, b); s.edge(y, b);
            }
        }
        other => panic!("unknown shape {other}"),
    }
    s
}

// SHIM-BEGIN (the baseline copy puts the usual call here)
const BENCH_SOURCE: &str = "patched";
fn bench_core_phase(mut tree: crate::sp_compress::wide::SpTree, consuming: bool) -> Box<CompressAndWideSpqrResult> {
    let (spqr, inv, children) = with_wide_core_child_consume_min_edges(0, || {
        build_core_spqr_wide_policy(&mut tree, None, false, consuming)
    });
    Box::new(make_wide_spqr_result(tree, spqr, inv, children))
}
fn bench_consumed(r: &CompressAndWideSpqrResult) -> bool { !r.core_children.is_empty() }
// SHIM-END

#[test]
#[ignore]
#[allow(unsafe_code)]
fn wide_core_children_constructor_benchmark() {
    let variant = std::env::var("BF_CORE_CHILD_BENCH_VARIANT").unwrap_or_else(|_| "established".into());
    let consuming = match variant.as_str() { "established" => false, "consuming" => true, v => panic!("variant {v}") };
    let shapes = std::env::var("BF_CORE_CHILD_BENCH_SHAPES").unwrap_or_else(|_| "grid,wheel,sp,bricks,branches".into());
    for name in shapes.split(',') {
        let s = shape(name);
        let len = s.src.len() as u64;
        let mut degree = vec![0u8; s.nodes as usize];
        for (&a, &b) in s.src.iter().zip(&s.dst) {
            for v in [a, b] { if degree[v as usize] < 3 { degree[v as usize] += 1; } }
        }
        let contractible: Vec<u8> = degree.iter().map(|&d| u8::from(d == 2)).collect();
        let rss_input = status_kib("VmRSS:");

        let t = Instant::now();
        let cr = try_compress_degree2_direct_indexed_u32(u64::from(s.nodes), &s.src, &s.dst, &contractible)
            .unwrap_or_else(|| {
                let wide = wide_edges_from_arrays(&s.src, &s.dst).unwrap();
                crate::sp_compress::wide::compress_borrowed_remapped(u64::from(s.nodes), &wide, &contractible)
            });
        assert!(cr.success);
        let reduce_us = t.elapsed().as_micros();
        let core_edges = cr.tree.core_edges.len();
        let rss_reduced = status_kib("VmRSS:");

        let t = Instant::now();
        let result = bench_core_phase(cr.tree, consuming);
        let core_us = t.elapsed().as_micros();
        let rss_core = status_kib("VmRSS:");
        let consumed = bench_consumed(&result);
        assert_eq!(consumed, consuming, "seam must force the consuming route");

        let rows: Vec<[u32; 2]> = s.src.iter().zip(&s.dst).map(|(&a, &b)| [a, b]).collect();
        drop(s);
        let h = Box::into_raw(Box::new(SpCompressHandle::WideWithSpqr(result)));
        let t = Instant::now();
        let plan = unsafe {
            crate::sp_compress::ffi_logical64::sp_compress_handle_into_borrowed_logical_plan_ffi_u64(
                h, rows.as_ptr().cast(), len)
        };
        assert!(!plan.is_null());
        assert!(unsafe { crate::sp_compress::ffi_logical64::sp_compress_logical_plan_prepare_readers_ffi_u64(plan) });
        let plan_us = t.elapsed().as_micros();
        let rss_plan = status_kib("VmRSS:");
        let heap = unsafe { crate::sp_compress::ffi_logical64::sp_compress_logical_plan_heap_bytes_u64(plan) };

        let t = Instant::now();
        let view = unsafe { crate::sp_compress::ffi_logical64::sp_compress_logical_plan_get_view_u64(plan) };
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |x: u64| { hash = (hash ^ x).wrapping_mul(0x100_0000_01b3); };
        let reader = crate::sp_compress::ffi_logical64::sp_compress_logical_reader_create_ffi_u64();
        for node in 0..view.node_count {
            unsafe {
                mix(u64::from(*view.node_types_ptr.add(node as usize)));
                mix(u64::from(*view.node_parents_ptr.add(node as usize)));
                let sk = crate::sp_compress::ffi_logical64::sp_compress_logical_reader_skeleton_ffi_u64(plan, reader, node);
                let sk: SkeletonViewMirror = std::mem::transmute(sk);
                let mapping = std::slice::from_raw_parts(sk.mapping_ptr, sk.mapping_len as usize);
                let edges = std::slice::from_raw_parts(sk.edges_ptr, sk.edges_len as usize);
                mix(u64::from(sk.node_count)); mix(u64::from(sk.cyclic_order));
                for &v in mapping { mix(u64::from(v)); }
                for e in edges {
                    mix(u64::from(e.source)); mix(u64::from(e.target)); mix(e.real_edge);
                    mix(u64::from(e.neighbor_tree_node)); mix(u64::from(e.neighbor_edge_index));
                }
            }
        }
        unsafe {
            crate::sp_compress::ffi_logical64::sp_compress_logical_reader_free_ffi_u64(reader);
        }
        let query_us = t.elapsed().as_micros();
        unsafe { crate::sp_compress::ffi_logical64::sp_compress_logical_plan_free_u64(plan) };
        println!("CORE_CHILD_BENCH source={BENCH_SOURCE} variant={variant} shape={name} input_edges={len} core_edges={core_edges} consumed={consumed} \
reduce_us={reduce_us} core_us={core_us} plan_us={plan_us} query_us={query_us} constructor_us={} \
rss_input_kib={rss_input} rss_reduced_kib={rss_reduced} rss_core_kib={rss_core} rss_plan_kib={rss_plan} hwm_kib={} heap_bytes={heap} nodes={} checksum={hash:016x}",
            core_us + plan_us, status_kib("VmHWM:"), view.node_count);
    }
}
