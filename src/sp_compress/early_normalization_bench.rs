//! Optional benchmark that compares normalization orders while the tree is built. Never runs in CI.
//! Set BF_EARLY_NORM_BENCH_ORDER and _SHAPES, and run one process per order on one CPU
#![allow(unsafe_code)]
use super::*;
use super::early_normalization_tests::{record_plan_phases, reset_peak_rss, status_kib};
use crate::sp_compress::ffi::{self as cffi, QueryCoreTestMode, with_query_core_test_mode,
    with_wide_core_child_consume_min_edges};
use std::time::Instant;

struct Shape { nodes: u32, src: Vec<u32>, dst: Vec<u32> }

impl Shape {
    fn new() -> Self { Self { nodes: 0, src: Vec::new(), dst: Vec::new() } }
    fn node(&mut self) -> u32 { self.nodes += 1; self.nodes - 1 }
    fn edge(&mut self, a: u32, b: u32) { self.src.push(a); self.dst.push(b); }
    fn path(&mut self, a: u32, b: u32, len: u32) {
        let mut previous = a;
        for _ in 1..len { let x = self.node(); self.edge(previous, x); previous = x; }
        self.edge(previous, b);
    }
}

/// Test shapes are macro_grid (a 400x400 grid whose edges become small S/P pieces), wheel and K4 bricks.
fn shape(name: &str) -> Shape {
    let mut s = Shape::new();
    match name {
        "macro_grid" => {
            let w = 400u32;
            for _ in 0..w * w { s.node(); }
            let mut k = 0u32;
            let mut gadget = |s: &mut Shape, a: u32, b: u32| {
                match k % 5 {
                    0 => s.path(a, b, 2),
                    1 => s.path(a, b, 3),
                    2 => { s.path(a, b, 2); s.path(a, b, 2); }
                    3 => { s.edge(a, b); s.path(a, b, 2); }
                    _ => s.edge(a, b),
                }
                k += 1;
            };
            for y in 0..w { for x in 0..w {
                let v = y * w + x;
                if x + 1 < w { gadget(&mut s, v, v + 1); }
                if y + 1 < w { gadget(&mut s, v, v + w); }
            } }
        }
        "wheel" => {
            let rim = 300_000u32;
            let hub = s.node();
            let first = s.nodes;
            for _ in 0..rim { s.node(); }
            for v in 0..rim {
                s.edge(first + v, first + (v + 1) % rim);
                s.path(hub, first + v, 2);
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
        other => panic!("unknown shape {other}"),
    }
    s
}

#[test]
#[ignore]
fn early_normalization_order_benchmark() {
    let order = std::env::var("BF_EARLY_NORM_BENCH_ORDER").unwrap_or_else(|_| "early".into());
    let before = match order.as_str() { "early" => false, "old" => true, o => panic!("order {o}") };
    let phases_on = std::env::var_os("BF_EARLY_NORM_BENCH_PHASES").is_some();
    let shapes = std::env::var("BF_EARLY_NORM_BENCH_SHAPES").unwrap_or_else(|_| "macro_grid,wheel,bricks".into());
    for name in shapes.split(',') {
        let s = shape(name);
        let len = s.src.len() as u64;
        let mut degree = vec![0u8; s.nodes as usize];
        for (&a, &b) in s.src.iter().zip(&s.dst) {
            for v in [a, b] { if degree[v as usize] < 3 { degree[v as usize] += 1; } }
        }
        let contractible: Vec<u8> = degree.iter().map(|&d| u8::from(d == 2)).collect();
        drop(degree);

        let t = Instant::now();
        let h = with_query_core_test_mode(QueryCoreTestMode::ForcePacked, || {
            with_wide_core_child_consume_min_edges(0, || unsafe {
                cffi::sp_compress_indexed_query_consuming_ffi_u32(u64::from(s.nodes), s.src.as_ptr(), s.dst.as_ptr(),
                    len, contractible.as_ptr(), contractible.len() as u64)
            })
        });
        let core_us = t.elapsed().as_micros();
        assert!(!h.is_null());
        assert_eq!(unsafe { cffi::sp_compress_success(h) }, 1);
        let (route, consumed, stats) = match unsafe { &*h } {
            cffi::SpCompressHandle::WideQueryPackedCore(r) => ("packed", !r.core_children.is_empty(), r.macro_tree.stats.clone()),
            cffi::SpCompressHandle::WideWithSpqr(r) => ("plain", !r.core_children.is_empty(), r.macro_tree.stats.clone()),
            _ => panic!("unexpected handle"),
        };
        let rows: Vec<[u32; 2]> = s.src.iter().zip(&s.dst).map(|(&a, &b)| [a, b]).collect();
        drop(s);
        drop(contractible);
        let (rss_before_plan, _) = status_kib();

        reset_peak_rss();
        let t = Instant::now();
        let build = || with_normalize_before_packing(before, || unsafe {
            crate::sp_compress::ffi_logical64::sp_compress_handle_into_borrowed_logical_plan_ffi_u64(h, rows.as_ptr().cast(), len)
        });
        let (p, phases) = if phases_on { record_plan_phases(build) } else { (build(), Vec::new()) };
        let construct_us = t.elapsed().as_micros();
        let (_, hwm_after) = status_kib();
        let construct_peak = if phases_on { phases.iter().map(|p| p.peak_kib).max().unwrap_or(0) } else { hwm_after };
        assert!(!p.is_null());
        let mut plan = unsafe { crate::sp_compress::ffi_logical64::into_plan_for_test(p) };
        let raw_nodes = plan.raw_nodes.len();
        let compact = { let PlanBacking::Wide(b) = &plan.result; b.compact_macros.is_some() };
        let t = Instant::now();
        assert!(plan.prepare_readers());
        let prepare_us = t.elapsed().as_micros();
        let (rss_plan, _) = status_kib();
        let heap = plan.heap_bytes();

        let t = Instant::now();
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut mix = |x: u64| { hash = (hash ^ x).wrapping_mul(0x100_0000_01b3); };
        let mut scratch = LogicalSkeletonScratch::default();
        for node in 0..plan.node_types().len() as u32 {
            mix(u64::from(plan.node_types()[node as usize]));
            mix(u64::from(plan.node_parents()[node as usize]));
            mix(u64::from(plan.parent_edges()[node as usize]));
            mix(u64::from(plan.parent_twin_edges()[node as usize]));
            assert!(plan.materialize_skeleton_into(node, &mut scratch));
            for &v in scratch.mapping() { mix(u64::from(v)); }
            for e in scratch.edges() {
                mix(u64::from(e.source)); mix(u64::from(e.target)); mix(e.real_edge);
                mix(u64::from(e.neighbor_tree_node)); mix(u64::from(e.neighbor_edge_index));
            }
        }
        for &m in plan.real_edge_s_memberships() { mix(u64::from(m)); }
        let query_us = t.elapsed().as_micros();
        let nodes = plan.node_types().len();
        drop(scratch);
        drop(plan);
        let phase_text: Vec<String> = phases.iter().map(|p| format!("{}:{}:{}", p.phase, p.rss_kib, p.peak_kib)).collect();
        println!("EARLY_NORM_BENCH order={order} shape={name} route={route} consumed={consumed} input_edges={len} \
core_edges={} macros={} raw_nodes={raw_nodes} nodes={nodes} compact_macros={compact} \
core_us={core_us} construct_us={construct_us} prepare_us={prepare_us} plan_us={} query_us={query_us} \
rss_before_plan_kib={rss_before_plan} construct_peak_kib={construct_peak} rss_plan_kib={rss_plan} \
heap_bytes={heap} checksum={hash:016x} phases={}",
            stats.core_edges_count, stats.macro_count, construct_us + prepare_us,
            if phase_text.is_empty() { "-".to_string() } else { phase_text.join(",") });
    }
}
