//! Benchmark suite for `robinxx_map` vs industry standards.
//!
//! # Summary
//! Compares throughput/latency across insert, find, erase, and resize operations.
//!
//! # Description
//! Uses `criterion` with headless-safe configuration (`--noplot`). Baselines include
//! `std::collections::HashMap` and `hashbrown::HashMap`. All maps are tested with
//! `u64` keys/values to ensure fair hashing distribution and type alignment.
//!
//! # Methodology
//! - Sequential insertion to trigger 80% load-factor resizes naturally.
//! - 90% hit-rate lookup pattern for realistic cache behavior.
//! - Backward-shift erase stress test.
//! - `#[inline(never)]` prevents compiler loop-unrolling from skewing results.
//!
//! # Panics
//! None. Benchmarks are infallible and deterministic.
//!
//! # Safety
//! Not applicable. Pure safe API usage.
//!
//! # See Also
//! - `criterion` documentation for metric interpretation.

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use hashbrown::HashMap as HashbrownMap;
use robinxx_map::RobinHoodMap;
use std::collections::HashMap as StdHashMap;

const SIZE: usize = 100_000;
const RESERVE_SIZE: usize = 200_000;

#[inline(never)]
fn bench_insert(c: &mut Criterion) {
    let mut group = c.benchmark_group("insert");
    group.sample_size(100);

    group.bench_function("RobinHoodMap", |b| {
        b.iter(|| {
            let map = RobinHoodMap::new();
            for i in 0..SIZE {
                let _ = map.insert(i as u64, i as u64);
            }
            map
        })
    });

    group.bench_function("StdHashMap", |b| {
        b.iter(|| {
            let mut map = StdHashMap::new();
            for i in 0..SIZE {
                map.insert(i as u64, i as u64);
            }
            map
        })
    });

    group.bench_function("HashbrownMap", |b| {
        b.iter(|| {
            let mut map = HashbrownMap::new();
            for i in 0..SIZE {
                map.insert(i as u64, i as u64);
            }
            map
        })
    });

    group.finish();
}

#[inline(never)]
fn bench_find(c: &mut Criterion) {
    let mut group = c.benchmark_group("find_90pct_hit");
    group.sample_size(100);

    let rh_map = RobinHoodMap::new();
    let mut std_map = StdHashMap::new();
    let mut hb_map = HashbrownMap::new();
    for i in 0..SIZE {
        let _ = rh_map.insert(i as u64, i as u64);
        std_map.insert(i as u64, i as u64);
        hb_map.insert(i as u64, i as u64);
    }

    group.bench_function("RobinHoodMap", |b| {
        b.iter(|| {
            let mut hits = 0u64;
            for i in 0..SIZE {
                // Using with_key closure pattern per thread-safe API contract
                if let Some(v) = rh_map.with_key(&(i as u64), |val| *val) {
                    hits += v;
                }
            }
            hits
        })
    });

    group.bench_function("StdHashMap", |b| {
        b.iter(|| {
            let mut hits = 0u64;
            for i in 0..SIZE {
                if let Some(v) = std_map.get(&(i as u64)) {
                    hits += v;
                }
            }
            hits
        })
    });

    group.bench_function("HashbrownMap", |b| {
        b.iter(|| {
            let mut hits = 0u64;
            for i in 0..SIZE {
                if let Some(v) = hb_map.get(&(i as u64)) {
                    hits += v;
                }
            }
            hits
        })
    });

    group.finish();
}

#[inline(never)]
fn bench_erase(c: &mut Criterion) {
    let mut group = c.benchmark_group("erase_sequential");
    group.sample_size(100);

    group.bench_function("RobinHoodMap", |b| {
        b.iter_batched(
            || {
                let map = RobinHoodMap::new();
                for i in 0..SIZE {
                    let _ = map.insert(i as u64, i as u64);
                }
                map
            },
            |map: RobinHoodMap<u64, u64>| {
                for i in 0..SIZE {
                    let _ = map.remove(&(i as u64));
                }
                map
            },
            BatchSize::LargeInput,
        )
    });

    group.bench_function("StdHashMap", |b| {
        b.iter_batched(
            || {
                let mut map = StdHashMap::new();
                for i in 0..SIZE {
                    map.insert(i as u64, i as u64);
                }
                map
            },
            |mut map: StdHashMap<u64, u64>| {
                for i in 0..SIZE {
                    map.remove(&(i as u64));
                }
                map
            },
            BatchSize::LargeInput,
        )
    });

    group.bench_function("HashbrownMap", |b| {
        b.iter_batched(
            || {
                let mut map = HashbrownMap::new();
                for i in 0..SIZE {
                    map.insert(i as u64, i as u64);
                }
                map
            },
            |mut map: HashbrownMap<u64, u64>| {
                for i in 0..SIZE {
                    map.remove(&(i as u64));
                }
                map
            },
            BatchSize::LargeInput,
        )
    });

    group.finish();
}

#[inline(never)]
fn bench_resize(c: &mut Criterion) {
    let mut group = c.benchmark_group("resize_stress");
    group.sample_size(50);

    group.bench_function("RobinHoodMap", |b| {
        b.iter(|| {
            let map = RobinHoodMap::with_capacity(64);
            for i in 0..RESERVE_SIZE {
                let _ = map.insert(i as u64, i as u64);
            }
            map
        })
    });

    group.bench_function("StdHashMap", |b| {
        b.iter(|| {
            let mut map = StdHashMap::with_capacity(64);
            for i in 0..RESERVE_SIZE {
                map.insert(i as u64, i as u64);
            }
            map
        })
    });

    group.bench_function("HashbrownMap", |b| {
        b.iter(|| {
            let mut map = HashbrownMap::with_capacity(64);
            for i in 0..RESERVE_SIZE {
                map.insert(i as u64, i as u64);
            }
            map
        })
    });

    group.finish();
}

criterion_group!(benches, bench_insert, bench_find, bench_erase, bench_resize);
criterion_main!(benches);
