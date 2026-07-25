//! Mix-DPC performance harness.
//!
//! Covers four levels, cheapest first:
//!
//! 1. `symbol/*`  — the GF(2)/GF(256) byte kernels everything else is built on.
//! 2. `hdpc/*`    — encoder generation fold, the dominant sender cost.
//! 3. `solver/*`  — the dense residual solve, the dominant receiver cost.
//! 4. `stream/*`  — end-to-end ingest, clean path vs. burst-loss path. The gap
//!    between these two is the headline latency number.
//!
//! The `symbol` and `solver` groups measure layers that are not part of the
//! public API, so they only run under `cargo bench --features internals`.
//!
//! Compare against a baseline with
//! `cargo bench -- --save-baseline <name>` / `--baseline <name>`.

#[cfg(feature = "internals")]
use criterion::BenchmarkId;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

use mix_dpc::HdpcHeader;
use mix_dpc::RepairHeader;
use mix_dpc::codec::{Config, Decoder, Encoder};
#[cfg(feature = "internals")]
use mix_dpc::internals::solver::{self, Row};
#[cfg(feature = "internals")]
use mix_dpc::internals::symbol::{scale_xor_into, xor_into};
use mix_dpc::rng::SplitMix64;

#[cfg(not(feature = "internals"))]
fn bench_symbol(_: &mut Criterion) {}
#[cfg(not(feature = "internals"))]
fn bench_solver(_: &mut Criterion) {}

/// Payload size used throughout: a realistic UDP symbol under a 1500 B MTU.
const SYMBOL_LEN: usize = 1200;

fn filled(seed: u64, len: usize) -> Vec<u8> {
    let mut rng = SplitMix64::new(seed);
    (0..len).map(|_| (rng.next_u64() & 0xff) as u8).collect()
}

// ---------------------------------------------------------------------------
// 1. Symbol kernels
// ---------------------------------------------------------------------------

#[cfg(feature = "internals")]
fn bench_symbol(c: &mut Criterion) {
    let mut g = c.benchmark_group("symbol");
    g.throughput(Throughput::Bytes(SYMBOL_LEN as u64));

    let src = filled(1, SYMBOL_LEN);
    let mut dst = filled(2, SYMBOL_LEN);

    g.bench_function("xor_into", |b| {
        b.iter(|| xor_into(black_box(&mut dst), black_box(&src)))
    });

    // c=1 short-circuits to xor_into; c=0 returns early. 0x53 is the real path.
    g.bench_function("scale_xor_into", |b| {
        b.iter(|| scale_xor_into(black_box(&mut dst), black_box(&src), black_box(0x53)))
    });

    g.finish();
}

// ---------------------------------------------------------------------------
// 2. HDPC encode
// ---------------------------------------------------------------------------

/// Reference cellular geometry, as recommended in the README.
const CFG: Config = Config {
    symbol_len: SYMBOL_LEN,
    window: 64,
    dc: 3,
    gen_k: 32,
    stride: 32,
    m: 16,
    gen_retain: 8,
};

fn bench_encode(c: &mut Criterion) {
    let cfg = CFG;
    let mut g = c.benchmark_group("hdpc");
    // One source symbol in; `m` symbol-sized GF(256) passes out.
    g.throughput(Throughput::Bytes(SYMBOL_LEN as u64));

    let sym = filled(3, SYMBOL_LEN);
    let mut enc = Encoder::new(cfg).unwrap();
    g.bench_function("push_source", |b| {
        b.iter(|| {
            enc.push_source(black_box(&sym));
            enc.take_completed_generations();
        })
    });

    let mut enc = Encoder::new(cfg).unwrap();
    let mut out = vec![0u8; SYMBOL_LEN];
    for _ in 0..cfg.window {
        enc.push_source(&sym);
    }
    enc.take_completed_generations();
    g.bench_function("emit_ldpc_repair", |b| {
        b.iter(|| black_box(enc.emit_ldpc_repair(black_box(&mut out))))
    });

    g.finish();
}

// ---------------------------------------------------------------------------
// 3. Residual solve
// ---------------------------------------------------------------------------

/// `(unknowns, per-row terms, per-row RHS)` — the owned backing for `Row`s.
#[cfg(feature = "internals")]
type Residual = (Vec<u64>, Vec<Vec<(u64, u8)>>, Vec<Vec<u8>>);

/// A residual shaped like a real stall: `n` missing symbols covered by `n/2`
/// sparse GF(2) LDPC rows (degree 3) and `n` dense GF(256) HDPC rows, so the
/// system is solvable and the solver does full elimination work.
#[cfg(feature = "internals")]
fn residual(n: usize) -> Residual {
    let unknowns: Vec<u64> = (0..n as u64).collect();
    let mut rng = SplitMix64::new(0xB0A7);
    let mut terms_all = Vec::new();
    let mut rhs_all = Vec::new();

    for _ in 0..n / 2 {
        let mut terms = Vec::with_capacity(3);
        while terms.len() < 3 {
            let i = rng.below(n as u32) as u64;
            if !terms.iter().any(|&(j, _)| j == i) {
                terms.push((i, 1u8));
            }
        }
        terms_all.push(terms);
        rhs_all.push(filled(rng.next_u64(), SYMBOL_LEN));
    }
    for _ in 0..n {
        terms_all.push(
            (0..n as u64)
                .map(|i| (i, (rng.next_u64() % 255 + 1) as u8))
                .collect(),
        );
        rhs_all.push(filled(rng.next_u64(), SYMBOL_LEN));
    }
    (unknowns, terms_all, rhs_all)
}

#[cfg(feature = "internals")]
fn bench_solver(c: &mut Criterion) {
    let mut g = c.benchmark_group("solver");
    // 4: a typical short burst. 12: the burst the baseline probe models.
    // 32: a whole generation lost, the worst case retirement still allows.
    for n in [4usize, 12, 32] {
        let (unknowns, terms_all, rhs_all) = residual(n);
        let rows: Vec<Row> = terms_all
            .iter()
            .zip(rhs_all.iter())
            .map(|(terms, rhs)| Row { terms, rhs })
            .collect();
        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                black_box(solver::solve(
                    black_box(&unknowns),
                    black_box(&rows),
                    SYMBOL_LEN,
                ))
            })
        });
    }
    g.finish();
}

// ---------------------------------------------------------------------------
// 4. End-to-end ingest
// ---------------------------------------------------------------------------

/// One pre-encoded stream: sources plus the repairs the reference emission
/// policy would produce (1 LDPC repair / 8 sources, 2 proactive HDPC repairs
/// per generation).
struct Encoded {
    cfg: Config,
    sources: Vec<Vec<u8>>,
    /// `after_index -> (header, bytes)`.
    ldpc: Vec<(u64, RepairHeader, Vec<u8>)>,
    /// `after_index -> (gen_id, repair_local, bytes)`.
    hdpc: Vec<(u64, u64, usize, Vec<u8>)>,
}

const N: usize = 2048;
const LDPC_PERIOD: u64 = 8;
const M_PROACTIVE: usize = 2;
/// Retire this far behind the newest index, as the stream layer would.
const RETIRE_LAG: u64 = 128;

fn encode_stream() -> Encoded {
    let cfg = CFG;
    let mut enc = Encoder::new(cfg).unwrap();
    let (mut sources, mut ldpc, mut hdpc) = (Vec::with_capacity(N), Vec::new(), Vec::new());
    let mut out = vec![0u8; SYMBOL_LEN];

    for i in 0..N as u64 {
        let s = filled(0x5EED ^ i, SYMBOL_LEN);
        let idx = enc.push_source(&s);
        sources.push(s);
        if idx.is_multiple_of(LDPC_PERIOD) {
            let h = enc.emit_ldpc_repair(&mut out);
            ldpc.push((idx, h, out.clone()));
        }
        for g in enc.take_completed_generations() {
            for j in 0..M_PROACTIVE {
                if let Some(r) = enc.hdpc_repair(g, j) {
                    hdpc.push((idx, g, j, r.to_vec()));
                }
            }
        }
    }
    Encoded {
        cfg,
        sources,
        ldpc,
        hdpc,
    }
}

/// Replay the stream into a fresh decoder, dropping sources for which `lost`
/// holds. Returns the number of ingest calls made, so throughput is per-ingest.
fn replay(e: &Encoded, lost: impl Fn(u64) -> bool) -> u64 {
    let mut dec = Decoder::new(e.cfg).unwrap();
    let mut ingests = 0u64;
    let mut ldpc = e.ldpc.iter().peekable();
    let mut hdpc = e.hdpc.iter().peekable();

    for (i, s) in e.sources.iter().enumerate() {
        let idx = i as u64;
        if !lost(idx) {
            dec.ingest_source(idx, s);
            ingests += 1;
        }
        while let Some((after, h, d)) = ldpc.next_if(|(a, _, _)| *a == idx) {
            let _ = after;
            dec.ingest_ldpc_repair(*h, d);
            ingests += 1;
        }
        while let Some((_, g, j, d)) = hdpc.next_if(|(a, _, _, _)| *a == idx) {
            dec.ingest_hdpc_repair(
                HdpcHeader {
                    gen_id: *g,
                    repair_local: *j as u16,
                },
                d,
            );
            ingests += 1;
        }
        if idx >= RETIRE_LAG {
            dec.retire_below(idx - RETIRE_LAG);
        }
    }
    black_box(dec.residual_deficiency());
    ingests
}

fn bench_stream(c: &mut Criterion) {
    let e = encode_stream();
    let mut g = c.benchmark_group("stream");
    g.sample_size(20);

    // Clean path: systematic symbols pass straight through, no solve.
    let n_clean = replay(&e, |_| false);
    g.throughput(Throughput::Elements(n_clean));
    g.bench_function("ingest/clean", |b| {
        b.iter(|| black_box(replay(&e, |_| false)))
    });

    // Burst path: a 12-symbol burst every 512 symbols (~2.3% loss), which stalls
    // peeling and forces the dense residual solve.
    let burst = |i: u64| (100..112).contains(&(i % 512));
    let n_burst = replay(&e, burst);
    g.throughput(Throughput::Elements(n_burst));
    g.bench_function("ingest/burst", |b| b.iter(|| black_box(replay(&e, burst))));

    g.finish();
}

criterion_group!(
    benches,
    bench_symbol,
    bench_encode,
    bench_solver,
    bench_stream
);
criterion_main!(benches);
