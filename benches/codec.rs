//! Mix-DPC performance harness.
//!
//! Covers four levels, cheapest first:
//!
//! 1. `symbol/*`  — the GF(2)/GF(256) byte kernels everything else is built on.
//! 2. `hdpc/*`    — encoder generation fold, the dominant sender cost.
//! 3. `solver/*`  — the unified GF(256) residual solve (`gfm::hybrid::Hybrid`),
//!    the dominant receiver cost on stalls.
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
use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

#[cfg(feature = "internals")]
use fgf::Elem;
#[cfg(feature = "internals")]
use gfm::hybrid::{Hybrid, Solution};
use mix_dpc::codec::{Config, Decoder, Encoder};
#[cfg(feature = "internals")]
use mix_dpc::internals::symbol::{Gf8, scale_xor_into, xor_into};
use mix_dpc::rng::SplitMix64;
use mix_dpc::{HdpcHeader, RepairHeader};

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
    let mut completed = Vec::with_capacity(4);
    g.bench_function("push_source", |b| {
        b.iter(|| {
            enc.push_source(black_box(&sym));
            completed.clear();
            enc.drain_completed_generations(&mut completed);
            black_box(&completed);
        })
    });

    let mut enc = Encoder::new(cfg).unwrap();
    let mut out = vec![0u8; SYMBOL_LEN];
    for _ in 0..cfg.window {
        enc.push_source(&sym);
    }
    enc.drain_completed_generations(&mut completed);
    g.bench_function("emit_ldpc_repair", |b| {
        b.iter(|| black_box(enc.emit_ldpc_repair(black_box(&mut out))))
    });

    g.finish();
}

// ---------------------------------------------------------------------------
// 3. Residual solve
// ---------------------------------------------------------------------------

#[cfg(feature = "internals")]
type BinaryRows = Vec<(Vec<u32>, Vec<u8>)>;
#[cfg(feature = "internals")]
type FieldRows = Vec<(Vec<u32>, Vec<Elem<Gf8>>, Vec<u8>)>;

/// A consistent, full-rank planted residual shaped like a real stall: `n`
/// missing symbols covered by `n/2` sparse GF(2) LDPC rows (degree 3) and `n`
/// dense Cauchy GF(256) HDPC rows so the solver performs full elimination and
/// back-substitution.
#[cfg(feature = "internals")]
fn planted_residual(n: usize) -> (Vec<Vec<u8>>, BinaryRows, FieldRows) {
    let planted: Vec<Vec<u8>> = (0..n)
        .map(|i| filled(0xB0A7 ^ (i as u64), SYMBOL_LEN))
        .collect();
    let mut rng = SplitMix64::new(0xB0A7);
    let mut ldpc_rows = Vec::with_capacity(n / 2);
    let mut hdpc_rows = Vec::with_capacity(n);

    for _ in 0..n / 2 {
        let mut support = Vec::with_capacity(3);
        while support.len() < 3 {
            let col = rng.below(n as u32);
            if !support.contains(&col) {
                support.push(col);
            }
        }
        support.sort_unstable();
        let mut rhs = vec![0u8; SYMBOL_LEN];
        for &col in &support {
            xor_into(&mut rhs, &planted[col as usize]);
        }
        ldpc_rows.push((support, rhs));
    }

    for r in 0..n {
        let support: Vec<u32> = (0..n as u32).collect();
        let mut coeffs = Vec::with_capacity(n);
        let mut rhs = vec![0u8; SYMBOL_LEN];
        for (col, src) in planted.iter().enumerate() {
            let c = Elem::<Gf8>::from_raw((col as u8) ^ ((n + r) as u8)).inv();
            scale_xor_into(&mut rhs, src, c.to_raw());
            coeffs.push(c);
        }
        hdpc_rows.push((support, coeffs, rhs));
    }

    (planted, ldpc_rows, hdpc_rows)
}

#[cfg(feature = "internals")]
fn solve_planted(n: usize, ldpc_rows: &BinaryRows, hdpc_rows: &FieldRows) -> Solution<Gf8> {
    let mut hybrid = Hybrid::<Gf8>::new(n, SYMBOL_LEN);
    for (support, rhs) in ldpc_rows {
        hybrid.push_binary_row(support, rhs);
    }
    for (support, coeffs, rhs) in hdpc_rows {
        hybrid.push_deferred_field_row(support, coeffs, rhs);
    }
    hybrid
        .solve()
        .expect("planted residual fixture must remain consistent")
}

#[cfg(feature = "internals")]
fn bench_solver(c: &mut Criterion) {
    let mut g = c.benchmark_group("solver");
    // 4: a typical short burst. 12: a mid-generation burst.
    // 32: a whole generation lost, the worst case retirement still allows.
    for n in [4usize, 12, 32] {
        let (planted, ldpc_rows, hdpc_rows) = planted_residual(n);
        let check = solve_planted(n, &ldpc_rows, &hdpc_rows);
        assert!(check.is_full_rank());
        for (col, expected) in planted.iter().enumerate() {
            assert!(check.is_determined(col));
            assert_eq!(check.value(col), &expected[..]);
        }

        g.throughput(Throughput::Elements(n as u64));
        g.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                black_box(solve_planted(
                    black_box(n),
                    black_box(&ldpc_rows),
                    black_box(&hdpc_rows),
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

/// Replay the stream into `dec`, dropping sources for which `lost` holds.
/// Returns the number of ingest calls made, so throughput is per-ingest.
fn replay(dec: &mut Decoder, e: &Encoded, lost: impl Fn(u64) -> bool) -> u64 {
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
    assert!(!dec.is_failed());
    black_box(dec.residual_deficiency());
    ingests
}

fn bench_stream(c: &mut Criterion) {
    let e = encode_stream();
    let mut g = c.benchmark_group("stream");
    g.sample_size(20);

    // Clean path: systematic symbols pass straight through, no solve.
    let mut probe = Decoder::new(e.cfg).unwrap();
    let n_clean = replay(&mut probe, &e, |_| false);
    g.throughput(Throughput::Elements(n_clean));
    g.bench_function("ingest/clean", |b| {
        b.iter_batched_ref(
            || Decoder::new(e.cfg).unwrap(),
            |dec| black_box(replay(dec, &e, |_| false)),
            BatchSize::PerIteration,
        )
    });

    // Burst path: a 12-symbol burst every 512 symbols (~2.3% loss), which stalls
    // peeling and forces the dense residual solve.
    let burst = |i: u64| (100..112).contains(&(i % 512));
    probe.reset();
    let n_burst = replay(&mut probe, &e, burst);
    g.throughput(Throughput::Elements(n_burst));
    g.bench_function("ingest/burst", |b| {
        b.iter_batched_ref(
            || Decoder::new(e.cfg).unwrap(),
            |dec| black_box(replay(dec, &e, burst)),
            BatchSize::PerIteration,
        )
    });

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
