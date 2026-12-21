# Benchmarks

## How to Read These Results
- Host order: `Golden Cove / Willow Cove` (`-` means not measured).
- Direction: lower `ns/op` is better; higher `GiB/s` and speedup ratios are better.
- Geometry & byte accounting: reference cellular geometry (`symbol_len = 1200`, `window = 64`, `dc = 3`, `gen_k = 32`, `stride = 32`, `m = 16`, `gen_retain = 8`). Encoder calls (`hdpc/*`) process `1200 B` per op. Stream ingest replays `2048` sources (`1` LDPC repair per `8` sources, `2` proactive HDPC repairs per generation, retiring `128` symbols behind the frontier), excluding `Decoder` construction and teardown via `BatchSize::PerIteration`: `stream/ingest/clean` measures `2432` ingests (`2918400 B`), and `stream/ingest/burst` drops `12` sources every `512` symbols (`48` total across `2048` sources -> `2384` ingests, `2860800 B`), stalling peeling and forcing unified GF(256) residual solves via `gfm::hybrid::Hybrid`.
- Marked cells (`*`) denote round-to-round spread `(max - min) / median > 5.0%`.

## Hosts & Provenance
| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | V3+GFNI (AVX2, GFNI) | Linux 7.2.6 (CachyOS) | `rustc 1.100.1` | `0.2.0` |
| Intel Core i5-1135G7 | Willow Cove | V4 (AVX-512) | Linux 7.2.7 (Arch Linux) | `rustc 1.100.1` | `0.2.0` |

## Competitor Coverage & Self-Baselines (Native Best Tier vs `SIMD_BACKEND=scalar`)
No direct permissive Rust competitor found for streaming sliding-window LDPC paired with overlapping-generation GF(256) HDPC erasure coding. Each public-API surface in `benches/codec.rs` (`--features simd512`) compares native runtime dispatch (`V3+GFNI` / `V4`) against `SIMD_BACKEND=scalar` (`fgf 4.5.1`, `gfm 2.3.0`, `fgraph 0.1.1`):

| Operation | Benchmark | Shape / Scope | Native (`ns/op`) | Scalar (`ns/op`) | Speedup (`x`) | Native (`GiB/s`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| HDPC source encode fold | `hdpc/push_source` | `1200 B` payload | 215 / 365 | 17100 / 34100 | 79.8 / 93.5 | 5.21 / 3.06 |
| LDPC repair emit | `hdpc/emit_ldpc_repair` | `1200 B` payload | 51.6 / 103* | 59.3 / 125* | 1.15 / 1.22 | 21.7 / 10.9 |
| End-to-end stream ingest (clean) | `stream/ingest/clean` | `2432` ingests (`2918400 B`) | 253000 / 511000 | 2320000 / 4120000 | 9.16 / 8.07 | 10.7 / 5.32 |
| End-to-end stream ingest (burst loss) | `stream/ingest/burst` | `2384` ingests (`2860800 B`) | 386000 / 745000 | 2520000 / 4480000 | 6.52 / 6.01 | 6.90 / 3.58 |

## Unstable Cells
| Host | Benchmark | Tier | Spread `(max - min) / median` | Note |
| --- | --- | --- | ---: | --- |
| Intel Core i5-1135G7 | `hdpc/emit_ldpc_repair` | Native (V4) | 7.66% | First round dipped lower than rounds 2–3 on the low-power laptop core |
| Intel Core i5-1135G7 | `hdpc/emit_ldpc_repair` | Scalar | 10.0% | Round 3 ran slower than rounds 1–2 on the low-power laptop core |

## Caveats & Measurement Details
- Every run executed pinned to a single isolated CPU core under exclusive host lock with `RAYON_NUM_THREADS=1` and ASLR disabled (`setarch -R`).
- Criterion configuration: `0.50 s` warmup, `1.50 s` measurement window, `20` samples per measurement, interleaved paired rounds (`base`, `base` with updated `benches/codec.rs`, candidate native, candidate scalar) over 3 rounds per host (`bench` profile with `lto = "thin"`, `codegen-units = 1`).
- `hdpc/push_source` (unchanged control between baseline and candidate in the same session: `215 / 365 ns` vs `215 / 365 ns`) folds into `m = 16` GF(256) repair accumulators via `fgf::ops::mul_add_scatter`; `stream/ingest/clean` reflects cached `verified_zero` HDPC rows, the bounded `HdpcRowStore` ring, and skipping `Decoder::resolve` on all-known LDPC repairs; `stream/ingest/burst` additionally exercises retained `gfm::hybrid::Hybrid` incremental `resolve_into` solves alongside `fgraph::peel`.
- Baseline-to-candidate paired deltas on the fixed `benches/codec.rs` harness in the same session: `hdpc/emit_ldpc_repair` `61.6 / 127` → `51.6 / 103` `ns/op` (`1.19 / 1.24x`), `stream/ingest/clean` `361000 / 724000` → `253000 / 511000` `ns/op` (`1.43 / 1.42x`), and `stream/ingest/burst` `644000 / 1200000` → `386000 / 745000` `ns/op` (`1.67 / 1.62x`).
- Internal-only microbenchmarks gated behind `--features internals` (`symbol/*`, `solver/*`) are excluded from this public-surface report.
