# Benchmarks

## How to Read These Results
- Host order: `Golden Cove / Willow Cove` (`-` means not measured).
- Direction: lower `ns/op` is better; higher `GiB/s` and speedup ratios are better.
- Geometry & byte accounting: reference cellular geometry (`symbol_len = 1200`, `window = 64`, `dc = 3`, `gen_k = 32`, `stride = 32`, `m = 16`, `gen_retain = 8`). Encoder calls (`hdpc/*`) process `1200 B` per op. Stream ingest replays `2048` sources (`1` LDPC repair per `8` sources, `2` proactive HDPC repairs per generation, retiring `128` symbols behind the frontier): `stream/ingest/clean` measures `2432` ingests (`2918400 B`), and `stream/ingest/burst` drops `12` sources every `512` symbols (`48` total across `2048` sources -> `2384` ingests, `2860800 B`), stalling peeling and forcing unified GF(256) residual solves via `gfm::hybrid::Hybrid`.
- Marked cells (`*`) would denote round-to-round spread `(max - min) / median > 5.0%`.

## Hosts & Provenance
| Host | Microarchitecture | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Intel Core i7-12700K | Golden Cove | V3+GFNI (AVX2, GFNI) | Linux 7.2.6 (CachyOS) | `rustc 1.100.1` | `0.2.0` |
| Intel Core i5-1135G7 | Willow Cove | V4 (AVX-512) | Linux 7.2.7 (Arch Linux) | `rustc 1.100.1` | `0.2.0` |

## Competitor Coverage & Self-Baselines (Native Best Tier vs `SIMD_BACKEND=scalar`)
No direct permissive Rust competitor found for streaming sliding-window LDPC paired with overlapping-generation GF(256) HDPC erasure coding. Each public-API surface in `benches/codec.rs` (`--features simd512`) compares native runtime dispatch (`V3+GFNI` / `V4`) against `SIMD_BACKEND=scalar`:

| Operation | Benchmark | Shape / Scope | Native (`ns/op`) | Scalar (`ns/op`) | Speedup (`x`) | Native (`GiB/s`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| HDPC source encode fold | `hdpc/push_source` | `1200 B` payload | 216 / 304 | 15800 / 30400 | 73.0 / 100 | 5.18 / 3.68 |
| LDPC repair emit | `hdpc/emit_ldpc_repair` | `1200 B` payload | 60.8 / 128 | 72.6 / 169 | 1.19 / 1.32 | 18.4 / 8.73 |
| End-to-end stream ingest (clean) | `stream/ingest/clean` | `2432` ingests (`2918400 B`) | 361000 / 727000 | 2420000 / 4330000 | 6.72 / 5.96 | 7.54 / 3.74 |
| End-to-end stream ingest (burst loss) | `stream/ingest/burst` | `2384` ingests (`2860800 B`) | 636000 / 1210000 | 2850000 / 5070000 | 4.47 / 4.21 | 4.19 / 2.21 |

## Unstable Cells
None; all measured cells exhibited round-to-round spread `(max - min) / median <= 1.5%` across all 3 rounds on both hosts.

## Caveats & Measurement Details
- Every run executed pinned to a single isolated CPU core under exclusive host lock with `RAYON_NUM_THREADS=1` and ASLR disabled (`setarch -R`).
- Criterion configuration: `0.50 s` warmup, `1.50 s` measurement window, `20` samples per measurement, interleaved native/scalar pairs over 3 rounds per host (`bench` profile with `lto = "thin"`, `codegen-units = 1`).
- `hdpc/push_source` folds into `m = 16` GF(256) repair accumulators via `fgf::ops::mul_add`; `stream/ingest/clean` includes incremental HDPC checking via `fgf` kernels and `stream/ingest/burst` additionally invokes `fgraph::peel` + `gfm::hybrid::Hybrid` dense GF(256) residual elimination.
- Internal-only microbenchmarks gated behind `--features internals` (`symbol/*`, `solver/*`) are excluded from this public-surface report.
