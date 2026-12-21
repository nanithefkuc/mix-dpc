# AGENTS.md — `mix-dpc`

Crate-local authority for `mix-dpc` (Layer 4: standalone, systematic,
sliding-window **LDPC + HDPC** erasure code for latency-aware reliable UDP with
HARQ). Shared ecosystem rules live in `../AGENTS.md`, `../RULES.md`, and
`../CONTRIBUTING.md`.

## What this crate is

- **LDPC layer** (`src/internals/ldpc/`) — windowed sparse LT code over GF(2)
  backed by `fgraph::peel::Peeler`; XOR-only peeling handles the cheap bulk of
  recovery.
- **HDPC layer** (`src/internals/hdpc/`) — local MDS Cauchy parity over GF(256)
  using `fgf` scalar arithmetic and symbol kernels (`src/internals/symbol.rs`).
  Received repairs stay in a dense row store and merge with stalled LDPC rows
  (`fgraph::residual`) into one unified residual solve via
  `gfm::hybrid::Hybrid`, yielding the exact combined deficiency `|missing| - rank`,
  partial recovery, and cross-generation resolution.
- **Systematic & deadline-bounded** — source symbols travel unchanged; window
  width and column retirement are driven by caller-supplied TTLs.
- Optimization targets, in priority order: **latency → speed →
  undecodability-signal speed** (bursty cellular links with RTT jitter).

## Toolchain, Dependencies & Feature Matrix

- Package: `mix-dpc` (`publish = false`, git-distributed only, MIT).
- MSRV: Rust `1.93`, edition `2024`, `#![no_std]` + `alloc` (`extern crate alloc`),
  `#![forbid(unsafe_code)]`, `#![warn(missing_docs, missing_debug_implementations)]`.
- Runtime dependencies (SemVer caret floors per `U4`, `default-features = false`):
  - `fgf = "4.5.0"` (`features = ["alloc"]`) — GF(256) (`Gf8`) scalar
    arithmetic and runtime-dispatched byte/field kernels (`add_assign`,
    `mul_add`, `mul_assign`, `mul_add_scatter`).
  - `gfm = "2.3.0"` (`features = ["alloc"]`) — sparse-to-dense GF(256)
    hybrid elimination (`gfm::hybrid::Hybrid`).
  - `fgraph = "0.1.1"` (`features = ["residual"]`) — online sparse peeling
    (`Peeler`), bounded `VariableSet`, deterministic PRNG/neighbor sampling, and
    residual row bridge.
- Dev-dependencies: `wchannel` (`tag = "v0.2.0"`, noisy channel tests per `U8`)
  and `criterion = "0.8"` (non-wasm benchmarks).
- **Explicit exclusions (`U5`, `X4`):** NO `structmat`, NO soft-decision
  dependencies (`softmetric`, `bp-engine`, `sc-engine`, `ratematch`), NO runtime
  `rand`, and NO copyleft dependencies. Never hand-roll field loops, custom
  window rings, or dense solvers.
- Features:
  - `default = ["std", "simd"]`
  - `std` — forwards `std` to `fgf`, `gfm`, `fgraph`.
  - `simd` — implies `std`; forwards runtime-dispatched SIMD to `fgf`, `gfm`, `fgraph`.
  - `simd512` — implies `simd`; forwards opt-in AVX-512 to `fgf`, `gfm`, `fgraph`.
  - `internals` — visibility-only (`K5`), exposes `src/internals/` (`missing_docs`
    and `missing_debug_implementations` allowed only here) with no stability promise.

## Closed Public Module Surface (`A1`, `A2`)

Compatibility covers crate root re-exports (`MAX_DC` plus public types below)
and a closed 5-module surface:

| Module | Canonical Owned Surface |
| --- | --- |
| `mix_dpc::codec` | `Config`, `ReceiverLimits`, `Encoder`, `Decoder`, `Footprint` |
| `mix_dpc::error` | `ConfigError` (`#[non_exhaustive]`), `IngestError` (`#[non_exhaustive]`), `IngestOutcome` |
| `mix_dpc::packet` | `RepairHeader`, `HdpcHeader`, `HEADER_LEN_LDPC`, `HEADER_LEN_HDPC` |
| `mix_dpc::rng` | `SplitMix64` |
| `mix_dpc::stream` | `StreamConfig`, `StreamSender`, `StreamReceiver`, `SenderPolicy`, `Emission`, `RepairRequest` |

Surface rules: document every public item, provide `_into(&mut Vec<_>)` forms
for per-symbol/per-tick collections, expose no backend facts (`A2`), and add no
preset `Config` defaults.

## Error Classification & Failure Policy (`A3`)

| Path | Behavior | Mechanism |
| --- | --- | --- |
| Construction (`Config::validate`, `new`, `with_limits`) | Invalid geometry, `gen_retain`, or `ReceiverLimits` | `Result<_, ConfigError>` (`E4`) |
| Checked receiver (`try_*`) | Preflight rejections (`InvalidHeader`, `LiveSpanExceeded`, `IndexNotRepresentable`, `HorizonRegressed`) leave state unchanged; `Inconsistent` latches failure (`DecoderFailed` until `reset()`) | `Result<IngestOutcome, IngestError>` / `Result<_, IngestError>` (`E4`) |
| Legacy unchecked receiver | Preserves non-`Result` signatures under a **failure-latching policy** (rejections/contradictions latch failure safely rather than corrupting state) | Unchecked methods; prefer `try_*` for untrusted wire inputs |
| Symbol-width contract | Mismatched `symbol_len` slice/buffer on sender or hot-path contracts | Contextual panic (`E3`) |

## Invariants & Wire Format

- Parity graph lives in **symbol-index space**; TTL only caps window width and
  drives retirement. Repair neighbor sets are regenerated identically on both
  peers from `repair_index` (`SplitMix64`).
- Code is **systematic**: never re-derive a received source symbol.
- **Steady-state zero-alloc (`A4`):** proven by `tests/zero_alloc.rs` using an
  isolated counting `GlobalAlloc` (only `unsafe` residue; see `UNSAFE.md`).
- **HDPC Cauchy convention:** `1/(x + y)` in Rijndael `0x11B` GF(256) with
  `X = {0..gen_k-1}`, `Y = {gen_k..gen_k+m-1}`, `gen_k + m <= 256`.
- **Wire format guards (`X7`):** `tests/interop.rs` (pinned GF(256) field,
  Cauchy block, repair fingerprints) and `tests/packet.rs` (`RepairHeader` 20 B,
  `HdpcHeader` 10 B big-endian) must never shift.
- **Layout constraints:** `lib.rs` and `mod.rs` hold docs, declarations, and
  re-exports only. No `unsafe` in `src/` (`#![forbid(unsafe_code)]`).

## Layout

```text
src/
  lib.rs                   crate root: #![no_std], #![forbid(unsafe_code)], re-exports
  codec.rs                 Config / ReceiverLimits / Encoder / Decoder / Footprint
  error.rs                 ConfigError, IngestError, IngestOutcome
  packet.rs                RepairHeader / HdpcHeader wire encoding
  rng.rs                   SplitMix64 PRNG + neighbor selection
  stream.rs                StreamSender (policy, HARQ) + StreamReceiver (TTLs, NACKs)
  internals/
    mod.rs                 visibility-only facade (`#[cfg(feature = "internals")]`)
    hdpc/{mod,encoder,store}.rs   Cauchy HdpcEncoder ring + HdpcRowStore
    ldpc/{mod,encoder,decoder,window}.rs   LdpcEncoder, fgraph Peeler decoder, SourceWindow
    symbol.rs              GF(2)/GF(256) symbol primitives wrapping fgf::ops
examples/sim_4g.rs         Gilbert-Elliott 4G simulation + geometry studies
benches/codec.rs           criterion harness (symbol / hdpc / solver / stream)
tests/                     interop, packet, zero_alloc, hdpc, stream
```

`ring.rs` and `solver.rs` are removed (superseded by `fgraph` and `gfm::hybrid`).

## Build, Validation & Benchmarks (`U1`, `B1–B5`)

Never compile, test, or benchmark on the control-plane host (`U1`); execute
`just` / `cargo` on a compute node:

```sh
just doctor
just test                     # --all-features (nextest when available)
just test tiers               # SIMD_BACKEND in {v4, v3, v2, v1, scalar}
just validate                 # lint + doc + features + examples + coverage (>=95%)
just validate cross           # aarch64 + wasm32-wasip1 (no_std & simd128)
just validate api             # cargo-public-api against api/surface.txt
just bench                    # criterion (--all-features; pin ETALE_CORE under lock)
```

Feature test matrix: `--no-default-features`, `--no-default-features --features std`,
default (`std,simd`), `--features internals`, `--features simd512`, `--all-features`.
Never land performance changes without paired native before/after runs (`B1–B3`),
never put timings in prose/comments/commits (`B5`), and keep local tooling
metadata, planning notes, and hostnames out of tracked files (`U2–U3`).
