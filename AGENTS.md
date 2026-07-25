# AGENTS.md — Mix-DPC

Contributor guide. For what the library *is* and how to use it, read the
rustdoc; this file covers the things a change can silently break.

## What this crate is

A standalone, systematic, sliding-window **LDPC + HDPC** erasure code for
latency-aware reliable UDP with HARQ.

- **LDPC layer** (`src/internals/ldpc/`) — a windowed sparse LT code over GF(2).
  Repair symbols are XORs of a small set of source symbols in a sliding window;
  recovery is an XOR-only peeling decoder. Handles the cheap bulk of recovery.
- **HDPC layer** (`src/internals/hdpc.rs`) — local MDS Cauchy parity over
  GF(256), with coefficients from
  [`scrs`](https://github.com/nanithefkuc/scrs)`::cauchy`. Received repairs are
  kept as dense equations and merged with the stalled LDPC rows into one
  residual solve (`src/internals/solver.rs`), giving the exact combined
  deficiency `|missing| − rank`, per-symbol partial recovery, and
  cross-generation resolution.
- **Systematic** — source symbols travel unchanged, so a clean path costs
  nothing to decode and the only unknowns at decode time are the lost symbols.
- **Deadline-bounded window** — window width and column retirement are driven by
  relative packet TTLs, not a fixed block size.

Optimization targets, in priority order: **latency → speed →
undecodability-signal speed.** The worst case optimized against is a 4G cellular
link: bursty loss, ~30–100 ms RTT with jitter.

## Invariants (do not break)

- The parity graph is defined in **symbol-index (count) space**. TTL only caps
  the window width (`W ≤ TTL / symbol_interval`) and drives retirement.
- Repair neighbor sets are regenerated on both peers from a **deterministic PRNG
  seeded by the repair index**. Encoder and decoder MUST produce identical sets.
- The code is **systematic**. Never re-derive a received source symbol.
- Steady-state encode/decode is **zero-alloc**: caller-owned scratch and ring
  buffers, mirroring the SCRS `*_with` convention. This is tested, not assumed —
  `tests/zero_alloc.rs` counts allocations with a global allocator.
- HDPC generations are Cauchy over GF(256) with the index assignment
  `X = {0..gen_k-1}`, `Y = {gen_k..gen_k+m-1}`; this requires `gen_k + m <= 256`.

## Wire format

Encoder output is a wire format. Any change to the dependency, the field, the
Cauchy convention, the neighbor selection, or the kernels must leave these
passing:

- `tests/interop.rs` — checks GF(256) against a from-scratch 0x11B
  implementation, pins the Cauchy coefficient block, and fingerprints real
  repair bytes.
- `tests/packet.rs` — pins the header byte layouts.

Moving either is a format break, not a refactor. `tests/interop.rs` builds its
geometry from an inline literal that is frozen with its fingerprints; do not
retune it.

## SCRS dependency

Git dependency on crate `scrs`. Mix-DPC uses only public primitives:
`gf256::GfElem` (mul/inv/tables), `cauchy::cauchy_coeff` (the MDS coefficient
`1/(x+y)`), and the `simd` payload kernels. Mix-DPC computes HDPC repairs and
the residual solve itself.

**The GF(256) kernels are SCRS's.** `internals::symbol::{xor_into,
scale_xor_into}` wrap `scrs::simd::{xor_bytes, xor_scaled_bytes_coeff}`, and
`HdpcEncoder` folds a source into a generation's repairs with
`scrs::simd::xor_scaled_bytes_rows`. The backend (GFNI / AVX2 / SSSE3 / NEON /
scalar) is detected once per process by `scrs::simd::kernel_plan`; hot loops
hoist it and call the `*_with_plan` entry points.

**Do not write `unsafe` SIMD in this crate.** There is one implementation to
audit and it is upstream. The crate root carries `#![forbid(unsafe_code)]`.

## Public surface

The compatibility promise covers the crate root and the `codec`, `error`,
`packet`, `rng` and `stream` modules. Everything else lives under
`src/internals/` and is reachable only with the `internals` feature; it may
change shape freely.

When adding to the public surface:

- Re-export it at the crate root.
- Document it — `missing_docs` and `missing_debug_implementations` are warnings
  crate-wide, allowed only on `internals`.
- If it returns a collection on a per-symbol or per-tick path, provide an
  `_into(&mut Vec<_>)` form so callers can reuse a buffer.
- Do not add a preset `Config`. Geometry is a channel-specific tradeoff and
  belongs in the README with its measurement conditions, not in the API.

## Code conventions

- Rust edition 2024, `std` (SCRS requires it).
- Errors via `Result` and `ConfigError`. No `unwrap`/`expect` on fallible
  operations in library paths. `try_into` on fixed-size slices is infallible and
  allowed on hot paths.
- GF(256) symbol arithmetic goes through `internals::symbol`, which wraps the
  SCRS kernels. Never hand-roll a field loop.
- No allocation in encode/decode steady state.
- `mod.rs` and `lib.rs` hold declarations only — module docs, `mod`, `pub use`,
  and plain type declarations. No function bodies, no `impl` blocks.
- Do not put development history in doc comments: no milestone tags, no
  references to superseded designs, no phase numbering.

## Layout

```
src/
  lib.rs         crate root: docs and re-exports only
  codec.rs       Config / Encoder / Decoder / Footprint + the cross-feed loop
  error.rs       ConfigError
  packet.rs      RepairHeader / HdpcHeader wire encoding
  rng.rs         deterministic PRNG (SplitMix64) + neighbor selection
  stream.rs      StreamSender (emission policy, HARQ) and StreamReceiver
                 (TTL deadlines, retirement, deadline-aware give-up, NACKs)
  internals/
    mod.rs       declarations only
    hdpc.rs      Cauchy HDPC encoder + dense row store
    ldpc/        windowed sparse LT: encoder, source window, peeling decoder
    ring.rs      dense index-keyed window storage (Ring, IndexSet)
    solver.rs    mixed GF(256) residual solve (RREF over symbols)
    symbol.rs    symbol XOR / GF(256) AXPY over the SCRS SIMD kernels
examples/
  sim_4g.rs      Gilbert-Elliott 4G simulation + geometry/overhead studies
benches/
  codec.rs       criterion harness: symbol / hdpc / solver / stream groups
tests/
  interop.rs     wire-format guard: field, Cauchy convention, repair bytes
  packet.rs      wire-format guard: header byte layouts
  zero_alloc.rs  steady-state allocation counts (counting global allocator)
  hdpc.rs        unified residual solve, exact deficiency, mixed recovery
  stream.rs      retirement, NACK round trip, deadline-aware give-up
```

LDPC peeling tests live in `src/internals/ldpc/tests.rs`, because the layer they
exercise is not public.

## Build & test

```sh
cargo test
cargo test --features internals
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo run --release --example sim_4g
cargo bench --features internals
```

The `symbol` and `solver` benchmark groups measure internal layers and are
compiled out without the `internals` feature.

Any performance change MUST be measured through the criterion harness:
`cargo bench --features internals -- --save-baseline before`, make the change,
then `cargo bench --features internals -- --baseline before`. Do not land a
performance change on the strength of reasoning alone.

## Testing

- Deterministic seeds; round-trip recovery is the core property.
- Every recovery test asserts a loss pattern a plausible bug would break —
  stopping sets, bursts — not just a clean round trip.
- Keep tests deterministic and isolated. Run the full suite and the formatter
  once at the end, not per edit.
