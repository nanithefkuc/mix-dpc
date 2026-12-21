# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Raised runtime SemVer caret floors to `fgf = "4.5.0"`, `gfm = "2.3.0"`, and
  `fgraph = "0.1.1"` (`#3`).
- Cached `verified_zero` on spent HDPC rows and replaced the primary
  `BTreeMap` in `HdpcRowStore` with a bounded circular ring store (retaining
  an overflow map solely for sparse out-of-window generation IDs) (`#3`).
- Skipped `Decoder::resolve` on all-known LDPC repairs that add no unresolved
  checks, fused output zeroing into the first neighbor copy in
  `LdpcEncoder::emit_repair`, and retained `gfm::hybrid::Hybrid` with reusable
  output buffers across incremental residual solves (`#3`).
- Moved `Decoder` construction and teardown out of the timed `replay` region in
  `benches/codec.rs` (`#3`).

## [0.2.0] - Unreleased

### Added

- `#![no_std]` + `alloc` support across the library target with an additive
  `std` / `simd` / `simd512` feature matrix (`default = ["std", "simd"]`).
- `ReceiverLimits` (`max_live_vars`, `max_repair_span`, `max_pending_checks`,
  `pool_capacity`, `ReceiverLimits::default_for`) and bounded receiver
  constructors (`Decoder::with_limits`, `StreamReceiver::with_limits`), plus
  `ConfigError::ZeroLiveLimit` and `ConfigError::LimitNotRepresentable`.
- Checked receiver ingestion, retirement, and query APIs (`try_*`) returning
  `IngestOutcome` (`Accepted`, `Duplicate`, `Retired`) and `#[non_exhaustive]`
  `IngestError` (`InvalidHeader`, `LiveSpanExceeded`, `IndexNotRepresentable`,
  `HorizonRegressed`, `Inconsistent`, `DecoderFailed`), along with `Decoder::reset`
  recovery after a latched algebraic inconsistency.

### Changed

- Migrated GF(256) scalar arithmetic and payload kernels from `fff` to
  `fgf = "=4.5.0"`, sparse LDPC peeling and variable-set tracking to
  `fgraph = "=0.1.0"` (`residual`), and unified dense/hybrid residual
  elimination to `gfm = "=2.2.3"`.
- Raised MSRV to Rust `1.93` (edition `2024`) and pinned `wchannel` (`v0.2.0`)
  as a dev-dependency for noisy channel verification.
- Legacy unchecked receiver methods preserve their existing signatures under a
  fail-safe failure-latching policy for invalid or inconsistent inputs; callers
  that inspect per-packet outcomes or recover from rejections should use the
  checked `try_*` APIs (see `IngestError` rustdoc).
- Preserved wire format compatibility: big-endian `RepairHeader` (20 B) and
  `HdpcHeader` (10 B) layouts, deterministic neighbor selection, and GF(256)
  Rijndael `0x11B` Cauchy `1/(x + y)` repair output remain bit-identical.

### Removed

- Removed custom internal `ring` and `solver` modules in favor of `fgraph` and
  `gfm::hybrid`.

## [0.1.0] - 2026-07-29

### Added

- Initial `mix-dpc` systematic sliding-window LDPC + HDPC erasure codec
  (`Config`, `Encoder`, `Decoder`, `Footprint`, `ConfigError`).
- Fixed-size big-endian wire headers (`packet`: `RepairHeader`, `HdpcHeader`,
  `HEADER_LEN_LDPC`, `HEADER_LEN_HDPC`) and deterministic `SplitMix64` PRNG
  (`rng`).
- Deadline- and HARQ-aware streaming policy layer (`stream`: `StreamConfig`,
  `StreamSender`, `StreamReceiver`, `SenderPolicy`, `Emission`,
  `RepairRequest`).
- Wire-format (`tests/interop.rs`, `tests/packet.rs`), steady-state zero-alloc
  (`tests/zero_alloc.rs`), unified HDPC residual, and streaming tests, plus
  `examples/sim_4g.rs` and Criterion benchmarks.
- Initial `fff` integration for GF(256) arithmetic and runtime-dispatched
  payload kernels (#1).
