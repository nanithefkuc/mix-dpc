//! Mix-DPC — Mixed Density Parity Check codes.
//!
//! A systematic, sliding-window erasure code for latency-sensitive reliable UDP.
//! It combines two parity layers over the same stream of source symbols:
//!
//! * a sparse **LDPC** layer — a windowed sparse LT code over GF(2). A repair is
//!   the XOR of a few source symbols from a sliding window, and recovery is
//!   XOR-only peeling. This does the cheap bulk of the work.
//! * a dense **HDPC** layer — local MDS Cauchy parity over GF(256). Received
//!   repairs are kept as dense equations and merged with the stalled LDPC rows
//!   into a single residual solve, which resolves the local stopping sets
//!   peeling cannot and yields the *exact* number of symbols still needed.
//!
//! The code is **systematic**: source symbols travel unchanged, so a clean path
//! costs nothing to decode and the only unknowns are the symbols actually lost.
//! The window is bounded by caller-supplied deadlines rather than a fixed block
//! size, so a decoder never waits on a symbol that could no longer be useful.
//!
//! # Layout
//!
//! * [`Config`] — the geometry, which both peers must agree on exactly.
//! * [`Encoder`] / [`Decoder`] — the codec itself, driven symbol by symbol.
//! * [`StreamSender`] / [`StreamReceiver`] — deadline and HARQ policy on top:
//!   when to emit repairs, when to request more, and when to give up.
//! * [`packet`] — the wire encoding of the repair headers.
//!
//! # Example
//!
//! Encode a short stream, lose a burst of source symbols, and recover it from
//! HDPC repairs alone.
//!
//! ```
//! use mix_dpc::{Config, Decoder, Encoder, HdpcHeader};
//!
//! let cfg = Config {
//!     symbol_len: 64,
//!     window: 16,
//!     dc: 3,
//!     gen_k: 32,
//!     stride: 32,
//!     m: 8,
//!     gen_retain: 4,
//! };
//!
//! // --- sender ---
//! let mut enc = Encoder::new(cfg)?;
//! let sources: Vec<Vec<u8>> = (0..32u8).map(|i| vec![i; cfg.symbol_len]).collect();
//! let mut repairs = Vec::new();
//! for s in &sources {
//!     enc.push_source(s);
//!     for gen_id in enc.take_completed_generations() {
//!         for j in 0..cfg.m {
//!             let payload = enc.hdpc_repair(gen_id, j).expect("just completed");
//!             let header = HdpcHeader { gen_id, repair_local: j as u16 };
//!             repairs.push((header, payload.to_vec()));
//!         }
//!     }
//! }
//!
//! // --- receiver: symbols 4..8 never arrive ---
//! let mut dec = Decoder::new(cfg)?;
//! for (i, s) in sources.iter().enumerate() {
//!     if !(4..8).contains(&i) {
//!         dec.ingest_source(i as u64, s);
//!     }
//! }
//! assert!(!dec.is_known(5));
//!
//! for (header, payload) in &repairs {
//!     dec.ingest_hdpc_repair(*header, payload);
//! }
//!
//! // Every lost symbol is back, and the decoder says so.
//! assert_eq!(dec.drain_recovered().collect::<Vec<_>>(), vec![4, 5, 6, 7]);
//! assert_eq!(dec.get(5), Some(&sources[5][..]));
//! assert_eq!(dec.residual_deficiency(), 0);
//! # Ok::<(), mix_dpc::ConfigError>(())
//! ```
//!
//! # Feature flags
//!
//! * `std` (default) — enables `std` support across `fgf`, `gfm`, and `fgraph`.
//! * `simd` (default, implies `std`) — enables runtime-dispatched SIMD kernels
//!   via `fgf`, `gfm`, and `fgraph`.
//! * `simd512` (implies `simd`) — enables opt-in AVX-512 dispatch where
//!   available.
//! * `internals` — exposes the LDPC, HDPC, and symbol-kernel layers for
//!   benchmarking and experimentation. Nothing behind it is stable.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]

extern crate alloc;

pub mod codec;
pub mod error;
pub mod packet;
pub mod rng;
pub mod stream;

// The internals are an explicitly unstable escape hatch, not documented API.
#[cfg(feature = "internals")]
#[allow(missing_docs, missing_debug_implementations)]
pub mod internals;
#[cfg(not(feature = "internals"))]
#[allow(missing_docs, missing_debug_implementations)]
pub(crate) mod internals;

pub use crate::codec::{Config, Decoder, Encoder, Footprint, ReceiverLimits};
pub use crate::error::{ConfigError, IngestError, IngestOutcome};
pub use crate::internals::ldpc::MAX_DC;
pub use crate::packet::{HEADER_LEN_HDPC, HEADER_LEN_LDPC, HdpcHeader, RepairHeader};
pub use crate::stream::{
    Emission, RepairRequest, SenderPolicy, StreamConfig, StreamReceiver, StreamSender,
};
