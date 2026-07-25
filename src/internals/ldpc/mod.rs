//! Sparse LDPC layer: a windowed sparse LT code over GF(2).
//!
//! Repair symbols are XORs of `dc` distinct source symbols drawn from a sliding
//! window `[window_base, window_base + window_span)`. The neighbor set is
//! regenerated on both peers from the repair index (see [`crate::rng`]), so a
//! repair travels with only a compact [`RepairHeader`], never its graph.
//!
//! Decoding is XOR-only peeling: a repair whose neighbors are all known except
//! one recovers that one; recovery cascades. Peeling stalls on stopping sets —
//! those are resolved by the dense HDPC layer.

mod decoder;
mod encoder;
mod window;

#[cfg(test)]
mod tests;

pub use crate::packet::RepairHeader;
pub use decoder::LdpcDecoder;
pub use encoder::LdpcEncoder;

/// Maximum supported check degree (bounds stack scratch for neighbor offsets).
pub const MAX_DC: usize = 64;
