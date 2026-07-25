//! Wire encoding for the headers that must travel with a repair symbol.
//!
//! A repair symbol's payload is opaque bytes, but the receiver cannot use it
//! without a little metadata: which sliding window an LDPC repair covers, or
//! which generation and slot a HDPC repair belongs to. This module fixes that
//! metadata's byte layout so independent implementations interoperate.
//!
//! Both headers are fixed-size and big-endian. Encoding and decoding are
//! infallible, allocation-free, and total over their fixed-size arrays.
//!
//! # What is deliberately *not* here
//!
//! There is no discriminant byte, no length prefix, and no header for source
//! symbols. Framing, packet typing, and carrying a source symbol's index are
//! the transport's job — Mix-DPC serializes only what the decoder cannot
//! reconstruct on its own.
//!
//! ```
//! use mix_dpc::{HdpcHeader, RepairHeader, HEADER_LEN_LDPC};
//!
//! let h = RepairHeader { repair_index: 7, window_base: 64, window_span: 32 };
//! let mut bytes = [0u8; HEADER_LEN_LDPC];
//! h.write(&mut bytes);
//! assert_eq!(RepairHeader::read(&bytes), h);
//!
//! let g = HdpcHeader { gen_id: 2, repair_local: 5 };
//! assert_eq!(HdpcHeader::read(&g.to_bytes()), g);
//! ```

/// Wire size of a [`RepairHeader`]: `repair_index | window_base | window_span`.
pub const HEADER_LEN_LDPC: usize = 20;

/// Wire size of a [`HdpcHeader`]: `gen_id | repair_local`.
pub const HEADER_LEN_HDPC: usize = 10;

/// Everything the decoder needs to regenerate an LDPC repair's neighbor set.
///
/// The check degree is a shared codec parameter, not carried per repair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RepairHeader {
    /// Monotonic repair counter; seeds the neighbor PRNG.
    pub repair_index: u64,
    /// Absolute index of the first source symbol in the covered window.
    pub window_base: u64,
    /// Number of source indices in the window when this repair was emitted.
    pub window_span: u32,
}

impl RepairHeader {
    /// Serialize into `out`, big-endian.
    #[inline]
    pub fn write(&self, out: &mut [u8; HEADER_LEN_LDPC]) {
        out[0..8].copy_from_slice(&self.repair_index.to_be_bytes());
        out[8..16].copy_from_slice(&self.window_base.to_be_bytes());
        out[16..20].copy_from_slice(&self.window_span.to_be_bytes());
    }

    /// Serialize to a fresh array.
    #[inline]
    pub fn to_bytes(self) -> [u8; HEADER_LEN_LDPC] {
        let mut out = [0u8; HEADER_LEN_LDPC];
        self.write(&mut out);
        out
    }

    /// Parse from `bytes`. Every bit pattern is a valid header.
    #[inline]
    pub fn read(bytes: &[u8; HEADER_LEN_LDPC]) -> Self {
        // Fixed-size subslices of a fixed-size array: the conversions cannot fail.
        let repair_index = u64::from_be_bytes(bytes[0..8].try_into().unwrap_or_default());
        let window_base = u64::from_be_bytes(bytes[8..16].try_into().unwrap_or_default());
        let window_span = u32::from_be_bytes(bytes[16..20].try_into().unwrap_or_default());
        Self {
            repair_index,
            window_base,
            window_span,
        }
    }
}

/// Locates a HDPC repair symbol: which generation, and which of its `m` slots.
///
/// `repair_local` is a `u16` because the Cauchy construction bounds
/// `gen_k + m <= 256`, so a generation never has more than 256 repair slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HdpcHeader {
    /// Generation the repair belongs to.
    pub gen_id: u64,
    /// Repair slot within the generation, in `0..m`.
    pub repair_local: u16,
}

impl HdpcHeader {
    /// Serialize into `out`, big-endian.
    #[inline]
    pub fn write(&self, out: &mut [u8; HEADER_LEN_HDPC]) {
        out[0..8].copy_from_slice(&self.gen_id.to_be_bytes());
        out[8..10].copy_from_slice(&self.repair_local.to_be_bytes());
    }

    /// Serialize to a fresh array.
    #[inline]
    pub fn to_bytes(self) -> [u8; HEADER_LEN_HDPC] {
        let mut out = [0u8; HEADER_LEN_HDPC];
        self.write(&mut out);
        out
    }

    /// Parse from `bytes`. Every bit pattern is a valid header.
    #[inline]
    pub fn read(bytes: &[u8; HEADER_LEN_HDPC]) -> Self {
        let gen_id = u64::from_be_bytes(bytes[0..8].try_into().unwrap_or_default());
        let repair_local = u16::from_be_bytes(bytes[8..10].try_into().unwrap_or_default());
        Self {
            gen_id,
            repair_local,
        }
    }
}
