//! Crate error types.

/// Errors from constructing an encoder or decoder with invalid parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigError {
    /// `symbol_len` was zero.
    ZeroSymbolLen,
    /// The LDPC window width was zero.
    ZeroWindowWidth,
    /// The LDPC check degree was zero or exceeded [`crate::MAX_DC`].
    CheckDegreeOutOfRange {
        /// The rejected check degree.
        dc: usize,
        /// The largest supported check degree.
        max: usize,
    },
    /// The HDPC generation geometry does not fit GF(256): it requires
    /// `gen_k + m <= 256`, with both non-zero.
    InvalidHdpcGeometry {
        /// Data symbols per generation.
        gen_k: usize,
        /// Repair symbols per generation.
        m: usize,
    },
    /// The generation stride was zero or exceeded `gen_k`.
    GenStrideOutOfRange {
        /// The rejected stride.
        stride: usize,
        /// Data symbols per generation, the largest legal stride.
        gen_k: usize,
    },
    /// The generation-ring capacity is too small to hold every
    /// concurrently-accumulating generation.
    GenRetainTooSmall {
        /// The rejected ring capacity.
        retain: usize,
        /// The smallest capacity this geometry allows.
        min: usize,
    },
}

impl core::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ConfigError::ZeroSymbolLen => write!(f, "symbol_len must be non-zero"),
            ConfigError::ZeroWindowWidth => write!(f, "window width must be non-zero"),
            ConfigError::CheckDegreeOutOfRange { dc, max } => {
                write!(f, "check degree {dc} out of range 1..={max}")
            }
            ConfigError::InvalidHdpcGeometry { gen_k, m } => {
                write!(
                    f,
                    "invalid HDPC geometry gen_k={gen_k} m={m} (need gen_k+m<=256)"
                )
            }
            ConfigError::GenStrideOutOfRange { stride, gen_k } => {
                write!(f, "generation stride {stride} out of range 1..={gen_k}")
            }
            ConfigError::GenRetainTooSmall { retain, min } => {
                write!(f, "gen_retain {retain} is below the minimum {min}")
            }
        }
    }
}

impl std::error::Error for ConfigError {}
