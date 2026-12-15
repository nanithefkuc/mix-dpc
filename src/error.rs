//! Crate error and outcome types.

use core::fmt;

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
    /// A configured live-span limit was zero.
    ZeroLiveLimit {
        /// The name of the zero-valued limit field.
        field: &'static str,
    },
    /// A configured live-span limit cannot be aligned or represented safely on
    /// the target platform.
    LimitNotRepresentable {
        /// The name of the unrepresentable limit field.
        field: &'static str,
        /// The rejected value.
        value: usize,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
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
            ConfigError::ZeroLiveLimit { field } => {
                write!(f, "receiver limit {field} must be non-zero")
            }
            ConfigError::LimitNotRepresentable { field, value } => {
                write!(f, "receiver limit {field}={value} is not representable")
            }
        }
    }
}

impl core::error::Error for ConfigError {}

/// Status reported by checked packet and symbol ingestion paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IngestOutcome {
    /// The packet or source symbol was newly admitted to live receiver state.
    Accepted,
    /// The identifier was already known or previously ingested and is consistent.
    Duplicate,
    /// The packet or source symbol falls below the monotonic retirement horizon.
    Retired,
}

/// Errors returned by checked decoder ingestion, retirement, and query paths.
///
/// Preflight rejections ([`InvalidHeader`](Self::InvalidHeader),
/// [`LiveSpanExceeded`](Self::LiveSpanExceeded),
/// [`IndexNotRepresentable`](Self::IndexNotRepresentable),
/// [`HorizonRegressed`](Self::HorizonRegressed)) leave receiver state
/// unmodified. [`Inconsistent`](Self::Inconsistent) latches failure on the
/// decoder; subsequent operations return [`DecoderFailed`](Self::DecoderFailed)
/// until [`Decoder::reset`](crate::Decoder::reset) is called.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum IngestError {
    /// Wire header geometry violated codec constraints (`window_span > window`,
    /// `repair_local >= m`, or overflowing header arithmetic).
    InvalidHeader,
    /// Admitting the identifier would exceed a configured live-span bound.
    LiveSpanExceeded {
        /// Identifier whose admission would exceed the configured limit.
        index: u64,
        /// Span required if `index` were admitted.
        required: u64,
        /// Configured live-span limit.
        limit: usize,
    },
    /// The source or generation index endpoint cannot be represented within
    /// bounded decoder storage.
    IndexNotRepresentable {
        /// Identifier whose exclusive endpoint overflows representation bounds.
        index: u64,
    },
    /// A requested retirement horizon moved backwards below the active floor.
    HorizonRegressed {
        /// Rejected retirement horizon.
        horizon: u64,
        /// Current monotonic retirement floor.
        floor: u64,
    },
    /// Received repair or source equations contradict previously admitted data.
    Inconsistent,
    /// The decoder has previously latched an algebraic or ingestion failure.
    DecoderFailed,
}

impl fmt::Display for IngestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IngestError::InvalidHeader => write!(f, "invalid repair header for codec geometry"),
            IngestError::LiveSpanExceeded {
                index,
                required,
                limit,
            } => write!(
                f,
                "live span exceeded at index {index}: required {required}, limit {limit}"
            ),
            IngestError::IndexNotRepresentable { index } => {
                write!(f, "index {index} exceeds representable endpoint bound")
            }
            IngestError::HorizonRegressed { horizon, floor } => {
                write!(f, "retirement horizon {horizon} regressed below {floor}")
            }
            IngestError::Inconsistent => {
                write!(f, "received equation is algebraically inconsistent")
            }
            IngestError::DecoderFailed => {
                write!(f, "decoder has latched failure and must be reset")
            }
        }
    }
}

impl core::error::Error for IngestError {}
