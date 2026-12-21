//! The combined Mix-DPC codec: LDPC peeling plus a unified GF(256) residual
//! solve.
//!
//! The decoder runs XOR-only peeling as the fast path. When peeling can make no
//! further progress, it merges the unresolved LDPC rows with the stored HDPC
//! rows into one residual system over the still-missing symbols and solves it.
//! Recovered symbols are fed back into peeling; the loop runs to a fixpoint.
//!
//! Solving the two layers together — rather than per generation — is what
//! yields the exact combined deficiency and lets individual symbols be
//! recovered across generation boundaries.

use alloc::vec::Vec;
use core::fmt;
use core::num::NonZeroUsize;

use fgf::Elem;
use fgraph::peel::VariableSet;
use fgraph::residual::ResidualScratch;
use fgraph::weight::Unit;
use fgraph::{GraphError, VarId};
use gfm::dense::Matrix;
use gfm::hybrid::{Hybrid, SparseEquation, SparseEquationSource};

use crate::error::{ConfigError, IngestError, IngestOutcome};
use crate::internals::hdpc::{HdpcEncoder, HdpcRowStore, check_hdpc, min_gen_retain};
use crate::internals::ldpc::{LdpcDecoder, LdpcEncoder, MAX_DC};
use crate::internals::symbol::Gf8;
use crate::packet::{HdpcHeader, RepairHeader};

/// Highest source variable index representable in 64-bit word-aligned bitmaps.
const MAX_REPRESENTABLE_VAR_INDEX: u64 = u64::MAX - 64;

/// Explicit storage bounds for bounded streaming receiver operation.
///
/// Enforced on [`Decoder::with_limits`] and
/// [`StreamReceiver::with_limits`](crate::StreamReceiver::with_limits).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReceiverLimits {
    /// Maximum simultaneous live source-variable span `[low, high)` permitted.
    pub max_live_vars: usize,
    /// Maximum simultaneous wire LDPC `repair_index` span tracked for duplicate
    /// rejection and retirement.
    pub max_repair_span: usize,
    /// Maximum physical local check-ID span retained in the sparse peeling
    /// decoder.
    pub max_pending_checks: usize,
    /// Optional entry cap for recycled symbol and adjacency buffers (`Some(0)`
    /// disables recycling; `None` selects the default heuristic).
    pub pool_capacity: Option<usize>,
}

impl ReceiverLimits {
    /// Total, overflow-safe default receiver bounds for geometry `cfg`.
    ///
    /// Permits at least `65_536` live logical positions, scaling safely with
    /// configured window and generation spans without preallocating peak
    /// symbol storage up front. Legacy [`Decoder::new`] and
    /// [`crate::StreamReceiver::new`] use these defaults.
    #[must_use]
    pub fn default_for(cfg: Config) -> Self {
        const MIN_DEFAULT_SPAN: usize = 65_536;
        let gen_span = cfg.gen_k.saturating_mul(cfg.gen_retain.max(1));
        let geo_span = cfg.window.max(gen_span).saturating_mul(4);
        let span = geo_span.max(MIN_DEFAULT_SPAN);
        Self {
            max_live_vars: span,
            max_repair_span: span,
            max_pending_checks: span,
            pool_capacity: None,
        }
    }

    pub(crate) fn validate(self) -> Result<usize, ConfigError> {
        if self.max_live_vars == 0 {
            return Err(ConfigError::ZeroLiveLimit {
                field: "max_live_vars",
            });
        }
        if self.max_repair_span == 0 {
            return Err(ConfigError::ZeroLiveLimit {
                field: "max_repair_span",
            });
        }
        if self.max_pending_checks == 0 {
            return Err(ConfigError::ZeroLiveLimit {
                field: "max_pending_checks",
            });
        }
        let aligned_vars = self
            .max_live_vars
            .checked_add(63)
            .and_then(|n| n.div_ceil(64).checked_mul(64))
            .ok_or(ConfigError::LimitNotRepresentable {
                field: "max_live_vars",
                value: self.max_live_vars,
            })?;
        for (field, value) in [
            ("max_live_vars", aligned_vars),
            ("max_repair_span", self.max_repair_span),
            ("max_pending_checks", self.max_pending_checks),
        ] {
            if u64::try_from(value).is_err() || isize::try_from(value).is_err() {
                return Err(ConfigError::LimitNotRepresentable { field, value });
            }
        }
        Ok(aligned_vars)
    }
}

/// Recovery events past this count are pruned on retirement, bounding a caller
/// that never calls `Decoder::drain_recovered`. Chosen high enough that a
/// draining caller never reaches it.
const RECOVERED_SOFT_CAP: usize = 4096;

/// Geometry shared by a Mix-DPC sender and receiver.
///
/// Both peers must be configured identically: the parity graph, the generation
/// tiling and the Cauchy coefficients are all derived from these numbers, and
/// nothing about them travels on the wire.
///
/// There is deliberately no default. Geometry is a channel-specific tradeoff,
/// and a wrong default is worse than an explicit choice — see the README for a
/// measured starting point for bursty cellular links.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Config {
    /// Per-symbol byte length.
    pub symbol_len: usize,
    /// LDPC window width `W` in symbols.
    pub window: usize,
    /// LDPC check degree.
    pub dc: usize,
    /// HDPC generation size (data symbols per generation).
    pub gen_k: usize,
    /// HDPC generation stride (`< gen_k` overlaps generations).
    pub stride: usize,
    /// HDPC repair symbols per generation.
    pub m: usize,
    /// Number of generations the *encoder* keeps addressable for repair
    /// emission. Sender-side HARQ budget: a generation can be retransmitted for
    /// `gen_retain * stride` source symbols after it opens, then it is evicted
    /// and [`Encoder::hdpc_repair`] returns `None`. Bounds encoder memory
    /// at `gen_retain * m * symbol_len` bytes.
    ///
    /// Must be at least `gen_k.div_ceil(stride)`.
    pub gen_retain: usize,
}

impl Config {
    /// Check the geometry without building a codec or allocating buffers.
    ///
    /// [`Encoder::new`], [`Decoder::new`], and [`Decoder::with_limits`] apply
    /// these rules; this lets a caller validate a parsed or negotiated
    /// configuration up front.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        if self.window == 0 {
            return Err(ConfigError::ZeroWindowWidth);
        }
        if self.dc == 0 || self.dc > MAX_DC {
            return Err(ConfigError::CheckDegreeOutOfRange {
                dc: self.dc,
                max: MAX_DC,
            });
        }
        check_hdpc(self.gen_k, self.stride, self.m)?;
        let min = min_gen_retain(self.gen_k, self.stride);
        if self.gen_retain < min {
            return Err(ConfigError::GenRetainTooSmall {
                retain: self.gen_retain,
                min,
            });
        }
        let _ = ReceiverLimits::default_for(*self).validate()?;
        Ok(())
    }
}

/// Retained decoder state sizes, for memory diagnostics.
///
/// These are observability counters, not a stable contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Footprint {
    /// Source symbols currently held (received or recovered).
    pub known: usize,
    /// LDPC repairs still holding an unresolved equation.
    pub pending_repairs: usize,
    /// Stored HDPC equations.
    pub hdpc_rows: usize,
}

/// Sender: emits systematic source symbols plus LDPC and HDPC repair symbols.
pub struct Encoder {
    ldpc: LdpcEncoder,
    hdpc: HdpcEncoder,
    cfg: Config,
}

impl Encoder {
    /// Build an encoder for `cfg`, which must match the receiver's exactly.
    pub fn new(cfg: Config) -> Result<Self, ConfigError> {
        cfg.validate()?;
        Ok(Self {
            ldpc: LdpcEncoder::new(cfg.symbol_len, cfg.window, cfg.dc)?,
            hdpc: HdpcEncoder::new(cfg.gen_k, cfg.stride, cfg.m, cfg.symbol_len, cfg.gen_retain)?,
            cfg,
        })
    }

    /// The geometry this encoder was built with.
    #[inline]
    pub fn config(&self) -> Config {
        self.cfg
    }

    /// Record the next source symbol (transmitted separately, unchanged).
    pub fn push_source(&mut self, data: &[u8]) -> u64 {
        let index = self.ldpc.push_source(data);
        self.hdpc.push_source(index, data);
        index
    }

    /// Emit one LDPC repair symbol over the current window into `out`.
    pub fn emit_ldpc_repair(&mut self, out: &mut [u8]) -> RepairHeader {
        self.ldpc.emit_repair(out)
    }

    /// Append the generation ids whose HDPC repairs became ready since the last
    /// drain. Reuses `out`'s capacity, so a steady-state sender does not
    /// allocate here.
    pub fn drain_completed_generations(&mut self, out: &mut Vec<u64>) {
        self.hdpc.drain_completed_into(out);
    }

    /// The generation ids whose HDPC repairs became ready since the last call.
    ///
    /// Allocates a fresh `Vec`; use
    /// [`drain_completed_generations`](Self::drain_completed_generations) on a
    /// steady-state send loop.
    pub fn take_completed_generations(&mut self) -> Vec<u64> {
        let mut out = Vec::new();
        self.drain_completed_generations(&mut out);
        out
    }

    /// Borrow HDPC repair `j` (`0..m`) of a completed generation.
    ///
    /// Returns `None` once the generation has aged out of the encoder's
    /// `gen_retain` window, or if `j` is out of range.
    pub fn hdpc_repair(&self, gen_id: u64, j: usize) -> Option<&[u8]> {
        self.hdpc.repair(gen_id, j)
    }
}

impl fmt::Debug for Encoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Encoder")
            .field("config", &self.cfg)
            .finish_non_exhaustive()
    }
}

/// Retained `gfm::hybrid::Hybrid` solver and reusable output buffers for the
/// current missing-column set.
///
/// Invalidated whenever the missing-column set changes, a horizon retires, or
/// the decoder resets/fails; while valid, newly arrived LDPC and HDPC rows are
/// appended incrementally and solved via [`Hybrid::resolve_into`].
struct SolverCache {
    solver: Hybrid<Gf8>,
    values: Matrix<Gf8>,
    determined: Vec<bool>,
    /// Number of LDPC rows from `ResidualView` already pushed into `solver`.
    pushed_ldpc_rows: usize,
    /// Sorted `(gen_id, r)` keys of HDPC rows already pushed into `solver`.
    pushed_hdpc: Vec<(u64, usize)>,
    /// Scratch buffer for merging `pushed_hdpc` with newly eligible rows.
    next_hdpc: Vec<(u64, usize)>,
}

/// Receiver: peels, then runs the unified residual solve to a fixpoint.
pub struct Decoder {
    ldpc: LdpcDecoder,
    hdpc: HdpcRowStore,
    cfg: Config,
    limits: ReceiverLimits,
    aligned_vars: NonZeroUsize,
    /// Indices below this have been retired.
    low: u64,
    /// One past the highest source index known to exist.
    high: u64,
    /// Currently-missing source indices in `[low, high)`, as a bounded bitmap.
    missing: VariableSet,
    /// Exact deficiency from the last solve: independent symbols still needed.
    deficiency: usize,
    /// Missing indices left undetermined by the last solve.
    undetermined: Vec<u64>,
    /// Indices recovered since the caller last drained them.
    recovered: Vec<u64>,
    /// Reusable sparse residual snapshot scratch.
    residual_scratch: ResidualScratch<Unit>,
    /// Retained hybrid solver for incremental solves across a fixed column set.
    solver_cache: Option<SolverCache>,
    /// Reused column-ordinal buffer for forwarding an eligible HDPC row.
    hdpc_support: Vec<u32>,
    /// Reused GF(256) coefficient buffer for forwarding an eligible HDPC row.
    hdpc_coeffs: Vec<Elem<Gf8>>,
    /// Temporary buffer for draining feedback peels from `LdpcDecoder`.
    feedback_scratch: Vec<u64>,
    /// Latched failure flag; while true, operations fail until `reset()`.
    failed: bool,
    /// The residual system changed since the last solve in a way that can
    /// determine new symbols. See [`Decoder::resolve`].
    dirty: bool,
    /// The cached signal needs a recompute before it can be read (retirement
    /// dropped rows and columns). Recovery is unaffected — see
    /// [`Decoder::retire_below`].
    stale: bool,
}

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("config", &self.cfg)
            .field("limits", &self.limits)
            .field("window", &(self.low..self.high))
            .field("missing", &self.missing.len())
            .field("deficiency", &self.deficiency)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

impl Decoder {
    /// Build a decoder for `cfg` using default bounded receiver limits
    /// (`ReceiverLimits::default_for(cfg)`).
    pub fn new(cfg: Config) -> Result<Self, ConfigError> {
        Self::with_limits(cfg, ReceiverLimits::default_for(cfg))
    }

    /// Build a decoder for `cfg` enforcing explicit storage `limits`.
    pub fn with_limits(cfg: Config, limits: ReceiverLimits) -> Result<Self, ConfigError> {
        cfg.validate()?;
        let aligned_raw = limits.validate()?;
        let aligned_vars = NonZeroUsize::new(aligned_raw).ok_or(ConfigError::ZeroLiveLimit {
            field: "max_live_vars",
        })?;
        Ok(Self {
            ldpc: LdpcDecoder::new(cfg.symbol_len, cfg.window, cfg.dc, limits)?,
            hdpc: HdpcRowStore::new(
                cfg.gen_k,
                cfg.stride,
                cfg.m,
                cfg.symbol_len,
                limits.pool_capacity,
            )?,
            cfg,
            limits,
            aligned_vars,
            low: 0,
            high: 0,
            missing: VariableSet::new(aligned_vars),
            deficiency: 0,
            undetermined: Vec::new(),
            recovered: Vec::new(),
            residual_scratch: ResidualScratch::new(),
            solver_cache: None,
            hdpc_support: Vec::new(),
            hdpc_coeffs: Vec::new(),
            feedback_scratch: Vec::new(),
            failed: false,
            dirty: false,
            stale: false,
        })
    }

    /// The geometry this decoder was built with.
    #[inline]
    pub fn config(&self) -> Config {
        self.cfg
    }

    /// The bounded storage limits enforced by this decoder.
    #[inline]
    pub fn limits(&self) -> ReceiverLimits {
        self.limits
    }

    /// Whether the decoder has latched an algebraic or legacy ingestion
    /// failure and requires [`reset`](Self::reset) before accepting packets.
    #[inline]
    pub fn is_failed(&self) -> bool {
        self.failed
    }

    /// Latch failure on this decoder and suppress queued deliveries.
    #[inline]
    pub(crate) fn latch_failure(&mut self) {
        self.failed = true;
        self.solver_cache = None;
        self.recovered.clear();
        self.undetermined.clear();
        self.deficiency = 0;
        self.dirty = false;
        self.stale = false;
    }

    /// Clear all decoder state, horizons, equations, and latched failures while
    /// preserving the configured geometry and `limits`.
    pub fn reset(&mut self) {
        self.failed = false;
        self.ldpc.reset();
        self.hdpc.reset();
        self.low = 0;
        self.high = 0;
        self.missing = VariableSet::new(self.aligned_vars);
        self.solver_cache = None;
        self.deficiency = 0;
        self.undetermined.clear();
        self.recovered.clear();
        self.dirty = false;
        self.stale = false;
    }

    // --- checked ingest --------------------------------------------------

    /// Ingest a received source symbol at absolute `index`, returning whether it
    /// was accepted, already known (`Duplicate`), or below the retired horizon
    /// (`Retired`).
    ///
    /// Preflight rejections return an error without mutating state; algebraic
    /// contradictions return [`IngestError::Inconsistent`] and latch failure until
    /// [`reset`](Self::reset). Panics if `data.len() != config().symbol_len`.
    pub fn try_ingest_source(
        &mut self,
        index: u64,
        data: &[u8],
    ) -> Result<IngestOutcome, IngestError> {
        assert_eq!(
            data.len(),
            self.cfg.symbol_len,
            "Decoder::try_ingest_source: symbol length mismatch (expected {}, got {})",
            self.cfg.symbol_len,
            data.len(),
        );
        if self.failed {
            return Err(IngestError::DecoderFailed);
        }
        let outcome = match self.ldpc.push_source(index, data) {
            Ok(outcome) => outcome,
            Err(IngestError::Inconsistent) => {
                self.latch_failure();
                return Err(IngestError::Inconsistent);
            }
            Err(err) => return Err(err),
        };
        if outcome != IngestOutcome::Accepted {
            return Ok(outcome);
        }
        self.drop_missing(index);
        self.note_upto(index + 1)?;
        self.resolve()?;
        Ok(IngestOutcome::Accepted)
    }

    /// Ingest a received source symbol whose buffer the caller hands over.
    ///
    /// Returns [`IngestOutcome`] on success without copying; preflight
    /// rejections leave state untouched and contradictions latch failure until
    /// [`reset`](Self::reset). Panics if `data.len() != config().symbol_len`.
    pub fn try_ingest_source_owned(
        &mut self,
        index: u64,
        data: Vec<u8>,
    ) -> Result<IngestOutcome, IngestError> {
        assert_eq!(
            data.len(),
            self.cfg.symbol_len,
            "Decoder::try_ingest_source_owned: symbol length mismatch (expected {}, got {})",
            self.cfg.symbol_len,
            data.len(),
        );
        if self.failed {
            return Err(IngestError::DecoderFailed);
        }
        let outcome = match self.ldpc.push_source_owned(index, data) {
            Ok(outcome) => outcome,
            Err(IngestError::Inconsistent) => {
                self.latch_failure();
                return Err(IngestError::Inconsistent);
            }
            Err(err) => return Err(err),
        };
        if outcome != IngestOutcome::Accepted {
            return Ok(outcome);
        }
        self.drop_missing(index);
        self.note_upto(index + 1)?;
        self.resolve()?;
        Ok(IngestOutcome::Accepted)
    }

    /// Ingest a received LDPC repair symbol.
    ///
    /// Preflight rejections return an error without mutating state; algebraic
    /// contradictions return [`IngestError::Inconsistent`] and latch failure until
    /// [`reset`](Self::reset). Panics if `data.len() != config().symbol_len`.
    pub fn try_ingest_ldpc_repair(
        &mut self,
        header: RepairHeader,
        data: &[u8],
    ) -> Result<IngestOutcome, IngestError> {
        assert_eq!(
            data.len(),
            self.cfg.symbol_len,
            "Decoder::try_ingest_ldpc_repair: symbol length mismatch (expected {}, got {})",
            self.cfg.symbol_len,
            data.len(),
        );
        if self.failed {
            return Err(IngestError::DecoderFailed);
        }
        let (outcome, added_check) = match self.ldpc.push_repair_status(header, data) {
            Ok(res) => res,
            Err(IngestError::Inconsistent) => {
                self.latch_failure();
                return Err(IngestError::Inconsistent);
            }
            Err(err) => return Err(err),
        };
        if outcome != IngestOutcome::Accepted {
            return Ok(outcome);
        }
        if header.window_span > 0 {
            let end = header.window_base + u64::from(header.window_span);
            self.note_upto(end)?;
            if added_check {
                self.dirty = true;
                self.resolve()?;
            }
        }
        Ok(IngestOutcome::Accepted)
    }

    /// Ingest a received HDPC repair symbol.
    ///
    /// Preflight rejections return an error without mutating state; algebraic
    /// contradictions return [`IngestError::Inconsistent`] and latch failure until
    /// [`reset`](Self::reset). Panics if `data.len() != config().symbol_len`.
    pub fn try_ingest_hdpc_repair(
        &mut self,
        header: HdpcHeader,
        data: &[u8],
    ) -> Result<IngestOutcome, IngestError> {
        assert_eq!(
            data.len(),
            self.cfg.symbol_len,
            "Decoder::try_ingest_hdpc_repair: symbol length mismatch (expected {}, got {})",
            self.cfg.symbol_len,
            data.len(),
        );
        if self.failed {
            return Err(IngestError::DecoderFailed);
        }
        let r = usize::from(header.repair_local);
        if r >= self.cfg.m {
            return Err(IngestError::InvalidHeader);
        }
        let stride = self.cfg.stride as u64;
        let gen_k = self.cfg.gen_k as u64;
        let base = header
            .gen_id
            .checked_mul(stride)
            .ok_or(IngestError::IndexNotRepresentable { index: u64::MAX })?;
        let last = base
            .checked_add(gen_k - 1)
            .ok_or(IngestError::IndexNotRepresentable { index: u64::MAX })?;
        if last > MAX_REPRESENTABLE_VAR_INDEX {
            return Err(IngestError::IndexNotRepresentable { index: last });
        }
        if base < self.low {
            return Ok(IngestOutcome::Retired);
        }
        let end = last + 1;
        let prospective_high = self.high.max(end);
        let required = prospective_high - self.low;
        if required > self.limits.max_live_vars as u64 {
            return Err(IngestError::LiveSpanExceeded {
                index: last,
                required,
                limit: self.limits.max_live_vars,
            });
        }
        let outcome = self.hdpc.push(header.gen_id, r, data);
        if outcome != IngestOutcome::Accepted {
            return Ok(outcome);
        }
        self.note_upto(end)?;
        self.dirty = true;
        self.resolve()?;
        Ok(IngestOutcome::Accepted)
    }

    // --- legacy unchecked ingest -----------------------------------------

    /// Ingest a received source symbol at absolute `index`.
    ///
    /// Legacy infallible wrapper: prefers fail-safe failure latching
    /// ([`is_failed`](Self::is_failed)) on rejection or inconsistency instead
    /// of silent drop; prefer [`try_ingest_source`](Self::try_ingest_source)
    /// for new callers. Panics if `data.len() != config().symbol_len`.
    pub fn ingest_source(&mut self, index: u64, data: &[u8]) {
        if self.try_ingest_source(index, data).is_err() {
            self.latch_failure();
        }
    }

    /// Take a symbol buffer the decoder has finished with, if one is spare.
    ///
    /// Pair with [`ingest_source_owned`](Self::ingest_source_owned) or
    /// [`try_ingest_source_owned`](Self::try_ingest_source_owned): receive into
    /// the returned buffer and hand it straight back, and the ingest path
    /// neither copies nor allocates in steady state.
    #[inline]
    pub fn take_recycled(&mut self) -> Option<Vec<u8>> {
        self.ldpc.take_recycled()
    }

    /// Ingest a received source symbol whose buffer the caller hands over.
    ///
    /// Legacy infallible wrapper: latches failure ([`is_failed`](Self::is_failed))
    /// on rejection or inconsistency; prefer
    /// [`try_ingest_source_owned`](Self::try_ingest_source_owned) for new
    /// callers. Panics if `data.len() != config().symbol_len`.
    pub fn ingest_source_owned(&mut self, index: u64, data: Vec<u8>) {
        if self.try_ingest_source_owned(index, data).is_err() {
            self.latch_failure();
        }
    }

    /// Ingest a received LDPC repair symbol.
    ///
    /// Legacy infallible wrapper: latches failure ([`is_failed`](Self::is_failed))
    /// on malformed headers, bound violations, or inconsistency; prefer
    /// [`try_ingest_ldpc_repair`](Self::try_ingest_ldpc_repair) for new
    /// callers. Panics if `data.len() != config().symbol_len`.
    pub fn ingest_ldpc_repair(&mut self, header: RepairHeader, data: &[u8]) {
        if self.try_ingest_ldpc_repair(header, data).is_err() {
            self.latch_failure();
        }
    }

    /// Ingest a received HDPC repair symbol.
    ///
    /// Legacy infallible wrapper: latches failure ([`is_failed`](Self::is_failed))
    /// on malformed headers, bound violations, or inconsistency; prefer
    /// [`try_ingest_hdpc_repair`](Self::try_ingest_hdpc_repair) for new
    /// callers. Panics if `data.len() != config().symbol_len`.
    pub fn ingest_hdpc_repair(&mut self, header: HdpcHeader, data: &[u8]) {
        if self.try_ingest_hdpc_repair(header, data).is_err() {
            self.latch_failure();
        }
    }

    /// Force a residual solve even if no new equation or column change is
    /// pending.
    ///
    /// The gating in `resolve` is exact, so this only costs time. It exists so
    /// tests can check the gate against an always-solving decoder, and is not
    /// part of the supported surface.
    #[doc(hidden)]
    pub fn resolve_now(&mut self) {
        if self.failed {
            return;
        }
        self.dirty = true;
        let _ = self.resolve();
    }

    // --- queries & retirement --------------------------------------------

    /// Whether source symbol `index` is available (received or recovered).
    ///
    /// Returns `false` if the decoder has latched a failure.
    #[inline]
    pub fn is_known(&self, index: u64) -> bool {
        if self.failed {
            return false;
        }
        self.ldpc.is_known(index)
    }

    /// Borrow source symbol `index`, if it is available.
    ///
    /// Returns `None` if the decoder has latched a failure.
    #[inline]
    pub fn get(&self, index: u64) -> Option<&[u8]> {
        if self.failed {
            return None;
        }
        self.ldpc.get(index)
    }

    /// Exact undecodability signal: independent symbols still needed to resolve
    /// the current residual (`|missing| - combined rank`).
    ///
    /// Recomputes if prior retirement invalidated the cached signal. Returns
    /// [`IngestError::DecoderFailed`] if the decoder has latched a failure.
    pub fn try_residual_deficiency(&mut self) -> Result<usize, IngestError> {
        self.refresh_signal()?;
        Ok(self.deficiency)
    }

    /// Exact undecodability signal: independent symbols still needed to resolve
    /// the current residual (`|missing| - combined rank`).
    ///
    /// Kept exact incrementally across ingests; only retirement forces a
    /// recompute, which happens here rather than on the ingest path.
    ///
    /// # Panics
    ///
    /// Panics if the decoder has latched a failure (`self.is_failed()` is true);
    /// use [`try_residual_deficiency`](Self::try_residual_deficiency) to inspect
    /// the failure error cleanly.
    pub fn residual_deficiency(&mut self) -> usize {
        self.try_residual_deficiency()
            .expect("Decoder::residual_deficiency called on a failed decoder; call reset() first")
    }

    /// Missing (known-to-exist, not yet recovered) source indices in
    /// `[lo, hi)`. Used by the deadline layer to name the give-up set without
    /// probing every index in the retirement range.
    ///
    /// Yields nothing if the decoder has latched a failure.
    pub fn missing_in(&self, lo: u64, hi: u64) -> impl Iterator<Item = u64> + '_ {
        (!self.failed)
            .then(|| {
                self.missing
                    .range(VarId::new(lo), VarId::new(hi))
                    .map(VarId::get)
            })
            .into_iter()
            .flatten()
    }

    /// Missing source indices the last solve could not determine.
    ///
    /// Recomputes if prior retirement invalidated the cached signal. Returns
    /// [`IngestError::DecoderFailed`] if the decoder has latched a failure.
    pub fn try_unresolved_indices(&mut self) -> Result<&[u64], IngestError> {
        self.refresh_signal()?;
        Ok(&self.undetermined)
    }

    /// Missing source indices the last solve could not determine.
    ///
    /// # Panics
    ///
    /// Panics if the decoder has latched a failure (`self.is_failed()` is true);
    /// use [`try_unresolved_indices`](Self::try_unresolved_indices) to inspect
    /// the failure error cleanly.
    pub fn unresolved_indices(&mut self) -> &[u64] {
        self.try_unresolved_indices()
            .expect("Decoder::unresolved_indices called on a failed decoder; call reset() first")
    }

    #[inline]
    fn refresh_signal(&mut self) -> Result<(), IngestError> {
        if self.failed {
            return Err(IngestError::DecoderFailed);
        }
        if self.stale {
            self.dirty = true;
            self.resolve()?;
        }
        Ok(())
    }

    /// Reclaim all decoder state for source indices below `horizon`.
    ///
    /// Equal horizons are idempotent no-ops; regressing horizons below the
    /// current floor return [`IngestError::HorizonRegressed`] without mutating
    /// state.
    pub fn try_retire_below(&mut self, horizon: u64) -> Result<(), IngestError> {
        if self.failed {
            return Err(IngestError::DecoderFailed);
        }
        if horizon < self.low {
            return Err(IngestError::HorizonRegressed {
                horizon,
                floor: self.low,
            });
        }
        if horizon == self.low {
            return Ok(());
        }
        self.ldpc.retire_below(horizon)?;
        self.hdpc.retire_below(horizon);
        self.missing.retire_below(VarId::new(horizon));
        self.solver_cache = None;
        self.undetermined.retain(|&i| i >= horizon);
        if self.recovered.len() > RECOVERED_SOFT_CAP {
            self.recovered.retain(|&i| i >= horizon);
        }
        self.low = horizon;
        self.high = self.high.max(horizon);
        self.stale = true;
        Ok(())
    }

    /// Reclaim all decoder state for source indices below `horizon`.
    ///
    /// Monotone no-op if `horizon <= self.low` or the decoder has already
    /// latched a failure.
    pub fn retire_below(&mut self, horizon: u64) {
        if self.failed || horizon <= self.low {
            return;
        }
        if self.try_retire_below(horizon).is_err() {
            self.latch_failure();
        }
    }

    /// Retained state sizes, for memory diagnostics.
    #[inline]
    pub fn footprint(&self) -> Footprint {
        Footprint {
            known: self.ldpc.known_count(),
            pending_repairs: self.ldpc.pending_repairs(),
            hdpc_rows: self.hdpc.len(),
        }
    }

    /// Drain the source indices recovered since the last call, in the order
    /// they were reconstructed.
    ///
    /// Indices already dropped by retirement are filtered out, and yields
    /// nothing while the decoder has latched a failure.
    ///
    /// Draining reuses the queue's buffer, so this does not allocate.
    #[inline]
    pub fn drain_recovered(&mut self) -> impl Iterator<Item = u64> + '_ {
        let low = self.low;
        let failed = self.failed;
        self.recovered
            .drain(..)
            .filter(move |&i| !failed && i >= low)
    }

    // --- internals -------------------------------------------------------

    /// Extend the known-existence horizon to `upto` (exclusive), recording any
    /// not-yet-received indices as missing.
    fn note_upto(&mut self, upto: u64) -> Result<(), IngestError> {
        let mut inserted = false;
        while self.high < upto {
            let j = self.high;
            if j >= self.low && !self.ldpc.is_known(j) {
                self.missing
                    .insert(VarId::new(j))
                    .map_err(|err| map_graph_error(err, j))?;
                // `note_upto` is monotone in `j`, so this stays sorted.
                self.undetermined.push(j);
                self.deficiency += 1;
                inserted = true;
            }
            self.high += 1;
        }
        if inserted {
            self.solver_cache = None;
        }
        Ok(())
    }

    /// Drop `index` from the residual: it is now known.
    fn drop_missing(&mut self, index: u64) {
        if !self.missing.remove(VarId::new(index)) {
            return;
        }
        if let Ok(pos) = self.undetermined.binary_search(&index) {
            self.undetermined.remove(pos);
        }
        self.deficiency = self.deficiency.saturating_sub(1);
        self.solver_cache = None;
        self.dirty = true;
    }

    /// Peel + unified residual solve to a fixpoint, updating the cached signal.
    fn resolve(&mut self) -> Result<(), IngestError> {
        let start = self.recovered.len();
        self.ldpc.drain_recovered_into(&mut self.recovered);
        for k in start..self.recovered.len() {
            let i = self.recovered[k];
            self.drop_missing(i);
        }
        if !self.dirty {
            return Ok(());
        }
        self.dirty = false;
        self.stale = false;

        match self.resolve_loop() {
            Ok(()) => Ok(()),
            Err(err) => {
                if err == IngestError::Inconsistent {
                    self.latch_failure();
                }
                Err(err)
            }
        }
    }

    fn resolve_loop(&mut self) -> Result<(), IngestError> {
        loop {
            // Fold everything newly known into the stored HDPC rows BEFORE the
            // empty-`missing` early exit so corrupted all-known HDPC rows still
            // fail immediately with `Inconsistent`.
            if !self.hdpc.is_empty_store() {
                let ldpc = &self.ldpc;
                self.hdpc.reduce(self.low, self.high, |i| ldpc.get(i))?;
            }
            if self.missing.is_empty() {
                self.deficiency = 0;
                self.undetermined.clear();
                return Ok(());
            }
            if self.hdpc.is_empty() && !self.ldpc.has_unresolved() {
                // Fast path with no live equations: every missing symbol is
                // undetermined and deficiency is exact.
                self.deficiency = self.missing.len();
                self.undetermined.clear();
                self.undetermined
                    .extend(self.missing.iter().map(VarId::get));
                return Ok(());
            }

            let mut cache = {
                let view = self
                    .ldpc
                    .residual_into(&mut self.residual_scratch, &self.missing)
                    .map_err(|err| map_graph_error(err, self.high))?;
                let cols = view.column_count();
                if u32::try_from(cols).is_err() {
                    return Err(IngestError::LiveSpanExceeded {
                        index: self.high.saturating_sub(1),
                        required: cols as u64,
                        limit: u32::MAX as usize,
                    });
                }

                let mut cache = match self.solver_cache.take() {
                    Some(existing) if view.row_count() >= existing.pushed_ldpc_rows => existing,
                    _ => {
                        let values =
                            Matrix::<Gf8>::zeros(cols, self.cfg.symbol_len).map_err(|_| {
                                IngestError::LiveSpanExceeded {
                                    index: self.high.saturating_sub(1),
                                    required: cols as u64,
                                    limit: u32::MAX as usize,
                                }
                            })?;
                        let mut solver = Hybrid::<Gf8>::new(cols, self.cfg.symbol_len);
                        solver.reserve(view.row_count().saturating_add(self.hdpc.active_len()));
                        SolverCache {
                            solver,
                            values,
                            determined: alloc::vec![false; cols],
                            pushed_ldpc_rows: 0,
                            pushed_hdpc: Vec::new(),
                            next_hdpc: Vec::new(),
                        }
                    }
                };

                let skip = cache.pushed_ldpc_rows;
                let total_ldpc = view.row_count();
                if total_ldpc > skip {
                    let mut row_idx = 0usize;
                    view.for_each_equation(&mut |eq: SparseEquation<'_, Gf8>| {
                        if row_idx >= skip {
                            if let SparseEquation::Binary { support, rhs } = eq {
                                cache.solver.push_binary_row(support, rhs);
                            } else {
                                debug_assert!(false, "LDPC residual view must yield binary rows");
                            }
                        }
                        row_idx += 1;
                    });
                    cache.pushed_ldpc_rows = total_ldpc;
                }

                let mut pushed_pos = 0usize;
                cache.next_hdpc.clear();
                for hr in self.hdpc.eligible_rows(self.low, self.high) {
                    let key = (hr.gen_id, hr.r);
                    let already_pushed = if pushed_pos < cache.pushed_hdpc.len() {
                        debug_assert!(
                            key <= cache.pushed_hdpc[pushed_pos],
                            "eligible HDPC row disappeared while solver cache remained valid"
                        );
                        if cache.pushed_hdpc[pushed_pos] == key {
                            pushed_pos += 1;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    cache.next_hdpc.push(key);
                    if already_pushed {
                        continue;
                    }
                    self.hdpc_support.clear();
                    self.hdpc_coeffs.clear();
                    for (idx, coeff) in hr.terms() {
                        let ord = view.ordinal(VarId::new(idx)).ok_or_else(|| {
                            debug_assert!(
                                false,
                                "eligible HDPC column {idx} absent from residual snapshot"
                            );
                            IngestError::DecoderFailed
                        })?;
                        debug_assert!(
                            self.hdpc_support.last().is_none_or(|&prev| prev < ord),
                            "eligible HDPC terms must produce strictly increasing ordinals"
                        );
                        self.hdpc_support.push(ord);
                        self.hdpc_coeffs.push(coeff);
                    }
                    cache.solver.push_deferred_field_row(
                        &self.hdpc_support,
                        &self.hdpc_coeffs,
                        hr.rhs,
                    );
                }
                debug_assert_eq!(
                    pushed_pos,
                    cache.pushed_hdpc.len(),
                    "eligible HDPC rows must remain present while solver cache is valid"
                );
                core::mem::swap(&mut cache.pushed_hdpc, &mut cache.next_hdpc);
                cache
            };

            let rank = cache
                .solver
                .resolve_into(&mut cache.values, &mut cache.determined)
                .map_err(|_| IngestError::Inconsistent)?;
            let cols = self.residual_scratch.column_count();
            let mut determined_count = 0usize;
            for (col, &is_det) in cache.determined.iter().enumerate() {
                if is_det {
                    let var = self.residual_scratch.columns()[col];
                    let removed = self.missing.remove(var);
                    debug_assert!(removed, "determined residual column missing from set");
                    self.recovered.push(var.get());
                    determined_count += 1;
                }
            }
            if determined_count == 0 {
                self.deficiency = cols - rank;
                self.undetermined.clear();
                self.undetermined.extend(
                    self.residual_scratch
                        .columns()
                        .iter()
                        .copied()
                        .map(VarId::get),
                );
                self.solver_cache = Some(cache);
                return Ok(());
            }

            self.ldpc
                .learn_determined_from(&self.residual_scratch, &cache.values, &cache.determined)
                .map_err(|err| map_graph_error(err, self.high))?;

            self.feedback_scratch.clear();
            self.ldpc.drain_recovered_into(&mut self.feedback_scratch);
            for &idx in &self.feedback_scratch {
                let in_determined = self
                    .residual_scratch
                    .ordinal(VarId::new(idx))
                    .is_some_and(|col| cache.determined[col as usize]);
                debug_assert!(
                    in_determined,
                    "peeler feedback peeled coordinate {idx} outside Hybrid determined set"
                );
                if self.missing.remove(VarId::new(idx)) {
                    self.recovered.push(idx);
                }
            }
        }
    }
}

fn map_graph_error(err: GraphError, fallback_index: u64) -> IngestError {
    match err {
        GraphError::InconsistentCheck { .. } => IngestError::Inconsistent,
        GraphError::LiveSpanExceeded {
            index,
            required,
            limit,
        } => IngestError::LiveSpanExceeded {
            index,
            required,
            limit,
        },
        GraphError::IndexNotRepresentable { index } => IngestError::IndexNotRepresentable { index },
        GraphError::HorizonRegressed { horizon, floor } => {
            IngestError::HorizonRegressed { horizon, floor }
        }
        GraphError::GeometryOverflow { cols, .. } => IngestError::LiveSpanExceeded {
            index: fallback_index,
            required: cols,
            limit: u32::MAX as usize,
        },
        _ => IngestError::DecoderFailed,
    }
}

#[cfg(test)]
mod tests {
    use super::map_graph_error;
    use crate::error::IngestError;
    use fgraph::GraphError;

    #[test]
    fn map_graph_error_covers_every_arm() {
        assert_eq!(
            map_graph_error(GraphError::InconsistentCheck { check: 7 }, 0),
            IngestError::Inconsistent
        );
        assert_eq!(
            map_graph_error(
                GraphError::LiveSpanExceeded {
                    index: 9,
                    required: 10,
                    limit: 8,
                },
                0,
            ),
            IngestError::LiveSpanExceeded {
                index: 9,
                required: 10,
                limit: 8,
            }
        );
        assert_eq!(
            map_graph_error(GraphError::IndexNotRepresentable { index: 42 }, 0),
            IngestError::IndexNotRepresentable { index: 42 }
        );
        assert_eq!(
            map_graph_error(
                GraphError::HorizonRegressed {
                    horizon: 1,
                    floor: 5,
                },
                0,
            ),
            IngestError::HorizonRegressed {
                horizon: 1,
                floor: 5,
            }
        );
        assert_eq!(
            map_graph_error(
                GraphError::GeometryOverflow {
                    rows: 4,
                    cols: u64::from(u32::MAX) + 1,
                },
                11,
            ),
            IngestError::LiveSpanExceeded {
                index: 11,
                required: u64::from(u32::MAX) + 1,
                limit: u32::MAX as usize,
            }
        );
        assert_eq!(
            map_graph_error(GraphError::ZeroSymbolLen, 0),
            IngestError::DecoderFailed
        );
    }

    #[test]
    fn solver_cache_handles_incremental_ldpc_and_hdpc_and_invalidation() {
        use super::{Config, Decoder, Encoder};
        use crate::IngestOutcome;
        use crate::packet::HdpcHeader;
        use alloc::vec;
        use alloc::vec::Vec;

        let cfg = Config {
            symbol_len: 16,
            window: 8,
            dc: 2,
            gen_k: 8,
            stride: 8,
            m: 4,
            gen_retain: 2,
        };
        let mut enc = Encoder::new(cfg).unwrap();
        let sources: Vec<Vec<u8>> = (0..8u8)
            .map(|i| (0..16u8).map(|b| i.wrapping_mul(31) ^ b).collect())
            .collect();
        let mut ldpc = Vec::new();
        for s in &sources {
            enc.push_source(s);
            let mut r = vec![0u8; 16];
            let h = enc.emit_ldpc_repair(&mut r);
            ldpc.push((h, r));
        }
        let completed = enc.take_completed_generations();
        assert_eq!(completed, [0]);

        // Drop 4 symbols so missing = {2, 3, 4, 5} stays fixed while repairs trickle in.
        let mut dec = Decoder::new(cfg).unwrap();
        for i in [0usize, 1, 6, 7] {
            assert_eq!(
                dec.try_ingest_source(i as u64, &sources[i]),
                Ok(IngestOutcome::Accepted)
            );
        }
        // Push one HDPC repair first so missing={2,3,4,5} enters SolverCache.
        let h0 = HdpcHeader {
            gen_id: 0,
            repair_local: 0,
        };
        assert_eq!(
            dec.try_ingest_hdpc_repair(h0, enc.hdpc_repair(0, 0).unwrap()),
            Ok(IngestOutcome::Accepted)
        );
        assert!(dec.solver_cache.is_some());
        assert_eq!(dec.try_residual_deficiency(), Ok(3));

        // Force resolve_now with zero new equations (exercises pure cache hit).
        dec.resolve_now();
        assert!(dec.solver_cache.is_some());
        assert_eq!(dec.try_residual_deficiency(), Ok(3));

        // Trickle LDPC repairs across the same missing column set.
        for (h, r) in &ldpc {
            if dec.is_known(2) && dec.is_known(3) && dec.is_known(4) && dec.is_known(5) {
                break;
            }
            assert_eq!(
                dec.try_ingest_ldpc_repair(*h, r),
                Ok(IngestOutcome::Accepted)
            );
        }

        // Feed remaining HDPC repairs until fully resolved.
        for j in 1..cfg.m {
            if dec.try_residual_deficiency().unwrap() == 0 {
                break;
            }
            let h = HdpcHeader {
                gen_id: 0,
                repair_local: j as u16,
            };
            assert_eq!(
                dec.try_ingest_hdpc_repair(h, enc.hdpc_repair(0, j).unwrap()),
                Ok(IngestOutcome::Accepted)
            );
        }
        assert_eq!(dec.try_residual_deficiency(), Ok(0));
        assert!(dec.solver_cache.is_none());
        for (i, s) in sources.iter().enumerate() {
            assert_eq!(dec.get(i as u64), Some(s.as_slice()));
        }
    }
}
