//! Policy layer: emission scheduling on the sender, and TTL-driven retirement,
//! deadline-aware give-up and HARQ NACK generation on the receiver.
//!
//! [`StreamSender`] decides *when* to spend bandwidth on repairs and answers
//! [`RepairRequest`]s with symbols the peer has not seen yet.
//! [`StreamReceiver`] decides when a symbol is no longer worth waiting for.
//! Neither adds codec state; both wrap [`Encoder`] / [`Decoder`].
//!
//! Time is caller-supplied logical ticks — the codec owns no clock. Each source
//! symbol carries the sender's `send_tick`; its deadline is `send_tick +
//! ttl_ticks`. Deadlines for *lost* indices are interpolated from a linear fit
//! over received `(index, send_tick)` samples — exact for a constant-rate
//! stream, best-effort otherwise.

use alloc::{vec, vec::Vec};
use core::fmt;

use crate::codec::{Config, Decoder, Encoder, Footprint, ReceiverLimits};
use crate::error::{ConfigError, IngestError, IngestOutcome};
use crate::packet::{HdpcHeader, RepairHeader};

/// Streaming session geometry and timing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StreamConfig {
    /// Codec geometry; must be identical on both peers.
    pub mix: Config,
    /// A source symbol must be delivered within `ttl_ticks` of its send tick.
    pub ttl_ticks: u64,
    /// Round-trip estimate. A NACK is only issued when the deadline is at least
    /// this far away — otherwise the repair could not return in time.
    pub rtt_ticks: u64,
}

/// A HARQ repair request: ask the sender for up to `deficiency` additional
/// HDPC repair symbols for `gen_id`.
///
/// Because HDPC generations are MDS in isolation, fresh HDPC repairs add
/// rank until a generation's `m` repair budget is exhausted; across overlapping
/// generations or mixed LDPC + HDPC equations, however, attributing global
/// deficiency to individual generations is a HARQ heuristic rather than a
/// guarantee that those symbols alone will close the full residual system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RepairRequest {
    /// Generation that is short of symbols.
    pub gen_id: u64,
    /// How many additional independent symbols are requested for this generation.
    pub deficiency: usize,
}

/// A repair symbol the sender wants put on the wire.
///
/// The variant carries the header the receiver needs; the payload is passed
/// alongside it, borrowed from the sender, and is only valid for the duration
/// of the callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Emission {
    /// A sparse LDPC repair over the current sliding window.
    Ldpc(RepairHeader),
    /// A dense HDPC repair for one generation.
    Hdpc(HdpcHeader),
}

/// How aggressively a [`StreamSender`] emits repairs before anyone asks and
/// reserves HDPC capacity for HARQ retransmission.
///
/// Proactive rate is transport policy, not codec geometry: it trades bandwidth
/// against how often recovery has to wait for a HARQ round trip. Because
/// [`StreamReceiver::nacks_into`] is a HARQ heuristic over per-generation
/// deficiency, keeping `proactive_hdpc < m` leaves reserve repairs available for
/// [`StreamSender::serve_nack`] within the `m` and `gen_retain` bounds. See
/// the README for measured starting values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SenderPolicy {
    /// Emit one LDPC repair every `ldpc_period` source symbols. `0` disables
    /// proactive LDPC repairs entirely.
    pub ldpc_period: usize,
    /// Emit this many HDPC repairs as soon as a generation completes. The rest
    /// of the generation's `m` repairs stay in reserve for
    /// [`StreamSender::serve_nack`].
    pub proactive_hdpc: usize,
}

/// How many of a generation's `m` repairs have already been sent.
#[derive(Clone, Copy)]
struct GenCursor {
    gen_id: u64,
    next: usize,
}

/// Sender: drives the encoder from an emission policy and answers HARQ NACKs.
///
/// The codec itself has no policy — this is the piece that decides *when* to
/// spend bandwidth on repairs. It also tracks which of each generation's `m`
/// HDPC repairs have been sent, so a [`RepairRequest`] is answered with symbols
/// the receiver has not already been sent proactively (up to the generation's
/// `m` repair budget while retained). Because each HDPC generation is MDS in
/// isolation, fresh repairs contribute rank until the generation saturates,
/// though mixed or overlapping residual systems may require further rounds.
pub struct StreamSender {
    enc: Encoder,
    policy: SenderPolicy,
    /// Source symbols pushed since the last proactive LDPC repair.
    since_ldpc: usize,
    /// One slot per retained generation, mirroring the encoder's ring.
    cursors: Vec<Option<GenCursor>>,
    /// Generations that completed on the last push.
    completed: Vec<u64>,
    /// LDPC repair payload buffer.
    payload: Vec<u8>,
}

impl fmt::Debug for StreamSender {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamSender")
            .field("config", &self.enc.config())
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}

impl StreamSender {
    /// Build a sender for `cfg` under `policy`.
    pub fn new(cfg: Config, policy: SenderPolicy) -> Result<Self, ConfigError> {
        let enc = Encoder::new(cfg)?;
        Ok(Self {
            policy,
            since_ldpc: 0,
            cursors: vec![None; cfg.gen_retain],
            completed: Vec::new(),
            payload: vec![0u8; cfg.symbol_len],
            enc,
        })
    }

    /// The geometry this sender was built with.
    #[inline]
    pub fn config(&self) -> Config {
        self.enc.config()
    }

    /// The policy this sender was built with.
    #[inline]
    pub fn policy(&self) -> SenderPolicy {
        self.policy
    }

    /// Record the next source symbol; returns the absolute index assigned to
    /// it. The symbol itself is transmitted unchanged — the code is systematic.
    pub fn push_source(&mut self, data: &[u8]) -> u64 {
        self.since_ldpc = self.since_ldpc.saturating_add(1);
        self.enc.push_source(data)
    }

    /// Hand every repair the policy wants emitted after the last
    /// [`push_source`](Self::push_source) to `f`, as `(header, payload)`.
    ///
    /// Reuses internal buffers, so a steady-state send loop does not allocate.
    pub fn emit_pending(&mut self, mut f: impl FnMut(Emission, &[u8])) {
        let period = self.policy.ldpc_period;
        if period > 0 && self.since_ldpc >= period {
            self.since_ldpc = 0;
            let header = self.enc.emit_ldpc_repair(&mut self.payload);
            f(Emission::Ldpc(header), &self.payload);
        }

        let mut completed = core::mem::take(&mut self.completed);
        completed.clear();
        self.enc.drain_completed_generations(&mut completed);
        for &gen_id in &completed {
            self.open_cursor(gen_id);
            self.send_hdpc(gen_id, self.policy.proactive_hdpc, &mut f);
        }
        self.completed = completed;
    }

    /// Answer a HARQ [`RepairRequest`] with fresh HDPC repairs for its
    /// generation.
    ///
    /// Emits as many as are still unsent and still retained, which may be fewer
    /// than asked: a generation that has aged out of the encoder's `gen_retain`
    /// window, or whose `m` repairs are exhausted, cannot be topped up.
    pub fn serve_nack(&mut self, req: RepairRequest, mut f: impl FnMut(Emission, &[u8])) {
        self.send_hdpc(req.gen_id, req.deficiency, &mut f);
    }

    #[inline]
    fn slot(&self, gen_id: u64) -> usize {
        (gen_id % self.cursors.len() as u64) as usize
    }

    fn open_cursor(&mut self, gen_id: u64) {
        let s = self.slot(gen_id);
        self.cursors[s] = Some(GenCursor { gen_id, next: 0 });
    }

    /// Emit up to `count` not-yet-sent repairs of `gen_id`.
    fn send_hdpc(&mut self, gen_id: u64, count: usize, f: &mut impl FnMut(Emission, &[u8])) {
        let s = self.slot(gen_id);
        let Some(cursor) = self.cursors[s].filter(|c| c.gen_id == gen_id) else {
            return; // evicted from the ring, or never completed
        };
        let m = self.enc.config().m;
        let end = cursor.next.saturating_add(count).min(m);
        for j in cursor.next..end {
            let Some(payload) = self.enc.hdpc_repair(gen_id, j) else {
                break; // generation evicted mid-loop
            };
            let header = HdpcHeader {
                gen_id,
                repair_local: j as u16,
            };
            f(Emission::Hdpc(header), payload);
        }
        self.cursors[s] = Some(GenCursor { gen_id, next: end });
    }
}

/// Deadline-aware receiver wrapping the combined codec.
pub struct StreamReceiver {
    dec: Decoder,
    cfg: StreamConfig,
    /// Linear send-tick fit endpoints: lowest- and highest-index samples.
    lo: Option<(u64, u64)>,
    hi: Option<(u64, u64)>,
    /// Highest source index referenced by any admitted symbol.
    max_index: u64,
    /// Source indices below this have been retired.
    retired_below: u64,
}

impl fmt::Debug for StreamReceiver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StreamReceiver")
            .field("config", &self.cfg)
            .field("retired_below", &self.retired_below)
            .field("max_index", &self.max_index)
            .finish_non_exhaustive()
    }
}

impl StreamReceiver {
    /// Build a receiver for `cfg` with default bounded storage limits
    /// (`ReceiverLimits::default_for(cfg.mix)`).
    pub fn new(cfg: StreamConfig) -> Result<Self, ConfigError> {
        Self::with_limits(cfg, ReceiverLimits::default_for(cfg.mix))
    }

    /// Build a receiver for `cfg` enforcing explicit storage `limits`.
    pub fn with_limits(cfg: StreamConfig, limits: ReceiverLimits) -> Result<Self, ConfigError> {
        Ok(Self {
            dec: Decoder::with_limits(cfg.mix, limits)?,
            cfg,
            lo: None,
            hi: None,
            max_index: 0,
            retired_below: 0,
        })
    }

    /// The bounded storage limits enforced by this receiver.
    #[inline]
    pub fn limits(&self) -> ReceiverLimits {
        self.dec.limits()
    }

    /// Whether the underlying decoder has latched an algebraic or ingestion
    /// failure and requires [`reset`](Self::reset).
    #[inline]
    pub fn is_failed(&self) -> bool {
        self.dec.is_failed()
    }

    /// Clear all receiver decoder state and timing history while preserving the
    /// configured geometry, timing policy, and storage limits.
    pub fn reset(&mut self) {
        self.dec.reset();
        self.lo = None;
        self.hi = None;
        self.max_index = 0;
        self.retired_below = 0;
    }

    // --- ingest ----------------------------------------------------------

    /// Ingest a received source symbol stamped with the sender's `send_tick`,
    /// returning whether it was admitted, duplicate, or already retired.
    ///
    /// Timing state (`lo`, `hi`, `max_index`) is updated only when the decoder
    /// returns [`IngestOutcome::Accepted`].
    pub fn try_ingest_source(
        &mut self,
        index: u64,
        data: &[u8],
        send_tick: u64,
    ) -> Result<IngestOutcome, IngestError> {
        let outcome = self.dec.try_ingest_source(index, data)?;
        if outcome == IngestOutcome::Accepted {
            self.observe_tick(index, send_tick);
            self.max_index = self.max_index.max(index);
        }
        Ok(outcome)
    }

    /// Ingest a received source symbol stamped with the sender's `send_tick`.
    ///
    /// On an ingestion error, the timing model stays untouched and any
    /// consistency failure remains latched on the decoder; symbol length
    /// mismatches still panic contextually.
    pub fn ingest_source(&mut self, index: u64, data: &[u8], send_tick: u64) {
        if self.try_ingest_source(index, data, send_tick).is_err() {
            self.dec.latch_failure();
        }
    }

    /// Take a symbol buffer the decoder has finished with, if one is spare.
    #[inline]
    pub fn take_recycled(&mut self) -> Option<Vec<u8>> {
        self.dec.take_recycled()
    }

    /// Ingest a source symbol whose buffer the caller hands over, returning
    /// whether it was admitted, duplicate, or already retired.
    ///
    /// Timing state (`lo`, `hi`, `max_index`) is updated only when the decoder
    /// returns [`IngestOutcome::Accepted`].
    pub fn try_ingest_source_owned(
        &mut self,
        index: u64,
        data: Vec<u8>,
        send_tick: u64,
    ) -> Result<IngestOutcome, IngestError> {
        let outcome = self.dec.try_ingest_source_owned(index, data)?;
        if outcome == IngestOutcome::Accepted {
            self.observe_tick(index, send_tick);
            self.max_index = self.max_index.max(index);
        }
        Ok(outcome)
    }

    /// Ingest a source symbol whose buffer the caller hands over.
    ///
    /// Same as [`ingest_source`](Self::ingest_source) without the copy; use it
    /// when the transport owns the datagram buffer. On an ingestion error, the
    /// timing model stays untouched and any consistency failure remains latched
    /// on the decoder; symbol length mismatches still panic contextually.
    pub fn ingest_source_owned(&mut self, index: u64, data: Vec<u8>, send_tick: u64) {
        if self
            .try_ingest_source_owned(index, data, send_tick)
            .is_err()
        {
            self.dec.latch_failure();
        }
    }

    /// Ingest a received LDPC repair symbol, returning whether it was admitted,
    /// duplicate, or already retired.
    ///
    /// `max_index` is updated only when the decoder returns
    /// [`IngestOutcome::Accepted`].
    pub fn try_ingest_ldpc_repair(
        &mut self,
        header: RepairHeader,
        data: &[u8],
    ) -> Result<IngestOutcome, IngestError> {
        let outcome = self.dec.try_ingest_ldpc_repair(header, data)?;
        if outcome == IngestOutcome::Accepted && header.window_span > 0 {
            let end = header
                .window_base
                .saturating_add(u64::from(header.window_span - 1));
            self.max_index = self.max_index.max(end);
        }
        Ok(outcome)
    }

    /// Ingest a received LDPC repair symbol.
    ///
    /// On an ingestion error, the timing model stays untouched and any
    /// consistency failure remains latched on the decoder; symbol length
    /// mismatches still panic contextually.
    pub fn ingest_ldpc_repair(&mut self, header: RepairHeader, data: &[u8]) {
        if self.try_ingest_ldpc_repair(header, data).is_err() {
            self.dec.latch_failure();
        }
    }

    /// Ingest a received HDPC repair symbol, returning whether it was admitted,
    /// duplicate, or already retired.
    ///
    /// `max_index` is updated only when the decoder returns
    /// [`IngestOutcome::Accepted`].
    pub fn try_ingest_hdpc_repair(
        &mut self,
        header: HdpcHeader,
        data: &[u8],
    ) -> Result<IngestOutcome, IngestError> {
        let outcome = self.dec.try_ingest_hdpc_repair(header, data)?;
        if outcome == IngestOutcome::Accepted {
            let end = Self::gen_last_index_from(&self.cfg, header.gen_id);
            self.max_index = self.max_index.max(end);
        }
        Ok(outcome)
    }

    /// Ingest a received HDPC repair symbol.
    ///
    /// On an ingestion error, the timing model stays untouched and any
    /// consistency failure remains latched on the decoder; symbol length
    /// mismatches still panic contextually.
    pub fn ingest_hdpc_repair(&mut self, header: HdpcHeader, data: &[u8]) {
        if self.try_ingest_hdpc_repair(header, data).is_err() {
            self.dec.latch_failure();
        }
    }

    // --- queries ---------------------------------------------------------

    /// Whether source symbol `index` is available (received or recovered).
    #[inline]
    pub fn is_known(&self, index: u64) -> bool {
        self.dec.is_known(index)
    }

    /// Borrow source symbol `index`, if it is available.
    #[inline]
    pub fn get(&self, index: u64) -> Option<&[u8]> {
        self.dec.get(index)
    }

    /// Exact residual deficiency: independent symbols still needed overall.
    ///
    /// Recomputed here if retirement invalidated it — the ingest path does not
    /// pay for the signal. Returns [`IngestError::DecoderFailed`] if the
    /// decoder has latched a failure.
    #[inline]
    pub fn try_residual_deficiency(&mut self) -> Result<usize, IngestError> {
        self.dec.try_residual_deficiency()
    }

    /// Exact residual deficiency: independent symbols still needed overall.
    ///
    /// Recomputed here if retirement invalidated it — the ingest path does not
    /// pay for the signal.
    ///
    /// # Panics
    ///
    /// Panics if the decoder has latched a failure; check
    /// [`is_failed`](Self::is_failed) or use
    /// [`try_residual_deficiency`](Self::try_residual_deficiency).
    #[inline]
    pub fn residual_deficiency(&mut self) -> usize {
        self.dec.residual_deficiency()
    }

    /// Missing source indices the last solve could not determine.
    ///
    /// Recomputed here if retirement invalidated the cached signal. Returns
    /// [`IngestError::DecoderFailed`] if the decoder has latched a failure.
    #[inline]
    pub fn try_unresolved_indices(&mut self) -> Result<&[u64], IngestError> {
        self.dec.try_unresolved_indices()
    }

    /// Drain the source indices recovered since the last call.
    #[inline]
    pub fn drain_recovered(&mut self) -> impl Iterator<Item = u64> + '_ {
        self.dec.drain_recovered()
    }

    /// Retained state sizes, for memory diagnostics.
    #[inline]
    pub fn footprint(&self) -> Footprint {
        self.dec.footprint()
    }

    /// Lowest source index still tracked (everything below is retired).
    #[inline]
    pub fn retired_below(&self) -> u64 {
        self.retired_below
    }

    /// HARQ NACKs worth issuing at `now`: needy generations whose deadline is
    /// still at least one RTT away.
    ///
    /// This is a HARQ heuristic that distributes the global residual deficiency
    /// across generations grouped by `idx / stride`; it does not guarantee
    /// closure over arbitrary mixed LDPC + HDPC or overlapping-generation
    /// equations. Calling this method may trigger a residual solve if prior
    /// retirement invalidated the cached deficiency signal. Returns an empty
    /// list if the decoder has latched a failure.
    pub fn nacks(&mut self, now: u64) -> Vec<RepairRequest> {
        let mut out = Vec::new();
        self.nacks_into(now, &mut out);
        out
    }

    /// [`nacks`](Self::nacks), appending into a caller-owned buffer.
    ///
    /// Reuses `out`'s capacity and performs zero heap allocations while
    /// grouping unresolved indices by generation (`idx / stride`). Distributing
    /// global deficiency over generation buckets is a HARQ heuristic rather than
    /// a closure guarantee over arbitrary mixed equations. Calling this method
    /// may trigger a residual solve if prior retirement invalidated the cached
    /// deficiency signal; returns without appending if the decoder has latched
    /// a failure.
    pub fn nacks_into(&mut self, now: u64, out: &mut Vec<RepairRequest>) {
        let Ok(mut deficit) = self.dec.try_residual_deficiency() else {
            return;
        };
        if deficit == 0 {
            return;
        }
        let stride = self.cfg.mix.stride as u64;
        if stride == 0 {
            return;
        }

        // Split-borrow timing/config fields so `unresolved` can borrow `self.dec`.
        let lo = &self.lo;
        let hi = &self.hi;
        let cfg = &self.cfg;
        let Ok(unresolved) = self.dec.try_unresolved_indices() else {
            return;
        };

        // `unresolved` is strictly ascending, so `idx / stride` groups contiguously.
        let mut current_gen: Option<(u64, usize)> = None;
        let mut flush = |gen_id: u64, count: usize| -> bool {
            if deficit == 0 {
                return true;
            }
            if Self::gen_deadline_from(lo, hi, cfg, gen_id).saturating_sub(now) >= cfg.rtt_ticks {
                let req = count.min(deficit);
                out.push(RepairRequest {
                    gen_id,
                    deficiency: req,
                });
                deficit -= req;
            }
            deficit == 0
        };

        for &idx in unresolved {
            let gen_id = idx / stride;
            match current_gen {
                Some((g, count)) if g == gen_id => {
                    current_gen = Some((g, count + 1));
                }
                Some((g, count)) => {
                    if flush(g, count) {
                        current_gen = None;
                        break;
                    }
                    current_gen = Some((gen_id, 1));
                }
                None => {
                    current_gen = Some((gen_id, 1));
                }
            }
        }
        if let Some((g, count)) = current_gen {
            flush(g, count);
        }
    }

    /// Advance logical time to `now`, retiring every generation and source
    /// index whose deadline has passed. Returns the indices that expired
    /// *unrecovered* (the deadline-aware give-up set).
    ///
    /// Deadlines are monotone in index under the linear fit, so the horizon is
    /// a binary search rather than a per-index walk, and the abandoned set
    /// comes straight out of the decoder's missing set. Returns empty if no
    /// timing samples exist yet or if the decoder has latched a failure.
    pub fn advance(&mut self, now: u64) -> Vec<u64> {
        let mut out = Vec::new();
        self.advance_into(now, &mut out);
        out
    }

    /// [`advance`](Self::advance), appending into a caller-owned buffer.
    ///
    /// Reuses `out`'s capacity, so a per-tick loop does not allocate. Returns
    /// without mutating state or `out` if no timing samples exist yet or if the
    /// decoder has latched a failure.
    pub fn advance_into(&mut self, now: u64, out: &mut Vec<u64>) {
        if self.lo.is_none() || self.dec.is_failed() {
            return;
        }

        let (mut lo, mut hi) = (self.retired_below, self.max_index.saturating_add(1));
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if Self::deadline_from(&self.lo, &self.hi, self.cfg.ttl_ticks, mid) < now {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let horizon = lo;
        if horizon <= self.retired_below {
            return;
        }

        let prev_len = out.len();
        out.extend(self.dec.missing_in(self.retired_below, horizon));
        if self.dec.try_retire_below(horizon).is_ok() {
            self.retired_below = horizon;
        } else {
            out.truncate(prev_len);
        }
    }

    // --- internals -------------------------------------------------------

    fn observe_tick(&mut self, index: u64, tick: u64) {
        match (self.lo, self.hi) {
            (Some((li, _)), Some((hi, _))) => {
                if index < li {
                    self.lo = Some((index, tick));
                }
                if index > hi {
                    self.hi = Some((index, tick));
                }
            }
            _ => {
                self.lo = Some((index, tick));
                self.hi = Some((index, tick));
            }
        }
    }

    /// Interpolated/extrapolated send tick for `index` from the linear fit.
    ///
    /// The slope is clamped non-negative so the result is monotone in `index`,
    /// which [`advance`](Self::advance) binary-searches over.
    fn estimate_tick_from(lo: &Option<(u64, u64)>, hi: &Option<(u64, u64)>, index: u64) -> u64 {
        let (Some((li, lt)), Some((hi, ht))) = (*lo, *hi) else {
            return 0;
        };
        if hi <= li {
            return lt;
        }
        let den = (hi - li) as u128;
        let dt = ht.saturating_sub(lt) as u128;
        if dt == 0 {
            return lt;
        }
        if index >= li {
            let dx = (index - li) as u128;
            let delta = (dx * dt) / den;
            let clamped = delta.min(u128::from(u64::MAX)) as u64;
            lt.saturating_add(clamped)
        } else {
            let dx = (li - index) as u128;
            let delta = (dx * dt) / den;
            let clamped = delta.min(u128::from(u64::MAX)) as u64;
            lt.saturating_sub(clamped)
        }
    }

    #[inline]
    fn deadline_from(
        lo: &Option<(u64, u64)>,
        hi: &Option<(u64, u64)>,
        ttl_ticks: u64,
        index: u64,
    ) -> u64 {
        Self::estimate_tick_from(lo, hi, index).saturating_add(ttl_ticks)
    }

    #[inline]
    fn gen_last_index_from(cfg: &StreamConfig, gen_id: u64) -> u64 {
        let stride = cfg.mix.stride as u64;
        let offset = (cfg.mix.gen_k as u64).saturating_sub(1);
        gen_id.saturating_mul(stride).saturating_add(offset)
    }

    /// A generation's deadline is that of its last (latest) source symbol.
    #[inline]
    fn gen_deadline_from(
        lo: &Option<(u64, u64)>,
        hi: &Option<(u64, u64)>,
        cfg: &StreamConfig,
        gen_id: u64,
    ) -> u64 {
        Self::deadline_from(
            lo,
            hi,
            cfg.ttl_ticks,
            Self::gen_last_index_from(cfg, gen_id),
        )
    }
}
