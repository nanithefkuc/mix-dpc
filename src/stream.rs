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

use crate::codec::{Config, Decoder, Encoder, Footprint};
use crate::error::ConfigError;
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

/// A HARQ repair request: send `deficiency` more repair symbols for `gen_id`.
/// Because the HDPC is MDS, *any* `deficiency` fresh symbols close the gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RepairRequest {
    /// Generation that is short of symbols.
    pub gen_id: u64,
    /// How many additional independent symbols are needed.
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

/// How aggressively a [`StreamSender`] emits repairs before anyone asks.
///
/// Proactive rate is transport policy, not codec geometry: it trades bandwidth
/// against how often recovery has to wait for a HARQ round trip. See the README
/// for measured starting values.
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
/// HDPC repairs have been sent, so a NACK is answered with symbols the receiver
/// has not already seen. Because the HDPC layer is MDS, any fresh symbol is as
/// good as any other.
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

impl core::fmt::Debug for StreamSender {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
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
        self.since_ldpc += 1;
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
        let end = (cursor.next + count).min(m);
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
    /// Highest source index referenced by any received symbol.
    max_index: u64,
    /// Source indices below this have been retired.
    retired_below: u64,
}

impl core::fmt::Debug for StreamReceiver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamReceiver")
            .field("config", &self.cfg)
            .field("retired_below", &self.retired_below)
            .field("max_index", &self.max_index)
            .finish_non_exhaustive()
    }
}

impl StreamReceiver {
    /// Build a receiver for `cfg`, whose geometry must match the sender's.
    pub fn new(cfg: StreamConfig) -> Result<Self, ConfigError> {
        Ok(Self {
            dec: Decoder::new(cfg.mix)?,
            cfg,
            lo: None,
            hi: None,
            max_index: 0,
            retired_below: 0,
        })
    }

    // --- ingest ----------------------------------------------------------

    /// Ingest a received source symbol stamped with the sender's `send_tick`.
    pub fn ingest_source(&mut self, index: u64, data: &[u8], send_tick: u64) {
        self.observe_tick(index, send_tick);
        self.max_index = self.max_index.max(index);
        self.dec.ingest_source(index, data);
    }

    /// Take a symbol buffer the decoder has finished with, if one is spare.
    #[inline]
    pub fn take_recycled(&mut self) -> Option<Vec<u8>> {
        self.dec.take_recycled()
    }

    /// Ingest a source symbol whose buffer the caller hands over.
    ///
    /// Same as [`ingest_source`](Self::ingest_source) without the copy; use it
    /// when the transport owns the datagram buffer.
    pub fn ingest_source_owned(&mut self, index: u64, data: Vec<u8>, send_tick: u64) {
        self.observe_tick(index, send_tick);
        self.max_index = self.max_index.max(index);
        self.dec.ingest_source_owned(index, data);
    }

    /// Ingest a received LDPC repair symbol.
    pub fn ingest_ldpc_repair(&mut self, header: RepairHeader, data: &[u8]) {
        if header.window_span > 0 {
            let end = header.window_base + header.window_span as u64 - 1;
            self.max_index = self.max_index.max(end);
        }
        self.dec.ingest_ldpc_repair(header, data);
    }

    /// Ingest a received HDPC repair symbol.
    pub fn ingest_hdpc_repair(&mut self, header: HdpcHeader, data: &[u8]) {
        self.max_index = self.max_index.max(self.gen_last_index(header.gen_id));
        self.dec.ingest_hdpc_repair(header, data);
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
    /// pay for the signal.
    #[inline]
    pub fn residual_deficiency(&mut self) -> usize {
        self.dec.residual_deficiency()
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
    pub fn nacks(&mut self, now: u64) -> Vec<RepairRequest> {
        let mut out = Vec::new();
        self.nacks_into(now, &mut out);
        out
    }

    /// [`nacks`](Self::nacks), appending into a caller-owned buffer.
    ///
    /// Reuses `out`'s capacity, so a per-tick loop does not allocate.
    pub fn nacks_into(&mut self, now: u64, out: &mut Vec<RepairRequest>) {
        use std::collections::BTreeMap;
        let mut deficit = self.dec.residual_deficiency();
        if deficit == 0 {
            return;
        }
        // Undetermined symbols grouped by covering generation.
        let stride = self.cfg.mix.stride as u64;
        let mut per_gen: BTreeMap<u64, usize> = BTreeMap::new();
        for &i in self.dec.unresolved_indices() {
            *per_gen.entry(i / stride).or_default() += 1;
        }
        // Distribute the exact global deficiency over in-budget generations,
        // capped by how many of each generation's symbols are undetermined.
        for (gen_id, undetermined) in per_gen {
            if deficit == 0 {
                break;
            }
            if self.gen_deadline(gen_id).saturating_sub(now) < self.cfg.rtt_ticks {
                continue; // no time for a round trip
            }
            let req = undetermined.min(deficit);
            out.push(RepairRequest {
                gen_id,
                deficiency: req,
            });
            deficit -= req;
        }
    }

    /// Advance logical time to `now`, retiring every generation and source
    /// index whose deadline has passed. Returns the indices that expired
    /// *unrecovered* (the deadline-aware give-up set).
    ///
    /// Deadlines are monotone in index under the linear fit, so the horizon is
    /// a binary search rather than a per-index walk, and the abandoned set
    /// comes straight out of the decoder's missing set.
    pub fn advance(&mut self, now: u64) -> Vec<u64> {
        let mut out = Vec::new();
        self.advance_into(now, &mut out);
        out
    }

    /// [`advance`](Self::advance), appending into a caller-owned buffer.
    ///
    /// Reuses `out`'s capacity, so a per-tick loop does not allocate.
    pub fn advance_into(&mut self, now: u64, out: &mut Vec<u64>) {
        if self.lo.is_none() {
            return; // no timing samples yet
        }

        let (mut lo, mut hi) = (self.retired_below, self.max_index + 1);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.deadline(mid) < now {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let horizon = lo;
        if horizon <= self.retired_below {
            return;
        }

        out.extend(self.dec.missing_in(self.retired_below, horizon));
        self.dec.retire_below(horizon);
        self.retired_below = horizon;
    }

    // --- internals -------------------------------------------------------

    fn observe_tick(&mut self, index: u64, tick: u64) {
        match self.lo {
            None => {
                self.lo = Some((index, tick));
                self.hi = Some((index, tick));
            }
            Some((li, _)) => {
                if index < li {
                    self.lo = Some((index, tick));
                }
                if index > self.hi.expect("hi set with lo").0 {
                    self.hi = Some((index, tick));
                }
            }
        }
    }

    /// Interpolated/extrapolated send tick for `index` from the linear fit.
    ///
    /// The slope is clamped non-negative so the result is monotone in `index`,
    /// which [`advance`](Self::advance) binary-searches over.
    fn estimate_tick(&self, index: u64) -> u64 {
        let (Some((li, lt)), Some((hi, ht))) = (self.lo, self.hi) else {
            return 0;
        };
        if hi == li {
            return lt;
        }
        let num = (index as i128 - li as i128) * ht.saturating_sub(lt) as i128;
        let den = hi as i128 - li as i128;
        (lt as i128 + num / den).max(0) as u64
    }

    #[inline]
    fn deadline(&self, index: u64) -> u64 {
        self.estimate_tick(index) + self.cfg.ttl_ticks
    }

    #[inline]
    fn gen_last_index(&self, gen_id: u64) -> u64 {
        gen_id * self.cfg.mix.stride as u64 + self.cfg.mix.gen_k as u64 - 1
    }

    /// A generation's deadline is that of its last (latest) source symbol.
    #[inline]
    fn gen_deadline(&self, gen_id: u64) -> u64 {
        self.deadline(self.gen_last_index(gen_id))
    }
}
