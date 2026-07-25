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

use crate::error::ConfigError;
use crate::internals::hdpc::{HdpcEncoder, HdpcRow, HdpcRowStore};
use crate::internals::ldpc::{LdpcDecoder, LdpcEncoder};
use crate::internals::ring::IndexSet;
use crate::internals::solver::{self, Row};
use crate::packet::{HdpcHeader, RepairHeader};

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
    /// Check the geometry without building a codec.
    ///
    /// [`Encoder::new`] and [`Decoder::new`] apply exactly these rules; this
    /// lets a caller validate a parsed or negotiated configuration up front.
    pub fn validate(&self) -> Result<(), ConfigError> {
        Encoder::new(*self)?;
        Decoder::new(*self)?;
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

impl core::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Encoder")
            .field("config", &self.cfg)
            .finish_non_exhaustive()
    }
}

/// Receiver: peels, then runs the unified residual solve to a fixpoint.
pub struct Decoder {
    ldpc: LdpcDecoder,
    hdpc: HdpcRowStore,
    cfg: Config,
    /// Indices below this have been retired.
    low: u64,
    /// One past the highest source index known to exist.
    high: u64,
    /// Currently-missing source indices in `[low, high)`, as a bitmap.
    missing: IndexSet,
    /// Exact deficiency from the last solve: independent symbols still needed.
    deficiency: usize,
    /// Missing indices left undetermined by the last solve.
    undetermined: Vec<u64>,
    /// Indices recovered since the caller last drained them.
    recovered: Vec<u64>,
    /// Reused row-building buffers (see [`RowScratch`]).
    scratch: RowScratch,
    /// The residual system changed since the last solve in a way that can
    /// determine new symbols. See [`Decoder::resolve`].
    dirty: bool,
    /// The cached signal needs a recompute before it can be read (retirement
    /// dropped rows and columns). Recovery is unaffected — see
    /// [`Decoder::retire_below`].
    stale: bool,
}

impl core::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Decoder")
            .field("config", &self.cfg)
            .field("window", &(self.low..self.high))
            .field("missing", &self.missing.len())
            .field("deficiency", &self.deficiency)
            .finish_non_exhaustive()
    }
}

impl Decoder {
    /// Build a decoder for `cfg`, which must match the sender's exactly.
    pub fn new(cfg: Config) -> Result<Self, ConfigError> {
        Ok(Self {
            ldpc: LdpcDecoder::new(cfg.symbol_len, cfg.dc)?,
            hdpc: HdpcRowStore::new(cfg.gen_k, cfg.stride, cfg.m)?,
            cfg,
            low: 0,
            high: 0,
            missing: IndexSet::new(),
            deficiency: 0,
            undetermined: Vec::new(),
            recovered: Vec::new(),
            scratch: RowScratch::default(),
            dirty: false,
            stale: false,
        })
    }

    /// The geometry this decoder was built with.
    #[inline]
    pub fn config(&self) -> Config {
        self.cfg
    }

    /// Ingest a received source symbol at absolute `index`.
    pub fn ingest_source(&mut self, index: u64, data: &[u8]) {
        self.ldpc.push_source(index, data);
        self.drop_missing(index);
        self.note_upto(index + 1);
        self.resolve();
    }

    /// Take a symbol buffer the decoder has finished with, if one is spare.
    ///
    /// Pair with [`ingest_source_owned`](Self::ingest_source_owned): receive
    /// into the returned buffer and hand it straight back, and the ingest path
    /// neither copies nor allocates in steady state.
    #[inline]
    pub fn take_recycled(&mut self) -> Option<Vec<u8>> {
        self.ldpc.take_recycled()
    }

    /// Ingest a received source symbol whose buffer the caller hands over.
    ///
    /// A transport that already owns the datagram's heap buffer avoids the
    /// `memcpy` [`ingest_source`](Self::ingest_source) pays. The decoder
    /// keeps the buffer while the symbol is live and recycles it into its pool
    /// on retirement, so this does not allocate either.
    pub fn ingest_source_owned(&mut self, index: u64, data: Vec<u8>) {
        debug_assert_eq!(data.len(), self.cfg.symbol_len);
        self.ldpc.push_source_owned(index, data);
        self.drop_missing(index);
        self.note_upto(index + 1);
        self.resolve();
    }

    /// Ingest a received LDPC repair symbol.
    pub fn ingest_ldpc_repair(&mut self, header: RepairHeader, data: &[u8]) {
        self.ldpc.push_repair(header, data);
        if header.window_span > 0 {
            self.note_upto(header.window_base + header.window_span as u64);
        }
        self.dirty = true;
        self.resolve();
    }

    /// Ingest a received HDPC repair symbol.
    pub fn ingest_hdpc_repair(&mut self, header: HdpcHeader, data: &[u8]) {
        let gen_id = header.gen_id;
        self.hdpc.push(gen_id, header.repair_local as usize, data);
        self.note_upto(self.hdpc.layout().last_index(gen_id) + 1);
        self.dirty = true;
        self.resolve();
    }

    /// Force a residual solve even if no new equation or column change is
    /// pending.
    ///
    /// The gating in `resolve` is exact, so this only costs time. It exists so
    /// tests can check the gate against an always-solving decoder, and is not
    /// part of the supported surface.
    #[doc(hidden)]
    pub fn resolve_now(&mut self) {
        self.dirty = true;
        self.resolve();
    }

    /// Whether source symbol `index` is available (received or recovered).
    #[inline]
    pub fn is_known(&self, index: u64) -> bool {
        self.ldpc.is_known(index)
    }

    /// Borrow source symbol `index`, if it is available.
    #[inline]
    pub fn get(&self, index: u64) -> Option<&[u8]> {
        self.ldpc.get(index)
    }

    /// Exact undecodability signal: independent symbols still needed to resolve
    /// the current residual (`|missing| - combined rank`).
    ///
    /// Kept exact incrementally across ingests; only retirement forces a
    /// recompute, which happens here rather than on the ingest path.
    pub fn residual_deficiency(&mut self) -> usize {
        self.refresh_signal();
        self.deficiency
    }

    /// Missing (known-to-exist, not yet recovered) source indices in
    /// `[lo, hi)`. Used by the deadline layer to name the give-up set without
    /// probing every index in the retirement range.
    pub fn missing_in(&self, lo: u64, hi: u64) -> impl Iterator<Item = u64> + '_ {
        self.missing.range(lo, hi)
    }

    /// Missing source indices the last solve could not determine.
    pub fn unresolved_indices(&mut self) -> &[u64] {
        self.refresh_signal();
        &self.undetermined
    }

    #[inline]
    fn refresh_signal(&mut self) {
        if self.stale {
            self.resolve_now();
        }
    }

    /// Reclaim all decoder state for source indices below `horizon`.
    ///
    /// Retirement only ever *shrinks* the residual system — a row that
    /// references a retired column stops being eligible — so it can never
    /// determine anything new and needs no solve. It does invalidate the cached
    /// signal (columns and rows both vanish, and the rank change is not
    /// derivable cheaply), which the next query recomputes.
    pub fn retire_below(&mut self, horizon: u64) {
        if horizon == 0 {
            return;
        }
        self.ldpc.retire_below(horizon);
        self.hdpc.retire_below(horizon);
        self.missing.retire_below(horizon);
        self.undetermined.retain(|&i| i >= horizon);
        // Recovery events are pruned lazily, in `drain_recovered`: retirement
        // runs once per symbol on a streaming receiver, and an O(n) scan there
        // showed up as a measurable per-ingest cost. This is only a bound
        // against a caller that never drains at all.
        if self.recovered.len() > RECOVERED_SOFT_CAP {
            self.recovered.retain(|&i| i >= horizon);
        }
        if horizon > self.low {
            self.low = horizon;
        }
        self.stale = true;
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
    /// This is how a transport learns what became deliverable; the alternative
    /// is polling [`is_known`](Self::is_known) per index. Indices already
    /// dropped by [`retire_below`](Self::retire_below) are filtered out, so an
    /// event is never reported for a symbol the decoder no longer holds.
    ///
    /// Draining reuses the queue's buffer, so this does not allocate.
    #[inline]
    pub fn drain_recovered(&mut self) -> impl Iterator<Item = u64> + '_ {
        let low = self.low;
        self.recovered.drain(..).filter(move |&i| i >= low)
    }

    /// Extend the known-existence horizon to `upto` (exclusive), recording any
    /// not-yet-received indices as missing.
    ///
    /// A new unknown column adds no equation, so the rank is unchanged and the
    /// deficiency rises by exactly one per discovered gap — no solve needed.
    fn note_upto(&mut self, upto: u64) {
        while self.high < upto {
            let j = self.high;
            if j >= self.low && !self.ldpc.is_known(j) {
                self.missing.insert(j);
                // `note_upto` is monotone in `j`, so this stays sorted.
                self.undetermined.push(j);
                self.deficiency += 1;
            }
            self.high += 1;
        }
    }

    /// Drop `index` from the residual: it is now known.
    ///
    /// `deficiency = n - rank`. Deleting an undetermined column leaves the rank
    /// untouched (its pivot row has another nonzero by definition), so the
    /// deficiency falls by exactly one; at `deficiency == 0` the rank is capped
    /// by the column count and it stays zero — hence `saturating_sub`.
    /// Several columns can disappear in one batch (a peel cascade), so the
    /// stale `undetermined` entries left behind are only ever observed after
    /// the solve this marks dirty.
    fn drop_missing(&mut self, index: u64) {
        if !self.missing.remove(index) {
            return;
        }
        if let Ok(pos) = self.undetermined.binary_search(&index) {
            self.undetermined.remove(pos);
        }
        self.deficiency = self.deficiency.saturating_sub(1);
        self.dirty = true;
    }

    /// Peel + unified residual solve to a fixpoint, updating the cached signal.
    ///
    /// The dense solve only runs when the residual system changed in a way that
    /// can create a new singleton row. Exactly two events can:
    ///
    /// * a new **equation** arrived (LDPC or HDPC repair, or retirement
    ///   reshaping the system) — the caller sets [`Self::dirty`]; or
    /// * a **column disappeared** — a missing index became known by arrival,
    ///   peeling, or a previous solve — [`Self::drop_missing`] sets it.
    ///
    /// A newly *discovered* missing index only widens row supports, so it can
    /// never determine anything; its effect on the signal is exact and applied
    /// incrementally in [`Self::note_upto`]. That is what keeps
    /// `residual_deficiency()` exact without solving on every ingest.
    fn resolve(&mut self) {
        let start = self.recovered.len();
        self.ldpc.drain_recovered_into(&mut self.recovered);
        for k in start..self.recovered.len() {
            let i = self.recovered[k];
            self.drop_missing(i);
        }
        if !self.dirty {
            return;
        }
        self.dirty = false;
        self.stale = false;
        loop {
            if self.missing.is_empty() {
                self.deficiency = 0;
                self.undetermined.clear();
                return;
            }
            if self.hdpc.is_empty() && !self.ldpc.has_unresolved() {
                // No equations: every missing symbol is undetermined.
                self.deficiency = self.missing.len();
                self.undetermined.clear();
                self.undetermined.extend(self.missing.iter());
                return;
            }
            // Fold everything newly known into the stored HDPC rows before
            // building the system; each column is folded exactly once.
            let ldpc = &self.ldpc;
            self.hdpc.reduce(self.low, self.high, |i| ldpc.get(i));

            let unknowns: Vec<u64> = self.missing.iter().collect();
            let mut scratch = std::mem::take(&mut self.scratch);
            let rows = self.build_rows(&unknowns, &mut scratch);
            let sol = solver::solve(&unknowns, &rows, self.cfg.symbol_len);
            drop(rows);
            self.scratch = scratch;

            if sol.recovered.is_empty() {
                self.deficiency = sol.deficiency;
                self.undetermined = sol.undetermined;
                return;
            }
            for (idx, val) in sol.recovered {
                self.missing.remove(idx);
                self.recovered.push(idx);
                self.ldpc.push_source_owned(idx, val);
            }
            let start = self.recovered.len();
            self.ldpc.drain_recovered_into(&mut self.recovered);
            for k in start..self.recovered.len() {
                self.missing.remove(self.recovered[k]);
            }
        }
    }

    /// Build the residual equations over `unknowns` (the current missing set).
    ///
    /// Nothing is copied: LDPC rows borrow the reduced symbol out of the
    /// peeling decoder and HDPC rows borrow the running reduction out of the
    /// row store. Only the term lists land in `scratch`, whose buffers are
    /// reused across solves.
    fn build_rows<'a>(&'a self, unknowns: &[u64], scratch: &'a mut RowScratch) -> Vec<Row<'a>> {
        let gen_k = self.cfg.gen_k as u64;
        // `unknowns` is a snapshot of `missing`, so membership is a bit test.
        debug_assert_eq!(unknowns.len(), self.missing.len());
        let live = |i: &u64| self.missing.contains(*i);
        let hdpc_live = |hr: &HdpcRow<'_>| {
            hr.base >= self.low && hr.base + gen_k <= self.high && !hr.is_spent()
        };

        // Pass 1: fill the term lists.
        //
        // Unresolved LDPC rows (GF(2)); include only if every unknown neighbor
        // is a live column.
        let mut n_terms = 0usize;
        for (neighbors, _) in self.ldpc.unresolved_equations() {
            if !neighbors.iter().all(live) {
                continue;
            }
            let terms = scratch.term_slot(n_terms);
            terms.clear();
            terms.extend(neighbors.iter().map(|&i| (i, 1u8)));
            n_terms += 1;
        }
        let n_ldpc = n_terms;

        // HDPC rows (GF(256) Cauchy); include only fully-arrived, non-retired
        // generations, whose every unfolded column is therefore a live one.
        for hr in self.hdpc.rows().filter(hdpc_live) {
            let terms = scratch.term_slot(n_terms);
            terms.clear();
            terms.extend(hr.terms());
            n_terms += 1;
        }

        // Pass 2: hand out borrows. Both filters are replayed verbatim, so the
        // i-th surviving equation pairs with the i-th term slot.
        let mut rows = Vec::with_capacity(n_terms);
        for ((_, reduced), terms) in self
            .ldpc
            .unresolved_equations()
            .filter(|(n, _)| n.iter().all(live))
            .zip(scratch.terms.iter())
        {
            rows.push(Row {
                terms,
                rhs: reduced,
            });
        }
        for (hr, terms) in self
            .hdpc
            .rows()
            .filter(hdpc_live)
            .zip(scratch.terms[n_ldpc..].iter())
        {
            rows.push(Row { terms, rhs: hr.rhs });
        }
        rows
    }
}

/// Reusable per-solve term lists, one per residual row.
///
/// Owned by [`Decoder`] and taken out for the duration of a solve, so a
/// steady-state `resolve()` on the loss path allocates nothing. Right-hand
/// sides are not copied at all: rows borrow them from the LDPC decoder and the
/// HDPC row store.
#[derive(Default)]
struct RowScratch {
    terms: Vec<Vec<(u64, u8)>>,
}

impl RowScratch {
    /// Term list `n`, growing the pool by at most one slot per call.
    #[inline]
    fn term_slot(&mut self, n: usize) -> &mut Vec<(u64, u8)> {
        if self.terms.len() == n {
            self.terms.push(Vec::new());
        }
        &mut self.terms[n]
    }
}
