//! HDPC layer: dense MDS parity over GF(256).
//!
//! Source indices are tiled into (optionally overlapping) fixed-size generations.
//! Within a generation, repair `r` is a Cauchy-weighted sum of the generation's
//! source symbols, so any `gen_k` of `gen_k + m` symbols reconstruct it.
//!
//! The decoder does not run a black-box Reed–Solomon decode per generation. It
//! stores each received repair as a dense GF(256) equation over the
//! generation's sources; the codec merges those with the unresolved LDPC rows
//! into one residual system (see [`crate::internals::solver`]). This yields the
//! exact combined deficiency and cross-generation / partial recovery.

use std::collections::HashMap;

use scrs::cauchy::cauchy_coeff;
use scrs::gf256::GfElem;

use crate::error::ConfigError;
use scrs::simd::xor_scaled_bytes_rows;

use crate::internals::symbol::{plan, scale_xor_into_with_plan};

/// Maps source indices onto generations. Generation `g` covers
/// `[g*stride, g*stride + gen_k)`; `stride < gen_k` overlaps generations.
#[derive(Clone, Copy, Debug)]
pub struct GenLayout {
    pub gen_k: usize,
    pub stride: usize,
}

impl GenLayout {
    #[inline]
    pub fn base(&self, gen_id: u64) -> u64 {
        gen_id * self.stride as u64
    }

    #[inline]
    pub fn last_index(&self, gen_id: u64) -> u64 {
        self.base(gen_id) + self.gen_k as u64 - 1
    }

    /// Invoke `f(gen_id, local_index)` for every generation covering `i`.
    pub fn for_each_gen(&self, i: u64, mut f: impl FnMut(u64, usize)) {
        let stride = self.stride as u64;
        let gen_k = self.gen_k as u64;
        let g_max = i / stride;
        let lo = if i >= gen_k {
            (i - gen_k) / stride + 1
        } else {
            0
        };
        for g in lo..=g_max {
            let base = g * stride;
            if base <= i && i < base + gen_k {
                f(g, (i - base) as usize);
            }
        }
    }
}

/// Cauchy coefficient multiplying source `local` (`0..gen_k`) into repair `r`
/// (`0..m`). MDS by construction for `gen_k + m <= 256`.
#[inline]
pub(crate) fn hdpc_coeff(gen_k: usize, local: usize, r: usize) -> u8 {
    cauchy_coeff(GfElem(local as u8), GfElem((gen_k + r) as u8)).to_byte()
}

/// The full `gen_k x m` Cauchy coefficient block, row-major by `local`.
///
/// Held as `GfElem` so a source's whole coefficient row can be handed to the
/// SCRS row kernel without a per-symbol conversion.
fn coeff_block(gen_k: usize, m: usize) -> Vec<GfElem> {
    let mut t = Vec::with_capacity(gen_k * m);
    for local in 0..gen_k {
        for r in 0..m {
            t.push(GfElem(hdpc_coeff(gen_k, local, r)));
        }
    }
    t
}

fn check(gen_k: usize, stride: usize, m: usize) -> Result<(), ConfigError> {
    if gen_k == 0 || m == 0 || gen_k + m > 256 {
        return Err(ConfigError::InvalidHdpcGeometry { gen_k, m });
    }
    if stride == 0 || stride > gen_k {
        return Err(ConfigError::GenStrideOutOfRange { stride, gen_k });
    }
    Ok(())
}

/// Smallest generation-ring capacity that keeps every concurrently-accumulating
/// generation in a distinct slot. With `stride == gen_k` (no overlap) this is 1.
#[inline]
pub const fn min_gen_retain(gen_k: usize, stride: usize) -> usize {
    gen_k.div_ceil(stride)
}

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

/// One slot of the encoder's generation ring.
struct GenSlot {
    /// Generation currently occupying this slot; `None` when never used.
    gen_id: Option<u64>,
    /// Source symbols folded in so far; the generation is complete at `gen_k`.
    fed: usize,
}

/// Folds source symbols into each generation's dense Cauchy repairs.
///
/// Live generations are held in a fixed ring of `retain` slots
/// (`slot = gen_id % retain`), backed by one flat `retain * m * symbol_len`
/// buffer allocated up front. Opening a generation evicts whatever older
/// generation shared its slot, so encoder memory is bounded regardless of
/// stream length and the steady state allocates nothing.
///
/// `retain` is the sender's HARQ budget: a generation stays addressable by
/// [`repair`](Self::repair) for `retain * stride` source symbols after it opens.
/// Past that, [`repair`](Self::repair) returns `None` and the sender must treat
/// the generation as unrecoverable rather than retransmit it.
pub struct HdpcEncoder {
    layout: GenLayout,
    gen_k: usize,
    m: usize,
    symbol_len: usize,
    retain: usize,
    /// `retain * m * symbol_len`; repair `r` of slot `s` at
    /// `[(s*m + r) * symbol_len ..][..symbol_len]`.
    repairs: Vec<u8>,
    /// `gen_k * m` Cauchy coefficients, `coeffs[local * m + r]`.
    coeffs: Vec<GfElem>,
    slots: Vec<GenSlot>,
    completed: Vec<u64>,
}

impl HdpcEncoder {
    /// `retain` is the number of generations kept addressable; it must be at
    /// least [`min_gen_retain`] so concurrently-accumulating generations do not
    /// collide in the ring.
    pub fn new(
        gen_k: usize,
        stride: usize,
        m: usize,
        symbol_len: usize,
        retain: usize,
    ) -> Result<Self, ConfigError> {
        if symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        check(gen_k, stride, m)?;
        let min = min_gen_retain(gen_k, stride);
        if retain < min {
            return Err(ConfigError::GenRetainTooSmall { retain, min });
        }
        Ok(Self {
            layout: GenLayout { gen_k, stride },
            gen_k,
            m,
            symbol_len,
            retain,
            repairs: vec![0u8; retain * m * symbol_len],
            coeffs: coeff_block(gen_k, m),
            slots: (0..retain)
                .map(|_| GenSlot {
                    gen_id: None,
                    fed: 0,
                })
                .collect(),
            completed: Vec::new(),
        })
    }

    #[inline]
    fn slot_of(&self, gen_id: u64) -> usize {
        (gen_id % self.retain as u64) as usize
    }

    /// Byte range of slot `s`'s repair block.
    #[inline]
    fn block(&self, s: usize) -> std::ops::Range<usize> {
        let w = self.m * self.symbol_len;
        s * w..(s + 1) * w
    }

    /// Fold source `index` into every generation covering it. A generation whose
    /// last data symbol lands is pushed to the completed list.
    pub fn push_source(&mut self, index: u64, data: &[u8]) {
        // Opening index of a generation: claim its slot, evicting the older
        // generation that shared it.
        if index.is_multiple_of(self.layout.stride as u64) {
            let g = index / self.layout.stride as u64;
            let s = self.slot_of(g);
            if self.slots[s].gen_id != Some(g) {
                let blk = self.block(s);
                self.repairs[blk].fill(0);
                self.slots[s] = GenSlot {
                    gen_id: Some(g),
                    fed: 0,
                };
            }
        }

        let layout = self.layout;
        let (gen_k, m, sl, retain) = (self.gen_k, self.m, self.symbol_len, self.retain);
        let repairs = &mut self.repairs;
        let slots = &mut self.slots;
        let completed = &mut self.completed;
        let coeffs = &self.coeffs;
        layout.for_each_gen(index, |g, local| {
            let s = (g % retain as u64) as usize;
            // Only accumulate into the slot this generation actually owns; a
            // generation opened before the encoder started, or already evicted,
            // must not corrupt its successor.
            if slots[s].gen_id != Some(g) {
                return;
            }
            // One source symbol into all `m` repair rows of this generation's
            // block, source-major: the kernel loads `data` once and
            // updates four destinations at a time on GFNI hosts.
            let base = s * m * sl;
            let crow = &coeffs[local * m..local * m + m];
            xor_scaled_bytes_rows(&mut repairs[base..base + m * sl], sl, crow, data);
            slots[s].fed += 1;
            if slots[s].fed == gen_k {
                completed.push(g);
            }
        });
    }

    /// Move the generation ids whose repairs became ready since the last drain
    /// into `out`, retaining this encoder's buffer capacity.
    pub fn drain_completed_into(&mut self, out: &mut Vec<u64>) {
        out.append(&mut self.completed);
    }

    /// Borrow repair `r` (`0..m`) of a completed, still-retained generation.
    ///
    /// Returns `None` once the generation has been evicted from the ring — see
    /// the `retain` budget on [`HdpcEncoder`].
    pub fn repair(&self, gen_id: u64, r: usize) -> Option<&[u8]> {
        if r >= self.m {
            return None;
        }
        let s = self.slot_of(gen_id);
        let slot = &self.slots[s];
        if slot.gen_id != Some(gen_id) || slot.fed != self.gen_k {
            return None;
        }
        let off = (s * self.m + r) * self.symbol_len;
        Some(&self.repairs[off..off + self.symbol_len])
    }
}

// ---------------------------------------------------------------------------
// Decoder-side dense row store
// ---------------------------------------------------------------------------

/// A received HDPC repair, kept as a dense GF(256) equation over its
/// generation's sources and *progressively reduced* against the sources that
/// have become known.
struct StoredRow {
    /// Original RHS with every folded column already XORed out.
    rhs: Vec<u8>,
    /// Bit `local` set once that column has been folded into `rhs`.
    folded: Vec<u64>,
    /// Columns still unfolded, i.e. the row's live terms.
    remaining: usize,
}

impl StoredRow {
    #[inline]
    fn is_folded(&self, local: usize) -> bool {
        self.folded[local / 64] & (1 << (local % 64)) != 0
    }

    #[inline]
    fn mark(&mut self, local: usize) {
        self.folded[local / 64] |= 1 << (local % 64);
        self.remaining -= 1;
    }
}

/// One stored repair as a dense equation over its generation's sources.
pub struct HdpcRow<'a> {
    pub r: usize,
    pub base: u64,
    /// RHS reduced against every currently-known source of the generation.
    pub rhs: &'a [u8],
    row: &'a StoredRow,
    coeffs: &'a [GfElem],
    gen_k: usize,
    m: usize,
}

impl HdpcRow<'_> {
    /// `(source_index, coefficient)` for every column not yet folded into
    /// [`rhs`](Self::rhs) — the row's unknowns.
    pub fn terms(&self) -> impl Iterator<Item = (u64, u8)> + '_ {
        (0..self.gen_k).filter_map(move |local| {
            if self.row.is_folded(local) {
                return None;
            }
            Some((
                self.base + local as u64,
                self.coeffs[local * self.m + self.r].to_byte(),
            ))
        })
    }

    /// Whether every column has been folded out (the row carries no unknowns).
    #[inline]
    pub fn is_spent(&self) -> bool {
        self.row.remaining == 0
    }
}

/// Stores received HDPC repair rows for the residual solver.
pub struct HdpcRowStore {
    layout: GenLayout,
    gen_k: usize,
    m: usize,
    /// `gen_k * m` Cauchy coefficients, `coeffs[local * m + r]`.
    coeffs: Vec<GfElem>,
    rows: HashMap<(u64, usize), StoredRow>,
}

impl HdpcRowStore {
    pub fn new(gen_k: usize, stride: usize, m: usize) -> Result<Self, ConfigError> {
        check(gen_k, stride, m)?;
        Ok(Self {
            layout: GenLayout { gen_k, stride },
            gen_k,
            m,
            coeffs: coeff_block(gen_k, m),
            rows: HashMap::new(),
        })
    }

    #[inline]
    pub fn layout(&self) -> GenLayout {
        self.layout
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Store repair `r` of `gen_id` (idempotent on duplicate delivery).
    pub fn push(&mut self, gen_id: u64, r: usize, data: &[u8]) {
        let gen_k = self.gen_k;
        self.rows.entry((gen_id, r)).or_insert_with(|| StoredRow {
            rhs: data.to_vec(),
            folded: vec![0u64; gen_k.div_ceil(64)],
            remaining: gen_k,
        });
    }

    /// Fold every newly-known source of the rows covering `[lo, hi)` into their
    /// running reduction.
    ///
    /// Reducing a row used to be redone from scratch on every solve — `gen_k`
    /// full-symbol GF(256) passes per row per solve, which dominated the whole
    /// loss path. Each column is now folded exactly once, when its source first
    /// becomes known.
    pub fn reduce<'a>(&mut self, lo: u64, hi: u64, known: impl Fn(u64) -> Option<&'a [u8]>) {
        let (gen_k, m) = (self.gen_k, self.m);
        let (layout, coeffs) = (self.layout, &self.coeffs);
        let plan = plan();
        for (&(gen_id, r), row) in self.rows.iter_mut() {
            if row.remaining == 0 {
                continue;
            }
            let base = layout.base(gen_id);
            if base < lo || base + gen_k as u64 > hi {
                continue; // not a live equation yet
            }
            for local in 0..gen_k {
                if row.is_folded(local) {
                    continue;
                }
                let c = coeffs[local * m + r].to_byte();
                if c == 0 {
                    row.mark(local); // contributes nothing, ever
                    continue;
                }
                if let Some(v) = known(base + local as u64) {
                    scale_xor_into_with_plan(plan, &mut row.rhs, v, c);
                    row.mark(local);
                }
            }
        }
    }

    /// Iterate the stored rows as dense equations, borrowing each reduced RHS.
    pub fn rows(&self) -> impl Iterator<Item = HdpcRow<'_>> + '_ {
        self.rows.iter().map(|(&(gen_id, r), row)| HdpcRow {
            r,
            base: self.layout.base(gen_id),
            rhs: &row.rhs,
            row,
            coeffs: &self.coeffs,
            gen_k: self.gen_k,
            m: self.m,
        })
    }

    /// Drop rows for generations entirely below `horizon`.
    pub fn retire_below(&mut self, horizon: u64) {
        let gen_k = self.gen_k as u64;
        let layout = self.layout;
        self.rows
            .retain(|&(g, _), _| layout.base(g) + gen_k > horizon);
    }
}
