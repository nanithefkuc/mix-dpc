//! Decoder-side dense HDPC row store.
//!
//! Received HDPC repairs are retained as dense GF(256) equations over each
//! generation's source range `[base, base + gen_k)` and reduced progressively
//! as source symbols become known.

use alloc::collections::BTreeMap;
use alloc::collections::btree_map::Entry;
use alloc::vec::Vec;
use core::fmt;
use core::mem;

use fgf::{Elem, ops};
use fgraph::weight::{Bits, Payload};

use crate::error::{ConfigError, IngestError, IngestOutcome};
use crate::internals::symbol::Gf8;

const DEFAULT_POOL_BYTES: usize = 262_144;
const MIN_POOL_ENTRIES: usize = 8;
const MAX_POOL_ENTRIES: usize = 256;

fn check_geometry(
    gen_k: usize,
    stride: usize,
    m: usize,
    symbol_len: usize,
) -> Result<(), ConfigError> {
    if symbol_len == 0 {
        return Err(ConfigError::ZeroSymbolLen);
    }
    if gen_k == 0 || m == 0 || gen_k.saturating_add(m) > 256 {
        return Err(ConfigError::InvalidHdpcGeometry { gen_k, m });
    }
    if stride == 0 || stride > gen_k {
        return Err(ConfigError::GenStrideOutOfRange { stride, gen_k });
    }
    Ok(())
}

/// Cauchy coefficient multiplying source `local` (`0..gen_k`) into repair `r`
/// (`0..m`). MDS by construction for `gen_k + m <= 256`.
#[inline]
fn cauchy_coeff(gen_k: usize, local: usize, r: usize) -> Elem<Gf8> {
    let sum = (local as u8) ^ ((gen_k + r) as u8);
    Elem::<Gf8>::from_raw(sum).inv()
}

fn coeff_block(gen_k: usize, m: usize) -> Vec<Elem<Gf8>> {
    let mut coeffs = Vec::with_capacity(gen_k * m);
    for local in 0..gen_k {
        for r in 0..m {
            coeffs.push(cauchy_coeff(gen_k, local, r));
        }
    }
    coeffs
}

/// A received HDPC repair kept as a dense GF(256) equation over its
/// generation's sources and progressively reduced against known sources.
struct StoredRow {
    /// Original RHS with every folded column already XORed out.
    rhs: Vec<u8>,
    /// Fixed 256-bit mask (`gen_k <= 256`): bit `local` is set once folded.
    folded: [u64; 4],
    /// Columns still unfolded, i.e. the row's live unknown count.
    remaining: usize,
    /// True once `remaining == 0` and `rhs` has been verified all-zero.
    verified_zero: bool,
}

impl StoredRow {
    #[inline]
    fn is_folded(&self, local: usize) -> bool {
        debug_assert!(local < 256);
        self.folded[local / 64] & (1u64 << (local % 64)) != 0
    }

    #[inline]
    fn mark(&mut self, local: usize) {
        debug_assert!(local < 256);
        debug_assert!(!self.is_folded(local));
        debug_assert!(self.remaining > 0);
        self.folded[local / 64] |= 1u64 << (local % 64);
        self.remaining -= 1;
    }
}

/// Per-generation occupancy counters for a bounded ring slot (`m <= 255`).
#[derive(Clone, Copy, Debug, Default)]
struct GenMeta {
    live: u16,
    active: u16,
    unverified: u16,
}

#[inline]
fn max_ring_gens(m: usize) -> usize {
    let raw = (2048 / m).clamp(8, 256);
    1usize << (usize::BITS - 1 - raw.leading_zeros())
}

enum ReduceOutcome {
    Unchanged,
    BecameVerified,
    BecameUnverified,
    StillUnverified,
}

#[allow(clippy::too_many_arguments)]
fn reduce_stored_row<'a>(
    row: &mut StoredRow,
    base: u64,
    r: usize,
    hi: u64,
    gen_k: usize,
    m: usize,
    symbol_len: usize,
    coeffs: &[Elem<Gf8>],
    known: &impl Fn(u64) -> Option<&'a [u8]>,
) -> ReduceOutcome {
    if row.remaining == 0 {
        if row.verified_zero {
            return ReduceOutcome::Unchanged;
        }
        if !Bits::is_zero(&row.rhs) {
            return ReduceOutcome::StillUnverified;
        }
        row.verified_zero = true;
        return ReduceOutcome::BecameVerified;
    }
    if base >= hi {
        return ReduceOutcome::Unchanged;
    }
    let limit = ((hi - base).min(gen_k as u64)) as usize;
    for local in 0..limit {
        if row.is_folded(local) {
            continue;
        }
        let coeff = coeffs[local * m + r];
        if coeff.is_zero() {
            row.mark(local);
            if row.remaining == 0 {
                break;
            }
            continue;
        }
        if let Some(sym) = known(base + local as u64) {
            debug_assert_eq!(sym.len(), symbol_len, "known symbol length mismatch");
            ops::mul_add::<Gf8>(&mut row.rhs, coeff, sym);
            row.mark(local);
            if row.remaining == 0 {
                break;
            }
        }
    }
    if row.remaining == 0 {
        if !Bits::is_zero(&row.rhs) {
            return ReduceOutcome::BecameUnverified;
        }
        row.verified_zero = true;
        return ReduceOutcome::BecameVerified;
    }
    ReduceOutcome::Unchanged
}

/// One stored HDPC repair as a dense equation over its generation's sources.
pub struct HdpcRow<'a> {
    /// Generation identifier of this repair row.
    pub gen_id: u64,
    /// Repair index within the generation (`0..m`).
    pub r: usize,
    /// First source index covered by this generation (`gen_id * stride`).
    pub base: u64,
    /// RHS reduced against every currently-known source of the generation.
    pub rhs: &'a [u8],
    row: &'a StoredRow,
    coeffs: &'a [Elem<Gf8>],
    gen_k: usize,
    m: usize,
}

impl fmt::Debug for HdpcRow<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HdpcRow")
            .field("gen_id", &self.gen_id)
            .field("r", &self.r)
            .field("base", &self.base)
            .field("remaining", &self.row.remaining)
            .field("rhs_len", &self.rhs.len())
            .finish()
    }
}

impl HdpcRow<'_> {
    /// `(source_index, coefficient)` for every column not yet folded into
    /// [`rhs`](Self::rhs) — the row's residual unknowns.
    pub fn terms(&self) -> impl Iterator<Item = (u64, Elem<Gf8>)> + '_ {
        (0..self.gen_k).filter_map(move |local| {
            if self.row.is_folded(local) {
                return None;
            }
            Some((
                self.base + local as u64,
                self.coeffs[local * self.m + self.r],
            ))
        })
    }

    /// Whether every column has been folded out (the row carries no unknowns).
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[inline]
    pub fn is_spent(&self) -> bool {
        self.row.remaining == 0
    }

    /// Number of unfolded columns remaining in this row.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[inline]
    pub fn remaining(&self) -> usize {
        self.row.remaining
    }
}

/// Stores received HDPC repair rows for progressive reduction and the residual
/// solver.
pub struct HdpcRowStore {
    gen_k: usize,
    stride: usize,
    m: usize,
    symbol_len: usize,
    /// `gen_k * m` Cauchy coefficients, `coeffs[local * m + r]`.
    coeffs: Vec<Elem<Gf8>>,
    /// Bounded circular ring of generation slots `[base_gen, base_gen + ring_len)`,
    /// laid out flat as `cap_gens * m` entries indexed by `phys_gen * m + r`.
    ring_slots: Vec<Option<StoredRow>>,
    /// Per-generation live/active/unverified counters parallel to `ring_slots`.
    ring_meta: Vec<GenMeta>,
    /// Power-of-two ring capacity in generations (`0` until first push).
    cap_gens: usize,
    /// Upper bound on ring capacity in generations (power of two).
    max_ring_gens: usize,
    /// Physical ring index corresponding to `base_gen`.
    head: usize,
    /// Lowest generation currently spanned by the ring (meaningful if `ring_len > 0`).
    base_gen: u64,
    /// Number of consecutive generation slots active in the ring.
    ring_len: usize,
    /// Cold fallback for sparse or overflowing `gen_id` values outside the
    /// bounded ring span. Empty during steady-state streaming.
    overflow: BTreeMap<(u64, usize), StoredRow>,
    /// Total stored rows (active + spent) across ring and overflow.
    row_count: usize,
    /// Number of stored rows with `remaining > 0`.
    active_count: usize,
    /// Number of stored rows with `remaining == 0 && !verified_zero`.
    unverified_spent_count: usize,
    /// Bounded pool of retired/reset `symbol_len` RHS buffers for reuse.
    rhs_pool: Vec<Vec<u8>>,
    /// Maximum number of buffers retained in `rhs_pool`.
    pool_cap: usize,
}

impl fmt::Debug for HdpcRowStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HdpcRowStore")
            .field("gen_k", &self.gen_k)
            .field("stride", &self.stride)
            .field("m", &self.m)
            .field("symbol_len", &self.symbol_len)
            .field("rows", &self.row_count)
            .field("active", &self.active_count)
            .field("pooled_rhs", &self.rhs_pool.len())
            .field("pool_cap", &self.pool_cap)
            .finish()
    }
}

impl HdpcRowStore {
    /// Construct a dense HDPC row store for the given generation geometry and
    /// symbol byte length.
    ///
    /// When `pool_capacity` is `None`, the RHS buffer recycling cap defaults to
    /// `(262_144 / symbol_len).clamp(8, 256)`. Passing `Some(0)` disables
    /// recycling cleanly.
    pub fn new(
        gen_k: usize,
        stride: usize,
        m: usize,
        symbol_len: usize,
        pool_capacity: Option<usize>,
    ) -> Result<Self, ConfigError> {
        check_geometry(gen_k, stride, m, symbol_len)?;
        let pool_cap = pool_capacity.unwrap_or_else(|| {
            (DEFAULT_POOL_BYTES / symbol_len).clamp(MIN_POOL_ENTRIES, MAX_POOL_ENTRIES)
        });
        Ok(Self {
            gen_k,
            stride,
            m,
            symbol_len,
            coeffs: coeff_block(gen_k, m),
            ring_slots: Vec::new(),
            ring_meta: Vec::new(),
            cap_gens: 0,
            max_ring_gens: max_ring_gens(m),
            head: 0,
            base_gen: 0,
            ring_len: 0,
            overflow: BTreeMap::new(),
            row_count: 0,
            active_count: 0,
            unverified_spent_count: 0,
            rhs_pool: Vec::new(),
            pool_cap,
        })
    }

    /// Source symbols per generation.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[inline]
    pub fn gen_k(&self) -> usize {
        self.gen_k
    }

    /// Source-index stride between consecutive generations.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[inline]
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Repair symbols per generation.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[inline]
    pub fn m(&self) -> usize {
        self.m
    }

    /// Byte length of each stored symbol buffer.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[inline]
    pub fn symbol_len(&self) -> usize {
        self.symbol_len
    }

    /// Maximum number of recycled RHS buffers retained in the pool.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[inline]
    pub fn pool_capacity(&self) -> usize {
        self.pool_cap
    }

    /// Total number of stored rows (both active and spent) currently retained.
    ///
    /// Spent rows remain retained until their generation retires so duplicate
    /// deliveries continue to be recognized.
    #[inline]
    pub fn len(&self) -> usize {
        self.row_count
    }

    /// Number of stored rows that still carry at least one unfolded unknown.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[inline]
    pub fn active_len(&self) -> usize {
        self.active_count
    }

    /// Whether there are no active (non-spent) rows (`active_len() == 0`).
    ///
    /// Spent rows from unretired generations may still remain in the store;
    /// use [`is_empty_store`](Self::is_empty_store) to test whether zero rows
    /// are stored at all.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active_count == 0
    }

    /// Whether zero rows (active or spent) are stored.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[inline]
    pub fn is_empty_store(&self) -> bool {
        self.row_count == 0
    }

    #[inline]
    fn take_rhs_buf(pool: &mut Vec<Vec<u8>>, symbol_len: usize, data: &[u8]) -> Vec<u8> {
        let mut buf = pool.pop().unwrap_or_else(|| Vec::with_capacity(symbol_len));
        buf.clear();
        buf.extend_from_slice(data);
        buf
    }

    #[inline]
    fn recycle_buf(pool: &mut Vec<Vec<u8>>, pool_cap: usize, mut buf: Vec<u8>) {
        if buf.capacity() > 0 && pool.len() < pool_cap {
            buf.clear();
            pool.push(buf);
        }
    }

    #[inline]
    fn overflow_has_gen(&self, gen_id: u64) -> bool {
        self.overflow
            .range((gen_id, 0)..=(gen_id, usize::MAX))
            .next()
            .is_some()
    }

    fn grow_ring(&mut self, needed: usize) {
        let new_cap = if self.cap_gens == 0 {
            8.min(self.max_ring_gens)
        } else {
            needed.next_power_of_two().min(self.max_ring_gens)
        };
        debug_assert!(new_cap.is_power_of_two() && new_cap >= needed);
        let mut new_slots = Vec::with_capacity(new_cap * self.m);
        new_slots.resize_with(new_cap * self.m, || None);
        let mut new_meta = alloc::vec![GenMeta::default(); new_cap];

        if self.ring_len > 0 {
            let old_mask = self.cap_gens - 1;
            let m = self.m;
            for (off, dst_meta) in new_meta.iter_mut().enumerate().take(self.ring_len) {
                let src_phys = (self.head + off) & old_mask;
                let meta = mem::take(&mut self.ring_meta[src_phys]);
                *dst_meta = meta;
                if meta.live > 0 {
                    let src_base = src_phys * m;
                    let dst_base = off * m;
                    for r in 0..m {
                        new_slots[dst_base + r] = self.ring_slots[src_base + r].take();
                    }
                }
            }
        }

        self.ring_slots = new_slots;
        self.ring_meta = new_meta;
        self.cap_gens = new_cap;
        self.head = 0;
    }

    /// Resolve `gen_id` to a physical ring generation index, expanding the
    /// ring within `max_ring_gens` when needed, or return `None` to route sparse
    /// outliers to `overflow`.
    fn ensure_ring_phys(&mut self, gen_id: u64) -> Option<usize> {
        if self.ring_len == 0 {
            if self.cap_gens == 0 {
                self.grow_ring(1);
            }
            self.base_gen = gen_id;
            self.head = 0;
            self.ring_len = 1;
            return Some(0);
        }
        if gen_id >= self.base_gen {
            let offset = gen_id - self.base_gen;
            if offset >= self.max_ring_gens as u64 {
                return None;
            }
            let offset = offset as usize;
            let needed = offset + 1;
            if needed > self.cap_gens {
                self.grow_ring(needed);
            }
            if needed > self.ring_len {
                self.ring_len = needed;
            }
            Some((self.head + offset) & (self.cap_gens - 1))
        } else {
            let gap = self.base_gen - gen_id;
            if gap > self.max_ring_gens as u64 {
                return None;
            }
            let gap = gap as usize;
            let needed = gap.checked_add(self.ring_len)?;
            if needed > self.max_ring_gens {
                return None;
            }
            if needed > self.cap_gens {
                self.grow_ring(needed);
            }
            let mask = self.cap_gens - 1;
            self.head = (self.head + self.cap_gens - gap) & mask;
            self.base_gen = gen_id;
            self.ring_len = needed;
            Some(self.head)
        }
    }

    #[inline]
    fn insert_ring(&mut self, phys: usize, r: usize, data: &[u8]) -> IngestOutcome {
        let slot_idx = phys * self.m + r;
        if self.ring_slots[slot_idx].is_some() {
            return IngestOutcome::Duplicate;
        }
        let rhs = Self::take_rhs_buf(&mut self.rhs_pool, self.symbol_len, data);
        self.ring_slots[slot_idx] = Some(StoredRow {
            rhs,
            folded: [0u64; 4],
            remaining: self.gen_k,
            verified_zero: false,
        });
        self.ring_meta[phys].live += 1;
        self.ring_meta[phys].active += 1;
        self.row_count += 1;
        self.active_count += 1;
        IngestOutcome::Accepted
    }

    fn insert_overflow(&mut self, gen_id: u64, r: usize, data: &[u8]) -> IngestOutcome {
        match self.overflow.entry((gen_id, r)) {
            Entry::Occupied(_) => IngestOutcome::Duplicate,
            Entry::Vacant(slot) => {
                let rhs = Self::take_rhs_buf(&mut self.rhs_pool, self.symbol_len, data);
                slot.insert(StoredRow {
                    rhs,
                    folded: [0u64; 4],
                    remaining: self.gen_k,
                    verified_zero: false,
                });
                self.row_count += 1;
                self.active_count += 1;
                IngestOutcome::Accepted
            }
        }
    }

    /// Store repair `r` of `gen_id`.
    ///
    /// Returns [`IngestOutcome::Duplicate`] without allocating or mutating if
    /// `(gen_id, r)` is already present (including spent rows whose generation
    /// has not yet retired).
    pub fn push(&mut self, gen_id: u64, r: usize, data: &[u8]) -> IngestOutcome {
        assert_eq!(
            data.len(),
            self.symbol_len,
            "hdpc row length mismatch: expected {}, got {}",
            self.symbol_len,
            data.len(),
        );
        assert!(
            r < self.m,
            "hdpc repair index {r} out of range 0..{}",
            self.m
        );

        // Hot path: already inside the live ring span (guaranteed absent from `overflow`).
        if self.ring_len > 0
            && gen_id >= self.base_gen
            && (gen_id - self.base_gen) < self.ring_len as u64
        {
            let phys = (self.head + (gen_id - self.base_gen) as usize) & (self.cap_gens - 1);
            return self.insert_ring(phys, r, data);
        }

        // Preserve single-home invariant: if `gen_id` already sits in `overflow`, keep all of its repairs there.
        if !self.overflow.is_empty() && self.overflow_has_gen(gen_id) {
            return self.insert_overflow(gen_id, r, data);
        }

        match self.ensure_ring_phys(gen_id) {
            Some(phys) => self.insert_ring(phys, r, data),
            None => self.insert_overflow(gen_id, r, data),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reduce_overflow_rows<'a, 'b>(
        iter: impl Iterator<Item = (&'b (u64, usize), &'b mut StoredRow)>,
        lo: u64,
        hi: u64,
        gen_k: usize,
        stride: usize,
        m: usize,
        symbol_len: usize,
        coeffs: &[Elem<Gf8>],
        known: &impl Fn(u64) -> Option<&'a [u8]>,
        active_count: &mut usize,
        unverified_spent_count: &mut usize,
    ) -> Result<(), IngestError> {
        for (&(gen_id, r), row) in iter {
            let Some(base) = gen_id.checked_mul(stride as u64) else {
                continue;
            };
            if base < lo {
                continue;
            }
            match reduce_stored_row(row, base, r, hi, gen_k, m, symbol_len, coeffs, known) {
                ReduceOutcome::Unchanged => {}
                ReduceOutcome::BecameVerified => {
                    *active_count -= 1;
                }
                ReduceOutcome::BecameUnverified => {
                    *active_count -= 1;
                    *unverified_spent_count += 1;
                    return Err(IngestError::Inconsistent);
                }
                ReduceOutcome::StillUnverified => return Err(IngestError::Inconsistent),
            }
        }
        Ok(())
    }

    /// Fold newly-known sources in `[lo, hi)` into each live row.
    ///
    /// Each source column is folded at most once. Whenever a row's remaining
    /// unknown count reaches zero, its reduced RHS is verified to be all zero
    /// via [`Bits::is_zero`] and cached as `verified_zero` so subsequent
    /// passes skip re-scanning already-verified spent rows; a non-zero
    /// residual remains unverified and returns [`IngestError::Inconsistent`].
    pub fn reduce<'a>(
        &mut self,
        lo: u64,
        hi: u64,
        known: impl Fn(u64) -> Option<&'a [u8]>,
    ) -> Result<(), IngestError> {
        if self.active_count == 0 && self.unverified_spent_count == 0 {
            return Ok(());
        }
        let (gen_k, stride, m, symbol_len) = (self.gen_k, self.stride, self.m, self.symbol_len);
        let coeffs = &self.coeffs;

        // 1. Overflow rows strictly below `base_gen` (if any).
        if self.ring_len > 0 && !self.overflow.is_empty() {
            Self::reduce_overflow_rows(
                self.overflow.range_mut(..(self.base_gen, 0)),
                lo,
                hi,
                gen_k,
                stride,
                m,
                symbol_len,
                coeffs,
                &known,
                &mut self.active_count,
                &mut self.unverified_spent_count,
            )?;
        }

        // 2. Bounded ring rows in ascending `(gen_id, r)` order.
        if self.ring_len > 0 {
            let mask = self.cap_gens - 1;
            for off in 0..self.ring_len {
                let phys = (self.head + off) & mask;
                let meta = &mut self.ring_meta[phys];
                if meta.active == 0 && meta.unverified == 0 {
                    continue;
                }
                let Some(gen_id) = self.base_gen.checked_add(off as u64) else {
                    break;
                };
                let Some(base) = gen_id.checked_mul(stride as u64) else {
                    break;
                };
                if base < lo || (base >= hi && meta.unverified == 0) {
                    continue;
                }
                let slot_base = phys * m;
                for r in 0..m {
                    let Some(row) = self.ring_slots[slot_base + r].as_mut() else {
                        continue;
                    };
                    match reduce_stored_row(row, base, r, hi, gen_k, m, symbol_len, coeffs, &known)
                    {
                        ReduceOutcome::Unchanged => {}
                        ReduceOutcome::BecameVerified => {
                            meta.active -= 1;
                            self.active_count -= 1;
                        }
                        ReduceOutcome::BecameUnverified => {
                            meta.active -= 1;
                            meta.unverified += 1;
                            self.active_count -= 1;
                            self.unverified_spent_count += 1;
                            return Err(IngestError::Inconsistent);
                        }
                        ReduceOutcome::StillUnverified => return Err(IngestError::Inconsistent),
                    }
                }
            }
        }

        // 3. Remaining overflow rows (all of `overflow` if ring is empty, else `>= base_gen + ring_len`).
        if !self.overflow.is_empty() {
            let iter = if self.ring_len == 0 {
                self.overflow.range_mut(..)
            } else if let Some(end_gen) = self.base_gen.checked_add(self.ring_len as u64) {
                self.overflow.range_mut((end_gen, 0)..)
            } else {
                return Ok(());
            };
            Self::reduce_overflow_rows(
                iter,
                lo,
                hi,
                gen_k,
                stride,
                m,
                symbol_len,
                coeffs,
                &known,
                &mut self.active_count,
                &mut self.unverified_spent_count,
            )?;
        }

        Ok(())
    }

    #[inline]
    fn make_row<'a>(&'a self, gen_id: u64, r: usize, base: u64, row: &'a StoredRow) -> HdpcRow<'a> {
        HdpcRow {
            gen_id,
            r,
            base,
            rhs: &row.rhs,
            row,
            coeffs: &self.coeffs,
            gen_k: self.gen_k,
            m: self.m,
        }
    }

    fn iter_entries(&self, active_only: bool) -> impl Iterator<Item = (u64, usize, &StoredRow)> {
        let has_overflow = !self.overflow.is_empty();
        let before = (has_overflow && self.ring_len > 0)
            .then(|| {
                self.overflow
                    .range(..(self.base_gen, 0))
                    .map(|(&(g, r), row)| (g, r, row))
            })
            .into_iter()
            .flatten();

        let m = self.m;
        let base_gen = self.base_gen;
        let head = self.head;
        let mask = self.cap_gens.saturating_sub(1);
        let ring = (0..self.ring_len).flat_map(move |off| {
            let phys = (head + off) & mask;
            let meta = self.ring_meta[phys];
            let has_any = if active_only {
                meta.active > 0
            } else {
                meta.live > 0
            };
            let gen_id = has_any.then(|| base_gen.checked_add(off as u64)).flatten();
            let slot_base = phys * m;
            gen_id.into_iter().flat_map(move |g| {
                (0..m).filter_map(move |r| {
                    let row = self.ring_slots[slot_base + r].as_ref()?;
                    if active_only && row.remaining == 0 {
                        return None;
                    }
                    Some((g, r, row))
                })
            })
        });

        let after_range = if !has_overflow {
            None
        } else if self.ring_len == 0 {
            Some(self.overflow.range(..))
        } else {
            self.base_gen
                .checked_add(self.ring_len as u64)
                .map(|end_gen| self.overflow.range((end_gen, 0)..))
        };
        let after = after_range
            .into_iter()
            .flatten()
            .map(|(&(g, r), row)| (g, r, row));

        before.chain(ring).chain(after)
    }

    /// Iterate non-spent stored rows whose generation `[base, base + gen_k)`
    /// is live and fully materialized inside `[low, high)`.
    pub fn eligible_rows(&self, low: u64, high: u64) -> impl Iterator<Item = HdpcRow<'_>> {
        let stride = self.stride as u64;
        let gen_k = self.gen_k as u64;
        self.iter_entries(true).filter_map(move |(gen_id, r, row)| {
            if row.remaining == 0 {
                return None;
            }
            let base = gen_id.checked_mul(stride)?;
            let end = base.checked_add(gen_k)?;
            if base < low || end > high {
                return None;
            }
            Some(self.make_row(gen_id, r, base, row))
        })
    }

    /// Iterate all stored rows as dense equations, borrowing each reduced RHS.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    pub fn rows(&self) -> impl Iterator<Item = HdpcRow<'_>> {
        let stride = self.stride as u64;
        let last_off = (self.gen_k - 1) as u64;
        self.iter_entries(false)
            .filter_map(move |(gen_id, r, row)| {
                let base = gen_id.checked_mul(stride)?;
                base.checked_add(last_off)?;
                Some(self.make_row(gen_id, r, base, row))
            })
    }

    /// Discard every stored row whose generation starts below `horizon`
    /// (`base < horizon`), recycling each removed RHS buffer into the bounded
    /// pool.
    ///
    /// Generations starting below `horizon` reference retired coordinates and
    /// cannot be completed cleanly inside `[low, high)`.
    pub fn retire_below(&mut self, horizon: u64) {
        if horizon == 0 || self.row_count == 0 {
            return;
        }
        let cutoff_gen = horizon.div_ceil(self.stride as u64);
        let m = self.m;

        while self.ring_len > 0 && self.base_gen < cutoff_gen {
            let phys = self.head;
            let meta = mem::take(&mut self.ring_meta[phys]);
            if meta.live > 0 {
                let slot_base = phys * m;
                for r in 0..m {
                    if let Some(row) = self.ring_slots[slot_base + r].take() {
                        self.row_count -= 1;
                        if row.remaining > 0 {
                            self.active_count -= 1;
                        } else if !row.verified_zero {
                            self.unverified_spent_count -= 1;
                        }
                        Self::recycle_buf(&mut self.rhs_pool, self.pool_cap, row.rhs);
                    }
                }
            }
            self.head = (self.head + 1) & (self.cap_gens - 1);
            self.base_gen += 1;
            self.ring_len -= 1;
        }
        if self.ring_len == 0 {
            self.head = 0;
            self.base_gen = 0;
        }

        while let Some((&(gen_id, _), _)) = self.overflow.first_key_value() {
            if gen_id >= cutoff_gen {
                break;
            }
            let Some((_, row)) = self.overflow.pop_first() else {
                break;
            };
            self.row_count -= 1;
            if row.remaining > 0 {
                self.active_count -= 1;
            } else if !row.verified_zero {
                self.unverified_spent_count -= 1;
            }
            Self::recycle_buf(&mut self.rhs_pool, self.pool_cap, row.rhs);
        }
    }

    /// Clear all stored rows, recycling RHS buffers up to the configured pool
    /// capacity while preserving geometry and Cauchy coefficients.
    pub fn reset(&mut self) {
        if self.ring_len > 0 {
            let mask = self.cap_gens - 1;
            let m = self.m;
            for off in 0..self.ring_len {
                let phys = (self.head + off) & mask;
                let meta = mem::take(&mut self.ring_meta[phys]);
                if meta.live > 0 {
                    let slot_base = phys * m;
                    for r in 0..m {
                        if let Some(row) = self.ring_slots[slot_base + r].take() {
                            Self::recycle_buf(&mut self.rhs_pool, self.pool_cap, row.rhs);
                        }
                    }
                }
            }
        }
        self.head = 0;
        self.base_gen = 0;
        self.ring_len = 0;
        let overflow = mem::take(&mut self.overflow);
        for (_, row) in overflow {
            Self::recycle_buf(&mut self.rhs_pool, self.pool_cap, row.rhs);
        }
        self.row_count = 0;
        self.active_count = 0;
        self.unverified_spent_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn make_source(idx: u64, symbol_len: usize) -> Vec<u8> {
        (0..symbol_len)
            .map(|b| ((idx as usize * 37 + b * 13 + 7) & 0xff) as u8)
            .collect()
    }

    fn encode_repair(sources: &[Vec<u8>], gen_k: usize, r: usize) -> Vec<u8> {
        let symbol_len = sources[0].len();
        let mut rhs = vec![0u8; symbol_len];
        for (local, src) in sources.iter().enumerate() {
            let coeff = Elem::<Gf8>::from_raw((local as u8) ^ ((gen_k + r) as u8)).inv();
            ops::mul_add::<Gf8>(&mut rhs, coeff, src);
        }
        rhs
    }

    #[test]
    fn validates_geometry_and_resolves_pool_capacity() {
        assert_eq!(
            HdpcRowStore::new(4, 4, 2, 0, None).unwrap_err(),
            ConfigError::ZeroSymbolLen
        );
        assert_eq!(
            HdpcRowStore::new(0, 1, 2, 16, None).unwrap_err(),
            ConfigError::InvalidHdpcGeometry { gen_k: 0, m: 2 }
        );
        assert_eq!(
            HdpcRowStore::new(4, 4, 0, 16, None).unwrap_err(),
            ConfigError::InvalidHdpcGeometry { gen_k: 4, m: 0 }
        );
        assert_eq!(
            HdpcRowStore::new(200, 100, 57, 16, None).unwrap_err(),
            ConfigError::InvalidHdpcGeometry { gen_k: 200, m: 57 }
        );
        assert_eq!(
            HdpcRowStore::new(usize::MAX, 1, 1, 16, None).unwrap_err(),
            ConfigError::InvalidHdpcGeometry {
                gen_k: usize::MAX,
                m: 1,
            }
        );
        assert_eq!(
            HdpcRowStore::new(4, 0, 2, 16, None).unwrap_err(),
            ConfigError::GenStrideOutOfRange {
                stride: 0,
                gen_k: 4,
            }
        );
        assert_eq!(
            HdpcRowStore::new(4, 5, 2, 16, None).unwrap_err(),
            ConfigError::GenStrideOutOfRange {
                stride: 5,
                gen_k: 4,
            }
        );

        let small = HdpcRowStore::new(4, 4, 2, 64, None).unwrap();
        assert_eq!(small.pool_capacity(), 256);

        let mid = HdpcRowStore::new(4, 4, 2, 4096, None).unwrap();
        assert_eq!(mid.pool_capacity(), 64);

        let huge = HdpcRowStore::new(4, 4, 2, 500_000, None).unwrap();
        assert_eq!(huge.pool_capacity(), 8);

        let disabled = HdpcRowStore::new(4, 4, 2, 64, Some(0)).unwrap();
        assert_eq!(disabled.pool_capacity(), 0);

        let exact = HdpcRowStore::new(4, 4, 2, 64, Some(12)).unwrap();
        assert_eq!(exact.pool_capacity(), 12);
    }

    #[test]
    fn duplicate_push_ignored_active_and_spent() {
        let gen_k = 4;
        let symbol_len = 16;
        let sources: Vec<Vec<u8>> = (0..gen_k as u64)
            .map(|i| make_source(i, symbol_len))
            .collect();
        let repair = encode_repair(&sources, gen_k, 1);

        let mut store = HdpcRowStore::new(gen_k, gen_k, 2, symbol_len, None).unwrap();
        assert_eq!(store.push(0, 1, &repair), IngestOutcome::Accepted);
        assert_eq!(store.len(), 1);
        assert_eq!(store.active_len(), 1);

        // Duplicate while active is rejected without mutating stored RHS.
        let mut bogus = repair.clone();
        bogus[0] ^= 0xff;
        assert_eq!(store.push(0, 1, &bogus), IngestOutcome::Duplicate);
        assert_eq!(store.len(), 1);

        // Reduce all columns to spend the row cleanly.
        store
            .reduce(0, gen_k as u64, |i| {
                sources.get(i as usize).map(Vec::as_slice)
            })
            .unwrap();
        assert_eq!(store.len(), 1);
        assert_eq!(store.active_len(), 0);
        assert!(store.is_empty());
        assert!(!store.is_empty_store());

        // Duplicate while spent (and unretired) must still return Duplicate.
        assert_eq!(store.push(0, 1, &repair), IngestOutcome::Duplicate);
        assert_eq!(store.len(), 1);
        assert_eq!(store.active_len(), 0);
    }

    #[test]
    fn progressive_reduction_and_inconsistency_detection() {
        let gen_k = 6;
        let symbol_len = 33;
        let sources: Vec<Vec<u8>> = (0..gen_k as u64)
            .map(|i| make_source(i, symbol_len))
            .collect();
        let valid = encode_repair(&sources, gen_k, 0);
        let mut corrupt = valid.clone();
        corrupt[symbol_len - 1] ^= 0x01;

        let mut store = HdpcRowStore::new(gen_k, gen_k, 2, symbol_len, None).unwrap();
        assert_eq!(store.push(0, 0, &valid), IngestOutcome::Accepted);
        assert_eq!(store.push(0, 1, &corrupt), IngestOutcome::Accepted);

        // Partial window [0, 3): neither generation row is fully materialized yet.
        store
            .reduce(0, 3, |i| {
                if i < 2 {
                    Some(&sources[i as usize])
                } else {
                    None
                }
            })
            .unwrap();
        assert_eq!(store.eligible_rows(0, 3).count(), 0);

        // Full generation window [0, 6) with 4 known columns leaves 2 unknowns.
        store
            .reduce(0, 6, |i| {
                if i == 0 || i == 1 || i == 3 || i == 5 {
                    Some(&sources[i as usize])
                } else {
                    None
                }
            })
            .unwrap();
        let eligible: Vec<_> = store.eligible_rows(0, 6).collect();
        assert_eq!(eligible.len(), 2);
        let terms: Vec<u64> = eligible[0].terms().map(|(idx, _)| idx).collect();
        assert_eq!(terms, [2, 4]);

        // Re-running reduce with the same known symbols must not double-fold.
        store
            .reduce(0, 6, |i| {
                if i == 0 || i == 1 || i == 3 || i == 5 {
                    Some(&sources[i as usize])
                } else {
                    None
                }
            })
            .unwrap();
        assert_eq!(store.active_len(), 2);

        // Completing remaining columns detects the corrupted repair immediately.
        let err = store
            .reduce(0, 6, |i| sources.get(i as usize).map(Vec::as_slice))
            .unwrap_err();
        assert_eq!(err, IngestError::Inconsistent);
        assert_eq!(store.active_len(), 0);
        assert!(store.is_empty());

        // Subsequent reduce still catches the inconsistent spent row until reset.
        assert_eq!(
            store
                .reduce(0, 6, |i| sources.get(i as usize).map(Vec::as_slice))
                .unwrap_err(),
            IngestError::Inconsistent
        );

        store.reset();
        assert_eq!(store.len(), 0);
        assert_eq!(store.active_len(), 0);
        assert!(store.is_empty());
        assert!(store.is_empty_store());
    }

    #[test]
    fn base_retirement_and_bounded_buffer_recycling() {
        let gen_k = 8;
        let stride = 4;
        let symbol_len = 24;
        let mut store = HdpcRowStore::new(gen_k, stride, 2, symbol_len, Some(2)).unwrap();

        let dummy = vec![0x5Au8; symbol_len];
        // Gen 0 covers [0, 8), Gen 1 covers [4, 12), Gen 2 covers [8, 16).
        assert_eq!(store.push(0, 0, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.push(1, 0, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.push(1, 1, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.push(2, 0, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.len(), 4);

        // Retiring below 5 must drop Gen 0 (base=0) AND Gen 1 (base=4 < 5, even
        // though base + gen_k = 12 > 5), keeping only Gen 2 (base=8).
        store.retire_below(5);
        assert_eq!(store.len(), 1);
        assert_eq!(store.active_len(), 1);
        let remaining_gens: Vec<u64> = store.rows().map(|row| row.gen_id).collect();
        assert_eq!(remaining_gens, [2]);

        // Pool cap is 2 even though 3 rows were retired.
        assert_eq!(store.rhs_pool.len(), 2);

        // Next pushes draw from the pool without allocating fresh RHS storage.
        let ptr_before = store.rhs_pool[1].as_ptr();
        assert_eq!(store.push(3, 0, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.rhs_pool.len(), 1);
        assert_eq!(
            store.rows().find(|r| r.gen_id == 3).unwrap().rhs.as_ptr(),
            ptr_before
        );

        // Pool capacity Some(0) never retains buffers.
        let mut unpooled = HdpcRowStore::new(gen_k, stride, 2, symbol_len, Some(0)).unwrap();
        assert_eq!(unpooled.push(0, 0, &dummy), IngestOutcome::Accepted);
        unpooled.retire_below(1);
        assert!(unpooled.rhs_pool.is_empty());
        assert!(unpooled.is_empty_store());
    }

    #[test]
    fn supports_max_gf256_generation_width() {
        let gen_k = 255;
        let m = 1;
        let symbol_len = 17;
        let sources: Vec<Vec<u8>> = (0..gen_k as u64)
            .map(|i| make_source(i, symbol_len))
            .collect();
        let repair = encode_repair(&sources, gen_k, 0);

        let mut store = HdpcRowStore::new(gen_k, gen_k, m, symbol_len, None).unwrap();
        assert_eq!(store.push(0, 0, &repair), IngestOutcome::Accepted);

        // Leave one column in each of the four [u64; 4] words unfolded.
        let missing = [0u64, 63, 64, 127, 128, 191, 192, 254];
        store
            .reduce(0, gen_k as u64, |i| {
                if missing.contains(&i) {
                    None
                } else {
                    Some(&sources[i as usize])
                }
            })
            .unwrap();

        let rows: Vec<_> = store.eligible_rows(0, gen_k as u64).collect();
        assert_eq!(rows.len(), 1);
        let unfolded: Vec<u64> = rows[0].terms().map(|(idx, _)| idx).collect();
        assert_eq!(unfolded, missing);

        store
            .reduce(0, gen_k as u64, |i| {
                sources.get(i as usize).map(Vec::as_slice)
            })
            .unwrap();
        assert!(store.is_empty());
    }

    #[test]
    fn verified_zero_cached_and_ring_wrap_out_of_order_and_overflow() {
        let gen_k = 4;
        let stride = 4;
        let m = 2;
        let symbol_len = 16;
        let mut store = HdpcRowStore::new(gen_k, stride, m, symbol_len, Some(8)).unwrap();

        // Build sources for generations 0..30.
        let sources: Vec<Vec<u8>> = (0..120u64).map(|i| make_source(i, symbol_len)).collect();
        let repair_for = |g: u64, r: usize| -> Vec<u8> {
            let base = g as usize * stride;
            encode_repair(&sources[base..base + gen_k], gen_k, r)
        };

        // Push gen 10 first, then out-of-order earlier gen 8 (gap fits inside ring).
        let r10 = repair_for(10, 0);
        let r8 = repair_for(8, 0);
        assert_eq!(store.push(10, 0, &r10), IngestOutcome::Accepted);
        assert_eq!(store.push(8, 0, &r8), IngestOutcome::Accepted);
        assert_eq!(store.base_gen, 8);
        assert_eq!(store.ring_len, 3);
        let gens: Vec<u64> = store.rows().map(|r| r.gen_id).collect();
        assert_eq!(gens, [8, 10]);

        // Reduce gen 8 to spent and confirm verified_zero is cached and skipped.
        store
            .reduce(0, 36, |i| sources.get(i as usize).map(Vec::as_slice))
            .unwrap();
        let g8_phys = store.head;
        let g8_row = store.ring_slots[g8_phys * m].as_ref().unwrap();
        assert_eq!(g8_row.remaining, 0);
        assert!(g8_row.verified_zero);
        assert_eq!(store.ring_meta[g8_phys].active, 0);
        assert_eq!(store.ring_meta[g8_phys].unverified, 0);
        assert_eq!(store.unverified_spent_count, 0);

        // Grow ring past initial capacity (8 -> 16) with gen 20.
        let r20 = repair_for(20, 0);
        assert_eq!(store.push(20, 0, &r20), IngestOutcome::Accepted);
        assert!(store.cap_gens >= 16);

        // Wrap around by retiring through gen 19 and pushing gen 25.
        store.retire_below(20 * stride as u64);
        assert_eq!(store.base_gen, 20);
        assert_eq!(store.ring_len, 1);
        let r25 = repair_for(25, 0);
        assert_eq!(store.push(25, 0, &r25), IngestOutcome::Accepted);

        // Sparse outlier far ahead goes to overflow and keeps single-home invariant.
        let far = 10_000u64;
        let dummy = vec![0x11u8; symbol_len];
        assert_eq!(store.push(far, 0, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.push(far, 0, &dummy), IngestOutcome::Duplicate);
        assert!(!store.overflow.is_empty());

        // Retire ring down to empty while `far` stays in overflow, then push `far` repair 1.
        store.retire_below(26 * stride as u64);
        assert_eq!(store.ring_len, 0);
        assert_eq!(store.push(far, 1, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.len(), 2);

        // Push a new ring generation below `far` and an overflow generation strictly below `base_gen`.
        let r500 = vec![0x22u8; symbol_len];
        assert_eq!(store.push(500, 0, &r500), IngestOutcome::Accepted);
        assert_eq!(store.push(1, 0, &dummy), IngestOutcome::Accepted);
        let ordered: Vec<(u64, usize)> = store.rows().map(|r| (r.gen_id, r.r)).collect();
        assert_eq!(ordered, [(1, 0), (500, 0), (far, 0), (far, 1)]);

        // Reduce overflow gen `1` with valid sources vs corrupted `far` row.
        let r1_valid = repair_for(1, 0);
        store.reset();
        assert!(store.is_empty_store());
        assert_eq!(store.push(500, 0, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.push(1, 0, &r1_valid), IngestOutcome::Accepted);
        assert_eq!(store.len(), 2);
        store
            .reduce(0, 8, |i| sources.get(i as usize).map(Vec::as_slice))
            .unwrap();
        assert_eq!(store.active_len(), 1);
        store.retire_below(501 * stride as u64);
        assert!(store.is_empty_store());

        // Corrupt overflow row reports Inconsistent immediately and stays unverified until retired.
        let mut r1_bad = r1_valid.clone();
        r1_bad[0] ^= 0x80;
        assert_eq!(store.push(500, 0, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.push(1, 0, &r1_bad), IngestOutcome::Accepted);
        assert_eq!(
            store
                .reduce(0, 8, |i| sources.get(i as usize).map(Vec::as_slice))
                .unwrap_err(),
            IngestError::Inconsistent
        );
        assert_eq!(store.unverified_spent_count, 1);
        // Repeated reduce keeps rejecting the unverified overflow row.
        assert_eq!(
            store
                .reduce(0, 8, |i| sources.get(i as usize).map(Vec::as_slice))
                .unwrap_err(),
            IngestError::Inconsistent
        );
        // Reduce with `lo > base` skips gen 1 cleanly.
        store.reduce(8, 12, |_| None).unwrap();
        store.retire_below(8);
        assert_eq!(store.unverified_spent_count, 0);
        assert_eq!(store.active_len(), 1);

        // Verified overflow row (when ring is empty) and `BecameVerified` transition.
        store.reset();
        assert_eq!(store.push(500, 0, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.push(1, 0, &r1_valid), IngestOutcome::Accepted);
        store
            .reduce(0, 8, |i| sources.get(i as usize).map(Vec::as_slice))
            .unwrap();
        assert_eq!(store.active_len(), 1);
        // Re-reduce hits `verified_zero` early return in overflow.
        store.reduce(0, 8, |_| None).unwrap();
        // Reduce ring-empty with overflow only (and `u64::MAX` overflow).
        store.retire_below(501 * stride as u64);
        assert!(store.is_empty_store());
        assert_eq!(store.push(u64::MAX, 0, &dummy), IngestOutcome::Accepted);
        store.reduce(0, 8, |_| None).unwrap();
        assert_eq!(store.active_len(), 1);
        store.reset();

        // Backward growth beyond `cap_gens` (and beyond `max_ring_gens`).
        assert_eq!(store.push(20, 0, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.push(10, 0, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.base_gen, 10);
        assert!(store.cap_gens >= 16);
        assert_eq!(store.push(0, 0, &dummy), IngestOutcome::Accepted);
        assert_eq!(store.base_gen, 0);
    }
}
