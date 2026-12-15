//! HDPC encoder: dense MDS Cauchy parity over GF(256).

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use fgf::Elem;

use crate::error::ConfigError;
use crate::internals::symbol::{Gf8, scale_xor_rows};

/// Maps source indices onto generations. Generation `g` covers
/// `[g*stride, g*stride + gen_k)`; `stride < gen_k` overlaps generations.
#[derive(Clone, Copy, Debug)]
pub struct GenLayout {
    pub gen_k: usize,
    pub stride: usize,
}

impl GenLayout {
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[inline]
    pub fn base(&self, gen_id: u64) -> u64 {
        gen_id * self.stride as u64
    }

    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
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
    Elem::<Gf8>::from_raw((local as u8) ^ (gen_k + r) as u8)
        .inv()
        .to_raw()
}

/// The full `gen_k x m` Cauchy coefficient block, row-major by `local`.
///
/// Held as `Elem<Gf8>` so a source's whole coefficient row can be handed to
/// `fgf`'s scatter kernel without per-symbol conversion.
pub(crate) fn coeff_block(gen_k: usize, m: usize) -> Vec<Elem<Gf8>> {
    let mut t = Vec::with_capacity(gen_k * m);
    for local in 0..gen_k {
        for r in 0..m {
            t.push(Elem::<Gf8>::from_raw(hdpc_coeff(gen_k, local, r)));
        }
    }
    t
}

pub(crate) fn check_hdpc(gen_k: usize, stride: usize, m: usize) -> Result<(), ConfigError> {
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
    coeffs: Vec<Elem<Gf8>>,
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
        check_hdpc(gen_k, stride, m)?;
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
    fn block(&self, s: usize) -> Range<usize> {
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
            scale_xor_rows(&mut repairs[base..base + m * sl], sl, crow, data);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

    fn fnv(bytes: &[u8], h: &mut u64) {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    #[test]
    fn cauchy_coefficients_match_frozen_hash() {
        let mut hash = FNV_OFFSET;
        for gen_k in [16usize, 32, 64] {
            for m in [4usize, 16] {
                for local in 0..gen_k {
                    for r in 0..m {
                        fnv(&[hdpc_coeff(gen_k, local, r)], &mut hash);
                    }
                }
            }
        }
        assert_eq!(hash, 0x40f6_339a_fe3c_8115);
    }

    #[test]
    fn hdpc_encoder_wire_bytes_match_frozen_hash() {
        let (gen_k, stride, m, symbol_len, retain) = (32, 32, 16, 256, 8);
        let mut enc = HdpcEncoder::new(gen_k, stride, m, symbol_len, retain).unwrap();
        let mut rng = SplitMix64::new(0xDEAD_BEEF);
        let mut hdpc_hash = FNV_OFFSET;
        let mut completed = Vec::new();
        let mut sym = vec![0u8; symbol_len];

        for idx in 0..256u64 {
            for b in sym.iter_mut() {
                *b = (rng.next_u64() & 0xff) as u8;
            }
            enc.push_source(idx, &sym);
            completed.clear();
            enc.drain_completed_into(&mut completed);
            for &g in &completed {
                for r in 0..m {
                    if let Some(bytes) = enc.repair(g, r) {
                        fnv(bytes, &mut hdpc_hash);
                    }
                }
            }
        }

        assert_eq!(hdpc_hash, 0xd9bd_08b1_be86_9b23);
    }
}
