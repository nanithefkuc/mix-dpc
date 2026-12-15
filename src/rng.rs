//! Deterministic PRNG and repair-symbol neighbor selection.
//!
//! Encoder and decoder must regenerate *identical* neighbor sets for a given
//! repair symbol. Both derive the set from the repair's index alone, via
//! SplitMix64 — fast, allocation-free, and reproducible across peers.

use core::num::NonZeroU32;
use fgraph::generate::SplitMix64 as InnerRng;
#[cfg(test)]
use fgraph::generate::{distinct_offsets as fgraph_distinct_offsets, seed_for};

/// Domain-separation constant mixed into a repair index before seeding, so the
/// neighbor stream is distinct from any other use of SplitMix64 on raw indices.
pub(crate) const NEIGHBOR_DOMAIN: u64 = 0xA5A5_5A5A_C3C3_3C3C;

/// SplitMix64 — a fast, high-quality PRNG with trivial state. Suitable for
/// low-entropy seeds (consecutive repair indices) because its increment/mix
/// decorrelates nearby seeds.
#[derive(Clone, Debug)]
pub struct SplitMix64(InnerRng);

impl SplitMix64 {
    /// Seed the generator. Any seed is valid, including zero.
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self(InnerRng::new(seed))
    }

    /// Next 64-bit output.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    /// Uniform integer in `[0, bound)`. `bound` must be > 0.
    ///
    /// Lemire's multiply-shift with rejection of the biased low band.
    #[inline]
    pub fn below(&mut self, bound: u32) -> u32 {
        let bound = NonZeroU32::new(bound).expect("below: bound must be positive");
        self.0.below(bound)
    }
}

/// Seed for the neighbor stream of the repair symbol at `repair_index`.
#[cfg(test)]
#[inline]
pub(crate) fn neighbor_seed(repair_index: u64) -> u64 {
    seed_for(repair_index, NEIGHBOR_DOMAIN)
}

/// Fill `out` with `out.len()` **distinct** offsets in `[0, span)`, chosen
/// deterministically from `seed`. Requires `span >= out.len()`.
///
/// Uses Floyd's algorithm for sampling k distinct values from n: exactly k RNG
/// draws, distinctness enforced by an O(k) linear scan over the (small) output.
/// No allocation.
#[cfg(test)]
pub(crate) fn distinct_offsets(seed: u64, span: u32, out: &mut [u32]) {
    let k = out.len();
    debug_assert!(
        u64::try_from(k).unwrap_or(u64::MAX) <= u64::from(span),
        "distinct_offsets: span {span} < k {k}"
    );
    if k == 0 {
        return;
    }
    let mut rng = InnerRng::new(seed);
    let _ = fgraph_distinct_offsets(&mut rng, span, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn offsets_are_distinct_and_in_range() {
        let mut out = [0u32; 5];
        for idx in 0..1000u64 {
            distinct_offsets(neighbor_seed(idx), 32, &mut out);
            for (i, &v) in out.iter().enumerate() {
                assert!(v < 32, "offset out of range: {v}");
                for &w in &out[..i] {
                    assert_ne!(v, w, "duplicate offset at repair {idx}");
                }
            }
        }
    }

    #[test]
    fn offsets_are_deterministic() {
        let mut a = [0u32; 4];
        let mut b = [0u32; 4];
        distinct_offsets(neighbor_seed(42), 64, &mut a);
        distinct_offsets(neighbor_seed(42), 64, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn span_equal_to_k_selects_all() {
        let mut out = [0u32; 8];
        distinct_offsets(neighbor_seed(7), 8, &mut out);
        out.sort_unstable();
        assert_eq!(out, [0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn below_is_in_range() {
        let mut rng = SplitMix64::new(123);
        for bound in [1u32, 2, 3, 7, 255, 256, 1000] {
            for _ in 0..1000 {
                assert!(rng.below(bound) < bound);
            }
        }
    }

    #[test]
    fn zero_k_and_variable_k_offsets_work() {
        let mut empty: Vec<u32> = Vec::new();
        distinct_offsets(neighbor_seed(0), 0, &mut empty);
        distinct_offsets(neighbor_seed(0), 16, &mut empty);
        assert!(empty.is_empty());

        for k in [1usize, 3, 16] {
            let mut out = vec![0u32; k];
            distinct_offsets(neighbor_seed(99), 16, &mut out);
            assert_eq!(out.len(), k);
            for (i, &v) in out.iter().enumerate() {
                assert!(v < 16);
                assert!(!out[..i].contains(&v));
            }
        }
    }
}
