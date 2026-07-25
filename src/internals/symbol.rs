//! Fixed-length symbol buffers and finite-field primitives.
//!
//! The LDPC layer operates over GF(2): a repair is the XOR of its source
//! symbols, so recovery is XOR-only peeling. The HDPC layer operates
//! over GF(256): a dense repair is a Cauchy-weighted sum of source symbols, and
//! the residual solver applies GF(256) row operations. GF(256) addition is
//! still XOR ([`xor_into`]); [`scale_xor_into`] and [`scale_inplace`] provide
//! scalar multiplication.
//!
//! The kernels are [`scrs::simd`]'s: one process-wide backend detection
//! (GFNI / AVX2 / SSSE3 / NEON, scalar fallback) shared with SCRS rather than a
//! second `unsafe` SIMD implementation in this crate. Callers on a hot loop
//! resolve the backend once with [`plan`] and use the `*_with_plan` entry
//! points.

use scrs::gf256::GfElem;
use scrs::simd::{
    KernelPlan, kernel_plan, scale_table, xor_bytes_with_plan, xor_scaled_bytes_coeff_with_plan,
};

/// The process-wide SIMD backend, resolved once.
///
/// Hoist this out of a loop and pass it to the `*_with_plan` kernels to skip a
/// plan load per term.
#[inline]
pub fn plan() -> KernelPlan {
    kernel_plan()
}

/// XOR `src` into `dst` in place: `dst ^= src`.
///
/// `dst` and `src` must have equal length.
#[inline]
pub fn xor_into(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len(), "xor_into: length mismatch");
    xor_bytes_with_plan(kernel_plan(), dst, src);
}

/// [`xor_into`] with an already-resolved backend.
#[inline]
pub fn xor_into_with_plan(plan: KernelPlan, dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len(), "xor_into: length mismatch");
    xor_bytes_with_plan(plan, dst, src);
}

/// `dst ^= c * src` over GF(256) (scaled add-into). Equal lengths.
/// Unused inside the crate: the hot paths hoist the backend and call
/// [`scale_xor_into_with_plan`] directly.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
pub fn scale_xor_into(dst: &mut [u8], src: &[u8], c: u8) {
    scale_xor_into_with_plan(kernel_plan(), dst, src, c);
}

/// [`scale_xor_into`] with an already-resolved backend.
#[inline]
pub fn scale_xor_into_with_plan(plan: KernelPlan, dst: &mut [u8], src: &[u8], c: u8) {
    debug_assert_eq!(dst.len(), src.len(), "scale_xor_into: length mismatch");
    xor_scaled_bytes_coeff_with_plan(plan, dst, GfElem(c), src);
}

/// `buf = c * buf` over GF(256) (scale in place).
///
/// In-place scaling has no SIMD kernel (the AXPY kernels would alias `dst` and
/// `src`), and it is off the hot path — one call per solver pivot. It uses the
/// same shared nibble tables the kernels do, so no separate product table is
/// carried for it.
#[inline]
pub fn scale_inplace(buf: &mut [u8], c: u8) {
    if c == 1 {
        return;
    }
    if c == 0 {
        buf.fill(0);
        return;
    }
    let t = scale_table(GfElem(c));
    for b in buf.iter_mut() {
        *b = t.lo[(*b & 0x0f) as usize] ^ t.hi[(*b >> 4) as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GF(256) multiply from first principles (Rijndael, 0x11B), independent of
    /// both `scrs` and the kernels under test.
    fn ref_mul(mut a: u8, mut b: u8) -> u8 {
        let mut p = 0u8;
        for _ in 0..8 {
            if b & 1 != 0 {
                p ^= a;
            }
            let hi = a & 0x80;
            a <<= 1;
            if hi != 0 {
                a ^= 0x1b;
            }
            b >>= 1;
        }
        p
    }

    #[test]
    fn xor_is_self_inverse() {
        let src = [
            0x00u8, 0xff, 0x0f, 0xf0, 0xaa, 0x55, 0x12, 0x34, 0x56, 0x78, 0x9a,
        ];
        let mut dst = [0xa5u8; 11];
        let original = dst;
        xor_into(&mut dst, &src);
        assert_ne!(dst, original);
        xor_into(&mut dst, &src);
        assert_eq!(dst, original);
    }

    /// The kernels are a wire-format dependency: every scaled add must equal the
    /// textbook GF(256) product, for every coefficient, across the SIMD body and
    /// its scalar tail.
    #[test]
    fn scaled_kernels_match_textbook_gf256() {
        // 77 bytes: an AVX2 body (32 B lanes) plus a ragged tail.
        let src: Vec<u8> = (0..77u8).map(|i| i.wrapping_mul(31) ^ 0x3c).collect();
        let base: Vec<u8> = (0..77u8).map(|i| i.wrapping_mul(17) ^ 0xa1).collect();
        for c in 0..=255u8 {
            let mut dst = base.clone();
            scale_xor_into(&mut dst, &src, c);
            for i in 0..src.len() {
                assert_eq!(
                    dst[i],
                    base[i] ^ ref_mul(c, src[i]),
                    "scale_xor_into byte {i} with c={c}"
                );
            }

            let mut inplace = base.clone();
            scale_inplace(&mut inplace, c);
            for i in 0..base.len() {
                assert_eq!(
                    inplace[i],
                    ref_mul(c, base[i]),
                    "scale_inplace byte {i} with c={c}"
                );
            }
        }
    }

    #[test]
    fn scale_by_zero_and_one_are_identities() {
        let src: Vec<u8> = (0..40u8).collect();
        let mut dst = vec![0x11u8; 40];
        scale_xor_into(&mut dst, &src, 0);
        assert!(dst.iter().all(|&b| b == 0x11), "c=0 must not touch dst");
        scale_xor_into(&mut dst, &src, 1);
        for i in 0..40 {
            assert_eq!(dst[i], 0x11 ^ src[i], "c=1 must be a plain XOR");
        }
    }
}
