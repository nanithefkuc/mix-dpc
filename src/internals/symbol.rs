//! Fixed-length symbol buffers and finite-field primitives.
//!
//! The LDPC layer operates over GF(2): a repair is the XOR of its source
//! symbols, so recovery is XOR-only peeling. The HDPC layer operates
//! over GF(256): a dense repair is a Cauchy-weighted sum of source symbols, and
//! the residual solver applies GF(256) row operations. GF(256) addition is
//! still XOR ([`xor_into`]); [`scale_xor_into`] and [`scale_inplace`] provide
//! scalar multiplication.
//!
//! The kernels are [`fgf::ops`]'s safe, runtime-dispatched implementations
//! (AVX-512 / GFNI / AVX2 / SSSE3 / NEON / Wasm SIMD, scalar fallback).
//! Backend selection is cached process-wide by `fgf`; this crate does not carry
//! a second `unsafe` SIMD implementation.

use fgf::binary::{AES, Polynomial};
use fgf::{Elem, FiniteField, ops};

/// GF(2^8) under the Rijndael / AES reduction polynomial `0x11B`.
pub type Gf8 = FiniteField<2, 8, Polynomial<AES>>;

/// XOR `src` into `dst` in place: `dst ^= src`.
///
/// `dst` and `src` must have equal length.
#[inline]
pub fn xor_into(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len(), "xor_into: length mismatch");
    ops::add_assign::<Gf8>(dst, src);
}

/// `dst ^= c * src` over GF(256) (scaled add-into). Equal lengths.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
pub fn scale_xor_into(dst: &mut [u8], src: &[u8], c: u8) {
    debug_assert_eq!(dst.len(), src.len(), "scale_xor_into: length mismatch");
    ops::mul_add::<Gf8>(dst, Elem::<Gf8>::from_raw(c), src);
}

/// Fan one source into contiguous GF(256) rows:
/// `rows[r] ^= coeffs[r] * src`.
#[inline]
pub fn scale_xor_rows(rows: &mut [u8], row_len: usize, coeffs: &[Elem<Gf8>], src: &[u8]) {
    ops::mul_add_scatter::<Gf8>(rows, row_len, coeffs, src);
}

/// `buf = c * buf` over GF(256) (scale in place).
///
/// The dispatched kernel handles the in-place operation without aliasing a
/// separate source buffer.
#[cfg_attr(not(feature = "internals"), allow(dead_code))]
#[inline]
pub fn scale_inplace(buf: &mut [u8], c: u8) {
    ops::mul_assign::<Gf8>(buf, Elem::<Gf8>::from_raw(c));
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    /// GF(256) multiply from first principles (Rijndael, 0x11B), independent of
    /// both `fgf` and the kernels under test.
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
