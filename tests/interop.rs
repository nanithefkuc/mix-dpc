//! Wire-format regression guard for the `fgf` dependency.
//!
//! Mix-DPC's encoder output is a wire format: both peers must agree on GF(256)
//! arithmetic and on the Cauchy coefficient block. A dependency change that
//! stays *self*-consistent — new kernels, a different table layout, a changed
//! index convention — would keep every other test in this suite green while
//! silently changing the bytes on the wire.
//!
//! This checks the primitives against an independent implementation and pins
//! fingerprints of real encoder output. The fingerprints must not move.

use fgf::binary::{AES, Polynomial};
use fgf::{Elem, FiniteField, ops};
use mix_dpc::codec::{Config, Encoder};
use mix_dpc::rng::SplitMix64;

type Gf8 = FiniteField<2, 8, Polynomial<AES>>;

/// GF(256) multiply from first principles: Russian-peasant reduction by the
/// Rijndael polynomial 0x11B. Independent of anything `fgf` does.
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

fn fnv(bytes: &[u8], h: &mut u64) {
    for &b in bytes {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

#[test]
fn gf256_is_the_rijndael_field() {
    for a in 0..=255u8 {
        let ea = Elem::<Gf8>::from_raw(a);
        for b in 0..=255u8 {
            let eb = Elem::<Gf8>::from_raw(b);
            assert_eq!(
                ea.mul(eb).to_raw(),
                ref_mul(a, b),
                "mul({a},{b}) disagrees with the 0x11B field"
            );
        }
    }
    for a in 1..=255u8 {
        let ea = Elem::<Gf8>::from_raw(a);
        assert_eq!(
            ea.mul(ea.inv()).to_raw(),
            1,
            "inv({a}) is not a field inverse"
        );
    }
    assert_eq!(
        Elem::<Gf8>::from_raw(0).inv().to_raw(),
        0,
        "inv(0) must stay 0"
    );

    // Verify `fgf::ops::mul_add` matches scalar Rijndael 0x11B across a ragged
    // SIMD + tail buffer length.
    let src: Vec<u8> = (0..77u8).map(|i| i.wrapping_mul(29) ^ 0x5a).collect();
    let base: Vec<u8> = (0..77u8).map(|i| i.wrapping_mul(19) ^ 0xa3).collect();
    for c in [0u8, 1, 2, 0x53, 0xca, 0xff] {
        let mut dst = base.clone();
        ops::mul_add::<Gf8>(&mut dst, Elem::<Gf8>::from_raw(c), &src);
        for (i, ((&d, &b), &s)) in dst.iter().zip(&base).zip(&src).enumerate() {
            assert_eq!(d, b ^ ref_mul(c, s), "ops::mul_add byte {i} with c={c}");
        }
    }
}

/// The HDPC layer's coefficient convention is `1/(x+y)` with `X = {0..gen_k}`,
/// `Y = {gen_k..gen_k+m}`. Both peers derive it independently, so it is wire.
#[test]
fn cauchy_block_is_one_over_x_plus_y() {
    let mut hash = FNV_OFFSET;
    for gen_k in [16usize, 32, 64] {
        for m in [4usize, 16] {
            for local in 0..gen_k {
                for r in 0..m {
                    let sum = local as u8 ^ (gen_k + r) as u8;
                    let c = Elem::<Gf8>::from_raw(sum).inv().to_raw();
                    assert_eq!(
                        ref_mul(c, sum),
                        1,
                        "Cauchy coefficient is not 1/(x+y) at gen_k={gen_k} local={local} r={r}"
                    );
                    fnv(&[c], &mut hash);
                }
            }
        }
    }
    assert_eq!(
        hash, 0x40f6_339a_fe3c_8115,
        "Cauchy coefficient block moved"
    );
}

/// Fingerprint the actual repair bytes the reference cellular geometry emits.
/// Any change to the field, the coefficient block, the neighbor selection, or
/// the symbol kernels moves these.
#[test]
fn encoder_wire_output_is_stable() {
    // Frozen with these fingerprints — do not retune.
    let cfg = Config {
        symbol_len: 256,
        window: 64,
        dc: 3,
        gen_k: 32,
        stride: 32,
        m: 16,
        gen_retain: 8,
    };
    let mut enc = Encoder::new(cfg).unwrap();
    let mut rng = SplitMix64::new(0xDEAD_BEEF);
    let mut out = vec![0u8; cfg.symbol_len];
    let mut ldpc_hash = FNV_OFFSET;
    let mut hdpc_hash = FNV_OFFSET;

    for _ in 0..256u64 {
        let s: Vec<u8> = (0..cfg.symbol_len)
            .map(|_| (rng.next_u64() & 0xff) as u8)
            .collect();
        let idx = enc.push_source(&s);
        if idx.is_multiple_of(4) {
            let h = enc.emit_ldpc_repair(&mut out);
            fnv(&out, &mut ldpc_hash);
            fnv(&h.window_base.to_le_bytes(), &mut ldpc_hash);
            fnv(&h.repair_index.to_le_bytes(), &mut ldpc_hash);
            fnv(&h.window_span.to_le_bytes(), &mut ldpc_hash);
        }
        for g in enc.take_completed_generations() {
            for j in 0..cfg.m {
                if let Some(r) = enc.hdpc_repair(g, j) {
                    fnv(r, &mut hdpc_hash);
                }
            }
        }
    }

    assert_eq!(ldpc_hash, 0x4959_091a_1f7e_72fb, "LDPC repair bytes moved");
    assert_eq!(hdpc_hash, 0xd9bd_08b1_be86_9b23, "HDPC repair bytes moved");
}
