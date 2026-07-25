//! Wire-format regression guard for the `scrs` dependency.
//!
//! Mix-DPC's encoder output is a wire format: both peers must agree on GF(256)
//! arithmetic and on the Cauchy coefficient block. A dependency change that
//! stays *self*-consistent — new kernels, a different table layout, a changed
//! index convention — would keep every other test in this suite green while
//! silently changing the bytes on the wire.
//!
//! So this checks the primitives against an independent implementation and
//! pins fingerprints of real encoder output. The fingerprints were taken on
//! `scrs` rev `96353e7` (pre-`public-api`, scalar kernels) and must not move.

use mix_dpc::codec::{Config, Encoder};
use mix_dpc::rng::SplitMix64;
use scrs::cauchy::cauchy_coeff;
use scrs::gf256::GfElem;

/// GF(256) multiply from first principles: Russian-peasant reduction by the
/// Rijndael polynomial 0x11B. Independent of anything `scrs` does.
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
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

#[test]
fn gf256_is_the_rijndael_field() {
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            assert_eq!(
                GfElem(a).mul(GfElem(b)).to_byte(),
                ref_mul(a, b),
                "mul({a},{b}) disagrees with the 0x11B field"
            );
        }
    }
    for a in 1..=255u8 {
        assert_eq!(
            GfElem(a).mul(GfElem(a).inv()).to_byte(),
            1,
            "inv({a}) is not a field inverse"
        );
    }
    assert_eq!(GfElem(0).inv().to_byte(), 0, "inv(0) must stay 0");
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
                    let c = cauchy_coeff(GfElem(local as u8), GfElem((gen_k + r) as u8)).to_byte();
                    let sum = local as u8 ^ (gen_k + r) as u8;
                    assert_eq!(
                        c,
                        GfElem(sum).inv().to_byte(),
                        "cauchy_coeff is not 1/(x+y) at gen_k={gen_k} local={local} r={r}"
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
