//! Unit tests for the bounded sparse LDPC peeling decoder.

use super::LdpcDecoder;
use crate::MAX_DC;
use crate::codec::ReceiverLimits;
use crate::error::{ConfigError, IngestError, IngestOutcome};
use crate::packet::RepairHeader;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroUsize;
use fgf::FiniteField;
use fgf::binary::{AES, Polynomial};
use fgf::ops::bits::xor_assign;
use fgraph::degree::Constant;
use fgraph::generate::{NeighborBuf, NeighborGen, SplitMix64, WindowedUniform};
use fgraph::peel::VariableSet;
use fgraph::residual::ResidualScratch;
use fgraph::{CheckId, VarId};
use gfm::hybrid::Hybrid;

const NEIGHBOR_DOMAIN: u64 = 0xA5A5_5A5A_C3C3_3C3C;

type Gf8 = FiniteField<2, 8, Polynomial<AES>>;
type Stream = (Vec<Vec<u8>>, Vec<(RepairHeader, Vec<u8>)>);

fn default_limits() -> ReceiverLimits {
    ReceiverLimits {
        max_live_vars: 256,
        max_repair_span: 512,
        max_pending_checks: 512,
        pool_capacity: None,
    }
}

fn fill(rng: &mut SplitMix64, buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = (rng.next_u64() & 0xff) as u8;
    }
}

fn make_repair(
    repair_index: u64,
    window_base: u64,
    window_span: u32,
    dc: usize,
    sources: &[Vec<u8>],
    symbol_len: usize,
) -> (RepairHeader, Vec<u8>) {
    let mut out = vec![0u8; symbol_len];
    if window_span > 0 {
        let eff = u32::try_from(dc).unwrap().min(window_span);
        let degree = Constant::new(eff).unwrap();
        let generator =
            WindowedUniform::new(window_base, window_span, degree, NEIGHBOR_DOMAIN).unwrap();
        let mut buf = NeighborBuf::with_capacity(eff as usize);
        generator
            .neighbors(CheckId::new(repair_index), &mut buf)
            .unwrap();
        for &var in buf.support() {
            let idx = usize::try_from(var.get()).unwrap();
            xor_assign(&mut out, &sources[idx]);
        }
    }
    (
        RepairHeader {
            repair_index,
            window_base,
            window_span,
        },
        out,
    )
}

fn encode_stream(n: usize, sym: usize, w: usize, dc: usize, rps: usize) -> Stream {
    let mut rng = SplitMix64::new(0xDEAD_BEEF);
    let mut sources = Vec::with_capacity(n);
    let mut repairs = Vec::with_capacity(n * rps);
    let mut next_repair = 0u64;
    for i in 0..n {
        let mut s = vec![0u8; sym];
        fill(&mut rng, &mut s);
        sources.push(s);
        let end = i + 1;
        let base = end.saturating_sub(w);
        let span = u32::try_from(end - base).unwrap();
        for _ in 0..rps {
            let pair = make_repair(next_repair, base as u64, span, dc, &sources, sym);
            next_repair += 1;
            repairs.push(pair);
        }
    }
    (sources, repairs)
}

fn assert_full_recovery(dec: &LdpcDecoder, sources: &[Vec<u8>]) {
    for (i, s) in sources.iter().enumerate() {
        assert!(dec.is_known(i as u64), "index {i} not recovered");
        assert_eq!(dec.get(i as u64).unwrap(), &s[..], "index {i} wrong value");
    }
}

#[test]
fn systematic_no_loss_and_owned_recycling() {
    let (sym, w, dc, n) = (64, 32, 3, 80);
    let (sources, _repairs) = encode_stream(n, sym, w, dc, 1);
    let mut dec = LdpcDecoder::new(sym, w, dc, default_limits()).unwrap();

    for (i, s) in sources.iter().enumerate() {
        assert_eq!(
            dec.push_source(i as u64, s),
            Ok(IngestOutcome::Accepted),
            "source {i} should be accepted"
        );
    }
    assert_eq!(dec.known_count(), n);
    assert!(!dec.has_unresolved());
    assert_eq!(dec.unresolved_count(), 0);
    assert_full_recovery(&dec, &sources);

    // Duplicate source is a no-op and recycles owned buffers.
    assert_eq!(
        dec.push_source(0, &sources[0]),
        Ok(IngestOutcome::Duplicate)
    );
    assert_eq!(
        dec.push_source_owned(1, sources[1].clone()),
        Ok(IngestOutcome::Duplicate)
    );
    assert!(dec.take_recycled().is_some());
    assert_eq!(dec.known_count(), n);
}

#[test]
fn peeling_recovers_sparse_losses() {
    let (sym, w, dc, n) = (64, 32, 3, 96);
    let (sources, repairs) = encode_stream(n, sym, w, dc, 3);
    let mut dec = LdpcDecoder::new(sym, w, dc, default_limits()).unwrap();

    let lost = |i: usize| i == 20 || i == 60;
    for (i, s) in sources.iter().enumerate() {
        if !lost(i) {
            assert!(matches!(
                dec.push_source(i as u64, s),
                Ok(IngestOutcome::Accepted | IngestOutcome::Duplicate)
            ));
        }
    }
    for (h, r) in &repairs {
        assert_eq!(dec.push_repair(*h, r), Ok(IngestOutcome::Accepted));
    }
    assert_full_recovery(&dec, &sources);
    let mut recovered = Vec::new();
    dec.drain_recovered_into(&mut recovered);
    recovered.sort_unstable();
    assert_eq!(recovered, vec![20, 60]);
}

#[test]
fn peeling_recovers_with_reordered_delivery_including_r2_before_r1() {
    let (sym, w, dc, n) = (64, 32, 3, 96);
    let (sources, repairs) = encode_stream(n, sym, w, dc, 3);

    // Reverse repair delivery so higher wire indices arrive before lower ones.
    let mut dec = LdpcDecoder::new(sym, w, dc, default_limits()).unwrap();
    let lost = |i: usize| i == 15 || i == 60;
    for (h, r) in repairs.iter().rev() {
        assert_eq!(dec.push_repair(*h, r), Ok(IngestOutcome::Accepted));
    }
    for (i, s) in sources.iter().enumerate() {
        if !lost(i) {
            assert!(matches!(
                dec.push_source(i as u64, s),
                Ok(IngestOutcome::Accepted | IngestOutcome::Duplicate)
            ));
        }
    }
    assert_full_recovery(&dec, &sources);

    // Tight max_repair_span: r2 arriving before r1 must NOT set an irreversible
    // wire floor that rejects r1 when r1 is within span.
    let tight = ReceiverLimits {
        max_live_vars: 16,
        max_repair_span: 2,
        max_pending_checks: 4,
        pool_capacity: None,
    };
    let mut small = LdpcDecoder::new(16, 8, 2, tight).unwrap();
    let mut rng = SplitMix64::new(0x1122_3344);
    let mut syms = vec![vec![0u8; 16]; 4];
    for s in &mut syms {
        fill(&mut rng, s);
    }
    let (h1, r1) = make_repair(1, 0, 4, 2, &syms, 16);
    let (h2, r2) = make_repair(2, 0, 4, 2, &syms, 16);

    assert_eq!(small.push_repair(h2, &r2), Ok(IngestOutcome::Accepted));
    assert_eq!(small.push_repair(h1, &r1), Ok(IngestOutcome::Accepted));
    assert_eq!(small.pending_repairs(), 2);

    // Out-of-span wire IDs on both sides are rejected cleanly.
    let (h0, r0) = make_repair(0, 0, 4, 2, &syms, 16);
    let (h3, r3) = make_repair(3, 0, 4, 2, &syms, 16);
    assert_eq!(
        small.push_repair(h0, &r0),
        Err(IngestError::LiveSpanExceeded {
            index: 0,
            required: 3,
            limit: 2,
        })
    );
    assert_eq!(
        small.push_repair(h3, &r3),
        Err(IngestError::LiveSpanExceeded {
            index: 3,
            required: 3,
            limit: 2,
        })
    );
}

#[test]
fn peeling_cascades_across_repairs() {
    let (sym, w, dc, n) = (32, 16, 3, 64);
    let (sources, repairs) = encode_stream(n, sym, w, dc, 3);
    let mut dec = LdpcDecoder::new(sym, w, dc, default_limits()).unwrap();

    let lost = |i: usize| i == 20 || i == 21 || i == 40;
    for (i, s) in sources.iter().enumerate() {
        if !lost(i) {
            assert!(matches!(
                dec.push_source(i as u64, s),
                Ok(IngestOutcome::Accepted | IngestOutcome::Duplicate)
            ));
        }
    }
    for (h, r) in &repairs {
        assert_eq!(dec.push_repair(*h, r), Ok(IngestOutcome::Accepted));
    }
    assert_full_recovery(&dec, &sources);
}

#[test]
fn all_known_fast_path_accepts_valid_and_rejects_corrupted_without_peeler_check() {
    let sym = 32;
    let mut rng = SplitMix64::new(0xCAFE_BABE);
    let mut sources = vec![vec![0u8; sym]; 6];
    for s in &mut sources {
        fill(&mut rng, s);
    }
    let mut dec = LdpcDecoder::new(sym, 6, 3, default_limits()).unwrap();
    for (i, s) in sources.iter().enumerate() {
        assert_eq!(dec.push_source(i as u64, s), Ok(IngestOutcome::Accepted));
    }

    let (header, valid_payload) = make_repair(7, 0, 6, 3, &sources, sym);
    let mut bad_payload = valid_payload.clone();
    bad_payload[0] ^= 0x01;

    // Corrupted all-known repair must fail without touching peeler or wire_records.
    assert_eq!(
        dec.push_repair(header, &bad_payload),
        Err(IngestError::Inconsistent)
    );
    assert_eq!(dec.pending_repairs(), 0);
    assert!(!dec.has_unresolved());

    // Because wire_records was not mutated on rejection, the valid repair is
    // still accepted on the fast path, and subsequent duplicates are detected.
    assert_eq!(
        dec.push_repair(header, &valid_payload),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(dec.pending_repairs(), 0);
    assert_eq!(
        dec.push_repair(header, &valid_payload),
        Ok(IngestOutcome::Duplicate)
    );
}

#[test]
fn zero_span_repair_valid_corrupted_and_duplicate() {
    let sym = 16;
    let mut dec = LdpcDecoder::new(sym, 8, 3, default_limits()).unwrap();
    let header = RepairHeader {
        repair_index: 5,
        window_base: 0,
        window_span: 0,
    };
    let zeros = vec![0u8; sym];
    let mut nonzero = vec![0u8; sym];
    nonzero[sym - 1] = 0x80;

    assert_eq!(
        dec.push_repair(header, &nonzero),
        Err(IngestError::Inconsistent)
    );
    assert_eq!(dec.pending_repairs(), 0);

    assert_eq!(dec.push_repair(header, &zeros), Ok(IngestOutcome::Accepted));
    assert_eq!(dec.pending_repairs(), 0);
    assert_eq!(
        dec.push_repair(header, &zeros),
        Ok(IngestOutcome::Duplicate)
    );

    // Base below retirement horizon returns Retired even for zero-span repairs.
    dec.retire_below(2).unwrap();
    let stale_zero = RepairHeader {
        repair_index: 6,
        window_base: 1,
        window_span: 0,
    };
    assert_eq!(
        dec.push_repair(stale_zero, &nonzero),
        Ok(IngestOutcome::Retired)
    );
}

#[test]
fn retired_checks_base_retirement_and_horizon_regression() {
    let sym = 16;
    let mut rng = SplitMix64::new(0x5566_7788);
    let mut sources = vec![vec![0u8; sym]; 8];
    for s in &mut sources {
        fill(&mut rng, s);
    }
    let mut dec = LdpcDecoder::new(sym, 8, 2, default_limits()).unwrap();

    // Choose a repair whose window_base is 0 and window_span is 6, so even if
    // its sampled neighbors are > 0, window_base < horizon must retire it.
    let (h0, r0) = make_repair(0, 0, 6, 2, &sources, sym);
    assert_eq!(dec.push_repair(h0, &r0), Ok(IngestOutcome::Accepted));
    assert_eq!(dec.pending_repairs(), 1);
    assert!(dec.has_unresolved());

    dec.retire_below(1).unwrap();
    assert_eq!(dec.pending_repairs(), 0);
    assert!(!dec.has_unresolved());
    assert_eq!(dec.unresolved_count(), 0);

    // Regressing horizon fails cleanly without altering floor.
    assert_eq!(
        dec.retire_below(0),
        Err(IngestError::HorizonRegressed {
            horizon: 0,
            floor: 1,
        })
    );

    // Retired repair returns Ok(Retired) BEFORE sampling neighbors or span checks.
    let stale_far_repair = RepairHeader {
        repair_index: 99_999,
        window_base: 0,
        window_span: 6,
    };
    assert_eq!(
        dec.push_repair(stale_far_repair, &r0),
        Ok(IngestOutcome::Retired)
    );

    // Retired source (borrowed and owned) returns Ok(Retired) and recycles owned.
    assert_eq!(dec.push_source(0, &sources[0]), Ok(IngestOutcome::Retired));
    assert_eq!(
        dec.push_source_owned(0, sources[0].clone()),
        Ok(IngestOutcome::Retired)
    );
    assert!(dec.take_recycled().is_some());
    assert!(!dec.is_known(0));
    assert_eq!(dec.get(0), None);
}

#[test]
fn tombstones_span_bounds_physical_checks_until_front_retires() {
    let sym = 16;
    let limits = ReceiverLimits {
        max_live_vars: 64,
        max_repair_span: 64,
        max_pending_checks: 3,
        pool_capacity: None,
    };
    let mut dec = LdpcDecoder::new(sym, 8, 2, limits).unwrap();
    let mut rng = SplitMix64::new(0xABCD_EF01);
    let mut sources = vec![vec![0u8; sym]; 16];
    for s in &mut sources {
        fill(&mut rng, s);
    }

    // Front check local_id=0 covers a later window [8, 12), while local_id=1,2
    // cover an earlier window [0, 4).
    let (h_front, r_front) = make_repair(10, 8, 4, 2, &sources, sym);
    let (h_mid, r_mid) = make_repair(11, 0, 4, 2, &sources, sym);
    let (h_back, r_back) = make_repair(12, 0, 4, 2, &sources, sym);

    assert_eq!(
        dec.push_repair(h_front, &r_front),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(dec.push_repair(h_mid, &r_mid), Ok(IngestOutcome::Accepted));
    assert_eq!(
        dec.push_repair(h_back, &r_back),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(dec.pending_repairs(), 3);

    // Retiring horizon=4 retires local_id=1,2 as tombstones behind local_id=0.
    dec.retire_below(4).unwrap();
    assert_eq!(dec.pending_repairs(), 1);

    // Even though live_check_count == 1 < 3, physical local_id span is
    // [0..=3] = 4 > max_pending_checks (3), so r_next must be rejected!
    let (h_next, r_next) = make_repair(13, 10, 4, 2, &sources, sym);
    assert_eq!(
        dec.push_repair(h_next, &r_next),
        Err(IngestError::LiveSpanExceeded {
            index: 13,
            required: 4,
            limit: 3,
        })
    );
    assert_eq!(dec.pending_repairs(), 1);

    // Once front local_id=0 retires, all contiguous tombstones pop from front
    // and physical local-ID span collapses, admitting h_next cleanly.
    dec.retire_below(9).unwrap();
    assert_eq!(dec.pending_repairs(), 0);
    assert_eq!(
        dec.push_repair(h_next, &r_next),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(dec.pending_repairs(), 1);
}

#[test]
fn preflight_and_config_rejections_leave_state_unmodified() {
    let limits = default_limits();
    assert_eq!(
        LdpcDecoder::new(0, 8, 3, limits).unwrap_err(),
        ConfigError::ZeroSymbolLen
    );
    assert_eq!(
        LdpcDecoder::new(16, 0, 3, limits).unwrap_err(),
        ConfigError::ZeroWindowWidth
    );
    assert_eq!(
        LdpcDecoder::new(16, 8, 0, limits).unwrap_err(),
        ConfigError::CheckDegreeOutOfRange { dc: 0, max: MAX_DC }
    );
    assert_eq!(
        LdpcDecoder::new(16, 8, MAX_DC + 1, limits).unwrap_err(),
        ConfigError::CheckDegreeOutOfRange {
            dc: MAX_DC + 1,
            max: MAX_DC,
        }
    );
    assert_eq!(
        LdpcDecoder::new(
            16,
            8,
            3,
            ReceiverLimits {
                max_live_vars: 0,
                ..limits
            }
        )
        .unwrap_err(),
        ConfigError::ZeroLiveLimit {
            field: "max_live_vars",
        }
    );

    // Unaligned logical max_live_vars = 5 must still reject span 6 even though
    // Peeler's Ring uses aligned capacity >= 64.
    let small_limits = ReceiverLimits {
        max_live_vars: 5,
        max_repair_span: 8,
        max_pending_checks: 8,
        pool_capacity: Some(0),
    };
    let mut dec = LdpcDecoder::new(8, 4, 2, small_limits).unwrap();
    let sym = [0x42u8; 8];
    assert_eq!(dec.push_source(0, &sym), Ok(IngestOutcome::Accepted));
    assert_eq!(
        dec.push_source(5, &sym),
        Err(IngestError::LiveSpanExceeded {
            index: 5,
            required: 6,
            limit: 5,
        })
    );
    assert_eq!(dec.known_count(), 1);

    // Invalid repair headers and overflow bounds.
    assert_eq!(
        dec.push_repair(
            RepairHeader {
                repair_index: 0,
                window_base: 0,
                window_span: 5,
            },
            &sym
        ),
        Err(IngestError::InvalidHeader)
    );
    assert_eq!(
        dec.push_repair(
            RepairHeader {
                repair_index: 0,
                window_base: u64::MAX - 1,
                window_span: 3,
            },
            &sym
        ),
        Err(IngestError::InvalidHeader)
    );
    assert_eq!(
        dec.push_repair(
            RepairHeader {
                repair_index: 0,
                window_base: u64::MAX - 64,
                window_span: 2,
            },
            &sym
        ),
        Err(IngestError::IndexNotRepresentable {
            index: u64::MAX - 63,
        })
    );
    assert_eq!(
        dec.push_source(u64::MAX - 63, &sym),
        Err(IngestError::IndexNotRepresentable {
            index: u64::MAX - 63,
        })
    );
    assert_eq!(
        dec.push_repair(
            RepairHeader {
                repair_index: 0,
                window_base: 3,
                window_span: 3,
            },
            &sym
        ),
        Err(IngestError::LiveSpanExceeded {
            index: 5,
            required: 6,
            limit: 5,
        })
    );
    assert_eq!(dec.pending_repairs(), 0);
}

#[test]
#[should_panic(expected = "push_source: symbol length mismatch")]
fn push_source_panics_on_length_mismatch() {
    let mut dec = LdpcDecoder::new(8, 4, 2, default_limits()).unwrap();
    let _ = dec.push_source(0, &[0u8; 7]);
}

#[test]
#[should_panic(expected = "push_repair: symbol length mismatch")]
fn push_repair_panics_on_length_mismatch() {
    let mut dec = LdpcDecoder::new(8, 4, 2, default_limits()).unwrap();
    let _ = dec.push_repair(
        RepairHeader {
            repair_index: 0,
            window_base: 0,
            window_span: 0,
        },
        &[0u8; 7],
    );
}

#[test]
fn reset_clears_state_and_recovers_after_inconsistent_cascade() {
    let sym = 16;
    let mut rng = SplitMix64::new(0x9988_7766);
    let mut sources = vec![vec![0u8; sym]; 4];
    for s in &mut sources {
        fill(&mut rng, s);
    }
    let mut dec = LdpcDecoder::new(sym, 4, 2, default_limits()).unwrap();

    let (h0, r0) = make_repair(0, 0, 2, 2, &sources, sym);
    let (h1, mut r1_bad) = make_repair(1, 0, 2, 2, &sources, sym);
    r1_bad[0] ^= 0xFF;

    assert_eq!(dec.push_repair(h0, &r0), Ok(IngestOutcome::Accepted));
    assert_eq!(dec.push_repair(h1, &r1_bad), Ok(IngestOutcome::Accepted));
    dec.retire_below(0).unwrap();

    // Knowing source 0 cascades h0 -> source 1 and triggers inconsistency on h1.
    assert_eq!(
        dec.push_source(0, &sources[0]),
        Err(IngestError::Inconsistent)
    );

    dec.reset();
    assert_eq!(dec.known_count(), 0);
    assert_eq!(dec.pending_repairs(), 0);
    assert_eq!(dec.unresolved_count(), 0);
    assert!(!dec.has_unresolved());

    // After reset, horizon 0 and previously used IDs are reusable cleanly.
    dec.retire_below(0).unwrap();
    let (h1_ok, r1_ok) = make_repair(1, 0, 2, 2, &sources, sym);
    assert_eq!(dec.push_repair(h0, &r0), Ok(IngestOutcome::Accepted));
    assert_eq!(dec.push_repair(h1_ok, &r1_ok), Ok(IngestOutcome::Accepted));
    assert_eq!(dec.push_source(0, &sources[0]), Ok(IngestOutcome::Accepted));
    assert_eq!(dec.get(1), Some(&sources[1][..]));
}

#[test]
fn residual_bridge_and_learn_determined_resolve_stopping_set() {
    let sym = 16;
    let mut rng = SplitMix64::new(0x1357_2468);
    let mut sources = vec![vec![0u8; sym]; 2];
    for s in &mut sources {
        fill(&mut rng, s);
    }

    let mut dec = LdpcDecoder::new(sym, 4, 2, default_limits()).unwrap();
    let (h0, r0) = make_repair(0, 0, 2, 2, &sources, sym);
    assert_eq!(dec.push_repair(h0, &r0), Ok(IngestOutcome::Accepted));
    assert!(dec.has_unresolved());
    assert_eq!(dec.unresolved_count(), 1);

    let mut unknowns = VariableSet::new(NonZeroUsize::new(64).unwrap());
    unknowns.insert(VarId::new(0)).unwrap();
    unknowns.insert(VarId::new(1)).unwrap();

    let mut scratch = ResidualScratch::new();
    let view = dec.residual_into(&mut scratch, &unknowns).unwrap();
    assert_eq!(view.column_count(), 2);
    assert_eq!(view.row_count(), 1);

    let mut hybrid = Hybrid::<Gf8>::new(view.column_count(), view.symbol_len());
    hybrid.extend_equations(&view);
    let o1 = view.ordinal(VarId::new(1)).unwrap();
    hybrid.push_binary_row(&[o1], &sources[1]);
    let sol = hybrid.solve().unwrap();

    assert_eq!(dec.learn_determined(&scratch, &sol).unwrap(), 2);
    assert!(!dec.has_unresolved());
    assert_eq!(dec.unresolved_count(), 0);
    assert_full_recovery(&dec, &sources);
}
