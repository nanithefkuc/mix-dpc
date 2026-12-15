//! HDPC behaviour: unified residual solve, exact deficiency, mixed recovery.

use mix_dpc::HdpcHeader;
use mix_dpc::RepairHeader;
use mix_dpc::codec::{Config, Decoder, Encoder};
use mix_dpc::rng::SplitMix64;

fn fill(rng: &mut SplitMix64, buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = (rng.next_u64() & 0xff) as u8;
    }
}

type Encoded = (
    Vec<Vec<u8>>,                 // sources
    Vec<(RepairHeader, Vec<u8>)>, // ldpc repairs
    Vec<(u64, usize, Vec<u8>)>,   // hdpc repairs: (gen_id, repair_local, bytes)
);

/// Encode `n` sources, emitting `rps` LDPC repairs per source and all `m` HDPC
/// repairs for each generation as it completes.
fn encode_mix(cfg: Config, n: usize, rps: usize) -> Encoded {
    let mut enc = Encoder::new(cfg).unwrap();
    let mut rng = SplitMix64::new(0x00C0_FFEE_1234);
    let mut sources = Vec::with_capacity(n);
    let mut ldpc = Vec::new();
    let mut hdpc = Vec::new();

    for _ in 0..n {
        let mut s = vec![0u8; cfg.symbol_len];
        fill(&mut rng, &mut s);
        enc.push_source(&s);
        sources.push(s);

        for _ in 0..rps {
            let mut r = vec![0u8; cfg.symbol_len];
            let h = enc.emit_ldpc_repair(&mut r);
            ldpc.push((h, r));
        }
        for g in enc.take_completed_generations() {
            for j in 0..cfg.m {
                if let Some(r) = enc.hdpc_repair(g, j) {
                    hdpc.push((g, j, r.to_vec()));
                }
            }
        }
    }
    (sources, ldpc, hdpc)
}

fn unknown_count(dec: &Decoder, n: usize) -> usize {
    (0..n as u64).filter(|&i| !dec.is_known(i)).count()
}

fn assert_full(dec: &Decoder, sources: &[Vec<u8>]) {
    for (i, s) in sources.iter().enumerate() {
        assert!(dec.is_known(i as u64), "index {i} not recovered");
        assert_eq!(dec.get(i as u64).unwrap(), &s[..], "index {i} wrong value");
    }
}

const CFG: Config = Config {
    symbol_len: 64,
    window: 16,
    dc: 3,
    gen_k: 32,
    stride: 32,
    m: 5,
    gen_retain: 4,
};

// 8 losses spread across the single generation [0,32); dc=3/W=16 means these
// cluster into stopping sets peeling cannot fully resolve.
fn is_lost(i: usize) -> bool {
    matches!(i, 2 | 6 | 10 | 14 | 18 | 22 | 26 | 30)
}

#[test]
fn combined_recovers_what_neither_layer_can_alone() {
    let n = 32;
    let (sources, ldpc, hdpc) = encode_mix(CFG, n, 2);

    // (a) LDPC alone: peeling stalls on the clustered losses.
    let mut ldpc_only = Decoder::new(CFG).unwrap();
    for (i, s) in sources.iter().enumerate() {
        if !is_lost(i) {
            ldpc_only.ingest_source(i as u64, s);
        }
    }
    for (h, r) in &ldpc {
        ldpc_only.ingest_ldpc_repair(*h, r);
    }
    assert!(
        unknown_count(&ldpc_only, n) > 0,
        "LDPC alone should not fully recover a clustered stopping set"
    );

    // (b) HDPC alone: m=5 repairs < 8 losses. A generation is all-or-nothing —
    //     rank 29 < k=32 never finalizes, so it recovers *nothing*; deficiency
    //     only signals how many more symbols are needed (3).
    let mut hdpc_only = Decoder::new(CFG).unwrap();
    for (i, s) in sources.iter().enumerate() {
        if !is_lost(i) {
            hdpc_only.ingest_source(i as u64, s);
        }
    }
    for (g, j, r) in &hdpc {
        hdpc_only.ingest_hdpc_repair(
            HdpcHeader {
                gen_id: *g,
                repair_local: *j as u16,
            },
            r,
        );
    }
    assert_eq!(
        hdpc_only.residual_deficiency(),
        3,
        "with 5 repairs and 8 losses, HDPC alone is 3 short"
    );
    assert_eq!(
        unknown_count(&hdpc_only, n),
        8,
        "an incomplete generation recovers nothing"
    );

    // (c) Combined: peeling recovers several losses, feeding HDPC to full rank,
    //     which finalizes the rest. Full recovery.
    let mut both = Decoder::new(CFG).unwrap();
    for (i, s) in sources.iter().enumerate() {
        if !is_lost(i) {
            both.ingest_source(i as u64, s);
        }
    }
    for (h, r) in &ldpc {
        both.ingest_ldpc_repair(*h, r);
    }
    for (g, j, r) in &hdpc {
        both.ingest_hdpc_repair(
            HdpcHeader {
                gen_id: *g,
                repair_local: *j as u16,
            },
            r,
        );
    }
    assert_full(&both, &sources);
    assert_eq!(both.residual_deficiency(), 0);
}

#[test]
fn deficiency_signal_tracks_shortfall_exactly() {
    // No LDPC repairs: the generation's rank is purely (received data + HDPC
    // repairs), so deficiency == losses - repairs_received, exactly.
    let n = 32;
    let cfg = Config { m: 8, ..CFG };
    let (sources, _ldpc, hdpc) = encode_mix(cfg, n, 0);

    let lost: Vec<usize> = vec![3, 8, 11, 17, 22, 26, 29]; // 7 losses, tail received
    let mut dec = Decoder::new(cfg).unwrap();
    for (i, s) in sources.iter().enumerate() {
        if !lost.contains(&i) {
            dec.ingest_source(i as u64, s);
        }
    }
    // Before any repair: exactly `lost` symbols short.
    assert_eq!(dec.residual_deficiency(), lost.len());

    // Feed HDPC repairs one at a time; deficiency drops by exactly one each.
    for (fed, (g, j, r)) in hdpc.iter().enumerate() {
        dec.ingest_hdpc_repair(
            HdpcHeader {
                gen_id: *g,
                repair_local: *j as u16,
            },
            r,
        );
        let expected = lost.len().saturating_sub(fed + 1);
        assert_eq!(
            dec.residual_deficiency(),
            expected,
            "deficiency after {} repairs",
            fed + 1
        );
    }
    // 8 repairs >= 7 losses: fully recovered by HDPC alone (MDS: any k of n).
    assert_full(&dec, &sources);
}

#[test]
fn systematic_clean_path_is_free() {
    let n = 32;
    let (sources, _ldpc, _hdpc) = encode_mix(CFG, n, 1);
    let mut dec = Decoder::new(CFG).unwrap();
    for (i, s) in sources.iter().enumerate() {
        dec.ingest_source(i as u64, s);
    }
    assert_full(&dec, &sources);
    assert_eq!(dec.residual_deficiency(), 0);
}

#[test]
fn reference_cellular_geometry_recovers_a_burst() {
    // The geometry the README recommends must resolve a burst that stalls
    // peeling.
    let cfg = Config {
        symbol_len: 1024,
        window: 64,
        dc: 3,
        gen_k: 32,
        stride: 32,
        m: 16,
        gen_retain: 8,
    };
    let n = 64; // two generations
    let (sources, ldpc, hdpc) = encode_mix(cfg, n, 1);
    let mut dec = Decoder::new(cfg).unwrap();

    // A 6-symbol burst inside generation 1.
    let burst = |i: usize| (40..46).contains(&i);
    for (i, s) in sources.iter().enumerate() {
        if !burst(i) {
            dec.ingest_source(i as u64, s);
        }
    }
    for (h, r) in &ldpc {
        dec.ingest_ldpc_repair(*h, r);
    }
    for (g, j, r) in &hdpc {
        dec.ingest_hdpc_repair(
            HdpcHeader {
                gen_id: *g,
                repair_local: *j as u16,
            },
            r,
        );
    }
    assert_full(&dec, &sources);
}

/// The headline property of the unified solve: with the *same* losses and the
/// *same* number of HDPC repairs, the unified solve folds LDPC rows into the
/// residual system, so a gap that HDPC-alone cannot close is closed once LDPC
/// rows contribute rank.
#[test]
fn ldpc_rows_cut_the_hdpc_needed_in_the_mixed_solve() {
    let n = 32; // single generation
    let burst = [10u64, 11, 12, 13]; // 4 losses
    let hdpc_used = 2; // fewer HDPC repairs than losses

    // Case A: HDPC only (no LDPC repairs). 2 repairs < 4 losses -> stuck.
    let (sources_a, _l, hdpc_a) = encode_mix(CFG, n, 0);
    let mut a = Decoder::new(CFG).unwrap();
    for (i, s) in sources_a.iter().enumerate() {
        if !burst.contains(&(i as u64)) {
            a.ingest_source(i as u64, s);
        }
    }
    for (g, j, r) in hdpc_a.iter().filter(|(g, _, _)| *g == 0).take(hdpc_used) {
        a.ingest_hdpc_repair(
            HdpcHeader {
                gen_id: *g,
                repair_local: *j as u16,
            },
            r,
        );
    }
    assert_eq!(a.residual_deficiency(), burst.len() - hdpc_used); // 2 short
    for &i in &burst {
        assert!(!a.is_known(i), "HDPC alone must not recover the burst");
    }

    // Case B: same 2 HDPC repairs, but now LDPC repairs are present too. Their
    // rows contribute the missing rank in the mixed solve -> full recovery.
    let (sources_b, ldpc_b, hdpc_b) = encode_mix(CFG, n, 2);
    let mut b = Decoder::new(CFG).unwrap();
    for (i, s) in sources_b.iter().enumerate() {
        if !burst.contains(&(i as u64)) {
            b.ingest_source(i as u64, s);
        }
    }
    for (h, r) in &ldpc_b {
        b.ingest_ldpc_repair(*h, r);
    }
    for (g, j, r) in hdpc_b.iter().filter(|(g, _, _)| *g == 0).take(hdpc_used) {
        b.ingest_hdpc_repair(
            HdpcHeader {
                gen_id: *g,
                repair_local: *j as u16,
            },
            r,
        );
    }
    assert_eq!(
        b.residual_deficiency(),
        0,
        "LDPC + HDPC together must decode"
    );
    assert_full(&b, &sources_b);
}

// ---------------------------------------------------------------------------
// Encoder generation ring (bounded sender state)
// ---------------------------------------------------------------------------

/// Deterministic source symbol for absolute `index`, independent of encoder.
fn source_at(index: u64, symbol_len: usize) -> Vec<u8> {
    let mut rng = SplitMix64::new(0xDEAD_0000 ^ index);
    let mut s = vec![0u8; symbol_len];
    fill(&mut rng, &mut s);
    s
}

/// The encoder keeps exactly `gen_retain` generations addressable: older ones
/// are evicted, newer ones stay intact. Without a bound the sender's HDPC state
/// grows without limit for the lifetime of the stream.
#[test]
fn encoder_retains_exactly_gen_retain_generations() {
    let cfg = Config {
        gen_retain: 3,
        ..CFG
    };
    let gens = 10u64;
    let mut enc = Encoder::new(cfg).unwrap();
    let mut completed = Vec::new();
    for i in 0..gens * cfg.stride as u64 {
        enc.push_source(&source_at(i, cfg.symbol_len));
        completed.extend(enc.take_completed_generations());
    }
    assert_eq!(completed, (0..gens).collect::<Vec<_>>());

    // The last `gen_retain` generations are still addressable...
    for g in (gens - cfg.gen_retain as u64)..gens {
        assert!(
            enc.hdpc_repair(g, 0).is_some(),
            "generation {g} should still be retained"
        );
    }
    // ...and everything older has been evicted.
    for g in 0..(gens - cfg.gen_retain as u64) {
        assert!(
            enc.hdpc_repair(g, 0).is_none(),
            "generation {g} should have been evicted"
        );
    }
}

/// Eviction must not corrupt the generation that takes over the slot: a
/// long-running encoder's repairs for generation `g` must byte-match those of a
/// fresh encoder fed only `g`'s sources. A ring that failed to clear a reused
/// slot would leave the previous occupant's parity XORed in.
#[test]
fn reused_ring_slots_do_not_leak_the_previous_generation() {
    let cfg = Config {
        gen_retain: 2,
        ..CFG
    };
    let target = 7u64; // several full trips around a 2-slot ring
    let stride = cfg.stride as u64;

    let mut long = Encoder::new(cfg).unwrap();
    for i in 0..(target + 1) * stride {
        long.push_source(&source_at(i, cfg.symbol_len));
        long.take_completed_generations();
    }

    // Fresh encoder fed the *same* symbols, but only generation `target`'s.
    let mut fresh = Encoder::new(cfg).unwrap();
    for local in 0..cfg.gen_k as u64 {
        fresh.push_source(&source_at(target * stride + local, cfg.symbol_len));
    }
    assert_eq!(fresh.take_completed_generations(), vec![0]);

    for r in 0..cfg.m {
        assert_eq!(
            long.hdpc_repair(target, r).unwrap(),
            fresh.hdpc_repair(0, r).unwrap(),
            "repair {r} of generation {target} differs after slot reuse"
        );
    }
}

/// With overlapping generations the ring must hold every concurrently
/// accumulating generation; `gen_retain` at the minimum must still decode.
#[test]
fn overlapping_generations_survive_a_minimum_sized_ring() {
    let cfg = Config {
        gen_k: 32,
        stride: 16, // two generations accumulate at once
        gen_retain: 2,
        ..CFG
    };
    let n = 64;
    let (sources, ldpc, hdpc) = encode_mix(cfg, n, 1);
    let mut dec = Decoder::new(cfg).unwrap();

    let burst = |i: usize| (20..24).contains(&i);
    for (i, s) in sources.iter().enumerate() {
        if !burst(i) {
            dec.ingest_source(i as u64, s);
        }
    }
    for (h, r) in &ldpc {
        dec.ingest_ldpc_repair(*h, r);
    }
    for (g, j, r) in &hdpc {
        dec.ingest_hdpc_repair(
            HdpcHeader {
                gen_id: *g,
                repair_local: *j as u16,
            },
            r,
        );
    }
    assert_full(&dec, &sources);
}

/// A ring too small for the overlap would silently drop an accumulating
/// generation, so the geometry is rejected at construction instead.
#[test]
fn undersized_gen_retain_is_rejected() {
    let cfg = Config {
        gen_k: 32,
        stride: 8, // needs 4 concurrent slots
        gen_retain: 3,
        ..CFG
    };
    let err = match Encoder::new(cfg) {
        Err(e) => e,
        Ok(_) => panic!("undersized gen_retain must be rejected"),
    };
    assert_eq!(
        err,
        mix_dpc::error::ConfigError::GenRetainTooSmall { retain: 3, min: 4 }
    );
}

/// M1: the dense solve is skipped unless the residual system changed in a way
/// that can determine something new. That gate must be *exact* — a gated
/// decoder must match one that re-solves after every single ingest, at every
/// step, in both the recovered symbols and the deficiency signal.
///
/// The stream interleaves sources, LDPC and HDPC repairs, drops a bursty and a
/// scattered set, delivers some of the drops late (exercising the
/// column-disappears trigger), and retires as it goes.
#[test]
fn gated_resolve_matches_always_solving() {
    let cfg = Config {
        m: 4,
        gen_retain: 6,
        ..CFG
    };
    let n = 160;
    let (sources, ldpc, hdpc) = encode_mix(cfg, n, 1);

    let mut gated = Decoder::new(cfg).unwrap();
    let mut eager = Decoder::new(cfg).unwrap();

    // Drop a burst inside generation 1 plus a scattered tail; redeliver two of
    // them much later, after their columns have gone undetermined.
    let lost = |i: usize| matches!(i, 34..=38 | 71 | 90 | 91 | 123);
    let late: Vec<usize> = vec![90, 123];

    let mut ldpc_next = 0usize;
    let mut hdpc_next = 0usize;
    let mut checked_gap = false;

    // Recovery must match step for step. The signal is *not* read here: reading
    // it can force a recompute in the gated decoder, which would mask exactly
    // the lag this is looking for. Signals are compared at checkpoints below.
    let step = |gated: &Decoder, eager: &mut Decoder, tag: String| {
        eager.resolve_now();
        for i in 0..n as u64 {
            assert_eq!(gated.get(i), eager.get(i), "index {i} diverged after {tag}");
        }
    };

    for (i, s) in sources.iter().enumerate() {
        if !lost(i) {
            gated.ingest_source(i as u64, s);
            eager.ingest_source(i as u64, s);
            step(&gated, &mut eager, format!("source {i}"));
        }
        // Repairs trail the sources they cover, one LDPC per source.
        if ldpc_next < ldpc.len() {
            let (h, r) = &ldpc[ldpc_next];
            ldpc_next += 1;
            gated.ingest_ldpc_repair(*h, r);
            eager.ingest_ldpc_repair(*h, r);
            step(&gated, &mut eager, format!("ldpc repair {ldpc_next}"));
        }
        while hdpc_next < hdpc.len() && hdpc[hdpc_next].0 * cfg.stride as u64 <= i as u64 {
            let (g, j, r) = &hdpc[hdpc_next];
            hdpc_next += 1;
            gated.ingest_hdpc_repair(
                HdpcHeader {
                    gen_id: *g,
                    repair_local: *j as u16,
                },
                r,
            );
            eager.ingest_hdpc_repair(
                HdpcHeader {
                    gen_id: *g,
                    repair_local: *j as u16,
                },
                r,
            );
            step(&gated, &mut eager, format!("hdpc repair {g}/{j}"));
        }
        // A stall with a live deficiency is what the gate is about: make sure
        // the run actually produces one. Reading the signal is itself a
        // recompute trigger, so only do it at checkpoints.
        if i.is_multiple_of(16) {
            let (d_gated, d_eager) = (gated.residual_deficiency(), eager.residual_deficiency());
            assert_eq!(d_gated, d_eager, "deficiency diverged at source {i}");
            assert_eq!(
                gated.unresolved_indices(),
                eager.unresolved_indices(),
                "undetermined set diverged at source {i}"
            );
            if d_gated > 0 {
                checked_gap = true;
            }
        }
        if i == 130 {
            for &l in &late {
                gated.ingest_source(l as u64, &sources[l]);
                eager.ingest_source(l as u64, &sources[l]);
                step(&gated, &mut eager, format!("late source {l}"));
            }
            gated.retire_below(64);
            eager.retire_below(64);
            step(&gated, &mut eager, "retire_below(64)".to_string());
        }
    }

    assert!(
        checked_gap,
        "the stream never stalled; the gate was never exercised"
    );
}

#[test]
fn overlapping_generations_solve_cross_boundary_stopping_set() {
    use mix_dpc::IngestOutcome;

    let cfg = Config {
        symbol_len: 32,
        window: 16,
        dc: 3,
        gen_k: 16,
        stride: 8,
        m: 2,
        gen_retain: 3,
    };
    let n = 24; // gen 0 = [0, 16), gen 1 = [8, 24)
    let (sources, _ldpc, hdpc) = encode_mix(cfg, n, 0);

    // Gen 0 loses {4, 5, 8} (3 unknowns > m=2 -> stuck at deficiency 1 alone).
    // Gen 1 loses {8, 16} (shared 8 plus 16 -> together 4 unknowns, 4 HDPC rows).
    let lost = [4usize, 5, 8, 16];
    let mut dec = Decoder::new(cfg).unwrap();
    for (i, s) in sources.iter().enumerate() {
        if !lost.contains(&i) {
            assert_eq!(
                dec.try_ingest_source(i as u64, s),
                Ok(IngestOutcome::Accepted)
            );
        }
    }

    // Feed only gen 0 repairs: 2 repairs < 3 losses in gen 0 -> nothing recovered.
    for (g, j, r) in hdpc.iter().filter(|(g, _, _)| *g == 0) {
        let h = HdpcHeader {
            gen_id: *g,
            repair_local: *j as u16,
        };
        assert_eq!(
            dec.try_ingest_hdpc_repair(h, r),
            Ok(IngestOutcome::Accepted)
        );
    }
    assert_eq!(dec.try_residual_deficiency(), Ok(2));
    for &i in &lost {
        assert!(!dec.is_known(i as u64));
    }

    // Adding gen 1 repairs closes {8, 16}, unlocking {4, 5} in gen 0 as well.
    for (g, j, r) in hdpc.iter().filter(|(g, _, _)| *g == 1) {
        let h = HdpcHeader {
            gen_id: *g,
            repair_local: *j as u16,
        };
        assert_eq!(
            dec.try_ingest_hdpc_repair(h, r),
            Ok(IngestOutcome::Accepted)
        );
    }
    assert_eq!(dec.try_residual_deficiency(), Ok(0));
    assert!(!dec.is_failed());
    assert_full(&dec, &sources);
}

#[cfg(feature = "internals")]
#[test]
fn internals_hdpc_store_and_ldpc_decoder_integrate_cleanly() {
    use mix_dpc::IngestOutcome;
    use mix_dpc::ReceiverLimits;
    use mix_dpc::internals::hdpc::{GenLayout, HdpcEncoder, HdpcRowStore, min_gen_retain};
    use mix_dpc::internals::ldpc::LdpcDecoder;

    let (gen_k, stride, m, symbol_len) = (8usize, 4usize, 3usize, 32usize);
    let retain = min_gen_retain(gen_k, stride);
    assert_eq!(retain, 2);

    let layout = GenLayout { gen_k, stride };
    assert_eq!(layout.base(1), 4);
    assert_eq!(layout.last_index(1), 11);
    let mut covered = Vec::new();
    layout.for_each_gen(5, |g, local| covered.push((g, local)));
    assert_eq!(covered, vec![(0, 5), (1, 1)]);

    let mut enc = HdpcEncoder::new(gen_k, stride, m, symbol_len, retain).unwrap();
    let mut store = HdpcRowStore::new(gen_k, stride, m, symbol_len, Some(4)).unwrap();
    let limits = ReceiverLimits {
        max_live_vars: 32,
        max_repair_span: 32,
        max_pending_checks: 32,
        pool_capacity: Some(4),
    };
    let mut ldpc = LdpcDecoder::new(symbol_len, 8, 2, limits).unwrap();

    let sources: Vec<Vec<u8>> = (0..12u64).map(|i| source_at(i, symbol_len)).collect();
    let mut completed = Vec::new();
    for (i, s) in sources.iter().enumerate() {
        enc.push_source(i as u64, s);
        if i != 2 {
            assert_eq!(ldpc.push_source(i as u64, s), Ok(IngestOutcome::Accepted));
        }
        completed.clear();
        enc.drain_completed_into(&mut completed);
        for &g in &completed {
            for r in 0..m {
                let bytes = enc.repair(g, r).unwrap();
                assert_eq!(store.push(g, r, bytes), IngestOutcome::Accepted);
            }
        }
    }

    store.reduce(0, 12, |idx| ldpc.get(idx)).unwrap();
    let active_gen0: Vec<_> = store
        .eligible_rows(0, 12)
        .filter(|r| r.gen_id == 0)
        .collect();
    assert_eq!(active_gen0.len(), m);
    for row in &active_gen0 {
        let terms: Vec<u64> = row.terms().map(|(idx, _)| idx).collect();
        assert_eq!(terms, vec![2]);
    }

    store.retire_below(1);
    assert!(store.eligible_rows(1, 12).all(|r| r.gen_id >= 1));
    store.reset();
    assert!(store.is_empty_store());
}
