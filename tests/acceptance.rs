//! Acceptance suite for `mix-dpc 0.2.0` error contracts, failure latching,
//! checked/legacy parity, boundary representability, and streaming invariants.

use mix_dpc::rng::SplitMix64;
use mix_dpc::{
    Config, ConfigError, Decoder, Emission, Encoder, HdpcHeader, IngestError, IngestOutcome,
    MAX_DC, ReceiverLimits, RepairHeader, RepairRequest, SenderPolicy, StreamConfig,
    StreamReceiver, StreamSender,
};

fn base_cfg() -> Config {
    Config {
        symbol_len: 16,
        window: 8,
        dc: 2,
        gen_k: 8,
        stride: 4,
        m: 4,
        gen_retain: 2,
    }
}

fn make_sources(n: usize, symbol_len: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = SplitMix64::new(seed);
    (0..n)
        .map(|_| {
            (0..symbol_len)
                .map(|_| (rng.next_u64() & 0xff) as u8)
                .collect()
        })
        .collect()
}

type EncodedBatch = (
    Vec<Vec<u8>>,
    Vec<(RepairHeader, Vec<u8>)>,
    Vec<(HdpcHeader, Vec<u8>)>,
);

fn encode_all(cfg: Config, n: usize, rps: usize, seed: u64) -> EncodedBatch {
    let sources = make_sources(n, cfg.symbol_len, seed);
    let mut enc = Encoder::new(cfg).unwrap();
    let mut ldpc = Vec::new();
    let mut hdpc = Vec::new();
    let mut completed = Vec::new();
    for s in &sources {
        enc.push_source(s);
        for _ in 0..rps {
            let mut r = vec![0u8; cfg.symbol_len];
            let h = enc.emit_ldpc_repair(&mut r);
            ldpc.push((h, r));
        }
        completed.clear();
        enc.drain_completed_generations(&mut completed);
        for &g in &completed {
            for j in 0..cfg.m {
                if let Some(r) = enc.hdpc_repair(g, j) {
                    hdpc.push((
                        HdpcHeader {
                            gen_id: g,
                            repair_local: j as u16,
                        },
                        r.to_vec(),
                    ));
                }
            }
        }
    }
    (sources, ldpc, hdpc)
}

#[test]
fn config_error_variants_and_valid_boundaries() {
    let valid = base_cfg();
    assert_eq!(valid.validate(), Ok(()));

    let bad_configs = [
        (
            Config {
                symbol_len: 0,
                ..valid
            },
            ConfigError::ZeroSymbolLen,
        ),
        (Config { window: 0, ..valid }, ConfigError::ZeroWindowWidth),
        (
            Config { dc: 0, ..valid },
            ConfigError::CheckDegreeOutOfRange { dc: 0, max: MAX_DC },
        ),
        (
            Config {
                dc: MAX_DC + 1,
                ..valid
            },
            ConfigError::CheckDegreeOutOfRange {
                dc: MAX_DC + 1,
                max: MAX_DC,
            },
        ),
        (
            Config {
                gen_k: 0,
                stride: 1,
                ..valid
            },
            ConfigError::InvalidHdpcGeometry {
                gen_k: 0,
                m: valid.m,
            },
        ),
        (
            Config { m: 0, ..valid },
            ConfigError::InvalidHdpcGeometry {
                gen_k: valid.gen_k,
                m: 0,
            },
        ),
        (
            Config {
                gen_k: 200,
                stride: 200,
                m: 57,
                gen_retain: 1,
                ..valid
            },
            ConfigError::InvalidHdpcGeometry { gen_k: 200, m: 57 },
        ),
        (
            Config { stride: 0, ..valid },
            ConfigError::GenStrideOutOfRange {
                stride: 0,
                gen_k: valid.gen_k,
            },
        ),
        (
            Config {
                stride: valid.gen_k + 1,
                ..valid
            },
            ConfigError::GenStrideOutOfRange {
                stride: valid.gen_k + 1,
                gen_k: valid.gen_k,
            },
        ),
        (
            Config {
                gen_k: 32,
                stride: 10,
                gen_retain: 3,
                ..valid
            },
            ConfigError::GenRetainTooSmall { retain: 3, min: 4 },
        ),
    ];

    for (cfg, expected) in bad_configs {
        assert_eq!(cfg.validate(), Err(expected.clone()));
        assert!(!expected.to_string().is_empty());
        assert_eq!(Encoder::new(cfg).unwrap_err(), expected);
        assert_eq!(Decoder::new(cfg).unwrap_err(), expected);
        let policy = SenderPolicy {
            ldpc_period: 1,
            proactive_hdpc: 1,
        };
        assert_eq!(StreamSender::new(cfg, policy).unwrap_err(), expected);
        let scfg = StreamConfig {
            mix: cfg,
            ttl_ticks: 100,
            rtt_ticks: 10,
        };
        assert_eq!(StreamReceiver::new(scfg).unwrap_err(), expected);
    }

    // Valid extreme boundaries: dc == 1, dc == MAX_DC, gen_k + m == 256.
    for boundary in [
        Config { dc: 1, ..valid },
        Config {
            dc: MAX_DC,
            ..valid
        },
        Config {
            gen_k: 200,
            stride: 200,
            m: 56,
            gen_retain: 1,
            ..valid
        },
        Config {
            gen_k: 255,
            stride: 255,
            m: 1,
            gen_retain: 1,
            ..valid
        },
    ] {
        assert_eq!(boundary.validate(), Ok(()));
        assert!(Encoder::new(boundary).is_ok());
        assert!(Decoder::new(boundary).is_ok());
    }

    // ReceiverLimits ZeroLiveLimit and LimitNotRepresentable for every field.
    let defaults = ReceiverLimits::default_for(valid);
    let scfg = StreamConfig {
        mix: valid,
        ttl_ticks: 100,
        rtt_ticks: 10,
    };
    let bad_limits = [
        (
            ReceiverLimits {
                max_live_vars: 0,
                ..defaults
            },
            ConfigError::ZeroLiveLimit {
                field: "max_live_vars",
            },
        ),
        (
            ReceiverLimits {
                max_repair_span: 0,
                ..defaults
            },
            ConfigError::ZeroLiveLimit {
                field: "max_repair_span",
            },
        ),
        (
            ReceiverLimits {
                max_pending_checks: 0,
                ..defaults
            },
            ConfigError::ZeroLiveLimit {
                field: "max_pending_checks",
            },
        ),
        (
            ReceiverLimits {
                max_live_vars: usize::MAX,
                ..defaults
            },
            ConfigError::LimitNotRepresentable {
                field: "max_live_vars",
                value: usize::MAX,
            },
        ),
        (
            ReceiverLimits {
                max_repair_span: usize::MAX,
                ..defaults
            },
            ConfigError::LimitNotRepresentable {
                field: "max_repair_span",
                value: usize::MAX,
            },
        ),
        (
            ReceiverLimits {
                max_pending_checks: usize::MAX,
                ..defaults
            },
            ConfigError::LimitNotRepresentable {
                field: "max_pending_checks",
                value: usize::MAX,
            },
        ),
    ];
    for (limits, expected) in bad_limits {
        assert!(!expected.to_string().is_empty());
        assert_eq!(Decoder::with_limits(valid, limits).unwrap_err(), expected);
        assert_eq!(
            StreamReceiver::with_limits(scfg, limits).unwrap_err(),
            expected
        );
    }
    let unaligned_overflow = ReceiverLimits {
        max_live_vars: isize::MAX as usize,
        ..defaults
    };
    assert!(matches!(
        Decoder::with_limits(valid, unaligned_overflow),
        Err(ConfigError::LimitNotRepresentable {
            field: "max_live_vars",
            ..
        })
    ));
}

#[test]
fn ingest_outcomes_accepted_duplicate_retired_across_all_paths() {
    let cfg = Config {
        gen_k: 8,
        stride: 4,
        m: 4,
        gen_retain: 3,
        ..base_cfg()
    };
    let (sources, ldpc, hdpc) = encode_all(cfg, 16, 1, 0x1111);
    let mut dec = Decoder::new(cfg).unwrap();

    // Source Accepted + Duplicate (borrowed and owned with buffer recycling).
    assert_eq!(
        dec.try_ingest_source(0, &sources[0]),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_source(0, &sources[0]),
        Ok(IngestOutcome::Duplicate)
    );
    assert_eq!(
        dec.try_ingest_source_owned(1, sources[1].clone()),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_source_owned(1, sources[1].clone()),
        Ok(IngestOutcome::Duplicate)
    );
    assert!(dec.take_recycled().is_some());

    // LDPC Accepted + Duplicate while unresolved and after all-known.
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[15].0, &ldpc[15].1),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[15].0, &ldpc[15].1),
        Ok(IngestOutcome::Duplicate)
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[0].0, &ldpc[0].1),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[0].0, &ldpc[0].1),
        Ok(IngestOutcome::Duplicate)
    );

    // HDPC Accepted + Duplicate while active and after spent (unretired).
    assert_eq!(
        dec.try_ingest_hdpc_repair(hdpc[0].0, &hdpc[0].1),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_hdpc_repair(hdpc[0].0, &hdpc[0].1),
        Ok(IngestOutcome::Duplicate)
    );
    for (idx, s) in sources.iter().enumerate().take(7).skip(2) {
        assert_eq!(
            dec.try_ingest_source(idx as u64, s),
            Ok(IngestOutcome::Accepted)
        );
    }
    // With 0..7 known and hdpc[0] active, symbol 7 is recovered via HDPC.
    assert!(dec.is_known(7));
    assert_eq!(dec.get(7), Some(&sources[7][..]));
    assert_eq!(
        dec.try_ingest_source(7, &sources[7]),
        Ok(IngestOutcome::Duplicate)
    );
    // Spent gen 0 row still returns Duplicate before retirement.
    assert_eq!(
        dec.try_ingest_hdpc_repair(hdpc[0].0, &hdpc[0].1),
        Ok(IngestOutcome::Duplicate)
    );

    // Advance horizon to 5: source < 5, LDPC window_base < 5, and overlapping
    // gen 1 (base=4 < 5, even though end=12 > 5) all return Retired.
    dec.try_retire_below(5).unwrap();
    assert_eq!(
        dec.try_ingest_source(4, &sources[4]),
        Ok(IngestOutcome::Retired)
    );
    assert_eq!(
        dec.try_ingest_source_owned(4, sources[4].clone()),
        Ok(IngestOutcome::Retired)
    );
    assert!(dec.take_recycled().is_some());
    assert_eq!(
        dec.try_ingest_ldpc_repair(
            RepairHeader {
                repair_index: 999,
                window_base: 4,
                window_span: 2,
            },
            &sources[0],
        ),
        Ok(IngestOutcome::Retired)
    );
    assert_eq!(
        dec.try_ingest_hdpc_repair(
            HdpcHeader {
                gen_id: 1,
                repair_local: 0,
            },
            &sources[0],
        ),
        Ok(IngestOutcome::Retired)
    );

    // Mirror outcomes through StreamReceiver.
    let scfg = StreamConfig {
        mix: cfg,
        ttl_ticks: 40,
        rtt_ticks: 10,
    };
    let mut rx = StreamReceiver::new(scfg).unwrap();
    assert_eq!(
        rx.try_ingest_source(0, &sources[0], 0),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        rx.try_ingest_source(0, &sources[0], 0),
        Ok(IngestOutcome::Duplicate)
    );
    assert_eq!(
        rx.try_ingest_source_owned(1, sources[1].clone(), 10),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        rx.try_ingest_source_owned(1, sources[1].clone(), 10),
        Ok(IngestOutcome::Duplicate)
    );
    assert_eq!(
        rx.try_ingest_ldpc_repair(ldpc[0].0, &ldpc[0].1),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        rx.try_ingest_ldpc_repair(ldpc[0].0, &ldpc[0].1),
        Ok(IngestOutcome::Duplicate)
    );
    assert_eq!(
        rx.try_ingest_hdpc_repair(hdpc[0].0, &hdpc[0].1),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        rx.try_ingest_hdpc_repair(hdpc[0].0, &hdpc[0].1),
        Ok(IngestOutcome::Duplicate)
    );
    // With hdpc[0] expanding the live window through index 7 (0, 1 known, send_time=0..10),
    // indices 2..=5 expire past ttl_ticks=40 at tick 100 and are abandoned.
    assert_eq!(rx.advance(100), vec![2, 3, 4, 5]);
    assert_eq!(
        rx.try_ingest_source(0, &sources[0], 0),
        Ok(IngestOutcome::Retired)
    );
    assert_eq!(
        rx.try_ingest_ldpc_repair(ldpc[0].0, &ldpc[0].1),
        Ok(IngestOutcome::Retired)
    );
    assert_eq!(
        rx.try_ingest_hdpc_repair(hdpc[0].0, &hdpc[0].1),
        Ok(IngestOutcome::Retired)
    );
}

#[test]
fn preflight_errors_leave_decoder_and_stream_state_untouched() {
    let cfg = Config {
        symbol_len: 16,
        window: 4,
        dc: 2,
        gen_k: 4,
        stride: 4,
        m: 2,
        gen_retain: 2,
    };
    let limits = ReceiverLimits {
        max_live_vars: 8,
        max_repair_span: 2,
        max_pending_checks: 2,
        pool_capacity: Some(4),
    };
    let (sources, ldpc, hdpc) = encode_all(cfg, 12, 1, 0x2222);

    let mut dec = Decoder::with_limits(cfg, limits).unwrap();
    // Seed live state: know 3 only (so 0, 1, 2 are missing), plus 1 pending LDPC check
    // (ldpc[2] covers [0..3), all unknown) and 1 HDPC row for gen 0.
    assert_eq!(
        dec.try_ingest_source(3, &sources[3]),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[2].0, &ldpc[2].1),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_hdpc_repair(hdpc[0].0, &hdpc[0].1),
        Ok(IngestOutcome::Accepted)
    );
    let fp_before = dec.footprint();
    assert_eq!(
        (
            fp_before.known,
            fp_before.pending_repairs,
            fp_before.hdpc_rows
        ),
        (1, 1, 1)
    );
    let def_before = dec.try_residual_deficiency().unwrap();

    // 1. InvalidHeader
    assert_eq!(
        dec.try_ingest_ldpc_repair(
            RepairHeader {
                repair_index: 2,
                window_base: 0,
                window_span: 5,
            },
            &sources[0],
        ),
        Err(IngestError::InvalidHeader)
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(
            RepairHeader {
                repair_index: 2,
                window_base: u64::MAX - 1,
                window_span: 3,
            },
            &sources[0],
        ),
        Err(IngestError::InvalidHeader)
    );
    assert_eq!(
        dec.try_ingest_hdpc_repair(
            HdpcHeader {
                gen_id: 0,
                repair_local: cfg.m as u16,
            },
            &sources[0],
        ),
        Err(IngestError::InvalidHeader)
    );

    // 2. LiveSpanExceeded across vars, repair_span, and pending_checks.
    assert_eq!(
        dec.try_ingest_source(8, &sources[8]),
        Err(IngestError::LiveSpanExceeded {
            index: 8,
            required: 9,
            limit: 8,
        })
    );
    assert_eq!(
        dec.try_ingest_source_owned(8, sources[8].clone()),
        Err(IngestError::LiveSpanExceeded {
            index: 8,
            required: 9,
            limit: 8,
        })
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(
            RepairHeader {
                repair_index: 3,
                window_base: 5,
                window_span: 4,
            },
            &sources[0],
        ),
        Err(IngestError::LiveSpanExceeded {
            index: 8,
            required: 9,
            limit: 8,
        })
    );
    assert_eq!(
        dec.try_ingest_hdpc_repair(
            HdpcHeader {
                gen_id: 2,
                repair_local: 0,
            },
            &sources[0],
        ),
        Err(IngestError::LiveSpanExceeded {
            index: 11,
            required: 12,
            limit: 8,
        })
    );
    // max_repair_span = 2 with wire_records=[2]: repair_index=5 requires 5-2+1 = 4 > 2.
    assert_eq!(
        dec.try_ingest_ldpc_repair(
            RepairHeader {
                repair_index: 5,
                window_base: 0,
                window_span: 4,
            },
            &sources[0],
        ),
        Err(IngestError::LiveSpanExceeded {
            index: 5,
            required: 4,
            limit: 2,
        })
    );

    // 3. IndexNotRepresentable
    assert_eq!(
        dec.try_ingest_source(u64::MAX - 63, &sources[0]),
        Err(IngestError::IndexNotRepresentable {
            index: u64::MAX - 63,
        })
    );
    assert_eq!(
        dec.try_ingest_hdpc_repair(
            HdpcHeader {
                gen_id: u64::MAX,
                repair_local: 0,
            },
            &sources[0],
        ),
        Err(IngestError::IndexNotRepresentable { index: u64::MAX })
    );

    // Equal horizon 0 is idempotent; state before recovery remains intact.
    assert_eq!(dec.try_retire_below(0), Ok(()));
    assert!(!dec.is_failed());
    assert_eq!(dec.get(3), Some(&sources[3][..]));
    assert_eq!(dec.footprint(), fp_before);
    assert_eq!(dec.try_residual_deficiency(), Ok(def_before));

    // Immediately continue ingesting valid sources and HDPC repair to recover everything.
    assert_eq!(
        dec.try_ingest_source(0, &sources[0]),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_hdpc_repair(hdpc[1].0, &hdpc[1].1),
        Ok(IngestOutcome::Accepted)
    );
    for idx in 0..4u64 {
        assert!(dec.is_known(idx));
        assert_eq!(dec.get(idx), Some(&sources[idx as usize][..]));
    }
    assert_eq!(dec.try_residual_deficiency(), Ok(0));

    // HorizonRegressed check after advancing floor to 1.
    assert_eq!(dec.try_retire_below(1), Ok(()));
    assert_eq!(dec.try_retire_below(1), Ok(()));
    assert_eq!(
        dec.try_retire_below(0),
        Err(IngestError::HorizonRegressed {
            horizon: 0,
            floor: 1,
        })
    );
    assert!(!dec.is_failed());
    assert_eq!(dec.get(1), Some(&sources[1][..]));

    // Also test max_pending_checks explicitly with wider repair_span.
    let check_limits = ReceiverLimits {
        max_live_vars: 32,
        max_repair_span: 32,
        max_pending_checks: 2,
        pool_capacity: Some(4),
    };
    let mut cdec = Decoder::with_limits(cfg, check_limits).unwrap();
    assert_eq!(
        cdec.try_ingest_ldpc_repair(ldpc[4].0, &ldpc[4].1),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        cdec.try_ingest_ldpc_repair(ldpc[5].0, &ldpc[5].1),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        cdec.try_ingest_ldpc_repair(ldpc[6].0, &ldpc[6].1),
        Err(IngestError::LiveSpanExceeded {
            index: ldpc[6].0.repair_index,
            required: 3,
            limit: 2,
        })
    );
    assert!(!cdec.is_failed());
    assert_eq!(cdec.footprint().pending_repairs, 2);

    // Preflight errors on StreamReceiver also leave state unmodified.
    let scfg = StreamConfig {
        mix: cfg,
        ttl_ticks: 100,
        rtt_ticks: 10,
    };
    let mut rx = StreamReceiver::with_limits(scfg, limits).unwrap();
    assert_eq!(
        rx.try_ingest_source(0, &sources[0], 0),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        rx.try_ingest_source(8, &sources[8], 80),
        Err(IngestError::LiveSpanExceeded {
            index: 8,
            required: 9,
            limit: 8,
        })
    );
    assert!(!rx.is_failed());
    assert_eq!(rx.footprint().known, 1);
    assert_eq!(rx.advance(120), Vec::<u64>::new());
    assert_eq!(rx.retired_below(), 1);
}

#[test]
fn reordered_delivery_and_retired_packet_exempt_from_live_span() {
    let cfg = Config {
        symbol_len: 16,
        window: 8,
        dc: 2,
        gen_k: 8,
        stride: 8,
        m: 4,
        gen_retain: 2,
    };
    let limits = ReceiverLimits {
        max_live_vars: 16,
        max_repair_span: 2,
        max_pending_checks: 4,
        pool_capacity: None,
    };
    let (sources, ldpc, _hdpc) = encode_all(cfg, 8, 1, 0x3333);
    let mut dec = Decoder::with_limits(cfg, limits).unwrap();

    // r2 arrives before r1 under tight max_repair_span = 2.
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[2].0, &ldpc[2].1),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[1].0, &ldpc[1].1),
        Ok(IngestOutcome::Accepted)
    );
    // Out-of-span on both sides rejected without latching failure.
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[0].0, &ldpc[0].1),
        Err(IngestError::LiveSpanExceeded {
            index: 0,
            required: 3,
            limit: 2,
        })
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[3].0, &ldpc[3].1),
        Err(IngestError::LiveSpanExceeded {
            index: 3,
            required: 3,
            limit: 2,
        })
    );
    assert!(!dec.is_failed());

    // Deliver source 0: r1 peels 1 and cascading r2 peels 2; delivering 2 afterward is Duplicate.
    assert_eq!(
        dec.try_ingest_source(0, &sources[0]),
        Ok(IngestOutcome::Accepted)
    );
    assert!(dec.is_known(1));
    assert!(dec.is_known(2));
    assert_eq!(dec.get(1), Some(&sources[1][..]));
    assert_eq!(dec.get(2), Some(&sources[2][..]));
    assert_eq!(
        dec.try_ingest_source(2, &sources[2]),
        Ok(IngestOutcome::Duplicate)
    );

    // Retire past window_base=0; an ancient packet with far-future repair_index
    // must return Ok(Retired) without false LiveSpanExceeded.
    dec.try_retire_below(1).unwrap();
    let ancient_ldpc = RepairHeader {
        repair_index: 1_000_000,
        window_base: 0,
        window_span: 3,
    };
    assert_eq!(
        dec.try_ingest_ldpc_repair(ancient_ldpc, &sources[0]),
        Ok(IngestOutcome::Retired)
    );
    let ancient_hdpc = HdpcHeader {
        gen_id: 0,
        repair_local: 0,
    };
    assert_eq!(
        dec.try_ingest_hdpc_repair(ancient_hdpc, &sources[0]),
        Ok(IngestOutcome::Retired)
    );
    assert!(!dec.is_failed());
}

#[test]
fn corrupted_all_known_ldpc_and_hdpc_reject_even_when_missing_empty() {
    let cfg = Config {
        symbol_len: 16,
        window: 4,
        dc: 2,
        gen_k: 4,
        stride: 4,
        m: 2,
        gen_retain: 2,
    };
    let (sources, ldpc, hdpc) = encode_all(cfg, 4, 1, 0x4444);

    // 1a. LDPC: sources arrive first (missing is empty), then corrupted LDPC.
    let mut dec = Decoder::new(cfg).unwrap();
    for (i, s) in sources.iter().enumerate() {
        assert_eq!(
            dec.try_ingest_source(i as u64, s),
            Ok(IngestOutcome::Accepted)
        );
    }
    let mut bad_ldpc = ldpc[3].1.clone();
    bad_ldpc[0] ^= 0x01;
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[3].0, &bad_ldpc),
        Err(IngestError::Inconsistent)
    );
    assert!(dec.is_failed());

    // 1b. LDPC: missing symbol 0 is recovered by valid repair (emptying `missing`),
    // then corrupted LDPC fails even though `missing` is empty.
    let mut dec = Decoder::new(cfg).unwrap();
    for (i, s) in sources.iter().enumerate().skip(1) {
        assert_eq!(
            dec.try_ingest_source(i as u64, s),
            Ok(IngestOutcome::Accepted)
        );
    }
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[1].0, &ldpc[1].1),
        Ok(IngestOutcome::Accepted)
    );
    assert!(dec.is_known(0));
    assert_eq!(dec.try_residual_deficiency(), Ok(0));
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[3].0, &bad_ldpc),
        Err(IngestError::Inconsistent)
    );
    assert!(dec.is_failed());

    // 2a. HDPC: all sources arrive first (missing is empty), then corrupted HDPC.
    let mut dec = Decoder::new(cfg).unwrap();
    for (i, s) in sources.iter().enumerate() {
        assert_eq!(
            dec.try_ingest_source(i as u64, s),
            Ok(IngestOutcome::Accepted)
        );
    }
    let mut bad_hdpc = hdpc[0].1.clone();
    bad_hdpc[cfg.symbol_len - 1] ^= 0x80;
    assert_eq!(
        dec.try_ingest_hdpc_repair(hdpc[0].0, &bad_hdpc),
        Err(IngestError::Inconsistent)
    );
    assert!(dec.is_failed());

    // 2b. HDPC: missing symbol recovered first (missing emptied), and separately
    // all-known gen 0 rejected while a later index keeps `missing` non-empty.
    let mut dec = Decoder::new(cfg).unwrap();
    for (i, s) in sources.iter().enumerate().skip(1) {
        assert_eq!(
            dec.try_ingest_source(i as u64, s),
            Ok(IngestOutcome::Accepted)
        );
    }
    assert_eq!(
        dec.try_ingest_hdpc_repair(hdpc[0].0, &hdpc[0].1),
        Ok(IngestOutcome::Accepted)
    );
    assert!(dec.is_known(0));
    assert_eq!(
        dec.try_ingest_hdpc_repair(hdpc[1].0, &bad_hdpc),
        Err(IngestError::Inconsistent)
    );
    assert!(dec.is_failed());

    dec.reset();
    for (i, s) in sources.iter().enumerate() {
        assert_eq!(
            dec.try_ingest_source(i as u64, s),
            Ok(IngestOutcome::Accepted)
        );
    }
    assert_eq!(
        dec.try_ingest_source(5, &sources[0]),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(dec.try_residual_deficiency(), Ok(1));
    assert_eq!(
        dec.try_ingest_hdpc_repair(hdpc[0].0, &bad_hdpc),
        Err(IngestError::Inconsistent)
    );
    assert!(dec.is_failed());
}

#[test]
fn zero_span_ldpc_repair_valid_duplicate_corrupted_and_retired() {
    let cfg = base_cfg();
    let mut dec = Decoder::new(cfg).unwrap();
    let header = RepairHeader {
        repair_index: 0,
        window_base: 0,
        window_span: 0,
    };
    let zeros = vec![0u8; cfg.symbol_len];
    let mut nonzero = vec![0u8; cfg.symbol_len];
    nonzero[3] = 0x40;

    assert_eq!(
        dec.try_ingest_ldpc_repair(header, &zeros),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(header, &zeros),
        Ok(IngestOutcome::Duplicate)
    );
    assert!(!dec.is_failed());

    let header2 = RepairHeader {
        repair_index: 1,
        window_base: 0,
        window_span: 0,
    };
    assert_eq!(
        dec.try_ingest_ldpc_repair(header2, &nonzero),
        Err(IngestError::Inconsistent)
    );
    assert!(dec.is_failed());

    dec.reset();
    dec.try_retire_below(2).unwrap();
    let retired_zero = RepairHeader {
        repair_index: 9,
        window_base: 1,
        window_span: 0,
    };
    assert_eq!(
        dec.try_ingest_ldpc_repair(retired_zero, &nonzero),
        Ok(IngestOutcome::Retired)
    );
    assert!(!dec.is_failed());
}

#[test]
fn legacy_unchecked_ingest_latches_failure_and_retire_below_is_monotone_noop() {
    let cfg = Config {
        symbol_len: 16,
        window: 4,
        dc: 2,
        gen_k: 4,
        stride: 4,
        m: 2,
        gen_retain: 2,
    };
    let limits = ReceiverLimits {
        max_live_vars: 4,
        max_repair_span: 4,
        max_pending_checks: 4,
        pool_capacity: None,
    };
    let (sources, ldpc, hdpc) = encode_all(cfg, 8, 1, 0x5555);

    // Legacy retire_below regressing is a monotone no-op WITHOUT latching failure.
    let mut dec = Decoder::with_limits(cfg, limits).unwrap();
    dec.retire_below(3);
    dec.retire_below(1);
    assert!(!dec.is_failed());
    assert_eq!(
        dec.try_ingest_source(2, &sources[2]),
        Ok(IngestOutcome::Retired)
    );
    assert_eq!(
        dec.try_ingest_source(3, &sources[3]),
        Ok(IngestOutcome::Accepted)
    );

    // 1. Decoder::ingest_source latches on LiveSpanExceeded.
    let mut d1 = Decoder::with_limits(cfg, limits).unwrap();
    d1.ingest_source(0, &sources[0]);
    d1.ingest_source(4, &sources[4]);
    assert!(d1.is_failed());

    // 2. Decoder::ingest_source_owned latches on IndexNotRepresentable.
    let mut d2 = Decoder::with_limits(cfg, limits).unwrap();
    d2.ingest_source_owned(u64::MAX - 63, sources[0].clone());
    assert!(d2.is_failed());

    // 3. Decoder::ingest_ldpc_repair latches on InvalidHeader.
    let mut d3 = Decoder::with_limits(cfg, limits).unwrap();
    d3.ingest_ldpc_repair(
        RepairHeader {
            repair_index: 0,
            window_base: 0,
            window_span: 5,
        },
        &sources[0],
    );
    assert!(d3.is_failed());

    // 4. Decoder::ingest_hdpc_repair latches on InvalidHeader & Inconsistent.
    let mut d4 = Decoder::with_limits(cfg, limits).unwrap();
    d4.ingest_hdpc_repair(
        HdpcHeader {
            gen_id: 0,
            repair_local: 2,
        },
        &hdpc[0].1,
    );
    assert!(d4.is_failed());

    // 5. StreamReceiver legacy ingest_* methods latch failure identically.
    let scfg = StreamConfig {
        mix: cfg,
        ttl_ticks: 100,
        rtt_ticks: 10,
    };
    let mut r1 = StreamReceiver::with_limits(scfg, limits).unwrap();
    r1.ingest_source(0, &sources[0], 0);
    r1.ingest_source(4, &sources[4], 40);
    assert!(r1.is_failed());

    let mut r2 = StreamReceiver::with_limits(scfg, limits).unwrap();
    r2.ingest_source_owned(u64::MAX - 63, sources[0].clone(), 0);
    assert!(r2.is_failed());

    let mut r3 = StreamReceiver::with_limits(scfg, limits).unwrap();
    r3.ingest_ldpc_repair(
        RepairHeader {
            repair_index: 0,
            window_base: u64::MAX,
            window_span: 1,
        },
        &ldpc[0].1,
    );
    assert!(r3.is_failed());

    let mut r4 = StreamReceiver::with_limits(scfg, limits).unwrap();
    r4.ingest_hdpc_repair(
        HdpcHeader {
            gen_id: 0,
            repair_local: 9,
        },
        &hdpc[0].1,
    );
    assert!(r4.is_failed());
}

fn assert_failed_decoder_contract(dec: &mut Decoder, valid_idx: u64, sym: &[u8]) {
    assert!(dec.is_failed());
    assert!(!dec.is_known(valid_idx));
    assert_eq!(dec.get(valid_idx), None);
    assert!(dec.drain_recovered().next().is_none());
    assert!(dec.missing_in(0, 100).next().is_none());
    assert_eq!(
        dec.try_residual_deficiency(),
        Err(IngestError::DecoderFailed)
    );
    assert_eq!(
        dec.try_unresolved_indices(),
        Err(IngestError::DecoderFailed)
    );
    assert_eq!(
        dec.try_ingest_source(valid_idx + 1, sym),
        Err(IngestError::DecoderFailed)
    );
    assert_eq!(
        dec.try_ingest_source_owned(valid_idx + 1, sym.to_vec()),
        Err(IngestError::DecoderFailed)
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(
            RepairHeader {
                repair_index: 99,
                window_base: 10,
                window_span: 2,
            },
            sym,
        ),
        Err(IngestError::DecoderFailed)
    );
    assert_eq!(
        dec.try_ingest_hdpc_repair(
            HdpcHeader {
                gen_id: 5,
                repair_local: 0,
            },
            sym,
        ),
        Err(IngestError::DecoderFailed)
    );
    assert_eq!(dec.try_retire_below(20), Err(IngestError::DecoderFailed));
    dec.retire_below(20);
    assert!(dec.is_failed());
}

#[test]
fn failed_state_query_contract_and_reset_recovery() {
    let cfg = Config {
        symbol_len: 16,
        window: 4,
        dc: 2,
        gen_k: 4,
        stride: 4,
        m: 2,
        gen_retain: 2,
    };
    let limits = ReceiverLimits {
        max_live_vars: 16,
        max_repair_span: 16,
        max_pending_checks: 16,
        pool_capacity: Some(4),
    };
    let (sources, ldpc, hdpc) = encode_all(cfg, 8, 1, 0x6666);

    let mut dec = Decoder::with_limits(cfg, limits).unwrap();
    // Create active recovered queue, retired floor, missing index, and HDPC row.
    assert_eq!(
        dec.try_ingest_source(0, &sources[0]),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(ldpc[1].0, &ldpc[1].1),
        Ok(IngestOutcome::Accepted)
    ); // recovers source 1 into `recovered` without draining yet
    assert!(dec.is_known(1));
    dec.try_retire_below(1).unwrap();
    assert_eq!(
        dec.try_ingest_source(3, &sources[3]),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_hdpc_repair(hdpc[2].0, &hdpc[2].1),
        Ok(IngestOutcome::Accepted)
    );

    // Trigger algebraic inconsistency: finish gen 1 via good hdpc[2] + sources[4..7]
    // (leaving missing={2}), then feed corrupted (1, 1) over all-known gen 1.
    for idx in 4..7u64 {
        assert_eq!(
            dec.try_ingest_source(idx, &sources[idx as usize]),
            Ok(IngestOutcome::Accepted)
        );
    }
    assert!(dec.is_known(7));
    let mut bad_hdpc = hdpc[0].1.clone();
    bad_hdpc[0] ^= 0xff;
    assert_eq!(
        dec.try_ingest_hdpc_repair(
            HdpcHeader {
                gen_id: 1,
                repair_local: 1,
            },
            &bad_hdpc,
        ),
        Err(IngestError::Inconsistent)
    );

    assert_failed_decoder_contract(&mut dec, 1, &sources[0]);

    // Reset must restore everything cleanly while preserving config & limits.
    dec.reset();
    assert!(!dec.is_failed());
    assert_eq!(dec.config(), cfg);
    assert_eq!(dec.limits(), limits);
    let fp = dec.footprint();
    assert_eq!((fp.known, fp.pending_repairs, fp.hdpc_rows), (0, 0, 0));
    assert_eq!(dec.try_residual_deficiency(), Ok(0));
    assert_eq!(dec.try_unresolved_indices(), Ok(&[][..]));
    assert!(dec.drain_recovered().next().is_none());

    // Previously retired index 0 and previously used repair IDs are accepted again.
    for (i, s) in sources.iter().enumerate().take(4) {
        if i != 2 {
            assert_eq!(
                dec.try_ingest_source(i as u64, s),
                Ok(IngestOutcome::Accepted)
            );
        }
    }
    assert_eq!(
        dec.try_ingest_hdpc_repair(hdpc[0].0, &hdpc[0].1),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(dec.get(2), Some(&sources[2][..]));
    assert_eq!(dec.try_residual_deficiency(), Ok(0));

    // StreamReceiver failed contract + reset.
    let scfg = StreamConfig {
        mix: cfg,
        ttl_ticks: 50,
        rtt_ticks: 10,
    };
    let mut rx = StreamReceiver::with_limits(scfg, limits).unwrap();
    assert_eq!(
        rx.try_ingest_source(0, &sources[0], 0),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        rx.try_ingest_source(1, &sources[1], 10),
        Ok(IngestOutcome::Accepted)
    );
    // ldpc[1] covers [0..2) with dc=2, so both neighbors are known and corruption is immediate.
    let mut bad_ldpc = ldpc[1].1.clone();
    bad_ldpc[0] ^= 0x01;
    assert_eq!(
        rx.try_ingest_ldpc_repair(ldpc[1].0, &bad_ldpc),
        Err(IngestError::Inconsistent)
    );

    assert!(rx.is_failed());
    assert!(!rx.is_known(0));
    assert_eq!(rx.get(0), None);
    assert!(rx.drain_recovered().next().is_none());
    assert!(rx.nacks(20).is_empty());
    assert!(rx.advance(1000).is_empty());
    assert_eq!(
        rx.try_residual_deficiency(),
        Err(IngestError::DecoderFailed)
    );
    assert_eq!(rx.try_unresolved_indices(), Err(IngestError::DecoderFailed));
    assert_eq!(
        rx.try_ingest_source(4, &sources[4], 40),
        Err(IngestError::DecoderFailed)
    );

    rx.reset();
    assert!(!rx.is_failed());
    assert_eq!(rx.limits(), limits);
    assert_eq!(rx.retired_below(), 0);
    assert_eq!(
        rx.try_ingest_source(0, &sources[0], 1_000),
        Ok(IngestOutcome::Accepted)
    );
    // Old send_tick=0 must be cleared so now=1_020 does not retire index 0.
    assert!(rx.advance(1_020).is_empty());
    assert_eq!(rx.retired_below(), 0);
}

#[test]
#[should_panic(expected = "Decoder::residual_deficiency called on a failed decoder")]
fn failed_decoder_residual_deficiency_panics() {
    let cfg = base_cfg();
    let mut dec = Decoder::new(cfg).unwrap();
    let nonzero = vec![1u8; cfg.symbol_len];
    dec.ingest_ldpc_repair(
        RepairHeader {
            repair_index: 0,
            window_base: 0,
            window_span: 0,
        },
        &nonzero,
    );
    assert!(dec.is_failed());
    let _ = dec.residual_deficiency();
}

#[test]
#[should_panic(expected = "Decoder::unresolved_indices called on a failed decoder")]
fn failed_decoder_unresolved_indices_panics() {
    let cfg = base_cfg();
    let mut dec = Decoder::new(cfg).unwrap();
    let nonzero = vec![1u8; cfg.symbol_len];
    dec.ingest_ldpc_repair(
        RepairHeader {
            repair_index: 0,
            window_base: 0,
            window_span: 0,
        },
        &nonzero,
    );
    assert!(dec.is_failed());
    let _ = dec.unresolved_indices();
}

#[test]
#[should_panic(expected = "Decoder::residual_deficiency called on a failed decoder")]
fn failed_stream_receiver_residual_deficiency_panics() {
    let cfg = base_cfg();
    let scfg = StreamConfig {
        mix: cfg,
        ttl_ticks: 100,
        rtt_ticks: 10,
    };
    let mut rx = StreamReceiver::new(scfg).unwrap();
    let nonzero = vec![1u8; cfg.symbol_len];
    rx.ingest_ldpc_repair(
        RepairHeader {
            repair_index: 0,
            window_base: 0,
            window_span: 0,
        },
        &nonzero,
    );
    assert!(rx.is_failed());
    let _ = rx.residual_deficiency();
}

#[test]
#[should_panic(expected = "symbol length mismatch")]
fn symbol_length_mismatch_panics_on_try_ingest() {
    let mut dec = Decoder::new(base_cfg()).unwrap();
    let _ = dec.try_ingest_source(0, &[0u8; 3]);
}

#[test]
fn u64_max_minus_64_representability_boundary() {
    let cfg = Config {
        symbol_len: 16,
        window: 4,
        dc: 2,
        gen_k: 2,
        stride: 1,
        m: 1,
        gen_retain: 2,
    };
    let sym_a = vec![0x11u8; cfg.symbol_len];
    let sym_b = vec![0x22u8; cfg.symbol_len];
    let xor_ab = vec![0x33u8; cfg.symbol_len];

    // Recover u64::MAX - 64 via LDPC peeling at the exact representable boundary.
    let mut dec = Decoder::new(cfg).unwrap();
    dec.try_retire_below(u64::MAX - 65).unwrap();
    assert_eq!(
        dec.try_ingest_source(u64::MAX - 65, &sym_a),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        dec.try_ingest_ldpc_repair(
            RepairHeader {
                repair_index: 0,
                window_base: u64::MAX - 65,
                window_span: 2,
            },
            &xor_ab,
        ),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(dec.get(u64::MAX - 64), Some(&sym_b[..]));
    assert_eq!(
        dec.drain_recovered().collect::<Vec<_>>(),
        vec![u64::MAX - 64]
    );
    assert_eq!(dec.try_residual_deficiency(), Ok(0));

    // Reject u64::MAX - 63 across source, owned source, LDPC, and HDPC paths.
    let mut bdec = Decoder::new(cfg).unwrap();
    bdec.try_retire_below(u64::MAX - 65).unwrap();
    assert_eq!(
        bdec.try_ingest_source(u64::MAX - 64, &sym_b),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        bdec.try_ingest_source(u64::MAX - 63, &sym_a),
        Err(IngestError::IndexNotRepresentable {
            index: u64::MAX - 63,
        })
    );
    assert_eq!(
        bdec.try_ingest_source_owned(u64::MAX - 63, sym_a.clone()),
        Err(IngestError::IndexNotRepresentable {
            index: u64::MAX - 63,
        })
    );
    assert_eq!(
        bdec.try_ingest_ldpc_repair(
            RepairHeader {
                repair_index: 1,
                window_base: u64::MAX - 64,
                window_span: 2,
            },
            &xor_ab,
        ),
        Err(IngestError::IndexNotRepresentable {
            index: u64::MAX - 63,
        })
    );
    assert_eq!(
        bdec.try_ingest_hdpc_repair(
            HdpcHeader {
                gen_id: u64::MAX - 64,
                repair_local: 0,
            },
            &xor_ab,
        ),
        Err(IngestError::IndexNotRepresentable {
            index: u64::MAX - 63,
        })
    );
    assert_eq!(
        bdec.try_ingest_hdpc_repair(
            HdpcHeader {
                gen_id: u64::MAX,
                repair_local: 0,
            },
            &xor_ab,
        ),
        Err(IngestError::IndexNotRepresentable { index: u64::MAX })
    );
    assert!(!bdec.is_failed());

    // gen_id = u64::MAX - 65 with base = u64::MAX - 65, last = u64::MAX - 64 is accepted
    // while u64::MAX - 64 is unknown.
    let mut hdec = Decoder::new(cfg).unwrap();
    hdec.try_retire_below(u64::MAX - 66).unwrap();
    assert_eq!(
        hdec.try_ingest_hdpc_repair(
            HdpcHeader {
                gen_id: u64::MAX - 65,
                repair_local: 0,
            },
            &xor_ab,
        ),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        hdec.missing_in(u64::MAX - 66, u64::MAX - 63)
            .collect::<Vec<_>>(),
        vec![u64::MAX - 66, u64::MAX - 65, u64::MAX - 64]
    );
}

#[test]
fn bitmap_alignment_boundaries_across_retirements_and_recovery() {
    let cfg = Config {
        symbol_len: 16,
        window: 8,
        dc: 2,
        gen_k: 8,
        stride: 4,
        m: 4,
        gen_retain: 3,
    };
    let limits = ReceiverLimits {
        max_live_vars: 13,
        max_repair_span: 64,
        max_pending_checks: 64,
        pool_capacity: Some(8),
    };
    let (sources, _ldpc, hdpc) = encode_all(cfg, 84, 0, 0x7777);
    let mut dec = Decoder::with_limits(cfg, limits).unwrap();

    // Straddle the 63/64 bitmap word boundary inside [60, 73) (span == 13).
    dec.try_retire_below(60).unwrap();
    let lost_first = [62u64, 63, 64, 65];
    for idx in 60..73u64 {
        if !lost_first.contains(&idx) {
            assert_eq!(
                dec.try_ingest_source(idx, &sources[idx as usize]),
                Ok(IngestOutcome::Accepted)
            );
        }
    }
    assert_eq!(dec.missing_in(60, 73).collect::<Vec<_>>(), lost_first);
    assert_eq!(dec.missing_in(63, 65).collect::<Vec<_>>(), vec![63, 64]);

    // Logical max_live_vars=13 rejects index 73 even though aligned bitmap spans 128.
    assert_eq!(
        dec.try_ingest_source(73, &sources[73]),
        Err(IngestError::LiveSpanExceeded {
            index: 73,
            required: 14,
            limit: 13,
        })
    );

    // Recover 62..=65 via gen 15 ([60, 68)).
    for (h, payload) in hdpc.iter().filter(|(h, _)| h.gen_id == 15) {
        assert_eq!(
            dec.try_ingest_hdpc_repair(*h, payload),
            Ok(IngestOutcome::Accepted)
        );
    }
    let mut rec: Vec<u64> = dec.drain_recovered().collect();
    rec.sort_unstable();
    assert_eq!(rec, lost_first);
    for idx in lost_first {
        assert_eq!(dec.get(idx), Some(&sources[idx as usize][..]));
    }
    assert_eq!(dec.try_residual_deficiency(), Ok(0));

    // Retire exact 64 boundary, then partial word 65.
    dec.try_retire_below(64).unwrap();
    dec.try_retire_below(65).unwrap();
    for idx in [73u64, 74, 77] {
        assert_eq!(
            dec.try_ingest_source(idx, &sources[idx as usize]),
            Ok(IngestOutcome::Accepted)
        );
    }
    assert_eq!(dec.missing_in(65, 78).collect::<Vec<_>>(), vec![75, 76]);
    assert_eq!(
        dec.try_ingest_source(78, &sources[78]),
        Err(IngestError::LiveSpanExceeded {
            index: 78,
            required: 14,
            limit: 13,
        })
    );

    // Retire to 72 (dropping 65..72), leaving 75..=76 missing inside gen 18 ([72, 80)),
    // then admit 78, 79 and recover 75, 76 via HDPC gen 18.
    dec.try_retire_below(72).unwrap();
    assert_eq!(
        dec.try_ingest_source(72, &sources[72]),
        Ok(IngestOutcome::Duplicate)
    );
    for idx in [78u64, 79] {
        assert_eq!(
            dec.try_ingest_source(idx, &sources[idx as usize]),
            Ok(IngestOutcome::Accepted)
        );
    }
    assert_eq!(dec.missing_in(72, 80).collect::<Vec<_>>(), vec![75, 76]);
    for (h, payload) in hdpc.iter().filter(|(h, _)| h.gen_id == 18).take(2) {
        assert_eq!(
            dec.try_ingest_hdpc_repair(*h, payload),
            Ok(IngestOutcome::Accepted)
        );
    }
    assert_eq!(dec.try_residual_deficiency(), Ok(0));
    assert_eq!(dec.get(75), Some(&sources[75][..]));
    assert_eq!(dec.get(76), Some(&sources[76][..]));
}

#[test]
fn fast_path_missing_without_equations_and_stream_nack_edge_cases() {
    let cfg = base_cfg();
    let sources = make_sources(16, cfg.symbol_len, 0x8888);
    let mut dec = Decoder::new(cfg).unwrap();
    for idx in [0u64, 3, 6] {
        assert_eq!(
            dec.try_ingest_source(idx, &sources[idx as usize]),
            Ok(IngestOutcome::Accepted)
        );
    }
    assert_eq!(dec.try_residual_deficiency(), Ok(4));
    assert_eq!(dec.try_unresolved_indices(), Ok(&[1u64, 2, 4, 5][..]));

    // StreamSender::serve_nack on uncompleted / evicted gen emits nothing.
    let policy = SenderPolicy {
        ldpc_period: 0,
        proactive_hdpc: 2,
    };
    let mut tx = StreamSender::new(cfg, policy).unwrap();
    let mut emitted = 0usize;
    tx.serve_nack(
        RepairRequest {
            gen_id: 0,
            deficiency: 2,
        },
        |_, _| emitted += 1,
    );
    assert_eq!(emitted, 0);

    for s in &sources {
        tx.push_source(s);
        tx.emit_pending(|_, _| {});
    }
    // Gen 0 has aged out of gen_retain=2 (gens 1 and 2 overwrite slots).
    tx.serve_nack(
        RepairRequest {
            gen_id: 0,
            deficiency: 2,
        },
        |_, _| emitted += 1,
    );
    assert_eq!(emitted, 0);

    // Asking for more than remaining `m - proactive_hdpc` caps cleanly at `m - proactive_hdpc`.
    let mut served = Vec::new();
    tx.serve_nack(
        RepairRequest {
            gen_id: 2,
            deficiency: 100,
        },
        |em, _| {
            if let Emission::Hdpc(h) = em {
                served.push(h.repair_local);
            }
        },
    );
    assert_eq!(served, vec![2, 3]);

    // StreamReceiver::nacks exact RTT deadline boundary (`deadline - now == rtt_ticks`).
    let scfg = StreamConfig {
        mix: Config {
            gen_k: 4,
            stride: 4,
            m: 2,
            gen_retain: 2,
            ..cfg
        },
        ttl_ticks: 100,
        rtt_ticks: 20,
    };
    let mut rx = StreamReceiver::new(scfg).unwrap();
    // Gen 0 covers [0..4), deadline of idx 3 = 30 + 100 = 130.
    // Gen 1 covers [4..8), deadline of idx 7 = 70 + 100 = 170.
    for idx in [0u64, 1, 3, 4, 6, 7] {
        assert_eq!(
            rx.try_ingest_source(idx, &sources[idx as usize], idx * 10),
            Ok(IngestOutcome::Accepted)
        );
    }
    // Missing: 2 (gen 0) and 5 (gen 1). At now = 110: gen 0 deadline 130 - 110 == 20 == rtt_ticks.
    assert_eq!(
        rx.nacks(110),
        vec![
            RepairRequest {
                gen_id: 0,
                deficiency: 1,
            },
            RepairRequest {
                gen_id: 1,
                deficiency: 1,
            },
        ]
    );
    // At now = 111: gen 0 has 19 < 20 remaining -> only gen 1 is NACKed.
    assert_eq!(
        rx.nacks(111),
        vec![RepairRequest {
            gen_id: 1,
            deficiency: 1,
        }]
    );
}

#[test]
fn ingest_error_display_and_debug_formatters() {
    let errors = [
        IngestError::InvalidHeader,
        IngestError::LiveSpanExceeded {
            index: 1,
            required: 2,
            limit: 1,
        },
        IngestError::IndexNotRepresentable { index: u64::MAX },
        IngestError::HorizonRegressed {
            horizon: 0,
            floor: 1,
        },
        IngestError::Inconsistent,
        IngestError::DecoderFailed,
    ];
    for err in errors {
        assert!(!err.to_string().is_empty());
        assert!(!format!("{err:?}").is_empty());
    }

    let cfg = base_cfg();
    let policy = SenderPolicy {
        ldpc_period: 2,
        proactive_hdpc: 1,
    };
    let enc = Encoder::new(cfg).unwrap();
    let mut dec = Decoder::new(cfg).unwrap();
    let tx = StreamSender::new(cfg, policy).unwrap();
    let scfg = StreamConfig {
        mix: cfg,
        ttl_ticks: 40,
        rtt_ticks: 10,
    };
    let mut rx = StreamReceiver::new(scfg).unwrap();

    assert_eq!(tx.config(), cfg);
    assert_eq!(tx.policy(), policy);
    assert!(format!("{enc:?}").contains("Encoder"));
    assert!(format!("{dec:?}").contains("Decoder"));
    assert!(format!("{tx:?}").contains("StreamSender"));
    assert!(format!("{rx:?}").contains("StreamReceiver"));

    let bad_hdr = RepairHeader {
        repair_index: 0,
        window_base: 0,
        window_span: cfg.window as u32 + 1,
    };
    let zero = vec![0u8; cfg.symbol_len];
    dec.ingest_ldpc_repair(bad_hdr, &zero);
    assert!(dec.is_failed());
    dec.resolve_now();
    assert!(dec.is_failed());
    dec.retire_below(5);
    assert!(dec.is_failed());

    rx.ingest_ldpc_repair(bad_hdr, &zero);
    assert!(rx.is_failed());
    rx.reset();
    assert!(!rx.is_failed());
    rx.ingest_source_owned(u64::MAX, zero.clone(), 0);
    assert!(rx.is_failed());
    rx.advance_into(10, &mut Vec::new());
}

#[test]
fn recovered_queue_prunes_past_soft_cap_on_retire() {
    let cfg = Config {
        symbol_len: 4,
        window: 2,
        dc: 2,
        gen_k: 4,
        stride: 4,
        m: 1,
        gen_retain: 2,
    };
    let mut enc = Encoder::new(cfg).unwrap();
    let mut dec = Decoder::new(cfg).unwrap();
    let mut rng = SplitMix64::new(0x7777);
    let mut sym_a = [0u8; 4];
    let mut sym_b = [0u8; 4];
    let mut repair = [0u8; 4];

    // Recover 4_120 symbols without calling `drain_recovered()`, tripping
    // `RECOVERED_SOFT_CAP` pruning during periodic `try_retire_below`.
    for pair in 0..4_120u64 {
        for b in &mut sym_a {
            *b = (rng.next_u64() & 0xff) as u8;
        }
        for b in &mut sym_b {
            *b = (rng.next_u64() & 0xff) as u8;
        }
        let i0 = enc.push_source(&sym_a);
        let _i1 = enc.push_source(&sym_b);
        let hdr = enc.emit_ldpc_repair(&mut repair);
        dec.try_ingest_source(i0, &sym_a).unwrap();
        dec.try_ingest_ldpc_repair(hdr, &repair).unwrap();
        assert!(dec.is_known(i0 + 1));
        if pair >= 8 && pair.is_multiple_of(8) {
            dec.try_retire_below((pair - 4) * 2).unwrap();
        }
    }
    dec.try_retire_below(8_240).unwrap();
    assert_eq!(dec.drain_recovered().count(), 0);
}

#[test]
fn stream_receiver_timing_interpolation_and_nack_deficit_cap() {
    let cfg = Config {
        symbol_len: 16,
        window: 4,
        dc: 2,
        gen_k: 4,
        stride: 4,
        m: 2,
        gen_retain: 2,
    };
    let (sources, _ldpc, hdpc) = encode_all(cfg, 12, 0, 0x8888);
    let scfg = StreamConfig {
        mix: cfg,
        ttl_ticks: 100,
        rtt_ticks: 10,
    };

    // Equal-tick endpoint branch (`dt == 0`) in timing estimator.
    let mut rx_eq = StreamReceiver::new(scfg).unwrap();
    assert_eq!(
        rx_eq.try_ingest_source(5, &sources[5], 50),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        rx_eq.try_ingest_source(10, &sources[10], 50),
        Ok(IngestOutcome::Accepted)
    );
    assert!(!rx_eq.nacks(60).is_empty());

    // Extrapolating `index < li` and out-of-order lower index updating `self.lo`.
    let mut rx_ext = StreamReceiver::new(scfg).unwrap();
    assert_eq!(
        rx_ext.try_ingest_source(5, &sources[5], 50),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(
        rx_ext.try_ingest_source(10, &sources[10], 100),
        Ok(IngestOutcome::Accepted)
    );
    assert!(!rx_ext.nacks(60).is_empty());
    assert_eq!(
        rx_ext.try_ingest_source(2, &sources[2], 20),
        Ok(IngestOutcome::Accepted)
    );

    // Multi-generation NACK flush stops early once total algebraic `deficit` is satisfied.
    let mut rx_cap = StreamReceiver::new(scfg).unwrap();
    for idx in [2u64, 3, 5, 6, 7] {
        assert_eq!(
            rx_cap.try_ingest_source(idx, &sources[idx as usize], idx * 10),
            Ok(IngestOutcome::Accepted)
        );
    }
    // Missing: {0, 1} in gen 0, {4} in gen 1; hdpc[0] gives rank 1 over gen 0 -> deficit = 2.
    assert_eq!(
        rx_cap.try_ingest_hdpc_repair(hdpc[0].0, &hdpc[0].1),
        Ok(IngestOutcome::Accepted)
    );
    assert_eq!(rx_cap.try_residual_deficiency(), Ok(2));
    assert_eq!(
        rx_cap.nacks(40),
        vec![RepairRequest {
            gen_id: 0,
            deficiency: 2,
        }]
    );
}

#[cfg(feature = "internals")]
#[test]
fn internals_hdpc_store_and_ldpc_decoder_coverage() {
    use mix_dpc::internals::hdpc::HdpcRowStore;
    use mix_dpc::internals::ldpc::LdpcDecoder;

    let sym = vec![0x5Au8; 16];
    let mut store = HdpcRowStore::new(4, 4, 2, 16, None).unwrap();
    assert_eq!(store.gen_k(), 4);
    assert_eq!(store.stride(), 4);
    assert_eq!(store.m(), 2);
    assert_eq!(store.symbol_len(), 16);
    assert!(store.pool_capacity() >= 8);
    assert_eq!(store.push(0, 0, &sym), IngestOutcome::Accepted);
    assert_eq!(store.push(5, 0, &sym), IngestOutcome::Accepted);
    assert_eq!(store.push(u64::MAX, 0, &sym), IngestOutcome::Accepted);
    assert!(format!("{store:?}").contains("HdpcRowStore"));

    for row in store.rows() {
        assert!(!row.is_spent());
        assert_eq!(row.remaining(), 4);
        assert!(format!("{row:?}").contains("HdpcRow"));
    }

    // Exercise `base < lo` (gen 0), `base >= hi` (gen 5), and `gen_id = u64::MAX` overflow.
    store.reduce(4, 8, |_| None).unwrap();
    assert_eq!(store.eligible_rows(4, 8).count(), 0);
    store.retire_below(16);

    // Exercise `LdpcDecoder` spare pool recycling via `push_source_owned` + `push_source`,
    // plus unpooled `pool_capacity: Some(0)`.
    let limits = ReceiverLimits {
        max_live_vars: 16,
        max_repair_span: 16,
        max_pending_checks: 16,
        pool_capacity: Some(2),
    };
    let mut dec = LdpcDecoder::new(16, 4, 2, limits).unwrap();
    dec.retire_below(2).unwrap();
    assert_eq!(
        dec.push_source_owned(0, sym.clone()),
        Ok(IngestOutcome::Retired)
    );
    assert_eq!(dec.push_source(2, &sym), Ok(IngestOutcome::Accepted));
    assert!(dec.take_recycled().is_none());

    let no_pool_limits = ReceiverLimits {
        pool_capacity: Some(0),
        ..limits
    };
    let mut unpooled = LdpcDecoder::new(16, 4, 2, no_pool_limits).unwrap();
    unpooled.retire_below(2).unwrap();
    assert_eq!(
        unpooled.push_source_owned(0, sym.clone()),
        Ok(IngestOutcome::Retired)
    );
    assert!(unpooled.take_recycled().is_none());
}
