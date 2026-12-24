//! Streaming layer: retirement, NACK, deadline-aware give-up, and the sender
//! policy that answers a NACK.

use mix_dpc::codec::{Config, Encoder};
use mix_dpc::rng::SplitMix64;
use mix_dpc::stream::{
    Emission, RepairRequest, SenderPolicy, StreamConfig, StreamReceiver, StreamSender,
};
use mix_dpc::{HdpcHeader, RepairHeader};

const INT: u64 = 10; // ticks between consecutive source symbols (constant rate)

const MIX: Config = Config {
    symbol_len: 64,
    window: 16,
    dc: 3,
    gen_k: 32,
    stride: 32,
    m: 5,
    gen_retain: 4,
};

fn fill(rng: &mut SplitMix64, buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = (rng.next_u64() & 0xff) as u8;
    }
}

type Encoded = (
    Vec<Vec<u8>>,
    Vec<(RepairHeader, Vec<u8>)>,
    Vec<(u64, usize, Vec<u8>)>,
);

fn encode(cfg: Config, n: usize, rps: usize) -> Encoded {
    let mut enc = Encoder::new(cfg).unwrap();
    let mut rng = SplitMix64::new(0x5EED_5EED);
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

#[test]
fn retirement_keeps_the_window_bounded() {
    let n = 160;
    let ttl = 300;
    let cfg = StreamConfig {
        mix: MIX,
        ttl_ticks: ttl,
        rtt_ticks: 50,
    };
    let (sources, _ldpc, _hdpc) = encode(MIX, n, 1);
    let mut rx = StreamReceiver::new(cfg).unwrap();

    let mut max_active = 0;
    for (i, s) in sources.iter().enumerate() {
        let now = i as u64 * INT;
        rx.ingest_source(i as u64, s, now);
        let abandoned = rx.advance(now);
        assert!(abandoned.is_empty(), "no loss => nothing abandoned");
        let active = rx.footprint().hdpc_rows;
        max_active = max_active.max(active);
    }

    // ttl/interval ~= 30 indices ~= one generation of live state; the window
    // must not grow with the stream.
    assert!(
        max_active <= 3,
        "live generations should stay bounded, saw {max_active}"
    );
    assert!(rx.retired_below() > 0, "retirement should have advanced");

    // Drain time far past every deadline: all state reclaimed.
    let abandoned = rx.advance(n as u64 * INT + ttl + 1);
    assert!(abandoned.is_empty());
    let fp = rx.footprint();
    assert_eq!((fp.known, fp.pending_repairs, fp.hdpc_rows), (0, 0, 0));
    assert_eq!(rx.retired_below(), n as u64);
}

#[test]
fn nack_reports_exact_deficiency_then_gives_up() {
    let n = 96; // generations 0,1,2
    let ttl = 300;
    let cfg = StreamConfig {
        mix: MIX,
        ttl_ticks: ttl,
        rtt_ticks: 50,
    };
    // No LDPC repairs: gen1's rank is purely (received data + HDPC repairs),
    // so its deficiency is exactly the shortfall.
    let (sources, _ldpc, hdpc) = encode(MIX, n, 0);

    let burst = [40u64, 41, 42, 43, 44, 45]; // 6 losses inside gen1 [32,64)
    let mut rx = StreamReceiver::new(cfg).unwrap();
    for (i, s) in sources.iter().enumerate() {
        let idx = i as u64;
        if !burst.contains(&idx) {
            rx.ingest_source(idx, s, idx * INT);
        }
    }

    // gen1's last symbol is index 63 -> deadline 63*10 + 300 = 930.
    let gen1_deadline = 63 * INT + ttl;

    // Far from the deadline: NACK asks for exactly 6 (32 - 26 received).
    let now = 650;
    assert!(gen1_deadline - now >= cfg.rtt_ticks);
    let nacks = rx.nacks(now);
    assert!(
        nacks.contains(&RepairRequest {
            gen_id: 1,
            deficiency: 6
        }),
        "expected exact deficiency 6, got {nacks:?}"
    );

    // Deliver 5 HDPC repairs for gen1: deficiency drops to exactly 1.
    for (g, j, r) in hdpc.iter().filter(|(g, _, _)| *g == 1).take(5) {
        rx.ingest_hdpc_repair(
            HdpcHeader {
                gen_id: *g,
                repair_local: *j as u16,
            },
            r,
        );
    }
    assert_eq!(rx.residual_deficiency(), 1);
    assert_eq!(
        rx.nacks(now),
        vec![RepairRequest {
            gen_id: 1,
            deficiency: 1
        }]
    );

    // Too late for a round trip: no NACK is issued.
    let late = gen1_deadline - cfg.rtt_ticks + 1;
    assert!(rx.nacks(late).iter().all(|r| r.gen_id != 1));

    // Past the deadline: give up. The unrecovered burst is abandoned and the
    // generation is retired (rank 31 < 32 never completed, so nothing recovered).
    let abandoned = rx.advance(gen1_deadline + 1);
    for idx in burst {
        assert!(abandoned.contains(&idx), "index {idx} should be abandoned");
    }
    assert!(rx.nacks(gen1_deadline + 1).iter().all(|r| r.gen_id != 1));
    for idx in burst {
        assert!(!rx.is_known(idx));
    }
}

/// The HARQ loop must actually close: the receiver's exact deficiency, fed back
/// through `serve_nack`, must produce symbols that finish the recovery.
///
/// A burst that HDPC-alone cannot close with only the proactive repairs is used
/// deliberately — otherwise the NACK would be doing nothing.
#[test]
fn nacks_round_trip_through_serve_nack_into_recovery() {
    let n = 64; // generations 0 and 1
    let ttl = 600;
    let cfg = StreamConfig {
        mix: MIX,
        ttl_ticks: ttl,
        rtt_ticks: 40,
    };
    // No proactive LDPC: the burst must be closed by HDPC, and one proactive
    // HDPC repair is far short of a 4-symbol burst.
    let policy = SenderPolicy {
        ldpc_period: 0,
        proactive_hdpc: 1,
    };

    let mut tx = StreamSender::new(MIX, policy).unwrap();
    let mut rng = SplitMix64::new(0x1234_5678);
    let mut sources = Vec::with_capacity(n);
    let mut proactive: Vec<(HdpcHeader, Vec<u8>)> = Vec::new();

    for _ in 0..n {
        let mut s = vec![0u8; MIX.symbol_len];
        fill(&mut rng, &mut s);
        tx.push_source(&s);
        sources.push(s);
        tx.emit_pending(|e, payload| match e {
            Emission::Hdpc(h) => proactive.push((h, payload.to_vec())),
            Emission::Ldpc(_) => panic!("ldpc_period is 0; no LDPC repair expected"),
        });
    }
    assert_eq!(proactive.len(), 2, "one proactive repair per generation");

    // A 4-symbol burst inside generation 1.
    let burst = 40..44;
    let mut rx = StreamReceiver::new(cfg).unwrap();
    for (i, s) in sources.iter().enumerate() {
        if !burst.contains(&i) {
            rx.ingest_source(i as u64, s, i as u64 * INT);
        }
    }
    for (h, r) in &proactive {
        rx.ingest_hdpc_repair(*h, r);
    }

    // One proactive repair against a 4-symbol burst leaves a deficiency of 3.
    let now = n as u64 * INT;
    let nacks = rx.nacks(now);
    assert_eq!(
        nacks,
        vec![RepairRequest {
            gen_id: 1,
            deficiency: 3
        }],
        "expected the exact deficiency for generation 1"
    );
    for i in burst.clone() {
        assert!(!rx.is_known(i as u64), "index {i} recovered too early");
    }

    // Serve the NACK and feed the answer back.
    let mut served: Vec<(HdpcHeader, Vec<u8>)> = Vec::new();
    for req in &nacks {
        tx.serve_nack(*req, |e, payload| match e {
            Emission::Hdpc(h) => served.push((h, payload.to_vec())),
            Emission::Ldpc(_) => panic!("a NACK is answered with HDPC repairs"),
        });
    }
    assert_eq!(served.len(), 3, "sender must serve the exact deficiency");
    assert!(
        served.iter().all(|(h, _)| h.repair_local >= 1),
        "served repairs must be fresh, not the proactive one: {:?}",
        served
            .iter()
            .map(|(h, _)| h.repair_local)
            .collect::<Vec<_>>()
    );

    for (h, r) in &served {
        rx.ingest_hdpc_repair(*h, r);
    }

    for (i, s) in sources.iter().enumerate() {
        assert!(rx.is_known(i as u64), "index {i} not recovered");
        assert_eq!(rx.get(i as u64).unwrap(), &s[..], "index {i} wrong value");
    }
    assert_eq!(rx.residual_deficiency(), 0);
    assert!(rx.nacks(now).is_empty(), "nothing left to request");
}

/// Recovered indices must be reported once, in reconstruction order, and only
/// for symbols that were actually missing.
#[test]
fn drain_recovered_reports_each_repair_exactly_once() {
    let n = 64;
    let cfg = StreamConfig {
        mix: MIX,
        ttl_ticks: 600,
        rtt_ticks: 40,
    };
    let (sources, _ldpc, hdpc) = encode(MIX, n, 0);

    let lost = [41usize, 45, 50];
    let mut rx = StreamReceiver::new(cfg).unwrap();
    for (i, s) in sources.iter().enumerate() {
        if !lost.contains(&i) {
            rx.ingest_source(i as u64, s, i as u64 * INT);
        }
    }
    // Received symbols are not "recovered" — nothing was reconstructed yet.
    assert!(rx.drain_recovered().next().is_none());

    for (g, j, r) in &hdpc {
        rx.ingest_hdpc_repair(
            HdpcHeader {
                gen_id: *g,
                repair_local: *j as u16,
            },
            r,
        );
    }

    let mut got: Vec<u64> = rx.drain_recovered().collect();
    got.sort_unstable();
    assert_eq!(got, lost.iter().map(|&i| i as u64).collect::<Vec<_>>());

    // Draining is destructive: the same events must not surface twice.
    assert!(rx.drain_recovered().next().is_none());
}

#[test]
fn bounded_stream_receiver_with_limits_and_try_apis() {
    use mix_dpc::{IngestError, IngestOutcome, ReceiverLimits};

    let cfg = StreamConfig {
        mix: MIX,
        ttl_ticks: 300,
        rtt_ticks: 40,
    };
    let limits = ReceiverLimits {
        max_live_vars: 48,
        max_repair_span: 64,
        max_pending_checks: 32,
        pool_capacity: Some(16),
    };
    let mut rx = StreamReceiver::with_limits(cfg, limits).unwrap();
    assert_eq!(rx.limits(), limits);
    assert!(!rx.is_failed());
    assert_eq!(rx.retired_below(), 0);

    // Before any timing sample, advance is a no-op and produces nothing.
    let mut abandoned = Vec::with_capacity(8);
    rx.advance_into(100, &mut abandoned);
    assert!(abandoned.is_empty());

    let (sources, ldpc, hdpc) = encode(MIX, 64, 1);
    let lost = [10usize, 11, 12];
    for (i, s) in sources[..48].iter().enumerate() {
        if !lost.contains(&i) {
            let mut buf = rx
                .take_recycled()
                .unwrap_or_else(|| vec![0u8; MIX.symbol_len]);
            buf.clear();
            buf.extend_from_slice(s);
            assert_eq!(
                rx.try_ingest_source_owned(i as u64, buf, i as u64 * INT),
                Ok(IngestOutcome::Accepted)
            );
        }
    }

    // Exceeding max_live_vars=48 is rejected as a preflight error without latching failure.
    assert_eq!(
        rx.try_ingest_source(100, &sources[0], 1000),
        Err(IngestError::LiveSpanExceeded {
            index: 100,
            required: 101,
            limit: 48,
        })
    );
    assert!(!rx.is_failed());

    // Advance past index 16 deadline (16 * 10 + 300 = 460) while burst 10..=12 is unrecovered.
    rx.advance_into(461, &mut abandoned);
    assert_eq!(abandoned, vec![10, 11, 12]);
    assert!(rx.retired_below() > 12);

    // Ingesting HDPC/LDPC repairs for retired gen 0 returns Retired cleanly.
    let (g0, j0, r0) = &hdpc[0];
    assert_eq!(
        rx.try_ingest_hdpc_repair(
            HdpcHeader {
                gen_id: *g0,
                repair_local: *j0 as u16,
            },
            r0,
        ),
        Ok(IngestOutcome::Retired)
    );
    assert_eq!(
        rx.try_ingest_ldpc_repair(ldpc[0].0, &ldpc[0].1),
        Ok(IngestOutcome::Retired)
    );
    assert_eq!(rx.try_residual_deficiency(), Ok(0));
    assert_eq!(rx.try_unresolved_indices(), Ok(&[][..]));

    let mut nacks = Vec::with_capacity(4);
    rx.nacks_into(461, &mut nacks);
    assert!(nacks.is_empty());

    // After advancing the retirement horizon, sources 48..64 fit within max_live_vars = 48.
    for (offset, s) in sources[48..].iter().enumerate() {
        let i = 48 + offset;
        assert_eq!(
            rx.try_ingest_source(i as u64, s, i as u64 * INT),
            Ok(IngestOutcome::Accepted)
        );
    }
    assert_eq!(rx.try_residual_deficiency(), Ok(0));

    // Reset clears timing samples, horizons, and state while preserving limits.
    rx.reset();
    assert_eq!(rx.limits(), limits);
    assert_eq!(rx.retired_below(), 0);
    assert!(!rx.is_failed());
    assert_eq!(
        rx.try_ingest_source(0, &sources[0], 10_000),
        Ok(IngestOutcome::Accepted)
    );
    rx.advance_into(10_050, &mut abandoned);
    assert_eq!(rx.retired_below(), 0);
}

#[test]
fn wchannel_causal_gilbert_elliott_with_jitter_and_duplicates() {
    use mix_dpc::IngestOutcome;
    use std::collections::BTreeMap;
    use wchannel::InitialState;
    use wchannel::packet::{
        DeliveryParams, DeliveryQueue, DuplicationMode, JitterDist, LossModel, PacketGeParams,
    };
    use wchannel::rng::Seed;

    #[derive(Clone)]
    enum WirePacket {
        Source(u64, Vec<u8>, u64),
        Ldpc(RepairHeader, Vec<u8>),
        Hdpc(HdpcHeader, Vec<u8>),
    }

    let mix = Config {
        m: 10,
        gen_retain: 6,
        ..MIX
    };
    let n = 192usize;
    let owd = 15u64;
    let scfg = StreamConfig {
        mix,
        ttl_ticks: 400,
        rtt_ticks: 36,
    };
    let policy = SenderPolicy {
        ldpc_period: 6,
        proactive_hdpc: 2,
    };

    let mut tx = StreamSender::new(mix, policy).unwrap();
    let mut rx = StreamReceiver::new(scfg).unwrap();
    let mut rng = SplitMix64::new(0x0ACE_2026);
    let mut sources = Vec::with_capacity(n);

    let key = Seed::new(0x5743_4841).stream(0);
    let params = DeliveryParams {
        loss: LossModel::gilbert_elliott(PacketGeParams {
            pi_bad: 0.08,
            mean_bad_len: 5.0,
            loss_good: 0.005,
            loss_bad: 0.45,
        })
        .unwrap(),
        initial: InitialState::Zero,
        base_delay: owd as f64,
        jitter: 3.0,
        dist: JitterDist::Uniform,
        dup_prob: 0.25,
        dup_max_extra: 1,
        duplication: DuplicationMode::NetworkCopy,
    };
    let mut queue: DeliveryQueue<WirePacket> = DeliveryQueue::new(key, params).unwrap();

    for i in 0..n {
        let mut s = vec![0u8; mix.symbol_len];
        fill(&mut rng, &mut s);
        let send_tick = i as u64 * INT;
        let idx = tx.push_source(&s);
        sources.push(s.clone());
        queue
            .submit(WirePacket::Source(idx, s, send_tick), send_tick as f64)
            .unwrap();
        tx.emit_pending(|em, payload| {
            let pkt = match em {
                Emission::Ldpc(h) => WirePacket::Ldpc(h, payload.to_vec()),
                Emission::Hdpc(h) => WirePacket::Hdpc(h, payload.to_vec()),
            };
            queue.submit(pkt, send_tick as f64).unwrap();
        });
    }

    let mut seen_duplicate = false;
    let mut seen_recovered = 0usize;
    let mut last_nack: BTreeMap<u64, u64> = BTreeMap::new();
    let mut nacks = Vec::with_capacity(8);
    let mut abandoned = Vec::with_capacity(16);
    let mut recovered = Vec::with_capacity(16);
    let mut direct_accepted = vec![false; n];
    let mut recovered_flags = vec![false; n];
    let mut abandoned_flags = vec![false; n];

    let end_tick = n as u64 * INT + scfg.ttl_ticks + 100;
    for tick in 0..=end_tick {
        let now = tick as f64;
        queue
            .release_through(now, |arr| {
                let outcome = match arr.payload.as_ref() {
                    WirePacket::Source(idx, data, send_tick) => {
                        let res = rx.try_ingest_source(*idx, data, *send_tick);
                        if res == Ok(IngestOutcome::Accepted) {
                            direct_accepted[*idx as usize] = true;
                        }
                        res
                    }
                    WirePacket::Ldpc(h, data) => rx.try_ingest_ldpc_repair(*h, data),
                    WirePacket::Hdpc(h, data) => rx.try_ingest_hdpc_repair(*h, data),
                }
                .expect("causal network packets never fail preflight or consistency");
                if outcome == IngestOutcome::Duplicate {
                    seen_duplicate = true;
                }
            })
            .unwrap();

        recovered.clear();
        recovered.extend(rx.drain_recovered());
        for idx in recovered.iter().copied() {
            let i = idx as usize;
            assert_eq!(rx.get(idx), Some(&sources[i][..]));
            assert!(!direct_accepted[i], "received {i} must not emit recovered");
            assert!(!recovered_flags[i], "recovered {i} reported twice");
            recovered_flags[i] = true;
            seen_recovered += 1;
        }

        nacks.clear();
        rx.nacks_into(tick, &mut nacks);
        for &req in &nacks {
            let due = last_nack
                .get(&req.gen_id)
                .is_none_or(|&prev| tick.saturating_sub(prev) >= scfg.rtt_ticks);
            if due {
                last_nack.insert(req.gen_id, tick);
                let reply_send = (tick + owd) as f64;
                tx.serve_nack(req, |em, payload| {
                    if let Emission::Hdpc(h) = em {
                        queue
                            .submit(WirePacket::Hdpc(h, payload.to_vec()), reply_send)
                            .unwrap();
                    }
                });
            }
        }

        abandoned.clear();
        rx.advance_into(tick, &mut abandoned);
        for &idx in &abandoned {
            abandoned_flags[idx as usize] = true;
        }
    }

    assert!(!rx.is_failed());
    assert!(
        seen_duplicate,
        "NetworkCopy duplication should exercise Duplicate"
    );
    assert!(seen_recovered > 0, "codec should recover dropped packets");
    let retired = rx.retired_below() as usize;
    assert!(retired >= n - mix.gen_k);
    for (i, ((&d, &r), &a)) in direct_accepted[..retired]
        .iter()
        .zip(&recovered_flags[..retired])
        .zip(&abandoned_flags[..retired])
        .enumerate()
    {
        let count = u8::from(d) + u8::from(r) + u8::from(a);
        assert_eq!(
            count, 1,
            "index {i} violated received/recovered/abandoned partition"
        );
    }
}

/// Interactive prescribed-plan pilot exercising `wchannel::packet::DeliveryQueue::submit_plan`:
/// prescribes a 5-symbol burst drop in generation 1 (hitting exact `m = 5` HDPC capacity with
/// 1 proactive + 4 HARQ NACK repairs) plus a delayed duplicate copy while routing interactive
/// HARQ NACK repairs through the same causal queue without perturbing stochastic link evolution.
#[test]
fn wchannel_submit_plan_prescribed_burst_harq_recovery() {
    use mix_dpc::IngestOutcome;
    use std::collections::BTreeMap;
    use wchannel::packet::{CopyPlan, DeliveryParams, DeliveryQueue, LossModel};
    use wchannel::rng::Seed;

    enum WirePacket {
        Source(u64, Vec<u8>, u64),
        Hdpc(HdpcHeader, Vec<u8>),
    }

    let n = 96usize;
    let owd = 10u64;
    let scfg = StreamConfig {
        mix: MIX,
        ttl_ticks: 400,
        rtt_ticks: 30,
    };
    let policy = SenderPolicy {
        ldpc_period: 0,
        proactive_hdpc: 1,
    };

    let mut tx = StreamSender::new(MIX, policy).unwrap();
    let mut rx = StreamReceiver::new(scfg).unwrap();
    let mut queue: DeliveryQueue<WirePacket> = DeliveryQueue::new(
        Seed::new(0xD1C0_50B1).stream(0),
        DeliveryParams {
            loss: LossModel::None,
            base_delay: owd as f64,
            ..Default::default()
        },
    )
    .unwrap();

    let mut rng = Seed::new(0xD1C0_50B2)
        .stream(0)
        .rng(wchannel::rng::Domain::Source);
    let mut orig_sources = Vec::with_capacity(n);
    let burst = [40u64, 41, 42, 43, 44];

    for i in 0..n {
        let mut s = vec![0u8; MIX.symbol_len];
        rng.fill_bytes(&mut s);
        let send_tick = (i as u64) * INT;
        let send_time = send_tick as f64;
        let idx = tx.push_source(&s);
        orig_sources.push(s.clone());
        if burst.contains(&idx) {
            queue
                .submit_plan(
                    WirePacket::Source(idx, s, send_tick),
                    send_time,
                    &[CopyPlan::dropped(0)],
                )
                .unwrap();
        } else if idx == 35 {
            let p0 = CopyPlan::delivered(0, send_time, owd as f64).unwrap();
            let p1 = CopyPlan::delivered(1, send_time, (owd + 25) as f64).unwrap();
            queue
                .submit_plan(WirePacket::Source(idx, s, send_tick), send_time, &[p0, p1])
                .unwrap();
        } else {
            queue
                .submit(WirePacket::Source(idx, s, send_tick), send_time)
                .unwrap();
        }
        tx.emit_pending(|em, payload| {
            if let Emission::Hdpc(h) = em {
                queue
                    .submit(WirePacket::Hdpc(h, payload.to_vec()), send_time)
                    .unwrap();
            }
        });
    }

    let mut recovered = std::collections::BTreeSet::new();
    let mut seen_dup = false;
    let mut last_nack: BTreeMap<u64, u64> = BTreeMap::new();
    let mut nacks = Vec::new();
    let mut abandoned = Vec::new();

    for tick in 0..=(n as u64 * INT + 300) {
        queue
            .release_through(tick as f64, |arr| {
                let outcome = match arr.payload.as_ref() {
                    WirePacket::Source(idx, bytes, sent) => {
                        rx.try_ingest_source(*idx, bytes, *sent)
                    }
                    WirePacket::Hdpc(h, bytes) => rx.try_ingest_hdpc_repair(*h, bytes),
                }
                .expect("causal network packets never fail preflight");
                if outcome == IngestOutcome::Duplicate {
                    seen_dup = true;
                }
            })
            .unwrap();
        let newly_recovered: Vec<u64> = rx.drain_recovered().collect();
        for idx in newly_recovered {
            assert_eq!(rx.get(idx), Some(orig_sources[idx as usize].as_slice()));
            recovered.insert(idx);
        }
        nacks.clear();
        rx.nacks_into(tick, &mut nacks);
        for &req in &nacks {
            let due = last_nack
                .get(&req.gen_id)
                .is_none_or(|&prev| tick.saturating_sub(prev) >= scfg.rtt_ticks);
            if due {
                last_nack.insert(req.gen_id, tick);
                let reply_send = (tick + owd) as f64;
                tx.serve_nack(req, |em, payload| {
                    if let Emission::Hdpc(h) = em {
                        queue
                            .submit(WirePacket::Hdpc(h, payload.to_vec()), reply_send)
                            .unwrap();
                    }
                });
            }
        }
        abandoned.clear();
        rx.advance_into(tick, &mut abandoned);
        assert!(
            abandoned.is_empty(),
            "prescribed burst must fully recover via HARQ"
        );
    }

    assert!(
        seen_dup,
        "prescribed delayed duplicate must trigger Duplicate"
    );
    for &idx in &burst {
        assert!(
            recovered.contains(&idx),
            "burst index {idx} must be recovered cleanly"
        );
    }
}
