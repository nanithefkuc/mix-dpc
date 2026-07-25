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
