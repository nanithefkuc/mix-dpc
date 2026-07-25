//! End-to-end Mix-DPC simulation over a Gilbert–Elliott (bursty, 4G-like)
//! erasure channel, with proactive FEC + reactive HARQ and deadline accounting.
//!
//! For each configuration it decodes the *same* channel realization twice — once
//! with the full LDPC+HDPC codec, once LDPC-only — so the HDPC's contribution is
//! the gap between the two residual-loss columns.
//!
//! Run: `cargo run --release --example sim_4g`

use mix_dpc::HdpcHeader;
use mix_dpc::RepairHeader;
use mix_dpc::codec::{Config, Decoder, Encoder};
use mix_dpc::rng::SplitMix64;

// --- channel ------------------------------------------------------------

/// Two-state Gilbert–Elliott channel. Bursts of loss in the "bad" state model
/// 4G fades/handovers.
struct Ge {
    p_gb: f64, // good -> bad
    p_bg: f64, // bad  -> good
    loss_g: f64,
    loss_b: f64,
    bad: bool,
    rng: SplitMix64,
}

impl Ge {
    fn new(pi_bad: f64, mean_burst: f64, loss_g: f64, loss_b: f64, seed: u64) -> Self {
        let p_bg = 1.0 / mean_burst;
        let p_gb = p_bg * pi_bad / (1.0 - pi_bad);
        Self {
            p_gb,
            p_bg,
            loss_g,
            loss_b,
            bad: false,
            rng: SplitMix64::new(seed),
        }
    }

    fn unit(&mut self) -> f64 {
        (self.rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Transmit one packet; `true` if dropped.
    fn drop_packet(&mut self) -> bool {
        let loss = if self.bad { self.loss_b } else { self.loss_g };
        let dropped = self.unit() < loss;
        if self.bad {
            if self.unit() < self.p_bg {
                self.bad = false;
            }
        } else if self.unit() < self.p_gb {
            self.bad = true;
        }
        dropped
    }
}

// --- pre-encoded stream -------------------------------------------------

struct Stream {
    sources: Vec<Vec<u8>>,
    /// LDPC repairs with the tick they are sent (equal to the source index they
    /// were emitted after).
    ldpc: Vec<(u64, RepairHeader, Vec<u8>)>,
    /// HDPC repairs grouped by generation: gen_id -> (complete_tick, [bytes;m]).
    hdpc: Vec<(u64, u64, Vec<Vec<u8>>)>,
}

fn encode(cfg: Config, n: usize, ldpc_period: usize) -> Stream {
    let mut enc = Encoder::new(cfg).unwrap();
    let mut rng = SplitMix64::new(0xA11CE);
    let mut sources = Vec::with_capacity(n);
    let mut ldpc = Vec::new();
    let mut hdpc = Vec::new();
    for i in 0..n {
        let mut s = vec![0u8; cfg.symbol_len];
        for b in s.iter_mut() {
            *b = (rng.next_u64() & 0xff) as u8;
        }
        enc.push_source(&s);
        sources.push(s);
        if ldpc_period > 0 && (i + 1) % ldpc_period == 0 {
            let mut r = vec![0u8; cfg.symbol_len];
            let h = enc.emit_ldpc_repair(&mut r);
            ldpc.push((i as u64, h, r));
        }
        for g in enc.take_completed_generations() {
            let reps: Vec<Vec<u8>> = (0..cfg.m)
                .filter_map(|j| enc.hdpc_repair(g, j).map(|r| r.to_vec()))
                .collect();
            hdpc.push((g, i as u64, reps));
        }
    }
    Stream {
        sources,
        ldpc,
        hdpc,
    }
}

// --- simulation ---------------------------------------------------------

#[derive(Clone, Copy)]
struct SimParams {
    n: usize,
    ttl: u64,
    owd: u64, // one-way delay
    ldpc_period: usize,
    m_proactive: usize,
    harq: bool,
}

struct Metrics {
    residual_full: f64,
    residual_ldpc_only: f64,
    in_time_full: f64,
    overhead: f64,
    p95_latency: u64,
}

/// One arriving symbol at the receiver.
enum Arr {
    Source(u64, Vec<u8>),
    Ldpc(RepairHeader, Vec<u8>),
    Hdpc(u64, usize, Vec<u8>),
}

fn simulate(cfg: Config, sp: SimParams, ge_seed: u64) -> Metrics {
    let stream = encode(cfg, sp.n, sp.ldpc_period);
    let mut ge = Ge::new(0.05, 8.0, 0.001, 0.5, ge_seed);
    let rtt = 2 * sp.owd;

    // Schedule of arrivals by tick.
    use std::collections::BTreeMap;
    let mut sched: BTreeMap<u64, Vec<Arr>> = BTreeMap::new();
    let mut repair_tx: u64 = 0;

    // Sources.
    for (i, s) in stream.sources.iter().enumerate() {
        if !ge.drop_packet() {
            sched
                .entry(i as u64 + sp.owd)
                .or_default()
                .push(Arr::Source(i as u64, s.clone()));
        }
    }
    // Proactive LDPC repairs.
    for (tick, h, r) in &stream.ldpc {
        repair_tx += 1;
        if !ge.drop_packet() {
            sched
                .entry(tick + sp.owd)
                .or_default()
                .push(Arr::Ldpc(*h, r.clone()));
        }
    }
    // Proactive HDPC repairs (first m_proactive of each generation).
    for (g, tick, reps) in &stream.hdpc {
        for (j, r) in reps.iter().take(sp.m_proactive).enumerate() {
            repair_tx += 1;
            if !ge.drop_packet() {
                sched
                    .entry(tick + sp.owd)
                    .or_default()
                    .push(Arr::Hdpc(*g, j, r.clone()));
            }
        }
    }

    let mut full = Decoder::new(cfg).unwrap();
    let mut ldpc_only = Decoder::new(cfg).unwrap();
    let mut first_known = vec![-1i64; sp.n];
    let mut first_known_ldpc = vec![-1i64; sp.n];

    // Reactive HARQ: fire once per generation when it has fully arrived.
    let gen_close: BTreeMap<u64, u64> = stream
        .hdpc
        .iter()
        .map(|(g, tick, _)| (tick + sp.owd, *g))
        .fold(BTreeMap::new(), |mut acc, (t, g)| {
            acc.insert(t, g);
            acc
        });
    let hdpc_by_gen: BTreeMap<u64, &Vec<Vec<u8>>> =
        stream.hdpc.iter().map(|(g, _, reps)| (*g, reps)).collect();

    let end = sp.n as u64 + sp.ttl + 4 * sp.owd;
    for t in 0..=end {
        if let Some(arrs) = sched.remove(&t) {
            for a in arrs {
                match a {
                    Arr::Source(i, d) => {
                        full.ingest_source(i, &d);
                        ldpc_only.ingest_source(i, &d);
                    }
                    Arr::Ldpc(h, d) => {
                        full.ingest_ldpc_repair(h, &d);
                        ldpc_only.ingest_ldpc_repair(h, &d);
                    }
                    Arr::Hdpc(g, j, d) => full.ingest_hdpc_repair(
                        HdpcHeader {
                            gen_id: g,
                            repair_local: j as u16,
                        },
                        &d,
                    ),
                }
            }
        }

        // HARQ trigger for generations that just fully arrived: request the
        // exact number of this generation's still-undetermined symbols.
        if sp.harq
            && let Some(&g) = gen_close.get(&t)
        {
            let stride = cfg.stride as u64;
            let gen_last = g * stride + cfg.gen_k as u64 - 1;
            let deadline = gen_last + sp.ttl;
            let need_g = full
                .unresolved_indices()
                .iter()
                .filter(|&&i| i / stride == g)
                .count();
            let d = need_g.min(full.residual_deficiency());
            if d > 0
                && deadline.saturating_sub(t) >= rtt
                && let Some(reps) = hdpc_by_gen.get(&g)
            {
                // Send `d` more repairs beyond the proactive ones.
                for (j, r) in reps.iter().enumerate().skip(sp.m_proactive).take(d) {
                    repair_tx += 1;
                    if !ge.drop_packet() {
                        sched
                            .entry(t + rtt)
                            .or_default()
                            .push(Arr::Hdpc(g, j, r.clone()));
                    }
                }
            }
        }
        // Record first-known ticks for both decoders.
        for (i, fk) in first_known.iter_mut().enumerate() {
            if *fk < 0 && full.is_known(i as u64) {
                *fk = t as i64;
            }
        }
        for (i, fk) in first_known_ldpc.iter_mut().enumerate() {
            if *fk < 0 && ldpc_only.is_known(i as u64) {
                *fk = t as i64;
            }
        }

        // Retire past-deadline state to keep the working set (and each solve)
        // bounded — the stream layer does this in production.
        let horizon = t.saturating_sub(sp.ttl);
        if horizon > 0 {
            full.retire_below(horizon);
            ldpc_only.retire_below(horizon);
        }
    }

    // Metrics.
    let mut residual_full = 0usize;
    let mut in_time = 0usize;
    let mut latencies = Vec::new();
    for (i, &fk) in first_known.iter().enumerate() {
        let deadline = i as i64 + sp.ttl as i64;
        match fk {
            -1 => residual_full += 1,
            t => {
                if t <= deadline {
                    in_time += 1;
                    latencies.push((t - i as i64) as u64);
                } else {
                    residual_full += 1;
                }
            }
        }
    }
    let residual_ldpc_only = first_known_ldpc.iter().filter(|&&t| t < 0).count();

    latencies.sort_unstable();
    let p95 = if latencies.is_empty() {
        0
    } else {
        latencies[(latencies.len() * 95 / 100).min(latencies.len() - 1)]
    };

    let n = sp.n as f64;
    Metrics {
        residual_full: residual_full as f64 / n,
        residual_ldpc_only: residual_ldpc_only as f64 / n,
        in_time_full: in_time as f64 / n,
        overhead: repair_tx as f64 / n,
        p95_latency: p95,
    }
}

fn avg(cfg: Config, sp: SimParams, seeds: u64) -> (f64, f64, f64, f64, u64) {
    let (mut rf, mut rl, mut it, mut ov) = (0.0, 0.0, 0.0, 0.0);
    let mut p95s = Vec::new();
    for s in 0..seeds {
        let m = simulate(cfg, sp, 0x4674_0000u64.wrapping_add(s * 0x9E37_79B9));
        rf += m.residual_full;
        rl += m.residual_ldpc_only;
        it += m.in_time_full;
        ov += m.overhead;
        p95s.push(m.p95_latency);
    }
    let f = seeds as f64;
    p95s.sort_unstable();
    (rf / f, rl / f, it / f, ov / f, p95s[p95s.len() / 2])
}

fn main() {
    let seeds = 6;
    println!("Gilbert-Elliott 4G channel: pi_bad=0.05 mean_burst=8 loss_bad=0.5");
    println!("(~2.6% mean loss, bursty)  n=3000 ttl=150 owd=20 rtt=40 symbol=1024B\n");

    // --- Study 1: geometry sweep at a fixed moderate proactive budget -------
    let base = SimParams {
        n: 3000,
        ttl: 150,
        owd: 20,
        ldpc_period: 4, // one LDPC repair per 4 sources (~25% proactive)
        m_proactive: 2,
        harq: true,
    };
    println!("Study 1 - geometry (ldpc_period=4, m_proactive=2):");
    println!(
        "{:>4} {:>3} {:>6} {:>7} | {:>10} {:>11} {:>9} {:>6} {:>4}",
        "dc", "W", "gen_k", "stride", "resid_full", "resid_ldpc", "in_time", "ovhd", "p95"
    );
    let geoms = [
        (2usize, 32usize, 32usize, 32usize),
        (3, 32, 32, 32),
        (4, 32, 32, 32),
        (3, 64, 32, 32),
        (3, 64, 64, 32),
        (4, 64, 64, 32),
    ];
    for (dc, w, gen_k, stride) in geoms {
        let cfg = Config {
            symbol_len: 1024,
            window: w,
            dc,
            gen_k,
            stride,
            m: 16,
            gen_retain: 8,
        };
        let (rf, rl, it, ov, p95) = avg(cfg, base, seeds);
        println!(
            "{:>4} {:>3} {:>6} {:>7} | {:>9.3}% {:>10.3}% {:>8.3}% {:>6.2} {:>4}",
            dc,
            w,
            gen_k,
            stride,
            100.0 * rf,
            100.0 * rl,
            100.0 * it,
            ov,
            p95
        );
    }

    // --- Study 2: minimum overhead meeting the deadline ---------------------
    // Fixed geometry (dc=3, W=64, gen_k=32); vary proactive FEC. HARQ tops up.
    println!("\nStudy 2 - overhead vs reliability (dc=3 W=64 gen_k=32 stride=32):");
    println!(
        "{:>12} {:>11} | {:>10} {:>9} {:>6} {:>4}",
        "ldpc_period", "m_proact", "resid_full", "in_time", "ovhd", "p95"
    );
    let cfg = Config {
        symbol_len: 1024,
        window: 64,
        dc: 3,
        gen_k: 32,
        stride: 32,
        m: 16,
        gen_retain: 8,
    };
    for (lp, mp) in [(0usize, 1usize), (0, 2), (8, 1), (8, 2), (4, 2), (2, 2)] {
        let sp = SimParams {
            ldpc_period: lp,
            m_proactive: mp,
            ..base
        };
        let (rf, _rl, it, ov, p95) = avg(cfg, sp, seeds);
        let lp_s = if lp == 0 {
            "none".to_string()
        } else {
            format!("1/{lp}")
        };
        println!(
            "{:>12} {:>11} | {:>9.3}% {:>8.3}% {:>6.2} {:>4}",
            lp_s,
            mp,
            100.0 * rf,
            100.0 * it,
            ov,
            p95
        );
    }

    // --- Study 3: the low-overhead regime -----------------------------------
    // Same geometry; push proactive toward zero and separate the two recovery
    // mechanisms. HARQ recovers late (owd+rtt=60) but still inside ttl=150;
    // the tight-TTL rows (ttl=70) show where HARQ's round-trip starts missing.
    println!("\nStudy 3 - low-overhead regime (dc=3 W=64 gen_k=32 stride=32):");
    println!(
        "{:>22} {:>4} | {:>10} {:>9} {:>6} {:>4}",
        "config", "ttl", "resid_full", "in_time", "ovhd", "p95"
    );
    // (label, ldpc_period, m_proactive, harq, ttl)
    let low = [
        ("no code (floor)", 0usize, 0usize, false, 150u64),
        ("1 FEC, no HARQ", 0, 1, false, 150),
        ("2 FEC, no HARQ", 0, 2, false, 150),
        ("HARQ only", 0, 0, true, 150),
        ("HARQ + 1 FEC", 0, 1, true, 150),
        ("HARQ + 2 FEC", 0, 2, true, 150),
        ("HARQ only, tight", 0, 0, true, 70),
        ("HARQ + 1 FEC, tight", 0, 1, true, 70),
        ("HARQ + 2 FEC, tight", 0, 2, true, 70),
    ];
    for (label, lp, mp, harq, ttl) in low {
        let sp = SimParams {
            ldpc_period: lp,
            m_proactive: mp,
            harq,
            ttl,
            ..base
        };
        let (rf, _rl, it, ov, p95) = avg(cfg, sp, seeds);
        println!(
            "{:>22} {:>4} | {:>9.3}% {:>8.3}% {:>6.2} {:>4}",
            label,
            ttl,
            100.0 * rf,
            100.0 * it,
            ov,
            p95
        );
    }
}
