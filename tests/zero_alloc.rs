//! Steady-state allocation behaviour of the encode and decode paths.
//!
//! Zero-allocation steady-state encode and decode is a crate invariant. Symbol
//! buffers are pooled and the caller-owned ingest path avoids the copy
//! entirely; this measures the result directly with a counting global
//! allocator rather than trusting the claim.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use fgf::FiniteField;
use fgf::binary::{AES, Polynomial};
use mix_dpc::codec::{Config, Decoder, Encoder};
use mix_dpc::rng::SplitMix64;
use mix_dpc::stream::{SenderPolicy, StreamConfig, StreamReceiver, StreamSender};
use mix_dpc::{IngestOutcome, RepairHeader};

type Gf8 = FiniteField<2, 8, Polynomial<AES>>;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY:
// ALLOCATION CONTRACT
// SINCE: `alloc`, `dealloc`, and `realloc` delegate layouts, pointers, and new
//        sizes unchanged to `std::alloc::System`.
// THUS: returned allocations, reallocations, and releases satisfy the `GlobalAlloc` contract.
// THREAD SAFETY & UNWINDING
// SINCE: `ALLOCS` is a static `AtomicUsize` updated solely via lock-free
//        `fetch_add(1, Relaxed)`, and `std::alloc::System` is thread-safe.
// THUS: concurrent allocator callbacks neither race nor unwind.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        // SAFETY:
        // ALLOCATION CONTRACT
        // SINCE: `GlobalAlloc::alloc` guarantees `layout` has non-zero size.
        // THUS: delegating `layout` to `System.alloc` meets its safety preconditions.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: every pointer returned by `Counting` originated from `System`
        //        under the same caller-supplied `layout`.
        // THUS: `System.dealloc` receives a valid owned pointer and matching layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `ptr` and `layout` came from a prior `System` allocation via
        //        `Counting`, and `GlobalAlloc::realloc` guarantees `new_size > 0`.
        // THUS: `System.realloc` receives a valid pointer, matching layout, and
        //       non-zero new size.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

const N: usize = 1200;
const LDPC_PERIOD: u64 = 8;
const RETIRE_LAG: u64 = 128;

struct Stream {
    cfg: Config,
    sources: Vec<Vec<u8>>,
    ldpc: Vec<(u64, RepairHeader, Vec<u8>)>,
}

/// Reference cellular geometry, as recommended in the README.
const CFG: Config = Config {
    symbol_len: 1024,
    window: 64,
    dc: 3,
    gen_k: 32,
    stride: 32,
    m: 16,
    gen_retain: 8,
};

fn encode() -> Stream {
    let cfg = CFG;
    let mut enc = Encoder::new(cfg).unwrap();
    let mut rng = SplitMix64::new(0x5EED_5EED);
    let mut sources = Vec::with_capacity(N);
    let mut ldpc = Vec::new();
    let mut out = vec![0u8; cfg.symbol_len];
    for _ in 0..N {
        let s: Vec<u8> = (0..cfg.symbol_len)
            .map(|_| (rng.next_u64() & 0xff) as u8)
            .collect();
        let idx = enc.push_source(&s);
        sources.push(s);
        if idx.is_multiple_of(LDPC_PERIOD) {
            let h = enc.emit_ldpc_repair(&mut out);
            ldpc.push((idx, h, out.clone()));
        }
    }
    Stream { cfg, sources, ldpc }
}

/// One test, all phases: the allocation counter is process-wide and cargo
/// runs `#[test]`s on parallel threads, so separate tests would contaminate
/// each other's measurements.
#[test]
fn steady_state_codec_does_not_allocate() {
    // Warm `fgf`'s one-time backend dispatch cache before any counted interval
    // so process-isolated runs (e.g. `SIMD_BACKEND=...`) never attribute
    // one-time initialization to steady-state codec operations.
    let _ = fgf::backend_for::<Gf8>();

    clean_owned_ingest();
    clean_borrowed_ingest();
    encode_loop();
    stream_steady_state();
    the_counter_observes_a_real_allocation();
}

/// Clean path, caller-owned buffers: the transport receives into a buffer the
/// decoder handed back and gives it straight to `try_ingest_source_owned`.
/// Once the window and buffer pool are warm this must not allocate at all.
fn clean_owned_ingest() {
    let s = encode();
    let mut dec = Decoder::new(s.cfg).unwrap();
    let mut ldpc = s.ldpc.iter().peekable();

    let warmup = 512usize;
    let mut measured_from = 0usize;
    for (i, src) in s.sources.iter().enumerate() {
        let idx = i as u64;
        if i == warmup {
            measured_from = ALLOCS.load(Relaxed);
        }
        // The transport's receive buffer: recycled from the decoder when it has
        // one spare, filled by the "network", handed over.
        let mut buf = dec
            .take_recycled()
            .unwrap_or_else(|| vec![0u8; s.cfg.symbol_len]);
        buf.clear();
        buf.extend_from_slice(src);
        assert_eq!(
            dec.try_ingest_source_owned(idx, buf),
            Ok(IngestOutcome::Accepted)
        );

        while let Some((_, h, d)) = ldpc.next_if(|(a, _, _)| *a == idx) {
            assert_eq!(
                dec.try_ingest_ldpc_repair(*h, d),
                Ok(IngestOutcome::Accepted)
            );
        }
        if idx >= RETIRE_LAG {
            dec.try_retire_below(idx - RETIRE_LAG).unwrap();
        }
        assert_eq!(dec.try_residual_deficiency(), Ok(0));
        assert!(dec.drain_recovered().next().is_none());
    }
    let allocs = ALLOCS.load(Relaxed) - measured_from;
    assert!(!dec.is_failed());
    assert_eq!(
        allocs,
        0,
        "steady-state clean owned ingest allocated {allocs} times over {} ingests",
        N - warmup
    );
}

/// The borrowed legacy path pays one copy per symbol but must also stop
/// allocating once the pool is warmed.
fn clean_borrowed_ingest() {
    let s = encode();
    let mut dec = Decoder::new(s.cfg).unwrap();
    let mut ldpc = s.ldpc.iter().peekable();

    let warmup = 512usize;
    let mut measured_from = 0usize;
    for (i, src) in s.sources.iter().enumerate() {
        let idx = i as u64;
        if i == warmup {
            measured_from = ALLOCS.load(Relaxed);
        }
        dec.ingest_source(idx, src);
        while let Some((_, h, d)) = ldpc.next_if(|(a, _, _)| *a == idx) {
            dec.ingest_ldpc_repair(*h, d);
        }
        if idx >= RETIRE_LAG {
            dec.retire_below(idx - RETIRE_LAG);
        }
        assert_eq!(dec.try_residual_deficiency(), Ok(0));
        assert!(dec.drain_recovered().next().is_none());
    }
    let allocs = ALLOCS.load(Relaxed) - measured_from;
    assert!(!dec.is_failed());
    assert_eq!(
        allocs,
        0,
        "steady-state borrowed ingest allocated {allocs} times over {} ingests",
        N - warmup
    );
}

/// Encoding is the other half of the invariant: the generation ring is
/// preallocated and `drain_completed_generations` reuses caller capacity, so
/// a steady-state sender allocates nothing.
fn encode_loop() {
    let cfg = CFG;
    let mut enc = Encoder::new(cfg).unwrap();
    let sym = vec![0xa5u8; cfg.symbol_len];
    let mut out = vec![0u8; cfg.symbol_len];
    let mut completed = Vec::with_capacity(4);
    for _ in 0..512 {
        enc.push_source(&sym);
        completed.clear();
        enc.drain_completed_generations(&mut completed);
        enc.emit_ldpc_repair(&mut out);
    }

    let before = ALLOCS.load(Relaxed);
    for _ in 0..512 {
        enc.push_source(&sym);
        completed.clear();
        enc.drain_completed_generations(&mut completed);
        enc.emit_ldpc_repair(&mut out);
        black_box(&completed);
    }
    let allocs = ALLOCS.load(Relaxed) - before;
    assert_eq!(
        allocs, 0,
        "steady-state encode allocated {allocs} times over 512 symbols"
    );
}

/// Streaming sender policy (`emit_pending`) and bounded receiver (`nacks_into`,
/// `advance_into`, `try_ingest_source_owned`, `take_recycled`, `drain_recovered`,
/// `try_residual_deficiency`) must stay zero-allocation in steady state.
fn stream_steady_state() {
    let policy = SenderPolicy {
        ldpc_period: LDPC_PERIOD as usize,
        proactive_hdpc: 2,
    };
    let mut tx = StreamSender::new(CFG, policy).unwrap();
    let sym = vec![0x5au8; CFG.symbol_len];
    for _ in 0..512 {
        tx.push_source(&sym);
        tx.emit_pending(|em, payload| {
            black_box((em, payload));
        });
    }
    let before_tx = ALLOCS.load(Relaxed);
    for _ in 0..512 {
        tx.push_source(&sym);
        tx.emit_pending(|em, payload| {
            black_box((em, payload));
        });
    }
    let tx_allocs = ALLOCS.load(Relaxed) - before_tx;
    assert_eq!(
        tx_allocs, 0,
        "steady-state StreamSender::emit_pending allocated {tx_allocs} times"
    );

    let s = encode();
    let scfg = StreamConfig {
        mix: s.cfg,
        ttl_ticks: RETIRE_LAG * 10,
        rtt_ticks: 50,
    };
    let mut rx = StreamReceiver::new(scfg).unwrap();
    let mut ldpc = s.ldpc.iter().peekable();
    let mut nacks = Vec::with_capacity(8);
    let mut abandoned = Vec::with_capacity(8);

    let warmup = 512usize;
    let mut measured_from = 0usize;
    for (i, src) in s.sources.iter().enumerate() {
        let idx = i as u64;
        let now = idx * 10;
        if i == warmup {
            measured_from = ALLOCS.load(Relaxed);
        }
        let mut buf = rx
            .take_recycled()
            .unwrap_or_else(|| vec![0u8; s.cfg.symbol_len]);
        buf.clear();
        buf.extend_from_slice(src);
        assert_eq!(
            rx.try_ingest_source_owned(idx, buf, now),
            Ok(IngestOutcome::Accepted)
        );
        while let Some((_, h, d)) = ldpc.next_if(|(a, _, _)| *a == idx) {
            assert_eq!(
                rx.try_ingest_ldpc_repair(*h, d),
                Ok(IngestOutcome::Accepted)
            );
        }
        assert_eq!(rx.try_residual_deficiency(), Ok(0));
        nacks.clear();
        rx.nacks_into(now, &mut nacks);
        assert!(nacks.is_empty());
        abandoned.clear();
        rx.advance_into(now, &mut abandoned);
        assert!(abandoned.is_empty());
        assert!(rx.drain_recovered().next().is_none());
    }
    let rx_allocs = ALLOCS.load(Relaxed) - measured_from;
    assert!(!rx.is_failed());
    assert_eq!(
        rx_allocs,
        0,
        "steady-state StreamReceiver loop allocated {rx_allocs} times over {} ticks",
        N - warmup
    );
}

fn the_counter_observes_a_real_allocation() {
    let before = ALLOCS.load(Relaxed);
    let mut bytes: Vec<u8> = Vec::with_capacity(64);
    for i in 0..256u16 {
        bytes.push(black_box(i as u8));
    }
    black_box(&bytes);
    let allocs = ALLOCS.load(Relaxed) - before;
    assert!(
        allocs > 0,
        "growing Vec<u8> must increment ALLOCS; counting allocator is broken"
    );
}
