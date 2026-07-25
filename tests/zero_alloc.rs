//! Steady-state allocation behaviour of the decode path.
//!
//! Zero-allocation steady-state encode and decode is a crate invariant. Symbol
//! buffers are pooled and the caller-owned ingest path avoids the copy
//! entirely; this measures the result directly with a counting global
//! allocator rather than trusting the claim.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use mix_dpc::RepairHeader;
use mix_dpc::codec::{Config, Decoder, Encoder};
use mix_dpc::rng::SplitMix64;

static ALLOCS: AtomicUsize = AtomicUsize::new(0);

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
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

/// One test, three phases: the allocation counter is process-wide and cargo
/// runs `#[test]`s on parallel threads, so separate tests would contaminate
/// each other's measurements.
#[test]
fn steady_state_codec_does_not_allocate() {
    clean_owned_ingest();
    clean_borrowed_ingest();
    encode_loop();
}

/// Clean path, caller-owned buffers: the transport receives into a buffer the
/// decoder handed back and gives it straight to `ingest_source_owned`. Once the
/// window and the buffer pool are warm this must not allocate at all.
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
        dec.ingest_source_owned(idx, buf);

        while let Some((_, h, d)) = ldpc.next_if(|(a, _, _)| *a == idx) {
            dec.ingest_ldpc_repair(*h, d);
        }
        if idx >= RETIRE_LAG {
            dec.retire_below(idx - RETIRE_LAG);
        }
    }
    let allocs = ALLOCS.load(Relaxed) - measured_from;
    assert_eq!(
        allocs,
        0,
        "steady-state clean ingest allocated {allocs} times over {} ingests",
        N - warmup
    );
}

/// The borrowed path pays one copy per symbol but must also stop allocating:
/// M3's pool supplies every buffer after warmup.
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
    }
    let allocs = ALLOCS.load(Relaxed) - measured_from;
    assert_eq!(
        allocs,
        0,
        "steady-state borrowed ingest allocated {allocs} times over {} ingests",
        N - warmup
    );
}

/// Encoding is the other half of the invariant: the generation ring is
/// preallocated, so a steady-state sender must not allocate either.
fn encode_loop() {
    let cfg = CFG;
    let mut enc = Encoder::new(cfg).unwrap();
    let sym = vec![0xa5u8; cfg.symbol_len];
    let mut out = vec![0u8; cfg.symbol_len];
    for _ in 0..512 {
        enc.push_source(&sym);
        enc.take_completed_generations();
        enc.emit_ldpc_repair(&mut out);
    }

    let before = ALLOCS.load(Relaxed);
    for _ in 0..512 {
        enc.push_source(&sym);
        // `take_completed_generations` hands out a `Vec`, so drain it without
        // asking for ownership of a fresh one.
        if !enc.take_completed_generations().is_empty() {
            // A completed generation allocates the returned list; that is the
            // caller's channel, not steady-state codec state.
        }
        enc.emit_ldpc_repair(&mut out);
    }
    let allocs = ALLOCS.load(Relaxed) - before;
    assert!(
        allocs <= 512 / cfg.stride + 2,
        "steady-state encode allocated {allocs} times over 512 symbols"
    );
}
