//! Peeling round-trip tests for the sparse LDPC layer.
//!
//! Peeling has two intrinsic limits that the HDPC layer addresses, so these
//! tests are careful to stay inside what pure peeling can guarantee:
//!   * coverage gaps — a lost symbol no repair happens to cover is unrecoverable
//!     by any means; we use enough repair density that every loss is covered;
//!   * stopping sets — clustered losses no repair can separate; the sparse/
//!     reorder tests space losses wider than `W` so none can form.

use super::{LdpcDecoder, LdpcEncoder, RepairHeader};
use crate::rng::SplitMix64;

fn fill(rng: &mut SplitMix64, buf: &mut [u8]) {
    for b in buf.iter_mut() {
        *b = (rng.next_u64() & 0xff) as u8;
    }
}

type Stream = (Vec<Vec<u8>>, Vec<(RepairHeader, Vec<u8>)>);

/// Encode `n` source symbols, emitting `rps` repairs after each source.
fn encode_stream(n: usize, sym: usize, w: usize, dc: usize, rps: usize) -> Stream {
    let mut rng = SplitMix64::new(0xDEAD_BEEF);
    let mut enc = LdpcEncoder::new(sym, w, dc).unwrap();
    let mut sources = Vec::with_capacity(n);
    let mut repairs = Vec::new();
    for i in 0..n {
        let mut s = vec![0u8; sym];
        fill(&mut rng, &mut s);
        let idx = enc.push_source(&s);
        assert_eq!(idx as usize, i);
        sources.push(s);
        for _ in 0..rps {
            let mut r = vec![0u8; sym];
            let h = enc.emit_repair(&mut r);
            repairs.push((h, r));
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
fn systematic_no_loss_is_passthrough() {
    let (sym, w, dc, n) = (64, 32, 3, 80);
    let (sources, _repairs) = encode_stream(n, sym, w, dc, 1);
    let mut dec = LdpcDecoder::new(sym, dc).unwrap();
    for (i, s) in sources.iter().enumerate() {
        dec.push_source(i as u64, s);
    }
    assert_full_recovery(&dec, &sources);
}

#[test]
fn peeling_recovers_sparse_losses() {
    let (sym, w, dc, n) = (64, 32, 3, 96);
    let (sources, repairs) = encode_stream(n, sym, w, dc, 3);
    let mut dec = LdpcDecoder::new(sym, dc).unwrap();

    // Isolated losses, spaced wider than W and clear of the tail.
    let lost = |i: usize| i == 20 || i == 60;
    for (i, s) in sources.iter().enumerate() {
        if !lost(i) {
            dec.push_source(i as u64, s);
        }
    }
    for (h, r) in &repairs {
        dec.push_repair(*h, r);
    }
    assert_full_recovery(&dec, &sources);
}

#[test]
fn peeling_recovers_with_reordered_delivery() {
    // Repairs arriving before the source symbols they help recover must still
    // peel once the surrounding sources land.
    let (sym, w, dc, n) = (64, 32, 3, 96);
    let (sources, repairs) = encode_stream(n, sym, w, dc, 3);
    let mut dec = LdpcDecoder::new(sym, dc).unwrap();

    let lost = |i: usize| i == 15 || i == 60;
    for (h, r) in &repairs {
        dec.push_repair(*h, r);
    }
    for (i, s) in sources.iter().enumerate() {
        if !lost(i) {
            dec.push_source(i as u64, s);
        }
    }
    assert_full_recovery(&dec, &sources);
}

#[test]
fn peeling_cascades_across_repairs() {
    // Clustered losses that require a chain: one repair isolates a symbol whose
    // recovery lets another repair isolate the next. Peelable (not a hard
    // stopping set) given sufficient repair density.
    let (sym, w, dc, n) = (32, 16, 3, 64);
    let (sources, repairs) = encode_stream(n, sym, w, dc, 3);
    let mut dec = LdpcDecoder::new(sym, dc).unwrap();

    let lost = |i: usize| i == 20 || i == 21 || i == 40;
    for (i, s) in sources.iter().enumerate() {
        if !lost(i) {
            dec.push_source(i as u64, s);
        }
    }
    for (h, r) in &repairs {
        dec.push_repair(*h, r);
    }
    assert_full_recovery(&dec, &sources);
}
