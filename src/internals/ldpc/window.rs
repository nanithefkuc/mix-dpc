//! Encoder-side sliding window: a ring buffer of the most recent source symbols.
//!
//! The sender owns all of its own source data and pushes it in index order, so
//! this window is dense and sequential — unlike the decoder, which tracks a
//! sparse set of received/recovered symbols.

use alloc::vec;
use alloc::vec::Vec;

/// Ring buffer holding the last `capacity` source symbols by absolute index.
pub struct SourceWindow {
    symbol_len: usize,
    capacity: usize,
    buf: Vec<u8>,
    /// Count of symbols pushed so far; also the index that the next push takes.
    pushed: u64,
}

impl SourceWindow {
    pub fn new(symbol_len: usize, capacity: usize) -> Self {
        Self {
            symbol_len,
            capacity,
            buf: vec![0u8; symbol_len * capacity],
            pushed: 0,
        }
    }

    /// Append the next source symbol; its absolute index is the prior `pushed`.
    pub fn push(&mut self, data: &[u8]) {
        debug_assert_eq!(data.len(), self.symbol_len, "push: symbol length mismatch");
        let slot = (self.pushed % self.capacity as u64) as usize;
        let off = slot * self.symbol_len;
        self.buf[off..off + self.symbol_len].copy_from_slice(data);
        self.pushed += 1;
    }

    /// Total symbols pushed (== index the next push will take).
    #[inline]
    pub fn pushed(&self) -> u64 {
        self.pushed
    }

    /// Number of symbols currently retained (`min(pushed, capacity)`).
    #[inline]
    pub fn len(&self) -> usize {
        self.pushed.min(self.capacity as u64) as usize
    }

    /// Absolute index of the oldest retained symbol.
    #[inline]
    pub fn oldest_index(&self) -> u64 {
        self.pushed - self.len() as u64
    }

    /// True if `index` is currently retained.
    #[allow(dead_code)]
    #[inline]
    pub fn contains(&self, index: u64) -> bool {
        index >= self.oldest_index() && index < self.pushed
    }

    /// Symbol at absolute `index`; must be currently retained.
    #[inline]
    pub fn slot(&self, index: u64) -> &[u8] {
        debug_assert!(self.contains(index), "slot {index} outside window");
        let s = (index % self.capacity as u64) as usize;
        let off = s * self.symbol_len;
        &self.buf[off..off + self.symbol_len]
    }
}
