//! XOR-only peeling decoder for the LDPC layer.
//!
//! State is keyed by absolute source/repair index so that retirement can reclaim
//! it as the window slides (see [`LdpcDecoder::retire_below`]). Those indices are
//! dense, so the state lives in [`Ring`]s — one slot per live index — rather than
//! hash maps: a lookup is a subtraction, retirement is a front drain, and
//! symbol buffers are recycled through a free pool instead of reallocated per
//! symbol. The public contract is unchanged; nothing is evicted implicitly.

use super::{MAX_DC, RepairHeader};
use crate::error::ConfigError;
use crate::internals::ring::Ring;
use crate::internals::symbol::{plan, xor_into_with_plan};
use crate::rng::{distinct_offsets, neighbor_seed};
use scrs::simd::KernelPlan;

/// A received repair reduced against currently-known neighbors.
///
/// Invariant: `reduced == XOR of the true values of every index in `unknown``.
/// When `unknown.len() == 1`, that lone source equals `reduced` and can be
/// peeled.
struct PendingRepair {
    reduced: Vec<u8>,
    unknown: Vec<u64>,
    resolved: bool,
    /// Oldest source index this repair covers; used by retirement.
    window_base: u64,
}

/// Peeling decoder for the sparse LDPC layer.
pub struct LdpcDecoder {
    symbol_len: usize,
    dc: usize,
    /// Known source symbols (received or peeled), by absolute index.
    known: Ring<Option<Vec<u8>>>,
    /// Number of occupied slots in `known`.
    known_count: usize,
    /// Pending repairs, by their (unique, monotonic) repair index.
    repairs: Ring<Option<PendingRepair>>,
    /// Number of occupied slots in `repairs`.
    repair_count: usize,
    /// Reverse adjacency: source index -> repair keys still listing it unknown.
    waiting: Ring<Vec<u64>>,
    /// Repair keys that have reached exactly one unknown neighbor.
    queue: Vec<u64>,
    /// Indices newly recovered by peeling since the last drain (cross-feed).
    recovered: Vec<u64>,
    /// Number of repairs with `!resolved && !unknown.is_empty()`.
    unresolved: usize,
    /// Retired symbol buffers, reused by the next arrival.
    pool: Vec<Vec<u8>>,
    /// Cap on pooled buffers, ~256 KiB worth. Without it, a caller that donates
    /// buffers (`push_source_owned`) never draws from the pool, so retirement
    /// would grow it without bound.
    pool_cap: usize,
    /// Retired index lists (repair unknown-sets and adjacency), reused so a
    /// steady-state repair ingest allocates nothing.
    key_pool: Vec<Vec<u64>>,
    /// SIMD backend, resolved once instead of per XOR.
    plan: KernelPlan,
}

impl LdpcDecoder {
    pub fn new(symbol_len: usize, dc: usize) -> Result<Self, ConfigError> {
        if symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        if dc == 0 || dc > MAX_DC {
            return Err(ConfigError::CheckDegreeOutOfRange { dc, max: MAX_DC });
        }
        Ok(Self {
            symbol_len,
            dc,
            known: Ring::new(),
            known_count: 0,
            repairs: Ring::new(),
            repair_count: 0,
            waiting: Ring::new(),
            queue: Vec::new(),
            recovered: Vec::new(),
            unresolved: 0,
            pool: Vec::new(),
            pool_cap: (262_144 / symbol_len).clamp(8, 256),
            key_pool: Vec::new(),
            plan: plan(),
        })
    }

    /// Take a spare index list, or make one.
    #[inline]
    fn take_keys(&mut self) -> Vec<u64> {
        let mut v = self.key_pool.pop().unwrap_or_default();
        v.clear();
        v
    }

    /// Return an index list for reuse, bounded by the same cap as the buffers.
    #[inline]
    fn recycle_keys(&mut self, mut keys: Vec<u64>) {
        if keys.capacity() > 0 && self.key_pool.len() < self.pool_cap {
            keys.clear();
            self.key_pool.push(keys);
        }
    }

    /// Return a spare symbol buffer to the pool, or drop it if the pool is full.
    #[inline]
    fn recycle(&mut self, buf: Vec<u8>) {
        if self.pool.len() < self.pool_cap {
            self.pool.push(buf);
        }
    }

    /// Take a recycled symbol buffer, if one is available.
    ///
    /// A transport receiving into caller-owned buffers pairs this with
    /// [`push_source_owned`](Self::push_source_owned) for a loop that neither
    /// copies nor allocates in steady state.
    #[inline]
    pub fn take_recycled(&mut self) -> Option<Vec<u8>> {
        self.pool.pop()
    }

    #[inline]
    pub fn is_known(&self, index: u64) -> bool {
        matches!(self.known.get(index), Some(Some(_)))
    }

    #[inline]
    pub fn get(&self, index: u64) -> Option<&[u8]> {
        self.known.get(index)?.as_deref()
    }

    /// Number of source symbols currently known (received or recovered).
    #[inline]
    pub fn known_count(&self) -> usize {
        self.known_count
    }

    /// Number of repair symbols currently retained (diagnostics / tests).
    #[inline]
    pub fn pending_repairs(&self) -> usize {
        self.repair_count
    }

    /// Move the indices peeling has recovered since the last drain into `out`,
    /// retaining this decoder's buffer capacity.
    pub fn drain_recovered_into(&mut self, out: &mut Vec<u64>) {
        out.append(&mut self.recovered);
    }

    /// Iterate unresolved repair equations as `(unknown source indices, reduced
    /// value)`. These feed the mixed residual solver with GF(2) rows.
    pub fn unresolved_equations(&self) -> impl Iterator<Item = (&[u64], &[u8])> {
        self.repairs
            .iter()
            .filter_map(|(_, slot)| slot.as_ref())
            .filter(|r| !r.resolved && !r.unknown.is_empty())
            .map(|r| (r.unknown.as_slice(), r.reduced.as_slice()))
    }

    /// Whether any repair still has unresolved unknown neighbors.
    #[inline]
    pub fn has_unresolved(&self) -> bool {
        self.unresolved > 0
    }

    /// Ingest a received source symbol at absolute `index`.
    pub fn push_source(&mut self, index: u64, data: &[u8]) {
        debug_assert_eq!(data.len(), self.symbol_len, "push_source: length mismatch");
        if self.is_known(index) {
            return;
        }
        let mut buf = self.pool.pop().unwrap_or_default();
        buf.clear();
        buf.extend_from_slice(data);
        self.apply_known(index, buf);
        self.drive_peel();
    }

    /// Ingest a source symbol whose buffer the caller already owns (residual
    /// solve output), avoiding a copy.
    pub fn push_source_owned(&mut self, index: u64, data: Vec<u8>) {
        debug_assert_eq!(data.len(), self.symbol_len, "push_source: length mismatch");
        if self.is_known(index) {
            return;
        }
        self.apply_known(index, data);
        self.drive_peel();
    }

    /// Ingest a received repair symbol and its header. Duplicate repair indices
    /// are ignored.
    pub fn push_repair(&mut self, header: RepairHeader, data: &[u8]) {
        debug_assert_eq!(data.len(), self.symbol_len, "push_repair: length mismatch");
        let key = header.repair_index;
        if matches!(self.repairs.get(key), Some(Some(_))) {
            return;
        }

        let span = header.window_span;
        let eff = self.dc.min(span as usize);
        let mut offsets = [0u32; MAX_DC];
        distinct_offsets(neighbor_seed(key), span, &mut offsets[..eff]);

        let mut reduced = self.pool.pop().unwrap_or_default();
        reduced.clear();
        reduced.extend_from_slice(data);
        let mut unknown = self.take_keys();
        for &off in &offsets[..eff] {
            let abs = header.window_base + off as u64;
            match self.get(abs) {
                Some(value) => xor_into_with_plan(self.plan, &mut reduced, value),
                None => unknown.push(abs),
            }
        }

        let ready = unknown.len() == 1;
        let repair = PendingRepair {
            reduced,
            unknown,
            resolved: false,
            window_base: header.window_base,
        };
        if self.repairs.ensure(key).is_none() {
            // The repair index is already retired; nothing to attach it to.
            self.recycle(repair.reduced);
            return;
        }
        if !repair.unknown.is_empty() {
            self.unresolved += 1;
        }
        for i in 0..repair.unknown.len() {
            let abs = repair.unknown[i];
            let spare = self.key_pool.pop();
            if let Some(list) = self.waiting.ensure(abs) {
                if list.capacity() == 0
                    && let Some(v) = spare
                {
                    *list = v;
                }
                list.push(key);
            }
        }
        if let Some(slot) = self.repairs.ensure(key) {
            *slot = Some(repair);
            self.repair_count += 1;
        }
        if ready {
            self.queue.push(key);
        }
        self.drive_peel();
    }

    /// Reclaim all state below `horizon`: known symbols, repairs whose window
    /// starts below it, and stale adjacency. Repair keys left dangling in the
    /// peel queue are tolerated by [`drive_peel`].
    pub fn retire_below(&mut self, horizon: u64) {
        let (cap, known, pool) = (self.pool_cap, &mut self.known, &mut self.pool);
        let mut dropped = 0usize;
        for buf in known.retire_below(horizon).flatten() {
            dropped += 1;
            if pool.len() < cap {
                pool.push(buf);
            }
        }
        self.known_count -= dropped;
        let mut spare: Vec<Vec<u64>> = Vec::new();
        for list in self.waiting.retire_below(horizon) {
            spare.push(list);
        }
        for list in spare {
            self.recycle_keys(list);
        }

        // Repairs are keyed by repair index, not source index, so retirement is
        // a scan over the live repairs (as it was over the map) clearing every
        // one whose window has fallen below the horizon.
        let (mut unresolved, mut count) = (self.unresolved, self.repair_count);
        let cap = self.pool_cap;
        let (pool, keys) = (&mut self.pool, &mut self.key_pool);
        for (_, slot) in self.repairs.iter_mut() {
            let Some(rep) = slot else { continue };
            if rep.window_base >= horizon {
                continue;
            }
            if !rep.resolved && !rep.unknown.is_empty() {
                unresolved -= 1;
            }
            count -= 1;
            if let Some(rep) = slot.take() {
                if pool.len() < cap {
                    pool.push(rep.reduced);
                }
                if rep.unknown.capacity() > 0 && keys.len() < cap {
                    keys.push(rep.unknown);
                }
            }
        }
        self.unresolved = unresolved;
        self.repair_count = count;
        // Drop the leading run of emptied slots so the ring follows the window.
        let mut front = self.repairs.base();
        while matches!(self.repairs.get(front), Some(None)) {
            front += 1;
        }
        for _ in self.repairs.retire_below(front) {}

        let repairs = &self.repairs;
        self.queue
            .retain(|&k| matches!(repairs.get(k), Some(Some(_))));
    }

    /// Mark `index` known with `value`, folding it out of every repair that was
    /// waiting on it. Enqueues repairs that drop to a single unknown. Does not
    /// itself drive the peel loop.
    fn apply_known(&mut self, index: u64, value: Vec<u8>) {
        let plan = self.plan;
        if self.is_known(index) {
            self.recycle(value);
            return;
        }
        if let Some(list) = self.waiting.get_mut(index) {
            let keys = std::mem::take(list);
            for &key in &keys {
                let Some(Some(rep)) = self.repairs.get_mut(key) else {
                    continue;
                };
                if rep.resolved {
                    continue;
                }
                if let Some(pos) = rep.unknown.iter().position(|&x| x == index) {
                    rep.unknown.swap_remove(pos);
                    xor_into_with_plan(plan, &mut rep.reduced, &value);
                    match rep.unknown.len() {
                        1 => self.queue.push(key),
                        0 => self.unresolved -= 1,
                        _ => {}
                    }
                }
            }
            // Hand the adjacency buffer back for reuse.
            if let Some(list) = self.waiting.get_mut(index) {
                let mut keys = keys;
                keys.clear();
                *list = keys;
            }
        }
        match self.known.ensure(index) {
            Some(slot) => {
                *slot = Some(value);
                self.known_count += 1;
            }
            // Below the retirement horizon: the symbol is no longer tracked.
            None => self.recycle(value),
        }
    }

    /// Peel every repair that has exactly one unknown neighbor, cascading.
    fn drive_peel(&mut self) {
        while let Some(key) = self.queue.pop() {
            let Some(Some(rep)) = self.repairs.get_mut(key) else {
                continue;
            };
            if rep.resolved || rep.unknown.len() != 1 {
                continue;
            }
            let index = rep.unknown[0];
            // The equation is spent once peeled: move its buffer out rather
            // than cloning it for `apply_known`.
            let value = std::mem::take(&mut rep.reduced);
            rep.resolved = true;
            self.unresolved -= 1;
            self.recovered.push(index);
            self.apply_known(index, value);
        }
    }
}
