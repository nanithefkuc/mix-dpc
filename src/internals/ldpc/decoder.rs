//! Bounded streaming XOR peeling decoder for the sparse LDPC layer.
//!
//! Wraps [`fgraph::peel::Peeler`] over `(Bits, Unit)` payloads with explicit
//! wire-record duplicate/retirement tracking, monotone base-based check
//! retirement, all-known fast-path validation, and strict logical/physical
//! span bounds via [`ReceiverLimits`].

use alloc::collections::VecDeque;
use alloc::vec;
use alloc::vec::Vec;
use core::num::NonZeroUsize;

use fgf::ops::bits::xor_assign;
use fgraph::degree::Constant;
use fgraph::generate::{NeighborBuf, NeighborGen, WindowedUniform};
use fgraph::peel::{Peeler, PoolConfig, VariableSet, VariableState};
use fgraph::residual::{ResidualScratch, ResidualView};
use fgraph::weight::{Bits, Payload, Unit};
use fgraph::{CheckId, GraphError, VarId};
use gfm::dense::Matrix;
use gfm::hybrid::Solution;

use super::{MAX_DC, RepairHeader};
use crate::codec::ReceiverLimits;
use crate::error::{ConfigError, IngestError, IngestOutcome};
use crate::internals::symbol::Gf8;

/// Domain-separation constant mixed into a repair index before seeding
/// `SplitMix64` for neighbor selection, matching the encoder wire contract.
const NEIGHBOR_DOMAIN: u64 = 0xA5A5_5A5A_C3C3_3C3C;

/// Highest source variable index representable in 64-bit word-aligned bitmaps.
const MAX_REPRESENTABLE_VAR_INDEX: u64 = u64::MAX - 64;

/// Default symbol-pool sizing constants matching `fgraph::peel::PoolConfig`.
const DEFAULT_POOL_BYTES: usize = 262_144;
const MIN_DEFAULT_POOL_ENTRIES: usize = 8;
const MAX_DEFAULT_POOL_ENTRIES: usize = 256;

/// Wire-level identity and window base of an admitted LDPC repair packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WireRecord {
    repair_index: u64,
    window_base: u64,
}

/// Physical local check entry submitted to [`Peeler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LocalCheckRecord {
    local_id: u64,
    window_base: u64,
    retired: bool,
}

/// Streaming XOR peeling decoder for the sparse LDPC layer.
#[derive(Debug)]
pub struct LdpcDecoder {
    peeler: Peeler<Bits, Unit>,
    pool_config: PoolConfig,
    symbol_len: usize,
    window: usize,
    dc: usize,
    limits: ReceiverLimits,
    low: u64,
    high: u64,
    wire_records: Vec<WireRecord>,
    local_checks: VecDeque<LocalCheckRecord>,
    next_local_check: u64,
    live_check_count: usize,
    neighbor_buf: NeighborBuf<Unit>,
    scratch_sym: Vec<u8>,
    spare_pool: Vec<Vec<u8>>,
    pool_cap: usize,
}

impl LdpcDecoder {
    /// Build a bounded sparse LDPC peeling decoder for `(symbol_len, window, dc)`
    /// under explicit `limits`.
    pub fn new(
        symbol_len: usize,
        window: usize,
        dc: usize,
        limits: ReceiverLimits,
    ) -> Result<Self, ConfigError> {
        if symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        if window == 0 {
            return Err(ConfigError::ZeroWindowWidth);
        }
        if dc == 0 || dc > MAX_DC {
            return Err(ConfigError::CheckDegreeOutOfRange { dc, max: MAX_DC });
        }
        let aligned_vars = limits.validate()?;
        let var_span = NonZeroUsize::new(aligned_vars).ok_or(ConfigError::ZeroLiveLimit {
            field: "max_live_vars",
        })?;
        let pending_span =
            NonZeroUsize::new(limits.max_pending_checks).ok_or(ConfigError::ZeroLiveLimit {
                field: "max_pending_checks",
            })?;

        let mut pool_config = PoolConfig::new(var_span, pending_span);
        if let Some(cap) = limits.pool_capacity {
            pool_config = pool_config.with_pool_capacity(cap);
        }
        let pool_cap = limits.pool_capacity.unwrap_or_else(|| {
            (DEFAULT_POOL_BYTES / symbol_len)
                .clamp(MIN_DEFAULT_POOL_ENTRIES, MAX_DEFAULT_POOL_ENTRIES)
        });

        let peeler =
            Peeler::<Bits, Unit>::new(symbol_len, pool_config).map_err(|err| match err {
                GraphError::ZeroSymbolLen | GraphError::SymbolAlignment { .. } => {
                    ConfigError::ZeroSymbolLen
                }
                _ => ConfigError::LimitNotRepresentable {
                    field: "max_live_vars",
                    value: aligned_vars,
                },
            })?;

        Ok(Self {
            peeler,
            pool_config,
            symbol_len,
            window,
            dc,
            limits,
            low: 0,
            high: 0,
            wire_records: Vec::new(),
            local_checks: VecDeque::new(),
            next_local_check: 0,
            live_check_count: 0,
            neighbor_buf: NeighborBuf::with_capacity(dc),
            scratch_sym: vec![0u8; symbol_len],
            spare_pool: Vec::new(),
            pool_cap,
        })
    }

    /// Reset all decoded state and horizons back to zero while preserving
    /// validated configuration, limits, and reusable scratch capacity.
    pub fn reset(&mut self) {
        let Ok(peeler) = Peeler::<Bits, Unit>::new(self.symbol_len, self.pool_config) else {
            unreachable!("validated symbol_len is non-zero and 1-byte aligned for Bits");
        };
        self.peeler = peeler;
        self.low = 0;
        self.high = 0;
        self.wire_records.clear();
        self.local_checks.clear();
        self.next_local_check = 0;
        self.live_check_count = 0;
        self.neighbor_buf.clear();
        self.spare_pool.clear();
    }

    /// Number of non-retired LDPC check rows held in the underlying peeler.
    #[inline]
    #[must_use]
    pub fn pending_repairs(&self) -> usize {
        self.live_check_count
    }

    /// Number of source symbols currently held (received or recovered).
    #[inline]
    #[must_use]
    pub fn known_count(&self) -> usize {
        self.peeler.known_count()
    }

    /// Whether source symbol `index` is currently known.
    #[inline]
    #[must_use]
    pub fn is_known(&self, index: u64) -> bool {
        matches!(
            self.peeler.variable_state(VarId::new(index)),
            VariableState::Known(_)
        )
    }

    /// Borrow source symbol `index`, if currently known.
    #[inline]
    #[must_use]
    pub fn get(&self, index: u64) -> Option<&[u8]> {
        match self.peeler.variable_state(VarId::new(index)) {
            VariableState::Known(value) => Some(value),
            VariableState::Unknown | VariableState::Retired => None,
        }
    }

    /// Take a recycled symbol buffer, if one is available.
    #[inline]
    pub fn take_recycled(&mut self) -> Option<Vec<u8>> {
        self.spare_pool
            .pop()
            .or_else(|| self.peeler.take_recycled())
    }

    /// Drain source indices recovered by peeling since the last drain into `out`.
    #[inline]
    pub fn drain_recovered_into(&mut self, out: &mut Vec<u64>) {
        out.extend(self.peeler.drain_recovered().map(VarId::get));
    }

    /// Number of stalled check rows with non-empty unknown support.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    #[inline]
    #[must_use]
    pub fn unresolved_count(&self) -> usize {
        self.peeler.unresolved_count()
    }

    /// Whether peeling is stalled on at least one unresolved check row.
    #[inline]
    #[must_use]
    pub fn has_unresolved(&self) -> bool {
        self.peeler.has_stalled()
    }

    /// Snapshot all currently stalled rows into `scratch` indexed over `unknowns`.
    #[inline]
    pub fn residual_into<'a>(
        &'a self,
        scratch: &'a mut ResidualScratch<Unit>,
        unknowns: &VariableSet,
    ) -> Result<ResidualView<'a, Bits, Unit>, GraphError> {
        self.peeler.residual_into(scratch, unknowns)
    }

    /// Feed uniquely determined columns from a residual `solution` back into
    /// the peeler, driving any resulting peel cascade.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    pub fn learn_determined(
        &mut self,
        scratch: &ResidualScratch<Unit>,
        solution: &Solution<Gf8>,
    ) -> Result<usize, GraphError> {
        let learned = fgraph::residual::learn_determined(&mut self.peeler, scratch, solution)?;
        for (col, &var) in scratch.columns().iter().enumerate() {
            if solution.is_determined(col) {
                self.high = self.high.max(var.get().saturating_add(1));
            }
        }
        Ok(learned)
    }

    /// Feed uniquely determined columns from a reusable `(values, determined)`
    /// pair produced by `Hybrid::solve_into` / `Hybrid::resolve_into` back into
    /// the peeler, driving any resulting peel cascade.
    pub(crate) fn learn_determined_from(
        &mut self,
        scratch: &ResidualScratch<Unit>,
        values: &Matrix<Gf8>,
        determined: &[bool],
    ) -> Result<usize, GraphError> {
        let learned =
            fgraph::residual::learn_determined_from(&mut self.peeler, scratch, values, determined)?;
        for (&var, &is_det) in scratch.columns().iter().zip(determined) {
            if is_det {
                self.high = self.high.max(var.get().saturating_add(1));
            }
        }
        Ok(learned)
    }

    /// Ingest a received source symbol at absolute `index` by copying `data`.
    pub fn push_source(&mut self, index: u64, data: &[u8]) -> Result<IngestOutcome, IngestError> {
        assert_eq!(
            data.len(),
            self.symbol_len,
            "push_source: symbol length mismatch (expected {}, got {})",
            self.symbol_len,
            data.len()
        );
        if let Some(outcome) = self.preflight_source(index)? {
            return Ok(outcome);
        }
        let prospective_high = self.check_var_span(index, index + 1)?;
        if let Some(mut buf) = self.spare_pool.pop() {
            buf.clear();
            buf.extend_from_slice(data);
            self.peeler
                .learn(VarId::new(index), buf)
                .map_err(|err| map_graph_error(err, index))?;
        } else {
            self.peeler
                .learn_copy(VarId::new(index), data)
                .map_err(|err| map_graph_error(err, index))?;
        }
        self.high = prospective_high;
        Ok(IngestOutcome::Accepted)
    }

    /// Ingest a received source symbol at absolute `index`, taking ownership of
    /// `data` without copying.
    ///
    /// Duplicate and retired symbols recycle `data` back into the buffer pool
    /// (subject to `pool_capacity`).
    pub fn push_source_owned(
        &mut self,
        index: u64,
        data: Vec<u8>,
    ) -> Result<IngestOutcome, IngestError> {
        assert_eq!(
            data.len(),
            self.symbol_len,
            "push_source_owned: symbol length mismatch (expected {}, got {})",
            self.symbol_len,
            data.len()
        );
        match self.preflight_source(index)? {
            Some(IngestOutcome::Retired) => {
                self.recycle_buf(data);
                return Ok(IngestOutcome::Retired);
            }
            Some(IngestOutcome::Duplicate) => {
                let _ = self.peeler.learn(VarId::new(index), data);
                return Ok(IngestOutcome::Duplicate);
            }
            Some(IngestOutcome::Accepted) | None => {}
        }
        let prospective_high = self.check_var_span(index, index + 1)?;
        self.peeler
            .learn(VarId::new(index), data)
            .map_err(|err| map_graph_error(err, index))?;
        self.high = prospective_high;
        Ok(IngestOutcome::Accepted)
    }

    /// Ingest a received LDPC repair symbol and its wire header.
    #[cfg_attr(not(feature = "internals"), allow(dead_code))]
    pub fn push_repair(
        &mut self,
        header: RepairHeader,
        data: &[u8],
    ) -> Result<IngestOutcome, IngestError> {
        self.push_repair_status(header, data)
            .map(|(outcome, _)| outcome)
    }

    /// Ingest a received LDPC repair symbol, also reporting whether a new
    /// unresolved check row was actually pushed into the peeler (`true`) or the
    /// repair was duplicate, retired, empty-span, or already all-known (`false`).
    pub(crate) fn push_repair_status(
        &mut self,
        header: RepairHeader,
        data: &[u8],
    ) -> Result<(IngestOutcome, bool), IngestError> {
        assert_eq!(
            data.len(),
            self.symbol_len,
            "push_repair: symbol length mismatch (expected {}, got {})",
            self.symbol_len,
            data.len()
        );
        if !usize::try_from(header.window_span).is_ok_and(|span| span <= self.window) {
            return Err(IngestError::InvalidHeader);
        }
        let window_end = header
            .window_base
            .checked_add(u64::from(header.window_span))
            .ok_or(IngestError::InvalidHeader)?;
        if header.window_span > 0 && window_end - 1 > MAX_REPRESENTABLE_VAR_INDEX {
            return Err(IngestError::IndexNotRepresentable {
                index: window_end - 1,
            });
        }

        let wire_pos = match self
            .wire_records
            .binary_search_by_key(&header.repair_index, |rec| rec.repair_index)
        {
            Ok(_) => return Ok((IngestOutcome::Duplicate, false)),
            Err(pos) => pos,
        };

        if header.window_base < self.low {
            return Ok((IngestOutcome::Retired, false));
        }

        self.check_wire_span(header.repair_index)?;

        if header.window_span == 0 {
            if !Bits::is_zero(data) {
                return Err(IngestError::Inconsistent);
            }
            self.wire_records.insert(
                wire_pos,
                WireRecord {
                    repair_index: header.repair_index,
                    window_base: header.window_base,
                },
            );
            return Ok((IngestOutcome::Accepted, false));
        }

        let prospective_high = self.check_var_span(window_end - 1, window_end)?;

        let eff = u32::try_from(self.dc)
            .unwrap_or(u32::MAX)
            .min(header.window_span);
        let degree = Constant::new(eff).map_err(|_| IngestError::InvalidHeader)?;
        let generator = WindowedUniform::new(
            header.window_base,
            header.window_span,
            degree,
            NEIGHBOR_DOMAIN,
        )
        .map_err(|_| IngestError::InvalidHeader)?;
        self.neighbor_buf.clear();
        generator
            .neighbors(CheckId::new(header.repair_index), &mut self.neighbor_buf)
            .map_err(|_| IngestError::InvalidHeader)?;

        self.scratch_sym.copy_from_slice(data);
        let mut all_known = true;
        for &var in self.neighbor_buf.support() {
            match self.peeler.variable_state(var) {
                VariableState::Known(val) => xor_assign(&mut self.scratch_sym, val),
                VariableState::Unknown | VariableState::Retired => {
                    all_known = false;
                    break;
                }
            }
        }
        if all_known {
            if !Bits::is_zero(&self.scratch_sym) {
                return Err(IngestError::Inconsistent);
            }
            self.wire_records.insert(
                wire_pos,
                WireRecord {
                    repair_index: header.repair_index,
                    window_base: header.window_base,
                },
            );
            self.high = prospective_high;
            return Ok((IngestOutcome::Accepted, false));
        }

        let local_id = self.next_local_check;
        let required_checks = (local_id - self.front_local_id()).checked_add(1).ok_or(
            IngestError::IndexNotRepresentable {
                index: header.repair_index,
            },
        )?;
        if required_checks > self.limits.max_pending_checks as u64 {
            return Err(IngestError::LiveSpanExceeded {
                index: header.repair_index,
                required: required_checks,
                limit: self.limits.max_pending_checks,
            });
        }
        let next_local = local_id
            .checked_add(1)
            .ok_or(IngestError::IndexNotRepresentable {
                index: header.repair_index,
            })?;

        let edges = self
            .neighbor_buf
            .edges()
            .map_err(|_| IngestError::InvalidHeader)?;
        self.peeler
            .push_check(CheckId::new(local_id), edges, data)
            .map_err(|err| map_graph_error(err, header.repair_index))?;

        self.next_local_check = next_local;
        self.local_checks.push_back(LocalCheckRecord {
            local_id,
            window_base: header.window_base,
            retired: false,
        });
        self.live_check_count += 1;
        self.wire_records.insert(
            wire_pos,
            WireRecord {
                repair_index: header.repair_index,
                window_base: header.window_base,
            },
        );
        self.high = prospective_high;
        Ok((IngestOutcome::Accepted, true))
    }

    /// Reclaim all state below `horizon`: known variables, check rows whose
    /// window starts below `horizon`, and retired wire records.
    pub fn retire_below(&mut self, horizon: u64) -> Result<(), IngestError> {
        if horizon < self.low {
            return Err(IngestError::HorizonRegressed {
                horizon,
                floor: self.low,
            });
        }
        self.peeler
            .retire_below(VarId::new(horizon))
            .map_err(|err| map_graph_error(err, horizon))?;
        self.low = horizon;
        self.high = self.high.max(horizon);

        for rec in &mut self.local_checks {
            if !rec.retired && rec.window_base < horizon {
                match self.peeler.retire_check(CheckId::new(rec.local_id)) {
                    Ok(())
                    | Err(GraphError::IndexRetired { .. } | GraphError::CheckRetired { .. }) => {}
                    Err(err) => return Err(map_graph_error(err, rec.local_id)),
                }
                rec.retired = true;
                self.live_check_count -= 1;
            }
        }
        while self.local_checks.front().is_some_and(|rec| rec.retired) {
            self.local_checks.pop_front();
        }
        self.wire_records.retain(|rec| rec.window_base >= horizon);
        Ok(())
    }

    fn preflight_source(&self, index: u64) -> Result<Option<IngestOutcome>, IngestError> {
        if index > MAX_REPRESENTABLE_VAR_INDEX {
            return Err(IngestError::IndexNotRepresentable { index });
        }
        if index < self.low {
            return Ok(Some(IngestOutcome::Retired));
        }
        match self.peeler.variable_state(VarId::new(index)) {
            VariableState::Retired => Ok(Some(IngestOutcome::Retired)),
            VariableState::Known(_) => Ok(Some(IngestOutcome::Duplicate)),
            VariableState::Unknown => Ok(None),
        }
    }

    fn check_var_span(&self, index: u64, end_exclusive: u64) -> Result<u64, IngestError> {
        let prospective_high = self.high.max(end_exclusive);
        let required = prospective_high - self.low;
        if required > self.limits.max_live_vars as u64 {
            return Err(IngestError::LiveSpanExceeded {
                index,
                required,
                limit: self.limits.max_live_vars,
            });
        }
        Ok(prospective_high)
    }

    fn check_wire_span(&self, repair_index: u64) -> Result<(), IngestError> {
        let (Some(first), Some(last)) = (self.wire_records.first(), self.wire_records.last())
        else {
            return Ok(());
        };
        let lo = first.repair_index.min(repair_index);
        let hi = last.repair_index.max(repair_index);
        let required = (hi - lo)
            .checked_add(1)
            .ok_or(IngestError::IndexNotRepresentable {
                index: repair_index,
            })?;
        if required > self.limits.max_repair_span as u64 {
            return Err(IngestError::LiveSpanExceeded {
                index: repair_index,
                required,
                limit: self.limits.max_repair_span,
            });
        }
        Ok(())
    }

    #[inline]
    fn front_local_id(&self) -> u64 {
        self.local_checks
            .front()
            .map_or(self.next_local_check, |rec| rec.local_id)
    }

    #[inline]
    fn recycle_buf(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() != 0 && self.spare_pool.len() < self.pool_cap {
            buf.clear();
            self.spare_pool.push(buf);
        }
    }
}

fn map_graph_error(err: GraphError, fallback_index: u64) -> IngestError {
    match err {
        GraphError::InconsistentCheck { .. } => IngestError::Inconsistent,
        GraphError::LiveSpanExceeded {
            index,
            required,
            limit,
        } => IngestError::LiveSpanExceeded {
            index,
            required,
            limit,
        },
        GraphError::IndexNotRepresentable { index } => IngestError::IndexNotRepresentable { index },
        GraphError::HorizonRegressed { horizon, floor } => {
            IngestError::HorizonRegressed { horizon, floor }
        }
        GraphError::EmptyDomain
        | GraphError::DomainOverflow { .. }
        | GraphError::ZeroDegree
        | GraphError::DegreeExceedsDomain { .. }
        | GraphError::SampleSpanTooSmall { .. }
        | GraphError::EdgeLengthMismatch { .. }
        | GraphError::EmptySupport
        | GraphError::DuplicateVariable { .. }
        | GraphError::ZeroWeight { .. } => IngestError::InvalidHeader,
        GraphError::IndexRetired { .. } | GraphError::CheckRetired { .. } => {
            IngestError::IndexNotRepresentable {
                index: fallback_index,
            }
        }
        _ => IngestError::InvalidHeader,
    }
}

#[cfg(test)]
mod tests {
    use super::map_graph_error;
    use crate::error::IngestError;
    use fgraph::GraphError;

    #[test]
    fn map_graph_error_covers_every_arm() {
        assert_eq!(
            map_graph_error(GraphError::InconsistentCheck { check: 3 }, 99),
            IngestError::Inconsistent
        );
        assert_eq!(
            map_graph_error(
                GraphError::LiveSpanExceeded {
                    index: 4,
                    required: 5,
                    limit: 2,
                },
                99,
            ),
            IngestError::LiveSpanExceeded {
                index: 4,
                required: 5,
                limit: 2,
            }
        );
        assert_eq!(
            map_graph_error(GraphError::IndexNotRepresentable { index: 12 }, 99),
            IngestError::IndexNotRepresentable { index: 12 }
        );
        assert_eq!(
            map_graph_error(
                GraphError::HorizonRegressed {
                    horizon: 2,
                    floor: 7,
                },
                99,
            ),
            IngestError::HorizonRegressed {
                horizon: 2,
                floor: 7,
            }
        );
        assert_eq!(
            map_graph_error(GraphError::EmptyDomain, 99),
            IngestError::InvalidHeader
        );
        assert_eq!(
            map_graph_error(GraphError::ZeroWeight { var: 1 }, 99),
            IngestError::InvalidHeader
        );
        assert_eq!(
            map_graph_error(GraphError::IndexRetired { index: 0, floor: 5 }, 77,),
            IngestError::IndexNotRepresentable { index: 77 }
        );
        assert_eq!(
            map_graph_error(GraphError::CheckRetired { check: 8 }, 88),
            IngestError::IndexNotRepresentable { index: 88 }
        );
        assert_eq!(
            map_graph_error(GraphError::ZeroSymbolLen, 99),
            IngestError::InvalidHeader
        );
    }

    #[test]
    fn push_repair_status_distinguishes_all_known_from_unresolved() {
        use super::{LdpcDecoder, RepairHeader};
        use crate::codec::ReceiverLimits;
        use crate::error::{IngestError, IngestOutcome};
        use crate::internals::ldpc::LdpcEncoder;
        use alloc::vec;

        let symbol_len = 16;
        let mut enc = LdpcEncoder::new(symbol_len, 8, 2).unwrap();
        let limits = ReceiverLimits {
            max_live_vars: 32,
            max_repair_span: 32,
            max_pending_checks: 32,
            pool_capacity: Some(4),
        };
        let mut dec = LdpcDecoder::new(symbol_len, 8, 2, limits).unwrap();

        let mut empty_payload = vec![0u8; symbol_len];
        let h_empty = enc.emit_repair(&mut empty_payload);
        assert_eq!(
            dec.push_repair_status(h_empty, &empty_payload),
            Ok((IngestOutcome::Accepted, false))
        );
        assert_eq!(
            dec.push_repair_status(h_empty, &empty_payload),
            Ok((IngestOutcome::Duplicate, false))
        );

        let s0 = vec![0x11u8; symbol_len];
        let s1 = vec![0x22u8; symbol_len];
        enc.push_source(&s0);
        enc.push_source(&s1);
        let mut r_known = vec![0u8; symbol_len];
        let h_known = enc.emit_repair(&mut r_known);
        assert_eq!(dec.push_source(0, &s0), Ok(IngestOutcome::Accepted));
        assert_eq!(dec.push_source(1, &s1), Ok(IngestOutcome::Accepted));
        assert_eq!(
            dec.push_repair_status(h_known, &r_known),
            Ok((IngestOutcome::Accepted, false))
        );
        assert_eq!(dec.pending_repairs(), 0);

        let s2 = vec![0x33u8; symbol_len];
        let s3 = vec![0x44u8; symbol_len];
        enc.push_source(&s2);
        enc.push_source(&s3);
        let mut r_open = vec![0u8; symbol_len];
        let h_open = enc.emit_repair(&mut r_open);
        assert_eq!(
            dec.push_repair_status(h_open, &r_open),
            Ok((IngestOutcome::Accepted, true))
        );
        assert_eq!(dec.pending_repairs(), 1);

        let h_retired = RepairHeader {
            repair_index: 99,
            window_base: 0,
            window_span: 2,
        };
        dec.retire_below(2).unwrap();
        assert_eq!(
            dec.push_repair_status(h_retired, &r_known),
            Ok((IngestOutcome::Retired, false))
        );

        let mut bad = r_known;
        bad[0] ^= 0xff;
        let h_bad = RepairHeader {
            repair_index: 100,
            window_base: 2,
            window_span: 2,
        };
        dec.push_source(2, &s2).unwrap();
        dec.push_source(3, &s3).unwrap();
        assert_eq!(
            dec.push_repair_status(h_bad, &bad),
            Err(IngestError::Inconsistent)
        );
    }
}
