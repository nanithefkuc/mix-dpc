//! Windowed repair-symbol encoder.

use fgraph::CheckId;
use fgraph::degree::Constant;
use fgraph::generate::{NeighborBuf, NeighborGen, WindowedUniform};
use fgraph::weight::Unit;

use super::window::SourceWindow;
use super::{MAX_DC, RepairHeader};
use crate::error::ConfigError;
use crate::internals::symbol::xor_into;
use crate::rng::NEIGHBOR_DOMAIN;

/// Generates repair symbols over a sliding window of source symbols.
///
/// The caller feeds each source symbol via [`push_source`](Self::push_source)
/// (the systematic symbol is transmitted separately, unchanged) and emits repair
/// symbols on demand via [`emit_repair`](Self::emit_repair).
pub struct LdpcEncoder {
    symbol_len: usize,
    dc: usize,
    window: SourceWindow,
    neighbors: NeighborBuf<Unit>,
    next_repair: u64,
}

impl LdpcEncoder {
    /// `window` is the width `W` in symbols; `dc` is the check degree.
    pub fn new(symbol_len: usize, window: usize, dc: usize) -> Result<Self, ConfigError> {
        if symbol_len == 0 {
            return Err(ConfigError::ZeroSymbolLen);
        }
        if window == 0 {
            return Err(ConfigError::ZeroWindowWidth);
        }
        if dc == 0 || dc > MAX_DC {
            return Err(ConfigError::CheckDegreeOutOfRange { dc, max: MAX_DC });
        }
        Ok(Self {
            symbol_len,
            dc,
            window: SourceWindow::new(symbol_len, window),
            neighbors: NeighborBuf::with_capacity(dc),
            next_repair: 0,
        })
    }

    /// Record the next source symbol; returns the absolute index assigned to it.
    pub fn push_source(&mut self, data: &[u8]) -> u64 {
        let index = self.window.pushed();
        self.window.push(data);
        index
    }

    /// Emit a repair symbol covering the current window into `out`.
    ///
    /// `out.len()` must equal `symbol_len`. Returns the header the decoder needs
    /// to reconstruct this repair's neighbor set.
    pub fn emit_repair(&mut self, out: &mut [u8]) -> RepairHeader {
        debug_assert_eq!(
            out.len(),
            self.symbol_len,
            "emit_repair: output length mismatch"
        );

        let span = self.window.len() as u32;
        let base = self.window.oldest_index();
        let repair_index = self.next_repair;
        self.next_repair += 1;

        if span == 0 {
            out.fill(0);
            return RepairHeader {
                repair_index,
                window_base: base,
                window_span: 0,
            };
        }

        // Effective degree is capped by the window content early in the stream.
        let eff = self.dc.min(span as usize);
        match Constant::new(eff as u32).and_then(|degree| {
            let generator = WindowedUniform::new(base, span, degree, NEIGHBOR_DOMAIN)?;
            generator.neighbors(CheckId::new(repair_index), &mut self.neighbors)
        }) {
            Ok(()) => {
                if let Some((&first, rest)) = self.neighbors.support().split_first() {
                    out.copy_from_slice(self.window.slot(first.get()));
                    for &var in rest {
                        xor_into(out, self.window.slot(var.get()));
                    }
                } else {
                    out.fill(0);
                }
            }
            Err(_) => {
                out.fill(0);
                debug_assert!(false, "valid non-empty window must generate neighbors");
            }
        }

        RepairHeader {
            repair_index,
            window_base: base,
            window_span: span,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{distinct_offsets, neighbor_seed};
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn windowed_uniform_matches_legacy_distinct_offsets_across_spans() {
        for dc in [1usize, 3, 8, MAX_DC] {
            for span in 1..=64u32 {
                let eff = dc.min(span as usize);
                let mut buf = NeighborBuf::with_capacity(eff);
                let mut expected = [0u32; MAX_DC];

                for base in [0u64, 1, 17, 1024] {
                    let generator = WindowedUniform::new(
                        base,
                        span,
                        Constant::new(eff as u32).unwrap(),
                        NEIGHBOR_DOMAIN,
                    )
                    .unwrap();

                    for repair_index in 0..16u64 {
                        distinct_offsets(neighbor_seed(repair_index), span, &mut expected[..eff]);
                        generator
                            .neighbors(CheckId::new(repair_index), &mut buf)
                            .unwrap();

                        let got: Vec<u64> = buf.support().iter().map(|v| v.get()).collect();
                        let want: Vec<u64> = expected[..eff]
                            .iter()
                            .map(|&o| base + u64::from(o))
                            .collect();
                        assert_eq!(
                            got, want,
                            "mismatch at dc={dc} span={span} base={base} repair={repair_index}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn empty_window_emits_zero_payload_and_zero_span_header() {
        let mut enc = LdpcEncoder::new(16, 8, 3).unwrap();
        let mut out = vec![0xAAu8; 16];
        let h0 = enc.emit_repair(&mut out);
        assert_eq!(
            h0,
            RepairHeader {
                repair_index: 0,
                window_base: 0,
                window_span: 0,
            }
        );
        assert!(out.iter().all(|&b| b == 0));

        let mut out2 = vec![0x55u8; 16];
        let h1 = enc.emit_repair(&mut out2);
        assert_eq!(
            h1,
            RepairHeader {
                repair_index: 1,
                window_base: 0,
                window_span: 0,
            }
        );
        assert!(out2.iter().all(|&b| b == 0));
    }
}
