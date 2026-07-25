//! Windowed repair-symbol encoder.

use super::window::SourceWindow;
use super::{MAX_DC, RepairHeader};
use crate::error::ConfigError;
use crate::internals::symbol::xor_into;
use crate::rng::{distinct_offsets, neighbor_seed};

/// Generates repair symbols over a sliding window of source symbols.
///
/// The caller feeds each source symbol via [`push_source`](Self::push_source)
/// (the systematic symbol is transmitted separately, unchanged) and emits repair
/// symbols on demand via [`emit_repair`](Self::emit_repair).
pub struct LdpcEncoder {
    symbol_len: usize,
    dc: usize,
    window: SourceWindow,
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

        for b in out.iter_mut() {
            *b = 0;
        }

        // Effective degree is capped by the window content early in the stream.
        let eff = (self.dc).min(span as usize);
        let mut offsets = [0u32; MAX_DC];
        distinct_offsets(neighbor_seed(repair_index), span, &mut offsets[..eff]);
        for &off in &offsets[..eff] {
            xor_into(out, self.window.slot(base + off as u64));
        }

        RepairHeader {
            repair_index,
            window_base: base,
            window_span: span,
        }
    }
}
