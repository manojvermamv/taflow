use std::fmt::Display;

use super::shared2::{check_min_f64, run_bar_cols};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};

/// Accumulation Swing Index (ASI), Wilder.
///
/// The running total of the Swing Index
/// `SI = 50 * (C - C1 + 0.5 (C - O) + 0.25 (C1 - O1)) / R * K / T`, where `C1`, `O1` are the
/// previous close and open, `K = max(|H - C1|, |L - C1|)`, `T` is `limit_move` and `R` is
/// Wilder's range: `|H - C1| - 0.5 |L - C1| + 0.25 |C1 - O1|` when `|H - C1|` is the largest
/// of `|H - C1|`, `|L - C1|`, `|H - L|`; `|L - C1| - 0.5 |H - C1| + 0.25 |C1 - O1|` when
/// `|L - C1|` is; otherwise `|H - L| + 0.25 |C1 - O1|`. A bar with `R = 0` adds 0.
///
/// The first bar has no previous bar and adds 0, so the output starts at 0 with no warm-up.
///
/// Ported from mihakralj/pinescript (MIT), indicator `asi`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct AccumulationSwingIndex {
    limit_move: f64,
    prev: Option<(f64, f64)>,
    acc: f64,
    value: f64,
}

/// Short name for [`AccumulationSwingIndex`].
pub type ASI = AccumulationSwingIndex;

impl AccumulationSwingIndex {
    /// Default limit move `T`.
    pub const DEFAULT_LIMIT_MOVE: f64 = 3.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `limit_move` is NaN, infinite or below 0.001.
    pub fn new_checked(limit_move: f64) -> IndicatorResult<Self> {
        check_min_f64("limit_move", limit_move, 0.001, "must be finite and >= 0.001")?;
        Ok(Self { limit_move, prev: None, acc: 0.0, value: f64::NAN })
    }

    /// The accumulated swing index (NaN before the first bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// The output has one value per bar. A bar with a non-finite open, high, low or close
    /// gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], limit_move: f64) -> IndicatorResult<Vec<f64>> {
        let [out] = run_bar_cols(Self::new_checked(limit_move)?, bars, |_, b| Self::usable(b), |x| [x.value]);
        Ok(out)
    }

    fn usable(bar: &Bar) -> bool {
        bar.open.is_finite() && bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Default for AccumulationSwingIndex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LIMIT_MOVE).expect("default parameters are valid")
    }
}

impl Indicator for AccumulationSwingIndex {
    fn name(&self) -> &str {
        "ASI"
    }

    fn initialized(&self) -> bool {
        self.prev.is_some()
    }

    fn has_inputs(&self) -> bool {
        self.prev.is_some()
    }

    fn reset(&mut self) {
        self.prev = None;
        self.acc = 0.0;
        self.value = f64::NAN;
    }
}

impl BarIndicator for AccumulationSwingIndex {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let (high, low, close, open) = (bar.high, bar.low, bar.close, bar.open);
        let mut si = 0.0;
        if let Some((pc, po)) = self.prev {
            let abs_hc = (high - pc).abs();
            let abs_lc = (low - pc).abs();
            let abs_hl = (high - low).abs();
            let abs_c1o1 = (pc - po).abs();
            let k = abs_hc.max(abs_lc);
            let r = if abs_hc >= abs_lc && abs_hc >= abs_hl {
                abs_hc - 0.5 * abs_lc + 0.25 * abs_c1o1
            } else if abs_lc >= abs_hc && abs_lc >= abs_hl {
                abs_lc - 0.5 * abs_hc + 0.25 * abs_c1o1
            } else {
                abs_hl + 0.25 * abs_c1o1
            };
            if r != 0.0 {
                let swing = (close - pc) + 0.5 * (close - open) + 0.25 * (pc - po);
                si = ((50.0 * swing) / r) * (k / self.limit_move);
            }
        }
        if !si.is_finite() {
            si = 0.0;
        }
        self.prev = Some((close, open));
        self.acc += si;
        self.value = self.acc;
    }
}

impl Display for AccumulationSwingIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ASI({})", self.limit_move)
    }
}
