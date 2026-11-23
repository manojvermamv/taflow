use std::fmt::Display;

use super::shared2::run_bar_cols;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::core::validate::MAX_PERIOD;

/// Balance of Power with bias-corrected smoothing (BOP_COMP).
///
/// The raw balance `(close - open) / (high - low)` (0 when high equals low) is smoothed by an
/// EMA with `alpha = 2 / (smoothing + 1)`. The EMA starts on the first raw value; from the
/// second bar on it is multiplied by `1 / (1 - (1 - alpha)^n)` until `(1 - alpha)^n` falls to
/// `1e-10`. `smoothing = 0` gives the raw balance.
///
/// This differs from taflow's [`BalanceOfPower`](crate::oscillators::BalanceOfPower), which
/// is unsmoothed. No warm-up gap: there is a value from the first bar.
///
/// Ported from mihakralj/pinescript (MIT), indicator `bop`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct BalanceOfPowerCompensated {
    smoothing: usize,
    smooth: f64,
    decay: f64,
    warmup: bool,
    count: usize,
    value: f64,
}

/// Short name for [`BalanceOfPowerCompensated`].
#[allow(non_camel_case_types)]
pub type BOP_COMP = BalanceOfPowerCompensated;

impl BalanceOfPowerCompensated {
    /// Default smoothing length.
    pub const DEFAULT_SMOOTHING: usize = 14;

    /// Creates the indicator, validating every parameter. `smoothing` may be 0 (no
    /// smoothing).
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `smoothing` is
    /// above [`MAX_PERIOD`].
    pub fn new_checked(smoothing: usize) -> IndicatorResult<Self> {
        if smoothing > MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod { period: smoothing, max: MAX_PERIOD });
        }
        Ok(Self { smoothing, smooth: f64::NAN, decay: 1.0, warmup: true, count: 0, value: f64::NAN })
    }

    /// The smoothed balance (NaN before the first bar).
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
    pub fn compute_bars(bars: &[Bar], smoothing: usize) -> IndicatorResult<Vec<f64>> {
        let [out] = run_bar_cols(Self::new_checked(smoothing)?, bars, |_, b| Self::usable(b), |x| [x.value]);
        Ok(out)
    }

    fn usable(bar: &Bar) -> bool {
        bar.open.is_finite() && bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Default for BalanceOfPowerCompensated {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_SMOOTHING).expect("default parameters are valid")
    }
}

impl Indicator for BalanceOfPowerCompensated {
    fn name(&self) -> &str {
        "BOP_COMP"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.smooth = f64::NAN;
        self.decay = 1.0;
        self.warmup = true;
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl BarIndicator for BalanceOfPowerCompensated {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        self.count += 1;
        let raw = if bar.high == bar.low { 0.0 } else { (bar.close - bar.open) / (bar.high - bar.low) };
        if self.smoothing == 0 {
            self.value = raw;
            return;
        }
        if !self.smooth.is_finite() {
            self.smooth = raw;
            self.value = raw;
            return;
        }
        let alpha = 2.0 / (self.smoothing as f64 + 1.0);
        self.smooth = alpha * (raw - self.smooth) + self.smooth;
        self.value = if self.warmup {
            self.decay *= 1.0 - alpha;
            let c = if self.decay > 1e-10 { 1.0 / (1.0 - self.decay) } else { 1.0 };
            if self.decay <= 1e-10 {
                self.warmup = false;
            }
            self.smooth * c
        } else {
            self.smooth
        };
    }
}

impl Display for BalanceOfPowerCompensated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BOP_COMP({})", self.smoothing)
    }
}
