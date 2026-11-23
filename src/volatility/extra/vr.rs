use std::fmt::Display;

use super::common::{collect, EPSILON};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Volatility Ratio (VR): the current true range divided by a bias-corrected Wilder ATR.
///
/// The true range is `high - low` on the first bar and the usual
/// `max(high - low, |high - prev close|, |low - prev close|)` after it. The ATR is seeded
/// with the first true range, then `raw = (raw * (period - 1) + tr) / period`; it is
/// divided by `1 - (1 - 1/period)^n` (counting the first bar) while that weight is above
/// `1e-10`. As in the source, the first bar's ratio is therefore `1 / period`. Above 1
/// means a bar wider than the recent average. An ATR of 0 gives NaN.
///
/// Warm-up: a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `vr`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct VolatilityRatio {
    period: usize,
    raw: f64,
    e: f64,
    prev_close: f64,
    count: usize,
    value: f64,
}

/// Short name for [`VolatilityRatio`].
pub type VR = VolatilityRatio;

impl VolatilityRatio {
    /// Default ATR period.
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self { period, raw: 0.0, e: 1.0, prev_close: f64::NAN, count: 0, value: f64::NAN })
    }

    /// Current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// A bar with a non-finite high, low or close gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        let [out] = collect(bars.iter().map(|b| {
            Self::usable(b).then(|| {
                ind.update_bar(b);
                [ind.value]
            })
        }));
        Ok(out)
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Default for VolatilityRatio {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for VolatilityRatio {
    fn name(&self) -> &str {
        "VR"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.period).expect("parameters were validated");
    }
}

impl BarIndicator for VolatilityRatio {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let hl = bar.high - bar.low;
        let tr = if self.prev_close.is_finite() {
            hl.max((bar.high - self.prev_close).abs()).max((bar.low - self.prev_close).abs())
        } else {
            hl
        };
        self.prev_close = bar.close;
        let p = self.period as f64;
        self.raw = if self.count == 0 { tr } else { (self.raw * (p - 1.0) + tr) / p };
        self.count += 1;
        self.e *= 1.0 - 1.0 / p;
        let denom = 1.0 - self.e;
        let atr = if self.e > EPSILON && denom != 0.0 { self.raw / denom } else { self.raw };
        let ratio = if atr.is_finite() && atr != 0.0 { tr / atr } else { f64::NAN };
        self.value = if ratio.is_finite() { ratio } else { f64::NAN };
    }
}

impl Display for VolatilityRatio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VR({})", self.period)
    }
}
