use std::fmt::Display;

use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};

/// Market Facilitation Index (MARKETFI), Bill Williams.
///
/// The bar's range divided by its volume, `(high - low) / volume`: how much price movement
/// each traded unit bought. A bar with zero volume gives 0 (no market activity).
///
/// No warm-up; each bar stands alone.
///
/// Ported from mihakralj/pinescript (MIT), indicator `marketfi`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct MarketFacilitationIndex {
    value: f64,
    count: usize,
}

/// Short name for [`MarketFacilitationIndex`].
pub type MARKETFI = MarketFacilitationIndex;

impl MarketFacilitationIndex {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { value: f64::NAN, count: 0 })
    }

    /// Current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// One value per bar. A bar with a non-finite high, low or volume gives NaN at that
    /// position.
    pub fn compute_bars(bars: &[Bar]) -> Vec<f64> {
        let mut ind = Self { value: f64::NAN, count: 0 };
        bars.iter()
            .map(|b| {
                if Self::usable(b) {
                    ind.update_bar(b);
                    ind.value
                } else {
                    f64::NAN
                }
            })
            .collect()
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.volume.is_finite()
    }
}

impl Default for MarketFacilitationIndex {
    fn default() -> Self {
        Self { value: f64::NAN, count: 0 }
    }
}

impl Indicator for MarketFacilitationIndex {
    fn name(&self) -> &str {
        "MARKETFI"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for MarketFacilitationIndex {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        self.count += 1;
        self.value = if bar.volume == 0.0 { 0.0 } else { (bar.high - bar.low) / bar.volume };
    }
}

impl Display for MarketFacilitationIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MARKETFI")
    }
}
