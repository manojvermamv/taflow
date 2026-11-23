use std::fmt::Display;

use super::shared1::{check_max, RunSum};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// DeMarker oscillator (DEM).
///
/// Sums the upward high extensions `max(0, high - prev_high)` and the downward low
/// extensions `max(0, prev_low - low)` over `period` bars; the output is
/// `sum_up / (sum_up + sum_down)`, in `[0, 1]`, or 0.5 when both sums are 0. The first bar
/// compares against itself, so both extensions start at 0.
///
/// No warm-up: while fewer than `period` bars exist, the sums cover the bars so far.
///
/// Ported from mihakralj/pinescript (MIT), indicator `dem`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct DeMarkerOscillator {
    period: usize,
    up: RunSum,
    down: RunSum,
    prev: Option<(f64, f64)>,
    value: f64,
}

/// Short name for [`DeMarkerOscillator`].
pub type DEM = DeMarkerOscillator;

impl DeMarkerOscillator {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 14;
    /// Largest accepted period.
    pub const MAX_PERIOD: usize = 5000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`Self::MAX_PERIOD`].
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_max(period, Self::MAX_PERIOD)?;
        Ok(Self { period, up: RunSum::new(period, false), down: RunSum::new(period, false), prev: None, value: f64::NAN })
    }

    /// Current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// One value per bar. A bar with a non-finite high or low gives NaN at that position and
    /// does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        Ok(bars
            .iter()
            .map(|b| {
                if Self::usable(b) {
                    ind.update_bar(b);
                    ind.value
                } else {
                    f64::NAN
                }
            })
            .collect())
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite()
    }
}

impl Default for DeMarkerOscillator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for DeMarkerOscillator {
    fn name(&self) -> &str {
        "DEM"
    }

    fn initialized(&self) -> bool {
        self.prev.is_some()
    }

    fn has_inputs(&self) -> bool {
        self.prev.is_some()
    }

    fn reset(&mut self) {
        self.up.reset();
        self.down.reset();
        self.prev = None;
        self.value = f64::NAN;
    }
}

impl BarIndicator for DeMarkerOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let (ph, pl) = self.prev.unwrap_or((bar.high, bar.low));
        self.prev = Some((bar.high, bar.low));
        self.up.push((bar.high - ph).max(0.0));
        self.down.push((pl - bar.low).max(0.0));
        let denom = self.up.sum() + self.down.sum();
        self.value = if denom.is_finite() && denom != 0.0 { self.up.sum() / denom } else { 0.5 };
    }
}

impl Display for DeMarkerOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DEM({})", self.period)
    }
}
