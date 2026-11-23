use std::fmt::Display;

use super::common::{run_bars, WindowSum};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Intraday Intensity Index (III).
///
/// Each bar's volume signed and scaled by where the close sits in the bar's range:
/// `raw = (2 * close - high - low) / (high - low) * max(volume, 1)` (0 for a bar with no
/// range). The output is either the sum of the last `period` raw values divided by `period`
/// (smoothed mode; during warm-up the sum holds fewer values but is still divided by
/// `period`, so early values are damped), or the running total of all raw values
/// (cumulative mode).
///
/// No warm-up: there is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `iii`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct IntradayIntensityIndex {
    period: usize,
    cumulative: bool,
    window: WindowSum,
    total: f64,
    smoothed: f64,
    count: usize,
}

/// Short name for [`IntradayIntensityIndex`].
pub type III = IntradayIntensityIndex;

impl IntradayIntensityIndex {
    /// Default smoothing period.
    pub const DEFAULT_PERIOD: usize = 14;
    /// Default mode: smoothed (not cumulative).
    pub const DEFAULT_CUMULATIVE: bool = false;
    /// Largest accepted period.
    pub const MAX_PERIOD: usize = 100;

    /// Creates the indicator, validating every parameter. `cumulative` selects the running
    /// total instead of the smoothed value as [`value`](Self::value).
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](Self::MAX_PERIOD) (100).
    pub fn new_checked(period: usize, cumulative: bool) -> IndicatorResult<Self> {
        if period == 0 || period > Self::MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod { period, max: Self::MAX_PERIOD });
        }
        Ok(Self { period, cumulative, window: WindowSum::new(period), total: 0.0, smoothed: f64::NAN, count: 0 })
    }

    /// The selected output: the running total in cumulative mode, else the smoothed value.
    pub fn value(&self) -> f64 {
        if self.cumulative {
            if self.count > 0 { self.total } else { f64::NAN }
        } else {
            self.smoothed
        }
    }

    /// Smoothed value (sum of the last `period` raw values divided by `period`).
    pub fn smoothed(&self) -> f64 {
        self.smoothed
    }

    /// Running total of all raw values.
    pub fn total(&self) -> f64 {
        if self.count > 0 { self.total } else { f64::NAN }
    }

    /// Batch version: runs the streaming indicator over `bars`, returning
    /// [`value`](Self::value) for each bar.
    ///
    /// A bar with a non-finite high, low, close or volume gives NaN at that position and does
    /// not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize, cumulative: bool) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period, cumulative)?;
        let [out] = run_bars(&mut ind, bars, |_, b| Self::usable(b), |x, b| {
            x.update_bar(b);
            [x.value()]
        });
        Ok(out)
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite() && bar.volume.is_finite()
    }
}

impl Default for IntradayIntensityIndex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_CUMULATIVE).expect("default parameters are valid")
    }
}

impl Indicator for IntradayIntensityIndex {
    fn name(&self) -> &str {
        "III"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.window.reset();
        self.total = 0.0;
        self.smoothed = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for IntradayIntensityIndex {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let (h, l, c) = (bar.high, bar.low, bar.close);
        let vol = bar.volume.max(1.0);
        let range = h - l;
        let position = if range > 0.0 { (2.0 * c - h - l) / range } else { 0.0 };
        let raw = position * vol;
        self.window.push(raw);
        self.smoothed = self.window.sum() / self.period as f64;
        self.total += raw;
        self.count += 1;
    }
}

impl Display for IntradayIntensityIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "III({}, {})", self.period, if self.cumulative { "cumulative" } else { "smoothed" })
    }
}
