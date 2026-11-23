use std::fmt::Display;

use super::common::{run_bars, WindowSum};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

fn hlcv_finite(bar: &Bar) -> bool {
    bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite() && bar.volume.is_finite()
}

/// Volume Accumulation (VA).
///
/// A running total of `volume * (close - (high + low) / 2)`: volume weighted by how far the
/// close sits from the middle of the bar.
///
/// No warm-up: there is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `va`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct VolumeAccumulation {
    total: f64,
    count: usize,
}

/// Short name for [`VolumeAccumulation`].
pub type VA = VolumeAccumulation;

impl VolumeAccumulation {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { total: 0.0, count: 0 })
    }

    /// Current value (NaN before the first bar).
    pub fn value(&self) -> f64 {
        if self.count > 0 { self.total } else { f64::NAN }
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// One value per bar. A bar with a non-finite high, low, close or volume gives NaN at
    /// that position and does not change the state.
    pub fn compute_bars(bars: &[Bar]) -> Vec<f64> {
        let mut ind = Self { total: 0.0, count: 0 };
        let [out] = run_bars(&mut ind, bars, |_, b| hlcv_finite(b), |x, b| {
            x.update_bar(b);
            [x.total]
        });
        out
    }
}

impl Default for VolumeAccumulation {
    fn default() -> Self {
        Self { total: 0.0, count: 0 }
    }
}

impl Indicator for VolumeAccumulation {
    fn name(&self) -> &str {
        "VA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.total = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for VolumeAccumulation {
    fn update_bar(&mut self, bar: &Bar) {
        if !hlcv_finite(bar) {
            return;
        }
        let mid = (bar.high + bar.low) / 2.0;
        self.total += bar.volume * (bar.close - mid);
        self.count += 1;
    }
}

impl Display for VolumeAccumulation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("VA")
    }
}

/// Williams Accumulation/Distribution (WAD).
///
/// A running total of `price_move * volume`. Against the previous close, a higher close gives
/// `price_move = close - min(low, previous close)`, a lower close gives
/// `close - max(high, previous close)`, and an unchanged close gives 0. The first bar has no
/// previous close and contributes 0.
///
/// No warm-up: there is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `wad`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct WilliamsAccumulationDistribution {
    prev_close: f64,
    total: f64,
    count: usize,
}

/// Short name for [`WilliamsAccumulationDistribution`].
pub type WAD = WilliamsAccumulationDistribution;

impl WilliamsAccumulationDistribution {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { prev_close: f64::NAN, total: 0.0, count: 0 })
    }

    /// Current value (NaN before the first bar).
    pub fn value(&self) -> f64 {
        if self.count > 0 { self.total } else { f64::NAN }
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// One value per bar. A bar with a non-finite high, low, close or volume gives NaN at
    /// that position and does not change the state.
    pub fn compute_bars(bars: &[Bar]) -> Vec<f64> {
        let mut ind = Self { prev_close: f64::NAN, total: 0.0, count: 0 };
        let [out] = run_bars(&mut ind, bars, |_, b| hlcv_finite(b), |x, b| {
            x.update_bar(b);
            [x.total]
        });
        out
    }
}

impl Default for WilliamsAccumulationDistribution {
    fn default() -> Self {
        Self { prev_close: f64::NAN, total: 0.0, count: 0 }
    }
}

impl Indicator for WilliamsAccumulationDistribution {
    fn name(&self) -> &str {
        "WAD"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.prev_close = f64::NAN;
        self.total = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for WilliamsAccumulationDistribution {
    fn update_bar(&mut self, bar: &Bar) {
        if !hlcv_finite(bar) {
            return;
        }
        let close = bar.close;
        let prev = if self.count > 0 { self.prev_close } else { close };
        let pm = if close > prev {
            close - bar.low.min(prev)
        } else if close < prev {
            close - bar.high.max(prev)
        } else {
            0.0
        };
        self.total += pm * bar.volume;
        self.prev_close = close;
        self.count += 1;
    }
}

impl Display for WilliamsAccumulationDistribution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WAD")
    }
}

/// Volume Weighted Accumulation/Distribution (VWAD).
///
/// A running total of `volume * mfm * volume / V`, where
/// `mfm = ((close - low) - (high - close)) / (high - low)` (0 for a bar with no range) is
/// the money flow multiplier and `V` the sum of the last `period` volumes (fewer while
/// fewer bars exist). So each bar's money flow volume is weighted by its share of recent
/// volume. While `V` is not above 0 the bar adds 0.
///
/// No warm-up: there is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `vwad`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct VolumeWeightedAccumulationDistribution {
    period: usize,
    volumes: WindowSum,
    total: f64,
    count: usize,
}

/// Short name for [`VolumeWeightedAccumulationDistribution`].
pub type VWAD = VolumeWeightedAccumulationDistribution;

impl VolumeWeightedAccumulationDistribution {
    /// Default volume window.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Largest accepted period.
    pub const MAX_PERIOD: usize = 5000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](Self::MAX_PERIOD) (5000).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        if period == 0 || period > Self::MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod { period, max: Self::MAX_PERIOD });
        }
        Ok(Self { period, volumes: WindowSum::new(period), total: 0.0, count: 0 })
    }

    /// Current value (NaN before the first bar).
    pub fn value(&self) -> f64 {
        if self.count > 0 { self.total } else { f64::NAN }
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// One value per bar. A bar with a non-finite high, low, close or volume gives NaN at
    /// that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        let [out] = run_bars(&mut ind, bars, |_, b| hlcv_finite(b), |x, b| {
            x.update_bar(b);
            [x.total]
        });
        Ok(out)
    }
}

impl Default for VolumeWeightedAccumulationDistribution {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for VolumeWeightedAccumulationDistribution {
    fn name(&self) -> &str {
        "VWAD"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.volumes.reset();
        self.total = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for VolumeWeightedAccumulationDistribution {
    fn update_bar(&mut self, bar: &Bar) {
        if !hlcv_finite(bar) {
            return;
        }
        let (h, l, c, v) = (bar.high, bar.low, bar.close, bar.volume);
        self.volumes.push(v);
        let sum = self.volumes.sum();
        let mfm = if h != l { (c - l - (h - c)) / (h - l) } else { 0.0 };
        let weight = if sum > 0.0 { v / sum } else { 0.0 };
        self.total += v * mfm * weight;
        self.count += 1;
    }
}

impl Display for VolumeWeightedAccumulationDistribution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VWAD({})", self.period)
    }
}
