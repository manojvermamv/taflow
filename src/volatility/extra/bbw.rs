use std::fmt::Display;

use super::common::{check_min, run_slice, MonotonicExtreme, WindowSums};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Band width `2 * multiplier * population stdev` of the values in `sums` (0 with fewer
/// than two values).
fn band_width(sums: &WindowSums, multiplier: f64) -> f64 {
    if sums.len() > 1 { 2.0 * (multiplier * sums.pop_stdev()) } else { 0.0 }
}

/// Bollinger Band Width, absolute (BBW): the distance between the upper and lower
/// Bollinger band, `2 * multiplier * stdev`, where stdev is the population standard
/// deviation of the last `period` values.
///
/// Unlike [`BollingerBands::bandwidth`](crate::volatility::BollingerBands::bandwidth), the
/// width is in price units: it is not divided by the middle band.
///
/// Warm-up: NaN on the first value; from the second value on, the deviation of the values
/// seen so far (until `period` exist).
///
/// Ported from mihakralj/pinescript (MIT), indicator `bbw`.
///
/// Streaming: O(1) per update (running sums); memory O(period).
#[derive(Debug, Clone)]
pub struct BollingerBandWidth {
    period: usize,
    multiplier: f64,
    sums: WindowSums,
    value: f64,
}

/// Short name for [`BollingerBandWidth`].
pub type BBW = BollingerBandWidth;

impl BollingerBandWidth {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default standard-deviation multiplier.
    pub const DEFAULT_MULTIPLIER: f64 = 2.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `period` is below 2 (a one-value window never gives a value) or too large.
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `multiplier` is not finite or below 0.001.
    pub fn new_checked(period: usize, multiplier: f64) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        check_min("multiplier", multiplier, 0.001, "must be finite and >= 0.001")?;
        Ok(Self { period, multiplier, sums: WindowSums::new(period), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, multiplier: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, multiplier)?, data))
    }
}

impl Default for BollingerBandWidth {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_MULTIPLIER).expect("default parameters are valid")
    }
}

impl Indicator for BollingerBandWidth {
    fn name(&self) -> &str {
        "BBW"
    }

    fn initialized(&self) -> bool {
        self.sums.len() > 1
    }

    fn has_inputs(&self) -> bool {
        self.sums.len() > 0
    }

    fn reset(&mut self) {
        self.sums.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for BollingerBandWidth {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.sums.push(x);
        self.value = if self.sums.len() > 1 { band_width(&self.sums, self.multiplier) } else { f64::NAN };
        self.value
    }
}

impl Display for BollingerBandWidth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BBW({}, {})", self.period, self.multiplier)
    }
}

/// Bollinger Band Width Normalized (BBWN): the absolute band width (see
/// [`BollingerBandWidth`]) rescaled between its lowest and highest value over the last
/// `lookback` widths, `(bbw - min) / (max - min)`, or 0.5 when `max == min`.
///
/// Warm-up: a value from the first input on (the width is 0 until two values exist, so
/// the output starts at 0.5).
///
/// Ported from mihakralj/pinescript (MIT), indicator `bbwn`.
///
/// Streaming: O(1) amortised per update (running sums, monotonic queues); memory
/// O(period + lookback).
#[derive(Debug, Clone)]
pub struct BollingerBandWidthNormalized {
    period: usize,
    multiplier: f64,
    lookback: usize,
    sums: WindowSums,
    max: MonotonicExtreme,
    min: MonotonicExtreme,
    width: f64,
    value: f64,
}

/// Short name for [`BollingerBandWidthNormalized`].
pub type BBWN = BollingerBandWidthNormalized;

impl BollingerBandWidthNormalized {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default standard-deviation multiplier.
    pub const DEFAULT_MULTIPLIER: f64 = 2.0;
    /// Default lookback of the normalisation.
    pub const DEFAULT_LOOKBACK: usize = 252;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period`
    ///   or `lookback` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `multiplier` is not finite or below 0.001.
    pub fn new_checked(period: usize, multiplier: f64, lookback: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_period("lookback", lookback, 1)?;
        check_min("multiplier", multiplier, 0.001, "must be finite and >= 0.001")?;
        Ok(Self {
            period,
            multiplier,
            lookback,
            sums: WindowSums::new(period),
            max: MonotonicExtreme::new(lookback, true),
            min: MonotonicExtreme::new(lookback, false),
            width: f64::NAN,
            value: f64::NAN,
        })
    }

    /// The absolute band width of the current window.
    pub fn width(&self) -> f64 {
        self.width
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, multiplier: f64, lookback: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, multiplier, lookback)?, data))
    }
}

impl Default for BollingerBandWidthNormalized {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_MULTIPLIER, Self::DEFAULT_LOOKBACK)
            .expect("default parameters are valid")
    }
}

impl Indicator for BollingerBandWidthNormalized {
    fn name(&self) -> &str {
        "BBWN"
    }

    fn initialized(&self) -> bool {
        self.sums.len() > 0
    }

    fn has_inputs(&self) -> bool {
        self.sums.len() > 0
    }

    fn reset(&mut self) {
        self.sums.reset();
        self.max.reset();
        self.min.reset();
        self.width = f64::NAN;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for BollingerBandWidthNormalized {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.sums.push(x);
        let bbw = band_width(&self.sums, self.multiplier);
        self.width = bbw;
        let hi = self.max.push(bbw);
        let lo = self.min.push(bbw);
        let range = hi - lo;
        self.value = if range > 0.0 { (bbw - lo) / range } else { 0.5 };
        self.value
    }
}

impl Display for BollingerBandWidthNormalized {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BBWN({}, {}, {})", self.period, self.multiplier, self.lookback)
    }
}

/// Bollinger Band Width Percentile (BBWP): the share of the last `lookback` absolute band
/// widths (see [`BollingerBandWidth`]; the current one included) that are strictly below
/// the current width, from 0 to 1.
///
/// Warm-up: 0.5 on the first input, then the share of the widths seen so far.
///
/// Ported from mihakralj/pinescript (MIT), indicator `bbwp`.
///
/// Streaming: O(lookback) per update (window scan); memory O(period + lookback).
#[derive(Debug, Clone)]
pub struct BollingerBandWidthPercentile {
    period: usize,
    multiplier: f64,
    lookback: usize,
    sums: WindowSums,
    hist: RingBuffer<f64>,
    width: f64,
    value: f64,
}

/// Short name for [`BollingerBandWidthPercentile`].
pub type BBWP = BollingerBandWidthPercentile;

impl BollingerBandWidthPercentile {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default standard-deviation multiplier.
    pub const DEFAULT_MULTIPLIER: f64 = 2.0;
    /// Default lookback of the percentile.
    pub const DEFAULT_LOOKBACK: usize = 252;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period`
    ///   or `lookback` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `multiplier` is not finite or below 0.001.
    pub fn new_checked(period: usize, multiplier: f64, lookback: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_period("lookback", lookback, 1)?;
        check_min("multiplier", multiplier, 0.001, "must be finite and >= 0.001")?;
        Ok(Self {
            period,
            multiplier,
            lookback,
            sums: WindowSums::new(period),
            hist: RingBuffer::new(lookback),
            width: f64::NAN,
            value: f64::NAN,
        })
    }

    /// The absolute band width of the current window.
    pub fn width(&self) -> f64 {
        self.width
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, multiplier: f64, lookback: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, multiplier, lookback)?, data))
    }
}

impl Default for BollingerBandWidthPercentile {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_MULTIPLIER, Self::DEFAULT_LOOKBACK)
            .expect("default parameters are valid")
    }
}

impl Indicator for BollingerBandWidthPercentile {
    fn name(&self) -> &str {
        "BBWP"
    }

    fn initialized(&self) -> bool {
        self.sums.len() > 0
    }

    fn has_inputs(&self) -> bool {
        self.sums.len() > 0
    }

    fn reset(&mut self) {
        self.sums.reset();
        self.hist.clear();
        self.width = f64::NAN;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for BollingerBandWidthPercentile {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.sums.push(x);
        let bbw = band_width(&self.sums, self.multiplier);
        self.width = bbw;
        self.hist.push(bbw);
        let n = self.hist.len();
        self.value = if n < 2 {
            0.5
        } else {
            let below = self.hist.iter().filter(|&v| v < bbw).count();
            below as f64 / n as f64
        };
        self.value
    }
}

impl Display for BollingerBandWidthPercentile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BBWP({}, {}, {})", self.period, self.multiplier, self.lookback)
    }
}
