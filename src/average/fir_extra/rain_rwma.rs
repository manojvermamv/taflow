use std::fmt::Display;

use super::running::ExpandingSma;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

// -------------------------------------------------------------------------------------------
// RAIN
// -------------------------------------------------------------------------------------------

/// Layer weights of the rainbow average (they sum to 20).
const RAIN_WEIGHTS: [f64; 10] = [5.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

/// Rainbow Moving Average (RAIN).
///
/// Ten simple moving averages stacked on top of each other, each smoothing the one below
/// (the first smooths the price), all with the same period. Output: the weighted mean of
/// the ten layers with weights 5, 4, 3, 2, 1, 1, 1, 1, 1, 1 divided by 20, so the faster
/// layers dominate.
///
/// Every layer gives a value from the first bar: while its window fills it divides by the
/// number of values seen so far.
///
/// Ported from mihakralj/pinescript (MIT), indicator `rain`.
///
/// Streaming: O(1) per update (ten running sums, recomputed exactly every 10,000 updates);
/// memory O(10 * period).
#[derive(Debug, Clone)]
pub struct RainbowMovingAverage {
    period: usize,
    layers: Vec<ExpandingSma>,
    count: usize,
    value: f64,
}

/// Short name for [`RainbowMovingAverage`].
pub type RAIN = RainbowMovingAverage;

impl RainbowMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self { period, layers: (0..10).map(|_| ExpandingSma::new(period)).collect(), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        Ok(data.iter().map(|&x| if x.is_finite() { ind.update_raw(x) } else { f64::NAN }).collect())
    }
}

impl Indicator for RainbowMovingAverage {
    fn name(&self) -> &str {
        "RAIN"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.layers.iter_mut().for_each(ExpandingSma::reset);
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for RainbowMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        let mut input = x;
        let mut acc = 0.0;
        for (layer, w) in self.layers.iter_mut().zip(RAIN_WEIGHTS) {
            input = layer.update(input);
            acc += w * input;
        }
        self.value = acc / 20.0;
        self.value
    }
}

impl MovingAverage for RainbowMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for RainbowMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RAIN({})", self.period)
    }
}

// -------------------------------------------------------------------------------------------
// RWMA
// -------------------------------------------------------------------------------------------

/// Range Weighted Moving Average (RWMA).
///
/// The average of the closes over the last `period` bars, each weighted by its bar range
/// `max(high - low, 0)`: `sum(close * range) / sum(range)`. Wide bars pull the average
/// toward their close; narrow bars barely move it. If every range in the window is zero,
/// the output is the current close.
///
/// Warm-up: for the first `period - 1` bars the output is the close itself.
///
/// A bar whose high, low or close is not finite is skipped (state unchanged). The open and
/// volume are not used.
///
/// Ported from mihakralj/pinescript (MIT), indicator `rwma`.
///
/// Streaming: O(1) per update (running sums, recomputed exactly every 10,000 updates);
/// memory O(period).
#[derive(Debug, Clone)]
pub struct RangeWeightedMovingAverage {
    period: usize,
    /// `(range weight, close)` per bar.
    buf: RingBuffer<(f64, f64)>,
    sum_w: f64,
    sum_wv: f64,
    count: usize,
    since_recalc: usize,
    value: f64,
}

/// Short name for [`RangeWeightedMovingAverage`].
pub type RWMA = RangeWeightedMovingAverage;

impl RangeWeightedMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self {
            period,
            buf: RingBuffer::new(period),
            sum_w: 0.0,
            sum_wv: 0.0,
            count: 0,
            since_recalc: 0,
            value: f64::NAN,
        })
    }

    /// Current value (NaN before the first valid bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Lookback in bars.
    pub fn period(&self) -> usize {
        self.period
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// The output has one value per bar. A bar with a non-finite high, low or close gives
    /// NaN at that position and does not change the state.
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
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Indicator for RangeWeightedMovingAverage {
    fn name(&self) -> &str {
        "RWMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.sum_w = 0.0;
        self.sum_wv = 0.0;
        self.count = 0;
        self.since_recalc = 0;
        self.value = f64::NAN;
    }
}

impl BarIndicator for RangeWeightedMovingAverage {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        self.count += 1;
        let w = (bar.high - bar.low).max(0.0);
        self.sum_w += w;
        self.sum_wv += bar.close * w;
        if let Some((dw, dc)) = self.buf.push((w, bar.close)) {
            self.sum_w -= dw;
            self.sum_wv -= dc * dw;
            self.since_recalc += 1;
            if self.since_recalc >= 10_000 {
                self.since_recalc = 0;
                self.sum_w = self.buf.iter().map(|(w, _)| w).sum();
                self.sum_wv = self.buf.iter().map(|(w, c)| c * w).sum();
            }
        }
        self.value = if self.count < self.period || self.sum_w <= 0.0 {
            bar.close
        } else {
            self.sum_wv / self.sum_w
        };
    }
}

impl Display for RangeWeightedMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RWMA({})", self.period)
    }
}
