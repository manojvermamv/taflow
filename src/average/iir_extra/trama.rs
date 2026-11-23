use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Trend Regularity Adaptive Moving Average (TRAMA).
///
/// An EMA of the close whose smoothing factor is `tc = sma(fired, period)^2`, where `fired`
/// is 1 on a bar whose rolling `period`-bar highest high rose or whose lowest low fell
/// (compared with the previous bar), else 0. Frequent new extremes mean a trend and a fast
/// average; a quiet range gives a flat line. `trama = prev + tc * (close - prev)`.
///
/// Warm-up exactly as in the source: `fired` is 0 until both rolling extremes have a
/// previous value (bar `period` on), and `tc` is NaN for the first `period - 1` bars. A bar
/// whose previous output was NaN restarts the average at the close; a bar with NaN `tc`
/// whose previous output was a number gives NaN. So during warm-up the output alternates
/// between the close and NaN (NaN positions: [`initialized`](Indicator::initialized) false),
/// and it is continuous from bar `period - 1` on.
///
/// Input: high, low and close (open and volume are not used). A bar with a non-finite high,
/// low or close is skipped.
///
/// Ported from mihakralj/pinescript (MIT), indicator `trama`.
///
/// Streaming: O(period) per update (window scans for the highest high and lowest low);
/// memory O(period).
#[derive(Debug, Clone)]
pub struct TrendRegularityAdaptiveMovingAverage {
    period: usize,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
    fired: RingBuffer<f64>,
    prev_hh: f64,
    prev_ll: f64,
    value: f64,
    count: usize,
}

/// Short name for [`TrendRegularityAdaptiveMovingAverage`].
pub type TRAMA = TrendRegularityAdaptiveMovingAverage;

impl TrendRegularityAdaptiveMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self {
            period,
            highs: RingBuffer::new(period),
            lows: RingBuffer::new(period),
            fired: RingBuffer::new(period),
            prev_hh: f64::NAN,
            prev_ll: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Current value (NaN while not initialized).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one bar given as high, low and close; returns the current value.
    /// A non-finite input leaves the state unchanged.
    pub fn update_hlc(&mut self, high: f64, low: f64, close: f64) -> f64 {
        if !(high.is_finite() && low.is_finite() && close.is_finite()) {
            return self.value;
        }
        self.count += 1;
        self.highs.push(high);
        self.lows.push(low);
        let (hh, ll) = if self.highs.is_full() { (self.highs.max(), self.lows.min()) } else { (f64::NAN, f64::NAN) };
        let dh = hh - self.prev_hh;
        let dl = ll - self.prev_ll;
        self.prev_hh = hh;
        self.prev_ll = ll;
        let on = (dh.is_finite() && dh > 0.0) || (dl.is_finite() && dl < 0.0);
        self.fired.push(if on { 1.0 } else { 0.0 });
        let regularity = if self.fired.is_full() { self.fired.sum() / self.period as f64 } else { f64::NAN };

        let prev = self.value;
        let prev_nz = if prev.is_finite() { prev } else { 0.0 };
        let mut value = f64::NAN;
        if regularity.is_finite() {
            let tc = regularity * regularity;
            value = prev_nz + tc * (close - prev_nz);
        }
        if !prev.is_finite() {
            value = close;
        }
        self.value = value;
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// The output has one value per bar; NaN where the indicator is not initialized. A bar
    /// with a non-finite high, low or close gives NaN at that position and does not change
    /// the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        Ok(bars
            .iter()
            .map(|b| {
                if b.high.is_finite() && b.low.is_finite() && b.close.is_finite() {
                    ind.update_hlc(b.high, b.low, b.close)
                } else {
                    f64::NAN
                }
            })
            .collect())
    }
}

impl Indicator for TrendRegularityAdaptiveMovingAverage {
    fn name(&self) -> &str {
        "TRAMA"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.highs.clear();
        self.lows.clear();
        self.fired.clear();
        self.prev_hh = f64::NAN;
        self.prev_ll = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for TrendRegularityAdaptiveMovingAverage {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_hlc(bar.high, bar.low, bar.close);
    }
}

impl Display for TrendRegularityAdaptiveMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TRAMA({})", self.period)
    }
}
