use std::fmt::Display;

use super::common::columns;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Decay min-max channel (DECAYCHANNEL).
///
/// A high and a low line that jump to each new extreme and otherwise decay towards their
/// common midpoint. With `t` the number of bars since the line last reached a new extreme,
/// each bar moves the line a fraction `1 - exp(-ln(2) / period * t)` of the way to the
/// midpoint `(high_line + low_line) / 2`, so the half-life is `period` bars. The high line
/// never goes above the highest high of the last `period` bars, and the low line never below
/// the lowest low.
///
/// The first bar starts both lines on its own high and low. There is no warm-up.
///
/// Ported from mihakralj/pinescript (MIT), indicator `decaychannel`.
///
/// Streaming: scans the window for its highest high and lowest low (O(period) per update);
/// memory O(period).
#[derive(Debug, Clone)]
pub struct DecayMinMaxChannel {
    period: usize,
    lambda: f64,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
    since_max: usize,
    since_min: usize,
    upper: f64,
    lower: f64,
}

/// Short name for [`DecayMinMaxChannel`].
pub type DECAYCHANNEL = DecayMinMaxChannel;

impl DecayMinMaxChannel {
    /// Default period (the half-life of the decay, in bars).
    pub const DEFAULT_PERIOD: usize = 100;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self {
            period,
            lambda: std::f64::consts::LN_2 / period as f64,
            highs: RingBuffer::new(period),
            lows: RingBuffer::new(period),
            since_max: 0,
            since_min: 0,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Decaying high (the main output).
    pub fn value(&self) -> f64 {
        self.upper
    }

    /// Decaying high.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Decaying low.
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(upper, lower)`: the decaying high and low, one value per bar. A bar with a
    /// non-finite high or low gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period)?;
        let [u, l] = columns(bars.iter().map(|b| {
            if Self::usable(b) {
                ind.update_bar(b);
                [ind.upper, ind.lower]
            } else {
                [f64::NAN; 2]
            }
        }));
        Ok((u, l))
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite()
    }
}

impl Default for DecayMinMaxChannel {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for DecayMinMaxChannel {
    fn name(&self) -> &str {
        "DECAYCHANNEL"
    }

    fn initialized(&self) -> bool {
        self.upper.is_finite()
    }

    fn has_inputs(&self) -> bool {
        !self.highs.is_empty()
    }

    fn reset(&mut self) {
        self.highs.clear();
        self.lows.clear();
        self.since_max = 0;
        self.since_min = 0;
        self.upper = f64::NAN;
        self.lower = f64::NAN;
    }
}

impl BarIndicator for DecayMinMaxChannel {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let (hi, lo) = (bar.high, bar.low);
        self.highs.push(hi);
        self.lows.push(lo);
        let period_max = self.highs.max();
        let period_min = self.lows.min();

        if !self.upper.is_finite() || !self.lower.is_finite() {
            self.upper = period_max;
            self.lower = period_min;
            self.since_max = 0;
            self.since_min = 0;
            return;
        }
        if hi >= self.upper {
            self.upper = hi;
            self.since_max = 0;
        } else {
            self.since_max += 1;
        }
        if lo <= self.lower {
            self.lower = lo;
            self.since_min = 0;
        } else {
            self.since_min += 1;
        }
        let midpoint = (self.upper + self.lower) / 2.0;
        let max_rate = 1.0 - (-self.lambda * self.since_max as f64).exp();
        let min_rate = 1.0 - (-self.lambda * self.since_min as f64).exp();
        self.upper -= max_rate * (self.upper - midpoint);
        self.lower -= min_rate * (self.lower - midpoint);
        self.upper = self.upper.min(period_max);
        self.lower = self.lower.max(period_min);
    }
}

impl Display for DecayMinMaxChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DECAYCHANNEL({})", self.period)
    }
}
