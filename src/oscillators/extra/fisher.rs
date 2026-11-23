use std::fmt::Display;

use super::shared1::{check_max, columns};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Ehlers' 2004 Fisher Transform (FISHER04), from "Cybernetic Analysis".
///
/// Takes the bar midpoint `(high + low) / 2`, places it in its range over the last `length`
/// bars, and smooths it: `v = (price - lowest) / (highest - lowest) - 0.5 + 0.5 * v[1]`,
/// clamped to `+-0.9999`. Then `fisher = 0.25 * ln((1 + v) / (1 - v)) + 0.5 * fisher[1]`.
/// The signal line is the previous bar's Fisher value.
///
/// Warm-up: until `length` bars exist (and whenever the range is 0) `v` is reset to 0, so
/// the output decays from 0 rather than being NaN; the first signal value is 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `fisher04`.
///
/// Streaming: scans the window for its extremes (O(length) per update); memory O(length).
#[derive(Debug, Clone)]
pub struct EhlersFisherTransform2004 {
    length: usize,
    prices: RingBuffer<f64>,
    value1: f64,
    state: f64,
    fisher: f64,
    signal: f64,
}

/// Short name for [`EhlersFisherTransform2004`].
pub type FISHER04 = EhlersFisherTransform2004;

impl EhlersFisherTransform2004 {
    /// Default range window.
    pub const DEFAULT_LENGTH: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, prices: RingBuffer::new(length), value1: 0.0, state: 0.0, fisher: f64::NAN, signal: f64::NAN })
    }

    /// Fisher value (the main output).
    pub fn value(&self) -> f64 {
        self.fisher
    }

    /// Fisher value.
    pub fn fisher(&self) -> f64 {
        self.fisher
    }

    /// Signal line: the previous bar's Fisher value (0 on the first bar).
    pub fn signal(&self) -> f64 {
        self.signal
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(fisher, signal)`, one value per bar. A bar with a non-finite high or low
    /// gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], length: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(length)?;
        let [f, s] = columns(bars.iter().map(|b| {
            if Self::usable(b) {
                ind.update_bar(b);
                [ind.fisher, ind.signal]
            } else {
                [f64::NAN; 2]
            }
        }));
        Ok((f, s))
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite()
    }
}

impl Default for EhlersFisherTransform2004 {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for EhlersFisherTransform2004 {
    fn name(&self) -> &str {
        "FISHER04"
    }

    fn initialized(&self) -> bool {
        !self.prices.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.prices.is_empty()
    }

    fn reset(&mut self) {
        self.prices.clear();
        self.value1 = 0.0;
        self.state = 0.0;
        self.fisher = f64::NAN;
        self.signal = f64::NAN;
    }
}

impl BarIndicator for EhlersFisherTransform2004 {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let price = (bar.high + bar.low) / 2.0;
        self.prices.push(price);
        let span = if self.prices.is_full() { self.prices.max() - self.prices.min() } else { f64::NAN };
        self.value1 = if span.is_finite() && span != 0.0 {
            (price - self.prices.min()) / span - 0.5 + 0.5 * self.value1
        } else {
            0.0
        };
        self.value1 = self.value1.clamp(-0.9999, 0.9999);
        self.signal = self.state;
        self.state = 0.25 * ((1.0 + self.value1) / (1.0 - self.value1)).ln() + 0.5 * self.state;
        self.fisher = self.state;
    }
}

impl Display for EhlersFisherTransform2004 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FISHER04({})", self.length)
    }
}

/// Fisher Transform with an exponential signal line (FISHER_EMA).
///
/// Places the price in its range over the last `period` bars as `n = 2 * position - 1`
/// (position 0.5 when the range is 0), smooths it as `v = 0.33 * n + 0.67 * v[1]` clamped to
/// `+-0.999`, and outputs `fisher = 0.5 * ln((1 + v) / (1 - v))`. The signal line is an
/// exponential average of the Fisher value with `alpha = 0.33`.
///
/// This differs from taflow's [`FisherTransform`](crate::oscillators::FisherTransform),
/// which adds half the previous Fisher value and uses the previous Fisher value as the
/// signal.
///
/// Warm-up: until `period` prices exist the position counts as 0.5, so the output starts at
/// 0 rather than NaN. The source's default price is the bar midpoint `(high + low) / 2`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `fisher`.
///
/// Streaming: scans the window for its extremes (O(period) per update); memory O(period).
#[derive(Debug, Clone)]
pub struct FisherTransformEmaSignal {
    period: usize,
    prices: RingBuffer<f64>,
    smoothed: f64,
    fisher: f64,
    signal_state: f64,
    signal: f64,
}

/// Short name for [`FisherTransformEmaSignal`].
#[allow(non_camel_case_types)]
pub type FISHER_EMA = FisherTransformEmaSignal;

impl FisherTransformEmaSignal {
    /// Default range window.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Largest accepted period.
    pub const MAX_PERIOD: usize = 500;
    const ALPHA: f64 = 0.33;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`Self::MAX_PERIOD`].
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_max(period, Self::MAX_PERIOD)?;
        Ok(Self {
            period,
            prices: RingBuffer::new(period),
            smoothed: 0.0,
            fisher: f64::NAN,
            signal_state: 0.0,
            signal: f64::NAN,
        })
    }

    /// Signal line: exponential average of the Fisher value.
    pub fn signal(&self) -> f64 {
        self.signal
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(fisher, signal)`, one value per input. A non-finite input gives NaN at that
    /// position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period)?;
        let [f, s] = columns(data.iter().map(|&x| {
            if x.is_finite() {
                ind.update_raw(x);
                [ind.fisher, ind.signal]
            } else {
                [f64::NAN; 2]
            }
        }));
        Ok((f, s))
    }
}

impl Default for FisherTransformEmaSignal {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for FisherTransformEmaSignal {
    fn name(&self) -> &str {
        "FISHER_EMA"
    }

    fn initialized(&self) -> bool {
        !self.prices.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.prices.is_empty()
    }

    fn reset(&mut self) {
        self.prices.clear();
        self.smoothed = 0.0;
        self.fisher = f64::NAN;
        self.signal_state = 0.0;
        self.signal = f64::NAN;
    }
}

impl ValueIndicator for FisherTransformEmaSignal {
    fn value(&self) -> f64 {
        self.fisher
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.fisher;
        }
        self.prices.push(x);
        let mut normalized = 0.5;
        if self.prices.is_full() {
            let (h, l) = (self.prices.max(), self.prices.min());
            let range = h - l;
            if range > 0.0 {
                normalized = (x - l) / range;
            }
        }
        normalized = 2.0 * normalized - 1.0;
        let a = Self::ALPHA;
        self.smoothed = a * normalized + (1.0 - a) * self.smoothed;
        self.smoothed = self.smoothed.clamp(-0.999, 0.999);
        self.fisher = 0.5 * ((1.0 + self.smoothed) / (1.0 - self.smoothed)).ln();
        self.signal_state = a * self.fisher + (1.0 - a) * self.signal_state;
        self.signal = self.signal_state;
        self.fisher
    }
}

impl Display for FisherTransformEmaSignal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FISHER_EMA({})", self.period)
    }
}
