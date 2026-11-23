use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Qstick.
///
/// A moving average of the candle body `close - open`. With the simple average (the
/// default) the mean is taken over the bodies seen so far, up to the last `length`
/// (an expanding mean that becomes a rolling one). With the exponential average
/// (`alpha = 2 / (length + 1)`) the average starts at 0, so the first readings are pulled
/// towards 0. Above 0 means candles have mostly closed above their open.
///
/// Warm-up: a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `qstick`.
///
/// Streaming: O(1) per update; memory O(length). The running sum of the simple average is
/// recomputed from the window every 10,000 updates so it cannot drift.
#[derive(Debug, Clone)]
pub struct Qstick {
    length: usize,
    ema: bool,
    alpha: f64,
    window: RingBuffer<f64>,
    sum: f64,
    since_reseed: usize,
    acc: f64,
    value: f64,
    count: usize,
}

/// Short name for [`Qstick`].
pub type QSTICK = Qstick;

impl Qstick {
    /// Default length.
    pub const DEFAULT_LENGTH: usize = 14;
    /// Default average: `false` = simple, `true` = exponential.
    pub const DEFAULT_EMA: bool = false;
    const RESEED_INTERVAL: usize = 10_000;

    /// Creates the indicator, validating every parameter. `ema` selects the exponential
    /// average instead of the simple one.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize, ema: bool) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self {
            length,
            ema,
            alpha: 2.0 / (length as f64 + 1.0),
            window: RingBuffer::new(length),
            sum: 0.0,
            since_reseed: 0,
            acc: 0.0,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Current value (NaN before the first valid bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one bar given as open and close; returns the current value.
    /// A non-finite input leaves the state unchanged.
    pub fn update(&mut self, open: f64, close: f64) -> f64 {
        if !(open.is_finite() && close.is_finite()) {
            return self.value;
        }
        let diff = close - open;
        if self.ema {
            self.acc += self.alpha * (diff - self.acc);
            self.value = self.acc;
        } else {
            if let Some(old) = self.window.push(diff) {
                self.sum -= old;
            }
            self.sum += diff;
            self.since_reseed += 1;
            if self.since_reseed >= Self::RESEED_INTERVAL {
                self.sum = self.window.sum();
                self.since_reseed = 0;
            }
            self.value = self.sum / self.window.len() as f64;
        }
        self.count += 1;
        self.value
    }

    /// Batch version over two series: runs the streaming indicator over `open` and `close`.
    ///
    /// The output has one value per position. A non-finite open or close gives NaN at that
    /// position and does not change the state.
    ///
    /// # Errors
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// series differ in length; otherwise the same as [`Self::new_checked`].
    pub fn compute_pair(open: &[f64], close: &[f64], length: usize, ema: bool) -> IndicatorResult<Vec<f64>> {
        if open.len() != close.len() {
            return Err(IndicatorError::MismatchedLength { expected: open.len(), actual: close.len() });
        }
        let mut ind = Self::new_checked(length, ema)?;
        Ok(open
            .iter()
            .zip(close)
            .map(|(&o, &c)| if o.is_finite() && c.is_finite() { ind.update(o, c) } else { f64::NAN })
            .collect())
    }
}

impl Default for Qstick {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_EMA).expect("valid defaults")
    }
}

impl Indicator for Qstick {
    fn name(&self) -> &str {
        "QSTICK"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.window.clear();
        self.sum = 0.0;
        self.since_reseed = 0;
        self.acc = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for Qstick {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.open, bar.close);
    }
}

impl Display for Qstick {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QSTICK({}, {})", self.length, if self.ema { "EMA" } else { "SMA" })
    }
}
