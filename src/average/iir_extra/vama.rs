use std::fmt::Display;

use crate::core::compensated::WARMUP_EPSILON;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Mean of the newest `n` values of `buf` (summed newest first), or NaN if it is empty.
pub(super) fn mean_newest(buf: &RingBuffer<f64>, n: usize) -> f64 {
    let n = n.min(buf.len());
    if n == 0 {
        return f64::NAN;
    }
    let mut sum = 0.0;
    for k in 0..n {
        sum += buf[k];
    }
    sum / n as f64
}

/// Wilder smoothing (`alpha = 1 / period`) from 0, divided by `1 - (1 - alpha)^n` while
/// `(1 - alpha)^n > 1e-10`.
#[derive(Debug, Clone)]
struct CompensatedRma {
    period: f64,
    beta: f64,
    raw: f64,
    decay: f64,
}

impl CompensatedRma {
    fn new(period: usize) -> Self {
        let p = period as f64;
        Self { period: p, beta: 1.0 - 1.0 / p, raw: 0.0, decay: 1.0 }
    }

    fn update(&mut self, x: f64) -> f64 {
        self.raw = (self.raw * (self.period - 1.0) + x) / self.period;
        self.decay *= self.beta;
        if self.decay > WARMUP_EPSILON { self.raw / (1.0 - self.decay) } else { self.raw }
    }
}

/// Volatility Adjusted Moving Average (VAMA).
///
/// A simple moving average of the close whose window is
/// `trunc(clamp(base_length * long_atr / short_atr, min_length, max_length))` bars, so it
/// lengthens when recent volatility is low compared with the long-run level and shortens
/// when it is high. Both ATRs use Wilder smoothing started from 0 and divided by
/// `1 - (1 - 1/period)^n` during warm-up (until that factor falls to `1e-10` or below). The
/// first bar's true range is taken against its own close. A short ATR of 0 gives a ratio
/// of 1. While fewer bars than the window exist, the average covers all bars so far, so
/// there is a value from the first bar on.
///
/// Input: high, low and close (open and volume are not used). A bar with a non-finite high,
/// low or close is skipped.
///
/// Ported from mihakralj/pinescript (MIT), indicator `vama`.
///
/// Streaming: O(window) per update (the window is summed each bar); memory O(max_length).
#[derive(Debug, Clone)]
pub struct VolatilityAdjustedMovingAverage {
    base_length: usize,
    short_period: usize,
    long_period: usize,
    min_length: usize,
    max_length: usize,
    short_atr: CompensatedRma,
    long_atr: CompensatedRma,
    prev_close: f64,
    closes: RingBuffer<f64>,
    value: f64,
}

/// Short name for [`VolatilityAdjustedMovingAverage`].
pub type VAMA = VolatilityAdjustedMovingAverage;

impl VolatilityAdjustedMovingAverage {
    /// Default base window length.
    pub const DEFAULT_BASE_LENGTH: usize = 20;
    /// Default short ATR period.
    pub const DEFAULT_SHORT_ATR: usize = 10;
    /// Default long ATR period.
    pub const DEFAULT_LONG_ATR: usize = 50;
    /// Default shortest window.
    pub const DEFAULT_MIN_LENGTH: usize = 5;
    /// Default longest window.
    pub const DEFAULT_MAX_LENGTH: usize = 100;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if any length or
    ///   period is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `min_length > max_length`.
    pub fn new_checked(
        base_length: usize,
        short_atr: usize,
        long_atr: usize,
        min_length: usize,
        max_length: usize,
    ) -> IndicatorResult<Self> {
        check_period("base_length", base_length, 1)?;
        check_period("short_atr", short_atr, 1)?;
        check_period("long_atr", long_atr, 1)?;
        check_period("min_length", min_length, 1)?;
        check_period("max_length", max_length, 1)?;
        if min_length > max_length {
            return Err(IndicatorError::InvalidParameter {
                name: "min_length",
                value: min_length as f64,
                reason: "must be <= max_length",
            });
        }
        Ok(Self {
            base_length,
            short_period: short_atr,
            long_period: long_atr,
            min_length,
            max_length,
            short_atr: CompensatedRma::new(short_atr),
            long_atr: CompensatedRma::new(long_atr),
            prev_close: f64::NAN,
            closes: RingBuffer::new(max_length),
            value: f64::NAN,
        })
    }

    /// Current value (NaN before the first valid bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one bar given as high, low and close; returns the current value.
    /// A non-finite input leaves the state unchanged.
    pub fn update_hlc(&mut self, high: f64, low: f64, close: f64) -> f64 {
        if !(high.is_finite() && low.is_finite() && close.is_finite()) {
            return self.value;
        }
        let pc = if self.prev_close.is_finite() { self.prev_close } else { close };
        self.prev_close = close;
        let tr = (high - low).max((high - pc).abs()).max((low - pc).abs());
        let short = self.short_atr.update(tr);
        let long = self.long_atr.update(tr);
        let ratio = if short.is_finite() && long.is_finite() && short != 0.0 { long / short } else { 1.0 };
        let calc = self.base_length as f64 * ratio;
        let clamped = (self.min_length as f64).max((self.max_length as f64).min(calc));
        let window = if clamped.is_finite() { clamped.trunc() as usize } else { self.min_length };
        self.closes.push(close);
        self.value = mean_newest(&self.closes, window);
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// The output has one value per bar. A bar with a non-finite high, low or close gives
    /// NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        base_length: usize,
        short_atr: usize,
        long_atr: usize,
        min_length: usize,
        max_length: usize,
    ) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(base_length, short_atr, long_atr, min_length, max_length)?;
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

impl Default for VolatilityAdjustedMovingAverage {
    fn default() -> Self {
        Self::new_checked(
            Self::DEFAULT_BASE_LENGTH,
            Self::DEFAULT_SHORT_ATR,
            Self::DEFAULT_LONG_ATR,
            Self::DEFAULT_MIN_LENGTH,
            Self::DEFAULT_MAX_LENGTH,
        )
        .expect("default parameters are valid")
    }
}

impl Indicator for VolatilityAdjustedMovingAverage {
    fn name(&self) -> &str {
        "VAMA"
    }

    fn initialized(&self) -> bool {
        !self.closes.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.closes.is_empty()
    }

    fn reset(&mut self) {
        self.short_atr = CompensatedRma::new(self.short_period);
        self.long_atr = CompensatedRma::new(self.long_period);
        self.prev_close = f64::NAN;
        self.closes.clear();
        self.value = f64::NAN;
    }
}

impl BarIndicator for VolatilityAdjustedMovingAverage {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_hlc(bar.high, bar.low, bar.close);
    }
}

impl Display for VolatilityAdjustedMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "VAMA({}, {}, {}, {}, {})",
            self.base_length, self.short_period, self.long_period, self.min_length, self.max_length
        )
    }
}
