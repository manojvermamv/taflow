use std::fmt::Display;

use super::vama::mean_newest;
use crate::core::compensated::WARMUP_EPSILON;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Yang-Zhang Volatility Adjusted Moving Average (YZVAMA).
///
/// A simple moving average of the close whose window comes from where the current short
/// Yang-Zhang volatility ranks among its own recent readings:
/// `window = trunc(clamp(max_length - pct / 100 * (max_length - min_length), min_length,
/// max_length))`, so calm markets (low rank) use a long window and agitated ones a short one.
///
/// The per-bar Yang-Zhang variance is `ro^2 + k rc^2 + (1 - k) rs`, with `ro = ln(open /
/// prev_close)`, `rc = ln(close / open)`, `rs = rh (rh - rc) + rl (rl - rc)` (`rh`, `rl`: log
/// of high and low over open) and `k = 0.34 / (1.34 + (n + 1) / (n - 1))` (the ratio is 1 for
/// `n = 1`). It is Wilder-smoothed over `yzv_short` bars from 0, divided by
/// `1 - (1 - 1/n)^bars` during warm-up (until that factor is `1e-10` or below), and the square
/// root is the volatility. The first bar's previous close is its own close. Bars with a price
/// of 0 or below give no volatility reading (rank 50).
///
/// The rank is `count(window values < current) / (count - 1) * 100` over the last
/// `percentile_lookback` readings, the current one included; 50 until two readings exist.
/// While fewer closes than the window exist, the average covers all bars so far, so there is
/// a value from the first bar on.
///
/// `yzv_long` is accepted and validated to mirror the source's settings, but the source never
/// uses its long volatility, so it has no effect on the output.
///
/// Input: open, high, low and close (volume is not used). A bar with any of these not finite
/// is skipped.
///
/// Ported from mihakralj/pinescript (MIT), indicator `yzvama`.
///
/// Streaming: O(percentile_lookback + window) per update (the rank and the average scan
/// their windows); memory O(percentile_lookback + max_length).
#[derive(Debug, Clone)]
pub struct YangZhangVolatilityAdjustedMovingAverage {
    yzv_short: usize,
    yzv_long: usize,
    lookback: usize,
    min_length: usize,
    max_length: usize,
    k_short: f64,
    beta_short: f64,
    raw_rma: f64,
    decay: f64,
    prev_close: f64,
    yzv_window: RingBuffer<f64>,
    closes: RingBuffer<f64>,
    value: f64,
}

/// Short name for [`YangZhangVolatilityAdjustedMovingAverage`].
pub type YZVAMA = YangZhangVolatilityAdjustedMovingAverage;

impl YangZhangVolatilityAdjustedMovingAverage {
    /// Default short volatility period.
    pub const DEFAULT_YZV_SHORT: usize = 3;
    /// Default long volatility period (no effect on the output; see the type docs).
    pub const DEFAULT_YZV_LONG: usize = 50;
    /// Default number of readings the rank is taken over.
    pub const DEFAULT_PERCENTILE_LOOKBACK: usize = 100;
    /// Default shortest window.
    pub const DEFAULT_MIN_LENGTH: usize = 5;
    /// Default longest window.
    pub const DEFAULT_MAX_LENGTH: usize = 100;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if any period or
    ///   length is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `min_length > max_length`.
    pub fn new_checked(
        yzv_short: usize,
        yzv_long: usize,
        percentile_lookback: usize,
        min_length: usize,
        max_length: usize,
    ) -> IndicatorResult<Self> {
        check_period("yzv_short", yzv_short, 1)?;
        check_period("yzv_long", yzv_long, 1)?;
        check_period("percentile_lookback", percentile_lookback, 1)?;
        check_period("min_length", min_length, 1)?;
        check_period("max_length", max_length, 1)?;
        if min_length > max_length {
            return Err(IndicatorError::InvalidParameter {
                name: "min_length",
                value: min_length as f64,
                reason: "must be <= max_length",
            });
        }
        let n = yzv_short as f64;
        let ratio_n = if yzv_short <= 1 { 1.0 } else { (n + 1.0) / (n - 1.0) };
        Ok(Self {
            yzv_short,
            yzv_long,
            lookback: percentile_lookback,
            min_length,
            max_length,
            k_short: 0.34 / (1.34 + ratio_n),
            beta_short: 1.0 - 1.0 / n,
            raw_rma: 0.0,
            decay: 1.0,
            prev_close: f64::NAN,
            yzv_window: RingBuffer::new(percentile_lookback),
            closes: RingBuffer::new(max_length),
            value: f64::NAN,
        })
    }

    /// Current value (NaN before the first valid bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one bar given as open, high, low and close; returns the current value.
    /// A non-finite input leaves the state unchanged.
    pub fn update_ohlc(&mut self, open: f64, high: f64, low: f64, close: f64) -> f64 {
        if !(open.is_finite() && high.is_finite() && low.is_finite() && close.is_finite()) {
            return self.value;
        }
        let pc = if self.prev_close.is_finite() { self.prev_close } else { close };
        self.prev_close = close;

        let mut yzv = f64::NAN;
        if open > 0.0 && high > 0.0 && low > 0.0 && close > 0.0 && pc > 0.0 {
            let ro = (open / pc).ln();
            let rc = (close / open).ln();
            let rh = (high / open).ln();
            let rl = (low / open).ln();
            let rs = rh * (rh - rc) + rl * (rl - rc);
            let k = self.k_short;
            let s_sq = ro * ro + k * (rc * rc) + (1.0 - k) * rs;
            if s_sq.is_finite() {
                let n = self.yzv_short as f64;
                self.raw_rma = (self.raw_rma * (n - 1.0) + s_sq) / n;
                self.decay *= self.beta_short;
                let smoothed = if self.decay > WARMUP_EPSILON { self.raw_rma / (1.0 - self.decay) } else { self.raw_rma };
                yzv = smoothed.sqrt();
            }
        }

        let mut percentile = 50.0;
        if yzv.is_finite() {
            self.yzv_window.push(yzv);
            let n_valid = self.yzv_window.len();
            if n_valid > 1 {
                let rank = self.yzv_window.iter().filter(|&v| v < yzv).count();
                percentile = (rank as f64 / (n_valid - 1) as f64) * 100.0;
            }
        }
        let range = (self.max_length - self.min_length) as f64;
        let target = self.max_length as f64 - (percentile / 100.0) * range;
        let window = (self.min_length as f64).max((self.max_length as f64).min(target)).trunc() as usize;

        self.closes.push(close);
        self.value = mean_newest(&self.closes, window);
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// The output has one value per bar. A bar with a non-finite open, high, low or close
    /// gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        yzv_short: usize,
        yzv_long: usize,
        percentile_lookback: usize,
        min_length: usize,
        max_length: usize,
    ) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(yzv_short, yzv_long, percentile_lookback, min_length, max_length)?;
        Ok(bars
            .iter()
            .map(|b| {
                if b.open.is_finite() && b.high.is_finite() && b.low.is_finite() && b.close.is_finite() {
                    ind.update_ohlc(b.open, b.high, b.low, b.close)
                } else {
                    f64::NAN
                }
            })
            .collect())
    }
}

impl Default for YangZhangVolatilityAdjustedMovingAverage {
    fn default() -> Self {
        Self::new_checked(
            Self::DEFAULT_YZV_SHORT,
            Self::DEFAULT_YZV_LONG,
            Self::DEFAULT_PERCENTILE_LOOKBACK,
            Self::DEFAULT_MIN_LENGTH,
            Self::DEFAULT_MAX_LENGTH,
        )
        .expect("default parameters are valid")
    }
}

impl Indicator for YangZhangVolatilityAdjustedMovingAverage {
    fn name(&self) -> &str {
        "YZVAMA"
    }

    fn initialized(&self) -> bool {
        !self.closes.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.closes.is_empty()
    }

    fn reset(&mut self) {
        self.raw_rma = 0.0;
        self.decay = 1.0;
        self.prev_close = f64::NAN;
        self.yzv_window.clear();
        self.closes.clear();
        self.value = f64::NAN;
    }
}

impl BarIndicator for YangZhangVolatilityAdjustedMovingAverage {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_ohlc(bar.open, bar.high, bar.low, bar.close);
    }
}

impl Display for YangZhangVolatilityAdjustedMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "YZVAMA({}, {}, {}, {}, {})",
            self.yzv_short, self.yzv_long, self.lookback, self.min_length, self.max_length
        )
    }
}
