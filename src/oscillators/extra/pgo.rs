use std::fmt::Display;

use super::shared1::{check_max, RunSum};
use super::shared2::run_bar_cols;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult, PriceType};
use crate::core::validate::check_period;

/// Pretty Good Oscillator (PGO), Mark Johnson.
///
/// The distance of the price from its simple moving average, in units of the average true
/// range: `(price - SMA(price, period)) / ATR(period)`. The ATR is an exponential average of
/// the true range with `alpha = 1 / period`, started at 0 and divided by `1 - (1 - alpha)^n`
/// until that weight is within `1e-10` of 1. The first bar's true range uses its own close as
/// the previous close.
///
/// No warm-up gap: until `period` bars exist the average covers the bars seen so far. NaN
/// only where the ATR is 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `pgo`.
///
/// Streaming: O(1) per update (running sum, recomputed exactly every 10,000 updates);
/// memory O(period).
#[derive(Debug, Clone)]
pub struct PrettyGoodOscillator {
    period: usize,
    source: PriceType,
    sum: RunSum,
    prev_close: f64,
    ema_tr: f64,
    decay: f64,
    warmup: bool,
    count: usize,
    value: f64,
}

/// Short name for [`PrettyGoodOscillator`].
pub type PGO = PrettyGoodOscillator;

impl PrettyGoodOscillator {
    /// Default window for the average and the ATR.
    pub const DEFAULT_PERIOD: usize = 14;
    /// Largest accepted `period`.
    pub const MAX_PERIOD: usize = 5000;

    /// Creates the indicator, validating every parameter. `source` picks the price compared
    /// with its average.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`Self::MAX_PERIOD`].
    pub fn new_checked(period: usize, source: PriceType) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_max(period, Self::MAX_PERIOD)?;
        Ok(Self {
            period,
            source,
            sum: RunSum::new(period, false),
            prev_close: f64::NAN,
            ema_tr: 0.0,
            decay: 1.0,
            warmup: true,
            count: 0,
            value: f64::NAN,
        })
    }

    /// The oscillator value (NaN before the first bar and where the ATR is 0).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// The output has one value per bar. A bar with a non-finite high, low, close or source
    /// price gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize, source: PriceType) -> IndicatorResult<Vec<f64>> {
        let [out] = run_bar_cols(Self::new_checked(period, source)?, bars, Self::usable, |x| [x.value]);
        Ok(out)
    }

    fn usable(&self, bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite() && self.source.extract(bar).is_finite()
    }
}

impl Default for PrettyGoodOscillator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, PriceType::Close).expect("default parameters are valid")
    }
}

impl Indicator for PrettyGoodOscillator {
    fn name(&self) -> &str {
        "PGO"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.sum.reset();
        self.prev_close = f64::NAN;
        self.ema_tr = 0.0;
        self.decay = 1.0;
        self.warmup = true;
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl BarIndicator for PrettyGoodOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        if !self.usable(bar) {
            return;
        }
        let x = self.source.extract(bar);
        self.sum.push(x);
        let ma = self.sum.mean();
        let pc = if self.prev_close.is_nan() { bar.close } else { self.prev_close };
        self.prev_close = bar.close;
        let tr = (bar.high - bar.low).max((bar.high - pc).abs().max((bar.low - pc).abs()));
        let alpha = 1.0 / self.period as f64;
        self.ema_tr = alpha * (tr - self.ema_tr) + self.ema_tr;
        let atr = if self.warmup {
            self.decay *= 1.0 - alpha;
            let correction = 1.0 - self.decay;
            self.warmup = self.decay > 1e-10;
            if correction.abs() > 1e-15 { self.ema_tr / correction } else { self.ema_tr }
        } else {
            self.ema_tr
        };
        self.count += 1;
        self.value = if atr > 0.0 && ma.is_finite() { (x - ma) / atr } else { f64::NAN };
    }
}

impl Display for PrettyGoodOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PGO({}, {:?})", self.period, self.source)
    }
}
