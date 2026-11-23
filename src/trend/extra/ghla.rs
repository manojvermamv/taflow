use std::fmt::Display;

use crate::core::rolling::RollingSum;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::{check_period, check_range};

/// Gann High-Low Activator (GHLA).
///
/// A close above the SMA of the last `period` highs turns the state bullish (`1.0`); a
/// close below the SMA of the last `period` lows turns it bearish (`-1.0`); in between
/// the state is kept. The activator line is the SMA of the lows in a bullish state and the
/// SMA of the highs in a bearish state. The state starts bullish (on the first bar it is
/// bullish if the close is at or above the high SMA, bearish if at or below the low SMA,
/// else bullish; while the SMAs are not ready it is bullish).
///
/// Warm-up: the line is NaN for the first `period - 1` bars; the state has a value from the
/// first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ghla`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct GannHighLowActivator {
    period: usize,
    highs: RollingSum,
    lows: RollingSum,
    trend: f64,
    value: f64,
    count: usize,
}

/// Short name for [`GannHighLowActivator`].
pub type GHLA = GannHighLowActivator;

impl GannHighLowActivator {
    /// Default SMA period.
    pub const DEFAULT_PERIOD: usize = 3;
    /// Largest accepted period.
    pub const MAX_PERIOD: usize = 100;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0,
    /// or [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is
    /// above [`Self::MAX_PERIOD`].
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_range("period", period as f64, 1.0, Self::MAX_PERIOD as f64, "must be <= 100")?;
        Ok(Self {
            period,
            highs: RollingSum::new(period),
            lows: RollingSum::new(period),
            trend: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// The activator line (NaN until `period` bars).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// State: `1.0` bullish, `-1.0` bearish (NaN before the first bar).
    pub fn trend(&self) -> f64 {
        self.trend
    }

    /// Feeds one bar given as high, low and close; returns the activator line.
    /// A non-finite input leaves the state unchanged.
    pub fn update_hlc(&mut self, high: f64, low: f64, close: f64) -> f64 {
        if !(high.is_finite() && low.is_finite() && close.is_finite()) {
            return self.value;
        }
        let n = self.period as f64;
        let sh = self.highs.push(high).map_or(f64::NAN, |s| s / n);
        let sl = self.lows.push(low).map_or(f64::NAN, |s| s / n);
        // NaN comparisons are false, as in the original.
        if self.count == 0 {
            self.trend = if close >= sh {
                1.0
            } else if close <= sl {
                -1.0
            } else {
                1.0
            };
        }
        if close > sh {
            self.trend = 1.0;
        } else if close < sl {
            self.trend = -1.0;
        }
        self.value = if self.trend == 1.0 { sl } else { sh };
        self.count += 1;
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars` (uses high, low and close).
    ///
    /// Returns `(line, trend)`, one value per bar. A bar with a non-finite high, low or
    /// close gives NaN at that position in both and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period)?;
        let mut line = Vec::with_capacity(bars.len());
        let mut trend = Vec::with_capacity(bars.len());
        for b in bars {
            if b.high.is_finite() && b.low.is_finite() && b.close.is_finite() {
                line.push(ind.update_hlc(b.high, b.low, b.close));
                trend.push(ind.trend);
            } else {
                line.push(f64::NAN);
                trend.push(f64::NAN);
            }
        }
        Ok((line, trend))
    }
}

impl Default for GannHighLowActivator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("valid defaults")
    }
}

impl Indicator for GannHighLowActivator {
    fn name(&self) -> &str {
        "GHLA"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.highs.reset();
        self.lows.reset();
        self.trend = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for GannHighLowActivator {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_hlc(bar.high, bar.low, bar.close);
    }
}

impl Display for GannHighLowActivator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GHLA({})", self.period)
    }
}
