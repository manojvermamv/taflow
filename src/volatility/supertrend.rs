use std::fmt::Display;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::volatility::atr::AverageTrueRange;

/// Supertrend Indicator
///
/// Returns the current trend line value and direction (+1 = Bullish, -1 = Bearish).
#[derive(Debug, Clone)]
pub struct Supertrend {
    period: usize,
    multiplier: f64,
    atr: AverageTrueRange,
    upper_band: f64,
    lower_band: f64,
    supertrend: f64,
    direction: i32, // +1 = Long/Bullish, -1 = Short/Bearish
    prev_close: f64,
    prev_upper: f64,
    prev_lower: f64,
    count: usize,
}

impl Supertrend {
    /// Common ATR lookback.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Common ATR multiplier.
    pub const DEFAULT_MULTIPLIER: f64 = 3.0;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize, multiplier: f64) -> Self {
        Self::new_checked(period, multiplier).expect("Invalid Supertrend parameters")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize, multiplier: f64) -> IndicatorResult<Self> {
        if period == 0 {
            return Err(IndicatorError::InvalidPeriod { period, max: 10_000 });
        }
        if multiplier <= 0.0 {
            return Err(IndicatorError::InvalidParameter {
                name: "multiplier",
                value: multiplier,
                reason: "multiplier must be > 0.0",
            });
        }
        Ok(Self {
            period,
            multiplier,
            atr: AverageTrueRange::new_checked(period)?,
            upper_band: 0.0,
            lower_band: 0.0,
            supertrend: 0.0,
            direction: 1,
            prev_close: 0.0,
            prev_upper: 0.0,
            prev_lower: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn supertrend(&self) -> f64 {
        self.supertrend
    }

    #[inline]
    pub fn direction(&self) -> i32 {
        self.direction
    }

    #[inline]
    pub fn upper_band(&self) -> f64 {
        self.upper_band
    }

    #[inline]
    pub fn lower_band(&self) -> f64 {
        self.lower_band
    }

    pub fn compute_bars(
        bars: &[Bar],
        period: usize,
        multiplier: f64,
    ) -> IndicatorResult<(Vec<f64>, Vec<i32>)> {
        let mut st = Self::new_checked(period, multiplier)?;
        let mut vals = Vec::with_capacity(bars.len());
        let mut dirs = Vec::with_capacity(bars.len());

        for bar in bars {
            st.update_bar(bar);
            if st.initialized() {
                vals.push(st.supertrend());
                dirs.push(st.direction());
            } else {
                vals.push(f64::NAN);
                dirs.push(0);
            }
        }
        Ok((vals, dirs))
    }
}

impl Indicator for Supertrend {
    fn name(&self) -> &str {
        "Supertrend"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.atr.reset();
        self.upper_band = 0.0;
        self.lower_band = 0.0;
        self.supertrend = 0.0;
        self.direction = 1;
        self.prev_close = 0.0;
        self.prev_upper = 0.0;
        self.prev_lower = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for Supertrend {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;
        self.atr.update_bar(bar);

        let hl2 = bar.hl2();
        let atr_offset = self.multiplier * self.atr.atr();

        let basic_upper = hl2 + atr_offset;
        let basic_lower = hl2 - atr_offset;

        if self.count == 1 {
            self.upper_band = basic_upper;
            self.lower_band = basic_lower;
            self.supertrend = self.lower_band;
            self.direction = 1;
        } else {
            // Trailing lower band (supports long trends)
            if basic_lower > self.prev_lower || self.prev_close < self.prev_lower {
                self.lower_band = basic_lower;
            } else {
                self.lower_band = self.prev_lower;
            }

            // Trailing upper band (caps short trends)
            if basic_upper < self.prev_upper || self.prev_close > self.prev_upper {
                self.upper_band = basic_upper;
            } else {
                self.upper_band = self.prev_upper;
            }

            // Trend direction flip
            if self.direction == 1 && bar.close < self.lower_band {
                self.direction = -1;
                self.supertrend = self.upper_band;
            } else if self.direction == -1 && bar.close > self.upper_band {
                self.direction = 1;
                self.supertrend = self.lower_band;
            } else if self.direction == 1 {
                self.supertrend = self.lower_band;
            } else {
                self.supertrend = self.upper_band;
            }
        }

        self.prev_close = bar.close;
        self.prev_upper = self.upper_band;
        self.prev_lower = self.lower_band;
    }
}

impl ValueIndicator for Supertrend {
    fn value(&self) -> f64 {
        self.supertrend
    }

    /// Close-only shortcut: treats `val` as a bar with open = high = low = close = `val`
    /// and volume 1.
    ///
    /// ATR is then built from close-to-close moves only, so bands are narrower than the
    /// standard indicator. Use `update_bar` for the standard result.
    fn update_raw(&mut self, val: f64) -> f64 {
        let bar = Bar::new(val, val, val, val, 1.0);
        self.update_bar(&bar);
        self.supertrend
    }
}

impl Display for Supertrend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Supertrend({}, mult={}) = {:.4} ({})",
            self.period,
            self.multiplier,
            self.supertrend,
            if self.direction == 1 { "Bull" } else { "Bear" }
        )
    }
}

impl Default for Supertrend {
    /// Textbook settings: `Supertrend(10, 3.0)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD, Self::DEFAULT_MULTIPLIER)
    }
}
