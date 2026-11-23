use std::fmt::Display;
use crate::average::ema::ExponentialMovingAverage;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::volatility::atr::AverageTrueRange;

/// Keltner Channel (KC)
#[derive(Debug, Clone)]
pub struct KeltnerChannel {
    period: usize,
    multiplier: f64,
    ema: ExponentialMovingAverage,
    atr: AverageTrueRange,
    middle: f64,
    upper: f64,
    lower: f64,
    count: usize,
}

impl KeltnerChannel {
    /// Standard lookback.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Standard ATR multiplier.
    pub const DEFAULT_MULTIPLIER: f64 = 2.0;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize, multiplier: f64) -> Self {
        Self::new_checked(period, multiplier).expect("Invalid Keltner Channel parameters")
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
            ema: ExponentialMovingAverage::new_checked(period)?,
            atr: AverageTrueRange::new_checked(period)?,
            middle: 0.0,
            upper: 0.0,
            lower: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn middle(&self) -> f64 {
        self.middle
    }

    #[inline]
    pub fn upper(&self) -> f64 {
        self.upper
    }

    #[inline]
    pub fn lower(&self) -> f64 {
        self.lower
    }

    pub fn compute_bars(
        bars: &[Bar],
        period: usize,
        multiplier: f64,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut kc = Self::new_checked(period, multiplier)?;
        let mut mid = Vec::with_capacity(bars.len());
        let mut up = Vec::with_capacity(bars.len());
        let mut low = Vec::with_capacity(bars.len());

        for bar in bars {
            kc.update_bar(bar);
            if kc.initialized() {
                mid.push(kc.middle());
                up.push(kc.upper());
                low.push(kc.lower());
            } else {
                mid.push(f64::NAN);
                up.push(f64::NAN);
                low.push(f64::NAN);
            }
        }
        Ok((mid, up, low))
    }
}

impl Indicator for KeltnerChannel {
    fn name(&self) -> &str {
        "KeltnerChannel"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.ema.reset();
        self.atr.reset();
        self.middle = 0.0;
        self.upper = 0.0;
        self.lower = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for KeltnerChannel {
    fn update_bar(&mut self, bar: &Bar) {
        use crate::core::traits::ValueIndicator;
        self.count += 1;
        self.middle = self.ema.update_raw(bar.close);
        self.atr.update_bar(bar);

        let band_width = self.multiplier * self.atr.atr();
        self.upper = self.middle + band_width;
        self.lower = self.middle - band_width;
    }
}

impl Display for KeltnerChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KC({}, mult={})", self.period, self.multiplier)
    }
}

impl Default for KeltnerChannel {
    /// Textbook settings: `Keltner(20, 2.0)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD, Self::DEFAULT_MULTIPLIER)
    }
}
