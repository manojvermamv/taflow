use std::fmt::Display;
use crate::core::wilder::WilderAverage;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Average True Range (ATR) & Normalized ATR (NATR)
/// Options for [`AverageTrueRange::with_options`]. The default is what [`AverageTrueRange::new`] does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AtrOptions {
    /// Count the first bar's high minus low as its true range, so the first ATR is the mean of
    /// the first `period` bars (on bar `period`, index `period - 1`). Default `false`: the first
    /// bar has no previous close and is left out, so the first ATR comes one bar later.
    pub first_bar_range: bool,
    /// Smooth as `(old * (period - 1) + tr) / period` (Wilder's recurrence, bit-identical to most
    /// reference implementations) instead of the default `alpha * tr + (1 - alpha) * old`.
    pub divided_smoothing: bool,
}

#[derive(Debug, Clone)]
pub struct AverageTrueRange {
    period: usize,
    first_bar_range: bool,
    rma: WilderAverage,
    prev_close: Option<f64>,
    atr_value: f64,
    tr_value: f64,
    natr_value: f64,
    count: usize,
}

impl AverageTrueRange {
    /// Wilder's original lookback.
    pub const DEFAULT_PERIOD: usize = 14;

    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid ATR period")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        if period == 0 || period > Self::MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod {
                period,
                max: Self::MAX_PERIOD,
            });
        }
        Self::with_options(period, AtrOptions::default())
    }

    /// Creates the indicator with [`AtrOptions`].
    ///
    /// With both options `true` the output matches the classic reference ATR (and a plain
    /// "mean of the first `period` true ranges, then Wilder" loop) bit for bit.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) for an out-of-range period.
    pub fn with_options(period: usize, options: AtrOptions) -> IndicatorResult<Self> {
        if period == 0 || period > Self::MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod { period, max: Self::MAX_PERIOD });
        }
        Ok(Self {
            period,
            first_bar_range: options.first_bar_range,
            rma: WilderAverage::new(period, options.divided_smoothing),
            prev_close: None,
            atr_value: 0.0,
            tr_value: 0.0,
            natr_value: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn atr(&self) -> f64 {
        self.atr_value
    }

    #[inline]
    pub fn tr(&self) -> f64 {
        self.tr_value
    }

    #[inline]
    pub fn natr(&self) -> f64 {
        self.natr_value
    }

    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut atr = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(bars.len());
        for bar in bars {
            atr.update_bar(bar);
            out.push(if atr.initialized() { atr.atr() } else { f64::NAN });
        }
        Ok(out)
    }

    /// Batch version of [`Self::with_options`]: NaN until the first ATR.
    ///
    /// # Errors
    /// The same as [`Self::with_options`].
    pub fn compute_bars_with_options(bars: &[Bar], period: usize, options: AtrOptions) -> IndicatorResult<Vec<f64>> {
        let mut atr = Self::with_options(period, options)?;
        Ok(bars
            .iter()
            .map(|bar| {
                atr.update_bar(bar);
                if atr.initialized() { atr.atr() } else { f64::NAN }
            })
            .collect())
    }
}

impl Indicator for AverageTrueRange {
    fn name(&self) -> &str {
        "AverageTrueRange"
    }

    fn initialized(&self) -> bool {
        self.rma.ready()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.rma.reset();
        self.prev_close = None;
        self.atr_value = 0.0;
        self.tr_value = 0.0;
        self.natr_value = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for AverageTrueRange {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;
        self.tr_value = bar.tr(self.prev_close);
        // Wilder: the first bar has no previous close, so by default its TR is not averaged.
        if (self.prev_close.is_some() || self.first_bar_range) && self.tr_value.is_finite() {
            self.atr_value = self.rma.update(self.tr_value);
        }

        if bar.close > 0.0 {
            self.natr_value = (self.atr_value / bar.close) * 100.0;
        }

        self.prev_close = Some(bar.close);
    }
}

impl ValueIndicator for AverageTrueRange {
    fn value(&self) -> f64 {
        self.atr_value
    }

    fn update_raw(&mut self, tr: f64) -> f64 {
        self.count += 1;
        self.tr_value = tr;
        if tr.is_finite() {
            self.atr_value = self.rma.update(tr);
        }
        self.atr_value
    }
}

impl Display for AverageTrueRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ATR({})", self.period)
    }
}

impl Default for AverageTrueRange {
    /// Textbook settings: `ATR(14)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }
}
