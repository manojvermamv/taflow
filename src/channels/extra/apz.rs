use std::fmt::Display;

use super::common::{check_min, columns};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult, PriceType};
use crate::core::validate::check_period;

/// Adaptive Price Zone (APZ).
///
/// A double exponential smoothing of the price and of the bar range (`high - low`), both
/// with `alpha = 2 / (sqrt(period) + 1)`. The middle line is the smoothed price; the bands
/// sit `band_mult` times the smoothed range above and below it.
///
/// All four smoothing stages start from zero; during warm-up both outputs are divided by
/// `1 - beta^(2n)` (with `beta = 1 - alpha` and `n` the number of bars), as in the source,
/// until `beta^(2n)` falls to `1e-10` or below. So there is a value from the first bar on,
/// but this does not fully undo the zero start of the second stage: the first values sit
/// well below the price (on the first bar, `alpha / (1 + beta)` of it) and catch up over
/// the warm-up.
///
/// Ported from mihakralj/pinescript (MIT), indicator `apz`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct AdaptivePriceZone {
    period: usize,
    band_mult: f64,
    source: PriceType,
    alpha: f64,
    ema1_price: f64,
    ema2_price: f64,
    ema1_range: f64,
    ema2_range: f64,
    e: f64,
    warmup: bool,
    count: usize,
    middle: f64,
    upper: f64,
    lower: f64,
}

/// Short name for [`AdaptivePriceZone`].
pub type APZ = AdaptivePriceZone;

impl AdaptivePriceZone {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default band multiplier.
    pub const DEFAULT_BAND_MULT: f64 = 2.0;
    /// Largest period the source accepts.
    pub const MAX_PERIOD: usize = 5000;

    /// Creates the indicator, validating every parameter. `source` picks the smoothed price
    /// from each bar (the default is the close).
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`Self::MAX_PERIOD`] (5000).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `band_mult` is not finite or below 0.001.
    pub fn new_checked(period: usize, band_mult: f64, source: PriceType) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        if period > Self::MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod { period, max: Self::MAX_PERIOD });
        }
        check_min("band_mult", band_mult, 0.001, "must be finite and >= 0.001")?;
        Ok(Self {
            period,
            band_mult,
            source,
            alpha: 2.0 / ((period as f64).sqrt() + 1.0),
            ema1_price: 0.0,
            ema2_price: 0.0,
            ema1_range: 0.0,
            ema2_range: 0.0,
            e: 1.0,
            warmup: true,
            count: 0,
            middle: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Middle line (the main output).
    pub fn value(&self) -> f64 {
        self.middle
    }

    /// Middle line: the double-smoothed price.
    pub fn middle(&self) -> f64 {
        self.middle
    }

    /// Upper band.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower band.
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(middle, upper, lower)`, one value per bar. A bar with a non-finite high, low
    /// or source price gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        period: usize,
        band_mult: f64,
        source: PriceType,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period, band_mult, source)?;
        let [m, u, l] = columns(bars.iter().map(|b| {
            if ind.usable(b) {
                ind.update_bar(b);
                [ind.middle, ind.upper, ind.lower]
            } else {
                [f64::NAN; 3]
            }
        }));
        Ok((m, u, l))
    }

    fn usable(&self, bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && self.source.extract(bar).is_finite()
    }
}

impl Default for AdaptivePriceZone {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_BAND_MULT, PriceType::Close)
            .expect("default parameters are valid")
    }
}

impl Indicator for AdaptivePriceZone {
    fn name(&self) -> &str {
        "APZ"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.period, self.band_mult, self.source).expect("parameters were validated");
    }
}

impl BarIndicator for AdaptivePriceZone {
    fn update_bar(&mut self, bar: &Bar) {
        if !self.usable(bar) {
            return;
        }
        let price = self.source.extract(bar);
        let range = bar.high - bar.low;
        let (alpha, beta) = (self.alpha, 1.0 - self.alpha);
        self.count += 1;

        self.ema1_price = alpha * price + beta * self.ema1_price;
        self.ema2_price = alpha * self.ema1_price + beta * self.ema2_price;
        self.ema1_range = alpha * range + beta * self.ema1_range;
        self.ema2_range = alpha * self.ema1_range + beta * self.ema2_range;

        let mut mid = self.ema2_price;
        let mut adaptive_range = self.ema2_range;
        if self.warmup {
            self.e *= beta * beta;
            let compensator = if 1.0 - self.e != 0.0 { 1.0 / (1.0 - self.e) } else { 1.0 };
            mid = compensator * self.ema2_price;
            adaptive_range = compensator * self.ema2_range;
            self.warmup = self.e > 1e-10;
        }
        let width = self.band_mult * adaptive_range;
        self.middle = mid;
        self.upper = mid + width;
        self.lower = mid - width;
    }
}

impl Display for AdaptivePriceZone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "APZ({}, {})", self.period, self.band_mult)
    }
}
