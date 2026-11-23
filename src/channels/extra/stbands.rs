use std::fmt::Display;

use super::common::{check_min, columns, WindowSum};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult, PriceType};
use crate::core::validate::check_period;

/// SuperTrend bands (STBANDS).
///
/// The two trailing bands of the SuperTrend, both reported on every bar. With
/// `atr` the simple mean of the true range over the last `period` bars (fewer during
/// warm-up) and `hl2 = (high + low) / 2`, the basic bands are `hl2 +- multiplier * atr`. The
/// final upper band only moves down, unless the previous source price closed above it; the
/// final lower band only moves up, unless the previous price closed below it.
///
/// The true range uses the previous bar's source price (the close by default) as the
/// previous close; the first bar uses its own. There is no warm-up. Unlike taflow's
/// [`Supertrend`](crate::volatility::supertrend::Supertrend) the ATR here is a simple mean,
/// not Wilder smoothing, and both bands are output instead of one trend line.
///
/// Ported from mihakralj/pinescript (MIT), indicator `stbands`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct SuperTrendBands {
    period: usize,
    multiplier: f64,
    source: PriceType,
    tr: WindowSum,
    prev_src: f64,
    count: usize,
    upper: f64,
    lower: f64,
}

/// Short name for [`SuperTrendBands`].
pub type STBANDS = SuperTrendBands;

impl SuperTrendBands {
    /// Default ATR period.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Default ATR multiplier.
    pub const DEFAULT_MULTIPLIER: f64 = 3.0;

    /// Creates the indicator, validating every parameter. `source` is the price used as the
    /// previous close (the default is the close).
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `multiplier` is not finite or below 0.001.
    pub fn new_checked(period: usize, multiplier: f64, source: PriceType) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_min("multiplier", multiplier, 0.001, "must be finite and >= 0.001")?;
        Ok(Self {
            period,
            multiplier,
            source,
            tr: WindowSum::new(period),
            prev_src: f64::NAN,
            count: 0,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Upper band (the main output).
    pub fn value(&self) -> f64 {
        self.upper
    }

    /// Final upper band.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Final lower band.
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(upper, lower)`, one value per bar. A bar with a non-finite high, low or
    /// source price gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        period: usize,
        multiplier: f64,
        source: PriceType,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period, multiplier, source)?;
        let [u, l] = columns(bars.iter().map(|b| {
            if ind.usable(b) {
                ind.update_bar(b);
                [ind.upper, ind.lower]
            } else {
                [f64::NAN; 2]
            }
        }));
        Ok((u, l))
    }

    fn usable(&self, bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && self.source.extract(bar).is_finite()
    }
}

impl Default for SuperTrendBands {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_MULTIPLIER, PriceType::Close)
            .expect("default parameters are valid")
    }
}

impl Indicator for SuperTrendBands {
    fn name(&self) -> &str {
        "STBANDS"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.tr.reset();
        self.prev_src = f64::NAN;
        self.count = 0;
        self.upper = f64::NAN;
        self.lower = f64::NAN;
    }
}

impl BarIndicator for SuperTrendBands {
    fn update_bar(&mut self, bar: &Bar) {
        if !self.usable(bar) {
            return;
        }
        let (high, low, src) = (bar.high, bar.low, self.source.extract(bar));
        let prev_close = if self.count > 0 { self.prev_src } else { src };
        let tr = (high - low).max((high - prev_close).abs().max((low - prev_close).abs()));
        self.tr.push(tr);
        let atr = self.tr.mean();
        let hl2 = (high + low) / 2.0;
        let basic_upper = hl2 + self.multiplier * atr;
        let basic_lower = hl2 - self.multiplier * atr;
        if self.count == 0 {
            self.upper = basic_upper;
            self.lower = basic_lower;
        } else {
            let (prev_upper, prev_lower) = (self.upper, self.lower);
            self.upper =
                if basic_upper < prev_upper || prev_close > prev_upper { basic_upper } else { prev_upper };
            self.lower =
                if basic_lower > prev_lower || prev_close < prev_lower { basic_lower } else { prev_lower };
        }
        self.prev_src = src;
        self.count += 1;
    }
}

impl Display for SuperTrendBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "STBANDS({}, {})", self.period, self.multiplier)
    }
}
