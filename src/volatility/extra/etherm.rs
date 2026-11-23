use std::fmt::Display;

use super::common::{collect, EPSILON};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Elder's Thermometer (ETHERM): how far a bar reaches beyond the previous one, with an
/// EMA signal line.
///
/// Thermometer: `max(|high - prev high|, |prev low - low|)`, or 0 for an inside bar
/// (`high < prev high` and `low > prev low`); the first bar compares with itself (0).
/// Signal: an EMA (`alpha = 2 / (period + 1)`) of the thermometer, started from 0 and
/// divided by `1 - (1 - alpha)^n` while that weight is above `1e-10`.
///
/// The source's explosive-move threshold only colours the histogram and is not ported.
///
/// Warm-up: both outputs from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `etherm`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct ElderThermometer {
    period: usize,
    alpha: f64,
    raw: f64,
    e: f64,
    prev_high: f64,
    prev_low: f64,
    count: usize,
    therm: f64,
    signal: f64,
}

/// Short name for [`ElderThermometer`].
pub type ETHERM = ElderThermometer;

impl ElderThermometer {
    /// Default signal period.
    pub const DEFAULT_PERIOD: usize = 22;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self {
            period,
            alpha: 2.0 / (period as f64 + 1.0),
            raw: 0.0,
            e: 1.0,
            prev_high: f64::NAN,
            prev_low: f64::NAN,
            count: 0,
            therm: f64::NAN,
            signal: f64::NAN,
        })
    }

    /// Thermometer (the main output).
    pub fn value(&self) -> f64 {
        self.therm
    }

    /// Thermometer reading of the last bar.
    pub fn thermometer(&self) -> f64 {
        self.therm
    }

    /// EMA signal line.
    pub fn signal(&self) -> f64 {
        self.signal
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(thermometer, signal)`. A bar with a non-finite high or low gives NaN at that
    /// position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period)?;
        let [t, s] = collect(bars.iter().map(|b| {
            Self::usable(b).then(|| {
                ind.update_bar(b);
                [ind.therm, ind.signal]
            })
        }));
        Ok((t, s))
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite()
    }
}

impl Default for ElderThermometer {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for ElderThermometer {
    fn name(&self) -> &str {
        "ETHERM"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.period).expect("parameters were validated");
    }
}

impl BarIndicator for ElderThermometer {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let (high, low) = (bar.high, bar.low);
        let prev_high = if self.count > 0 { self.prev_high } else { high };
        let prev_low = if self.count > 0 { self.prev_low } else { low };
        let inside = high < prev_high && low > prev_low;
        let temp = if inside { 0.0 } else { (high - prev_high).abs().max((prev_low - low).abs()) };
        self.prev_high = high;
        self.prev_low = low;
        self.count += 1;
        self.therm = temp;
        let beta = 1.0 - self.alpha;
        self.raw = self.raw * beta + temp * self.alpha;
        self.e *= beta;
        let denom = 1.0 - self.e;
        self.signal = if self.e > EPSILON && denom != 0.0 { self.raw / denom } else { self.raw };
    }
}

impl Display for ElderThermometer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ETHERM({})", self.period)
    }
}
