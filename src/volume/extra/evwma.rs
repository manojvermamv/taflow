use std::fmt::Display;

use super::common::{run_pair, WindowSum};
use crate::core::traits::{BarIndicator, Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Elastic Volume Weighted Moving Average (EVWMA).
///
/// The average moves towards the price by this bar's share of the volume of the last
/// `period` bars: `evwma = ((V - v) * evwma[1] + v * price) / V`, where `v` is this bar's
/// volume (negative volume counts as 0) and `V` the sum of the last `period` volumes
/// (fewer while fewer bars exist). The first bar starts the average at its price. While `V`
/// is 0 the average holds its value.
///
/// No warm-up: there is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `evwma`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct ElasticVolumeWeightedMovingAverage {
    period: usize,
    volumes: WindowSum,
    value: f64,
    count: usize,
}

/// Short name for [`ElasticVolumeWeightedMovingAverage`].
pub type EVWMA = ElasticVolumeWeightedMovingAverage;

impl ElasticVolumeWeightedMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self { period, volumes: WindowSum::new(period), value: f64::NAN, count: 0 })
    }

    /// Feeds one price and its volume; returns the average. A non-finite input is skipped
    /// (the state is unchanged and the current value is returned).
    pub fn update(&mut self, price: f64, volume: f64) -> f64 {
        if !price.is_finite() || !volume.is_finite() {
            return self.value;
        }
        let v = volume.max(0.0);
        self.volumes.push(v);
        self.count += 1;
        let sum = self.volumes.sum();
        if self.value.is_nan() {
            self.value = price;
        } else if sum > 0.0 {
            self.value = ((sum - v) * self.value + v * price) / sum;
        }
        self.value
    }

    /// Batch version: runs the streaming indicator over `price` and `volume`.
    ///
    /// One value per input. A position where the price or the volume is not finite gives
    /// NaN and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`], and
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// inputs differ in length.
    pub fn compute_pair(price: &[f64], volume: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        let [out] = run_pair(&mut ind, price, volume, |x, p, v| [x.update(p, v)])?;
        Ok(out)
    }
}

impl Indicator for ElasticVolumeWeightedMovingAverage {
    fn name(&self) -> &str {
        "EVWMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.volumes.reset();
        self.value = f64::NAN;
        self.count = 0;
    }
}

/// Without volume: every value is given a volume of 1, so the average becomes a running
/// mean that forgets at the rate `1 / period`.
impl ValueIndicator for ElasticVolumeWeightedMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        self.update(x, 1.0)
    }
}

/// Feeds the bar's close and volume.
impl BarIndicator for ElasticVolumeWeightedMovingAverage {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.close, bar.volume);
    }
}

impl MovingAverage for ElasticVolumeWeightedMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for ElasticVolumeWeightedMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EVWMA({})", self.period)
    }
}
