use std::fmt::Display;

use super::running::RunningWma;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Runs `update` over `data`, giving NaN where the input is not finite.
fn run_slice<T: ValueIndicator>(mut ind: T, data: &[f64]) -> Vec<f64> {
    data.iter()
        .map(|&x| {
            if x.is_finite() {
                ind.update_raw(x);
                if ind.initialized() { ind.value() } else { f64::NAN }
            } else {
                f64::NAN
            }
        })
        .collect()
}

// -------------------------------------------------------------------------------------------
// DWMA
// -------------------------------------------------------------------------------------------

/// Double Weighted Moving Average (DWMA).
///
/// A linearly weighted moving average (newest bar weight `period`, oldest weight 1) applied
/// twice with the same period: `WMA(WMA(price))`.
///
/// Both passes give a value from the first bar: while a window fills, the values seen so far
/// are weighted 1..count and divided by `count * (count + 1) / 2`. This differs from taflow's
/// [`WMA`](crate::average::WMA) warm-up.
///
/// Ported from mihakralj/pinescript (MIT), indicator `dwma`.
///
/// Streaming: O(1) per update (running sums, recomputed exactly every 10,000 updates);
/// memory O(period).
#[derive(Debug, Clone)]
pub struct DoubleWeightedMovingAverage {
    period: usize,
    first: RunningWma,
    second: RunningWma,
    count: usize,
    value: f64,
}

/// Short name for [`DoubleWeightedMovingAverage`].
pub type DWMA = DoubleWeightedMovingAverage;

impl DoubleWeightedMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self {
            period,
            first: RunningWma::new(period),
            second: RunningWma::new(period),
            count: 0,
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Indicator for DoubleWeightedMovingAverage {
    fn name(&self) -> &str {
        "DWMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.first.reset();
        self.second.reset();
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for DoubleWeightedMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        let w1 = self.first.update(x);
        self.value = self.second.update(w1);
        self.value
    }
}

impl MovingAverage for DoubleWeightedMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for DoubleWeightedMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DWMA({})", self.period)
    }
}

// -------------------------------------------------------------------------------------------
// PMA
// -------------------------------------------------------------------------------------------

/// Ehlers Predictive Moving Average (PMA), with its trigger line.
///
/// With `w1 = WMA(price, period)` and `w2 = WMA(w1, period)` (linear weights, newest bar
/// heaviest): `pma = 2 * w1 - w2` and `trigger = (4 * w1 - w2) / 3`. [`value`](ValueIndicator::value)
/// returns `pma`; [`trigger`](Self::trigger) returns the trigger line.
///
/// Both weighted averages give a value from the first bar: while a window fills, the values
/// seen so far are weighted 1..count and divided by `count * (count + 1) / 2`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `pma`.
///
/// Streaming: O(1) per update (running sums, recomputed exactly every 10,000 updates);
/// memory O(period).
#[derive(Debug, Clone)]
pub struct EhlersPredictiveMovingAverage {
    period: usize,
    first: RunningWma,
    second: RunningWma,
    count: usize,
    value: f64,
    trigger: f64,
}

/// Short name for [`EhlersPredictiveMovingAverage`].
pub type PMA = EhlersPredictiveMovingAverage;

impl EhlersPredictiveMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self {
            period,
            first: RunningWma::new(period),
            second: RunningWma::new(period),
            count: 0,
            value: f64::NAN,
            trigger: f64::NAN,
        })
    }

    /// Trigger line `(4 * w1 - w2) / 3` (NaN before the first input).
    pub fn trigger(&self) -> f64 {
        self.trigger
    }

    /// Batch version: runs the streaming indicator over `data`. Returns `(pma, trigger)`.
    ///
    /// Each output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period)?;
        let mut pma = Vec::with_capacity(data.len());
        let mut trigger = Vec::with_capacity(data.len());
        for &x in data {
            if x.is_finite() {
                ind.update_raw(x);
                pma.push(ind.value);
                trigger.push(ind.trigger);
            } else {
                pma.push(f64::NAN);
                trigger.push(f64::NAN);
            }
        }
        Ok((pma, trigger))
    }
}

impl Indicator for EhlersPredictiveMovingAverage {
    fn name(&self) -> &str {
        "PMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.first.reset();
        self.second.reset();
        self.count = 0;
        self.value = f64::NAN;
        self.trigger = f64::NAN;
    }
}

impl ValueIndicator for EhlersPredictiveMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        let w1 = self.first.update(x);
        let w2 = self.second.update(w1);
        self.value = 2.0 * w1 - w2;
        self.trigger = (4.0 * w1 - w2) / 3.0;
        self.value
    }
}

impl MovingAverage for EhlersPredictiveMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for EhlersPredictiveMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PMA({})", self.period)
    }
}

// -------------------------------------------------------------------------------------------
// NYQMA
// -------------------------------------------------------------------------------------------

/// Nyquist Moving Average (NYQMA).
///
/// `ma1 = WMA(price, period)`, `ma2 = WMA(ma1, nyquist_period)` (linear weights, newest bar
/// heaviest) and `alpha = nyquist_period / (period - nyquist_period)`. Output:
/// `(1 + alpha) * ma1 - alpha * ma2`, which cancels most of the lag of the double smoothing.
///
/// Both weighted averages give a value from the first bar: while a window fills, the values
/// seen so far are weighted 1..count and divided by `count * (count + 1) / 2`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `nyqma`.
///
/// Streaming: O(1) per update (running sums, recomputed exactly every 10,000 updates);
/// memory O(period).
#[derive(Debug, Clone)]
pub struct NyquistMovingAverage {
    period: usize,
    nyquist_period: usize,
    alpha: f64,
    ma1: RunningWma,
    ma2: RunningWma,
    count: usize,
    value: f64,
}

/// Short name for [`NyquistMovingAverage`].
pub type NYQMA = NyquistMovingAverage;

impl NyquistMovingAverage {
    /// Default main period.
    pub const DEFAULT_PERIOD: usize = 89;
    /// Default secondary (Nyquist) period.
    pub const DEFAULT_NYQUIST_PERIOD: usize = 21;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` or
    /// `nyquist_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is below 3 or `nyquist_period` is above `period / 2` (integer division).
    pub fn new_checked(period: usize, nyquist_period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 3)?;
        check_period("nyquist_period", nyquist_period, 1)?;
        if nyquist_period > period / 2 {
            return Err(IndicatorError::InvalidParameter {
                name: "nyquist_period",
                value: nyquist_period as f64,
                reason: "must be <= period / 2",
            });
        }
        Ok(Self {
            period,
            nyquist_period,
            alpha: nyquist_period as f64 / (period - nyquist_period) as f64,
            ma1: RunningWma::new(period),
            ma2: RunningWma::new(nyquist_period),
            count: 0,
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, nyquist_period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, nyquist_period)?, data))
    }
}

impl Default for NyquistMovingAverage {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_NYQUIST_PERIOD)
            .expect("default parameters are valid")
    }
}

impl Indicator for NyquistMovingAverage {
    fn name(&self) -> &str {
        "NYQMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.ma1.reset();
        self.ma2.reset();
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for NyquistMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        let ma1 = self.ma1.update(x);
        let ma2 = self.ma2.update(ma1);
        self.value = (1.0 + self.alpha) * ma1 - self.alpha * ma2;
        self.value
    }
}

impl MovingAverage for NyquistMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for NyquistMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NYQMA({}, {})", self.period, self.nyquist_period)
    }
}

// -------------------------------------------------------------------------------------------
// Hull with rounded sub-periods
// -------------------------------------------------------------------------------------------

/// Hull Moving Average with rounded sub-periods (HMAR).
///
/// `WMA(2 * WMA(price, half) - WMA(price, period), root)`, where
/// `half = max(1, round(period / 2))` and `root = max(1, round(sqrt(period)))` (halves round
/// up). taflow's [`HMA`](crate::average::HMA) rounds both sub-periods down instead, so the
/// two differ for periods such as 9 (half 5 vs 4) or 14 (root 4 vs 3).
///
/// All three weighted averages give a value from the first bar: while a window fills, the
/// values seen so far are weighted 1..count and divided by `count * (count + 1) / 2`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `hma`.
///
/// Streaming: O(1) per update (running sums, recomputed exactly every 10,000 updates);
/// memory O(period).
#[derive(Debug, Clone)]
pub struct RoundedHullMovingAverage {
    period: usize,
    half: RunningWma,
    full: RunningWma,
    root: RunningWma,
    count: usize,
    value: f64,
}

/// Short name for [`RoundedHullMovingAverage`].
pub type HMAR = RoundedHullMovingAverage;

impl RoundedHullMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let half = ((period as f64 / 2.0).round() as usize).max(1);
        let root = ((period as f64).sqrt().round() as usize).max(1);
        Ok(Self {
            period,
            half: RunningWma::new(half),
            full: RunningWma::new(period),
            root: RunningWma::new(root),
            count: 0,
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Indicator for RoundedHullMovingAverage {
    fn name(&self) -> &str {
        "HMAR"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.half.reset();
        self.full.reset();
        self.root.reset();
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for RoundedHullMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        let diff = 2.0 * self.half.update(x) - self.full.update(x);
        self.value = self.root.update(diff);
        self.value
    }
}

impl MovingAverage for RoundedHullMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for RoundedHullMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HMAR({})", self.period)
    }
}
