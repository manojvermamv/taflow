use std::fmt::Display;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// How an [`ExponentialMovingAverage`] starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmaSeed {
    /// The mean of the first `period` values; no value before that (taflow's default).
    #[default]
    Sma,
    /// The first value itself, with a value from the first input on. This is how many
    /// reference implementations and plain "start at the first price" loops work.
    FirstValue,
}

/// Exponential Moving Average (EMA)
///
/// [`Self::new`] seeds with the SMA of the first `period` values. [`Self::with_seed`] with
/// [`EmaSeed::FirstValue`] and [`Self::from_alpha`] start from the first value instead; they update as
/// `alpha * x + (1 - alpha) * previous`, bit-identical to the usual reference form, while
/// `new` keeps its historical `previous + alpha * (x - previous)` (the same maths, but the last
/// bits can differ).
#[derive(Debug, Clone)]
pub struct ExponentialMovingAverage {
    period: usize,
    alpha: f64,
    value: f64,
    /// Running sum of the first `period` inputs (SMA seed).
    seed_sum: f64,
    count: usize,
    initialized: bool,
    /// Start from the first value instead of an SMA seed.
    first_value: bool,
    /// Built from an alpha, not a period (for `Display`).
    from_alpha: bool,
}

impl ExponentialMovingAverage {
    pub const MAX_PERIOD: usize = 100_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid EMA period")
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
        let alpha = 2.0 / (period as f64 + 1.0);
        Ok(Self {
            period,
            alpha,
            value: 0.0,
            seed_sum: 0.0,
            count: 0,
            initialized: false,
            first_value: false,
            from_alpha: false,
        })
    }

    /// Creates the indicator with `alpha = 2 / (period + 1)` and the given start.
    ///
    /// [`EmaSeed::Sma`] is exactly [`Self::new_checked`]. [`EmaSeed::FirstValue`] starts at the first
    /// input (a value from the first input on) and updates as `alpha * x + (1 - alpha) * previous`.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn with_seed(period: usize, seed: EmaSeed) -> IndicatorResult<Self> {
        let mut ema = Self::new_checked(period)?;
        ema.first_value = seed == EmaSeed::FirstValue;
        Ok(ema)
    }

    /// Creates an EMA from its smoothing factor `alpha` (0 < alpha <= 1), started from the
    /// first value: `y = alpha * x + (1 - alpha) * y_previous`, `y_0 = x_0`.
    ///
    /// [`MovingAverage::period`] reports the equivalent period `2 / alpha - 1`, rounded (at least 1).
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) unless
    /// `0 < alpha <= 1`.
    pub fn from_alpha(alpha: f64) -> IndicatorResult<Self> {
        if !(alpha.is_finite() && alpha > 0.0 && alpha <= 1.0) {
            return Err(IndicatorError::InvalidParameter { name: "alpha", value: alpha, reason: "must be in (0, 1]" });
        }
        let period = ((2.0 / alpha) - 1.0).round().clamp(1.0, Self::MAX_PERIOD as f64) as usize;
        Ok(Self {
            period,
            alpha,
            value: 0.0,
            seed_sum: 0.0,
            count: 0,
            initialized: false,
            first_value: true,
            from_alpha: true,
        })
    }

    /// Batch version of [`Self::with_seed`]: NaN until the first value.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice_with_seed(data: &[f64], period: usize, seed: EmaSeed) -> IndicatorResult<Vec<f64>> {
        Ok(Self::run(Self::with_seed(period, seed)?, data))
    }

    /// Batch version of [`Self::from_alpha`]: one value per input (NaN where the input is not
    /// finite, and before the first finite input).
    ///
    /// # Errors
    /// The same as [`Self::from_alpha`].
    pub fn compute_slice_alpha(data: &[f64], alpha: f64) -> IndicatorResult<Vec<f64>> {
        Ok(Self::run(Self::from_alpha(alpha)?, data))
    }

    fn run(mut ema: Self, data: &[f64]) -> Vec<f64> {
        data.iter()
            .map(|&x| {
                if !x.is_finite() {
                    return f64::NAN;
                }
                ema.update_raw(x);
                if ema.initialized() { ema.value() } else { f64::NAN }
            })
            .collect()
    }

    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ema = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(data.len());
        for &val in data {
            ema.update_raw(val);
            out.push(if ema.initialized() { ema.value() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for ExponentialMovingAverage {
    fn name(&self) -> &str {
        "ExponentialMovingAverage"
    }

    fn initialized(&self) -> bool {
        self.initialized
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.value = 0.0;
        self.seed_sum = 0.0;
        self.count = 0;
        self.initialized = false;
    }
}

impl ValueIndicator for ExponentialMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        if self.first_value {
            self.value = if self.count == 1 { val } else { self.alpha * val + (1.0 - self.alpha) * self.value };
            self.initialized = true;
        } else if self.count <= self.period {
            // Standard SMA seed: until `period` inputs, the value is their mean.
            self.seed_sum += val;
            self.value = self.seed_sum / self.count as f64;
            if self.count == self.period {
                self.initialized = true;
            }
        } else {
            self.value += self.alpha * (val - self.value);
        }

        self.value
    }
}

impl MovingAverage for ExponentialMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for ExponentialMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.from_alpha {
            write!(f, "EMA(alpha={})", self.alpha)
        } else {
            write!(f, "EMA({})", self.period)
        }
    }
}
