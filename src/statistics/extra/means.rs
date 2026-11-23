use std::fmt::Display;

use super::shared1::{run_slice, NanWindow};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Rolling geometric mean: `exp(mean(ln x))` over the positive values among the last
/// `length` inputs.
///
/// A finite input that is zero or negative still takes its slot in the window but is left
/// out of the mean. It compounds multiplicatively, so it sits at or below the arithmetic
/// mean and is pulled less by a single spike.
///
/// No warm-up: the window grows from the first value. NaN while the window holds no
/// positive value.
///
/// Ported from mihakralj/pinescript (MIT), indicator `geomean`.
///
/// Streaming: O(1) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct GeometricMean {
    length: usize,
    logs: NanWindow,
    value: f64,
}

/// Short name for [`GeometricMean`].
pub type GEOMEAN = GeometricMean;

impl GeometricMean {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, logs: NanWindow::new(length), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }
}

impl Default for GeometricMean {
    /// Settings: length 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for GeometricMean {
    fn name(&self) -> &str {
        "GEOMEAN"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.logs.len() > 0
    }

    fn reset(&mut self) {
        self.logs.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for GeometricMean {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.logs.push(if x > 0.0 { x.ln() } else { f64::NAN });
        self.value = if self.logs.count() > 0 { (self.logs.sum() / self.logs.count() as f64).exp() } else { f64::NAN };
        self.value
    }
}

impl Display for GeometricMean {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GEOMEAN({})", self.length)
    }
}

/// Rolling harmonic mean: `n / sum(1 / x)` over the `n` positive values among the last
/// `length` inputs.
///
/// A finite input that is zero or negative still takes its slot in the window but is left
/// out. It sits at or below the geometric mean and weighs small values most.
///
/// No warm-up: the window grows from the first value. NaN while the window holds no
/// positive value or the sum of reciprocals is at most `1e-10`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `harmean`.
///
/// Streaming: O(1) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct HarmonicMean {
    length: usize,
    recips: NanWindow,
    value: f64,
}

/// Short name for [`HarmonicMean`].
pub type HARMEAN = HarmonicMean;

impl HarmonicMean {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, recips: NanWindow::new(length), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }
}

impl Default for HarmonicMean {
    /// Settings: length 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for HarmonicMean {
    fn name(&self) -> &str {
        "HARMEAN"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.recips.len() > 0
    }

    fn reset(&mut self) {
        self.recips.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for HarmonicMean {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.recips.push(if x > 0.0 { 1.0 / x } else { f64::NAN });
        let (n, s) = (self.recips.count(), self.recips.sum());
        self.value = if n > 0 && s > 1e-10 { n as f64 / s } else { f64::NAN };
        self.value
    }
}

impl Display for HarmonicMean {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HARMEAN({})", self.length)
    }
}
