use std::fmt::Display;

use super::shared1::{run_slice, NanWindow};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Rolling skewness (an O(1) approximation of the Fisher-Pearson coefficient) over the
/// last `length` values.
///
/// Each new value's deviation `d = x - mean` is taken against the current window mean, and
/// `d^2` and `d^3` enter their own rolling windows (they are never re-centred on a later
/// mean). With `v` and `m3` the means of those two windows, the output is
/// `m3 / v^1.5`, or 0 when `v <= 1e-9` (a flat window).
///
/// No warm-up: the windows grow from the first value (the first value gives 0).
///
/// Ported from mihakralj/pinescript (MIT), indicator `skew`.
///
/// Streaming: O(1) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct RollingSkewness {
    length: usize,
    src: NanWindow,
    sq: NanWindow,
    cube: NanWindow,
    value: f64,
}

/// Short name for [`RollingSkewness`].
pub type SKEW = RollingSkewness;

impl RollingSkewness {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD), or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is
    /// below 3.
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 3)?;
        let w = || NanWindow::new(length);
        Ok(Self { length, src: w(), sq: w(), cube: w(), value: f64::NAN })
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

impl Default for RollingSkewness {
    /// Settings: length 20.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for RollingSkewness {
    fn name(&self) -> &str {
        "SKEW"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.src.count() > 0
    }

    fn reset(&mut self) {
        for w in [&mut self.src, &mut self.sq, &mut self.cube] {
            w.reset();
        }
        self.value = f64::NAN;
    }
}

impl ValueIndicator for RollingSkewness {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.src.push(x);
        let n = self.src.count() as f64;
        let dev = x - self.src.sum() / n;
        let dev_sq = dev.powi(2);
        self.sq.push(if dev_sq.is_finite() { dev_sq } else { 0.0 });
        let variance = self.sq.sum() / n;
        let sd = if variance > 1e-9 { variance.sqrt() } else { 0.0 };
        let dev_cube = dev.powi(3);
        self.cube.push(if dev_cube.is_finite() { dev_cube } else { 0.0 });
        let m3 = self.cube.sum() / n;
        let mut skew = 0.0;
        if m3.is_finite() && sd > 1e-9 {
            let sd3 = sd.powi(3);
            skew = if sd3 != 0.0 { m3 / sd3 } else { 0.0 };
        }
        self.value = if skew.is_finite() { skew } else { f64::NAN };
        self.value
    }
}

impl Display for RollingSkewness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SKEW({})", self.length)
    }
}
