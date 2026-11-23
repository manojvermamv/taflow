use std::fmt::Display;

use super::shared1::{run_slice, RollingSlope};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Acceleration (ACCEL): the rolling least-squares slope of the rolling least-squares
/// slope of the source, both over the last `period` bars.
///
/// The first slope needs two values, so it is NaN on the first bar; that NaN takes a slot
/// in the second fit, which also needs two values. Each fit uses all bars so far while
/// fewer than `period` exist. Warm-up: NaN for the first 2 values.
///
/// Ported from mihakralj/pinescript (MIT), indicator `accel`.
///
/// Streaming: O(period) per update (each fit is rebuilt from its window, so the sums
/// cannot drift or lose precision on long series); memory O(period).
#[derive(Debug, Clone)]
pub struct RegressionAcceleration {
    period: usize,
    slope: RollingSlope,
    accel: RollingSlope,
    count: usize,
    value: f64,
}

/// Short name for [`RegressionAcceleration`].
pub type ACCEL = RegressionAcceleration;

impl RegressionAcceleration {
    /// Default regression window.
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        Ok(Self { period, slope: RollingSlope::new(period), accel: RollingSlope::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let s = self.slope.push(x);
        self.accel.push(s)
    }

    fn clear(&mut self) {
        self.slope.clear();
        self.accel.clear();
    }
}

impl Default for RegressionAcceleration {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

value_common!(RegressionAcceleration, "ACCEL");

impl Display for RegressionAcceleration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ACCEL({})", self.period)
    }
}

/// Jerk (JERK): three chained rolling least-squares slopes over the last `period` bars:
/// the slope of the source, the slope of that slope (acceleration), and the slope of the
/// acceleration.
///
/// Each stage needs two values, and the NaN outputs of a stage take slots in the next one.
/// Each fit uses all bars so far while fewer than `period` exist. Warm-up: NaN for the
/// first 3 values. The `jolt` indicator of the same sources is the same formula
/// ([`JOLT`] is an alias).
///
/// Ported from mihakralj/pinescript (MIT), indicator `jerk`.
///
/// Streaming: O(period) per update (each fit is rebuilt from its window, so the sums
/// cannot drift or lose precision on long series); memory O(period).
#[derive(Debug, Clone)]
pub struct RegressionJerk {
    period: usize,
    slope: RollingSlope,
    accel: RollingSlope,
    jerk: RollingSlope,
    count: usize,
    value: f64,
}

/// Short name for [`RegressionJerk`].
pub type JERK = RegressionJerk;

/// Second short name for [`RegressionJerk`] (the sources' `jolt` is the same formula).
pub type JOLT = RegressionJerk;

impl RegressionJerk {
    /// Default regression window.
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        Ok(Self {
            period,
            slope: RollingSlope::new(period),
            accel: RollingSlope::new(period),
            jerk: RollingSlope::new(period),
            count: 0,
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let s = self.slope.push(x);
        let a = self.accel.push(s);
        self.jerk.push(a)
    }

    fn clear(&mut self) {
        self.slope.clear();
        self.accel.clear();
        self.jerk.clear();
    }
}

impl Default for RegressionJerk {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

value_common!(RegressionJerk, "JERK");

impl Display for RegressionJerk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JERK({})", self.period)
    }
}
