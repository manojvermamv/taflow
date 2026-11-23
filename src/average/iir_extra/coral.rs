use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Coral Filter (CORAL).
///
/// Six cascaded exponential passes `i1..i6`, each `i_k = c1 * input + (1 - c1) * i_k`,
/// with `c1 = 2 / (di + 1)` and `di = (period - 1) / 2 + 1`. They are recombined with
/// weights drawn from the constant `cd`:
/// `-cd^3 * i6 + 3 (cd^2 + cd^3) * i5 - 3 (2 cd^2 + cd + cd^3) * i4 + (1 + 3 cd + cd^3 + 3 cd^2) * i3`.
///
/// All stages start at zero, so the line rises from zero over the first periods; there is a
/// value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `coral`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct CoralFilter {
    period: usize,
    cd: f64,
    c1: f64,
    c2: f64,
    w3: f64,
    w4: f64,
    w5: f64,
    w6: f64,
    stages: [f64; 6],
    value: f64,
    count: usize,
}

/// Short name for [`CoralFilter`].
pub type CORAL = CoralFilter;

impl CoralFilter {
    /// Default smoothing period.
    pub const DEFAULT_PERIOD: usize = 21;
    /// Default weighting constant.
    pub const DEFAULT_CD: f64 = 0.4;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `cd` is
    ///   not in `0..=1` (NaN included).
    pub fn new_checked(period: usize, cd: f64) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_range("cd", cd, 0.0, 1.0, "must be in 0..=1")?;
        let di = (period as f64 - 1.0) / 2.0 + 1.0;
        let c1 = 2.0 / (di + 1.0);
        let cd2 = cd * cd;
        let cd3 = cd2 * cd;
        Ok(Self {
            period,
            cd,
            c1,
            c2: 1.0 - c1,
            w3: 3.0 * cd + 1.0 + cd3 + 3.0 * cd2,
            w4: -3.0 * (2.0 * cd2 + cd + cd3),
            w5: 3.0 * (cd2 + cd3),
            w6: -cd3,
            stages: [0.0; 6],
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, cd: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, cd)?, data))
    }
}

impl Default for CoralFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_CD).expect("valid defaults")
    }
}

impl Indicator for CoralFilter {
    fn name(&self) -> &str {
        "CORAL"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.stages = [0.0; 6];
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for CoralFilter {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let (c1, c2) = (self.c1, self.c2);
        let s = &mut self.stages;
        s[0] = c1 * x + c2 * s[0];
        s[1] = c1 * s[0] + c2 * s[1];
        s[2] = c1 * s[1] + c2 * s[2];
        s[3] = c1 * s[2] + c2 * s[3];
        s[4] = c1 * s[3] + c2 * s[4];
        s[5] = c1 * s[4] + c2 * s[5];
        self.value = self.w6 * s[5] + self.w5 * s[4] + self.w4 * s[3] + self.w3 * s[2];
        self.count += 1;
        self.value
    }
}

impl MovingAverage for CoralFilter {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for CoralFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CORAL({}, {})", self.period, self.cd)
    }
}
