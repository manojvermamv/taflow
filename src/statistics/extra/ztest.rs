use std::fmt::Display;

use super::shared1::{check_period_max, run_slice, NanWindow};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// One-sample t-statistic of the last `period` values against a hypothesised mean `mu0`.
///
/// With the window mean `m`, the Bessel-corrected sample standard deviation `s` (from
/// running sums: `max(0, mean(x^2) - m^2) * n / (n - 1)`) and `n` values, the output is
/// `(m - mu0) / (s / sqrt(n))`. Most meaningful on a returns series. Under the null
/// hypothesis it follows a t distribution with `n - 1` degrees of freedom (about +-2.04 at
/// 5% and +-2.75 at 1% for n = 30).
///
/// Warm-up: NaN for the first value; the window then grows until `period` values. NaN
/// also where the standard error is not above `1e-10` (a flat window).
///
/// Ported from mihakralj/pinescript (MIT), indicator `ztest`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct OneSampleTTest {
    period: usize,
    mu0: f64,
    s1: NanWindow,
    s2: NanWindow,
    value: f64,
}

/// Short name for [`OneSampleTTest`].
pub type ZTEST = OneSampleTTest;

impl OneSampleTTest {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 30;
    /// Default hypothesised mean.
    pub const DEFAULT_MU0: f64 = 0.0;
    /// Largest window length accepted.
    pub const MAX_PERIOD: usize = 5000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0,
    /// or [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it
    /// is 1 or above [`Self::MAX_PERIOD`], or if `mu0` is not finite.
    pub fn new_checked(period: usize, mu0: f64) -> IndicatorResult<Self> {
        check_period_max("period", period, 2, Self::MAX_PERIOD, "must be in 2..=5000")?;
        if !mu0.is_finite() {
            return Err(IndicatorError::InvalidParameter { name: "mu0", value: mu0, reason: "must be finite" });
        }
        Ok(Self { period, mu0, s1: NanWindow::new(period), s2: NanWindow::new(period), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, mu0: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, mu0)?, data))
    }
}

impl Default for OneSampleTTest {
    /// Settings: period 30, mu0 0.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_MU0).expect("default parameters are valid")
    }
}

impl Indicator for OneSampleTTest {
    fn name(&self) -> &str {
        "ZTEST"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.s1.count() > 0
    }

    fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for OneSampleTTest {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.s1.push(x);
        self.s2.push(x * x);
        self.value = f64::NAN;
        let n = self.s1.count();
        if n < 2 {
            return self.value;
        }
        let nf = n as f64;
        let mean = self.s1.sum() / nf;
        let variance = (self.s2.sum() / nf - mean * mean).max(0.0) * (nf / (nf - 1.0));
        let se = variance.sqrt() / nf.sqrt();
        if se > 1e-10 {
            self.value = (mean - self.mu0) / se;
        }
        self.value
    }
}

impl Display for OneSampleTTest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ZTEST({}, {})", self.period, self.mu0)
    }
}
