use std::f64::consts::PI;
use std::fmt::Display;

use super::shared1::{run_values, RunSum};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Ehlers Trendflex indicator (TRENDFLEX).
///
/// A two-pole super smoother (cutoff `period / 2`) filters the price; the first two filtered
/// values are the prices themselves. The output is the mean distance of the current filtered
/// value from each of the last `period` filtered values, `(n * filt - sum) / period`, divided
/// by its own root mean square (an exponential mean square with weight 0.04).
///
/// No NaN warm-up: the first output is 0 and, until `period` filtered values exist, the sum
/// covers the values seen so far (still divided by `period`).
///
/// Ported from mihakralj/pinescript (MIT), indicator `trendflex`.
///
/// Streaming: O(1) per update (running sum, recomputed exactly every 10,000 updates);
/// memory O(period).
#[derive(Debug, Clone)]
pub struct EhlersTrendflex {
    period: usize,
    c: [f64; 3],
    filt: f64,
    filt1: f64,
    prev_src: f64,
    sum: RunSum,
    count: usize,
    ms: f64,
    value: f64,
}

/// Short name for [`EhlersTrendflex`].
pub type TRENDFLEX = EhlersTrendflex;

impl EhlersTrendflex {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let half = period as f64 * 0.5;
        let a1 = ((-1.414 * PI) / half).exp();
        let b1 = 2.0 * a1 * ((1.414 * PI) / half).cos();
        let c2 = b1;
        let c3 = -(a1 * a1);
        let c1 = 1.0 - c2 - c3;
        Ok(Self {
            period,
            c: [c1, c2, c3],
            filt: 0.0,
            filt1: 0.0,
            prev_src: 0.0,
            sum: RunSum::new(period, false),
            count: 0,
            ms: 0.0,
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
        Ok(run_values(Self::new_checked(period)?, data))
    }
}

impl Default for EhlersTrendflex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for EhlersTrendflex {
    fn name(&self) -> &str {
        "TRENDFLEX"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.filt = 0.0;
        self.filt1 = 0.0;
        self.prev_src = 0.0;
        self.sum.reset();
        self.count = 0;
        self.ms = 0.0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for EhlersTrendflex {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let [c1, c2, c3] = self.c;
        let new_filt =
            if self.count < 2 { x } else { c1 * (x + self.prev_src) * 0.5 + c2 * self.filt + c3 * self.filt1 };
        self.prev_src = x;
        self.filt1 = self.filt;
        self.filt = new_filt;
        let n = self.sum.len();
        let slope_sum = if n > 0 { (n as f64 * new_filt - self.sum.sum()) / self.period as f64 } else { 0.0 };
        self.sum.push(new_filt);
        self.count += 1;
        self.ms = 0.04 * slope_sum * slope_sum + 0.96 * self.ms;
        self.value = if self.ms > 0.0 { slope_sum / self.ms.sqrt() } else { 0.0 };
        self.value
    }
}

impl Display for EhlersTrendflex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TRENDFLEX({})", self.period)
    }
}
