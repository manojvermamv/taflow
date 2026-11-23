use std::fmt::Display;

use super::common::{check_min, columns};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Linear regression channel (REGCHANNEL).
///
/// Fits a least-squares line to the last `period` prices. The middle output is the fitted
/// value at the newest bar; the bands sit `multiplier` times the root mean square residual
/// of the fit (the residual sum of squares divided by `period`) above and below it.
///
/// Warm-up: NaN for the first `period - 1` inputs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `regchannel`. The source's `sdchannel`
/// indicator computes the same thing.
///
/// Streaming: refits over the window on every update (O(period)); memory O(period).
#[derive(Debug, Clone)]
pub struct LinearRegressionChannel {
    period: usize,
    multiplier: f64,
    buf: RingBuffer<f64>,
    sum_x: f64,
    denom: f64,
    count: usize,
    middle: f64,
    upper: f64,
    lower: f64,
}

/// Short name for [`LinearRegressionChannel`].
pub type REGCHANNEL = LinearRegressionChannel;

impl LinearRegressionChannel {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default band multiplier.
    pub const DEFAULT_MULTIPLIER: f64 = 2.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `period` is 1, or `multiplier` is not finite or below 0.1.
    pub fn new_checked(period: usize, multiplier: f64) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        check_min("multiplier", multiplier, 0.1, "must be finite and >= 0.1")?;
        let (mut sum_x, mut sum_x2) = (0.0, 0.0);
        for k in 0..period {
            let x = k as f64;
            sum_x += x;
            sum_x2 += x * x;
        }
        let n = period as f64;
        Ok(Self {
            period,
            multiplier,
            buf: RingBuffer::new(period),
            sum_x,
            denom: n * sum_x2 - sum_x * sum_x,
            count: 0,
            middle: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Regression line at the newest bar.
    pub fn middle(&self) -> f64 {
        self.middle
    }

    /// Upper band.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower band.
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(upper, middle, lower)`, one value per input. A non-finite input gives NaN at
    /// that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        period: usize,
        multiplier: f64,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period, multiplier)?;
        let [u, m, l] = columns(data.iter().map(|&x| {
            if x.is_finite() {
                ind.update_raw(x);
                [ind.upper, ind.middle, ind.lower]
            } else {
                [f64::NAN; 3]
            }
        }));
        Ok((u, m, l))
    }
}

impl Default for LinearRegressionChannel {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_MULTIPLIER).expect("default parameters are valid")
    }
}

impl Indicator for LinearRegressionChannel {
    fn name(&self) -> &str {
        "REGCHANNEL"
    }

    fn initialized(&self) -> bool {
        self.middle.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.count = 0;
        self.middle = f64::NAN;
        self.upper = f64::NAN;
        self.lower = f64::NAN;
    }
}

impl ValueIndicator for LinearRegressionChannel {
    /// The regression line.
    fn value(&self) -> f64 {
        self.middle
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.middle;
        }
        self.count += 1;
        self.buf.push(x);
        if !self.buf.is_full() {
            return self.middle;
        }
        let n = self.period as f64;
        let (mut sum_y, mut sum_xy) = (0.0, 0.0);
        for (k, y) in self.buf.iter().enumerate() {
            sum_y += y;
            sum_xy += k as f64 * y;
        }
        let slope = (n * sum_xy - self.sum_x * sum_y) / self.denom;
        let intercept = (sum_y - slope * self.sum_x) / n;
        let regression = slope * (n - 1.0) + intercept;
        let mut sum_res2 = 0.0;
        for (k, y) in self.buf.iter().enumerate() {
            let r = y - (slope * k as f64 + intercept);
            sum_res2 += r * r;
        }
        let sd = (sum_res2 / n).sqrt();
        if regression.is_finite() && sd.is_finite() {
            self.middle = regression;
            self.upper = regression + self.multiplier * sd;
            self.lower = regression - self.multiplier * sd;
        } else {
            self.middle = f64::NAN;
            self.upper = f64::NAN;
            self.lower = f64::NAN;
        }
        self.middle
    }
}

impl Display for LinearRegressionChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "REGCHANNEL({}, {})", self.period, self.multiplier)
    }
}
