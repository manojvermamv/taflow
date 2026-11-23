use std::fmt::Display;

use super::shared1::{run_pair, NanWindow};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::Indicator;
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Granger causality test (lag 1): the F-statistic for "series `x` helps predict series `y`".
///
/// Over the last `period` bars it fits a restricted model `y = c0 + c1 * y[1]` and an
/// unrestricted model `y = d0 + d1 * y[1] + d2 * x[1]` from rolling means, variances and
/// covariances (population form; each deviation is measured against the mean of the bar
/// it entered on, and lagged values do not exist on the first bar). Each bar adds the
/// squared residuals of the current fit over the window to a running total for each model
/// (the source keeps these totals for the whole history), and the output is
/// `max(0, (ssr1 - ssr2) / (ssr2 / (period - 3)))` of those running totals. Larger values
/// say `x` carries information about the next `y`.
///
/// NaN until both models have been fitted with at least two residuals, and wherever a fit
/// is undefined (flat lagged series, singular system, or `ssr2 <= 1e-10`).
///
/// Ported from mihakralj/pinescript (MIT), indicator `granger`.
///
/// Streaming: O(period) per update (the residual sums scan the window); memory O(period).
#[derive(Debug, Clone)]
pub struct GrangerCausality {
    period: usize,
    prev_y: f64,
    prev_x: f64,
    mean_y: NanWindow,
    mean_yl: NanWindow,
    mean_xl: NanWindow,
    var_yl: NanWindow,
    var_xl: NanWindow,
    cov_y_yl: NanWindow,
    cov_y_xl: NanWindow,
    cov_yl_xl: NanWindow,
    win_y: RingBuffer<f64>,
    win_yl: RingBuffer<f64>,
    win_xl: RingBuffer<f64>,
    ssr1: f64,
    count1: usize,
    ssr2: f64,
    count2: usize,
    value: f64,
}

/// Short name for [`GrangerCausality`].
pub type GRANGER = GrangerCausality;

impl GrangerCausality {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD), or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is
    /// below 4 (the test needs more than three observations).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 4)?;
        let w = || NanWindow::new(period);
        Ok(Self {
            period,
            prev_y: f64::NAN,
            prev_x: f64::NAN,
            mean_y: w(),
            mean_yl: w(),
            mean_xl: w(),
            var_yl: w(),
            var_xl: w(),
            cov_y_yl: w(),
            cov_y_xl: w(),
            cov_yl_xl: w(),
            win_y: RingBuffer::new(period),
            win_yl: RingBuffer::new(period),
            win_xl: RingBuffer::new(period),
            ssr1: 0.0,
            count1: 0,
            ssr2: 0.0,
            count2: 0,
            value: f64::NAN,
        })
    }

    /// Current F-statistic (NaN where it is undefined).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one value of the predicted series `y` and of the candidate cause `x`; returns
    /// the F-statistic. A pair with a non-finite value is skipped (the state is unchanged
    /// and the current value is returned).
    pub fn update(&mut self, y: f64, x: f64) -> f64 {
        if !y.is_finite() || !x.is_finite() {
            return self.value;
        }
        let (yl, xl) = (self.prev_y, self.prev_x);
        self.prev_y = y;
        self.prev_x = x;

        self.mean_y.push(y);
        self.mean_yl.push(yl);
        self.mean_xl.push(xl);
        let (my, myl, mxl) = (self.mean_y.mean(), self.mean_yl.mean(), self.mean_xl.mean());

        let var_y = push_variance(&mut self.var_yl, yl, myl);
        let var_x = push_variance(&mut self.var_xl, xl, mxl);
        let cov_yy = push_covariance(&mut self.cov_y_yl, y, my, yl, myl);
        let cov_yxl = push_covariance(&mut self.cov_y_xl, y, my, xl, mxl);
        let cov_yx = push_covariance(&mut self.cov_yl_xl, yl, myl, xl, mxl);

        self.win_y.push(y);
        self.win_yl.push(yl);
        self.win_xl.push(xl);

        // Restricted model: y = c0 + c1 * y[1].
        let slope_r = if var_y.is_finite() && var_y > 1e-10 { cov_yy / var_y } else { f64::NAN };
        let icpt_r = if slope_r.is_finite() { my - slope_r * myl } else { f64::NAN };
        let mut ssr1 = f64::NAN;
        if icpt_r.is_finite() {
            for k in 0..self.win_y.len() {
                let (yv, ylv) = (self.win_y.get_back(k).unwrap_or(f64::NAN), self.win_yl.get_back(k).unwrap_or(f64::NAN));
                if !yv.is_finite() || !ylv.is_finite() {
                    continue;
                }
                let r = yv - (icpt_r + slope_r * ylv);
                self.ssr1 += r * r;
                self.count1 += 1;
            }
            if self.count1 > 1 {
                ssr1 = self.ssr1;
            }
        }

        // Unrestricted model: y = d0 + d1 * y[1] + d2 * x[1].
        let (mut b1, mut b2, mut icpt_u) = (f64::NAN, f64::NAN, f64::NAN);
        if var_y.is_finite() && var_x.is_finite() && cov_yx.is_finite() {
            let den = var_y * var_x - cov_yx * cov_yx;
            if den > 1e-10 && cov_yy.is_finite() && cov_yxl.is_finite() {
                b1 = (cov_yy * var_x - cov_yxl * cov_yx) / den;
                b2 = (cov_yxl * var_y - cov_yy * cov_yx) / den;
                if b1.is_finite() && b2.is_finite() {
                    icpt_u = my - b1 * myl - b2 * mxl;
                }
            }
        }
        let mut ssr2 = f64::NAN;
        if icpt_u.is_finite() {
            for k in 0..self.win_y.len() {
                let yv = self.win_y.get_back(k).unwrap_or(f64::NAN);
                let ylv = self.win_yl.get_back(k).unwrap_or(f64::NAN);
                let xlv = self.win_xl.get_back(k).unwrap_or(f64::NAN);
                if !yv.is_finite() || !ylv.is_finite() || !xlv.is_finite() {
                    continue;
                }
                let r = yv - (icpt_u + b1 * ylv + b2 * xlv);
                self.ssr2 += r * r;
                self.count2 += 1;
            }
            if self.count2 > 1 {
                ssr2 = self.ssr2;
            }
        }

        self.value = f64::NAN;
        if ssr1.is_finite() && ssr2.is_finite() && ssr2 > 1e-10 {
            let f = (ssr1 - ssr2) / (ssr2 / (self.period - 3) as f64);
            if !f.is_nan() {
                self.value = f.max(0.0);
            }
        }
        self.value
    }

    /// Batch version: runs the streaming indicator over `y` and `x`.
    ///
    /// One value per pair. A pair with a non-finite value gives NaN and does not change the
    /// state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`], or
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// inputs differ in length.
    pub fn compute_pair(y: &[f64], x: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        run_pair(&mut ind, y, x, |s, p, q| s.update(p, q))
    }
}

/// Pushes the deviation of `v` (0 when missing) from `mean` (frozen at entry) as a square;
/// returns the mean square, or 0 with fewer than two deviations.
fn push_variance(w: &mut NanWindow, v: f64, mean: f64) -> f64 {
    let v = if v.is_finite() { v } else { 0.0 };
    let dev = if mean.is_finite() { v - mean } else { f64::NAN };
    w.push(dev * dev);
    if w.count() > 1 { w.sum() / w.count() as f64 } else { 0.0 }
}

/// Pushes the product of two deviations (frozen at entry); returns the mean product, or NaN
/// with fewer than two products.
fn push_covariance(w: &mut NanWindow, v1: f64, m1: f64, v2: f64, m2: f64) -> f64 {
    let d1 = if v1.is_finite() && m1.is_finite() { v1 - m1 } else { f64::NAN };
    let d2 = if v2.is_finite() && m2.is_finite() { v2 - m2 } else { f64::NAN };
    w.push(if d1.is_finite() && d2.is_finite() { d1 * d2 } else { f64::NAN });
    if w.count() > 1 { w.sum() / w.count() as f64 } else { f64::NAN }
}

impl Default for GrangerCausality {
    /// Settings: period 20.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for GrangerCausality {
    fn name(&self) -> &str {
        "GRANGER"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        !self.win_y.is_empty()
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.period).expect("period was validated");
    }
}

impl Display for GrangerCausality {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GRANGER({})", self.period)
    }
}
