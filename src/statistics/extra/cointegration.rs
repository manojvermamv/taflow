use std::fmt::Display;

use super::shared1::{run_pair, NanWindow};
use crate::core::traits::Indicator;
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Cointegration (Engle-Granger): the Augmented Dickey-Fuller statistic of the residuals of
/// series `a` regressed on series `b`.
///
/// Step 1, over the last `period` pairs (population statistics from running sums):
/// `beta = corr(a, b) * sd(a) / sd(b)`, `alpha = mean(a) - beta * mean(b)` and the residual
/// `r = a - (alpha + beta * b)`. Step 2, with `lag` the previous residual (0 when it is
/// missing) and `delta = r - lag`, over the last `period - 1` bars:
/// `gamma = (mean(delta * lag) - mean(delta) * mean(lag)) / (mean(lag^2) - mean(lag)^2)`,
/// the error `e = delta - gamma * lag`, and the output `gamma / sqrt(mean(e^2) / denominator)`.
/// The more negative, the stronger the evidence that the two series are cointegrated.
///
/// The rolling means of step 2 count only the values that exist, and where a window holds
/// none they fall back to the current value. NaN where a step is undefined: before the
/// second pair, when `b` is flat (zero deviation), when either series has no correlation,
/// or when the denominator or the error variance is zero.
///
/// Ported from mihakralj/pinescript (MIT), indicator `cointegration`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct Cointegration {
    period: usize,
    sa: NanWindow,
    sb: NanWindow,
    saa: NanWindow,
    sbb: NanWindow,
    sab: NanWindow,
    prev_resid: f64,
    m_dl: NanWindow,
    m_d: NanWindow,
    m_l: NanWindow,
    m_ll: NanWindow,
    m_se: NanWindow,
    value: f64,
}

/// Short name for [`Cointegration`].
pub type COINTEGRATION = Cointegration;

impl Cointegration {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD), or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is 1.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        let w = period - 1;
        Ok(Self {
            period,
            sa: NanWindow::new(period),
            sb: NanWindow::new(period),
            saa: NanWindow::new(period),
            sbb: NanWindow::new(period),
            sab: NanWindow::new(period),
            prev_resid: f64::NAN,
            m_dl: NanWindow::new(w),
            m_d: NanWindow::new(w),
            m_l: NanWindow::new(w),
            m_ll: NanWindow::new(w),
            m_se: NanWindow::new(w),
            value: f64::NAN,
        })
    }

    /// Current ADF statistic (NaN where it is undefined).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one value of each series; returns the statistic. A pair with a non-finite
    /// value is skipped (the state is unchanged and the current value is returned).
    pub fn update(&mut self, a: f64, b: f64) -> f64 {
        if !a.is_finite() || !b.is_finite() {
            return self.value;
        }
        self.sa.push(a);
        self.sb.push(b);
        self.saa.push(a * a);
        self.sbb.push(b * b);
        self.sab.push(a * b);
        let n = self.sa.count();
        let c = n as f64;
        let (mean_a, mean_b) = (self.sa.sum() / c, self.sb.sum() / c);
        let (mut corr, mut sd_a, mut sd_b) = (f64::NAN, 0.0, 0.0);
        if n > 1 {
            let cov = self.sab.sum() / c - mean_a * mean_b;
            sd_a = (self.saa.sum() / c - mean_a * mean_a).max(0.0).sqrt();
            sd_b = (self.sbb.sum() / c - mean_b * mean_b).max(0.0).sqrt();
            let den = sd_a * sd_b;
            if den != 0.0 {
                corr = cov / den;
            }
        }
        let resid = if corr.is_finite() && sd_a.is_finite() && sd_b.is_finite() && sd_b != 0.0 {
            let beta = corr * (sd_a / sd_b);
            let alpha = mean_a - beta * mean_b;
            a - (alpha + beta * b)
        } else {
            f64::NAN
        };
        let lag = if self.prev_resid.is_finite() { self.prev_resid } else { 0.0 };
        let delta = if resid.is_finite() { resid - lag } else { f64::NAN };
        self.prev_resid = resid;

        let dl = delta * lag;
        let ll = lag * lag;
        self.m_dl.push(dl);
        self.m_d.push(delta);
        self.m_l.push(lag);
        self.m_ll.push(ll);
        let mean_dl = self.m_dl.mean_or(dl);
        let mean_d = self.m_d.mean_or(delta);
        let mean_l = self.m_l.mean_or(lag);
        let mean_ll = self.m_ll.mean_or(ll);
        let num = mean_dl - mean_d * mean_l;
        let den = mean_ll - mean_l * mean_l;
        let (mut gamma, mut err) = (f64::NAN, f64::NAN);
        if num.is_finite() && den.is_finite() && den != 0.0 {
            gamma = num / den;
            err = delta - gamma * lag;
        }
        let se = err * err;
        self.m_se.push(se);
        let mse = self.m_se.mean_or(se);

        self.value = f64::NAN;
        if mse.is_finite() && den.is_finite() && den != 0.0 {
            let var_gamma = mse / den;
            if var_gamma.is_finite() && var_gamma > 0.0 {
                let se_gamma = var_gamma.sqrt();
                if se_gamma.is_finite() && se_gamma != 0.0 && gamma.is_finite() {
                    self.value = gamma / se_gamma;
                }
            }
        }
        self.value
    }

    /// Batch version: runs the streaming indicator over the two series.
    ///
    /// One value per pair. A pair with a non-finite value gives NaN and does not change the
    /// state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`], or
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// inputs differ in length.
    pub fn compute_pair(a: &[f64], b: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        run_pair(&mut ind, a, b, |x, p, q| x.update(p, q))
    }
}

impl Default for Cointegration {
    /// Settings: period 20.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for Cointegration {
    fn name(&self) -> &str {
        "COINTEGRATION"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.sa.count() > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.period).expect("period was validated");
    }
}

impl Display for Cointegration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "COINTEGRATION({})", self.period)
    }
}
