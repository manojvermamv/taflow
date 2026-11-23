//! Distribution CDFs of the source's position in its own recent min-max range.

use std::fmt::Display;

use super::shared1::{beta_reg, check_at_least, check_finite, check_int_range, gamma_p, ln_gamma, normal_cdf, run_slice, RangePosition};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Beta distribution CDF (BETADIST) of the source's position in its recent range.
///
/// `x = (source - min) / (max - min)` over the last `period` values (0.5 when the range is
/// 0), then the regularized incomplete beta function `I_x(alpha, beta)`: the probability
/// that a Beta(alpha, beta) variate is at or below `x`. Output in 0..=1. The incomplete
/// beta uses a Lentz continued fraction (at most 200 terms, tolerance 1e-10) with a
/// Lanczos log-gamma. While fewer than `period` values exist, the range is over all values
/// so far, so there is a value from the first input on. NaN if the result is not finite.
///
/// Ported from mihakralj/pinescript (MIT), indicator `betadist`.
///
/// Streaming: O(period) per update (the window is scanned for its min and max) plus the
/// continued fraction; memory O(period).
#[derive(Debug, Clone)]
pub struct BetaDistributionCdf {
    period: usize,
    alpha: f64,
    beta: f64,
    pos: RangePosition,
    count: usize,
    value: f64,
}

/// Short name for [`BetaDistributionCdf`].
pub type BETADIST = BetaDistributionCdf;

impl BetaDistributionCdf {
    /// Default normalization window.
    pub const DEFAULT_PERIOD: usize = 50;
    /// Default left shape `alpha`.
    pub const DEFAULT_ALPHA: f64 = 2.0;
    /// Default right shape `beta`.
    pub const DEFAULT_BETA: f64 = 2.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `period` is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `alpha` or `beta` is not finite or below 0.01.
    pub fn new_checked(period: usize, alpha: f64, beta: f64) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        check_at_least("alpha", alpha, 0.01, "must be finite and >= 0.01")?;
        check_at_least("beta", beta, 0.01, "must be finite and >= 0.01")?;
        Ok(Self { period, alpha, beta, pos: RangePosition::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, alpha: f64, beta: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, alpha, beta)?, data))
    }

    fn step(&mut self, v: f64) -> f64 {
        let x = self.pos.push(v);
        let y = beta_reg(x, self.alpha, self.beta);
        if y.is_finite() { y } else { f64::NAN }
    }

    fn clear(&mut self) {
        self.pos.clear();
    }
}

impl Default for BetaDistributionCdf {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_ALPHA, Self::DEFAULT_BETA).expect("default parameters are valid")
    }
}

value_common!(BetaDistributionCdf, "BETADIST");

impl Display for BetaDistributionCdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BETADIST({}, {}, {})", self.period, self.alpha, self.beta)
    }
}

/// Binomial distribution CDF (BINOMDIST) of the source's position in its recent range.
///
/// `p = (source - min) / (max - min)` over the last `period` values (0.5 when the range is
/// 0) is read as the success rate of `trials` independent trials, and the output is
/// `P(X <= threshold) = sum_{i=0..=min(threshold, trials)} C(trials, i) p^i (1-p)^(trials-i)`,
/// capped at 1. At `p = 0` the output is 1; at `p = 1` it is 1 if `threshold >= trials`,
/// else 0. The log binomial coefficients come from a Lanczos log-gamma. While fewer than
/// `period` values exist, the range is over all values so far, so there is a value from the
/// first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `binomdist`.
///
/// Streaming: O(period + threshold) per update (the window is scanned for its min and
/// max); memory O(period + threshold).
#[derive(Debug, Clone)]
pub struct BinomialDistributionCdf {
    period: usize,
    trials: usize,
    threshold: usize,
    ln_c: Vec<f64>,
    pos: RangePosition,
    count: usize,
    value: f64,
}

/// Short name for [`BinomialDistributionCdf`].
pub type BINOMDIST = BinomialDistributionCdf;

impl BinomialDistributionCdf {
    /// Default normalization window.
    pub const DEFAULT_PERIOD: usize = 50;
    /// Default number of trials `n`.
    pub const DEFAULT_TRIALS: usize = 20;
    /// Default threshold `k` in `P(X <= k)`.
    pub const DEFAULT_THRESHOLD: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `period` is below 2, or `period` or `trials` is 0 or above
    ///   [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `threshold` is above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize, trials: usize, threshold: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        check_period("trials", trials, 1)?;
        check_int_range("threshold", threshold, 0, crate::core::validate::MAX_PERIOD, "must be <= 100000")?;
        let n = trials as f64;
        let ln_c = (0..=threshold.min(trials))
            .map(|i| {
                let i = i as f64;
                ln_gamma(n + 1.0) - ln_gamma(i + 1.0) - ln_gamma(n - i + 1.0)
            })
            .collect();
        Ok(Self { period, trials, threshold, ln_c, pos: RangePosition::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, trials: usize, threshold: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, trials, threshold)?, data))
    }

    fn step(&mut self, v: f64) -> f64 {
        let p = self.pos.push(v);
        if p <= 0.0 {
            return 1.0;
        }
        if p >= 1.0 {
            return if self.threshold >= self.trials { 1.0 } else { 0.0 };
        }
        let (ln_p, ln_q) = (p.ln(), (1.0 - p).ln());
        let n = self.trials as f64;
        let cdf: f64 = self.ln_c.iter().enumerate().map(|(j, c)| (c + j as f64 * ln_p + (n - j as f64) * ln_q).exp()).sum();
        cdf.min(1.0)
    }

    fn clear(&mut self) {
        self.pos.clear();
    }
}

impl Default for BinomialDistributionCdf {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_TRIALS, Self::DEFAULT_THRESHOLD).expect("default parameters are valid")
    }
}

value_common!(BinomialDistributionCdf, "BINOMDIST");

impl Display for BinomialDistributionCdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BINOMDIST({}, {}, {})", self.period, self.trials, self.threshold)
    }
}

/// Exponential distribution CDF (EXPDIST) of the source's position in its recent range.
///
/// `x = (source - min) / (max - min)` over the last `period` values (0.5 when the range is
/// 0), then `1 - e^(-lambda * x)` (0 at `x = 0`). Output in 0..1. While fewer than `period`
/// values exist, the range is over all values so far, so there is a value from the first
/// input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `expdist`.
///
/// Streaming: O(period) per update (the window is scanned for its min and max); memory
/// O(period).
#[derive(Debug, Clone)]
pub struct ExponentialDistributionCdf {
    period: usize,
    lambda: f64,
    pos: RangePosition,
    count: usize,
    value: f64,
}

/// Short name for [`ExponentialDistributionCdf`].
pub type EXPDIST = ExponentialDistributionCdf;

impl ExponentialDistributionCdf {
    /// Default normalization window.
    pub const DEFAULT_PERIOD: usize = 50;
    /// Default rate `lambda`.
    pub const DEFAULT_LAMBDA: f64 = 3.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is outside 2..=5000, or `lambda` is not finite or below 0.01.
    pub fn new_checked(period: usize, lambda: f64) -> IndicatorResult<Self> {
        check_int_range("period", period, 2, 5000, "must be in 2..=5000")?;
        check_at_least("lambda", lambda, 0.01, "must be finite and >= 0.01")?;
        Ok(Self { period, lambda, pos: RangePosition::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, lambda: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, lambda)?, data))
    }

    fn step(&mut self, v: f64) -> f64 {
        let x = self.pos.push(v);
        if x <= 0.0 { 0.0 } else { 1.0 - (-self.lambda * x).exp() }
    }

    fn clear(&mut self) {
        self.pos.clear();
    }
}

impl Default for ExponentialDistributionCdf {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_LAMBDA).expect("default parameters are valid")
    }
}

value_common!(ExponentialDistributionCdf, "EXPDIST");

impl Display for ExponentialDistributionCdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EXPDIST({}, {})", self.period, self.lambda)
    }
}

/// F distribution CDF (FDIST) of the source's position in its recent range.
///
/// `x = (source - min) / (max - min)` over the last `period` values (0.5 when the range is
/// 0) is read as an F statistic with `d1` and `d2` degrees of freedom: the output is
/// `I_t(d1 / 2, d2 / 2)` with `t = d1 * x / (d1 * x + d2)`, the regularized incomplete beta
/// function (Lentz continued fraction, at most 200 terms, tolerance 1e-10, Lanczos
/// log-gamma). Output in 0..=1. While fewer than `period` values exist, the range is over
/// all values so far, so there is a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `fdist`.
///
/// Streaming: O(period) per update (the window is scanned for its min and max) plus the
/// continued fraction; memory O(period).
#[derive(Debug, Clone)]
pub struct FDistributionCdf {
    period: usize,
    d1: f64,
    d2: f64,
    pos: RangePosition,
    count: usize,
    value: f64,
}

/// Short name for [`FDistributionCdf`].
pub type FDIST = FDistributionCdf;

impl FDistributionCdf {
    /// Default normalization window.
    pub const DEFAULT_PERIOD: usize = 50;
    /// Default numerator degrees of freedom.
    pub const DEFAULT_D1: f64 = 5.0;
    /// Default denominator degrees of freedom.
    pub const DEFAULT_D2: f64 = 5.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `period` is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `d1`
    ///   or `d2` is not finite or below 0.1.
    pub fn new_checked(period: usize, d1: f64, d2: f64) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        check_at_least("d1", d1, 0.1, "must be finite and >= 0.1")?;
        check_at_least("d2", d2, 0.1, "must be finite and >= 0.1")?;
        Ok(Self { period, d1, d2, pos: RangePosition::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, d1: f64, d2: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, d1, d2)?, data))
    }

    fn step(&mut self, v: f64) -> f64 {
        let x = self.pos.push(v).max(0.0);
        let denom = self.d1 * x + self.d2;
        if denom.is_nan() || denom <= 0.0 {
            return f64::NAN;
        }
        let y = beta_reg(self.d1 * x / denom, self.d1 / 2.0, self.d2 / 2.0);
        if y.is_finite() { y } else { f64::NAN }
    }

    fn clear(&mut self) {
        self.pos.clear();
    }
}

impl Default for FDistributionCdf {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_D1, Self::DEFAULT_D2).expect("default parameters are valid")
    }
}

value_common!(FDistributionCdf, "FDIST");

impl Display for FDistributionCdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FDIST({}, {}, {})", self.period, self.d1, self.d2)
    }
}

/// Gamma distribution CDF (GAMMADIST) of the source's position in its recent range.
///
/// `x = (source - min) / (max - min)` over the last `period` values (0.5 when the range is
/// 0), then the regularized lower incomplete gamma function `P(shape, rate * x)`: a series
/// expansion below `shape + 1`, else a Lentz continued fraction (at most 200 terms,
/// tolerance 1e-10, Lanczos log-gamma). Output in 0..=1. While fewer than `period` values
/// exist, the range is over all values so far, so there is a value from the first input on.
/// NaN if the result is not finite.
///
/// Ported from mihakralj/pinescript (MIT), indicator `gammadist`.
///
/// Streaming: O(period) per update (the window is scanned for its min and max) plus the
/// series; memory O(period).
#[derive(Debug, Clone)]
pub struct GammaDistributionCdf {
    period: usize,
    shape: f64,
    rate: f64,
    pos: RangePosition,
    count: usize,
    value: f64,
}

/// Short name for [`GammaDistributionCdf`].
pub type GAMMADIST = GammaDistributionCdf;

impl GammaDistributionCdf {
    /// Default normalization window.
    pub const DEFAULT_PERIOD: usize = 50;
    /// Default shape `alpha`.
    pub const DEFAULT_SHAPE: f64 = 2.0;
    /// Default rate `beta` (multiplies the normalized position).
    pub const DEFAULT_RATE: f64 = 3.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `period` is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `shape` or `rate` is not finite or below 0.01.
    pub fn new_checked(period: usize, shape: f64, rate: f64) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        check_at_least("shape", shape, 0.01, "must be finite and >= 0.01")?;
        check_at_least("rate", rate, 0.01, "must be finite and >= 0.01")?;
        Ok(Self { period, shape, rate, pos: RangePosition::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, shape: f64, rate: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, shape, rate)?, data))
    }

    fn step(&mut self, v: f64) -> f64 {
        let x = self.pos.push(v);
        let y = gamma_p(self.shape, (x * self.rate).max(0.0));
        if y.is_finite() { y } else { f64::NAN }
    }

    fn clear(&mut self) {
        self.pos.clear();
    }
}

impl Default for GammaDistributionCdf {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_SHAPE, Self::DEFAULT_RATE).expect("default parameters are valid")
    }
}

value_common!(GammaDistributionCdf, "GAMMADIST");

impl Display for GammaDistributionCdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GAMMADIST({}, {}, {})", self.period, self.shape, self.rate)
    }
}

/// Log-normal distribution CDF (LOGNORMDIST) of the source's position in its recent range.
///
/// `x = (source - min) / (max - min)` over the last `period` values (0.5 when the range is
/// 0), floored at 1e-10, then `Phi((ln(x) - mu) / sigma)`, where `Phi` is the standard
/// normal CDF by the Abramowitz and Stegun rational approximation 26.2.17 (absolute error
/// below about 7.5e-8). Output in 0..1. While fewer than `period` values exist, the range
/// is over all values so far, so there is a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `lognormdist`.
///
/// Streaming: O(period) per update (the window is scanned for its min and max); memory
/// O(period).
#[derive(Debug, Clone)]
pub struct LogNormalDistributionCdf {
    period: usize,
    mu: f64,
    sigma: f64,
    pos: RangePosition,
    count: usize,
    value: f64,
}

/// Short name for [`LogNormalDistributionCdf`].
pub type LOGNORMDIST = LogNormalDistributionCdf;

impl LogNormalDistributionCdf {
    /// Default normalization window.
    pub const DEFAULT_PERIOD: usize = 50;
    /// Default location `mu` (mean of `ln x`).
    pub const DEFAULT_MU: f64 = 0.0;
    /// Default scale `sigma` (standard deviation of `ln x`).
    pub const DEFAULT_SIGMA: f64 = 1.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is outside 2..=5000, `mu` is not finite, or `sigma` is not finite or below 0.01.
    pub fn new_checked(period: usize, mu: f64, sigma: f64) -> IndicatorResult<Self> {
        check_int_range("period", period, 2, 5000, "must be in 2..=5000")?;
        check_finite("mu", mu)?;
        check_at_least("sigma", sigma, 0.01, "must be finite and >= 0.01")?;
        Ok(Self { period, mu, sigma, pos: RangePosition::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, mu: f64, sigma: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, mu, sigma)?, data))
    }

    fn step(&mut self, v: f64) -> f64 {
        let x = self.pos.push(v).max(1e-10);
        normal_cdf((x.ln() - self.mu) / self.sigma)
    }

    fn clear(&mut self) {
        self.pos.clear();
    }
}

impl Default for LogNormalDistributionCdf {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_MU, Self::DEFAULT_SIGMA).expect("default parameters are valid")
    }
}

value_common!(LogNormalDistributionCdf, "LOGNORMDIST");

impl Display for LogNormalDistributionCdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LOGNORMDIST({}, {}, {})", self.period, self.mu, self.sigma)
    }
}
