use std::fmt::Display;

use super::shared1::{check_at_least, check_finite, check_int_range, gamma_p, run_slice, RangePosition};
use super::shared2::beta_reg_t;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;

/// Normal distribution CDF (NORMDIST) of the source's z-score in its recent window.
///
/// Over the last `period` values (all values so far while fewer exist): `mean`, the
/// population standard deviation `sd = sqrt(E[x^2] - mean^2)` (0 when that is not
/// positive), `z = (x - mean) / sd` (0 when `sd` is 0), then `z' = (z - mu) / sigma` and
/// the output `0.5 * (1 + erf(z' / sqrt(2)))`, with `erf` by the three-term Abramowitz and
/// Stegun approximation 7.1.25 (absolute error below about 2.5e-5). On the first value the
/// output is 0.5. Output in 0..1.
///
/// Ported from mihakralj/pinescript (MIT), indicator `normdist`.
///
/// Streaming: O(period) per update (the window sums are rebuilt on every update, as the
/// sources do, so the variance cannot drift); memory O(period).
#[derive(Debug, Clone)]
pub struct NormalDistributionCdf {
    period: usize,
    mu: f64,
    sigma: f64,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`NormalDistributionCdf`].
pub type NORMDIST = NormalDistributionCdf;

impl NormalDistributionCdf {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 50;
    /// Default mean shift `mu`.
    pub const DEFAULT_MU: f64 = 0.0;
    /// Default scale `sigma`.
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
        Ok(Self { period, mu, sigma, buf: RingBuffer::new(period), count: 0, value: f64::NAN })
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
        self.buf.push(v);
        let n = self.buf.len();
        if n < 2 {
            return 0.5;
        }
        // Newest first, as the sources sum.
        let (mut sum, mut sum_sq) = (0.0, 0.0);
        for k in 0..n {
            let w = self.buf[k];
            sum += w;
            sum_sq += w * w;
        }
        let count = n as f64;
        let mean = sum / count;
        let variance = sum_sq / count - mean * mean;
        let sd = if variance > 0.0 { variance.sqrt() } else { 0.0 };
        let z = if sd > 0.0 { (v - mean) / sd } else { 0.0 };
        let z_final = (z - self.mu) / self.sigma;
        let x = z_final / 2.0_f64.sqrt();
        let ax = x.abs();
        let t = 1.0 / (1.0 + 0.47047 * ax);
        let t2 = t * t;
        let t3 = t2 * t;
        let erf_approx = 1.0 - (0.3480242 * t + -0.0958798 * t2 + 0.7478556 * t3) * (-(ax * ax)).exp();
        let erf = if x >= 0.0 { erf_approx } else { -erf_approx };
        let result = 0.5 * (1.0 + erf);
        if result.is_finite() { result } else { f64::NAN }
    }

    fn clear(&mut self) {
        self.buf.clear();
    }
}

impl Default for NormalDistributionCdf {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_MU, Self::DEFAULT_SIGMA).expect("default parameters are valid")
    }
}

value_common!(NormalDistributionCdf, "NORMDIST");

impl Display for NormalDistributionCdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NORMDIST({}, {}, {})", self.period, self.mu, self.sigma)
    }
}

/// Poisson distribution CDF (POISSONDIST) with a rate taken from the source's position in
/// its recent range.
///
/// `x = (source - min) / (max - min)` over the last `period` values (0.5 when the range is
/// 0; all values so far while fewer exist), `lambda = x * lambda_scale`, and the output is
/// `P(X <= k) = 1 - P(k + 1, lambda)` with `P` the regularized lower incomplete gamma
/// function (series or Lentz continued fraction, at most 200 terms, tolerance 1e-10,
/// Lanczos log-gamma); 1 when `lambda` is 0. A high value in the range gives a high rate
/// and so a low reading. Output in 0..=1, from the first value on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `poissondist`.
///
/// Streaming: O(period) per update (the window is scanned for its min and max); memory
/// O(period).
#[derive(Debug, Clone)]
pub struct PoissonDistributionCdf {
    period: usize,
    threshold: usize,
    lambda_scale: f64,
    pos: RangePosition,
    count: usize,
    value: f64,
}

/// Short name for [`PoissonDistributionCdf`].
pub type POISSONDIST = PoissonDistributionCdf;

impl PoissonDistributionCdf {
    /// Default normalization window.
    pub const DEFAULT_PERIOD: usize = 50;
    /// Default event-count threshold `k`.
    pub const DEFAULT_THRESHOLD: usize = 5;
    /// Default scale from the range position to the rate `lambda`.
    pub const DEFAULT_LAMBDA_SCALE: f64 = 10.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is outside 2..=5000, `threshold` is above 1000, or `lambda_scale` is not finite or
    /// below 0.01.
    pub fn new_checked(period: usize, threshold: usize, lambda_scale: f64) -> IndicatorResult<Self> {
        check_int_range("period", period, 2, 5000, "must be in 2..=5000")?;
        check_int_range("threshold", threshold, 0, 1000, "must be in 0..=1000")?;
        check_at_least("lambda_scale", lambda_scale, 0.01, "must be finite and >= 0.01")?;
        Ok(Self { period, threshold, lambda_scale, pos: RangePosition::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, threshold: usize, lambda_scale: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, threshold, lambda_scale)?, data))
    }

    fn step(&mut self, v: f64) -> f64 {
        let x = self.pos.push(v);
        let lambda = (x * self.lambda_scale).max(0.0);
        let result = if lambda <= 0.0 { 1.0 } else { 1.0 - gamma_p(self.threshold as f64 + 1.0, lambda) };
        if result.is_finite() { result } else { f64::NAN }
    }

    fn clear(&mut self) {
        self.pos.clear();
    }
}

impl Default for PoissonDistributionCdf {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_THRESHOLD, Self::DEFAULT_LAMBDA_SCALE)
            .expect("default parameters are valid")
    }
}

value_common!(PoissonDistributionCdf, "POISSONDIST");

impl Display for PoissonDistributionCdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "POISSONDIST({}, {}, {})", self.period, self.threshold, self.lambda_scale)
    }
}

/// Student's t distribution CDF (TDIST) of the source's position in its recent range.
///
/// `x = (source - min) / (max - min)` over the last `period` values (0.5 when the range is
/// 0) is mapped to `t = 6 * (x - 0.5)`, and the output is the t CDF with `df` degrees of
/// freedom: `1 - I/2` for `t >= 0`, else `I/2`, where `I = I_{df/(df+t^2)}(df/2, 1/2)`.
///
/// While fewer than `period` values exist, the window also holds a 0 (the sources read the
/// missing bars before the first one as 0), so the min is at most 0 and the max at least 0.
/// The incomplete beta follows the sources exactly, including a continued fraction that
/// leaves out its leading term (results differ from the textbook CDF by a few percent).
/// Output in 0..=1, from the first value on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `tdist`.
///
/// Streaming: O(period) per update (the window is scanned for its min and max) plus the
/// continued fraction; memory O(period).
#[derive(Debug, Clone)]
pub struct StudentTDistributionCdf {
    period: usize,
    df: f64,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`StudentTDistributionCdf`].
pub type TDIST = StudentTDistributionCdf;

impl StudentTDistributionCdf {
    /// Default normalization window.
    pub const DEFAULT_PERIOD: usize = 50;
    /// Default degrees of freedom.
    pub const DEFAULT_DF: f64 = 5.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is outside 1..=5000, or `df` is not finite or below 0.1.
    pub fn new_checked(period: usize, df: f64) -> IndicatorResult<Self> {
        check_int_range("period", period, 1, 5000, "must be in 1..=5000")?;
        check_at_least("df", df, 0.1, "must be finite and >= 0.1")?;
        Ok(Self { period, df, buf: RingBuffer::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, df: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, df)?, data))
    }

    fn step(&mut self, s: f64) -> f64 {
        self.buf.push(s);
        let (mut hi, mut lo) = (self.buf.max(), self.buf.min());
        if !self.buf.is_full() {
            hi = hi.max(0.0);
            lo = lo.min(0.0);
        }
        let range = hi - lo;
        let x = if range == 0.0 { 0.5 } else { (s - lo) / range };
        let t = (x - 0.5) * 6.0;
        let denom = self.df + t * t;
        if denom.is_nan() || denom <= 0.0 {
            return f64::NAN;
        }
        let ibeta = beta_reg_t(self.df / denom, self.df / 2.0, 0.5);
        if !ibeta.is_finite() {
            return f64::NAN;
        }
        if t >= 0.0 { 1.0 - 0.5 * ibeta } else { 0.5 * ibeta }
    }

    fn clear(&mut self) {
        self.buf.clear();
    }
}

impl Default for StudentTDistributionCdf {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_DF).expect("default parameters are valid")
    }
}

value_common!(StudentTDistributionCdf, "TDIST");

impl Display for StudentTDistributionCdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TDIST({}, {})", self.period, self.df)
    }
}

/// Weibull distribution CDF (WEIBULLDIST) of the source's position in its recent range:
/// `1 - e^(-(x / scale)^shape)`.
///
/// `x = (source - min) / (max - min)` over the last `max(period, 2)` values (0.5 when the
/// range is 0). While fewer values exist, the window also holds a 0 (the sources read the
/// missing bars before the first one as 0). With `period = 1` the sources compare the value
/// with the one before it, so the window is 2. Output in 0..1, from the first value on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `weibulldist`.
///
/// Streaming: O(period) per update (the window is scanned for its min and max); memory
/// O(period).
#[derive(Debug, Clone)]
pub struct WeibullDistributionCdf {
    period: usize,
    shape: f64,
    scale: f64,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`WeibullDistributionCdf`].
pub type WEIBULLDIST = WeibullDistributionCdf;

impl WeibullDistributionCdf {
    /// Default normalization window.
    pub const DEFAULT_PERIOD: usize = 50;
    /// Default shape `k`.
    pub const DEFAULT_SHAPE: f64 = 2.0;
    /// Default scale `lambda`.
    pub const DEFAULT_SCALE: f64 = 0.5;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is outside 1..=1000, or `shape` or `scale` is not finite or below 0.01.
    pub fn new_checked(period: usize, shape: f64, scale: f64) -> IndicatorResult<Self> {
        check_int_range("period", period, 1, 1000, "must be in 1..=1000")?;
        check_at_least("shape", shape, 0.01, "must be finite and >= 0.01")?;
        check_at_least("scale", scale, 0.01, "must be finite and >= 0.01")?;
        Ok(Self { period, shape, scale, buf: RingBuffer::new(period.max(2)), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, shape: f64, scale: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, shape, scale)?, data))
    }

    fn step(&mut self, cur: f64) -> f64 {
        self.buf.push(cur);
        let (mut hi, mut lo) = (self.buf.max(), self.buf.min());
        if !self.buf.is_full() {
            hi = hi.max(0.0);
            lo = lo.min(0.0);
        }
        let range = hi - lo;
        let x = if range == 0.0 { 0.5 } else { (cur - lo) / range };
        let raised = (x.max(0.0) / self.scale).powf(self.shape);
        let value = 1.0 - (-raised).exp();
        if value.is_finite() { value } else { f64::NAN }
    }

    fn clear(&mut self) {
        self.buf.clear();
    }
}

impl Default for WeibullDistributionCdf {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_SHAPE, Self::DEFAULT_SCALE).expect("default parameters are valid")
    }
}

value_common!(WeibullDistributionCdf, "WEIBULLDIST");

impl Display for WeibullDistributionCdf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WEIBULLDIST({}, {}, {})", self.period, self.shape, self.scale)
    }
}
