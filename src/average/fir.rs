use std::f64::consts::PI;
use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult, PriceType};

// =========================================================================
// FIR Filter Weight Kernels
// =========================================================================

/// Calculates Gaussian weights for ALMA / GWMA.
pub fn gaussian_weights(period: usize, offset: f64, sigma: f64) -> Vec<f64> {
    if period == 0 {
        return Vec::new();
    }
    let m = (1.0 - offset) * ((period - 1) as f64);
    let s = (period as f64) / sigma.max(0.001);
    let s2 = 2.0 * s * s;
    let mut weights = Vec::with_capacity(period);
    for k in 0..period {
        let diff = (k as f64) - m;
        weights.push((-diff * diff / s2).exp());
    }
    weights
}

/// Calculates Blackman window weights:
/// w_k = 0.42 - 0.5 * cos(2*pi*k/(p-1)) + 0.08 * cos(4*pi*k/(p-1))
pub fn blackman_weights(period: usize) -> Vec<f64> {
    if period <= 1 {
        return vec![1.0];
    }
    let mut weights = Vec::with_capacity(period);
    let denom = (period - 1) as f64;
    for k in 0..period {
        let ratio = (k as f64) / denom;
        let w = 0.42 - 0.5 * (2.0 * PI * ratio).cos() + 0.08 * (4.0 * PI * ratio).cos();
        weights.push(w.max(0.0));
    }
    weights
}

/// Calculates Bessel window weights for BWMA.
pub fn bessel_weights(period: usize, order: usize) -> Vec<f64> {
    if period <= 1 {
        return vec![1.0];
    }
    let scale = 2.0 / ((period - 1) as f64);
    let power = (order as f64) / 2.0 + 0.5;
    let mut weights = Vec::with_capacity(period);
    for i in 0..period {
        let x = (i as f64) * scale - 1.0;
        let arg = 1.0 - x * x;
        let w = if arg > 0.0 {
            if order == 0 {
                arg
            } else if order == 1 {
                arg * arg.sqrt()
            } else {
                arg.powf(power)
            }
        } else {
            0.0
        };
        weights.push(w);
    }
    weights
}

/// Calculates Fibonacci window weights.
pub fn fibonacci_weights(period: usize) -> Vec<f64> {
    if period == 0 {
        return Vec::new();
    }
    let mut fibs = Vec::with_capacity(period);
    let mut prev2 = 0.0;
    let mut prev1 = 1.0;
    for i in 0..period {
        let fib = if i < 2 { 1.0 } else { prev1 + prev2 };
        fibs.push(fib);
        prev2 = prev1;
        prev1 = fib;
    }
    // weights[0] applies to the newest bar, so the newest bar gets the largest weight.
    fibs.reverse();
    fibs
}

/// Calculates Hamming window weights:
/// w_k = 0.54 - 0.46 * cos(2*pi*k/(p-1))
pub fn hamming_weights(period: usize) -> Vec<f64> {
    if period <= 1 {
        return vec![1.0];
    }
    let denom = (period - 1) as f64;
    (0..period)
        .map(|k| 0.54 - 0.46 * (2.0 * PI * (k as f64) / denom).cos())
        .collect()
}

/// Calculates Hann (Hanning) window weights:
/// w_k = 0.5 * (1 - cos(2*pi*k/(p-1)))
pub fn hann_weights(period: usize) -> Vec<f64> {
    if period <= 1 {
        return vec![1.0];
    }
    let denom = (period - 1) as f64;
    (0..period)
        .map(|k| 0.5 * (1.0 - (2.0 * PI * (k as f64) / denom).cos()))
        .collect()
}

/// Calculates Henderson moving average weights (cubic polynomial trend filter).
pub fn henderson_weights(period: usize) -> Vec<f64> {
    let p = if period.is_multiple_of(2) { period + 1 } else { period };
    let m = ((p - 1) / 2) as f64;
    let m1 = m + 1.0;
    let m2 = m + 2.0;
    let m3 = m + 3.0;
    let denom = 8.0 * m3 * (m2 * m2 - 1.0) * (m2 * m2 - 4.0);

    let mut weights = Vec::with_capacity(p);
    for i in 0..p {
        let k = (i as f64) - m;
        let k2 = k * k;
        let w = (315.0 * (m1 * m1 - k2) * (m2 * m2 - k2) * (m3 * m3 - k2)) / denom;
        weights.push(w);
    }
    weights
}

/// Calculates Kaiser window weights using zeroth-order modified Bessel function.
pub fn kaiser_weights(period: usize, beta: f64) -> Vec<f64> {
    fn bessel_i0(x: f64) -> f64 {
        let mut sum = 1.0;
        let mut term = 1.0;
        let x_half = x / 2.0;
        for k in 1..25 {
            term *= (x_half / (k as f64)).powi(2);
            sum += term;
            if term < 1e-12 * sum {
                break;
            }
        }
        sum
    }

    if period <= 1 {
        return vec![1.0];
    }
    let denom_i0 = bessel_i0(beta);
    let n = (period - 1) as f64;
    let mut weights = Vec::with_capacity(period);
    for k in 0..period {
        let t = 2.0 * (k as f64) / n - 1.0;
        let arg_sq = (1.0 - t * t).max(0.0);
        let arg = arg_sq.sqrt();
        let w = if denom_i0 > 0.0 {
            bessel_i0(beta * arg) / denom_i0
        } else {
            1.0
        };
        weights.push(w);
    }
    weights
}

/// Calculates Lanczos (Sinc) window weights.
pub fn lanczos_weights(period: usize) -> Vec<f64> {
    if period <= 1 {
        return vec![1.0];
    }
    let nm1 = (period - 1) as f64;
    let mut weights = Vec::with_capacity(period);
    for k in 0..period {
        let x = 2.0 * (k as f64) / nm1 - 1.0;
        let pix = PI * x;
        let w = if pix.abs() < 1e-8 {
            1.0
        } else {
            pix.sin() / pix
        };
        weights.push(w);
    }
    weights
}

/// Calculates Pascal binomial weights (binomial coefficients).
pub fn pascal_weights(period: usize) -> Vec<f64> {
    if period == 0 {
        return Vec::new();
    }
    let n = period - 1;
    let mut weights = vec![0.0; period];
    weights[0] = 1.0;
    for i in 1..=n {
        let mut prev = 0.0;
        for w in weights.iter_mut().take(i + 1) {
            let cur = *w;
            *w = prev + cur;
            prev = cur;
        }
    }
    weights
}

/// Calculates Parzen cubic B-spline window weights.
pub fn parzen_weights(period: usize) -> Vec<f64> {
    if period <= 1 {
        return vec![1.0];
    }
    let n = period as f64;
    let mut weights = Vec::with_capacity(period);
    for k in 0..period {
        let u = 2.0 * ((k as f64) - (n - 1.0) / 2.0) / n;
        let abs_u = u.abs();
        let w = if abs_u <= 0.5 {
            1.0 - 6.0 * abs_u * abs_u * (1.0 - abs_u)
        } else if abs_u <= 1.0 {
            2.0 * (1.0 - abs_u).powi(3)
        } else {
            0.0
        };
        weights.push(w);
    }
    weights
}

/// Calculates half-period Sine window weights:
/// w_k = sin(pi * (k + 1) / period)
pub fn sine_weights(period: usize) -> Vec<f64> {
    if period == 0 {
        return Vec::new();
    }
    let p = period as f64;
    (0..period)
        .map(|k| (PI * ((k + 1) as f64) / p).sin().max(0.0))
        .collect()
}

/// Calculates Symmetric Triangular (SWMA / TRIMA) weights:
/// w_i = half + 1 - |i - half|
pub fn symmetric_triangular_weights(period: usize) -> Vec<f64> {
    if period == 0 {
        return Vec::new();
    }
    let half = ((period - 1) as f64) / 2.0;
    (0..period)
        .map(|i| (half + 1.0 - ((i as f64) - half).abs()).max(0.0))
        .collect()
}

/// Calculates Tukey (Tapered Cosine) window weights with alpha taper ratio.
pub fn tukey_weights(period: usize, alpha: f64) -> Vec<f64> {
    if period <= 1 {
        return vec![1.0];
    }
    let n = (period - 1) as f64;
    let a_n = alpha.clamp(0.0, 1.0) * n;
    let mut weights = Vec::with_capacity(period);
    for i in 0..period {
        let fi = i as f64;
        let w = if a_n > 0.0 {
            if fi < a_n / 2.0 {
                0.5 * (1.0 - (2.0 * PI * fi / a_n).cos())
            } else if fi > n - a_n / 2.0 {
                0.5 * (1.0 - (2.0 * PI * (n - fi) / a_n).cos())
            } else {
                1.0
            }
        } else {
            1.0
        };
        weights.push(w);
    }
    weights
}

/// Calculates linear increasing weights for Weighted Moving Average (WMA):
/// w_k = k + 1
pub fn linear_weights(period: usize) -> Vec<f64> {
    // weights[0] applies to the newest bar.
    (1..=period).rev().map(|k| k as f64).collect()
}

/// Calculates Least Squares Moving Average (LSMA / EPMA) weights.
pub fn least_squares_weights(period: usize) -> Vec<f64> {
    if period <= 1 {
        return vec![1.0];
    }
    let n = period as f64;
    let mut weights = Vec::with_capacity(period);
    for i in 0..period {
        // Linear regression weights evaluated at endpoint
        let w = 2.0 * ((2.0 * n - 1.0) - 3.0 * (i as f64)) / (n * (n + 1.0));
        weights.push(w);
    }
    weights
}

// =========================================================================
// Generic FIR filter
// =========================================================================

/// A high-performance Finite Impulse Response (FIR) moving average filter.
#[derive(Debug, Clone)]
pub struct FirMovingAverage {
    pub name: String,
    pub period: usize,
    pub price_type: PriceType,
    pub value: f64,
    pub count: usize,
    pub initialized: bool,
    weights: Vec<f64>,
    weights_sum: f64,
    buf: RingBuffer<f64>,
}

impl FirMovingAverage {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `weights` is empty or longer than [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD); [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if a weight is not finite; `CalculationError` if the weights sum to zero.
    pub fn new_checked(name: impl Into<String>, weights: Vec<f64>) -> IndicatorResult<Self> {
        if weights.is_empty() || weights.len() > crate::core::validate::MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod {
                period: weights.len(),
                max: crate::core::validate::MAX_PERIOD,
            });
        }
        if let Some(&w) = weights.iter().find(|w| !w.is_finite()) {
            return Err(IndicatorError::InvalidParameter {
                name: "weights",
                value: w,
                reason: "must all be finite",
            });
        }
        Self::new(name, weights)
    }

    /// Creates a new FIR filter with arbitrary custom weights.
    pub fn new(name: impl Into<String>, weights: Vec<f64>) -> IndicatorResult<Self> {
        let period = weights.len();
        if period == 0 {
            return Err(IndicatorError::CalculationError(
                "FIR filter period cannot be zero".into(),
            ));
        }
        let weights_sum: f64 = weights.iter().sum();
        if weights_sum.abs() < 1e-15 {
            return Err(IndicatorError::CalculationError(
                "Sum of FIR filter weights cannot be zero".into(),
            ));
        }

        Ok(Self {
            name: name.into(),
            period,
            price_type: PriceType::Close,
            value: f64::NAN,
            count: 0,
            initialized: false,
            weights,
            weights_sum,
            buf: RingBuffer::new(period),
        })
    }

    /// Feeds a new numeric value into the filter and returns the updated convolution.
    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.buf.push(val);
        self.count += 1;

        if !self.initialized && self.count >= self.period {
            self.initialized = true;
        }

        let len = self.buf.len();
        if len == 0 {
            self.value = f64::NAN;
            return self.value;
        }

        if len == self.period {
            let mut sum = 0.0;
            for i in 0..self.period {
                // buf[0] is newest, weights[0] applied to newest (or vice-versa as configured)
                sum += self.buf[i] * self.weights[i];
            }
            self.value = sum / self.weights_sum;
        } else {
            // Warm-up phase: dynamic re-weighting
            let mut sum = 0.0;
            let mut partial_wsum = 0.0;
            for i in 0..len {
                let w = self.weights[i];
                sum += self.buf[i] * w;
                partial_wsum += w;
            }
            self.value = if partial_wsum.abs() > 1e-15 {
                sum / partial_wsum
            } else {
                val
            };
        }

        self.value
    }

    /// Computes FIR convolution over an entire slice of data.
    pub fn compute_slice(data: &[f64], weights: &[f64]) -> IndicatorResult<Vec<f64>> {
        let p = weights.len();
        if p == 0 {
            return Err(IndicatorError::CalculationError("Empty weights".into()));
        }
        let wsum: f64 = weights.iter().sum();
        let mut out = Vec::with_capacity(data.len());

        for i in 0..data.len() {
            if i + 1 < p {
                out.push(f64::NAN);
            } else {
                let mut sum = 0.0;
                for k in 0..p {
                    sum += data[i - k] * weights[k];
                }
                out.push(sum / wsum);
            }
        }
        Ok(out)
    }
}

impl Display for FirMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}({})", self.name, self.period)
    }
}

impl Indicator for FirMovingAverage {
    fn name(&self) -> &str {
        &self.name
    }

    fn initialized(&self) -> bool {
        self.initialized
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.value = f64::NAN;
        self.count = 0;
        self.initialized = false;
        self.buf.clear();
    }
}

impl ValueIndicator for FirMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }
}

impl MovingAverage for FirMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

// =========================================================================
// Specialized FIR Indicator Implementations (34 Indicators)
// =========================================================================

macro_rules! impl_fir_indicator {
    ($struct_name:ident, $name_str:expr, $weights_expr:expr) => {
        #[derive(Debug, Clone)]
        pub struct $struct_name {
            inner: FirMovingAverage,
        }

        impl $struct_name {
            /// Strict constructor: validates `period` and never substitutes a value.
            ///
            /// # Errors
            /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
            /// if `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
            pub fn new_checked(period: usize) -> IndicatorResult<Self> {
                crate::core::validate::check_period("period", period, 1)?;
                Self::new(period)
            }

            /// Creates the indicator (lenient, kept for compatibility).
            ///
            /// Same as [`Self::new_checked`] for valid input; errors may use `CalculationError`
            /// and there is no upper limit on `period`.
            ///
            /// # Errors
            /// Returns an error if `period` is 0.
            pub fn new(period: usize) -> IndicatorResult<Self> {
                let weights = $weights_expr(period);
                let inner = FirMovingAverage::new($name_str, weights)?;
                Ok(Self { inner })
            }

            pub fn update_raw(&mut self, val: f64) -> f64 {
                self.inner.update_raw(val)
            }

            pub fn update_bar(&mut self, bar: &Bar) -> f64 {
                self.inner.update_raw(bar.close)
            }

            pub fn value(&self) -> f64 {
                self.inner.value()
            }

            pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
                let weights = $weights_expr(period);
                FirMovingAverage::compute_slice(data, &weights)
            }
        }

        impl Display for $struct_name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "{}({})", $name_str, self.inner.period)
            }
        }

        impl Indicator for $struct_name {
            fn name(&self) -> &str {
                $name_str
            }
            fn initialized(&self) -> bool {
                self.inner.initialized()
            }
            fn has_inputs(&self) -> bool {
                self.inner.has_inputs()
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
        }

        impl ValueIndicator for $struct_name {
            fn value(&self) -> f64 {
                self.inner.value()
            }
            fn update_raw(&mut self, val: f64) -> f64 {
                self.inner.update_raw(val)
            }
        }

        impl MovingAverage for $struct_name {
            fn period(&self) -> usize {
                self.inner.period()
            }
            fn count(&self) -> usize {
                self.inner.count()
            }
        }
    };
}

// 1. Blackman Moving Average (BLMA)
impl_fir_indicator!(BlackmanMovingAverage, "BlackmanMovingAverage", blackman_weights);
pub type BLMA = BlackmanMovingAverage;

// 2. Hamming Moving Average (HAMMA)
impl_fir_indicator!(HammingMovingAverage, "HammingMovingAverage", hamming_weights);
pub type HAMMA = HammingMovingAverage;

// 3. Hann (Hanning) Moving Average (HANMA)
impl_fir_indicator!(HannMovingAverage, "HannMovingAverage", hann_weights);
pub type HANMA = HannMovingAverage;

// 4. Henderson Moving Average (HEND)
impl_fir_indicator!(HendersonMovingAverage, "HendersonMovingAverage", henderson_weights);
pub type HEND = HendersonMovingAverage;

// 5. Fibonacci Weighted Moving Average (FWMA)
impl_fir_indicator!(FibonacciWeightedMovingAverage, "FibonacciWeightedMovingAverage", fibonacci_weights);
pub type FWMA = FibonacciWeightedMovingAverage;

// 6. Lanczos (Sinc) Moving Average (LANCZOS)
impl_fir_indicator!(LanczosMovingAverage, "LanczosMovingAverage", lanczos_weights);
pub type LANCZOS = LanczosMovingAverage;

// 7. Pascal Weighted Moving Average (PWMA)
impl_fir_indicator!(PascalWeightedMovingAverage, "PascalWeightedMovingAverage", pascal_weights);
pub type PWMA = PascalWeightedMovingAverage;

// 8. Parzen Window Moving Average (PARZEN)
impl_fir_indicator!(ParzenMovingAverage, "ParzenMovingAverage", parzen_weights);
pub type PARZEN = ParzenMovingAverage;

// 9. Sine Weighted Moving Average (SINEMA)
impl_fir_indicator!(SineWeightedMovingAverage, "SineWeightedMovingAverage", sine_weights);
pub type SINEMA = SineWeightedMovingAverage;

// 10. Symmetric Weighted Moving Average (SWMA)
impl_fir_indicator!(SymmetricWeightedMovingAverage, "SymmetricWeightedMovingAverage", symmetric_triangular_weights);
pub type SWMA = SymmetricWeightedMovingAverage;

// 11. Least Squares Moving Average (LSMA)
impl_fir_indicator!(LeastSquaresMovingAverage, "LeastSquaresMovingAverage", least_squares_weights);
pub type LSMA = LeastSquaresMovingAverage;

// 12. Kaiser Window Moving Average (KAISER)
#[derive(Debug, Clone)]
pub struct KaiserMovingAverage {
    inner: FirMovingAverage,
}

impl KaiserMovingAverage {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `beta` is not finite or outside `0.0..=1.0e3`.
    pub fn new_checked(period: usize, beta: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        crate::core::validate::check_range("beta", beta, 0.0, 1.0e3, "must be within 0.0..=1.0e3")?;
        Self::new(period, beta)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// Same as [`Self::new_checked`] for valid input; errors may use `CalculationError`
    /// and there is no upper limit on periods.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize, beta: f64) -> IndicatorResult<Self> {
        let weights = kaiser_weights(period, beta);
        let inner = FirMovingAverage::new("KaiserMovingAverage", weights)?;
        Ok(Self { inner })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }

    pub fn value(&self) -> f64 {
        self.inner.value()
    }

    pub fn compute_slice(data: &[f64], period: usize, beta: f64) -> IndicatorResult<Vec<f64>> {
        let weights = kaiser_weights(period, beta);
        FirMovingAverage::compute_slice(data, &weights)
    }
}
pub type KAISER = KaiserMovingAverage;

// 13. Tukey Window Moving Average (TUKEY)
#[derive(Debug, Clone)]
pub struct TukeyMovingAverage {
    inner: FirMovingAverage,
}

impl TukeyMovingAverage {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `alpha` is not finite or outside `0.0..=1.0`.
    pub fn new_checked(period: usize, alpha: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        crate::core::validate::check_range("alpha", alpha, 0.0, 1.0, "must be within 0.0..=1.0")?;
        Self::new(period, alpha)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `alpha` outside `0..=1` is clamped into that range.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize, alpha: f64) -> IndicatorResult<Self> {
        let weights = tukey_weights(period, alpha);
        let inner = FirMovingAverage::new("TukeyMovingAverage", weights)?;
        Ok(Self { inner })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }

    pub fn value(&self) -> f64 {
        self.inner.value()
    }
}
pub type TUKEY = TukeyMovingAverage;

// 14. Bessel-Weighted Moving Average (BWMA)
#[derive(Debug, Clone)]
pub struct BesselWeightedMovingAverage {
    inner: FirMovingAverage,
}

impl BesselWeightedMovingAverage {
    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize, order: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        Self::new(period, order)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// Same as [`Self::new_checked`] for valid input; errors may use `CalculationError`
    /// and there is no upper limit on periods.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(period: usize, order: usize) -> IndicatorResult<Self> {
        let weights = bessel_weights(period, order);
        let inner = FirMovingAverage::new("BesselWeightedMovingAverage", weights)?;
        Ok(Self { inner })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }

    pub fn value(&self) -> f64 {
        self.inner.value()
    }
}
pub type BWMA = BesselWeightedMovingAverage;

// 15. Spencer 15-Point Moving Average (SP15)
#[derive(Debug, Clone)]
pub struct Spencer15MovingAverage {
    inner: FirMovingAverage,
}

impl Spencer15MovingAverage {
    pub fn new() -> IndicatorResult<Self> {
        let weights = vec![
            -3.0, -6.0, -5.0, 3.0, 21.0, 46.0, 67.0, 74.0, 67.0, 46.0, 21.0, 3.0, -5.0, -6.0, -3.0,
        ];
        let inner = FirMovingAverage::new("Spencer15MovingAverage", weights)?;
        Ok(Self { inner })
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }

    pub fn value(&self) -> f64 {
        self.inner.value()
    }
}
pub type SP15 = Spencer15MovingAverage;

impl Default for Spencer15MovingAverage {
    /// Same as `new()`, which has no parameters.
    fn default() -> Self {
        Self::new().expect("no parameters to validate")
    }
}

// Standard traits for the FIR wrappers that have their own constructors
// (same delegation as `impl_fir_indicator!`).
macro_rules! impl_fir_wrapper_traits {
    ($struct_name:ident, $name_str:expr) => {
        impl Indicator for $struct_name {
            fn name(&self) -> &str {
                $name_str
            }
            fn initialized(&self) -> bool {
                self.inner.initialized()
            }
            fn has_inputs(&self) -> bool {
                self.inner.has_inputs()
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
        }

        impl ValueIndicator for $struct_name {
            fn value(&self) -> f64 {
                self.inner.value()
            }
            fn update_raw(&mut self, val: f64) -> f64 {
                self.inner.update_raw(val)
            }
        }

        impl MovingAverage for $struct_name {
            fn period(&self) -> usize {
                self.inner.period()
            }
            fn count(&self) -> usize {
                self.inner.count()
            }
        }
    };
}

impl_fir_wrapper_traits!(KaiserMovingAverage, "KaiserMovingAverage");
impl_fir_wrapper_traits!(TukeyMovingAverage, "TukeyMovingAverage");
impl_fir_wrapper_traits!(BesselWeightedMovingAverage, "BesselWeightedMovingAverage");
impl_fir_wrapper_traits!(Spencer15MovingAverage, "Spencer15MovingAverage");
