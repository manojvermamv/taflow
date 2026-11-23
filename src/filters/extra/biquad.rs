//! Second-order (biquad) low-pass filters: Butterworth, Chebyshev I and II, elliptic and
//! Bessel. All of them return the price itself on the first two inputs and run the
//! recursion from the third input on.

use std::f64::consts::PI;
use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::{check_period, check_range};

/// The last two inputs and outputs of a second-order recursion.
#[derive(Debug, Clone, Copy)]
struct History2 {
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl History2 {
    const EMPTY: Self = Self { x1: f64::NAN, x2: f64::NAN, y1: f64::NAN, y2: f64::NAN };

    fn push(&mut self, x: f64, y: f64) {
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
    }
}

// =========================================================================
// Butterworth (bilinear biquad)
// =========================================================================

/// Second-order Butterworth low-pass filter (BUTTER), in biquad form.
///
/// With `w = 2 * pi / length`, `alpha = sin(w) / sqrt(2)` and `c = cos(w)`, the output is
/// `(b0 * x + b1 * x[1] + b2 * x[2] - a1 * y[1] - a2 * y[2]) / a0`, where
/// `a0 = 1 + alpha`, `a1 = -2c`, `a2 = 1 - alpha`, `b0 = b2 = (1 - c) / 2` and `b1 = 1 - c`.
/// Cycles shorter than `length` bars are damped with a maximally flat passband.
///
/// Warm-up: the first two outputs are the inputs themselves; the recursion starts on the
/// third input, so there is a value from the first input on.
///
/// This is not taflow's [`EhlersButterworth2Pole`](crate::filters::EhlersButterworth2Pole),
/// which uses Ehlers' exponential pole placement and a `(1, 2, 1) / 4` input weighting.
///
/// Ported from mihakralj/pinescript (MIT), indicator `butter`. The indicator `butter2` of the
/// same collection computes the identical filter.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct ButterworthBiquadFilter {
    length: usize,
    b0: f64,
    b1: f64,
    b2: f64,
    a0: f64,
    a1: f64,
    a2: f64,
    hist: History2,
    value: f64,
    count: usize,
}

/// Short name for [`ButterworthBiquadFilter`].
pub type BUTTER = ButterworthBiquadFilter;

impl ButterworthBiquadFilter {
    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `length`
    /// is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 2)?;
        let omega = 2.0 * PI / length as f64;
        let (s, c) = (omega.sin(), omega.cos());
        let alpha = s / std::f64::consts::SQRT_2;
        Ok(Self {
            length,
            b0: (1.0 - c) / 2.0,
            b1: 1.0 - c,
            b2: (1.0 - c) / 2.0,
            a0: 1.0 + alpha,
            a1: -2.0 * c,
            a2: 1.0 - alpha,
            hist: History2::EMPTY,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let h = self.hist;
        let y = if self.count < 2 {
            x
        } else {
            (self.b0 * x + self.b1 * h.x1 + self.b2 * h.x2 - self.a1 * h.y1 - self.a2 * h.y2) / self.a0
        };
        self.hist.push(x, y);
        y
    }

    fn clear(&mut self) {
        self.hist = History2::EMPTY;
        self.value = f64::NAN;
        self.count = 0;
    }
}

single_output_filter!(ButterworthBiquadFilter, "BUTTER");

impl Display for ButterworthBiquadFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BUTTER({})", self.length)
    }
}

// =========================================================================
// Chebyshev type I
// =========================================================================

/// Second-order Chebyshev type I low-pass filter (CHEBY1).
///
/// A biquad from the analogue Chebyshev I prototype for the passband `ripple` (dB), mapped by
/// the bilinear transform with the cutoff `2 * pi / length` pre-warped:
/// `t = tan(pi / length)`, `eps = sqrt(10^(ripple / 10) - 1)`, `mu = asinh(1 / eps) / 2`,
/// pole `sigma = -sinh(mu) * t`, `omega = cosh(mu) * t`, `k = sigma^2 + omega^2`; then
/// `y = (k * (x + 2 x[1] + x[2]) - (2k - 2) * y[1] - (1 + 2 sigma + k) * y[2]) / (1 - 2 sigma + k)`
/// with each coefficient divided by the last term before use. It rolls off faster than a
/// Butterworth filter at the cost of ripple in the passband.
///
/// Warm-up: the first two outputs are the inputs themselves.
///
/// Ported from mihakralj/pinescript (MIT), indicator `cheby1`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct ChebyshevType1Filter {
    length: usize,
    ripple: f64,
    b: [f64; 3],
    a1: f64,
    a2: f64,
    hist: History2,
    value: f64,
    count: usize,
}

/// Short name for [`ChebyshevType1Filter`].
pub type CHEBY1 = ChebyshevType1Filter;

impl ChebyshevType1Filter {
    /// Default cutoff period.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Default passband ripple in dB.
    pub const DEFAULT_RIPPLE: f64 = 1.0;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `length`
    ///   is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `ripple`
    ///   is not finite or below 0.01.
    pub fn new_checked(length: usize, ripple: f64) -> IndicatorResult<Self> {
        check_period("length", length, 2)?;
        check_range("ripple", ripple, 0.01, f64::MAX, "must be finite and >= 0.01")?;
        let wc = 2.0 * PI / length as f64;
        let wc_tan = (wc / 2.0).tan();
        let epsilon = (10f64.powf(ripple / 10.0) - 1.0).sqrt();
        let asinh_inv_eps = (1.0 / epsilon + (1.0 / (epsilon * epsilon) + 1.0).sqrt()).ln();
        let mu = asinh_inv_eps / 2.0;
        let sinh_mu = (mu.exp() - (-mu).exp()) / 2.0;
        let cosh_mu = (mu.exp() + (-mu).exp()) / 2.0;
        let sigma = -sinh_mu * wc_tan;
        let omega_d = cosh_mu * wc_tan;
        let k = sigma * sigma + omega_d * omega_d;
        let a0z = 1.0 - 2.0 * sigma + k;
        let a1z = 2.0 * k - 2.0;
        let a2z = 1.0 + 2.0 * sigma + k;
        let b = [k / a0z, 2.0 * k / a0z, k / a0z];
        let (a1, a2) = (a1z / a0z, a2z / a0z);
        if !(a0z.is_finite() && a0z != 0.0 && b.iter().chain([a1, a2].iter()).all(|c| c.is_finite())) {
            return Err(IndicatorError::InvalidParameter {
                name: "ripple",
                value: ripple,
                reason: "gives non-finite filter coefficients",
            });
        }
        Ok(Self { length, ripple, b, a1, a2, hist: History2::EMPTY, value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize, ripple: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length, ripple)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let h = self.hist;
        let y = if self.count < 2 {
            x
        } else {
            self.b[0] * x + self.b[1] * h.x1 + self.b[2] * h.x2 - self.a1 * h.y1 - self.a2 * h.y2
        };
        self.hist.push(x, y);
        y
    }

    fn clear(&mut self) {
        self.hist = History2::EMPTY;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for ChebyshevType1Filter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_RIPPLE).expect("default parameters are valid")
    }
}

single_output_filter!(ChebyshevType1Filter, "CHEBY1");

impl Display for ChebyshevType1Filter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CHEBY1({}, {})", self.length, self.ripple)
    }
}

// =========================================================================
// Chebyshev type II
// =========================================================================

/// Second-order Chebyshev type II (inverse Chebyshev) low-pass filter (CHEBY2).
///
/// A biquad from an analogue prototype with the stopband `attenuation` (dB): with
/// `W = 2 tan(pi / length)`, `eps = 1 / sqrt(10^(attenuation / 10) - 1)` and
/// `mu = asinh(1 / eps) / 2`, the pole is `sigma = -W sinh(mu) / sqrt(2)`,
/// `omega = W cosh(mu) / sqrt(2)` and the zero `omega_z = W / cos(pi / 4)`. The bilinear
/// transform gives `y = B0 x + B1 x[1] + B2 x[2] - A1 y[1] - A2 y[2]`, and the `B`
/// coefficients are rescaled so the gain at zero frequency is exactly 1. The passband is
/// flat; the ripple sits in the stopband.
///
/// Warm-up: the first two outputs are the inputs themselves.
///
/// Ported from mihakralj/pinescript (MIT), indicator `cheby2`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct ChebyshevType2Filter {
    length: usize,
    attenuation: f64,
    b: [f64; 3],
    a1: f64,
    a2: f64,
    hist: History2,
    value: f64,
    count: usize,
}

/// Short name for [`ChebyshevType2Filter`].
pub type CHEBY2 = ChebyshevType2Filter;

impl ChebyshevType2Filter {
    /// Default cutoff period.
    pub const DEFAULT_LENGTH: usize = 10;
    /// Default stopband attenuation in dB.
    pub const DEFAULT_ATTENUATION: f64 = 5.0;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `length`
    ///   is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `attenuation` is not finite, below 0.1, or so large that the coefficients are not
    ///   finite (above roughly 3000 dB).
    pub fn new_checked(length: usize, attenuation: f64) -> IndicatorResult<Self> {
        check_period("length", length, 2)?;
        check_range("attenuation", attenuation, 0.1, f64::MAX, "must be finite and >= 0.1")?;
        let wc = 2.0 * PI / length as f64;
        let w = 2.0 * (wc / 2.0).tan();
        let ripple = 10f64.powf(attenuation / 10.0) - 1.0;
        let epsilon = if ripple > 0.0 { 1.0 / ripple.sqrt() } else { f64::NAN };
        let asinh_inv_eps = (1.0 / epsilon + (1.0 / (epsilon * epsilon) + 1.0).sqrt()).ln();
        let mu = asinh_inv_eps / 2.0;
        let sinh_mu = (mu.exp() - (-mu).exp()) / 2.0;
        let cosh_mu = (mu.exp() + (-mu).exp()) / 2.0;
        let sqrt2 = 2f64.sqrt();
        let sigma_p = (-w * sinh_mu) / sqrt2;
        let omega_p = (w * cosh_mu) / sqrt2;
        let omega_z = w / (PI / 4.0).cos();
        let kp = sigma_p * sigma_p + omega_p * omega_p;
        let kz = omega_z * omega_z;
        let dc_gain = if kp != 0.0 { kz / kp } else { f64::NAN };
        let a0z = 1.0 - 2.0 * sigma_p + kp;
        let a1z = 2.0 * kp - 2.0;
        let a2z = 1.0 + 2.0 * sigma_p + kp;
        let b0z = dc_gain * (1.0 + kz);
        let b1z = dc_gain * (2.0 * kz - 2.0);
        let b2z = dc_gain * (1.0 + kz);
        let mut b = [b0z / a0z, b1z / a0z, b2z / a0z];
        let (a1, a2) = (a1z / a0z, a2z / a0z);
        let sum_b = b[0] + b[1] + b[2];
        let sum_a = 1.0 + a1 + a2;
        let norm = if sum_b != 0.0 { sum_a / sum_b } else { f64::NAN };
        for c in &mut b {
            *c *= norm;
        }
        if !(a0z.is_finite() && a0z != 0.0 && b.iter().chain([a1, a2].iter()).all(|c| c.is_finite())) {
            return Err(IndicatorError::InvalidParameter {
                name: "attenuation",
                value: attenuation,
                reason: "gives non-finite filter coefficients",
            });
        }
        Ok(Self { length, attenuation, b, a1, a2, hist: History2::EMPTY, value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize, attenuation: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length, attenuation)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let h = self.hist;
        let y = if self.count < 2 {
            x
        } else {
            self.b[0] * x + self.b[1] * h.x1 + self.b[2] * h.x2 - self.a1 * h.y1 - self.a2 * h.y2
        };
        self.hist.push(x, y);
        y
    }

    fn clear(&mut self) {
        self.hist = History2::EMPTY;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for ChebyshevType2Filter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_ATTENUATION).expect("default parameters are valid")
    }
}

single_output_filter!(ChebyshevType2Filter, "CHEBY2");

impl Display for ChebyshevType2Filter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CHEBY2({}, {})", self.length, self.attenuation)
    }
}

// =========================================================================
// Elliptic
// =========================================================================

/// Second-order elliptic (Cauer) low-pass filter (ELLIPTIC), 1 dB passband ripple and
/// 40 dB stopband attenuation.
///
/// Uses a fixed normalised prototype (zero `2.15499`, pole real part `-0.31323`, pole
/// magnitude squared `0.91598`, gain `0.14735`) scaled by the pre-warped cutoff
/// `wc = tan(pi / length)` (at least `1e-9`) and mapped by the bilinear transform:
/// `y = b0 x + b1 x[1] + b0 x[2] - a1 y[1] - a2 y[2]`, normalised to unit gain at zero
/// frequency. It has the steepest roll-off of the second-order filters here.
///
/// Warm-up: the first two outputs are the inputs themselves.
///
/// Ported from mihakralj/pinescript (MIT), indicator `elliptic`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct EllipticFilter {
    length: usize,
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    hist: History2,
    value: f64,
    count: usize,
}

/// Short name for [`EllipticFilter`].
pub type ELLIPTIC = EllipticFilter;

impl EllipticFilter {
    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `length`
    /// is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 2)?;
        const C_WZ: f64 = 2.15499;
        const C_SIGMA: f64 = -0.31323;
        const C_KP_NORM: f64 = 0.91598;
        const C_K: f64 = 0.14735;
        let mut wc = (PI / length as f64).tan();
        if wc < 1e-9 {
            wc = 1e-9;
        }
        let omega_z = C_WZ * wc;
        let sigma = C_SIGMA * wc;
        let kp = C_KP_NORM * wc * wc;
        let mut a0 = 1.0 - 2.0 * sigma + kp;
        if a0.abs() < 1e-9 {
            a0 = 1e-9;
        }
        let norm = C_KP_NORM / (C_K * C_WZ * C_WZ);
        let b0 = (norm * C_K * (1.0 + omega_z * omega_z)) / a0;
        let b1 = (norm * C_K * (2.0 * omega_z * omega_z - 2.0)) / a0;
        Ok(Self {
            length,
            b0,
            b1,
            b2: b0,
            a1: (2.0 * kp - 2.0) / a0,
            a2: (1.0 + 2.0 * sigma + kp) / a0,
            hist: History2::EMPTY,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let h = self.hist;
        let y = if self.count < 2 {
            x
        } else {
            self.b0 * x + self.b1 * h.x1 + self.b2 * h.x2 - self.a1 * h.y1 - self.a2 * h.y2
        };
        self.hist.push(x, y);
        y
    }

    fn clear(&mut self) {
        self.hist = History2::EMPTY;
        self.value = f64::NAN;
        self.count = 0;
    }
}

single_output_filter!(EllipticFilter, "ELLIPTIC");

impl Display for EllipticFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ELLIPTIC({})", self.length)
    }
}

// =========================================================================
// Bessel
// =========================================================================

/// Second-order Bessel-style low-pass filter (BESSEL).
///
/// `y = c1 * x + c2 * y[1] + c3 * y[2]` with `a = exp(-pi / length)`,
/// `c2 = 2a cos(1.738 pi / length)`, `c3 = -a^2` and `c1 = 1 - c2 - c3` (unit gain at zero
/// frequency). It aims for a nearly constant delay, so the shape of a move is kept with
/// little overshoot.
///
/// Warm-up: the first two outputs are the inputs themselves.
///
/// Ported from mihakralj/pinescript (MIT), indicator `bessel`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct BesselFilter {
    length: usize,
    c1: f64,
    c2: f64,
    c3: f64,
    hist: History2,
    value: f64,
    count: usize,
}

/// Short name for [`BesselFilter`].
pub type BESSEL = BesselFilter;

impl BesselFilter {
    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `length`
    /// is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 2)?;
        let len = length as f64;
        let a = (-PI / len).exp();
        let c2 = 2.0 * a * ((1.738 * PI) / len).cos();
        let c3 = -a * a;
        Ok(Self { length, c1: 1.0 - c2 - c3, c2, c3, hist: History2::EMPTY, value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let h = self.hist;
        let y = if self.count < 2 { x } else { self.c1 * x + self.c2 * h.y1 + self.c3 * h.y2 };
        self.hist.push(x, y);
        y
    }

    fn clear(&mut self) {
        self.hist = History2::EMPTY;
        self.value = f64::NAN;
        self.count = 0;
    }
}

single_output_filter!(BesselFilter, "BESSEL");

impl Display for BesselFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BESSEL({})", self.length)
    }
}
