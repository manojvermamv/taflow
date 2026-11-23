//! Adaptive FIR predictors: least mean squares (LMS) and recursive least squares (RLS).
//! Both predict the current input from the previous `order` inputs and adapt their tap
//! weights after every input.

use std::fmt::Display;

use super::{check_int_range, run_slice};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_range;

// =========================================================================
// Least mean squares
// =========================================================================

/// Normalised least mean squares adaptive filter (LMS).
///
/// The filter keeps `order` tap weights, all zero at the start. On every input `x` it
/// predicts `y = sum(w[k] * x[k + 1])` from the previous `order` inputs (inputs before the
/// first one count as 0), then updates each weight by `mu / (1e-10 + |x_past|^2) * (x - y) *
/// x[k + 1]` (Widrow-Hoff rule with a step normalised by the input power). A weight whose
/// update is not finite keeps its old value. The output is the prediction `y`, made before
/// the weights see the current input.
///
/// Warm-up: the weights adapt from the first input, but the first `order` predictions rest
/// on zero-padded history and are NaN; the first value comes on input `order + 1`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `lms`.
///
/// Streaming: O(order) per update; memory O(order).
#[derive(Debug, Clone)]
pub struct LeastMeanSquaresFilter {
    order: usize,
    mu: f64,
    w: Vec<f64>,
    hist: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`LeastMeanSquaresFilter`].
pub type LMS = LeastMeanSquaresFilter;

impl LeastMeanSquaresFilter {
    /// Default number of taps.
    pub const DEFAULT_ORDER: usize = 16;
    /// Default learning rate.
    pub const DEFAULT_MU: f64 = 0.5;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `order`
    /// is outside `2..=128` or `mu` is not finite or outside `0.01..=1.99`.
    pub fn new_checked(order: usize, mu: f64) -> IndicatorResult<Self> {
        check_int_range("order", order, 2, 128, "must be in 2..=128")?;
        check_range("mu", mu, 0.01, 1.99, "must be finite and in 0.01..=1.99")?;
        Ok(Self { order, mu, w: vec![0.0; order], hist: RingBuffer::new(order), value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], order: usize, mu: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(order, mu)?, data))
    }

    /// Input `k + 1` bars back (0 before the first input).
    fn past(&self, k: usize) -> f64 {
        self.hist.get_back(k).unwrap_or(0.0)
    }

    fn step(&mut self, x: f64) -> f64 {
        let mut y = 0.0;
        let mut norm_sq = 0.0;
        for k in 0..self.order {
            let xi = self.past(k);
            y += self.w[k] * xi;
            norm_sq += xi * xi;
        }
        let err = x - y;
        let mu_eff = self.mu / (1e-10 + norm_sq);
        for k in 0..self.order {
            let xi = self.past(k);
            let next = self.w[k] + mu_eff * err * xi;
            if next.is_finite() {
                self.w[k] = next;
            }
        }
        self.hist.push(x);
        if self.count >= self.order && y.is_finite() {
            y
        } else {
            f64::NAN
        }
    }

    fn clear(&mut self) {
        self.w.iter_mut().for_each(|w| *w = 0.0);
        self.hist.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for LeastMeanSquaresFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_ORDER, Self::DEFAULT_MU).expect("default parameters are valid")
    }
}

single_output_filter!(LeastMeanSquaresFilter, "LMS");

impl Display for LeastMeanSquaresFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LMS({}, {})", self.order, self.mu)
    }
}

// =========================================================================
// Recursive least squares
// =========================================================================

/// Recursive least squares adaptive filter (RLS).
///
/// The input vector is the previous `order` inputs (inputs before the first one count as 0).
/// With weights `w` (all zero at the start) and the inverse correlation matrix `P`
/// (`100 * I` at the start), every input `x` runs:
///
/// ```text
/// y = w . u                      (a-priori prediction, the output)
/// e = x - y
/// k = P u / (lambda + u . P u)   (k = 0 if the denominator is <= 1e-30)
/// w = w + k e
/// P = (P - k (P u)^T) / lambda
/// ```
///
/// `lambda` is the forgetting factor: closer to 1 remembers more history.
///
/// Warm-up: NaN until a weight has moved off zero; the prediction made on the input after
/// that is the first value (on a normal series, the third input).
///
/// Ported from mihakralj/pinescript (MIT), indicator `rls`.
///
/// Streaming: O(order^2) per update; memory O(order^2).
#[derive(Debug, Clone)]
pub struct RecursiveLeastSquaresFilter {
    order: usize,
    lambda: f64,
    w: Vec<f64>,
    p: Vec<f64>,
    u: Vec<f64>,
    pu: Vec<f64>,
    k: Vec<f64>,
    hist: RingBuffer<f64>,
    armed: bool,
    value: f64,
    count: usize,
}

/// Short name for [`RecursiveLeastSquaresFilter`].
pub type RLS = RecursiveLeastSquaresFilter;

impl RecursiveLeastSquaresFilter {
    /// Default number of taps.
    pub const DEFAULT_ORDER: usize = 16;
    /// Default forgetting factor.
    pub const DEFAULT_LAMBDA: f64 = 0.99;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `order`
    /// is outside `2..=64` or `lambda` is not finite or outside `(0, 1]`.
    pub fn new_checked(order: usize, lambda: f64) -> IndicatorResult<Self> {
        check_int_range("order", order, 2, 64, "must be in 2..=64")?;
        check_range("lambda", lambda, f64::MIN_POSITIVE, 1.0, "must be finite and in (0, 1]")?;
        let mut ind = Self {
            order,
            lambda,
            w: vec![0.0; order],
            p: vec![0.0; order * order],
            u: vec![0.0; order],
            pu: vec![0.0; order],
            k: vec![0.0; order],
            hist: RingBuffer::new(order),
            armed: false,
            value: f64::NAN,
            count: 0,
        };
        ind.clear();
        Ok(ind)
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], order: usize, lambda: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(order, lambda)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let n = self.order;
        for i in 0..n {
            self.u[i] = self.hist.get_back(i).unwrap_or(0.0);
        }
        let mut y = 0.0;
        for i in 0..n {
            y += self.w[i] * self.u[i];
        }
        let predicted = self.armed;
        let e = x - y;
        for i in 0..n {
            let row = &self.p[i * n..(i + 1) * n];
            let mut s = 0.0;
            for j in 0..n {
                s += row[j] * self.u[j];
            }
            self.pu[i] = s;
        }
        let mut denom = self.lambda;
        for i in 0..n {
            denom += self.u[i] * self.pu[i];
        }
        let inv_denom = if denom > 1e-30 { 1.0 / denom } else { 0.0 };
        for i in 0..n {
            self.k[i] = self.pu[i] * inv_denom;
        }
        for i in 0..n {
            self.w[i] += self.k[i] * e;
        }
        if !self.armed {
            self.armed = self.w.iter().any(|&w| w != 0.0);
        }
        let inv_lambda = 1.0 / self.lambda;
        for i in 0..n {
            let ki = self.k[i];
            for j in 0..n {
                let c = &mut self.p[i * n + j];
                *c = inv_lambda * (*c - ki * self.pu[j]);
            }
        }
        self.hist.push(x);
        if predicted && y.is_finite() {
            y
        } else {
            f64::NAN
        }
    }

    fn clear(&mut self) {
        let n = self.order;
        self.w.iter_mut().for_each(|w| *w = 0.0);
        self.p.iter_mut().for_each(|c| *c = 0.0);
        for i in 0..n {
            self.p[i * n + i] = 100.0;
        }
        self.hist.clear();
        self.armed = false;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for RecursiveLeastSquaresFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_ORDER, Self::DEFAULT_LAMBDA).expect("default parameters are valid")
    }
}

single_output_filter!(RecursiveLeastSquaresFilter, "RLS");

impl Display for RecursiveLeastSquaresFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RLS({}, {})", self.order, self.lambda)
    }
}
