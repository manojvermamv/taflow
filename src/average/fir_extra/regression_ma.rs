use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Runs `update` over `data`, giving NaN where the input is not finite.
fn run_slice<T: ValueIndicator>(mut ind: T, data: &[f64]) -> Vec<f64> {
    data.iter()
        .map(|&x| {
            if x.is_finite() {
                ind.update_raw(x);
                if ind.initialized() { ind.value() } else { f64::NAN }
            } else {
                f64::NAN
            }
        })
        .collect()
}

macro_rules! fir_extra_regression_impls {
    ($t:ty, $short:literal) => {
        impl Indicator for $t {
            fn name(&self) -> &str {
                $short
            }

            fn initialized(&self) -> bool {
                self.count > 0
            }

            fn has_inputs(&self) -> bool {
                self.count > 0
            }

            fn reset(&mut self) {
                self.buf.clear();
                self.count = 0;
                self.value = f64::NAN;
                self.reset_extra();
            }
        }

        impl MovingAverage for $t {
            fn period(&self) -> usize {
                self.period
            }

            fn count(&self) -> usize {
                self.count
            }
        }

        impl Display for $t {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, concat!($short, "({})"), self.period)
            }
        }
    };
}

// -------------------------------------------------------------------------------------------
// CRMA
// -------------------------------------------------------------------------------------------

/// Solves the 4x4 normal equations of a cubic fit by Gaussian elimination with partial
/// pivoting and returns the constant term (the fit at `x = 0`). `None` if singular or not
/// finite.
#[allow(clippy::needless_range_loop)] // row-pivot elimination reads clearer with indices
fn solve_cubic(s: [f64; 7], r: [f64; 4]) -> Option<f64> {
    let [s0, s1, s2, s3, s4, s5, s6] = s;
    let mut a = [[s0, s1, s2, s3], [s1, s2, s3, s4], [s2, s3, s4, s5], [s3, s4, s5, s6]];
    let mut b = r;
    const TINY: f64 = 1e-12;

    // Column 0: pivot among rows 0..4 (first strictly larger magnitude wins).
    let mut best = a[0][0].abs();
    let mut piv = 0;
    for row in 1..4 {
        if a[row][0].abs() > best {
            best = a[row][0].abs();
            piv = row;
        }
    }
    a.swap(0, piv);
    b.swap(0, piv);
    if best < TINY {
        return None;
    }
    for row in 1..4 {
        let f = a[row][0] / a[0][0];
        for col in 1..4 {
            a[row][col] -= f * a[0][col];
        }
        b[row] -= f * b[0];
        a[row][0] = 0.0;
    }

    // Column 1: pivot among rows 1..4.
    let mut best = a[1][1].abs();
    let mut piv = 1;
    for row in 2..4 {
        if a[row][1].abs() > best {
            best = a[row][1].abs();
            piv = row;
        }
    }
    a.swap(1, piv);
    b.swap(1, piv);
    if best < TINY {
        return None;
    }
    for row in 2..4 {
        let g = a[row][1] / a[1][1];
        for col in 2..4 {
            a[row][col] -= g * a[1][col];
        }
        b[row] -= g * b[1];
        a[row][1] = 0.0;
    }

    // Column 2: pivot among rows 2 and 3.
    if a[3][2].abs() > a[2][2].abs() {
        a.swap(2, 3);
        b.swap(2, 3);
    }
    if a[2][2].abs() < TINY {
        return None;
    }
    let h = a[3][2] / a[2][2];
    a[3][3] -= h * a[2][3];
    b[3] -= h * b[2];
    if a[3][3].abs() < TINY {
        return None;
    }

    let c3 = b[3] / a[3][3];
    let c2 = (b[2] - a[2][3] * c3) / a[2][2];
    let c1 = (b[1] - a[1][2] * c2 - a[1][3] * c3) / a[1][1];
    let c0 = (b[0] - a[0][1] * c1 - a[0][2] * c2 - a[0][3] * c3) / a[0][0];
    c0.is_finite().then_some(c0)
}

/// Cubic Regression Moving Average (CRMA).
///
/// Fits a degree-3 polynomial by least squares to the last `period` prices and returns the
/// fitted value at the newest bar, so the line can follow an accelerating trend. The 4x4
/// normal equations are solved by Gaussian elimination with partial pivoting; if they are
/// singular (a pivot below `1e-12`), the output is the price itself.
///
/// Warm-up: the window grows from the first bar; with fewer than 4 prices the output is the
/// price itself.
///
/// Ported from mihakralj/pinescript (MIT), indicator `crma`.
///
/// Streaming: O(period) per update (window scan); memory O(period).
#[derive(Debug, Clone)]
pub struct CubicRegressionMovingAverage {
    period: usize,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`CubicRegressionMovingAverage`].
pub type CRMA = CubicRegressionMovingAverage;

impl CubicRegressionMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is
    /// below 4 (a cubic needs 4 points).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 4)?;
        Ok(Self { period, buf: RingBuffer::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }

    fn reset_extra(&mut self) {}
}

fir_extra_regression_impls!(CubicRegressionMovingAverage, "CRMA");

impl ValueIndicator for CubicRegressionMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.buf.push(x);
        let p = self.buf.len();
        if p < 4 {
            self.value = x;
            return x;
        }
        let mut s = [0.0; 7];
        let mut r = [0.0; 4];
        for j in 0..p {
            let v = self.buf[j];
            let xj = j as f64;
            let x2 = xj * xj;
            let x3 = x2 * xj;
            s[0] += 1.0;
            s[1] += xj;
            s[2] += x2;
            s[3] += x3;
            s[4] += x2 * x2;
            s[5] += x2 * x3;
            s[6] += x3 * x3;
            r[0] += v;
            r[1] += xj * v;
            r[2] += x2 * v;
            r[3] += x3 * v;
        }
        self.value = solve_cubic(s, r).unwrap_or(x);
        self.value
    }
}

// -------------------------------------------------------------------------------------------
// QRMA
// -------------------------------------------------------------------------------------------

/// Quadratic Regression Moving Average (QRMA).
///
/// Fits `a + b*x + c*x^2` by least squares to the last `period` prices (`x = 0` at the
/// oldest bar) and returns the fitted value at the newest bar, `x = period - 1`. The 3x3
/// normal equations are solved by Cramer's rule; if the fitted value is not finite, the
/// output is the price itself.
///
/// Warm-up: for the first `period - 1` bars the output is the price itself.
///
/// Ported from mihakralj/pinescript (MIT), indicator `qrma`.
///
/// Streaming: O(period) per update (window scan); memory O(period).
#[derive(Debug, Clone)]
pub struct QuadraticRegressionMovingAverage {
    period: usize,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
    /// Normal-equation sums: `n, sum x, sum x^2, sum x^3, sum x^4`.
    d: [f64; 5],
    det: f64,
    solvable: bool,
}

/// Short name for [`QuadraticRegressionMovingAverage`].
pub type QRMA = QuadraticRegressionMovingAverage;

impl QuadraticRegressionMovingAverage {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is
    /// below 3 (a parabola needs 3 points).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 3)?;
        let n = period as f64;
        let sx = (n * (n - 1.0)) / 2.0;
        let sx2 = (n * (n - 1.0) * (2.0 * n - 1.0)) / 6.0;
        let sx3 = sx * sx;
        let sx4 = (n * (n - 1.0) * (2.0 * n - 1.0) * (3.0 * n * n - 3.0 * n - 1.0)) / 30.0;
        let det = n * (sx2 * sx4 - sx3 * sx3) - sx * (sx * sx4 - sx3 * sx2) + sx2 * (sx * sx3 - sx2 * sx2);
        Ok(Self {
            period,
            buf: RingBuffer::new(period),
            count: 0,
            value: f64::NAN,
            d: [n, sx, sx2, sx3, sx4],
            det,
            solvable: det.is_finite() && det.abs() >= 1e-20,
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
        Ok(run_slice(Self::new_checked(period)?, data))
    }

    fn reset_extra(&mut self) {}
}

fir_extra_regression_impls!(QuadraticRegressionMovingAverage, "QRMA");

impl ValueIndicator for QuadraticRegressionMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.buf.push(x);
        if !self.buf.is_full() || !self.solvable {
            self.value = x;
            return x;
        }
        let p = self.period;
        let (mut sy, mut sxy, mut sx2y) = (0.0, 0.0, 0.0);
        for j in 0..p {
            let val = self.buf[p - 1 - j];
            let jf = j as f64;
            sy += val;
            sxy += jf * val;
            sx2y += jf * jf * val;
        }
        let [d00, d01, d02, _, d22] = self.d;
        let (d10, d11, d12) = (d01, d02, self.d[3]);
        let (d20, d21) = (d02, self.d[3]);
        let det_a = sy * (d11 * d22 - d12 * d21) - d01 * (sxy * d22 - sx2y * d21) + d02 * (sxy * d21 - sx2y * d11);
        let det_b = d00 * (sxy * d22 - sx2y * d21) - sy * (d10 * d22 - d12 * d20) + d02 * (d10 * sx2y - sxy * d20);
        let det_c = d00 * (d11 * sx2y - sxy * d21) - d01 * (d10 * sx2y - sxy * d20) + sy * (d10 * d21 - d11 * d20);
        let a = det_a / self.det;
        let b = det_b / self.det;
        let c = det_c / self.det;
        let x_end = self.d[0] - 1.0;
        let fitted = a + b * x_end + c * x_end * x_end;
        self.value = if fitted.is_finite() { fitted } else { x };
        self.value
    }
}

// -------------------------------------------------------------------------------------------
// ILRS
// -------------------------------------------------------------------------------------------

/// Integral of Linear Regression Slope (ILRS).
///
/// Each bar adds the least-squares slope of the last `period` prices to a running total
/// that starts at the first price. The result is a smooth line that follows the trend.
///
/// Warm-up: the slope window grows from the first bar (2 prices on bar 1, and so on), so
/// there is a value from the first bar (the first price).
///
/// Ported from mihakralj/pinescript (MIT), indicator `ilrs`.
///
/// Streaming: O(period) per update (window scan); memory O(period).
#[derive(Debug, Clone)]
pub struct IntegralOfLinearRegressionSlope {
    period: usize,
    buf: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`IntegralOfLinearRegressionSlope`].
pub type ILRS = IntegralOfLinearRegressionSlope;

impl IntegralOfLinearRegressionSlope {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is 1.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        Ok(Self { period, buf: RingBuffer::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }

    fn reset_extra(&mut self) {}
}

fir_extra_regression_impls!(IntegralOfLinearRegressionSlope, "ILRS");

impl ValueIndicator for IntegralOfLinearRegressionSlope {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.buf.push(x);
        let n = self.buf.len();
        if n < 2 {
            self.value = x;
            return x;
        }
        let nf = n as f64;
        let sum_x = 0.5 * (nf - 1.0) * nf;
        let sum_x2 = ((nf - 1.0) * nf * (2.0 * nf - 1.0)) / 6.0;
        let (mut sum_y, mut sum_xy) = (0.0, 0.0);
        for k in 0..n {
            let val = self.buf[n - 1 - k];
            sum_y += val;
            sum_xy += k as f64 * val;
        }
        let denom = nf * sum_x2 - sum_x * sum_x;
        let slope = if denom != 0.0 { (nf * sum_xy - sum_x * sum_y) / denom } else { 0.0 };
        self.value += slope;
        self.value
    }
}
