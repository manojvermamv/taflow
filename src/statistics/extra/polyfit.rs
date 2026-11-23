use std::fmt::Display;

use super::shared1::{check_period_max, run_slice};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Rolling polynomial fit: a least-squares polynomial of degree `degree` through the last
/// `period` values, evaluated at the newest value.
///
/// The window positions are scaled to `x` in 0..=1 (oldest to newest) and the normal
/// equations are solved by Gauss-Jordan elimination with partial pivoting; the output is
/// the fitted curve at `x = 1` (the sum of the coefficients). Degree 1 is the end point of a
/// linear regression. If a pivot is below `1e-30` (a singular system) the elimination stops
/// and the partly solved coefficients are summed, as in the original.
///
/// Warm-up: NaN until `degree + 2` values exist; the window then grows to `period`.
/// NaN where the result is not finite.
///
/// Ported from mihakralj/pinescript (MIT), indicator `polyfit`.
///
/// Streaming: O(period * degree) per update (the window is rescanned); memory O(period).
#[derive(Debug, Clone)]
pub struct PolynomialFit {
    period: usize,
    degree: usize,
    buf: RingBuffer<f64>,
    template: Vec<f64>,
    template_n: usize,
    mat: Vec<f64>,
    rhs: Vec<f64>,
    value: f64,
}

/// Short name for [`PolynomialFit`].
pub type POLYFIT = PolynomialFit;

impl PolynomialFit {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default polynomial degree.
    pub const DEFAULT_DEGREE: usize = 2;
    /// Largest window length accepted.
    pub const MAX_PERIOD: usize = 1000;
    /// Largest degree accepted.
    pub const MAX_DEGREE: usize = 6;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0,
    /// or [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `period` is 1 or above [`Self::MAX_PERIOD`], or `degree` is 0, above
    /// [`Self::MAX_DEGREE`] or above `period - 2` (the fit needs `degree + 2` points).
    pub fn new_checked(period: usize, degree: usize) -> IndicatorResult<Self> {
        check_period_max("period", period, 2, Self::MAX_PERIOD, "must be in 2..=1000")?;
        if degree == 0 || degree > Self::MAX_DEGREE || degree + 2 > period {
            return Err(IndicatorError::InvalidParameter {
                name: "degree",
                value: degree as f64,
                reason: "must be in 1..=6 and at most period - 2",
            });
        }
        let m = degree + 1;
        Ok(Self {
            period,
            degree,
            buf: RingBuffer::new(period),
            template: vec![0.0; m * m],
            template_n: 0,
            mat: vec![0.0; m * m],
            rhs: vec![0.0; m],
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, degree: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, degree)?, data))
    }

    /// Fills `template` with X'X for a window of `n` points (it depends only on `n`).
    fn build_template(&mut self, n: usize) {
        let d = self.degree;
        let m = d + 1;
        let inv_n = 1.0 / (n as f64 - 1.0);
        self.template.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..n {
            let x = i as f64 * inv_n;
            let mut xp = 1.0;
            for r in 0..=d {
                let mut xq = xp;
                for c in r..=d {
                    let add = xp * xq;
                    self.template[r * m + c] += add;
                    if c != r {
                        self.template[c * m + r] += add;
                    }
                    xq *= x;
                }
                xp *= x;
            }
        }
        self.template_n = n;
    }

    fn solve(&mut self) -> f64 {
        let d = self.degree;
        let m = d + 1;
        let n = self.buf.len();
        if self.template_n != n {
            self.build_template(n);
        }
        let inv_n = 1.0 / (n as f64 - 1.0);
        self.mat.copy_from_slice(&self.template);
        self.rhs.iter_mut().for_each(|v| *v = 0.0);
        for (i, y) in self.buf.iter().enumerate() {
            let x = i as f64 * inv_n;
            let mut xp = 1.0;
            for slot in self.rhs.iter_mut() {
                *slot += xp * y;
                xp *= x;
            }
        }
        let (mat, rhs) = (&mut self.mat, &mut self.rhs);
        for col in 0..=d {
            let mut piv_row = col;
            let mut piv_max = mat[col * m + col].abs();
            for row in col + 1..=d {
                let a = mat[row * m + col].abs();
                if a > piv_max {
                    piv_max = a;
                    piv_row = row;
                }
            }
            if piv_row != col {
                for k in 0..=d {
                    mat.swap(col * m + k, piv_row * m + k);
                }
                rhs.swap(col, piv_row);
            }
            let piv = mat[col * m + col];
            if piv.is_nan() || piv.abs() < 1e-30 {
                break;
            }
            let inv_piv = 1.0 / piv;
            for k in col..=d {
                mat[col * m + k] *= inv_piv;
            }
            rhs[col] *= inv_piv;
            for row in 0..=d {
                if row == col {
                    continue;
                }
                let factor = mat[row * m + col];
                for k in col..=d {
                    mat[row * m + k] -= factor * mat[col * m + k];
                }
                rhs[row] -= factor * rhs[col];
            }
        }
        rhs.iter().sum()
    }
}

impl Default for PolynomialFit {
    /// Settings: period 20, degree 2.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_DEGREE).expect("default parameters are valid")
    }
}

impl Indicator for PolynomialFit {
    fn name(&self) -> &str {
        "POLYFIT"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        !self.buf.is_empty()
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.template_n = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for PolynomialFit {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.buf.push(x);
        self.value = f64::NAN;
        if self.buf.len() < self.degree + 2 {
            return self.value;
        }
        let r = self.solve();
        if r.is_finite() {
            self.value = r;
        }
        self.value
    }
}

impl Display for PolynomialFit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "POLYFIT({}, {})", self.period, self.degree)
    }
}
