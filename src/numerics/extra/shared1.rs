//! Internal building blocks shared by the first group of numerics ports: the special
//! functions behind the distribution CDFs, the rolling min-max position and the rolling
//! least-squares slope.

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::ValueIndicator;
use crate::core::types::{IndicatorError, IndicatorResult};

/// Runs a single-input streaming indicator over `data`: NaN where the input is not finite
/// or the indicator is not initialized, else the current value.
pub(super) fn run_slice<T: ValueIndicator>(mut ind: T, data: &[f64]) -> Vec<f64> {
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

/// Checks that `value` is finite and `>= min`.
pub(super) fn check_at_least(name: &'static str, value: f64, min: f64, reason: &'static str) -> IndicatorResult<()> {
    if value.is_finite() && value >= min {
        Ok(())
    } else {
        Err(IndicatorError::InvalidParameter { name, value, reason })
    }
}

/// Checks that `value` is finite.
pub(super) fn check_finite(name: &'static str, value: f64) -> IndicatorResult<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(IndicatorError::InvalidParameter { name, value, reason: "must be finite" })
    }
}

/// Checks `min <= value <= max` for an integer parameter.
pub(super) fn check_int_range(name: &'static str, value: usize, min: usize, max: usize, reason: &'static str) -> IndicatorResult<()> {
    if (min..=max).contains(&value) {
        Ok(())
    } else {
        Err(IndicatorError::InvalidParameter { name, value: value as f64, reason })
    }
}

/// Lanczos coefficients (g = 7, nine terms) used by the sources.
const LANCZOS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.5203681218851,
    -1259.1392167224028,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507343278686905,
    -0.13857109526572012,
    9.984_369_578_019_572e-6,
    1.5056327351493116e-7,
];

/// `ln(Gamma(z))` for `z > 0` by the Lanczos approximation (g = 7).
pub(super) fn ln_gamma(z: f64) -> f64 {
    let zz = z - 1.0;
    let mut x = LANCZOS[0];
    for (i, c) in LANCZOS.iter().enumerate().skip(1) {
        x += c / (zz + i as f64);
    }
    let t = zz + 7.0 + 0.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (zz + 0.5) * t.ln() - t + x.ln()
}

/// Regularized incomplete beta `I_x(a, b)` by the modified Lentz continued fraction
/// (at most 200 terms, tolerance 1e-10), using the symmetry `I_x(a, b) = 1 - I_{1-x}(b, a)`
/// above the mean. 0 for `x <= 0`, 1 for `x >= 1`. The result is not checked for
/// finiteness; callers decide.
pub(super) fn beta_reg(x: f64, a: f64, b: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let flip = x > (a + 1.0) / (a + b + 2.0);
    let (xx, aa, bb) = if flip { (1.0 - x, b, a) } else { (x, a, b) };
    let ln_pfx = aa * xx.ln() + bb * (1.0 - xx).ln() - aa.ln() - ln_gamma(aa) - ln_gamma(bb) + ln_gamma(aa + bb);
    let front = ln_pfx.exp();

    const TINY: f64 = 1e-30;
    const EPS: f64 = 1e-10;
    let mut f = TINY;
    let mut c = TINY;
    let mut d = 0.0;
    for m in 0..200usize {
        let mm = (m / 2) as f64;
        let coef = if m == 0 {
            1.0
        } else if m % 2 == 0 {
            let mf = mm;
            (mf * (bb - mf) * xx) / ((aa + 2.0 * mf - 1.0) * (aa + 2.0 * mf))
        } else {
            let mf = mm + 1.0;
            (-(aa + mf - 1.0) * (aa + bb + mf - 1.0) * xx) / ((aa + 2.0 * mf - 2.0) * (aa + 2.0 * mf - 1.0))
        };
        d = 1.0 + coef * d;
        if d.abs() < TINY {
            d = TINY;
        }
        d = 1.0 / d;
        c = 1.0 + coef / c;
        if c.abs() < TINY {
            c = TINY;
        }
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < EPS {
            break;
        }
    }
    let result = front * f;
    if flip { 1.0 - result } else { result }
}

/// Regularized lower incomplete gamma `P(a, x)`: 0 for `x <= 0`, the series expansion
/// below `a + 1`, else one minus the Lentz continued fraction for `Q(a, x)` (at most 200
/// terms, tolerance 1e-10 each).
pub(super) fn gamma_p(a: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-30;
    const EPS: f64 = 1e-10;
    if x <= 0.0 {
        return 0.0;
    }
    let ln_pfx = a * x.ln() - x - ln_gamma(a);
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 1..=200 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * EPS {
                break;
            }
        }
        return ln_pfx.exp() * sum;
    }
    let b0 = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = if b0 < TINY { 1.0 / TINY } else { 1.0 / b0 };
    let mut f = d;
    for i in 1..=200 {
        let fi = i as f64;
        let ai = -fi * (fi - a);
        let bi = x + 2.0 * fi + 1.0 - a;
        d = bi + ai * d;
        if d.abs() < TINY {
            d = TINY;
        }
        d = 1.0 / d;
        c = bi + ai / c;
        if c.abs() < TINY {
            c = TINY;
        }
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < EPS {
            break;
        }
    }
    1.0 - ln_pfx.exp() * f
}

/// Standard normal CDF by the Abramowitz and Stegun rational approximation 26.2.17
/// (absolute error below about 7.5e-8).
pub(super) fn normal_cdf(z: f64) -> f64 {
    const P: f64 = 0.2316419;
    const B1: f64 = 0.319381530;
    const B2: f64 = -0.356563782;
    const B3: f64 = 1.781477937;
    const B4: f64 = -1.821255978;
    const B5: f64 = 1.330274429;
    let az = z.abs();
    let t = 1.0 / (1.0 + P * az);
    let phi = (-0.5 * az * az).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let poly = ((((B5 * t + B4) * t + B3) * t + B2) * t + B1) * t;
    let cdf = 1.0 - phi * poly;
    if z >= 0.0 { cdf } else { 1.0 - cdf }
}

/// The last `len` values (or all of them while fewer exist): the position of the newest
/// value in their min-max range, `(x - min) / (max - min)`, or 0.5 when the range is 0.
#[derive(Debug, Clone)]
pub(super) struct RangePosition {
    buf: RingBuffer<f64>,
}

impl RangePosition {
    pub(super) fn new(len: usize) -> Self {
        Self { buf: RingBuffer::new(len.max(1)) }
    }

    /// Adds `x` and returns its position in the window. O(len): scans the window.
    pub(super) fn push(&mut self, x: f64) -> f64 {
        self.buf.push(x);
        let (lo, hi) = self.buf.iter().fold((x, x), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let range = hi - lo;
        if range > 0.0 { (x - lo) / range } else { 0.5 }
    }

    pub(super) fn clear(&mut self) {
        self.buf.clear();
    }
}

/// Rolling least-squares slope of `y` against the bar position over the last `len` slots
/// (all slots while fewer exist). A NaN `y` takes a slot but is left out of the fit. NaN
/// until two finite values are in the window.
///
/// The slope does not depend on where the x axis starts, so positions are counted from the
/// oldest slot (0, 1, ...) and the sums are rebuilt from the window on every update. This
/// avoids the cancellation that a growing bar counter causes, and nothing can drift.
#[derive(Debug, Clone)]
pub(super) struct RollingSlope {
    buf: RingBuffer<f64>,
}

impl RollingSlope {
    pub(super) fn new(len: usize) -> Self {
        Self { buf: RingBuffer::new(len.max(1)) }
    }

    /// Adds `y` (NaN allowed) and returns the slope. O(len).
    pub(super) fn push(&mut self, y: f64) -> f64 {
        self.buf.push(y);
        let (mut n, mut sx, mut sy, mut sxy, mut sx2) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (j, v) in self.buf.iter().enumerate() {
            if v.is_finite() {
                let x = j as f64;
                n += 1.0;
                sx += x;
                sy += v;
                sxy += x * v;
                sx2 += x * x;
            }
        }
        if n < 2.0 {
            return f64::NAN;
        }
        let divisor = n * sx2 - sx * sx;
        if divisor == 0.0 {
            return f64::NAN;
        }
        let slope = (n * sxy - sx * sy) / divisor;
        if slope.is_finite() { slope } else { f64::NAN }
    }

    pub(super) fn clear(&mut self) {
        self.buf.clear();
    }
}

/// Implements `Indicator` and `ValueIndicator` for a single-input type with the fields
/// `count: usize` and `value: f64` and the methods `fn step(&mut self, x: f64) -> f64` (one
/// finite input; returns the new value, NaN where there is none) and `fn clear(&mut self)`
/// (resets everything except `count` and `value`). A non-finite input is skipped. The
/// caller imports `Indicator` and `ValueIndicator`.
macro_rules! value_common {
    ($ty:ident, $name:literal) => {
        impl Indicator for $ty {
            fn name(&self) -> &str {
                $name
            }

            fn initialized(&self) -> bool {
                !self.value.is_nan()
            }

            fn has_inputs(&self) -> bool {
                self.count > 0
            }

            fn reset(&mut self) {
                self.clear();
                self.count = 0;
                self.value = f64::NAN;
            }
        }

        impl ValueIndicator for $ty {
            fn value(&self) -> f64 {
                self.value
            }

            fn update_raw(&mut self, x: f64) -> f64 {
                if !x.is_finite() {
                    return self.value;
                }
                self.count += 1;
                self.value = self.step(x);
                self.value
            }
        }
    };
}
