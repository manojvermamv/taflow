//! Internal building blocks shared by the second group of numerics ports: a rolling mean,
//! the reflected log-gamma and the incomplete beta variant used by the t distribution.

use crate::core::ring_buffer::RingBuffer;

/// Mean of the last `len` values; NaN until `len` values exist. The running sum is
/// recomputed exactly every 10,000 updates so it cannot drift.
#[derive(Debug, Clone)]
pub(super) struct WindowMean {
    buf: RingBuffer<f64>,
    sum: f64,
    since_reseed: usize,
}

impl WindowMean {
    pub(super) fn new(len: usize) -> Self {
        Self { buf: RingBuffer::new(len.max(1)), sum: 0.0, since_reseed: 0 }
    }

    /// Adds `x` and returns the mean of the full window, or NaN while it is not full. O(1).
    pub(super) fn push(&mut self, x: f64) -> f64 {
        if let Some(old) = self.buf.push(x) {
            self.sum -= old;
        }
        self.sum += x;
        self.since_reseed += 1;
        if self.since_reseed >= 10_000 {
            self.sum = self.buf.sum();
            self.since_reseed = 0;
        }
        if self.buf.is_full() { self.sum / self.buf.len() as f64 } else { f64::NAN }
    }

    pub(super) fn clear(&mut self) {
        self.buf.clear();
        self.sum = 0.0;
        self.since_reseed = 0;
    }
}

/// Lanczos coefficients (g = 7, nine terms).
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

/// `ln(Gamma(z))` by the Lanczos approximation (g = 7), with the reflection formula
/// `ln(pi / sin(pi z)) - ln(Gamma(1 - z))` below 0.5.
fn ln_gamma_reflected(z: f64) -> f64 {
    const LOG_SQRT_2PI: f64 = 0.918_938_533_204_672_7;
    let zz = if z < 0.5 { 1.0 - z } else { z - 1.0 };
    let mut x = LANCZOS[0];
    for (i, c) in LANCZOS.iter().enumerate().skip(1) {
        x += c / (zz + i as f64);
    }
    let t = zz + 7.0 + 0.5;
    let lng = LOG_SQRT_2PI + t.ln() * (zz + 0.5) - t + x.ln();
    if z < 0.5 { (std::f64::consts::PI / (std::f64::consts::PI * z).sin()).ln() - lng } else { lng }
}

/// The regularized incomplete beta `I_x(a, b)` as the t distribution source computes it:
/// a Lentz continued fraction (at most 200 steps, tolerance 1e-10) that starts at the
/// first even term, so the leading odd term of the textbook fraction is never applied.
/// This makes the result differ from the exact value by a few percent; it is kept because
/// the source does it. Uses the symmetry `I_x(a, b) = 1 - I_{1-x}(b, a)` above the mean.
/// 0 for `x <= 0` (or NaN), 1 for `x >= 1`.
pub(super) fn beta_reg_t(x: f64, a: f64, b: f64) -> f64 {
    const TINY: f64 = 1e-30;
    const EPS: f64 = 1e-10;
    if x.is_nan() || x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let flip = x > (a + 1.0) / (a + b + 2.0);
    let (xx, aa, bb) = if flip { (1.0 - x, b, a) } else { (x, a, b) };
    let log_pfx = aa * xx.ln() + bb * (1.0 - xx).ln() - aa.ln() - ln_gamma_reflected(aa) - ln_gamma_reflected(bb)
        + ln_gamma_reflected(aa + bb);
    let pfx = log_pfx.exp();

    let clamp = |v: f64| if v.abs() < TINY { TINY } else { v };
    let mut f = 1.0 + TINY;
    let mut c = f;
    let mut d = 0.0;
    for m in 1..=200 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let num_even = (mf * (bb - mf) * xx) / ((aa + m2 - 1.0) * (aa + m2));
        d = 1.0 / clamp(1.0 + num_even * d);
        c = clamp(1.0 + num_even / c);
        f *= c * d;
        let num_odd = (-(aa + mf) * (aa + bb + mf) * xx) / ((aa + m2) * (aa + m2 + 1.0));
        d = 1.0 / clamp(1.0 + num_odd * d);
        c = clamp(1.0 + num_odd / c);
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < EPS {
            break;
        }
    }
    let raw = pfx * f;
    if flip { 1.0 - raw } else { raw }
}
