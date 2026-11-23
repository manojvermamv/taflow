use std::f64::consts::PI;
use std::fmt::Display;

use super::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;

/// Number of past values kept per internal series (the transform reads up to 6 bars back).
const DEPTH: usize = 7;

/// `k` bars back in `buf` (0 = newest), or NaN before that bar exists.
fn back(buf: &RingBuffer<f64>, k: usize) -> f64 {
    buf.get_back(k).unwrap_or(f64::NAN)
}

/// A missing value reads as 0.
fn nz(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

/// Sign that keeps 0 as 0 and NaN as NaN.
fn sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        v
    }
}

/// The four-tap Hilbert transform of `buf`, scaled by `gain`.
fn hilbert(buf: &RingBuffer<f64>, gain: f64) -> f64 {
    (0.0962 * back(buf, 0) + 0.5769 * back(buf, 2) - 0.5769 * back(buf, 4) - 0.0962 * back(buf, 6)) * gain
}

/// Hilbert Instantaneous Trendline (HTIT).
///
/// Ehlers' Hilbert-transform trendline in this variant: the price is smoothed twice with
/// 4-3-2-1 weights, split into in-phase and quadrature parts by a Hilbert transform whose
/// gain follows the current dominant-cycle estimate (clamped to 6..=50 bars, starting at 10),
/// and the trendline is
/// `0.9 * (smooth + 0.07 * amplitude * sin(phase)) + 1.1 * trend[1] - trend[1]`.
///
/// Warm-up: NaN until the quadrature part has enough history (the first value is at the
/// 19th input). It is not the variant that averages the price over the dominant cycle.
///
/// Ported from mihakralj/pinescript (MIT), indicator `htit`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct HilbertInstantaneousTrendline {
    src: RingBuffer<f64>,
    price: RingBuffer<f64>,
    smooth: RingBuffer<f64>,
    detrender: RingBuffer<f64>,
    i1: RingBuffer<f64>,
    q1: RingBuffer<f64>,
    i2: f64,
    q2: f64,
    re: f64,
    im: f64,
    period_est: f64,
    itrend: f64,
    value: f64,
    count: usize,
}

/// Short name for [`HilbertInstantaneousTrendline`].
pub type HTIT = HilbertInstantaneousTrendline;

impl HilbertInstantaneousTrendline {
    /// Creates the indicator. It has no parameters, so this never fails; it exists for the
    /// same shape as the other indicators. [`Default`] gives the same result.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self {
            src: RingBuffer::new(DEPTH),
            price: RingBuffer::new(DEPTH),
            smooth: RingBuffer::new(DEPTH),
            detrender: RingBuffer::new(DEPTH),
            i1: RingBuffer::new(DEPTH),
            q1: RingBuffer::new(DEPTH),
            i2: f64::NAN,
            q2: f64::NAN,
            re: f64::NAN,
            im: f64::NAN,
            period_est: 10.0,
            itrend: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Current dominant-cycle estimate in bars (10 before it has data).
    pub fn period_estimate(&self) -> f64 {
        self.period_est
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input; NaN during warm-up. A non-finite input gives
    /// NaN at that position and does not change the state.
    ///
    /// # Errors
    /// None (kept for the same shape as the other indicators).
    pub fn compute_slice(data: &[f64]) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked()?, data))
    }
}

impl Default for HilbertInstantaneousTrendline {
    fn default() -> Self {
        Self::new_checked().expect("no parameters")
    }
}

impl Indicator for HilbertInstantaneousTrendline {
    fn name(&self) -> &str {
        "HTIT"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

impl ValueIndicator for HilbertInstantaneousTrendline {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;

        self.src.push(x);
        let s = &self.src;
        let price = (4.0 * x + 3.0 * back(s, 1) + 2.0 * back(s, 2) + back(s, 3)) / 10.0;
        self.price.push(price);
        let p = &self.price;
        let smooth = (4.0 * price + 3.0 * back(p, 1) + 2.0 * back(p, 2) + back(p, 3)) / 10.0;
        self.smooth.push(smooth);

        let gain = 0.075 * self.period_est + 0.54;
        let detrender = hilbert(&self.smooth, gain);
        self.detrender.push(detrender);

        let i1 = nz(back(&self.detrender, 3));
        self.i1.push(i1);
        let q1 = hilbert(&self.detrender, gain);
        self.q1.push(q1);

        let j_i = hilbert(&self.i1, gain);
        let j_q = hilbert(&self.q1, gain);

        let (prev_i2, prev_q2) = (nz(self.i2), nz(self.q2));
        let i2 = 0.2 * (i1 - j_q) + 0.8 * prev_i2;
        let q2 = 0.2 * (q1 + j_i) + 0.8 * prev_q2;
        let re = 0.2 * (i2 * prev_i2 + q2 * prev_q2) + 0.8 * nz(self.re);
        let im = 0.2 * (i2 * prev_q2 - q2 * prev_i2) + 0.8 * nz(self.im);
        self.i2 = i2;
        self.q2 = q2;
        self.re = re;
        self.im = im;

        let mut new_p = self.period_est;
        if im.is_finite() && im != 0.0 && re.is_finite() && re != 0.0 {
            let angle_ratio = (im / re).atan();
            let candidate = if angle_ratio != 0.0 { (2.0 * PI) / angle_ratio } else { self.period_est };
            new_p = if candidate.is_finite() { candidate } else { self.period_est };
        }
        self.period_est = 6.0_f64.max(50.0_f64.min(0.2 * new_p + 0.8 * self.period_est));

        let mut angle = if i1 != 0.0 { (q1 / i1).atan() } else { (PI / 2.0) * sign(q1) };
        angle += if i1 < 0.0 {
            PI
        } else if q1 < 0.0 && i1 > 0.0 {
            2.0 * PI
        } else {
            0.0
        };
        angle %= 2.0 * PI;

        let power = (i1 * i1 + q1 * q1).sqrt();
        let component = smooth + 0.07 * power * angle.sin();
        let prev = if self.itrend.is_finite() { self.itrend } else { smooth };
        let itrend = 0.9 * component + 1.1 * prev - 1.0 * prev;
        self.itrend = itrend;
        self.value = itrend;
        self.value
    }
}

impl Display for HilbertInstantaneousTrendline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HTIT")
    }
}
