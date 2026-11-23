use std::f64::consts::PI;
use std::fmt::Display;

use super::shared1::run_values;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Smoothed Adaptive Momentum (SAM), Ehlers.
///
/// A homodyne discriminator measures the dominant cycle period: a 4-bar weighted average of
/// the price goes through a Hilbert transform (detrender, in-phase and quadrature parts and
/// their 90-degree advances); the phasor products are smoothed with weight `alpha`, their
/// angle gives a period clamped to 6..=50, smoothed twice (0.33, then 0.15). The momentum
/// `price - price[n]` over `n = max(trunc(period), 1)` bars is then filtered by a two-pole
/// super smoother with cutoff `cutoff`.
///
/// No warm-up gap: as in the source, values before the first price read as 0, so the early
/// outputs carry that start-up transient.
///
/// Ported from mihakralj/pinescript (MIT), indicator `sam`.
///
/// Streaming: O(1) per update; memory O(1) (the price history is capped at 51 values,
/// enough for the longest cycle).
#[derive(Debug, Clone)]
pub struct SmoothedAdaptiveMomentum {
    alpha: f64,
    cutoff: usize,
    c: [f64; 3],
    src: RingBuffer<f64>,
    smooth: RingBuffer<f64>,
    detrend: RingBuffer<f64>,
    q1: RingBuffer<f64>,
    i1: RingBuffer<f64>,
    ji: f64,
    jq: f64,
    i2: f64,
    q2: f64,
    re: f64,
    im: f64,
    inst_period: f64,
    dc_period: f64,
    momentum: f64,
    filt1: f64,
    filt2: f64,
    value: f64,
}

/// Short name for [`SmoothedAdaptiveMomentum`].
pub type SAM = SmoothedAdaptiveMomentum;

/// Value `k` updates back (0 = newest), 0 before the history starts.
fn lag(buf: &RingBuffer<f64>, k: usize) -> f64 {
    buf.get_back(k).unwrap_or(0.0)
}

/// The Hilbert transform kernel over lags 0, 2, 4 and 6 of `buf`.
fn hilbert(buf: &RingBuffer<f64>) -> f64 {
    0.0962 * lag(buf, 0) + 0.5769 * lag(buf, 2) - 0.5769 * lag(buf, 4) - 0.0962 * lag(buf, 6)
}

impl SmoothedAdaptiveMomentum {
    /// Default smoothing weight of the cycle measurement.
    pub const DEFAULT_ALPHA: f64 = 0.07;
    /// Default super smoother cutoff period.
    pub const DEFAULT_CUTOFF: usize = 8;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `alpha` is NaN or outside `[0.01, 1]`, or `cutoff` is 1.
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `cutoff` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(alpha: f64, cutoff: usize) -> IndicatorResult<Self> {
        check_range("alpha", alpha, 0.01, 1.0, "must be within [0.01, 1]")?;
        check_period("cutoff", cutoff, 2)?;
        let root2pi = 2.0_f64.sqrt() * PI;
        let a1 = (-root2pi / cutoff as f64).exp();
        let b1 = 2.0 * a1 * (root2pi / cutoff as f64).cos();
        let c2 = b1;
        let c3 = -a1 * a1;
        let c1 = 1.0 - c2 - c3;
        Ok(Self {
            alpha,
            cutoff,
            c: [c1, c2, c3],
            src: RingBuffer::new(51),
            smooth: RingBuffer::new(7),
            detrend: RingBuffer::new(7),
            q1: RingBuffer::new(7),
            i1: RingBuffer::new(7),
            ji: 0.0,
            jq: 0.0,
            i2: 0.0,
            q2: 0.0,
            re: 0.0,
            im: 0.0,
            inst_period: 0.0,
            dc_period: 0.0,
            momentum: 0.0,
            filt1: 0.0,
            filt2: 0.0,
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data` (closing prices in the source).
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], alpha: f64, cutoff: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(alpha, cutoff)?, data))
    }
}

impl Default for SmoothedAdaptiveMomentum {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_ALPHA, Self::DEFAULT_CUTOFF).expect("default parameters are valid")
    }
}

impl Indicator for SmoothedAdaptiveMomentum {
    fn name(&self) -> &str {
        "SAM"
    }

    fn initialized(&self) -> bool {
        !self.src.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.src.is_empty()
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.alpha, self.cutoff).expect("parameters were validated");
    }
}

impl ValueIndicator for SmoothedAdaptiveMomentum {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let a = self.alpha;
        self.src.push(x);
        let s = |k: usize| lag(&self.src, k);
        let smooth = (s(0) + 2.0 * s(1) + 2.0 * s(2) + s(3)) / 6.0;
        self.smooth.push(smooth);

        let detrend = hilbert(&self.smooth) * (0.075 * lag(&self.detrend, 0) + 0.54);
        self.detrend.push(detrend);
        let q1 = hilbert(&self.detrend) * (0.075 * lag(&self.q1, 0) + 0.54);
        self.q1.push(q1);
        let i1 = lag(&self.detrend, 3);
        self.i1.push(i1);
        let ji = hilbert(&self.i1) * (0.075 * self.ji + 0.54);
        let jq = hilbert(&self.q1) * (0.075 * self.jq + 0.54);
        self.ji = ji;
        self.jq = jq;

        let i2 = a * (i1 - jq) + (1.0 - a) * self.i2;
        let q2 = a * (q1 + ji) + (1.0 - a) * self.q2;
        let raw_re = i2 * self.i2 + q2 * self.q2;
        let raw_im = i2 * self.q2 - q2 * self.i2;
        self.i2 = i2;
        self.q2 = q2;
        self.re = a * raw_re + (1.0 - a) * self.re;
        self.im = a * raw_im + (1.0 - a) * self.im;

        let mut period = 0.0;
        if self.im != 0.0 && self.re != 0.0 && self.im.is_finite() && self.re.is_finite() {
            let angle = (self.im / self.re).atan();
            period = if angle != 0.0 { (2.0 * PI) / angle } else { 0.0 };
        }
        period = period.clamp(6.0, 50.0);
        self.inst_period = 0.33 * period + 0.67 * self.inst_period;
        self.dc_period = 0.15 * self.inst_period + 0.85 * self.dc_period;

        let dc_len = (self.dc_period.trunc() as usize).max(1);
        let momentum = s(0) - s(dc_len);
        let [c1, c2, c3] = self.c;
        let filt = (c1 * (momentum + self.momentum)) / 2.0 + c2 * self.filt1 + c3 * self.filt2;
        self.momentum = momentum;
        self.filt2 = self.filt1;
        self.filt1 = filt;
        self.value = filt;
        self.value
    }
}

impl Display for SmoothedAdaptiveMomentum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SAM({}, {})", self.alpha, self.cutoff)
    }
}
