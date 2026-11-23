use std::f64::consts::PI;
use std::fmt::Display;

use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;

/// Hilbert Transform Trend Mode (HT_TRENDMODE).
///
/// Ehlers' Hilbert transform discriminator: a 4-3-2-1 weighted smoothing of the price,
/// a detrender and in-phase / quadrature components (Hilbert FIR `0.0962, 0.5769` scaled by
/// `0.075 * smooth_period + 0.54`), the homodyne discriminator for the cycle period
/// (clamped to 6..50 and smoothed `0.33 / 0.67`), and the instantaneous period from the
/// change of the dominant cycle phase. The output is `1.0` (trend mode) when the
/// instantaneous period exceeds 1.5 times the smoothed cycle period, else `0.0` (cycle
/// mode). History before the first input reads as 0; the periods start at 15.
///
/// Warm-up: a value from the first input on (the first bars reflect the zero history).
///
/// Ported from mihakralj/pinescript (MIT), indicator `ht-trendmode`.
///
/// Streaming: O(1) per update and O(1) memory (short fixed histories).
#[derive(Debug, Clone)]
pub struct HilbertTransformTrendMode {
    /// Newest first: price[0..4], smooth[0..7], detrender[0..7], i1[0..7], q1[0..7].
    price: [f64; 4],
    smooth: [f64; 7],
    detrender: [f64; 7],
    i1: [f64; 7],
    q1: [f64; 7],
    i2: f64,
    q2: f64,
    re: f64,
    im: f64,
    period: f64,
    smooth_period: f64,
    dc_phase: f64,
    delta_phase: f64,
    inst_period: f64,
    value: f64,
    count: usize,
}

/// Short name for [`HilbertTransformTrendMode`].
#[allow(non_camel_case_types)]
pub type HT_TRENDMODE = HilbertTransformTrendMode;

/// Shifts `hist` one place towards the past and puts `x` at index 0.
fn push<const N: usize>(hist: &mut [f64; N], x: f64) {
    hist.copy_within(0..N - 1, 1);
    hist[0] = x;
}

/// The Hilbert FIR `0.0962 x + 0.5769 x[2] - 0.5769 x[4] - 0.0962 x[6]` (newest first).
fn hilbert(h: &[f64; 7]) -> f64 {
    0.0962 * h[0] + 0.5769 * h[2] - 0.5769 * h[4] - 0.0962 * h[6]
}

/// Numerically stable arctangent of `y / x` in `-PI..=PI` (0 when both are 0).
fn stable_atan2(y: f64, x: f64) -> f64 {
    if y == 0.0 && x == 0.0 {
        return 0.0;
    }
    let (ay, ax) = (y.abs(), x.abs());
    let mut angle = if ax > ay { (ay / ax).atan() } else { PI / 2.0 - (ax / ay).atan() };
    if x < 0.0 {
        angle = PI - angle;
    }
    if y < 0.0 {
        angle = -angle;
    }
    angle
}

impl HilbertTransformTrendMode {
    /// Creates the indicator. It has no parameters, so this cannot fail.
    ///
    /// # Errors
    /// Never; the `Result` matches the other types.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self {
            price: [0.0; 4],
            smooth: [0.0; 7],
            detrender: [0.0; 7],
            i1: [0.0; 7],
            q1: [0.0; 7],
            i2: 0.0,
            q2: 0.0,
            re: 0.0,
            im: 0.0,
            period: 15.0,
            smooth_period: 15.0,
            dc_phase: 0.0,
            delta_phase: 0.0,
            inst_period: 15.0,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Smoothed dominant cycle period (15 before the first input).
    pub fn smooth_period(&self) -> f64 {
        self.smooth_period
    }

    /// Instantaneous period from the phase change (15 before the first input).
    pub fn inst_period(&self) -> f64 {
        self.inst_period
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input (`1.0` or `0.0`). A non-finite input gives NaN at
    /// that position and does not change the state.
    ///
    /// # Errors
    /// None in practice (there are no parameters); the `Result` matches the other types.
    pub fn compute_slice(data: &[f64]) -> IndicatorResult<Vec<f64>> {
        Ok(super::run_slice(Self::new_checked()?, data))
    }
}

impl Default for HilbertTransformTrendMode {
    fn default() -> Self {
        Self::new_checked().expect("no parameters")
    }
}

impl Indicator for HilbertTransformTrendMode {
    fn name(&self) -> &str {
        "HT_TRENDMODE"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

impl ValueIndicator for HilbertTransformTrendMode {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let bandwidth = 0.075 * self.smooth_period + 0.54;
        push(&mut self.price, x);
        let p = &self.price;
        push(&mut self.smooth, (4.0 * p[0] + 3.0 * p[1] + 2.0 * p[2] + p[3]) / 10.0);
        push(&mut self.detrender, hilbert(&self.smooth) * bandwidth);
        push(&mut self.q1, hilbert(&self.detrender) * bandwidth);
        push(&mut self.i1, self.detrender[3]);
        let ji = hilbert(&self.i1) * bandwidth;
        let jq = hilbert(&self.q1) * bandwidth;

        let (prev_i2, prev_q2) = (self.i2, self.q2);
        let i2 = 0.2 * (self.i1[0] - jq) + 0.8 * prev_i2;
        let q2 = 0.2 * (self.q1[0] + ji) + 0.8 * prev_q2;
        let raw_re = i2 * prev_i2 + q2 * prev_q2;
        let raw_im = i2 * prev_q2 - q2 * prev_i2;
        self.i2 = i2;
        self.q2 = q2;
        self.re = 0.2 * raw_re + 0.8 * self.re;
        self.im = 0.2 * raw_im + 0.8 * self.im;
        let (re, im) = (self.re, self.im);

        if im != 0.0 || re != 0.0 {
            let angle = stable_atan2(im, re);
            if angle != 0.0 {
                self.period = (2.0 * PI) / angle;
            }
        }
        self.period = self.period.clamp(6.0, 50.0);
        self.smooth_period = 0.33 * self.period + 0.67 * self.smooth_period;

        let prev_dc_phase = self.dc_phase;
        if im != 0.0 || re != 0.0 {
            self.dc_phase = stable_atan2(im, re);
        }
        let mut delta_phase = self.dc_phase - prev_dc_phase;
        if delta_phase.abs() < 0.1 {
            delta_phase = self.delta_phase;
        }
        self.delta_phase = delta_phase;

        // The previous bar's instantaneous period, read as 0 on the first bar.
        let prev_inst = if self.count == 0 { 0.0 } else { self.inst_period };
        if delta_phase != 0.0 {
            let temp = (2.0 * PI) / delta_phase;
            self.inst_period = 0.33 * temp + 0.67 * prev_inst;
        }
        self.value = if self.inst_period > 1.5 * self.smooth_period { 1.0 } else { 0.0 };
        self.count += 1;
        self.value
    }
}

impl Display for HilbertTransformTrendMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HT_TRENDMODE")
    }
}
