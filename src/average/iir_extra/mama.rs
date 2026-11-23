use std::f64::consts::PI;
use std::fmt::Display;

use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_range;

const C1: f64 = 0.0962;
const C2: f64 = 0.5769;
const TWO_PI: f64 = 2.0 * PI;

/// `max` that returns NaN when either side is NaN (unlike [`f64::max`]).
fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// `min` that returns NaN when either side is NaN (unlike [`f64::min`]).
fn nan_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

/// Values of one series on the six previous bars: `h[0]` is one bar ago, `h[5]` six bars
/// ago. Bars before the first read as NaN.
#[derive(Debug, Clone, Copy)]
struct History([f64; 6]);

impl History {
    const EMPTY: Self = Self([f64::NAN; 6]);

    /// The value `bars` bars ago (1..=6).
    fn ago(&self, bars: usize) -> f64 {
        self.0[bars - 1]
    }

    fn push(&mut self, x: f64) {
        self.0.copy_within(0..5, 1);
        self.0[0] = x;
    }
}

/// MESA Adaptive Moving Average (MAMA) with its Following Adaptive Moving Average (FAMA).
///
/// Ehlers' MAMA: a Hilbert-transform phase detector runs over a 4-3-2-1 weighted price, and
/// the smoothing factor is `alpha = clamp(fast_limit / (delta_phase / 0.5)^2, slow_limit,
/// fast_limit)`, where `delta_phase` is the change in phase since the previous bar (a jump of
/// 1 radian or more counts as 0; a negative change has `2 pi` added). Then
/// `mama = alpha * price + (1 - alpha) * mama` and
/// `fama = 0.5 * alpha * mama + (1 - 0.5 * alpha) * fama`.
///
/// The port keeps the recursion exactly as the source has it, including its warm-up:
/// - On the first bar, and on any bar after one whose MAMA came out NaN, MAMA, FAMA and the
///   smoother restart at the weighted price.
/// - Values from before the first bar read as NaN, and NaN propagates through the transform.
///   In the source this keeps the in-phase/quadrature smoothing (and so the dominant-period
///   estimate) at NaN for good; the period then settles towards its floor of 6 bars, and the
///   phase alone drives the adaptation.
/// - Early on, the phase can turn NaN, which makes MAMA NaN on that bar (output NaN,
///   [`initialized`](Indicator::initialized) false); the next bar restarts it.
///
/// Outputs: MAMA ([`value`](ValueIndicator::value)) and FAMA ([`Self::fama`]).
///
/// Ported from mihakralj/pinescript (MIT), indicator `mama`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct MesaAdaptiveMovingAverage {
    fast_limit: f64,
    slow_limit: f64,
    src: History,
    price_h: History,
    smooth_h: History,
    dt_h: History,
    i1_h: History,
    q1_h: History,
    period: f64,
    phase: f64,
    i1: f64,
    q1: f64,
    i2: f64,
    q2: f64,
    re: f64,
    im: f64,
    dt: f64,
    smooth: f64,
    mama: f64,
    fama: f64,
    count: usize,
}

/// Short name for [`MesaAdaptiveMovingAverage`].
pub type MAMA = MesaAdaptiveMovingAverage;

impl MesaAdaptiveMovingAverage {
    /// Default upper bound on the smoothing factor.
    pub const DEFAULT_FAST_LIMIT: f64 = 0.5;
    /// Default lower bound on the smoothing factor.
    pub const DEFAULT_SLOW_LIMIT: f64 = 0.05;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `fast_limit` is not in `0.01..=0.99`, `slow_limit` is not in `0.001..=0.5` (NaN
    /// included), or `slow_limit > fast_limit`.
    pub fn new_checked(fast_limit: f64, slow_limit: f64) -> IndicatorResult<Self> {
        check_range("fast_limit", fast_limit, 0.01, 0.99, "must be in 0.01..=0.99")?;
        check_range("slow_limit", slow_limit, 0.001, 0.5, "must be in 0.001..=0.5")?;
        if slow_limit > fast_limit {
            return Err(IndicatorError::InvalidParameter {
                name: "slow_limit",
                value: slow_limit,
                reason: "must be <= fast_limit",
            });
        }
        Ok(Self {
            fast_limit,
            slow_limit,
            src: History::EMPTY,
            price_h: History::EMPTY,
            smooth_h: History::EMPTY,
            dt_h: History::EMPTY,
            i1_h: History::EMPTY,
            q1_h: History::EMPTY,
            period: 0.0,
            phase: 0.0,
            i1: 0.0,
            q1: 0.0,
            i2: 0.0,
            q2: 0.0,
            re: 0.0,
            im: 0.0,
            dt: f64::NAN,
            smooth: f64::NAN,
            mama: f64::NAN,
            fama: f64::NAN,
            count: 0,
        })
    }

    /// Current FAMA value (NaN where MAMA is NaN).
    pub fn fama(&self) -> f64 {
        self.fama
    }

    /// Batch version: runs the streaming indicator over `data` and returns `(mama, fama)`.
    ///
    /// Each output has one value per input; NaN where the indicator is not initialized. A
    /// non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], fast_limit: f64, slow_limit: f64) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(fast_limit, slow_limit)?;
        let mut mama = Vec::with_capacity(data.len());
        let mut fama = Vec::with_capacity(data.len());
        for &x in data {
            if x.is_finite() {
                ind.update_raw(x);
            }
            if x.is_finite() && ind.initialized() {
                mama.push(ind.mama);
                fama.push(ind.fama);
            } else {
                mama.push(f64::NAN);
                fama.push(f64::NAN);
            }
        }
        Ok((mama, fama))
    }

    fn step(&mut self, s0: f64) {
        let (s1, s2, s3) = (self.src.ago(1), self.src.ago(2), self.src.ago(3));
        let price = if s3.is_finite() {
            (4.0 * s0 + 3.0 * s1 + 2.0 * s2 + s3) / 10.0
        } else if s2.is_finite() {
            (4.0 * s0 + 3.0 * s1 + 2.0 * s2) / 9.0
        } else if s1.is_finite() {
            (4.0 * s0 + 3.0 * s1) / 7.0
        } else {
            s0
        };

        if !self.mama.is_finite() {
            self.mama = price;
            self.fama = price;
            self.smooth = price;
        } else {
            let p = &self.price_h;
            self.smooth = (4.0 * price + 3.0 * p.ago(1) + 2.0 * p.ago(2) + p.ago(3)) / 10.0;
            let padj = 0.075 * self.period + 0.54;
            let sm = &self.smooth_h;
            self.dt = (C1 * self.smooth + C2 * sm.ago(2) - C2 * sm.ago(4) - C1 * sm.ago(6)) * padj;
            self.i1 = self.dt_h.ago(3);
            let d = &self.dt_h;
            self.q1 = (C1 * self.dt + C2 * d.ago(2) - C2 * d.ago(4) - C1 * d.ago(6)) * padj;
            let h = &self.i1_h;
            let ji = (C1 * self.i1 + C2 * h.ago(2) - C2 * h.ago(4) - C1 * h.ago(6)) * padj;
            let h = &self.q1_h;
            let jq = (C1 * self.q1 + C2 * h.ago(2) - C2 * h.ago(4) - C1 * h.ago(6)) * padj;

            let (i2_prev, q2_prev) = (self.i2, self.q2);
            self.i2 = 0.2 * (self.i1 - jq) + 0.8 * i2_prev;
            self.q2 = 0.2 * (self.q1 + ji) + 0.8 * q2_prev;
            self.re = 0.2 * (self.i2 * i2_prev + self.q2 * q2_prev) + 0.8 * self.re;
            self.im = 0.2 * (self.i2 * q2_prev - self.q2 * i2_prev) + 0.8 * self.im;

            let period_prev = self.period;
            if self.im.is_finite() && self.im != 0.0 && self.re.is_finite() && self.re != 0.0 {
                self.period = TWO_PI / (self.im / self.re).atan();
            }
            self.period = 0.2 * nan_max(6.0, nan_min(50.0, self.period)) + 0.8 * period_prev;

            let phase_prev = self.phase;
            if self.i1.is_finite() && self.i1 != 0.0 {
                self.phase = (self.q1 / self.i1).atan();
            }
            let mut delta_phase = phase_prev - self.phase;
            if delta_phase >= 1.0 {
                delta_phase = 0.0;
            }
            if delta_phase < 0.0 {
                delta_phase += TWO_PI;
            }
            let alpha = nan_min(self.fast_limit, nan_max(self.slow_limit, self.fast_limit / (delta_phase / 0.5).powi(2)));
            self.mama = alpha * price + (1.0 - alpha) * self.mama;
            self.fama = 0.5 * alpha * self.mama + (1.0 - 0.5 * alpha) * self.fama;
        }

        self.src.push(s0);
        self.price_h.push(price);
        self.smooth_h.push(self.smooth);
        self.dt_h.push(self.dt);
        self.i1_h.push(self.i1);
        self.q1_h.push(self.q1);
    }
}

impl Default for MesaAdaptiveMovingAverage {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_FAST_LIMIT, Self::DEFAULT_SLOW_LIMIT).expect("default parameters are valid")
    }
}

impl Indicator for MesaAdaptiveMovingAverage {
    fn name(&self) -> &str {
        "MAMA"
    }

    fn initialized(&self) -> bool {
        self.mama.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.fast_limit, self.slow_limit).expect("parameters were validated");
    }
}

impl ValueIndicator for MesaAdaptiveMovingAverage {
    fn value(&self) -> f64 {
        self.mama
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.mama;
        }
        self.count += 1;
        self.step(x);
        self.mama
    }
}

impl Display for MesaAdaptiveMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MAMA({}, {})", self.fast_limit, self.slow_limit)
    }
}
