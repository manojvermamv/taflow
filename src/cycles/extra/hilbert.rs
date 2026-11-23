//! Ehlers Hilbert-transform cycle measures: dominant cycle period, phase, phasor components,
//! sine wave, and the homodyne discriminator. They share one private Hilbert-transform core.

use std::f64::consts::PI;
use std::fmt::Display;

use super::{back0, nz, run_outputs, run_slice};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Number of past values kept per internal series (the transform reads up to 6 bars back).
const DEPTH: usize = 7;

/// Start value of the period estimate and of its smoothed copy.
const START_PERIOD: f64 = 15.0;

/// Quadrant-aware arctangent of `y / x`, computed from the smaller magnitude over the larger
/// one (as the reference does). Returns 0 when both are 0.
fn atan2_q(y: f64, x: f64) -> f64 {
    let ay = y.abs();
    let ax = x.abs();
    if (ay == 0.0 || ay.is_nan()) && (ax == 0.0 || ax.is_nan()) {
        return 0.0;
    }
    let mut angle = if ax > ay { (ay / ax).atan() } else { PI / 2.0 - (ax / ay).atan() };
    if x < 0.0 {
        angle = PI - angle;
    }
    if y < 0.0 {
        angle = -angle;
    }
    angle
}

/// The four-tap Hilbert transform of the series in `buf` (newest value `cur`, already pushed),
/// scaled by `bw`. History before the first value reads as 0.
fn hilbert(cur: f64, buf: &RingBuffer<f64>, bw: f64) -> f64 {
    (0.0962 * cur + 0.5769 * back0(buf, 2) - 0.5769 * back0(buf, 4) - 0.0962 * back0(buf, 6)) * bw
}

/// Shared Hilbert-transform pipeline: 4-3-2-1 smoothing, detrender, in-phase / quadrature
/// split, the 0.2 / 0.8 smoothed phasor (`i2`, `q2`) and its smoothed bar-to-bar product
/// (`re`, `im`). Every history read before the first bar is 0.
#[derive(Debug, Clone)]
struct HilbertCore {
    price: RingBuffer<f64>,
    smooth: RingBuffer<f64>,
    detrender: RingBuffer<f64>,
    i1: RingBuffer<f64>,
    q1: RingBuffer<f64>,
    i2: f64,
    q2: f64,
    re: f64,
    im: f64,
}

impl HilbertCore {
    fn new() -> Self {
        Self {
            price: RingBuffer::new(4),
            smooth: RingBuffer::new(DEPTH),
            detrender: RingBuffer::new(DEPTH),
            i1: RingBuffer::new(DEPTH),
            q1: RingBuffer::new(DEPTH),
            i2: 0.0,
            q2: 0.0,
            re: 0.0,
            im: 0.0,
        }
    }

    /// Feeds one price with the filter gain `bw` (`0.075 * smoothed period + 0.54`).
    fn step(&mut self, x: f64, bw: f64) {
        self.price.push(x);
        let sp = (4.0 * x + 3.0 * back0(&self.price, 1) + 2.0 * back0(&self.price, 2) + back0(&self.price, 3)) / 10.0;
        self.smooth.push(sp);
        let det = hilbert(sp, &self.smooth, bw);
        self.detrender.push(det);
        let q1 = hilbert(det, &self.detrender, bw);
        self.q1.push(q1);
        let i1 = back0(&self.detrender, 3);
        self.i1.push(i1);
        let ji = hilbert(i1, &self.i1, bw);
        let jq = hilbert(q1, &self.q1, bw);

        let pi2 = nz(self.i2);
        let pq2 = nz(self.q2);
        let i2 = 0.2 * (i1 - jq) + 0.8 * pi2;
        let q2 = 0.2 * (q1 + ji) + 0.8 * pq2;
        let re_raw = i2 * pi2 + q2 * pq2;
        let im_raw = i2 * pq2 - q2 * pi2;
        self.re = 0.2 * re_raw + 0.8 * nz(self.re);
        self.im = 0.2 * im_raw + 0.8 * nz(self.im);
        self.i2 = i2;
        self.q2 = q2;
    }

    /// The period update shared by the `ht-*` indicators: `2 pi / angle(re, im)` when the
    /// angle is defined, else the previous period, clamped to 6..=50.
    fn update_period(&self, period: f64) -> f64 {
        let mut p = period;
        if self.im != 0.0 || self.re != 0.0 {
            let angle = atan2_q(self.im, self.re);
            if angle != 0.0 && angle.is_finite() {
                let next = 2.0 * PI / angle;
                if next.is_finite() {
                    p = next;
                }
            }
        }
        p.clamp(6.0, 50.0)
    }
}

/// State shared by the four `ht-*` indicators: the core, the period and its smoothed copy.
#[derive(Debug, Clone)]
struct HtState {
    core: HilbertCore,
    period: f64,
    smooth_period: f64,
}

impl HtState {
    fn new() -> Self {
        Self { core: HilbertCore::new(), period: START_PERIOD, smooth_period: START_PERIOD }
    }

    /// One bar: the transform (gain from the previous smoothed period), then the period
    /// update and `smooth = 0.33 * period + 0.67 * smooth`.
    fn step(&mut self, x: f64) {
        let bw = 0.075 * self.smooth_period + 0.54;
        self.core.step(x, bw);
        self.period = self.core.update_period(self.period);
        self.smooth_period = 0.33 * self.period + 0.67 * self.smooth_period;
    }

    /// Phase of the smoothed phasor, or `prev` when the phasor is zero.
    fn phase(&self, prev: f64) -> f64 {
        if self.core.i2 != 0.0 || self.core.q2 != 0.0 { atan2_q(self.core.q2, self.core.i2) } else { prev }
    }
}

// =========================================================================
// HT_DCPERIOD
// =========================================================================

/// Hilbert transform dominant cycle period (HT_DCPERIOD), in bars.
///
/// The price is smoothed with 4-3-2-1 weights, detrended and split into in-phase and
/// quadrature parts by a four-tap Hilbert transform whose gain is
/// `0.075 * smoothed period + 0.54` (previous bar). The phasor `(i2, q2)` is smoothed
/// `0.2 / 0.8`, and so is its bar-to-bar product `(re, im)`. The period is `2 pi / angle(re, im)`
/// (kept when the angle is 0 or undefined), clamped to 6..=50 bars, and the output is
/// `smooth = 0.33 * period + 0.67 * smooth[1]`. Period and smoothed period start at 15.
///
/// Warm-up: none; every history read before the first input is 0, so the first output
/// is 15.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ht-dcperiod`. The reference uses
/// `(high + low + close) / 3` as its default source.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct HilbertDominantCyclePeriod {
    st: HtState,
    value: f64,
    count: usize,
}

/// Short name for [`HilbertDominantCyclePeriod`].
#[allow(non_camel_case_types)]
pub type HT_DCPERIOD = HilbertDominantCyclePeriod;

impl HilbertDominantCyclePeriod {
    /// Creates the indicator. It has no parameters, so this never fails; it exists for the
    /// same shape as the other indicators. [`Default`] gives the same result.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { st: HtState::new(), value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// None (kept for the same shape as the other indicators).
    pub fn compute_slice(data: &[f64]) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked()?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.st.step(x);
        self.st.smooth_period
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

impl Default for HilbertDominantCyclePeriod {
    fn default() -> Self {
        Self::new_checked().expect("no parameters")
    }
}

value_cycle_indicator!(HilbertDominantCyclePeriod, "HT_DCPERIOD");

impl Display for HilbertDominantCyclePeriod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HT_DCPERIOD")
    }
}

// =========================================================================
// HT_DCPHASE
// =========================================================================

/// Hilbert transform dominant cycle phase (HT_DCPHASE), in radians (-pi..=pi).
///
/// Runs the same transform as [`HilbertDominantCyclePeriod`] and outputs the angle of the
/// smoothed phasor, `atan2(q2, i2)`; while the phasor is zero the previous phase is kept
/// (starting at 0).
///
/// Warm-up: none; the first output is 0 for most inputs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ht-dcphase`. The reference uses
/// `(high + low + close) / 3` as its default source.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct HilbertDominantCyclePhase {
    st: HtState,
    phase: f64,
    value: f64,
    count: usize,
}

/// Short name for [`HilbertDominantCyclePhase`].
#[allow(non_camel_case_types)]
pub type HT_DCPHASE = HilbertDominantCyclePhase;

impl HilbertDominantCyclePhase {
    /// Creates the indicator. It has no parameters, so this never fails. [`Default`] gives
    /// the same result.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { st: HtState::new(), phase: 0.0, value: f64::NAN, count: 0 })
    }

    /// Current smoothed dominant cycle period in bars (15 before any input).
    pub fn smoothed_period(&self) -> f64 {
        self.st.smooth_period
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// None (kept for the same shape as the other indicators).
    pub fn compute_slice(data: &[f64]) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked()?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.st.step(x);
        self.phase = self.st.phase(self.phase);
        if self.phase.is_finite() { self.phase } else { f64::NAN }
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

impl Default for HilbertDominantCyclePhase {
    fn default() -> Self {
        Self::new_checked().expect("no parameters")
    }
}

value_cycle_indicator!(HilbertDominantCyclePhase, "HT_DCPHASE");

impl Display for HilbertDominantCyclePhase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HT_DCPHASE")
    }
}

// =========================================================================
// HT_PHASOR
// =========================================================================

/// Hilbert transform phasor components (HT_PHASOR): in-phase and quadrature parts.
///
/// Runs the same transform as [`HilbertDominantCyclePeriod`] and outputs the smoothed
/// phasor: `value()` / [`Self::inphase`] is `i2`, [`Self::quadrature`] is `q2`. A non-finite
/// component (only possible on overflow) is output as 0.
///
/// Warm-up: none; every history read before the first input is 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ht-phasor`. The reference uses
/// `(high + low + close) / 3` as its default source.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct HilbertPhasor {
    st: HtState,
    quadrature: f64,
    value: f64,
    count: usize,
}

/// Short name for [`HilbertPhasor`].
#[allow(non_camel_case_types)]
pub type HT_PHASOR = HilbertPhasor;

impl HilbertPhasor {
    /// Creates the indicator. It has no parameters, so this never fails. [`Default`] gives
    /// the same result.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { st: HtState::new(), quadrature: f64::NAN, value: f64::NAN, count: 0 })
    }

    /// In-phase component (same as `value()`).
    pub fn inphase(&self) -> f64 {
        self.value
    }

    /// Quadrature component (NaN before the first input).
    pub fn quadrature(&self) -> f64 {
        self.quadrature
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(inphase, quadrature)`, one value per input each. A non-finite input gives
    /// NaN at that position and does not change the state.
    ///
    /// # Errors
    /// None (kept for the same shape as the other indicators).
    pub fn compute_slice(data: &[f64]) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let [i, q] = run_outputs(Self::new_checked()?, data, |x| [x.value, x.quadrature]);
        Ok((i, q))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.st.step(x);
        self.quadrature = nz(self.st.core.q2);
        nz(self.st.core.i2)
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

impl Default for HilbertPhasor {
    fn default() -> Self {
        Self::new_checked().expect("no parameters")
    }
}

value_cycle_indicator!(HilbertPhasor, "HT_PHASOR");

impl Display for HilbertPhasor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HT_PHASOR")
    }
}

// =========================================================================
// HT_SINE
// =========================================================================

/// Hilbert transform sine wave (HT_SINE): sine of the dominant cycle phase and a copy led
/// by 45 degrees.
///
/// Runs the same transform as [`HilbertDominantCyclePhase`]; with that phase `p`,
/// `value()` / [`Self::sine`] is `sin(p)` and [`Self::lead_sine`] is `sin(p + pi / 4)`.
/// Crossings of the two mark cycle turns.
///
/// Warm-up: none; the phase starts at 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ht-sine`. The reference uses
/// `(high + low + close) / 3` as its default source.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct HilbertSineWave {
    st: HtState,
    phase: f64,
    lead_sine: f64,
    value: f64,
    count: usize,
}

/// Short name for [`HilbertSineWave`].
#[allow(non_camel_case_types)]
pub type HT_SINE = HilbertSineWave;

impl HilbertSineWave {
    /// Creates the indicator. It has no parameters, so this never fails. [`Default`] gives
    /// the same result.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { st: HtState::new(), phase: 0.0, lead_sine: f64::NAN, value: f64::NAN, count: 0 })
    }

    /// Sine of the phase (same as `value()`).
    pub fn sine(&self) -> f64 {
        self.value
    }

    /// Sine of the phase plus 45 degrees (NaN before the first input).
    pub fn lead_sine(&self) -> f64 {
        self.lead_sine
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(sine, lead_sine)`, one value per input each. A non-finite input gives NaN
    /// at that position and does not change the state.
    ///
    /// # Errors
    /// None (kept for the same shape as the other indicators).
    pub fn compute_slice(data: &[f64]) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let [s, l] = run_outputs(Self::new_checked()?, data, |x| [x.value, x.lead_sine]);
        Ok((s, l))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.st.step(x);
        self.phase = self.st.phase(self.phase);
        self.lead_sine = (self.phase + PI / 4.0).sin();
        self.phase.sin()
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

impl Default for HilbertSineWave {
    fn default() -> Self {
        Self::new_checked().expect("no parameters")
    }
}

value_cycle_indicator!(HilbertSineWave, "HT_SINE");

impl Display for HilbertSineWave {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HT_SINE")
    }
}

// =========================================================================
// HOMOD
// =========================================================================

/// Homodyne discriminator dominant cycle (HOMOD), in bars.
///
/// Runs the Hilbert transform of [`HilbertDominantCyclePeriod`] (gain from the previous
/// smoothed period), then: when `|re| + |im| > 1e-10` and the angle `a = atan2(im, re)` has
/// `|a| > 1e-10`, `period = 0.2 * clamp(|2 pi / a|, min_period, max_period) + 0.8 * period`.
/// The smoothed period is `s += 0.33 * (period - s)`; both start at 15. The output is `s`
/// divided by `1 - 0.67^n` (bias-corrected warm-up) until `0.67^n` falls to `1e-10`, then `s`.
///
/// Warm-up: none; every history read before the first input is 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `homod`. The reference uses
/// `(high + low + close) / 3` as its default source.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct HomodyneDiscriminator {
    min_period: f64,
    max_period: f64,
    core: HilbertCore,
    period: f64,
    smooth_period: f64,
    decay: f64,
    warmup: bool,
    value: f64,
    count: usize,
}

/// Short name for [`HomodyneDiscriminator`].
pub type HOMOD = HomodyneDiscriminator;

impl HomodyneDiscriminator {
    /// Default shortest reported cycle.
    pub const DEFAULT_MIN_PERIOD: f64 = 6.0;
    /// Default longest reported cycle.
    pub const DEFAULT_MAX_PERIOD: f64 = 50.0;

    /// Smoothing of the period.
    const ALPHA: f64 = 0.33;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `min_period` is not finite or below 1, or `max_period` is not finite or below
    /// `min_period + 0.5`.
    pub fn new_checked(min_period: f64, max_period: f64) -> IndicatorResult<Self> {
        if !(min_period.is_finite() && min_period >= 1.0) {
            return Err(IndicatorError::InvalidParameter {
                name: "min_period",
                value: min_period,
                reason: "must be finite and >= 1",
            });
        }
        if !(max_period.is_finite() && max_period >= min_period + 0.5) {
            return Err(IndicatorError::InvalidParameter {
                name: "max_period",
                value: max_period,
                reason: "must be finite and >= min_period + 0.5",
            });
        }
        Ok(Self {
            min_period,
            max_period,
            core: HilbertCore::new(),
            period: START_PERIOD,
            smooth_period: START_PERIOD,
            decay: 1.0,
            warmup: true,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], min_period: f64, max_period: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(min_period, max_period)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let bw = 0.075 * self.smooth_period + 0.54;
        self.core.step(x, bw);
        let (re, im) = (self.core.re, self.core.im);
        if re.abs() + im.abs() > 1e-10 {
            let angle = atan2_q(im, re);
            if angle.abs() > 1e-10 {
                let candidate = 2.0 * PI / angle;
                let clamped = self.min_period.max(self.max_period.min(candidate.abs()));
                self.period = 0.2 * clamped + 0.8 * self.period;
            }
        }
        self.smooth_period += Self::ALPHA * (self.period - self.smooth_period);
        let mut result = self.smooth_period;
        if self.warmup {
            self.decay *= 1.0 - Self::ALPHA;
            let denom = 1.0 - self.decay;
            if denom > 1e-10 {
                result /= denom;
            }
            self.warmup = self.decay > 1e-10;
        }
        if result.is_finite() { result } else { f64::NAN }
    }

    fn clear(&mut self) {
        *self = Self::new_checked(self.min_period, self.max_period).expect("validated");
    }
}

impl Default for HomodyneDiscriminator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_MIN_PERIOD, Self::DEFAULT_MAX_PERIOD).expect("valid defaults")
    }
}

value_cycle_indicator!(HomodyneDiscriminator, "HOMOD");

impl Display for HomodyneDiscriminator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HOMOD({}, {})", self.min_period, self.max_period)
    }
}
