//! Ehlers-style recursive filters: 3-pole Butterworth, 2- and 3-pole super smoothers, 2-pole
//! high-pass, band-pass and automatic gain control.

use std::f64::consts::PI;
use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Coefficients `(c1, c2, c3)` of Ehlers' two-pole high-pass filter for a cutoff period.
fn highpass_coefs(length: usize) -> (f64, f64, f64) {
    let arg = 2f64.sqrt() * PI / length as f64;
    let e = (-arg).exp();
    let c2 = 2.0 * e * arg.cos();
    let c3 = -e * e;
    ((1.0 + c2 - c3) / 4.0, c2, c3)
}

/// Coefficients `(c1, c2, c3)` of Ehlers' two-pole super smoother for a cutoff period.
fn smoother_coefs(length: usize) -> (f64, f64, f64) {
    let arg = 2f64.sqrt() * PI / length as f64;
    let e = (-arg).exp();
    let c2 = 2.0 * e * arg.cos();
    let c3 = -e * e;
    (1.0 - c2 - c3, c2, c3)
}

// =========================================================================
// 3-pole Butterworth
// =========================================================================

/// Ehlers three-pole Butterworth low-pass filter (BUTTER3).
///
/// With `a = exp(-pi / length)`, `b = 2a cos(sqrt(3) pi / length)` and `c = a^2`:
///
/// ```text
/// y = (1 - b + c)(1 - c) / 8 * (x + 3 x[1] + 3 x[2] + x[3])
///     + (b + c) y[1] - (c + b c) y[2] + c^2 y[3]
/// ```
///
/// A steeper roll-off than the two-pole version, with more lag.
///
/// Warm-up: the first four outputs are the inputs themselves; the recursion starts on the
/// fifth input.
///
/// Ported from mihakralj/pinescript (MIT), indicator `butter3`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct EhlersButterworth3Pole {
    length: usize,
    coef: [f64; 4],
    x: [f64; 3],
    y: [f64; 3],
    value: f64,
    count: usize,
}

/// Short name for [`EhlersButterworth3Pole`].
pub type BUTTER3 = EhlersButterworth3Pole;

impl EhlersButterworth3Pole {
    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `length`
    /// is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 2)?;
        let p = length as f64;
        let a1 = (-PI / p).exp();
        let b1 = 2.0 * a1 * ((3f64.sqrt() * PI) / p).cos();
        let c1 = a1 * a1;
        let coef = [((1.0 - b1 + c1) * (1.0 - c1)) / 8.0, b1 + c1, -(c1 + b1 * c1), c1 * c1];
        Ok(Self { length, coef, x: [f64::NAN; 3], y: [f64::NAN; 3], value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let [x1, x2, x3] = self.x;
        let [y1, y2, y3] = self.y;
        let c = self.coef;
        let y = if self.count < 4 {
            x
        } else {
            c[0] * (x + 3.0 * x1 + 3.0 * x2 + x3) + c[1] * y1 + c[2] * y2 + c[3] * y3
        };
        self.x = [x, x1, x2];
        self.y = [y, y1, y2];
        y
    }

    fn clear(&mut self) {
        self.x = [f64::NAN; 3];
        self.y = [f64::NAN; 3];
        self.value = f64::NAN;
        self.count = 0;
    }
}

single_output_filter!(EhlersButterworth3Pole, "BUTTER3");

impl Display for EhlersButterworth3Pole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BUTTER3({})", self.length)
    }
}

// =========================================================================
// 2-pole super smoother (no input averaging)
// =========================================================================

/// Two-pole super smoother filter (SSF2), applied to the raw price.
///
/// `y = c1 * x + c2 * y[1] + c3 * y[2]` with `arg = sqrt(2) pi / length`,
/// `c2 = 2 exp(-arg) cos(arg)`, `c3 = -exp(-2 arg)` and `c1 = 1 - c2 - c3`.
///
/// Warm-up: missing history is filled with the nearest available input, so the first
/// output equals the first input and the second is `c1 x + c2 y[1] + c3 x[1]`.
///
/// This differs from taflow's [`EhlersSuperSmoother`](crate::filters::EhlersSuperSmoother),
/// which filters the two-bar average `(x + x[1]) / 2`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ssf2`. The indicator `ssf` of the
/// same collection computes the identical filter.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct SuperSmootherFilter2Pole {
    length: usize,
    c1: f64,
    c2: f64,
    c3: f64,
    x1: f64,
    y1: f64,
    y2: f64,
    value: f64,
    count: usize,
}

/// Short name for [`SuperSmootherFilter2Pole`].
pub type SSF2 = SuperSmootherFilter2Pole;

impl SuperSmootherFilter2Pole {
    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        let (c1, c2, c3) = smoother_coefs(length);
        Ok(Self { length, c1, c2, c3, x1: f64::NAN, y1: f64::NAN, y2: f64::NAN, value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let (h1, h2) = match self.count {
            0 => (x, x),
            1 => (self.y1, self.x1),
            _ => (self.y1, self.y2),
        };
        let y = self.c1 * x + self.c2 * h1 + self.c3 * h2;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    fn clear(&mut self) {
        self.x1 = f64::NAN;
        self.y1 = f64::NAN;
        self.y2 = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

single_output_filter!(SuperSmootherFilter2Pole, "SSF2");

impl Display for SuperSmootherFilter2Pole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SSF2({})", self.length)
    }
}

// =========================================================================
// 3-pole super smoother (no input averaging)
// =========================================================================

/// Three-pole super smoother filter (SSF3), applied to the raw price.
///
/// `y = k1 * x + k2 * y[1] + k3 * y[2] + k4 * y[3]` with `a = exp(-pi / length)`,
/// `b = 2 a cos(sqrt(3) pi / length)`, `c = a^2`, `k2 = b + c`, `k3 = -(c + b c)`,
/// `k4 = c^2` and `k1 = 1 - k2 - k3 - k4`.
///
/// Warm-up: missing outputs are filled with the input of the same age, so the first output
/// equals the first input. This differs from [`EhlersButterworth3Pole`], which uses the
/// same poles but feeds `x + 3 x[1] + 3 x[2] + x[3]` and passes the first four inputs through.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ssf3`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct SuperSmootherFilter3Pole {
    length: usize,
    k: [f64; 4],
    x1: f64,
    x2: f64,
    y: [f64; 3],
    value: f64,
    count: usize,
}

/// Short name for [`SuperSmootherFilter3Pole`].
pub type SSF3 = SuperSmootherFilter3Pole;

impl SuperSmootherFilter3Pole {
    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        let p = length as f64;
        let a1 = (-PI / p).exp();
        let b1 = 2.0 * a1 * (3f64.sqrt() * PI / p).cos();
        let c1 = a1 * a1;
        let k2 = b1 + c1;
        let k3 = -(c1 + b1 * c1);
        let k4 = c1 * c1;
        let k1 = 1.0 - k2 - k3 - k4;
        Ok(Self { length, k: [k1, k2, k3, k4], x1: f64::NAN, x2: f64::NAN, y: [f64::NAN; 3], value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        // Inputs of the same age stand in for outputs that do not exist yet.
        let [y1, y2, y3] = self.y;
        let (f1, f2, f3) = match self.count {
            0 => (x, x, x),
            1 => (y1, self.x1, self.x1),
            2 => (y1, y2, self.x2),
            _ => (y1, y2, y3),
        };
        let [k1, k2, k3, k4] = self.k;
        let y = k1 * x + k2 * f1 + k3 * f2 + k4 * f3;
        self.x2 = self.x1;
        self.x1 = x;
        self.y = [y, y1, y2];
        y
    }

    fn clear(&mut self) {
        self.x1 = f64::NAN;
        self.x2 = f64::NAN;
        self.y = [f64::NAN; 3];
        self.value = f64::NAN;
        self.count = 0;
    }
}

single_output_filter!(SuperSmootherFilter3Pole, "SSF3");

impl Display for SuperSmootherFilter3Pole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SSF3({})", self.length)
    }
}

/// The second-order difference state shared by the high-pass stages below.
#[derive(Debug, Clone, Copy)]
struct HighpassState {
    x1: f64,
    x2: f64,
    hp1: f64,
    hp2: f64,
}

impl HighpassState {
    const EMPTY: Self = Self { x1: f64::NAN, x2: f64::NAN, hp1: 0.0, hp2: 0.0 };

    /// `count` earlier inputs exist. Missing input history is filled with the nearest
    /// available input; missing high-pass history is 0.
    fn update(&mut self, count: usize, x: f64, c1: f64, c2: f64, c3: f64) -> f64 {
        let s1 = if count >= 1 { self.x1 } else { x };
        let s2 = if count >= 2 { self.x2 } else { s1 };
        let hp = c1 * (x - 2.0 * s1 + s2) + c2 * self.hp1 + c3 * self.hp2;
        self.x2 = self.x1;
        self.x1 = x;
        self.hp2 = self.hp1;
        self.hp1 = hp;
        hp
    }
}

// =========================================================================
// 2-pole high-pass, plotted as price minus high-pass
// =========================================================================

/// Two-pole high-pass filter (HPF), returned as the trend component `price - highpass`.
///
/// With `w = 2 pi / length` and `alpha = (cos w + sin w - 1) / cos w`, the high-pass is
/// `hp = (1 - alpha/2)^2 (x - 2 x[1] + x[2]) + 2 (1 - alpha) hp[1] - (1 - alpha)^2 hp[2]`,
/// and the output is `x - hp`: what remains after cycles shorter than `length` are removed.
///
/// Warm-up: high-pass history starts at 0 and missing inputs are filled with the nearest
/// available one, so the first output equals the first input.
///
/// Ported from mihakralj/pinescript (MIT), indicator `hpf`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct HighpassFilter2Pole {
    length: usize,
    gain: f64,
    one_minus_alpha: f64,
    hp: HighpassState,
    value: f64,
    count: usize,
}

/// Short name for [`HighpassFilter2Pole`].
pub type HPF = HighpassFilter2Pole;

impl HighpassFilter2Pole {
    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        let omega = 2.0 * PI / length as f64;
        let cos_omega = omega.cos();
        let mut alpha = if cos_omega != 0.0 { (cos_omega + omega.sin() - 1.0) / cos_omega } else { 0.0 };
        if !alpha.is_finite() {
            alpha = 0.0;
        }
        let gain = (1.0 - alpha / 2.0) * (1.0 - alpha / 2.0);
        Ok(Self { length, gain, one_minus_alpha: 1.0 - alpha, hp: HighpassState::EMPTY, value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let oma = self.one_minus_alpha;
        // `2 oma hp[1] - oma^2 hp[2]` written as `+ (2 oma) hp[1] + (-oma^2) hp[2]`.
        let hp = self.hp.update(self.count, x, self.gain, 2.0 * oma, -(oma * oma));
        x - hp
    }

    fn clear(&mut self) {
        self.hp = HighpassState::EMPTY;
        self.value = f64::NAN;
        self.count = 0;
    }
}

single_output_filter!(HighpassFilter2Pole, "HPF");

impl Display for HighpassFilter2Pole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HPF({})", self.length)
    }
}

// =========================================================================
// Band-pass (plotted as price minus band-pass)
// =========================================================================

/// Band-pass filter (BPF), returned as `price - bandpass`.
///
/// Stage 1 is Ehlers' two-pole high-pass with cutoff `lower` (removes cycles longer than
/// `lower`); stage 2 is a two-pole super smoother with cutoff `upper` applied to it. The
/// band-pass is the smoothed high-pass; the output subtracts it from the price, so it is
/// the price with that band of cycles taken out.
///
/// Warm-up: high-pass history starts at 0, the smoother's missing history is filled with
/// the current (then previous) value, and missing inputs with the nearest available one;
/// there is a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `bpf`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct BandpassFilter {
    lower: usize,
    upper: usize,
    hpc: (f64, f64, f64),
    lpc: (f64, f64, f64),
    hp: HighpassState,
    bp1: f64,
    bp2: f64,
    value: f64,
    count: usize,
}

/// Short name for [`BandpassFilter`].
pub type BPF = BandpassFilter;

impl BandpassFilter {
    /// Default high-pass cutoff period.
    pub const DEFAULT_LOWER: usize = 10;
    /// Default low-pass (smoother) cutoff period.
    pub const DEFAULT_UPPER: usize = 20;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `lower` or
    /// `upper` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(lower: usize, upper: usize) -> IndicatorResult<Self> {
        check_period("lower", lower, 1)?;
        check_period("upper", upper, 1)?;
        Ok(Self {
            lower,
            upper,
            hpc: highpass_coefs(lower),
            lpc: smoother_coefs(upper),
            hp: HighpassState::EMPTY,
            bp1: f64::NAN,
            bp2: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], lower: usize, upper: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(lower, upper)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let (h1, h2, h3) = self.hpc;
        let hp = self.hp.update(self.count, x, h1, h2, h3);
        let bp1 = if self.count >= 1 { self.bp1 } else { hp };
        let bp2 = if self.count >= 2 { self.bp2 } else { bp1 };
        let (l1, l2, l3) = self.lpc;
        let bp = l1 * hp + l2 * bp1 + l3 * bp2;
        self.bp2 = self.bp1;
        self.bp1 = bp;
        x - bp
    }

    fn clear(&mut self) {
        self.hp = HighpassState::EMPTY;
        self.bp1 = f64::NAN;
        self.bp2 = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for BandpassFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LOWER, Self::DEFAULT_UPPER).expect("default parameters are valid")
    }
}

single_output_filter!(BandpassFilter, "BPF");

impl Display for BandpassFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BPF({}, {})", self.lower, self.upper)
    }
}

// =========================================================================
// Automatic gain control
// =========================================================================

/// Ehlers automatic gain control (AGC): a roofing filter normalised by its decaying peak.
///
/// Stage 1 is a two-pole high-pass (cutoff `hp_length`), stage 2 a super smoother (cutoff
/// `ss_length`); together they give the roofing filter (output [`filter`](Self::filter)).
/// Each bar the peak is multiplied by `decay` and raised to `|filter|` if that is larger;
/// the main output is `filter / peak`, which stays within -1..=1.
///
/// Warm-up: high-pass history starts at 0, the smoother's missing history is filled with
/// the high-pass values, and the peak starts at `1e-7`; both outputs exist from the first
/// input on (the first values are 0).
///
/// Ported from mihakralj/pinescript (MIT), indicator `agc`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct EhlersAutomaticGainControl {
    decay: f64,
    hp_length: usize,
    ss_length: usize,
    hpc: (f64, f64, f64),
    ssc: (f64, f64, f64),
    hp: HighpassState,
    roof1: f64,
    roof2: f64,
    peak: f64,
    filter: f64,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersAutomaticGainControl`].
pub type AGC = EhlersAutomaticGainControl;

impl EhlersAutomaticGainControl {
    /// Default peak decay per bar.
    pub const DEFAULT_DECAY: f64 = 0.991;
    /// Default high-pass cutoff period.
    pub const DEFAULT_HP_LENGTH: usize = 48;
    /// Default super smoother cutoff period.
    pub const DEFAULT_SS_LENGTH: usize = 10;
    const PEAK_START: f64 = 0.0000001;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `decay`
    ///   is not finite or outside `0.9..=0.9999`.
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `hp_length` or
    ///   `ss_length` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(decay: f64, hp_length: usize, ss_length: usize) -> IndicatorResult<Self> {
        check_range("decay", decay, 0.9, 0.9999, "must be within 0.9..=0.9999")?;
        check_period("hp_length", hp_length, 1)?;
        check_period("ss_length", ss_length, 1)?;
        Ok(Self {
            decay,
            hp_length,
            ss_length,
            hpc: highpass_coefs(hp_length),
            ssc: smoother_coefs(ss_length),
            hp: HighpassState::EMPTY,
            roof1: f64::NAN,
            roof2: f64::NAN,
            peak: Self::PEAK_START,
            filter: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// The roofing filter (high-pass then super smoother) before normalisation.
    pub fn filter(&self) -> f64 {
        self.filter
    }

    /// Batch version: runs the streaming indicator over `data`. Returns `(agc, filter)`.
    ///
    /// Each output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        decay: f64,
        hp_length: usize,
        ss_length: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(decay, hp_length, ss_length)?;
        let mut agc = Vec::with_capacity(data.len());
        let mut filt = Vec::with_capacity(data.len());
        for &x in data {
            if x.is_finite() {
                ind.update_raw(x);
                agc.push(if ind.value.is_finite() { ind.value } else { f64::NAN });
                filt.push(if ind.filter.is_finite() { ind.filter } else { f64::NAN });
            } else {
                agc.push(f64::NAN);
                filt.push(f64::NAN);
            }
        }
        Ok((agc, filt))
    }
}

impl Default for EhlersAutomaticGainControl {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_DECAY, Self::DEFAULT_HP_LENGTH, Self::DEFAULT_SS_LENGTH)
            .expect("default parameters are valid")
    }
}

impl Indicator for EhlersAutomaticGainControl {
    fn name(&self) -> &str {
        "AGC"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.hp = HighpassState::EMPTY;
        self.roof1 = f64::NAN;
        self.roof2 = f64::NAN;
        self.peak = Self::PEAK_START;
        self.filter = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for EhlersAutomaticGainControl {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let (h1, h2, h3) = self.hpc;
        let prev_hp = self.hp.hp1;
        let hp = self.hp.update(self.count, x, h1, h2, h3);
        let roof1 = if self.count >= 1 { self.roof1 } else { hp };
        let roof2 = match self.count {
            0 => hp,
            1 => prev_hp,
            _ => self.roof2,
        };
        let (s1, s2, s3) = self.ssc;
        let roof = s1 * hp + s2 * roof1 + s3 * roof2;
        self.roof2 = self.roof1;
        self.roof1 = roof;
        let v = if roof.is_finite() { roof } else { 0.0 };
        self.peak *= self.decay;
        if v.abs() > self.peak {
            self.peak = v.abs();
        }
        self.filter = roof;
        self.value = if self.peak > 0.0 { v / self.peak } else { 0.0 };
        self.count += 1;
        self.value
    }
}

impl Display for EhlersAutomaticGainControl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AGC({}, {}, {})", self.decay, self.hp_length, self.ss_length)
    }
}
