//! Ehlers-style cycle oscillators: cyber cycle, detrended synthetic price (EMA and super
//! smoother forms), sine wave, normalized even better sinewave, and a zero-centred centre of
//! gravity.

use std::f64::consts::PI;
use std::fmt::Display;

use super::{back0, check_int_range, nz, run_outputs, run_slice};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Super smoother coefficients `(c1, c2, c3)` for `length` bars:
/// `a = exp(-sqrt(2) pi / length)`, `c2 = 2 a cos(sqrt(2) pi / length)`, `c3 = -a^2`,
/// `c1 = 1 - c2 - c3`.
fn super_smoother(length: f64) -> (f64, f64, f64) {
    let arg = 2f64.sqrt() * PI / length;
    let e = (-arg).exp();
    let c2 = 2.0 * e * arg.cos();
    let c3 = -e * e;
    (1.0 - c2 - c3, c2, c3)
}

/// Fast and slow lengths of the detrended synthetic prices: `max(2, round(period / 4))` and
/// `max(3, round(period / 2))`.
fn dsp_lengths(period: usize) -> (f64, f64) {
    let p = period as f64;
    ((p / 4.0).round().max(2.0), (p / 2.0).round().max(3.0))
}

// =========================================================================
// Cyber cycle
// =========================================================================

/// Ehlers cyber cycle (CCYC): a two-pole high-pass filter over a four-tap smoothed price.
///
/// `smooth = (x + 2 x[1] + 2 x[2] + x[3]) / 6`; from the 7th input on,
/// `cycle = (1 - alpha/2)^2 (smooth - 2 smooth[1] + smooth[2]) + 2 (1 - alpha) cycle[1]`
/// `- (1 - alpha)^2 cycle[2]`. Outputs: `value()` / [`Self::cycle`] and [`Self::trigger`]
/// (the cycle one bar earlier, 0 on the first input).
///
/// Warm-up: for the first 6 inputs the cycle is `(x - 2 x[1] + x[2]) / 4`, with missing
/// earlier prices taken as the current price (so the first output is 0).
///
/// Ported from mihakralj/pinescript (MIT), indicator `ccyc`. The reference uses
/// `(high + low) / 2` as its default source.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct EhlersCyberCycle {
    alpha: f64,
    c_hp: f64,
    c_fb1: f64,
    c_fb2: f64,
    src: RingBuffer<f64>,
    smooth: RingBuffer<f64>,
    cycle1: f64,
    cycle2: f64,
    trigger: f64,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersCyberCycle`].
pub type CCYC = EhlersCyberCycle;

impl EhlersCyberCycle {
    /// Default damping (high-pass cutoff).
    pub const DEFAULT_ALPHA: f64 = 0.07;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `alpha`
    /// is not finite or outside 0.01..=0.99.
    pub fn new_checked(alpha: f64) -> IndicatorResult<Self> {
        check_range("alpha", alpha, 0.01, 0.99, "must be within 0.01..=0.99")?;
        Ok(Self {
            alpha,
            c_hp: (1.0 - 0.5 * alpha).powi(2),
            c_fb1: 2.0 * (1.0 - alpha),
            c_fb2: -(1.0 - alpha).powi(2),
            src: RingBuffer::new(4),
            smooth: RingBuffer::new(3),
            cycle1: f64::NAN,
            cycle2: f64::NAN,
            trigger: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Cycle value (same as `value()`).
    pub fn cycle(&self) -> f64 {
        self.value
    }

    /// Trigger line: the cycle one bar earlier.
    pub fn trigger(&self) -> f64 {
        self.trigger
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(cycle, trigger)`, one value per input each. A non-finite input gives NaN
    /// at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], alpha: f64) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let [c, t] = run_outputs(Self::new_checked(alpha)?, data, |x| [x.value, x.trigger]);
        Ok((c, t))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.src.push(x);
        let p = |k: usize| self.src.get_back(k).unwrap_or(x);
        let (p1, p2, p3) = (p(1), p(2), p(3));
        let smooth = (x + 2.0 * p1 + 2.0 * p2 + p3) / 6.0;
        self.smooth.push(smooth);
        let cycle = if self.count < 6 {
            (x - 2.0 * p1 + p2) / 4.0
        } else {
            let s = |k: usize| {
                let v = self.smooth.get_back(k).unwrap_or(smooth);
                if v.is_finite() { v } else { smooth }
            };
            self.c_hp * (smooth - 2.0 * s(1) + s(2)) + self.c_fb1 * nz(self.cycle1) + self.c_fb2 * nz(self.cycle2)
        };
        self.trigger = if self.count >= 1 { nz(self.cycle1) } else { 0.0 };
        self.cycle2 = self.cycle1;
        self.cycle1 = cycle;
        cycle
    }

    fn clear(&mut self) {
        *self = Self::new_checked(self.alpha).expect("validated");
    }
}

impl Default for EhlersCyberCycle {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_ALPHA).expect("valid defaults")
    }
}

value_cycle_indicator!(EhlersCyberCycle, "CCYC");

impl Display for EhlersCyberCycle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CCYC({})", self.alpha)
    }
}

// =========================================================================
// Detrended synthetic price (EMA form)
// =========================================================================

/// Detrended synthetic price (DSP): a quarter-cycle EMA minus a half-cycle EMA.
///
/// The fast length is `max(2, round(period / 4))`, the slow one `max(3, round(period / 2))`,
/// each with `alpha = 2 / (length + 1)`. Both EMAs start at 0 and are divided by
/// `1 - (1 - alpha)^n` (bias-corrected warm-up) until both `(1 - alpha)^n` have fallen to
/// `1e-10`; the output is `fast - slow`.
///
/// Warm-up: none; the first output is 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `dsp`. The reference uses
/// `(high + low + close) / 3` as its default source.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct DetrendedSyntheticPrice {
    period: usize,
    alpha_fast: f64,
    alpha_slow: f64,
    fast_raw: f64,
    slow_raw: f64,
    e_fast: f64,
    e_slow: f64,
    warmup: bool,
    value: f64,
    count: usize,
}

/// Short name for [`DetrendedSyntheticPrice`].
pub type DSP = DetrendedSyntheticPrice;

impl DetrendedSyntheticPrice {
    /// Default dominant cycle period.
    pub const DEFAULT_PERIOD: usize = 40;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is outside 4..=200.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_int_range("period", period, 4, 200, "must be within 4..=200")?;
        let (fast, slow) = dsp_lengths(period);
        Ok(Self {
            period,
            alpha_fast: 2.0 / (fast + 1.0),
            alpha_slow: 2.0 / (slow + 1.0),
            fast_raw: 0.0,
            slow_raw: 0.0,
            e_fast: 1.0,
            e_slow: 1.0,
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
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.fast_raw += self.alpha_fast * (x - self.fast_raw);
        self.slow_raw += self.alpha_slow * (x - self.slow_raw);
        let mut fast = self.fast_raw;
        let mut slow = self.slow_raw;
        if self.warmup {
            self.e_fast *= 1.0 - self.alpha_fast;
            self.e_slow *= 1.0 - self.alpha_slow;
            let df = 1.0 - self.e_fast;
            let ds = 1.0 - self.e_slow;
            let cf = if df != 0.0 { 1.0 / df } else { 1.0 };
            let cs = if ds != 0.0 { 1.0 / ds } else { 1.0 };
            fast = cf * self.fast_raw;
            slow = cs * self.slow_raw;
            self.warmup = self.e_fast > 1e-10 || self.e_slow > 1e-10;
        }
        let v = fast - slow;
        if v.is_finite() { v } else { f64::NAN }
    }

    fn clear(&mut self) {
        *self = Self::new_checked(self.period).expect("validated");
    }
}

impl Default for DetrendedSyntheticPrice {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("valid defaults")
    }
}

value_cycle_indicator!(DetrendedSyntheticPrice, "DSP");

impl Display for DetrendedSyntheticPrice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DSP({})", self.period)
    }
}

// =========================================================================
// Detrended synthetic price (super smoother form)
// =========================================================================

/// Super-smoother detrended synthetic price (SSFDSP): a quarter-cycle super smoother minus a
/// half-cycle super smoother.
///
/// The input is `(x + x[1]) / 2`; the fast length is `max(2, round(period / 4))`, the slow
/// one `max(3, round(period / 2))`, and each filter is
/// `ssf = c1 input + c2 ssf[1] + c3 ssf[2]` (coefficients as in Ehlers' super smoother).
/// The output is `fast - slow`.
///
/// Warm-up: none; on the first input `x[1]` is the input itself and both filters start with
/// their history equal to the input, so the first output is 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ssfdsp`. The reference uses
/// `(high + low + close) / 3` as its default source.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct SuperSmootherDetrendedSyntheticPrice {
    period: usize,
    fast_c: (f64, f64, f64),
    slow_c: (f64, f64, f64),
    prev: f64,
    fast1: f64,
    fast2: f64,
    slow1: f64,
    slow2: f64,
    value: f64,
    count: usize,
}

/// Short name for [`SuperSmootherDetrendedSyntheticPrice`].
pub type SSFDSP = SuperSmootherDetrendedSyntheticPrice;

impl SuperSmootherDetrendedSyntheticPrice {
    /// Default dominant cycle period.
    pub const DEFAULT_PERIOD: usize = 40;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is outside 4..=200.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_int_range("period", period, 4, 200, "must be within 4..=200")?;
        let (fast, slow) = dsp_lengths(period);
        Ok(Self {
            period,
            fast_c: super_smoother(fast),
            slow_c: super_smoother(slow),
            prev: f64::NAN,
            fast1: 0.0,
            fast2: 0.0,
            slow1: 0.0,
            slow2: 0.0,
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
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let prev = if self.count > 0 { self.prev } else { x };
        self.prev = x;
        let input = (x + prev) * 0.5;
        if self.count == 0 {
            self.fast1 = input;
            self.fast2 = input;
            self.slow1 = input;
            self.slow2 = input;
        }
        let (c1, c2, c3) = self.fast_c;
        let fast = c1 * input + c2 * self.fast1 + c3 * self.fast2;
        self.fast2 = self.fast1;
        self.fast1 = fast;
        let (c1, c2, c3) = self.slow_c;
        let slow = c1 * input + c2 * self.slow1 + c3 * self.slow2;
        self.slow2 = self.slow1;
        self.slow1 = slow;
        let v = fast - slow;
        if v.is_finite() { v } else { f64::NAN }
    }

    fn clear(&mut self) {
        *self = Self::new_checked(self.period).expect("validated");
    }
}

impl Default for SuperSmootherDetrendedSyntheticPrice {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("valid defaults")
    }
}

value_cycle_indicator!(SuperSmootherDetrendedSyntheticPrice, "SSFDSP");

impl Display for SuperSmootherDetrendedSyntheticPrice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SSFDSP({})", self.period)
    }
}

// =========================================================================
// Sine wave
// =========================================================================

/// Ehlers sine wave (SINE): a high-pass, super-smoothed price normalised against its Hilbert
/// quadrature, bounded to -1..=1.
///
/// `hp = 0.5 (1 + a) (x - x[1]) + a hp[1]` with `a = (1 - sin w) / cos w`,
/// `w = 2 pi / hp_length` (`a = 0` when `|cos w| <= 1e-12`);
/// `filt = c1 (hp + hp[1]) / 2 + c2 filt[1] + c3 filt[2]` (super smoother of `ssf_length`);
/// `q = 0.0962 filt[3] + 0.5769 filt[1] - 0.5769 filt[5] - 0.0962 filt[7]`; the output is
/// `filt / sqrt(filt^2 + q^2)` (0 when both are 0), clamped to -1..=1.
///
/// Warm-up: none; every value before the first input (price, `hp`, `filt`) is 0, so the
/// first high-pass step sees a jump from 0 to the price.
///
/// Ported from mihakralj/pinescript (MIT), indicator `sine`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct EhlersSineWave {
    hp_length: usize,
    ssf_length: usize,
    a_hp: f64,
    ssf: (f64, f64, f64),
    prev_x: f64,
    hp1: f64,
    filt: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersSineWave`].
pub type SINE = EhlersSineWave;

impl EhlersSineWave {
    /// Default high-pass (detrending) length.
    pub const DEFAULT_HP_LENGTH: usize = 40;
    /// Default super smoother length.
    pub const DEFAULT_SSF_LENGTH: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `hp_length` or
    /// `ssf_length` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(hp_length: usize, ssf_length: usize) -> IndicatorResult<Self> {
        check_period("hp_length", hp_length, 1)?;
        check_period("ssf_length", ssf_length, 1)?;
        let w = (2.0 * PI) / hp_length as f64;
        let cos_w = w.cos();
        let a_hp = if cos_w.abs() > 1e-12 { (1.0 - w.sin()) / cos_w } else { 0.0 };
        Ok(Self {
            hp_length,
            ssf_length,
            a_hp,
            ssf: super_smoother(ssf_length as f64),
            prev_x: 0.0,
            hp1: 0.0,
            filt: RingBuffer::new(8),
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
    pub fn compute_slice(data: &[f64], hp_length: usize, ssf_length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(hp_length, ssf_length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let hp1 = nz(self.hp1);
        let hp = 0.5 * (1.0 + self.a_hp) * (x - self.prev_x) + self.a_hp * hp1;
        let (c1, c2, c3) = self.ssf;
        let filt = (c1 * (hp + hp1)) / 2.0 + c2 * back0(&self.filt, 0) + c3 * back0(&self.filt, 1);
        self.filt.push(filt);
        self.prev_x = x;
        self.hp1 = hp;
        let q = 0.0962 * back0(&self.filt, 3) + 0.5769 * back0(&self.filt, 1)
            - 0.5769 * back0(&self.filt, 5)
            - 0.0962 * back0(&self.filt, 7);
        let pwr = filt * filt + q * q;
        let sw = if pwr == 0.0 { 0.0 } else { filt / pwr.sqrt() };
        if sw.is_finite() { sw.clamp(-1.0, 1.0) } else { f64::NAN }
    }

    fn clear(&mut self) {
        *self = Self::new_checked(self.hp_length, self.ssf_length).expect("validated");
    }
}

impl Default for EhlersSineWave {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_HP_LENGTH, Self::DEFAULT_SSF_LENGTH).expect("valid defaults")
    }
}

value_cycle_indicator!(EhlersSineWave, "SINE");

impl Display for EhlersSineWave {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SINE({}, {})", self.hp_length, self.ssf_length)
    }
}

// =========================================================================
// Even better sinewave (normalized)
// =========================================================================

/// Ehlers even better sinewave, normalized form (EBSW_NORM).
///
/// `hp = 0.5 (1 + a) (x - x[1]) + a hp[1]` with `a = (1 - sin w) / cos w`,
/// `w = 2 pi / hp_length` (0 when `cos w` is 0 or `a` is not finite);
/// `filt = c1 ((hp + hp[1]) / 2) + c2 filt[1] + c3 filt[2]` (super smoother of `ssf_length`).
/// The output is the 3-bar mean of `filt` divided by the square root of the 3-bar mean of
/// `filt^2` (0 when that power is 0), clamped to -1..=1.
///
/// This differs from [`EvenBetterSinewave`](crate::cycles::EvenBetterSinewave), which has no
/// super smoother and no power normalisation.
///
/// Warm-up: none; values before the first input are 0 (the first high-pass step sees a jump
/// from 0 to the price).
///
/// Ported from mihakralj/pinescript (MIT), indicator `ebsw`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct EhlersEvenBetterSinewave {
    hp_length: usize,
    ssf_length: usize,
    a_hp: f64,
    ssf: (f64, f64, f64),
    prev_x: f64,
    hp1: f64,
    filt1: f64,
    filt2: f64,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersEvenBetterSinewave`].
#[allow(non_camel_case_types)]
pub type EBSW_NORM = EhlersEvenBetterSinewave;

impl EhlersEvenBetterSinewave {
    /// Default high-pass length.
    pub const DEFAULT_HP_LENGTH: usize = 40;
    /// Default super smoother length.
    pub const DEFAULT_SSF_LENGTH: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `hp_length` or
    /// `ssf_length` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(hp_length: usize, ssf_length: usize) -> IndicatorResult<Self> {
        check_period("hp_length", hp_length, 1)?;
        check_period("ssf_length", ssf_length, 1)?;
        let pi = 2.0 * 1f64.asin();
        let w = (2.0 * pi) / hp_length as f64;
        let cos_w = w.cos();
        let mut a_hp = if cos_w == 0.0 { 0.0 } else { (1.0 - w.sin()) / cos_w };
        if !a_hp.is_finite() {
            a_hp = 0.0;
        }
        let arg = (2f64.sqrt() * pi) / ssf_length as f64;
        let e = (-arg).exp();
        let c2 = 2.0 * e * arg.cos();
        let c3 = -e * e;
        Ok(Self {
            hp_length,
            ssf_length,
            a_hp,
            ssf: (1.0 - c2 - c3, c2, c3),
            prev_x: 0.0,
            hp1: 0.0,
            filt1: 0.0,
            filt2: 0.0,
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
    pub fn compute_slice(data: &[f64], hp_length: usize, ssf_length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(hp_length, ssf_length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let hp = 0.5 * (1.0 + self.a_hp) * (x - self.prev_x) + self.a_hp * self.hp1;
        let (c1, c2, c3) = self.ssf;
        let filt = c1 * ((hp + self.hp1) / 2.0) + c2 * self.filt1 + c3 * self.filt2;
        let wave = (filt + self.filt1 + self.filt2) / 3.0;
        let pwr = (filt * filt + self.filt1 * self.filt1 + self.filt2 * self.filt2) / 3.0;
        let sw = if pwr == 0.0 || !pwr.is_finite() { 0.0 } else { wave / pwr.sqrt() };
        self.filt2 = self.filt1;
        self.filt1 = filt;
        self.hp1 = hp;
        self.prev_x = x;
        if sw.is_finite() { sw.clamp(-1.0, 1.0) } else { 0.0 }
    }

    fn clear(&mut self) {
        *self = Self::new_checked(self.hp_length, self.ssf_length).expect("validated");
    }
}

impl Default for EhlersEvenBetterSinewave {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_HP_LENGTH, Self::DEFAULT_SSF_LENGTH).expect("valid defaults")
    }
}

value_cycle_indicator!(EhlersEvenBetterSinewave, "EBSW_NORM");

impl Display for EhlersEvenBetterSinewave {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EBSW_NORM({}, {})", self.hp_length, self.ssf_length)
    }
}

// =========================================================================
// Centre of gravity (zero-centred)
// =========================================================================

/// Ehlers centre of gravity, zero-centred form (CG_CENTERED).
///
/// With `x[k]` the price `k` bars back, `num = sum (k + 1) x[k]` and `den = sum x[k]` over
/// `k = 0..length`; the output is `num / den - (length + 1) / 2` (0 when `den` is 0). It
/// swings around zero; a rising value means the weight of the window moved to older prices.
///
/// This differs from [`CenterOfGravity`](crate::cycles::CenterOfGravity), which outputs
/// `-num / den` (no centring) over the bars seen so far.
///
/// Warm-up: none; prices before the first input are taken as 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `cg`.
///
/// Streaming: O(length) per update (scans the window); memory O(length).
#[derive(Debug, Clone)]
pub struct CenteredCenterOfGravity {
    length: usize,
    buf: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`CenteredCenterOfGravity`].
#[allow(non_camel_case_types)]
pub type CG_CENTERED = CenteredCenterOfGravity;

impl CenteredCenterOfGravity {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, buf: RingBuffer::new(length), value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming indicator over `data`.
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
        self.buf.push(x);
        let centre = (self.length as f64 + 1.0) / 2.0;
        let (mut num, mut den) = (0.0, 0.0);
        for k in 0..self.length {
            let p = self.buf.get_back(k).unwrap_or(0.0);
            num += (k + 1) as f64 * p;
            den += p;
        }
        let result = if den != 0.0 { num / den } else { centre };
        let v = result - centre;
        if v.is_finite() { v } else { f64::NAN }
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for CenteredCenterOfGravity {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("valid defaults")
    }
}

value_cycle_indicator!(CenteredCenterOfGravity, "CG_CENTERED");

impl Display for CenteredCenterOfGravity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CG_CENTERED({})", self.length)
    }
}
