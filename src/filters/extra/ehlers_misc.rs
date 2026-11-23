//! More Ehlers-style filters: recursive median, roofing filter, super passband, ultrasmooth
//! filter and Voss predictive filter.

use std::f64::consts::PI;
use std::fmt::Display;

use super::{check_int_range, run_slice};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::{check_period, check_range};

// =========================================================================
// Recursive median
// =========================================================================

/// Ehlers recursive median filter (RMED).
///
/// An exponential smoother of the 5-bar median: with `t = 2 pi / period`,
/// `alpha = (cos t + sin t - 1) / cos t` clamped to `0..=1` (0 if it is NaN),
/// `rm = alpha * median5 + (1 - alpha) * rm[1]`. The median filter removes single-bar spikes
/// before the smoothing.
///
/// Warm-up: the first output is the input. The 5-slot median buffer starts filled with
/// zeros, so the medians of the first four inputs include zeros (the output starts far below
/// the price and recovers; this follows the reference exactly).
///
/// Ported from mihakralj/pinescript (MIT), indicator `rmed`.
///
/// Streaming: O(1) per update (sorts 5 values); constant memory.
#[derive(Debug, Clone)]
pub struct EhlersRecursiveMedianFilter {
    period: usize,
    alpha: f64,
    buf: [f64; 5],
    head: usize,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersRecursiveMedianFilter`].
pub type RMED = EhlersRecursiveMedianFilter;

impl EhlersRecursiveMedianFilter {
    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let angle = 360.0 / period as f64;
        let rad = angle * PI / 180.0;
        let (c, s) = (rad.cos(), rad.sin());
        let mut alpha = (c + s - 1.0) / c;
        if alpha.is_nan() {
            alpha = 0.0;
        }
        let alpha = alpha.clamp(0.0, 1.0);
        Ok(Self { period, alpha, buf: [0.0; 5], head: 0, value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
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
        self.buf[self.head] = x;
        self.head = (self.head + 1) % 5;
        let mut t = self.buf;
        t.sort_by(|a, b| a.total_cmp(b));
        if self.count == 0 {
            x
        } else {
            self.alpha * t[2] + (1.0 - self.alpha) * self.value
        }
    }

    fn clear(&mut self) {
        self.buf = [0.0; 5];
        self.head = 0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

single_output_filter!(EhlersRecursiveMedianFilter, "RMED");

impl Display for EhlersRecursiveMedianFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RMED({})", self.period)
    }
}

// =========================================================================
// Roofing filter
// =========================================================================

/// Ehlers roofing filter (ROOFING): a two-pole high-pass followed by a super smoother.
///
/// With `a = sqrt(2) pi / hp_length`, `e = exp(-a)`, `c2 = 2 e cos a`, `c3 = -e^2`,
/// `c1 = (1 + c2 - c3) / 4`: `hp = c1 (x - 2 x[1] + x[2]) + c2 hp[1] + c3 hp[2]`. The super
/// smoother uses the same `a, e, c2, c3` for `ss_length` and `c1 = 1 - c2 - c3`:
/// `roof = c1 hp + c2 roof[1] + c3 roof[2]`. It passes cycles between `ss_length` and
/// `hp_length` bars; the output oscillates around zero. A non-finite stage value is replaced
/// by 0.
///
/// Warm-up: missing earlier inputs are taken as the oldest available input, missing earlier
/// high-pass values as 0, and missing earlier roofing values as the previous high-pass value,
/// so the output starts at 0 on the first input.
///
/// Ported from mihakralj/pinescript (MIT), indicator `roofing`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct EhlersRoofingFilter {
    hp_length: usize,
    ss_length: usize,
    hp_c: (f64, f64, f64),
    ss_c: (f64, f64, f64),
    x1: f64,
    x2: f64,
    hp1: f64,
    hp2: f64,
    roof1: f64,
    roof2: f64,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersRoofingFilter`].
pub type ROOFING = EhlersRoofingFilter;

impl EhlersRoofingFilter {
    /// Default high-pass cutoff period.
    pub const DEFAULT_HP_LENGTH: usize = 48;
    /// Default super smoother cutoff period.
    pub const DEFAULT_SS_LENGTH: usize = 10;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `hp_length` or
    /// `ss_length` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(hp_length: usize, ss_length: usize) -> IndicatorResult<Self> {
        check_period("hp_length", hp_length, 1)?;
        check_period("ss_length", ss_length, 1)?;
        let sqrt2_pi = 2f64.sqrt() * PI;
        let pole = |len: usize| {
            let arg = sqrt2_pi / len as f64;
            let e = (-arg).exp();
            (2.0 * e * arg.cos(), -e * e)
        };
        let (hc2, hc3) = pole(hp_length);
        let (sc2, sc3) = pole(ss_length);
        Ok(Self {
            hp_length,
            ss_length,
            hp_c: ((1.0 + hc2 - hc3) / 4.0, hc2, hc3),
            ss_c: (1.0 - sc2 - sc3, sc2, sc3),
            x1: f64::NAN,
            x2: f64::NAN,
            hp1: 0.0,
            hp2: 0.0,
            roof1: 0.0,
            roof2: 0.0,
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
    pub fn compute_slice(data: &[f64], hp_length: usize, ss_length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(hp_length, ss_length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let n = self.count;
        let src1 = if n >= 1 { self.x1 } else { x };
        let src2 = if n >= 2 { self.x2 } else { src1 };
        let hp1 = if n >= 1 { self.hp1 } else { 0.0 };
        let hp2 = if n >= 2 { self.hp2 } else { 0.0 };
        let (c1, c2, c3) = self.hp_c;
        let mut hp = c1 * (x - 2.0 * src1 + src2) + c2 * hp1 + c3 * hp2;
        if !hp.is_finite() {
            hp = 0.0;
        }
        let hp_prev1 = if n >= 1 { self.hp1 } else { hp };
        let r1 = if n >= 1 { self.roof1 } else { hp_prev1 };
        let r2 = if n >= 2 { self.roof2 } else { hp_prev1 };
        let (s1, s2, s3) = self.ss_c;
        let mut roof = s1 * hp + s2 * r1 + s3 * r2;
        if !roof.is_finite() {
            roof = 0.0;
        }
        self.x2 = self.x1;
        self.x1 = x;
        self.hp2 = self.hp1;
        self.hp1 = hp;
        self.roof2 = self.roof1;
        self.roof1 = roof;
        roof
    }

    fn clear(&mut self) {
        self.x1 = f64::NAN;
        self.x2 = f64::NAN;
        self.hp1 = 0.0;
        self.hp2 = 0.0;
        self.roof1 = 0.0;
        self.roof2 = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for EhlersRoofingFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_HP_LENGTH, Self::DEFAULT_SS_LENGTH).expect("default parameters are valid")
    }
}

single_output_filter!(EhlersRoofingFilter, "ROOFING");

impl Display for EhlersRoofingFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ROOFING({}, {})", self.hp_length, self.ss_length)
    }
}

// =========================================================================
// Ultrasmooth filter
// =========================================================================

/// Ultrasmooth filter (USF): Ehlers' low-lag smoother built as input minus a two-pole
/// high-pass.
///
/// With `a = sqrt(2) pi / length`, `e = exp(-a)`, `c2 = 2 e cos a`, `c3 = -e^2` and
/// `c1 = (1 + c2 - c3) / 4`:
/// `usf = (1 - c1) x + (2 c1 - c2) x[1] - (c1 + c3) x[2] + c2 usf[1] + c3 usf[2]`.
///
/// Warm-up: missing earlier inputs are taken as the oldest available input and missing
/// earlier outputs as the matching input, so the first output is the input.
///
/// Ported from mihakralj/pinescript (MIT), indicator `usf`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct UltrasmoothFilter {
    length: usize,
    c1: f64,
    c2: f64,
    c3: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
    value: f64,
    count: usize,
}

/// Short name for [`UltrasmoothFilter`].
pub type USF = UltrasmoothFilter;

impl UltrasmoothFilter {
    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        let arg = 2f64.sqrt() * PI / length as f64;
        let e = (-arg).exp();
        let c2 = 2.0 * e * arg.cos();
        let c3 = -e * e;
        let c1 = (1.0 + c2 - c3) / 4.0;
        Ok(Self { length, c1, c2, c3, x1: f64::NAN, x2: f64::NAN, y1: f64::NAN, y2: f64::NAN, value: f64::NAN, count: 0 })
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
        let n = self.count;
        let src1 = if n >= 1 { self.x1 } else { x };
        let src2 = if n >= 2 { self.x2 } else { src1 };
        let us1 = if n >= 1 && self.y1.is_finite() { self.y1 } else { src1 };
        let us2 = if n >= 2 && self.y2.is_finite() { self.y2 } else { src2 };
        let (c1, c2, c3) = (self.c1, self.c2, self.c3);
        let y = (1.0 - c1) * x + (2.0 * c1 - c2) * src1 - (c1 + c3) * src2 + c2 * us1 + c3 * us2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    fn clear(&mut self) {
        self.x1 = f64::NAN;
        self.x2 = f64::NAN;
        self.y1 = f64::NAN;
        self.y2 = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

single_output_filter!(UltrasmoothFilter, "USF");

impl Display for UltrasmoothFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "USF({})", self.length)
    }
}

// =========================================================================
// Super passband
// =========================================================================

/// Ehlers super passband filter (SPBF) with its RMS envelope.
///
/// The difference of two EMAs with `a1 = 5 / short_period` and `a2 = 5 / long_period`,
/// written as one recursion:
///
/// ```text
/// pb = (a1 - a2) x + (a2 (1 - a1) - a1 (1 - a2)) x[1]
///      + ((1 - a1) + (1 - a2)) pb[1] - (1 - a1) (1 - a2) pb[2]
/// rms = sqrt(sum(pb^2 over rms_period bars) / rms_period)
/// ```
///
/// [`rms_upper`](Self::rms_upper) is `+rms` and [`rms_lower`](Self::rms_lower) is `-rms`.
/// The main output is `pb`.
///
/// Warm-up: on the first input `x[1]` is taken as the input and missing `pb` values as 0;
/// the RMS sum treats bars before the first as 0 but always divides by `rms_period`. All
/// outputs exist from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `spbf`.
///
/// Streaming: O(1) per update (running sum of squares, recomputed exactly every 10,000
/// updates); memory O(rms_period).
#[derive(Debug, Clone)]
pub struct EhlersSuperPassbandFilter {
    short_period: usize,
    long_period: usize,
    rms_period: usize,
    c_src: f64,
    c_src1: f64,
    c_pb1: f64,
    c_pb2: f64,
    x1: f64,
    pb1: f64,
    pb2: f64,
    squares: RingBuffer<f64>,
    running: f64,
    since_reseed: usize,
    rms: f64,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersSuperPassbandFilter`].
pub type SPBF = EhlersSuperPassbandFilter;

impl EhlersSuperPassbandFilter {
    /// Default short EMA period.
    pub const DEFAULT_SHORT_PERIOD: usize = 40;
    /// Default long EMA period.
    pub const DEFAULT_LONG_PERIOD: usize = 60;
    /// Default RMS window.
    pub const DEFAULT_RMS_PERIOD: usize = 50;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(short_period: usize, long_period: usize, rms_period: usize) -> IndicatorResult<Self> {
        check_period("short_period", short_period, 1)?;
        check_period("long_period", long_period, 1)?;
        check_period("rms_period", rms_period, 1)?;
        let a1 = 5.0 / short_period as f64;
        let a2 = 5.0 / long_period as f64;
        Ok(Self {
            short_period,
            long_period,
            rms_period,
            c_src: a1 - a2,
            c_src1: a2 * (1.0 - a1) - a1 * (1.0 - a2),
            c_pb1: (1.0 - a1) + (1.0 - a2),
            c_pb2: (1.0 - a1) * (1.0 - a2),
            x1: f64::NAN,
            pb1: 0.0,
            pb2: 0.0,
            squares: RingBuffer::new(rms_period),
            running: 0.0,
            since_reseed: 0,
            rms: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// The upper RMS envelope `+rms` (NaN before the first input).
    pub fn rms_upper(&self) -> f64 {
        self.rms
    }

    /// The lower RMS envelope `-rms` (NaN before the first input).
    pub fn rms_lower(&self) -> f64 {
        -self.rms
    }

    /// Batch version: runs the streaming filter over `data`. Returns
    /// `(pb, rms_upper, rms_lower)`.
    ///
    /// Each output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        short_period: usize,
        long_period: usize,
        rms_period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(short_period, long_period, rms_period)?;
        let mut pb = Vec::with_capacity(data.len());
        let mut up = Vec::with_capacity(data.len());
        let mut lo = Vec::with_capacity(data.len());
        let fin = |v: f64| if v.is_finite() { v } else { f64::NAN };
        for &x in data {
            if x.is_finite() {
                ind.update_raw(x);
                pb.push(fin(ind.value));
                up.push(fin(ind.rms_upper()));
                lo.push(fin(ind.rms_lower()));
            } else {
                pb.push(f64::NAN);
                up.push(f64::NAN);
                lo.push(f64::NAN);
            }
        }
        Ok((pb, up, lo))
    }
}

impl Default for EhlersSuperPassbandFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_SHORT_PERIOD, Self::DEFAULT_LONG_PERIOD, Self::DEFAULT_RMS_PERIOD)
            .expect("default parameters are valid")
    }
}

impl Indicator for EhlersSuperPassbandFilter {
    fn name(&self) -> &str {
        "SPBF"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.x1 = f64::NAN;
        self.pb1 = 0.0;
        self.pb2 = 0.0;
        self.squares.clear();
        self.running = 0.0;
        self.since_reseed = 0;
        self.rms = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for EhlersSuperPassbandFilter {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let src1 = if self.count > 0 { self.x1 } else { x };
        let pb = self.c_src * x + self.c_src1 * src1 + self.c_pb1 * self.pb1 - self.c_pb2 * self.pb2;
        let sq = if pb.is_finite() { pb * pb } else { 0.0 };
        self.running += sq;
        if let Some(old) = self.squares.push(sq) {
            self.running -= old;
        }
        self.since_reseed += 1;
        if self.since_reseed >= 10_000 {
            self.running = self.squares.sum();
            self.since_reseed = 0;
        }
        self.rms = (self.running.max(0.0) / self.rms_period as f64).sqrt();
        self.x1 = x;
        self.pb2 = self.pb1;
        self.pb1 = if pb.is_finite() { pb } else { 0.0 };
        self.value = pb;
        self.count += 1;
        self.value
    }
}

impl Display for EhlersSuperPassbandFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SPBF({}, {}, {})", self.short_period, self.long_period, self.rms_period)
    }
}

// =========================================================================
// Voss predictive filter
// =========================================================================

/// Ehlers Voss predictive filter (VOSS) with its band-pass input.
///
/// A two-pole band-pass centred on `period` with relative `bandwidth`:
/// `f1 = cos(2 pi / period)`, `g1 = cos(2 pi bandwidth / period)`,
/// `s1 = 1 / g1 - sqrt(1 / g1^2 - 1)`,
/// `filt = (1 - s1) / 2 (x - x[2]) + f1 (1 + s1) filt[1] - s1 filt[2]`. The Voss output, with
/// `order = 3 predict`, is `voss = (3 + order) / 2 * filt - sum_{k=0}^{order-1} (k + 1) /
/// order * voss[order - k]`, a negative-delay estimate that leads the band-pass by about
/// `predict` bars. The main output is `voss`; [`filt`](Self::filt) is the band-pass.
///
/// Warm-up: the band-pass is forced to 0 on the first six inputs; missing earlier values
/// count as 0 (a missing `x[2]` as the input). Both outputs exist from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `voss`.
///
/// Streaming: O(predict) per update; memory O(predict).
#[derive(Debug, Clone)]
pub struct EhlersVossPredictiveFilter {
    period: usize,
    predict: usize,
    bandwidth: f64,
    order: usize,
    f1: f64,
    s1: f64,
    x1: f64,
    x2: f64,
    filt1: f64,
    filt2: f64,
    filt: f64,
    voss_hist: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersVossPredictiveFilter`].
pub type VOSS = EhlersVossPredictiveFilter;

impl EhlersVossPredictiveFilter {
    /// Default cycle period.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default prediction in bars.
    pub const DEFAULT_PREDICT: usize = 3;
    /// Default relative bandwidth.
    pub const DEFAULT_BANDWIDTH: f64 = 0.25;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is outside `2..=5000`, `predict` outside `1..=100`, `bandwidth` not finite or outside
    /// `0.01..=0.99`, or if the band-pass coefficient is not finite.
    pub fn new_checked(period: usize, predict: usize, bandwidth: f64) -> IndicatorResult<Self> {
        check_int_range("period", period, 2, 5000, "must be in 2..=5000")?;
        check_int_range("predict", predict, 1, 100, "must be in 1..=100")?;
        check_range("bandwidth", bandwidth, 0.01, 0.99, "must be finite and in 0.01..=0.99")?;
        let f1 = (2.0 * PI / period as f64).cos();
        let g1 = (bandwidth * 2.0 * PI / period as f64).cos();
        let inv_g1 = if g1 != 0.0 { 1.0 / g1 } else { f64::NAN };
        let s1 = inv_g1 - (inv_g1 * inv_g1 - 1.0).sqrt();
        if !s1.is_finite() {
            return Err(IndicatorError::InvalidParameter {
                name: "bandwidth",
                value: bandwidth,
                reason: "gives a non-finite band-pass coefficient for this period",
            });
        }
        let order = 3 * predict;
        Ok(Self {
            period,
            predict,
            bandwidth,
            order,
            f1,
            s1,
            x1: f64::NAN,
            x2: f64::NAN,
            filt1: 0.0,
            filt2: 0.0,
            filt: f64::NAN,
            voss_hist: RingBuffer::new(order),
            value: f64::NAN,
            count: 0,
        })
    }

    /// The band-pass filter (NaN before the first input).
    pub fn filt(&self) -> f64 {
        self.filt
    }

    /// Batch version: runs the streaming filter over `data`. Returns `(voss, filt)`.
    ///
    /// Each output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        period: usize,
        predict: usize,
        bandwidth: f64,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period, predict, bandwidth)?;
        let mut voss = Vec::with_capacity(data.len());
        let mut filt = Vec::with_capacity(data.len());
        let fin = |v: f64| if v.is_finite() { v } else { f64::NAN };
        for &x in data {
            if x.is_finite() {
                ind.update_raw(x);
                voss.push(fin(ind.value));
                filt.push(fin(ind.filt));
            } else {
                voss.push(f64::NAN);
                filt.push(f64::NAN);
            }
        }
        Ok((voss, filt))
    }
}

impl Default for EhlersVossPredictiveFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_PREDICT, Self::DEFAULT_BANDWIDTH)
            .expect("default parameters are valid")
    }
}

impl Indicator for EhlersVossPredictiveFilter {
    fn name(&self) -> &str {
        "VOSS"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.x1 = f64::NAN;
        self.x2 = f64::NAN;
        self.filt1 = 0.0;
        self.filt2 = 0.0;
        self.filt = f64::NAN;
        self.voss_hist.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for EhlersVossPredictiveFilter {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let src2 = if self.count >= 2 { self.x2 } else { x };
        let s1 = self.s1;
        let mut filt = 0.5 * (1.0 - s1) * (x - src2) + self.f1 * (1.0 + s1) * self.filt1 - s1 * self.filt2;
        if self.count <= 5 {
            filt = 0.0;
        }
        let order = self.order;
        let mut sum_c = 0.0;
        for k in 0..order {
            // voss[order - k]: the output `order - k` inputs back (0 if missing or not finite).
            let past = self.voss_hist.get_back(order - k - 1).filter(|v| v.is_finite()).unwrap_or(0.0);
            sum_c += ((k + 1) as f64 / order as f64) * past;
        }
        let voss = ((3 + order) as f64 / 2.0) * filt - sum_c;
        self.voss_hist.push(voss);
        self.x2 = self.x1;
        self.x1 = x;
        self.filt2 = self.filt1;
        self.filt1 = if filt.is_finite() { filt } else { 0.0 };
        self.filt = filt;
        self.value = voss;
        self.count += 1;
        self.value
    }
}

impl Display for EhlersVossPredictiveFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VOSS({}, {}, {})", self.period, self.predict, self.bandwidth)
    }
}
