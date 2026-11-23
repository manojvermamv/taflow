//! Ehlers correlation-based phasors: the correlation cycle and phasor analysis. Both
//! correlate the recent window against a cosine and a negative sine of a fixed cycle length.

use std::f64::consts::PI;
use std::fmt::Display;

use super::run_outputs;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Reference waves of one cycle of `period` bars: `cos(2 pi c / period)` and
/// `-sin(2 pi c / period)` for `c = 0..period` (c = bars back), with their sums and sums of
/// squares `(sum cos, sum cos^2, sum sin, sum sin^2)`.
type Waves = (Vec<f64>, Vec<f64>, (f64, f64, f64, f64));

fn reference_waves(period: usize) -> Waves {
    let mut cos_w = Vec::with_capacity(period);
    let mut sin_w = Vec::with_capacity(period);
    let (mut sc, mut scc, mut ss, mut sss) = (0.0, 0.0, 0.0, 0.0);
    for c in 0..period {
        let a = (2.0 * PI * c as f64) / period as f64;
        let cv = a.cos();
        let sv = -a.sin();
        cos_w.push(cv);
        sin_w.push(sv);
        sc += cv;
        scc += cv * cv;
        ss += sv;
        sss += sv * sv;
    }
    (cos_w, sin_w, (sc, scc, ss, sss))
}

/// Batch outputs of [`EhlersCorrelationCycle`]: `(real, imag, angle, state)`.
pub type CcorOutputs = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

// =========================================================================
// Correlation cycle
// =========================================================================

/// Ehlers correlation cycle (CCOR): Pearson correlations of the last `period` prices with a
/// cosine (Real) and a negative sine (Imag) of one `period`-bar cycle.
///
/// Outputs: `value()` / [`Self::real`] and [`Self::imag`] are the correlations times 100
/// (-100..=100; 0 when a variance is 0). [`Self::angle`] is the phasor angle in degrees,
/// `90 + atan(real / imag)` (minus 180 when `imag > 0`; 0 when `imag` is 0), held from
/// moving backwards (it never falls below the previous angle, which starts at 0).
/// [`Self::state`] is `1.0` (trend up) when the angle changed by less than `threshold`
/// degrees and is `>= 0`, `-1.0` (trend down) when it changed by less than `threshold` and is
/// `< 0`, and `0.0` (cycling) otherwise.
///
/// Warm-up: none; before `period` inputs exist the missing prices are taken as the current
/// price.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ccor`.
///
/// Streaming: O(period) per update (scans the window); memory O(period).
#[derive(Debug, Clone)]
pub struct EhlersCorrelationCycle {
    period: usize,
    threshold: f64,
    cos_w: Vec<f64>,
    sin_w: Vec<f64>,
    sy_r: f64,
    sy_i: f64,
    spread_r: f64,
    spread_i: f64,
    buf: RingBuffer<f64>,
    prev_angle: f64,
    imag: f64,
    angle: f64,
    state: f64,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersCorrelationCycle`].
pub type CCOR = EhlersCorrelationCycle;

impl EhlersCorrelationCycle {
    /// Default cycle length.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default trend threshold in degrees.
    pub const DEFAULT_THRESHOLD: f64 = 9.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `period` is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `threshold` is not finite or below 0.1.
    pub fn new_checked(period: usize, threshold: f64) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        if !(threshold.is_finite() && threshold >= 0.1) {
            return Err(IndicatorError::InvalidParameter {
                name: "threshold",
                value: threshold,
                reason: "must be finite and >= 0.1",
            });
        }
        let (cos_w, sin_w, (sy_r, syy_r, sy_i, syy_i)) = reference_waves(period);
        let n = period as f64;
        Ok(Self {
            period,
            threshold,
            cos_w,
            sin_w,
            sy_r,
            sy_i,
            spread_r: n * syy_r - sy_r * sy_r,
            spread_i: n * syy_i - sy_i * sy_i,
            buf: RingBuffer::new(period),
            prev_angle: 0.0,
            imag: f64::NAN,
            angle: f64::NAN,
            state: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Real part times 100 (same as `value()`).
    pub fn real(&self) -> f64 {
        self.value
    }

    /// Imaginary part times 100.
    pub fn imag(&self) -> f64 {
        self.imag
    }

    /// Phasor angle in degrees (never decreasing).
    pub fn angle(&self) -> f64 {
        self.angle
    }

    /// Market state: `1.0`, `-1.0` (trending) or `0.0` (cycling).
    pub fn state(&self) -> f64 {
        self.state
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(real, imag, angle, state)`, one value per input each. A non-finite input
    /// gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        period: usize,
        threshold: f64,
    ) -> IndicatorResult<CcorOutputs> {
        let [r, i, a, s] =
            run_outputs(Self::new_checked(period, threshold)?, data, |x| [x.value, x.imag, x.angle, x.state]);
        Ok((r, i, a, s))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.buf.push(x);
        let n = self.period as f64;
        let (mut sx, mut sxx, mut sxy_r, mut sxy_i) = (0.0, 0.0, 0.0, 0.0);
        for c in 0..self.period {
            let v = self.buf.get_back(c).unwrap_or(x);
            sx += v;
            sxx += v * v;
            sxy_r += v * self.cos_w[c];
            sxy_i += v * self.sin_w[c];
        }
        let spread_x = n * sxx - sx * sx;
        let denom_r = spread_x * self.spread_r;
        let real = if denom_r.is_finite() && denom_r > 0.0 { (n * sxy_r - sx * self.sy_r) / denom_r.sqrt() } else { 0.0 };
        let denom_i = spread_x * self.spread_i;
        let imag = if denom_i.is_finite() && denom_i > 0.0 { (n * sxy_i - sx * self.sy_i) / denom_i.sqrt() } else { 0.0 };

        let mut angle = 0.0;
        if imag != 0.0 {
            angle = 90.0 + ((real / imag).atan() * 180.0) / PI;
        }
        if imag > 0.0 {
            angle -= 180.0;
        }
        let saved = self.prev_angle;
        if angle < saved {
            angle = saved;
        }
        self.prev_angle = angle;
        let change = (angle - saved).abs();
        let mut state = 0.0;
        if change < self.threshold && angle <= 0.0 {
            state = -1.0;
        }
        if change < self.threshold && angle >= 0.0 {
            state = 1.0;
        }
        self.imag = imag * 100.0;
        self.angle = angle;
        self.state = state;
        real * 100.0
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.prev_angle = 0.0;
        self.imag = f64::NAN;
        self.angle = f64::NAN;
        self.state = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for EhlersCorrelationCycle {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_THRESHOLD).expect("valid defaults")
    }
}

value_cycle_indicator!(EhlersCorrelationCycle, "CCOR");

impl Display for EhlersCorrelationCycle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CCOR({}, {})", self.period, self.threshold)
    }
}

// =========================================================================
// Phasor analysis
// =========================================================================

/// Ehlers phasor analysis (PHASOR): the angle of the (cosine, negative sine) correlation
/// phasor of the last `period` prices, a derived cycle period and a trend state.
///
/// With `real` and `imag` the Pearson correlations as in [`EhlersCorrelationCycle`] (0 when a
/// variance is 0), the raw angle is `90 - atan(imag / real)` degrees (minus 180 when
/// `real < 0`; `0` or `180` by the sign of `imag` when `real` is 0). It is unwrapped against
/// the previous raw angle (steps over 180 degrees are folded by 360), and a backward step is
/// held at the previous output when (`angle > -135` and previous `< 135`) or (both `< -90`).
///
/// Outputs: `value()` / [`Self::angle`] is that angle in degrees. [`Self::derived_period`] is
/// `360 / angle step` clamped to 1..=60 (the previous period's step is used when the angle
/// stalls or runs backward; 60 at the start). [`Self::trend_state`] is `1.0` when the step
/// is at most 6 degrees and the angle is at or beyond +-90, `-1.0` when the step is at most 6
/// and the angle is inside (-90, 90), and `0.0` otherwise.
///
/// Warm-up: none; prices before the first input are taken as 0.
///
/// Ported from mihakralj/pinescript (MIT), indicator `phasor`. The reference shows the
/// derived period and trend state only when display switches are on; here they are always
/// computed.
///
/// Streaming: O(period) per update (scans the window); memory O(period).
#[derive(Debug, Clone)]
pub struct EhlersPhasorAnalysis {
    period: usize,
    cos_w: Vec<f64>,
    sin_w: Vec<f64>,
    sy_cos: f64,
    syy_cos: f64,
    sy_sin: f64,
    syy_sin: f64,
    buf: RingBuffer<f64>,
    prev_unwrapped: f64,
    derived: f64,
    trend: f64,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersPhasorAnalysis`].
pub type PHASOR = EhlersPhasorAnalysis;

impl EhlersPhasorAnalysis {
    /// Default cycle length.
    pub const DEFAULT_PERIOD: usize = 28;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let (cos_w, sin_w, (sy_cos, syy_cos, sy_sin, syy_sin)) = reference_waves(period);
        Ok(Self {
            period,
            cos_w,
            sin_w,
            sy_cos,
            syy_cos,
            sy_sin,
            syy_sin,
            buf: RingBuffer::new(period),
            prev_unwrapped: f64::NAN,
            derived: f64::NAN,
            trend: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Phasor angle in degrees (same as `value()`).
    pub fn angle(&self) -> f64 {
        self.value
    }

    /// Derived cycle period in bars (1..=60).
    pub fn derived_period(&self) -> f64 {
        self.derived
    }

    /// Trend state: `1.0`, `-1.0` or `0.0`.
    pub fn trend_state(&self) -> f64 {
        self.trend
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(angle, derived_period, trend_state)`, one value per input each. A
    /// non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let [a, d, t] = run_outputs(Self::new_checked(period)?, data, |x| [x.value, x.derived, x.trend]);
        Ok((a, d, t))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.buf.push(x);
        let p = self.period as f64;
        let (mut sx, mut sxx, mut sxy_cos, mut sxy_sin) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..self.period {
            let v = self.buf.get_back(i).unwrap_or(0.0);
            sx += v;
            sxx += v * v;
            sxy_cos += v * self.cos_w[i];
            sxy_sin += v * self.sin_w[i];
        }
        let mut real = 0.0;
        let den_cos = (p * sxx - sx * sx) * (p * self.syy_cos - self.sy_cos * self.sy_cos);
        if den_cos > 0.0 {
            real = (p * sxy_cos - sx * self.sy_cos) / den_cos.sqrt();
        }
        let mut imag = 0.0;
        let den_sin = (p * sxx - sx * sx) * (p * self.syy_sin - self.sy_sin * self.sy_sin);
        if den_sin > 0.0 {
            imag = (p * sxy_sin - sx * self.sy_sin) / den_sin.sqrt();
        }

        let mut raw = 0.0;
        if real != 0.0 {
            raw = 90.0 - ((imag / real).atan() * 180.0) / PI;
            if real < 0.0 {
                raw -= 180.0;
            }
        } else if imag != 0.0 {
            raw = if imag > 0.0 { 0.0 } else { 180.0 };
        }
        if self.prev_unwrapped.is_finite() {
            let diff = raw - self.prev_unwrapped;
            if diff > 180.0 {
                raw -= 360.0;
            } else if diff < -180.0 {
                raw += 360.0;
            }
        }
        let unwrapped = raw;

        let prev_final = self.value;
        let final_phase = if !prev_final.is_finite() {
            unwrapped
        } else if unwrapped < prev_final
            && ((unwrapped > -135.0 && prev_final < 135.0) || (unwrapped < -90.0 && prev_final < -90.0))
        {
            prev_final
        } else {
            unwrapped
        };

        let prev_derived = self.derived;
        let reference = if prev_final.is_finite() { prev_final } else { final_phase };
        let mut change = final_phase - reference;
        if change == 0.0 && prev_derived.is_finite() {
            change = if prev_derived != 0.0 { 360.0 / prev_derived } else { 0.0 };
        }
        if change <= 0.0 && prev_derived.is_finite() {
            change = if prev_derived != 0.0 { 360.0 / prev_derived } else { 0.0 };
        }
        let derived = if change != 0.0 {
            360.0 / change
        } else if prev_derived.is_finite() {
            prev_derived
        } else {
            60.0
        };
        let derived = 1f64.max(derived.min(60.0));

        let change_state = final_phase - reference;
        let mut trend = 0.0;
        if change_state <= 6.0 {
            if final_phase >= 90.0 || final_phase <= -90.0 {
                trend = 1.0;
            } else if final_phase > -90.0 && final_phase < 90.0 {
                trend = -1.0;
            }
        }

        self.prev_unwrapped = unwrapped;
        self.derived = derived;
        self.trend = trend;
        final_phase
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.prev_unwrapped = f64::NAN;
        self.derived = f64::NAN;
        self.trend = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for EhlersPhasorAnalysis {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("valid defaults")
    }
}

value_cycle_indicator!(EhlersPhasorAnalysis, "PHASOR");

impl Display for EhlersPhasorAnalysis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PHASOR({})", self.period)
    }
}
