use std::fmt::Display;

use super::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Jurik Moving Average (JMA), in the open variant published with mihakralj/pinescript.
///
/// An adaptive average. Each bar measures a volatility `volty` (the larger distance from
/// price to an upper and a lower adaptive band, 0 when both are equal). A 10-bar sum of
/// `volty` (scaled by `1 / (10 + 10 * clamp(period - 10, 0, 100) / 100)`) is smoothed with
/// `alpha = 2 / (max(4 period, 65) + 1)`, and the relative volatility
/// `rvolty = clamp(volty / avg, 1, len1^(1/pow1))` sets the smoothing power. The price then
/// goes through an adaptive EMA, a phase-shifted lead (`phase`) and a final adaptive
/// filter; `power` sets the base smoothing `beta = power (period - 1) / (power (period - 1) + 2)`.
///
/// All states start on the first price, so there is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `jma`.
///
/// Streaming: O(1) per update (the 10-bar sum is a running sum, recomputed exactly every
/// 10,000 updates); memory O(1).
#[derive(Debug, Clone)]
pub struct JurikMovingAverage {
    period: usize,
    phase: f64,
    power: f64,
    phase_value: f64,
    beta: f64,
    pow1: f64,
    avg_volty_alpha: f64,
    div: f64,
    rvolty_cap: f64,
    kv_base: f64,
    upper_band: Option<f64>,
    lower_band: Option<f64>,
    ma1: Option<f64>,
    jma: Option<f64>,
    avg_volty: Option<f64>,
    v_sum: f64,
    det0: f64,
    det1: f64,
    volty: RingBuffer<f64>,
    since_reseed: usize,
    value: f64,
    count: usize,
}

/// Short name for [`JurikMovingAverage`].
pub type JMA = JurikMovingAverage;

impl JurikMovingAverage {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 10;
    /// Default phase (no shift).
    pub const DEFAULT_PHASE: f64 = 0.0;
    /// Default power.
    pub const DEFAULT_POWER: f64 = 0.45;

    /// Interval at which the running volatility sum is recomputed from the window.
    const RESEED_INTERVAL: usize = 10_000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `phase`
    ///   is not in `-100..=100` or `power` not in `0.1..=1` (NaN included).
    pub fn new_checked(period: usize, phase: f64, power: f64) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_range("phase", phase, -100.0, 100.0, "must be in -100..=100")?;
        check_range("power", power, 0.1, 1.0, "must be in 0.1..=1")?;
        let p = period as f64;
        let phase_value = (phase * 0.01 + 1.5).clamp(0.5, 2.5);
        let beta = (power * (p - 1.0)) / (power * (p - 1.0) + 2.0);
        let len1 = ((0.5 * (p - 1.0)).sqrt().ln() / 2.0_f64.ln() + 2.0).max(0.0);
        let pow1 = (len1 - 2.0).max(0.5);
        let len2 = (0.5 * (p - 1.0)).sqrt() * len1;
        Ok(Self {
            period,
            phase,
            power,
            phase_value,
            beta,
            pow1,
            avg_volty_alpha: 2.0 / ((4.0 * p).max(65.0) + 1.0),
            div: 1.0 / (10.0 + (10.0 * (p - 10.0).clamp(0.0, 100.0)) / 100.0),
            rvolty_cap: len1.powf(1.0 / pow1),
            kv_base: len2 / (len2 + 1.0),
            upper_band: None,
            lower_band: None,
            ma1: None,
            jma: None,
            avg_volty: None,
            v_sum: 0.0,
            det0: 0.0,
            det1: 0.0,
            volty: RingBuffer::new(10),
            since_reseed: 0,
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
    pub fn compute_slice(data: &[f64], period: usize, phase: f64, power: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, phase, power)?, data))
    }
}

impl Default for JurikMovingAverage {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_PHASE, Self::DEFAULT_POWER).expect("valid defaults")
    }
}

impl Indicator for JurikMovingAverage {
    fn name(&self) -> &str {
        "JMA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.upper_band = None;
        self.lower_band = None;
        self.ma1 = None;
        self.jma = None;
        self.avg_volty = None;
        self.v_sum = 0.0;
        self.det0 = 0.0;
        self.det1 = 0.0;
        self.volty.clear();
        self.since_reseed = 0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for JurikMovingAverage {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, s: f64) -> f64 {
        if !s.is_finite() {
            return self.value;
        }
        self.count += 1;

        let del1 = s - self.upper_band.unwrap_or(s);
        let del2 = s - self.lower_band.unwrap_or(s);
        let (abs1, abs2) = (del1.abs(), del2.abs());
        let volty = if abs1 == abs2 { 0.0 } else { abs1.max(abs2) };

        // The value from 10 bars back (0 before that) leaves the 10-bar sum.
        let old = self.volty.push(volty).unwrap_or(0.0);
        self.v_sum += (volty - old) * self.div;
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            self.v_sum = self.volty.sum() * self.div;
            self.since_reseed = 0;
        }

        let prev_avg = self.avg_volty.unwrap_or(self.v_sum);
        let avg_volty = prev_avg + self.avg_volty_alpha * (self.v_sum - prev_avg);
        self.avg_volty = Some(avg_volty);

        let ratio = if avg_volty > 0.0 { volty / avg_volty } else { 1.0 };
        let rvolty = ratio.max(1.0).min(self.rvolty_cap);
        let pow2 = rvolty.powf(self.pow1);
        let kv = self.kv_base.powf(pow2.sqrt());

        self.upper_band = Some(if del1 > 0.0 { s } else { s - kv * del1 });
        self.lower_band = Some(if del2 < 0.0 { s } else { s - kv * del2 });

        let alpha = self.beta.powf(pow2);
        let alpha_sq = alpha * alpha;
        let one_minus = 1.0 - alpha;
        let one_minus_sq = one_minus * one_minus;

        let prev_ma1 = self.ma1.unwrap_or(s);
        let ma1 = s + alpha * (prev_ma1 - s);
        self.ma1 = Some(ma1);
        self.det0 = (s - ma1) * (1.0 - self.beta) + self.beta * self.det0;
        let ma2 = ma1 + self.phase_value * self.det0;

        let prev_jma = self.jma.unwrap_or(s);
        self.det1 = (ma2 - prev_jma) * one_minus_sq + alpha_sq * self.det1;
        let jma = prev_jma + self.det1;
        self.jma = Some(jma);
        self.value = jma;
        self.value
    }
}

impl MovingAverage for JurikMovingAverage {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for JurikMovingAverage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JMA({}, {}, {})", self.period, self.phase, self.power)
    }
}
