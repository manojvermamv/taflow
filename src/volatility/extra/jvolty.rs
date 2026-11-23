use std::fmt::Display;

use super::common::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// The Jurik relative volatility stage shared by [`JurikVolatility`] and
/// [`NormalizedJurikVolatility`].
///
/// A similar stage lives inside taflow's JMA and JBANDS; those keep their own code (their
/// seeding and zero handling differ in detail).
#[derive(Debug, Clone)]
struct JurikVoltyCore {
    period: usize,
    len2: f64,
    pow1: f64,
    avg_volty_alpha: f64,
    div: f64,
    rvolty_cap: f64,
    upper: f64,
    lower: f64,
    volty: RingBuffer<f64>,
    v_sum: f64,
    avg_volty: f64,
    since_reseed: usize,
    count: usize,
}

impl JurikVoltyCore {
    const RESEED_INTERVAL: usize = 10_000;

    fn new(period: usize) -> Self {
        let p = period as f64;
        let root = (0.5 * (p - 1.0)).sqrt();
        let len1 = (root.ln() / 2f64.ln() + 2.0).max(0.0);
        let pow1 = (len1 - 2.0).max(0.5);
        Self {
            period,
            len2: root * len1,
            pow1,
            avg_volty_alpha: 2.0 / ((4.0 * p).max(65.0) + 1.0),
            div: 1.0 / (10.0 + 10.0 * (p - 10.0).clamp(0.0, 100.0) / 100.0),
            rvolty_cap: len1.powf(1.0 / pow1),
            upper: f64::NAN,
            lower: f64::NAN,
            volty: RingBuffer::new(10),
            v_sum: 0.0,
            avg_volty: 0.0,
            since_reseed: 0,
            count: 0,
        }
    }

    /// Feeds one finite value and returns the relative volatility `rvolty`.
    fn update(&mut self, x: f64) -> f64 {
        if self.count == 0 {
            self.upper = x;
            self.lower = x;
        }
        self.count += 1;
        let del1 = x - self.upper;
        let del2 = x - self.lower;
        let volty = del1.abs().max(del2.abs());
        let past = self.volty.push(volty).unwrap_or(0.0);
        self.v_sum += (volty - past) * self.div;
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            self.v_sum = self.volty.sum() * self.div;
            self.since_reseed = 0;
        }
        self.avg_volty += self.avg_volty_alpha * (self.v_sum - self.avg_volty);
        let rvolty = if self.avg_volty > 0.0 { (volty / self.avg_volty).max(1.0).min(self.rvolty_cap) } else { 1.0 };
        let kv = (self.len2 / (self.len2 + 1.0)).powf(rvolty.powf(self.pow1).sqrt());
        self.upper = if del1 > 0.0 { x } else { x - kv * del1 };
        self.lower = if del2 < 0.0 { x } else { x - kv * del2 };
        rvolty
    }
}

/// Jurik Volatility (JVOLTY): the relative volatility `rvolty` of the Jurik adaptive
/// envelope.
///
/// Each value measures `volty = max(|x - upper|, |x - lower|)` against the previous bands
/// (both start on the first value). A 10-value running sum of `volty`, scaled by
/// `1 / (10 + 10 * clamp(period - 10, 0, 100) / 100)`, is smoothed by an EMA with
/// `alpha = 2 / (max(4 * period, 65) + 1)` started from 0. Output:
/// `rvolty = clamp(volty / avg, 1, len1^(1/pow1))` (1 while the average is 0), with
/// `len1 = max(log2(sqrt((period - 1) / 2)) + 2, 0)` and `pow1 = max(len1 - 2, 0.5)`. The
/// bands then move towards the value by `Kv = (len2 / (len2 + 1))^sqrt(rvolty^pow1)`, with
/// `len2 = sqrt((period - 1) / 2) * len1`.
///
/// Warm-up: a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `jvolty`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct JurikVolatility {
    core: JurikVoltyCore,
    value: f64,
}

/// Short name for [`JurikVolatility`].
pub type JVOLTY = JurikVolatility;

impl JurikVolatility {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self { core: JurikVoltyCore::new(period), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Default for JurikVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for JurikVolatility {
    fn name(&self) -> &str {
        "JVOLTY"
    }

    fn initialized(&self) -> bool {
        self.core.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.core.count > 0
    }

    fn reset(&mut self) {
        self.core = JurikVoltyCore::new(self.core.period);
        self.value = f64::NAN;
    }
}

impl ValueIndicator for JurikVolatility {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.value = self.core.update(x);
        self.value
    }
}

impl Display for JurikVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JVOLTY({})", self.core.period)
    }
}

/// Normalized Jurik Volatility (JVOLTYN): the Jurik relative volatility (see
/// [`JurikVolatility`]) mapped to `0..1` by the logistic `1 / (1 + exp(-1.5 * (rvolty - 1)))`.
/// It is 0.5 when `rvolty` is 1.
///
/// Warm-up: a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `jvoltyn`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct NormalizedJurikVolatility {
    core: JurikVoltyCore,
    value: f64,
}

/// Short name for [`NormalizedJurikVolatility`].
pub type JVOLTYN = NormalizedJurikVolatility;

impl NormalizedJurikVolatility {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self { core: JurikVoltyCore::new(period), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Default for NormalizedJurikVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for NormalizedJurikVolatility {
    fn name(&self) -> &str {
        "JVOLTYN"
    }

    fn initialized(&self) -> bool {
        self.core.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.core.count > 0
    }

    fn reset(&mut self) {
        self.core = JurikVoltyCore::new(self.core.period);
        self.value = f64::NAN;
    }
}

impl ValueIndicator for NormalizedJurikVolatility {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let rvolty = self.core.update(x);
        self.value = 1.0 / (1.0 + (-(rvolty - 1.0) * 1.5).exp());
        self.value
    }
}

impl Display for NormalizedJurikVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JVOLTYN({})", self.core.period)
    }
}
