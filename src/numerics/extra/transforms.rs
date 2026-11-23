use std::fmt::Display;

use super::shared1::{check_finite, run_slice};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Exponential transformation (EXP): `e^x` of each value.
///
/// No warm-up and no memory of earlier values. Where `e^x` overflows (`x` above about 709)
/// the output is NaN. The `exptrans` indicator of the same sources is the same formula.
///
/// Ported from mihakralj/pinescript (MIT), indicator `exp`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct ExponentialTransform {
    count: usize,
    value: f64,
}

/// Short name for [`ExponentialTransform`].
pub type EXP = ExponentialTransform;

impl ExponentialTransform {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position.
    ///
    /// # Errors
    /// None; the `Result` keeps the batch functions uniform.
    pub fn compute_slice(data: &[f64]) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked()?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let y = x.exp();
        if y.is_finite() { y } else { f64::NAN }
    }

    fn clear(&mut self) {}
}

impl Default for ExponentialTransform {
    fn default() -> Self {
        Self { count: 0, value: f64::NAN }
    }
}

value_common!(ExponentialTransform, "EXP");

impl Display for ExponentialTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("EXP")
    }
}

/// Logarithmic transformation (LOG): the natural logarithm of each value.
///
/// No warm-up and no memory of earlier values. A value at or below zero has no logarithm:
/// the output is NaN there. The `logtrans` indicator of the same sources is the same
/// formula.
///
/// Ported from mihakralj/pinescript (MIT), indicator `log`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct LogarithmicTransform {
    count: usize,
    value: f64,
}

/// Short name for [`LogarithmicTransform`].
pub type LOG = LogarithmicTransform;

impl LogarithmicTransform {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position.
    ///
    /// # Errors
    /// None; the `Result` keeps the batch functions uniform.
    pub fn compute_slice(data: &[f64]) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked()?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        if x <= 0.0 { f64::NAN } else { x.ln() }
    }

    fn clear(&mut self) {}
}

impl Default for LogarithmicTransform {
    fn default() -> Self {
        Self { count: 0, value: f64::NAN }
    }
}

value_common!(LogarithmicTransform, "LOG");

impl Display for LogarithmicTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LOG")
    }
}

/// Linear transformation (LINEAR) about the moving average:
/// `scale * (x - sma) + sma + offset`, where `sma` is the mean of the last `period` values.
///
/// `scale` stretches (above 1) or damps (below 1) every move away from the average, and
/// `offset` shifts the whole line. While fewer than `period` values exist, the mean is over
/// all values so far, so there is a value from the first input on. The `lineartrans`
/// indicator of the same sources is the same formula.
///
/// Ported from mihakralj/pinescript (MIT), indicator `linear`.
///
/// Streaming: O(1) per update; memory O(period). The running sum is recomputed exactly
/// every 10,000 updates so it cannot drift.
#[derive(Debug, Clone)]
pub struct LinearTransform {
    period: usize,
    scale: f64,
    offset: f64,
    buf: RingBuffer<f64>,
    sum: f64,
    since_reseed: usize,
    count: usize,
    value: f64,
}

/// Short name for [`LinearTransform`].
pub type LINEAR = LinearTransform;

impl LinearTransform {
    /// Default averaging window.
    pub const DEFAULT_PERIOD: usize = 200;
    /// Default scale `a`.
    pub const DEFAULT_SCALE: f64 = 2.0;
    /// Default offset `b`.
    pub const DEFAULT_OFFSET: f64 = 20.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is
    ///   0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `scale` or `offset` is not finite.
    pub fn new_checked(period: usize, scale: f64, offset: f64) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_finite("scale", scale)?;
        check_finite("offset", offset)?;
        Ok(Self { period, scale, offset, buf: RingBuffer::new(period), sum: 0.0, since_reseed: 0, count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, scale: f64, offset: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, scale, offset)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        if let Some(old) = self.buf.push(x) {
            self.sum -= old;
        }
        self.sum += x;
        self.since_reseed += 1;
        if self.since_reseed >= 10_000 {
            self.sum = self.buf.sum();
            self.since_reseed = 0;
        }
        let mean = self.sum / self.buf.len() as f64;
        let sma = if mean.is_finite() { mean } else { x };
        let y = self.scale * (x - sma) + sma + self.offset;
        if y.is_finite() { y } else { f64::NAN }
    }

    fn clear(&mut self) {
        self.buf.clear();
        self.sum = 0.0;
        self.since_reseed = 0;
    }
}

impl Default for LinearTransform {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_SCALE, Self::DEFAULT_OFFSET).expect("default parameters are valid")
    }
}

value_common!(LinearTransform, "LINEAR");

impl Display for LinearTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LINEAR({}, {}, {})", self.period, self.scale, self.offset)
    }
}

/// Two-argument arctangent (ATAN2): the angle in radians from the positive x axis to the
/// point `(x, y)`, from -pi to pi, with the quadrant taken from the signs of both values.
///
/// Computed as the sources do: `atan(small / large)` of the absolute values (so the ratio
/// never exceeds 1), mirrored into the right quadrant. NaN where both values are 0 (the
/// angle is undefined). No warm-up and no memory of earlier values. The sources' default
/// operands are `y = high - low` and `x = (high + low) / 2`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `atan2`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct TwoArgumentArctangent {
    count: usize,
    value: f64,
}

/// Short name for [`TwoArgumentArctangent`].
pub type ATAN2 = TwoArgumentArctangent;

impl TwoArgumentArctangent {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { count: 0, value: f64::NAN })
    }

    /// The current angle in radians (NaN before the first pair, or when both values were 0).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Adds one `(y, x)` pair and returns the angle.
    ///
    /// If either value is not finite, the pair is skipped and the current value is returned.
    pub fn update(&mut self, y: f64, x: f64) -> f64 {
        if !y.is_finite() || !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.value = if y == 0.0 && x == 0.0 {
            f64::NAN
        } else {
            let (ay, ax) = (y.abs(), x.abs());
            let mut angle = if ax > ay { (ay / ax).atan() } else { std::f64::consts::PI / 2.0 - (ax / ay).atan() };
            if x < 0.0 {
                angle = std::f64::consts::PI - angle;
            }
            if y < 0.0 {
                angle = -angle;
            }
            angle
        };
        self.value
    }

    /// Batch version over two series: the angle of each `(y, x)` pair.
    ///
    /// A pair with a non-finite value gives NaN at that position.
    ///
    /// # Errors
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// series differ in length.
    pub fn compute_pair(y: &[f64], x: &[f64]) -> IndicatorResult<Vec<f64>> {
        if y.len() != x.len() {
            return Err(IndicatorError::MismatchedLength { expected: y.len(), actual: x.len() });
        }
        let mut ind = Self::new_checked()?;
        Ok(y.iter().zip(x).map(|(&a, &b)| if a.is_finite() && b.is_finite() { ind.update(a, b) } else { f64::NAN }).collect())
    }
}

impl Default for TwoArgumentArctangent {
    fn default() -> Self {
        Self { count: 0, value: f64::NAN }
    }
}

impl Indicator for TwoArgumentArctangent {
    fn name(&self) -> &str {
        "ATAN2"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

impl Display for TwoArgumentArctangent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ATAN2")
    }
}
