use std::fmt::Display;

use super::shared1::{check_period_max, run_slice, NanWindow};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Jarque-Bera normality statistic of the last `length` values.
///
/// With the population central moments `m2`, `m3`, `m4` of the window, the skewness
/// `S = m3 / m2^1.5` and the excess kurtosis `K = m4 / m2^2 - 3`, the output is
/// `length / 6 * (S^2 + K^2 / 4)`. Under normality it follows a chi-squared distribution
/// with 2 degrees of freedom (critical values 4.605, 5.991 and 9.21 at 10%, 5% and 1%).
///
/// Warm-up: NaN until the window is full (`length` values). NaN also where `m2 < 1e-10`
/// (a flat window).
///
/// Ported from mihakralj/pinescript (MIT), indicator `jb`.
///
/// Streaming: O(length) per update (the window is rescanned); memory O(length).
#[derive(Debug, Clone)]
pub struct JarqueBera {
    length: usize,
    buf: RingBuffer<f64>,
    value: f64,
}

/// Short name for [`JarqueBera`].
pub type JB = JarqueBera;

impl JarqueBera {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Smallest window length accepted.
    pub const MIN_LENGTH: usize = 10;
    /// Largest window length accepted.
    pub const MAX_LENGTH: usize = 200;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `length` is outside [`Self::MIN_LENGTH`]`..=`[`Self::MAX_LENGTH`] (or
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if it is 0).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period_max("length", length, Self::MIN_LENGTH, Self::MAX_LENGTH, "must be in 10..=200")?;
        Ok(Self { length, buf: RingBuffer::new(length), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length)?, data))
    }
}

impl Default for JarqueBera {
    /// Settings: length 20.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for JarqueBera {
    fn name(&self) -> &str {
        "JB"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        !self.buf.is_empty()
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for JarqueBera {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.buf.push(x);
        self.value = f64::NAN;
        if !self.buf.is_full() {
            return self.value;
        }
        let n = self.length as f64;
        let mean = self.buf.iter().sum::<f64>() / n;
        let (mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0);
        for v in self.buf.iter() {
            let d = v - mean;
            let d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
            m4 += d2 * d2;
        }
        m2 /= n;
        m3 /= n;
        m4 /= n;
        if m2 < 1e-10 {
            return self.value;
        }
        let sd = m2.sqrt();
        let skew = m3 / sd.powf(3.0);
        let kurt = m4 / sd.powf(4.0) - 3.0;
        if skew.is_finite() && kurt.is_finite() {
            self.value = (n / 6.0) * (skew * skew + (kurt * kurt) / 4.0);
        }
        self.value
    }
}

impl Display for JarqueBera {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JB({})", self.length)
    }
}

/// Rolling excess kurtosis (tailedness) of the last `period` values.
///
/// From running power sums: with the raw moments `m2 = mean(x^2)`, `m3 = mean(x^3)`,
/// `m4 = mean(x^4)` and the mean `mu`, the variance `v = max(m2 - mu^2, 0)` and the fourth
/// central moment `m4 - 4 mu m3 + 6 mu^2 m2 - 3 mu^4`, the output is
/// `moment4 / v^2 - 3` (0 for a normal distribution, positive for fat tails). 0 when
/// `v <= 1e-10` (a flat window).
///
/// Warm-up: NaN for the first three values; the window grows until `period` values.
///
/// Ported from mihakralj/pinescript (MIT), indicator `kurtosis`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct ExcessKurtosis {
    period: usize,
    s1: NanWindow,
    s2: NanWindow,
    s3: NanWindow,
    s4: NanWindow,
    value: f64,
}

/// Short name for [`ExcessKurtosis`].
pub type KURTOSIS = ExcessKurtosis;

impl ExcessKurtosis {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD), or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if it is
    /// below 4.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 4)?;
        let w = || NanWindow::new(period);
        Ok(Self { period, s1: w(), s2: w(), s3: w(), s4: w(), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Default for ExcessKurtosis {
    /// Settings: period 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for ExcessKurtosis {
    fn name(&self) -> &str {
        "KURTOSIS"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.s1.count() > 0
    }

    fn reset(&mut self) {
        for w in [&mut self.s1, &mut self.s2, &mut self.s3, &mut self.s4] {
            w.reset();
        }
        self.value = f64::NAN;
    }
}

impl ValueIndicator for ExcessKurtosis {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, y: f64) -> f64 {
        if !y.is_finite() {
            return self.value;
        }
        self.s1.push(y);
        self.s2.push(y * y);
        self.s3.push(y * y * y);
        self.s4.push(y * y * y * y);
        let count = self.s1.count();
        if count < 4 {
            self.value = f64::NAN;
            return self.value;
        }
        let n = count as f64;
        let mean = self.s1.sum() / n;
        let m2 = self.s2.sum() / n;
        let m3 = self.s3.sum() / n;
        let m4 = self.s4.sum() / n;
        let var = (m2 - mean * mean).max(0.0);
        self.value = if var > 1e-10 {
            let moment4 = m4 - 4.0 * mean * m3 + 6.0 * mean * mean * m2 - 3.0 * mean * mean * mean * mean;
            moment4 / (var * var) - 3.0
        } else {
            0.0
        };
        self.value
    }
}

impl Display for ExcessKurtosis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KURTOSIS({})", self.period)
    }
}
