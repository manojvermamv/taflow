use std::fmt::Display;

use super::common::run_pair;
use crate::core::compensated::CompensatedEma;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Volume Force (VF).
///
/// An exponential average (smoothing factor `2 / (length + 1)`) of
/// `(close - previous close) * volume`. The first bar has no previous close and contributes
/// 0.
///
/// The average starts at 0 with a bias-corrected warm-up (the raw average divided by
/// `1 - (1 - alpha)^n`), so there is a value from the first bar on. This differs from
/// taflow's [`ForceIndex`](crate::volume::ForceIndex), which starts from an SMA seed.
///
/// Ported from mihakralj/pinescript (MIT), indicator `vf`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct VolumeForce {
    length: usize,
    prev: f64,
    ema: CompensatedEma,
    value: f64,
}

/// Short name for [`VolumeForce`].
pub type VF = VolumeForce;

impl VolumeForce {
    /// Default smoothing length.
    pub const DEFAULT_LENGTH: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, prev: f64::NAN, ema: CompensatedEma::with_period(length), value: f64::NAN })
    }

    /// Current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one close and its volume; returns the value. A non-finite input is skipped (the
    /// state is unchanged and the current value is returned).
    pub fn update(&mut self, close: f64, volume: f64) -> f64 {
        if !close.is_finite() || !volume.is_finite() {
            return self.value;
        }
        let prev = if self.ema.count() > 0 { self.prev } else { close };
        self.value = self.ema.update((close - prev) * volume);
        self.prev = close;
        self.value
    }

    /// Batch version: runs the streaming indicator over `close` and `volume`.
    ///
    /// One value per input. A position where the close or the volume is not finite gives NaN
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`], and
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// inputs differ in length.
    pub fn compute_pair(close: &[f64], volume: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(length)?;
        let [out] = run_pair(&mut ind, close, volume, |x, c, v| [x.update(c, v)])?;
        Ok(out)
    }
}

impl Default for VolumeForce {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for VolumeForce {
    fn name(&self) -> &str {
        "VF"
    }

    fn initialized(&self) -> bool {
        self.ema.count() > 0
    }

    fn has_inputs(&self) -> bool {
        self.ema.count() > 0
    }

    fn reset(&mut self) {
        self.prev = f64::NAN;
        self.ema.reset();
        self.value = f64::NAN;
    }
}

/// Feeds the bar's close and volume.
impl BarIndicator for VolumeForce {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.close, bar.volume);
    }
}

impl Display for VolumeForce {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VF({})", self.length)
    }
}
