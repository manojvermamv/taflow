use std::fmt::Display;

use super::common::run_single;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// How [`VolumeRateOfChangeWithMode`] measures the change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VolumeChangeMode {
    /// The difference `volume - volume[period]`.
    #[default]
    Point,
    /// The percent change `(volume - volume[period]) / volume[period] * 100`.
    Percent,
}

/// Volume Rate of Change as a point difference or a percent change (VROC_MODE).
///
/// Compares each volume with the volume `period` bars earlier: the difference in
/// [`VolumeChangeMode::Point`] mode (the default), or the percent change in
/// [`VolumeChangeMode::Percent`] mode, where an earlier volume of 0 gives NaN.
///
/// Warm-up: NaN (and `initialized() == false`) for the first `period` bars.
///
/// This differs from taflow's [`VolumeRateOfChange`](crate::volume::VolumeRateOfChange),
/// which only gives the percent change (0 against an earlier volume of 0) and defaults to 25
/// bars.
///
/// Ported from mihakralj/pinescript (MIT), indicator `vroc`.
///
/// Streaming: O(1) per update; memory O(period).
#[derive(Debug, Clone)]
pub struct VolumeRateOfChangeWithMode {
    period: usize,
    mode: VolumeChangeMode,
    buf: RingBuffer<f64>,
    value: f64,
}

/// Short name for [`VolumeRateOfChangeWithMode`] (`VROC` is taken by
/// [`VolumeRateOfChange`](crate::volume::VolumeRateOfChange)).
#[allow(non_camel_case_types)]
pub type VROC_MODE = VolumeRateOfChangeWithMode;

impl VolumeRateOfChangeWithMode {
    /// Default lookback.
    pub const DEFAULT_PERIOD: usize = 12;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize, mode: VolumeChangeMode) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self { period, mode, buf: RingBuffer::new(period + 1), value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `volume`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(volume: &[f64], period: usize, mode: VolumeChangeMode) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period, mode)?;
        let [out] = run_single(&mut ind, volume, |x, v| [x.update_raw(v)]);
        Ok(out)
    }
}

impl Default for VolumeRateOfChangeWithMode {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, VolumeChangeMode::Point).expect("default parameters are valid")
    }
}

impl Indicator for VolumeRateOfChangeWithMode {
    fn name(&self) -> &str {
        "VROC_MODE"
    }

    /// True when the current value is a number (after warm-up, and in percent mode not
    /// against an earlier volume of 0).
    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        !self.buf.is_empty()
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.value = f64::NAN;
    }
}

/// Input: the volume.
impl ValueIndicator for VolumeRateOfChangeWithMode {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, volume: f64) -> f64 {
        if !volume.is_finite() {
            return self.value;
        }
        self.buf.push(volume);
        self.value = match self.buf.oldest() {
            Some(old) if self.buf.is_full() => match self.mode {
                VolumeChangeMode::Point => volume - old,
                VolumeChangeMode::Percent if old != 0.0 => (volume - old) / old * 100.0,
                VolumeChangeMode::Percent => f64::NAN,
            },
            _ => f64::NAN,
        };
        self.value
    }
}

/// Feeds the bar's volume.
impl BarIndicator for VolumeRateOfChangeWithMode {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_raw(bar.volume);
    }
}

impl Display for VolumeRateOfChangeWithMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mode = match self.mode {
            VolumeChangeMode::Point => "point",
            VolumeChangeMode::Percent => "percent",
        };
        write!(f, "VROC_MODE({}, {mode})", self.period)
    }
}
