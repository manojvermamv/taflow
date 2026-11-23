use std::fmt::Display;

use super::common::{run_single, WindowSum};
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Volume Oscillator with simple averages and a signal line (VO).
///
/// The gap between a short and a long simple moving average of volume, in percent of the
/// long one: `vo = (short - long) / long * 100` (0 when the long average is not above 0).
/// Volume is floored at 1. The signal line is a simple moving average of `vo`.
///
/// Warm-up: each average divides by the number of values seen while fewer than its length
/// exist, so there is a value from the first bar on.
///
/// This differs from taflow's [`VolumeOscillator`](crate::volume::VolumeOscillator), which
/// uses exponential averages and has no signal line.
///
/// Ported from mihakralj/pinescript (MIT), indicator `vo`.
///
/// Streaming: O(1) per update; memory O(short_period + long_period + signal_period).
#[derive(Debug, Clone)]
pub struct SmaVolumeOscillator {
    short_period: usize,
    long_period: usize,
    signal_period: usize,
    short: WindowSum,
    long: WindowSum,
    sig: WindowSum,
    vo: f64,
    signal: f64,
}

/// Short name for [`SmaVolumeOscillator`].
pub type VO = SmaVolumeOscillator;

impl SmaVolumeOscillator {
    /// Default short length.
    pub const DEFAULT_SHORT_PERIOD: usize = 5;
    /// Default long length.
    pub const DEFAULT_LONG_PERIOD: usize = 10;
    /// Default signal length.
    pub const DEFAULT_SIGNAL_PERIOD: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `long_period` is 1.
    pub fn new_checked(short_period: usize, long_period: usize, signal_period: usize) -> IndicatorResult<Self> {
        check_period("short_period", short_period, 1)?;
        check_period("long_period", long_period, 2)?;
        check_period("signal_period", signal_period, 1)?;
        Ok(Self {
            short_period,
            long_period,
            signal_period,
            short: WindowSum::new(short_period),
            long: WindowSum::new(long_period),
            sig: WindowSum::new(signal_period),
            vo: f64::NAN,
            signal: f64::NAN,
        })
    }

    /// Oscillator line (the main output).
    pub fn vo(&self) -> f64 {
        self.vo
    }

    /// Signal line.
    pub fn signal(&self) -> f64 {
        self.signal
    }

    /// Batch version: runs the streaming indicator over `volume`.
    ///
    /// Returns `(vo, signal)`, one value per input. A non-finite input gives NaN at that
    /// position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        volume: &[f64],
        short_period: usize,
        long_period: usize,
        signal_period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(short_period, long_period, signal_period)?;
        let [v, s] = run_single(&mut ind, volume, |x, v| {
            x.update_raw(v);
            [x.vo, x.signal]
        });
        Ok((v, s))
    }
}

fn mean(w: &WindowSum) -> f64 {
    w.sum() / w.len() as f64
}

impl Default for SmaVolumeOscillator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_SHORT_PERIOD, Self::DEFAULT_LONG_PERIOD, Self::DEFAULT_SIGNAL_PERIOD)
            .expect("default parameters are valid")
    }
}

impl Indicator for SmaVolumeOscillator {
    fn name(&self) -> &str {
        "VO"
    }

    fn initialized(&self) -> bool {
        self.short.len() > 0
    }

    fn has_inputs(&self) -> bool {
        self.short.len() > 0
    }

    fn reset(&mut self) {
        self.short.reset();
        self.long.reset();
        self.sig.reset();
        self.vo = f64::NAN;
        self.signal = f64::NAN;
    }
}

/// Input: the volume.
impl ValueIndicator for SmaVolumeOscillator {
    fn value(&self) -> f64 {
        self.vo
    }

    fn update_raw(&mut self, volume: f64) -> f64 {
        if !volume.is_finite() {
            return self.vo;
        }
        let v = volume.max(1.0);
        self.short.push_add_first(v);
        self.long.push_add_first(v);
        let (s, l) = (mean(&self.short), mean(&self.long));
        self.vo = if l > 0.0 { (s - l) / l * 100.0 } else { 0.0 };
        self.sig.push_add_first(self.vo);
        self.signal = mean(&self.sig);
        self.vo
    }
}

/// Feeds the bar's volume.
impl BarIndicator for SmaVolumeOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_raw(bar.volume);
    }
}

impl Display for SmaVolumeOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VO({}, {}, {})", self.short_period, self.long_period, self.signal_period)
    }
}
