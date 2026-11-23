use std::fmt::Display;

use super::common::run_single;
use crate::core::compensated::WARMUP_EPSILON;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Percentage Volume Oscillator (PVO).
///
/// The gap between a fast and a slow exponential average of volume, in percent of the slow
/// one: `pvo = (fast - slow) / slow * 100` (0 when the slow average is 0), with a signal line
/// (an exponential average of `pvo`) and the histogram `pvo - signal`. Smoothing factors are
/// `2 / (length + 1)`.
///
/// All three averages start at 0 with a bias-corrected warm-up (the raw average divided by
/// `1 - (1 - alpha)^n`). The correction ends for all three together, on the bar where
/// `(1 - alpha)^n` of the slowest of them falls to `1e-10` or below; that bar already uses
/// the raw averages. There is a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `pvo`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct PercentageVolumeOscillator {
    fast_period: usize,
    slow_period: usize,
    signal_period: usize,
    alpha: [f64; 3],
    beta: [f64; 3],
    slowest_beta: f64,
    decay: [f64; 3],
    slowest_decay: f64,
    warmup: bool,
    raw: [f64; 3],
    pvo: f64,
    signal: f64,
    count: usize,
}

/// Short name for [`PercentageVolumeOscillator`].
pub type PVO = PercentageVolumeOscillator;

impl PercentageVolumeOscillator {
    /// Default fast length.
    pub const DEFAULT_FAST_PERIOD: usize = 12;
    /// Default slow length.
    pub const DEFAULT_SLOW_PERIOD: usize = 26;
    /// Default signal length.
    pub const DEFAULT_SIGNAL_PERIOD: usize = 9;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD);
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `slow_period` is not above `fast_period`.
    pub fn new_checked(fast_period: usize, slow_period: usize, signal_period: usize) -> IndicatorResult<Self> {
        check_period("fast_period", fast_period, 1)?;
        check_period("slow_period", slow_period, 1)?;
        check_period("signal_period", signal_period, 1)?;
        if slow_period <= fast_period {
            return Err(IndicatorError::InvalidParameter {
                name: "slow_period",
                value: slow_period as f64,
                reason: "must be > fast_period",
            });
        }
        let alpha = [fast_period, slow_period, signal_period].map(|p| 2.0 / (p as f64 + 1.0));
        let beta = alpha.map(|a| 1.0 - a);
        Ok(Self {
            fast_period,
            slow_period,
            signal_period,
            alpha,
            beta,
            slowest_beta: beta[0].max(beta[1]).max(beta[2]),
            decay: [1.0; 3],
            slowest_decay: 1.0,
            warmup: true,
            raw: [0.0; 3],
            pvo: f64::NAN,
            signal: f64::NAN,
            count: 0,
        })
    }

    /// Oscillator line (the main output).
    pub fn pvo(&self) -> f64 {
        self.pvo
    }

    /// Signal line.
    pub fn signal(&self) -> f64 {
        self.signal
    }

    /// Histogram: `pvo - signal`.
    pub fn histogram(&self) -> f64 {
        self.pvo - self.signal
    }

    /// Batch version: runs the streaming indicator over `volume`.
    ///
    /// Returns `(pvo, signal, histogram)`, one value per input. A non-finite input gives NaN
    /// at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        volume: &[f64],
        fast_period: usize,
        slow_period: usize,
        signal_period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(fast_period, slow_period, signal_period)?;
        let [p, s, h] = run_single(&mut ind, volume, |x, v| {
            x.update_raw(v);
            [x.pvo, x.signal, x.histogram()]
        });
        Ok((p, s, h))
    }
}

impl Default for PercentageVolumeOscillator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_FAST_PERIOD, Self::DEFAULT_SLOW_PERIOD, Self::DEFAULT_SIGNAL_PERIOD)
            .expect("default parameters are valid")
    }
}

impl Indicator for PercentageVolumeOscillator {
    fn name(&self) -> &str {
        "PVO"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.decay = [1.0; 3];
        self.slowest_decay = 1.0;
        self.warmup = true;
        self.raw = [0.0; 3];
        self.pvo = f64::NAN;
        self.signal = f64::NAN;
        self.count = 0;
    }
}

/// Input: the volume.
impl ValueIndicator for PercentageVolumeOscillator {
    fn value(&self) -> f64 {
        self.pvo
    }

    fn update_raw(&mut self, volume: f64) -> f64 {
        if !volume.is_finite() {
            return self.pvo;
        }
        let a = self.alpha;
        self.raw[0] = a[0] * (volume - self.raw[0]) + self.raw[0];
        self.raw[1] = a[1] * (volume - self.raw[1]) + self.raw[1];
        if self.warmup {
            for k in 0..3 {
                self.decay[k] *= self.beta[k];
            }
            self.slowest_decay *= self.slowest_beta;
            self.warmup = self.slowest_decay > WARMUP_EPSILON;
        }
        let (warm, d) = (self.warmup, self.decay);
        let comp = |k: usize| if warm { 1.0 / (1.0 - d[k]) } else { 1.0 };
        let fast = comp(0) * self.raw[0];
        let slow = comp(1) * self.raw[1];
        let pvo = if slow != 0.0 { (fast - slow) / slow * 100.0 } else { 0.0 };
        self.raw[2] = a[2] * (pvo - self.raw[2]) + self.raw[2];
        self.signal = comp(2) * self.raw[2];
        self.pvo = pvo;
        self.count += 1;
        self.pvo
    }
}

/// Feeds the bar's volume.
impl BarIndicator for PercentageVolumeOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_raw(bar.volume);
    }
}

impl Display for PercentageVolumeOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PVO({}, {}, {})", self.fast_period, self.slow_period, self.signal_period)
    }
}
