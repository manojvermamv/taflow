use std::fmt::Display;

use super::shared2::{run_value_cols, FirstPassEma};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Percentage Price Oscillator with bias-corrected EMAs (PPO_COMP).
///
/// `PPO = 100 * (fast - slow) / slow` of two EMAs of the price, a signal EMA of the PPO and the
/// histogram `PPO - signal`. Every EMA uses `alpha = 2 / length` (not `2 / (length + 1)`): its
/// first input passes through, the accumulator then starts at 0 and is divided by
/// `1 - (1 - alpha)^n` until `(1 - alpha)^n` falls to `1e-10`.
///
/// This differs from taflow's [`PercentagePriceOscillator`](crate::oscillators::PPO) in the
/// smoothing constant (`2 / length`) and the warm-up (a value from the first input). PPO is
/// NaN where the slow EMA is 0; the signal then holds its last value and the histogram is NaN.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ppo`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct PercentagePriceOscillatorCompensated {
    fast_length: usize,
    slow_length: usize,
    signal_length: usize,
    fast: FirstPassEma,
    slow: FirstPassEma,
    signal_ema: FirstPassEma,
    count: usize,
    ppo: f64,
    signal: f64,
}

/// Short name for [`PercentagePriceOscillatorCompensated`].
#[allow(non_camel_case_types)]
pub type PPO_COMP = PercentagePriceOscillatorCompensated;

impl PercentagePriceOscillatorCompensated {
    /// Default fast length.
    pub const DEFAULT_FAST_LENGTH: usize = 12;
    /// Default slow length.
    pub const DEFAULT_SLOW_LENGTH: usize = 26;
    /// Default signal length.
    pub const DEFAULT_SIGNAL_LENGTH: usize = 9;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a length is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(fast_length: usize, slow_length: usize, signal_length: usize) -> IndicatorResult<Self> {
        check_period("fast_length", fast_length, 1)?;
        check_period("slow_length", slow_length, 1)?;
        check_period("signal_length", signal_length, 1)?;
        Ok(Self {
            fast_length,
            slow_length,
            signal_length,
            fast: FirstPassEma::new(fast_length),
            slow: FirstPassEma::new(slow_length),
            signal_ema: FirstPassEma::new(signal_length),
            count: 0,
            ppo: f64::NAN,
            signal: f64::NAN,
        })
    }

    /// PPO line (the main output).
    pub fn ppo(&self) -> f64 {
        self.ppo
    }

    /// Signal line: EMA of the PPO line.
    pub fn signal(&self) -> f64 {
        self.signal
    }

    /// Histogram: PPO minus signal (NaN where the PPO is NaN).
    pub fn histogram(&self) -> f64 {
        if self.ppo.is_finite() && self.signal.is_finite() { self.ppo - self.signal } else { f64::NAN }
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(ppo, signal, histogram)`, one value per input. A non-finite input gives NaN
    /// at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        fast_length: usize,
        slow_length: usize,
        signal_length: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let ind = Self::new_checked(fast_length, slow_length, signal_length)?;
        let [p, s, h] = run_value_cols(ind, data, |x| [x.ppo, x.signal, x.histogram()]);
        Ok((p, s, h))
    }
}

impl Default for PercentagePriceOscillatorCompensated {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_FAST_LENGTH, Self::DEFAULT_SLOW_LENGTH, Self::DEFAULT_SIGNAL_LENGTH)
            .expect("default parameters are valid")
    }
}

impl Indicator for PercentagePriceOscillatorCompensated {
    fn name(&self) -> &str {
        "PPO_COMP"
    }

    fn initialized(&self) -> bool {
        self.ppo.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.fast.reset();
        self.slow.reset();
        self.signal_ema.reset();
        self.count = 0;
        self.ppo = f64::NAN;
        self.signal = f64::NAN;
    }
}

impl ValueIndicator for PercentagePriceOscillatorCompensated {
    fn value(&self) -> f64 {
        self.ppo
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.ppo;
        }
        self.count += 1;
        let f = self.fast.update_div(x);
        let s = self.slow.update_div(x);
        self.ppo = if f.is_finite() && s.is_finite() && s != 0.0 { (100.0 * (f - s)) / s } else { f64::NAN };
        if self.ppo.is_finite() {
            self.signal = self.signal_ema.update_div(self.ppo);
        }
        self.ppo
    }
}

impl Display for PercentagePriceOscillatorCompensated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PPO_COMP({}, {}, {})", self.fast_length, self.slow_length, self.signal_length)
    }
}
