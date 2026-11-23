use std::fmt::Display;

use super::shared1::{run_values, BiasEma};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Final step of [`SchaffTrendCycleCompensated`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StcSmoothing {
    /// The second stochastic itself.
    None,
    /// The second stochastic smoothed again by the 3-bar average.
    Ema,
    /// The logistic curve `100 / (1 + exp(-0.1 * (stoch - 50)))`.
    Sigmoid,
    /// 100 above 75, 0 below 25, else the previous output (NaN until the first crossing).
    Digital,
}

/// Schaff Trend Cycle with bias-corrected averages and a choice of final step (STC_COMP).
///
/// MACD line = `ema(fast_length) - ema(slow_length)` of the price. First stochastic: the
/// MACD's position in its range over `cycle_length` bars, `100 * (macd - low) / (high - low)`
/// (0 while fewer than `cycle_length` values exist or when the range is 0), smoothed by a
/// 3-bar average. Second stochastic: the same, applied to the smoothed first one. The output
/// is the second stochastic after the [`StcSmoothing`] step (default: sigmoid).
///
/// Every average here uses `alpha = 2 / period` (not `2 / (period + 1)`): the first input
/// passes through, then the raw value (started at zero) is divided by `1 - (1 - alpha)^n`
/// until `(1 - alpha)^n` falls to `1e-10`.
///
/// This differs from taflow's [`STC`](crate::oscillators::STC), which uses SMA-seeded EMAs
/// with `alpha = 2 / (period + 1)`, no sigmoid step and a NaN warm-up.
///
/// No warm-up: there is a value from the first price on, except with
/// [`StcSmoothing::Digital`], which is NaN until the second stochastic first leaves the
/// 25..75 band.
///
/// Ported from mihakralj/pinescript (MIT), indicator `stc`.
///
/// Streaming: scans the two windows for their extremes (O(cycle_length) per update); memory
/// O(cycle_length).
#[derive(Debug, Clone)]
pub struct SchaffTrendCycleCompensated {
    cycle_length: usize,
    fast_length: usize,
    slow_length: usize,
    smoothing: StcSmoothing,
    fast: BiasEma,
    slow: BiasEma,
    smooth1: BiasEma,
    smooth2: BiasEma,
    macd: RingBuffer<f64>,
    stoch1: RingBuffer<f64>,
    value: f64,
}

/// Short name for [`SchaffTrendCycleCompensated`].
#[allow(non_camel_case_types)]
pub type STC_COMP = SchaffTrendCycleCompensated;

/// Position of `x` in the range of a full window, scaled to 0..100; 0 otherwise.
fn stoch(x: f64, window: &RingBuffer<f64>) -> f64 {
    if !window.is_full() {
        return 0.0;
    }
    let (hi, lo) = (window.max(), window.min());
    let span = hi - lo;
    if span > 0.0 { (100.0 * (x - lo)) / span } else { 0.0 }
}

impl SchaffTrendCycleCompensated {
    /// Default stochastic window.
    pub const DEFAULT_CYCLE_LENGTH: usize = 12;
    /// Default fast average length.
    pub const DEFAULT_FAST_LENGTH: usize = 26;
    /// Default slow average length.
    pub const DEFAULT_SLOW_LENGTH: usize = 50;
    /// Default final step.
    pub const DEFAULT_SMOOTHING: StcSmoothing = StcSmoothing::Sigmoid;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if a length
    /// is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(
        cycle_length: usize,
        fast_length: usize,
        slow_length: usize,
        smoothing: StcSmoothing,
    ) -> IndicatorResult<Self> {
        check_period("cycle_length", cycle_length, 2)?;
        check_period("fast_length", fast_length, 2)?;
        check_period("slow_length", slow_length, 2)?;
        Ok(Self {
            cycle_length,
            fast_length,
            slow_length,
            smoothing,
            fast: BiasEma::new(fast_length),
            slow: BiasEma::new(slow_length),
            smooth1: BiasEma::new(3),
            smooth2: BiasEma::new(3),
            macd: RingBuffer::new(cycle_length),
            stoch1: RingBuffer::new(cycle_length),
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        cycle_length: usize,
        fast_length: usize,
        slow_length: usize,
        smoothing: StcSmoothing,
    ) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(cycle_length, fast_length, slow_length, smoothing)?, data))
    }
}

impl Default for SchaffTrendCycleCompensated {
    fn default() -> Self {
        Self::new_checked(
            Self::DEFAULT_CYCLE_LENGTH,
            Self::DEFAULT_FAST_LENGTH,
            Self::DEFAULT_SLOW_LENGTH,
            Self::DEFAULT_SMOOTHING,
        )
        .expect("default parameters are valid")
    }
}

impl Indicator for SchaffTrendCycleCompensated {
    fn name(&self) -> &str {
        "STC_COMP"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        !self.macd.is_empty()
    }

    fn reset(&mut self) {
        self.fast.reset();
        self.slow.reset();
        self.smooth1.reset();
        self.smooth2.reset();
        self.macd.clear();
        self.stoch1.clear();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for SchaffTrendCycleCompensated {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let macd = self.fast.update(x) - self.slow.update(x);
        self.macd.push(macd);
        let s1 = self.smooth1.update(stoch(macd, &self.macd));
        self.stoch1.push(s1);
        let s2 = stoch(s1, &self.stoch1);
        self.value = match self.smoothing {
            StcSmoothing::None => s2,
            StcSmoothing::Ema => self.smooth2.update(s2),
            StcSmoothing::Sigmoid => 100.0 / (1.0 + (-0.1 * (s2 - 50.0)).exp()),
            StcSmoothing::Digital => {
                if s2 > 75.0 {
                    100.0
                } else if s2 < 25.0 {
                    0.0
                } else {
                    self.value
                }
            }
        };
        self.value
    }
}

impl Display for SchaffTrendCycleCompensated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "STC_COMP({}, {}, {}, {:?})", self.cycle_length, self.fast_length, self.slow_length, self.smoothing)
    }
}
