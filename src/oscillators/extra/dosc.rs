use std::fmt::Display;

use super::shared1::{run_values, RunSum};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Derivative Oscillator (DOSC).
///
/// A Wilder RSI over `rsi_period`, smoothed by two EMAs (`ema1_period`, then `ema2_period`),
/// minus a simple moving average of that double-smoothed RSI over `sig_period`.
///
/// Warm-up rules of the original:
/// - the previous price counts as 0 on the first input, so that input is a full-size gain
///   and the first RSI is 100;
/// - for the first `rsi_period` inputs the Wilder averages are the current gain and loss
///   themselves, then they smooth with `alpha = 1 / rsi_period`;
/// - each EMA starts at its first input;
/// - the signal average covers the values so far until `sig_period` exist.
///
/// There is a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `dosc`.
///
/// Streaming: O(1) per update; memory O(sig_period).
#[derive(Debug, Clone)]
pub struct DerivativeOscillator {
    rsi_period: usize,
    ema1_period: usize,
    ema2_period: usize,
    sig_period: usize,
    count: usize,
    prev: f64,
    avg_gain: f64,
    avg_loss: f64,
    ema1: f64,
    ema2: f64,
    signal: RunSum,
    value: f64,
}

/// Short name for [`DerivativeOscillator`].
pub type DOSC = DerivativeOscillator;

impl DerivativeOscillator {
    /// Default RSI period.
    pub const DEFAULT_RSI_PERIOD: usize = 14;
    /// Default first EMA period.
    pub const DEFAULT_EMA1_PERIOD: usize = 5;
    /// Default second EMA period.
    pub const DEFAULT_EMA2_PERIOD: usize = 3;
    /// Default signal SMA period.
    pub const DEFAULT_SIG_PERIOD: usize = 9;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(rsi_period: usize, ema1_period: usize, ema2_period: usize, sig_period: usize) -> IndicatorResult<Self> {
        check_period("rsi_period", rsi_period, 1)?;
        check_period("ema1_period", ema1_period, 1)?;
        check_period("ema2_period", ema2_period, 1)?;
        check_period("sig_period", sig_period, 1)?;
        Ok(Self {
            rsi_period,
            ema1_period,
            ema2_period,
            sig_period,
            count: 0,
            prev: 0.0,
            avg_gain: 0.0,
            avg_loss: 0.0,
            ema1: f64::NAN,
            ema2: f64::NAN,
            signal: RunSum::new(sig_period, false),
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
        rsi_period: usize,
        ema1_period: usize,
        ema2_period: usize,
        sig_period: usize,
    ) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(rsi_period, ema1_period, ema2_period, sig_period)?, data))
    }
}

impl Default for DerivativeOscillator {
    fn default() -> Self {
        Self::new_checked(
            Self::DEFAULT_RSI_PERIOD,
            Self::DEFAULT_EMA1_PERIOD,
            Self::DEFAULT_EMA2_PERIOD,
            Self::DEFAULT_SIG_PERIOD,
        )
        .expect("default parameters are valid")
    }
}

impl Indicator for DerivativeOscillator {
    fn name(&self) -> &str {
        "DOSC"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.count = 0;
        self.prev = 0.0;
        self.avg_gain = 0.0;
        self.avg_loss = 0.0;
        self.ema1 = f64::NAN;
        self.ema2 = f64::NAN;
        self.signal.reset();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for DerivativeOscillator {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, cur: f64) -> f64 {
        if !cur.is_finite() {
            return self.value;
        }
        let up = (cur - self.prev).max(0.0);
        let down = (self.prev - cur).max(0.0);
        self.prev = cur;
        if self.count < self.rsi_period {
            self.avg_gain = up;
            self.avg_loss = down;
        } else {
            let a = 1.0 / self.rsi_period as f64;
            self.avg_gain = self.avg_gain * (1.0 - a) + up * a;
            self.avg_loss = self.avg_loss * (1.0 - a) + down * a;
        }
        self.count += 1;
        let rsi = if self.avg_loss == 0.0 { 100.0 } else { 100.0 - 100.0 / (1.0 + self.avg_gain / self.avg_loss) };
        let a1 = 2.0 / (self.ema1_period as f64 + 1.0);
        let a2 = 2.0 / (self.ema2_period as f64 + 1.0);
        self.ema1 = if self.ema1.is_finite() { self.ema1 * (1.0 - a1) + rsi * a1 } else { rsi };
        self.ema2 = if self.ema2.is_finite() { self.ema2 * (1.0 - a2) + self.ema1 * a2 } else { self.ema1 };
        self.signal.push(self.ema2);
        self.value = self.ema2 - self.signal.mean();
        self.value
    }
}

impl Display for DerivativeOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DOSC({}, {}, {}, {})", self.rsi_period, self.ema1_period, self.ema2_period, self.sig_period)
    }
}
