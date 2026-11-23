use std::fmt::Display;

use super::shared2::run_value_cols;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Price Momentum Oscillator (PMO), Pring.
///
/// The percentage rate of change over `roc_length` bars, `100 * (price - price[n]) /
/// price[n]`, smoothed by an EMA of length `smooth1` and then one of length `smooth2` (the PMO
/// line); the signal is an EMA of the PMO line with length `signal_length`. Every EMA uses
/// `alpha = 2 / (length + 1)` and starts on its first finite input.
///
/// No warm-up gap: until `roc_length` earlier prices exist the rate of change is taken
/// against the first price, so the first value is 0. Where the reference price is 0 the rate
/// of change is NaN; an average that receives NaN becomes NaN and restarts on the next finite
/// value (as in the source).
///
/// Ported from mihakralj/pinescript (MIT), indicator `pmo`.
///
/// Streaming: O(1) per update; memory O(roc_length).
#[derive(Debug, Clone)]
pub struct PriceMomentumOscillator {
    roc_length: usize,
    smooth1_length: usize,
    smooth2_length: usize,
    signal_length: usize,
    prices: RingBuffer<f64>,
    smooth1: f64,
    smooth2: f64,
    signal: f64,
}

/// Short name for [`PriceMomentumOscillator`].
pub type PMO = PriceMomentumOscillator;

fn ema_step(prev: f64, x: f64, alpha: f64) -> f64 {
    if prev.is_finite() { prev * (1.0 - alpha) + x * alpha } else { x }
}

impl PriceMomentumOscillator {
    /// Default rate-of-change lookback.
    pub const DEFAULT_ROC_LENGTH: usize = 35;
    /// Default first smoothing length.
    pub const DEFAULT_SMOOTH1: usize = 20;
    /// Default second smoothing length.
    pub const DEFAULT_SMOOTH2: usize = 10;
    /// Default signal length.
    pub const DEFAULT_SIGNAL_LENGTH: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a length is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(roc_length: usize, smooth1: usize, smooth2: usize, signal_length: usize) -> IndicatorResult<Self> {
        check_period("roc_length", roc_length, 1)?;
        check_period("smooth1", smooth1, 1)?;
        check_period("smooth2", smooth2, 1)?;
        check_period("signal_length", signal_length, 1)?;
        Ok(Self {
            roc_length,
            smooth1_length: smooth1,
            smooth2_length: smooth2,
            signal_length,
            prices: RingBuffer::new(roc_length + 1),
            smooth1: f64::NAN,
            smooth2: f64::NAN,
            signal: f64::NAN,
        })
    }

    /// PMO line (the main output).
    pub fn pmo(&self) -> f64 {
        self.smooth2
    }

    /// Signal line: EMA of the PMO line.
    pub fn signal(&self) -> f64 {
        self.signal
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(pmo, signal)`, one value per input. A non-finite input gives NaN at that
    /// position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        roc_length: usize,
        smooth1: usize,
        smooth2: usize,
        signal_length: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let ind = Self::new_checked(roc_length, smooth1, smooth2, signal_length)?;
        let [p, s] = run_value_cols(ind, data, |x| [x.smooth2, x.signal]);
        Ok((p, s))
    }
}

impl Default for PriceMomentumOscillator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_ROC_LENGTH, Self::DEFAULT_SMOOTH1, Self::DEFAULT_SMOOTH2, Self::DEFAULT_SIGNAL_LENGTH)
            .expect("default parameters are valid")
    }
}

impl Indicator for PriceMomentumOscillator {
    fn name(&self) -> &str {
        "PMO"
    }

    fn initialized(&self) -> bool {
        self.smooth2.is_finite()
    }

    fn has_inputs(&self) -> bool {
        !self.prices.is_empty()
    }

    fn reset(&mut self) {
        self.prices.clear();
        self.smooth1 = f64::NAN;
        self.smooth2 = f64::NAN;
        self.signal = f64::NAN;
    }
}

impl ValueIndicator for PriceMomentumOscillator {
    fn value(&self) -> f64 {
        self.smooth2
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.smooth2;
        }
        self.prices.push(x);
        let offset = self.roc_length.min(self.prices.len() - 1);
        let reference = self.prices.get_back(offset).unwrap_or(f64::NAN);
        let mut roc = f64::NAN;
        if reference != 0.0 {
            roc = (100.0 * (x - reference)) / reference;
            if !roc.is_finite() {
                roc = f64::NAN;
            }
        }
        let a1 = 2.0 / (self.smooth1_length as f64 + 1.0);
        let a2 = 2.0 / (self.smooth2_length as f64 + 1.0);
        let a_sig = 2.0 / (self.signal_length as f64 + 1.0);
        self.smooth1 = ema_step(self.smooth1, roc, a1);
        self.smooth2 = ema_step(self.smooth2, self.smooth1, a2);
        self.signal = ema_step(self.signal, self.smooth2, a_sig);
        self.smooth2
    }
}

impl Display for PriceMomentumOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PMO({}, {}, {}, {})",
            self.roc_length, self.smooth1_length, self.smooth2_length, self.signal_length
        )
    }
}
