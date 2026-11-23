use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Swing high and low levels (SWINGS): the most recent confirmed swing high and swing low,
/// held flat until the next one replaces them.
///
/// A bar is a swing high when no bar within `lookback` bars on either side has a higher
/// high (ties are allowed), and a swing low when none has a lower low. A swing is confirmed
/// `lookback` bars after it happens, on the bar that closes the right side of the window;
/// from that bar on the output is the swing's price. Nothing is read from bars after the
/// current one. Each output is NaN until its first swing is confirmed (at the earliest on
/// bar `2 * lookback`). [`initialized`](Indicator::initialized) follows the swing high (the
/// main output).
///
/// A bar whose high or low is not finite is skipped.
///
/// Ported from mihakralj/pinescript (MIT), indicator `swings`.
///
/// Streaming: O(lookback) per update (the window is scanned); memory O(lookback).
#[derive(Debug, Clone)]
pub struct SwingHighLow {
    lookback: usize,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
    swing_high: f64,
    swing_low: f64,
    count: usize,
}

/// Short name for [`SwingHighLow`].
pub type SWINGS = SwingHighLow;

impl SwingHighLow {
    /// Default bars on each side of a swing.
    pub const DEFAULT_LOOKBACK: usize = 5;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `lookback` is outside 1..=100.
    pub fn new_checked(lookback: usize) -> IndicatorResult<Self> {
        if !(1..=100).contains(&lookback) {
            return Err(IndicatorError::InvalidParameter { name: "lookback", value: lookback as f64, reason: "must be in 1..=100" });
        }
        let len = 2 * lookback + 1;
        Ok(Self {
            lookback,
            highs: RingBuffer::new(len),
            lows: RingBuffer::new(len),
            swing_high: f64::NAN,
            swing_low: f64::NAN,
            count: 0,
        })
    }

    /// The last confirmed swing high (the main output; NaN before the first).
    pub fn value(&self) -> f64 {
        self.swing_high
    }

    /// The last confirmed swing high (NaN before the first).
    pub fn swing_high(&self) -> f64 {
        self.swing_high
    }

    /// The last confirmed swing low (NaN before the first).
    pub fn swing_low(&self) -> f64 {
        self.swing_low
    }

    /// Batch version: returns `(swing_high, swing_low)`, one value each per bar. A bar with
    /// a non-finite high or low gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], lookback: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(lookback)?;
        Ok(bars
            .iter()
            .map(|b| {
                if Self::usable(b) {
                    ind.update_bar(b);
                    (ind.swing_high, ind.swing_low)
                } else {
                    (f64::NAN, f64::NAN)
                }
            })
            .unzip())
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite()
    }
}

impl Default for SwingHighLow {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LOOKBACK).expect("default parameters are valid")
    }
}

impl Indicator for SwingHighLow {
    fn name(&self) -> &str {
        "SWINGS"
    }

    fn initialized(&self) -> bool {
        !self.swing_high.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.highs.clear();
        self.lows.clear();
        self.swing_high = f64::NAN;
        self.swing_low = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for SwingHighLow {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        self.count += 1;
        self.highs.push(bar.high);
        self.lows.push(bar.low);
        if !self.highs.is_full() {
            return;
        }
        let (ch, cl) = (self.highs[self.lookback], self.lows[self.lookback]);
        if self.highs.iter().all(|h| h <= ch) {
            self.swing_high = ch;
        }
        if self.lows.iter().all(|l| l >= cl) {
            self.swing_low = cl;
        }
    }
}

impl Display for SwingHighLow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SWINGS({})", self.lookback)
    }
}
