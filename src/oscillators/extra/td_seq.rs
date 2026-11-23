use std::fmt::Display;

use super::shared2::run_bar_cols;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// TD Sequential (TD_SEQ), Tom DeMark's exhaustion count.
///
/// Setup: each close above the close `compare_period` bars earlier extends a positive count
/// (or starts it at +1), each close below extends a negative count (or starts it at -1), and
/// an equal close resets it to 0; the count is capped at ±9. A setup that reaches ±9 starts a
/// countdown in its direction: a close above the high two bars earlier adds 1 (sell side), a
/// close below the low two bars earlier subtracts 1 (buy side), until ±13, where the
/// countdown stops. A completed setup the other way restarts the countdown in that direction.
///
/// Outputs `setup` (-9..=9) and `countdown` (-13..=13), both from the first bar. As in the
/// source, a missing earlier close, high or low reads as 0, so the first `compare_period`
/// bars count up for positive prices.
///
/// Ported from mihakralj/pinescript (MIT), indicator `td-seq`.
///
/// Streaming: O(1) per update; memory O(compare_period).
#[derive(Debug, Clone)]
pub struct TdSequential {
    compare_period: usize,
    closes: RingBuffer<f64>,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
    setup_count: i32,
    countdown_count: i32,
    countdown_dir: i32,
    setup_complete: bool,
    setup: f64,
    countdown: f64,
}

/// Short name for [`TdSequential`].
#[allow(non_camel_case_types)]
pub type TD_SEQ = TdSequential;

impl TdSequential {
    /// Default comparison lookback.
    pub const DEFAULT_COMPARE_PERIOD: usize = 4;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if
    /// `compare_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(compare_period: usize) -> IndicatorResult<Self> {
        check_period("compare_period", compare_period, 1)?;
        Ok(Self {
            compare_period,
            closes: RingBuffer::new(compare_period + 1),
            highs: RingBuffer::new(3),
            lows: RingBuffer::new(3),
            setup_count: 0,
            countdown_count: 0,
            countdown_dir: 0,
            setup_complete: false,
            setup: f64::NAN,
            countdown: f64::NAN,
        })
    }

    /// Setup count (the main output).
    pub fn value(&self) -> f64 {
        self.setup
    }

    /// Setup count, -9..=9.
    pub fn setup(&self) -> f64 {
        self.setup
    }

    /// Countdown count, -13..=13.
    pub fn countdown(&self) -> f64 {
        self.countdown
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(setup, countdown)`, one value per bar. A bar with a non-finite high, low or
    /// close gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], compare_period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let [s, c] = run_bar_cols(Self::new_checked(compare_period)?, bars, |_, b| Self::usable(b), |x| [x.setup, x.countdown]);
        Ok((s, c))
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Default for TdSequential {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_COMPARE_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for TdSequential {
    fn name(&self) -> &str {
        "TD_SEQ"
    }

    fn initialized(&self) -> bool {
        !self.closes.is_empty()
    }

    fn has_inputs(&self) -> bool {
        !self.closes.is_empty()
    }

    fn reset(&mut self) {
        self.closes.clear();
        self.highs.clear();
        self.lows.clear();
        self.setup_count = 0;
        self.countdown_count = 0;
        self.countdown_dir = 0;
        self.setup_complete = false;
        self.setup = f64::NAN;
        self.countdown = f64::NAN;
    }
}

impl BarIndicator for TdSequential {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let cur = bar.close;
        self.closes.push(cur);
        self.highs.push(bar.high);
        self.lows.push(bar.low);
        let prev = self.closes.get_back(self.compare_period).unwrap_or(0.0);

        let old = self.setup_count;
        let mut new_setup = if cur < prev {
            if old < 0 { old - 1 } else { -1 }
        } else if cur > prev {
            if old > 0 { old + 1 } else { 1 }
        } else {
            0
        };
        new_setup = new_setup.clamp(-9, 9);
        if new_setup.abs() == 9 && !self.setup_complete {
            self.setup_complete = true;
            self.countdown_count = 0;
            self.countdown_dir = if new_setup > 0 { 1 } else { -1 };
        }
        if new_setup.abs() < old.abs() || (new_setup > 0 && old < 0) || (new_setup < 0 && old > 0) {
            self.setup_complete = false;
        }
        self.setup_count = new_setup;

        if self.countdown_dir != 0 {
            let low2 = self.lows.get_back(2).unwrap_or(0.0);
            let high2 = self.highs.get_back(2).unwrap_or(0.0);
            if self.countdown_dir == -1 && cur < low2 {
                self.countdown_count -= 1;
            } else if self.countdown_dir == 1 && cur > high2 {
                self.countdown_count += 1;
            }
            if self.countdown_count.abs() >= 13 {
                self.countdown_count = if self.countdown_dir == 1 { 13 } else { -13 };
                self.countdown_dir = 0;
            }
            if (self.countdown_dir == 1 && new_setup == -9) || (self.countdown_dir == -1 && new_setup == 9) {
                self.countdown_count = 0;
                self.countdown_dir = if new_setup > 0 { 1 } else { -1 };
            }
        }
        self.setup = f64::from(self.setup_count);
        self.countdown = f64::from(self.countdown_count);
    }
}

impl Display for TdSequential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TD_SEQ({})", self.compare_period)
    }
}
