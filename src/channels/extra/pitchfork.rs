use std::fmt::Display;

use super::common::columns;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Rolling Andrews' pitchfork channel (APCHANNEL).
///
/// Three pivots are re-read on every bar: the close `p1_back` bars ago, the high `p2_back`
/// bars ago and the low `p3_back` bars ago (each lookback is capped at the number of earlier
/// bars, so early bars collapse the pivots onto the first bar). The median line runs from
/// pivot 1 through the midpoint of pivots 2 and 3; the upper and lower lines run parallel to
/// it through pivots 2 and 3. Outputs are the three lines projected to the current bar.
///
/// The slope is 0 when the time base is (almost) zero. A bar whose projection exceeds `1e9`
/// in absolute value gives NaN for all three lines, as in the source. Bar positions count
/// usable bars only: a skipped bar (non-finite high, low or close) does not advance them.
/// There is no warm-up: a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `apchannel`.
///
/// Streaming: O(1) per update; memory O(max lookback).
#[derive(Debug, Clone)]
pub struct AndrewsPitchforkChannel {
    p1_back: usize,
    p2_back: usize,
    p3_back: usize,
    /// `(close, high, low)` per bar.
    buf: RingBuffer<(f64, f64, f64)>,
    count: usize,
    median: f64,
    upper: f64,
    lower: f64,
}

/// Short name for [`AndrewsPitchforkChannel`].
pub type APCHANNEL = AndrewsPitchforkChannel;

impl AndrewsPitchforkChannel {
    /// Default lookback of pivot 1 (a close).
    pub const DEFAULT_P1_BACK: usize = 45;
    /// Default lookback of pivot 2 (a high).
    pub const DEFAULT_P2_BACK: usize = 30;
    /// Default lookback of pivot 3 (a low).
    pub const DEFAULT_P3_BACK: usize = 15;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a lookback is
    /// 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(p1_back: usize, p2_back: usize, p3_back: usize) -> IndicatorResult<Self> {
        check_period("p1_back", p1_back, 1)?;
        check_period("p2_back", p2_back, 1)?;
        check_period("p3_back", p3_back, 1)?;
        Ok(Self {
            p1_back,
            p2_back,
            p3_back,
            buf: RingBuffer::new(p1_back.max(p2_back).max(p3_back) + 1),
            count: 0,
            median: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Median line (the main output).
    pub fn value(&self) -> f64 {
        self.median
    }

    /// Median line.
    pub fn median(&self) -> f64 {
        self.median
    }

    /// Upper line (through pivot 2).
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower line (through pivot 3).
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(median, upper, lower)`, one value per bar. A bar with a non-finite high, low
    /// or close gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        p1_back: usize,
        p2_back: usize,
        p3_back: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(p1_back, p2_back, p3_back)?;
        let [m, u, l] = columns(bars.iter().map(|b| {
            if Self::usable(b) {
                ind.update_bar(b);
                [ind.median, ind.upper, ind.lower]
            } else {
                [f64::NAN; 3]
            }
        }));
        Ok((m, u, l))
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Default for AndrewsPitchforkChannel {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_P1_BACK, Self::DEFAULT_P2_BACK, Self::DEFAULT_P3_BACK)
            .expect("default parameters are valid")
    }
}

impl Indicator for AndrewsPitchforkChannel {
    fn name(&self) -> &str {
        "APCHANNEL"
    }

    fn initialized(&self) -> bool {
        self.median.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.count = 0;
        self.median = f64::NAN;
        self.upper = f64::NAN;
        self.lower = f64::NAN;
    }
}

impl BarIndicator for AndrewsPitchforkChannel {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        self.buf.push((bar.close, bar.high, bar.low));
        let i = self.count;
        self.count += 1;
        let p1b = self.p1_back.min(i);
        let p2b = self.p2_back.min(i);
        let p3b = self.p3_back.min(i);
        let p1_price = self.buf.get_back(p1b).map_or(f64::NAN, |b| b.0);
        let p2_price = self.buf.get_back(p2b).map_or(f64::NAN, |b| b.1);
        let p3_price = self.buf.get_back(p3b).map_or(f64::NAN, |b| b.2);
        let (p1_time, p2_time, p3_time) = ((i - p1b) as f64, (i - p2b) as f64, (i - p3b) as f64);
        let now = i as f64;

        let mid_time = (p2_time + p3_time) / 2.0;
        let mid_price = (p2_price + p3_price) / 2.0;
        let time_diff = mid_time - p1_time;
        let slope = if time_diff.abs() > 1e-10 { (mid_price - p1_price) / time_diff } else { 0.0 };

        let median = p1_price + slope * (now - p1_time);
        let upper = p2_price + slope * (now - p2_time);
        let lower = p3_price + slope * (now - p3_time);
        if median.abs() > 1e9 || upper.abs() > 1e9 || lower.abs() > 1e9 {
            self.median = f64::NAN;
            self.upper = f64::NAN;
            self.lower = f64::NAN;
        } else {
            self.median = median;
            self.upper = upper;
            self.lower = lower;
        }
    }
}

impl Display for AndrewsPitchforkChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "APCHANNEL({}, {}, {})", self.p1_back, self.p2_back, self.p3_back)
    }
}
