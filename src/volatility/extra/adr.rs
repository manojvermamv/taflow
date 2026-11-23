use std::fmt::Display;

use super::common::{collect, WilderCompensated, WindowSums};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Smoothing used by [`AverageDailyRange`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdrSmoothing {
    /// Mean of the ranges held (fewer than `length` during warm-up).
    #[default]
    Sma,
    /// Wilder smoothing (`alpha = 1 / length`) with a bias-corrected warm-up.
    Ema,
    /// Linear weights `length` (newest) down to 1 over the fixed divisor
    /// `length * (length + 1) / 2`; missing early bars count as 0.
    Wma,
}

/// Average Daily Range (ADR).
///
/// The plain bar range `high - low` (no gap component, unlike true range), smoothed by an
/// SMA, a bias-corrected Wilder EMA or a WMA ([`AdrSmoothing`]). Each bar is one "day": no
/// calendar grouping is done.
///
/// Warm-up: there is a value from the first bar on. The SMA averages the ranges seen so
/// far; the EMA divides the zero-started average by `1 - (1 - 1/length)^n` while that is
/// above `1e-10`; the WMA uses the fixed divisor, so its first values ramp up from below.
///
/// Ported from mihakralj/pinescript (MIT), indicator `adr`.
///
/// Streaming: O(1) per update for SMA and EMA, O(length) for WMA (window scan); memory
/// O(length).
#[derive(Debug, Clone)]
pub struct AverageDailyRange {
    length: usize,
    method: AdrSmoothing,
    sums: WindowSums,
    ema: WilderCompensated,
    ranges: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`AverageDailyRange`].
pub type ADR = AverageDailyRange;

impl AverageDailyRange {
    /// Default length.
    pub const DEFAULT_LENGTH: usize = 14;
    /// Largest length the source accepts.
    pub const MAX_LENGTH: usize = 500;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`Self::MAX_LENGTH`] (500).
    pub fn new_checked(length: usize, method: AdrSmoothing) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        if length > Self::MAX_LENGTH {
            return Err(IndicatorError::InvalidPeriod { period: length, max: Self::MAX_LENGTH });
        }
        Ok(Self {
            length,
            method,
            sums: WindowSums::new(length),
            ema: WilderCompensated::new(length),
            ranges: RingBuffer::new(length),
            count: 0,
            value: f64::NAN,
        })
    }

    /// Current value (NaN before the first bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// A bar with a non-finite high or low gives NaN at that position and does not change
    /// the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], length: usize, method: AdrSmoothing) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(length, method)?;
        let [out] = collect(bars.iter().map(|b| {
            Self::usable(b).then(|| {
                ind.update_bar(b);
                [ind.value]
            })
        }));
        Ok(out)
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite()
    }
}

impl Default for AverageDailyRange {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, AdrSmoothing::Sma).expect("default parameters are valid")
    }
}

impl Indicator for AverageDailyRange {
    fn name(&self) -> &str {
        "ADR"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.sums.reset();
        self.ema.reset();
        self.ranges.clear();
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl BarIndicator for AverageDailyRange {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let range = bar.high - bar.low;
        self.count += 1;
        self.value = match self.method {
            AdrSmoothing::Sma => {
                self.sums.push(range);
                self.sums.sum() / self.sums.len() as f64
            }
            AdrSmoothing::Ema => self.ema.update(range),
            AdrSmoothing::Wma => {
                self.ranges.push(range);
                let len = self.length as f64;
                let divisor = len * (len + 1.0) / 2.0;
                let mut wsum = 0.0;
                let mut weight = len;
                for k in 0..self.length {
                    let r = if k < self.ranges.len() { self.ranges[k] } else { 0.0 };
                    wsum += r * weight;
                    weight -= 1.0;
                }
                wsum / divisor
            }
        };
    }
}

impl Display for AverageDailyRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ADR({}, {:?})", self.length, self.method)
    }
}
