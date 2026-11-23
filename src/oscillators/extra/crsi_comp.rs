use std::fmt::Display;

use super::shared1::{check_max, run_values, CompensatedRsi};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Connors RSI with bias-corrected RSIs and a previous-values percent rank (CRSI_COMP).
///
/// The mean of three parts, clamped to `[0, 100]`:
/// - a Wilder RSI of the price over `rsi_period`;
/// - a Wilder RSI over `streak_period` of the up/down streak (consecutive rises count
///   1, 2, 3, ..., consecutive falls -1, -2, ..., an unchanged price resets it to 0);
/// - the percent rank of the one-bar rate of change: the share of the previous
///   `rank_period` rates of change that are strictly smaller, times 100 (50 on the first
///   price, which has no earlier values).
///
/// Both RSIs start their averages at zero and divide them by `1 - beta^n` until `beta^n`
/// falls to `1e-10`; each gives 50 on its first input.
///
/// This differs from taflow's [`CRSI`](crate::oscillators::CRSI), whose percent rank also
/// counts the current value in its window and whose RSIs use the SMA-seeded warm-up.
///
/// No warm-up: there is a value from the first price on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `crsi`.
///
/// Streaming: scans the rank window (O(rank_period) per update); memory O(rank_period).
#[derive(Debug, Clone)]
pub struct ConnorsRsiCompensated {
    rsi_period: usize,
    streak_period: usize,
    rank_period: usize,
    price_rsi: CompensatedRsi,
    streak_rsi: CompensatedRsi,
    prev: f64,
    streak: f64,
    rocs: RingBuffer<f64>,
    count: usize,
    value: f64,
}

/// Short name for [`ConnorsRsiCompensated`].
#[allow(non_camel_case_types)]
pub type CRSI_COMP = ConnorsRsiCompensated;

impl ConnorsRsiCompensated {
    /// Default price RSI period.
    pub const DEFAULT_RSI_PERIOD: usize = 3;
    /// Default streak RSI period.
    pub const DEFAULT_STREAK_PERIOD: usize = 2;
    /// Default percent-rank lookback.
    pub const DEFAULT_RANK_PERIOD: usize = 100;
    /// Largest accepted RSI or streak period.
    pub const MAX_RSI_PERIOD: usize = 500;
    /// Largest accepted percent-rank lookback.
    pub const MAX_RANK_PERIOD: usize = 1000;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0,
    /// `rsi_period` or `streak_period` is above [`Self::MAX_RSI_PERIOD`], or `rank_period`
    /// is above [`Self::MAX_RANK_PERIOD`].
    pub fn new_checked(rsi_period: usize, streak_period: usize, rank_period: usize) -> IndicatorResult<Self> {
        check_period("rsi_period", rsi_period, 1)?;
        check_max(rsi_period, Self::MAX_RSI_PERIOD)?;
        check_period("streak_period", streak_period, 1)?;
        check_max(streak_period, Self::MAX_RSI_PERIOD)?;
        check_period("rank_period", rank_period, 1)?;
        check_max(rank_period, Self::MAX_RANK_PERIOD)?;
        Ok(Self {
            rsi_period,
            streak_period,
            rank_period,
            price_rsi: CompensatedRsi::new(),
            streak_rsi: CompensatedRsi::new(),
            prev: f64::NAN,
            streak: 0.0,
            rocs: RingBuffer::new(rank_period),
            count: 0,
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
    pub fn compute_slice(data: &[f64], rsi_period: usize, streak_period: usize, rank_period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(rsi_period, streak_period, rank_period)?, data))
    }
}

impl Default for ConnorsRsiCompensated {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_RSI_PERIOD, Self::DEFAULT_STREAK_PERIOD, Self::DEFAULT_RANK_PERIOD)
            .expect("default parameters are valid")
    }
}

impl Indicator for ConnorsRsiCompensated {
    fn name(&self) -> &str {
        "CRSI_COMP"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.price_rsi = CompensatedRsi::new();
        self.streak_rsi = CompensatedRsi::new();
        self.prev = f64::NAN;
        self.streak = 0.0;
        self.rocs.clear();
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for ConnorsRsiCompensated {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.count += 1;
        let p_rsi = self.price_rsi.update(x, self.rsi_period as f64);
        let prev = self.prev;
        self.streak = if prev.is_nan() {
            0.0
        } else if x > prev {
            if self.streak >= 0.0 { self.streak + 1.0 } else { 1.0 }
        } else if x < prev {
            if self.streak <= 0.0 { self.streak - 1.0 } else { -1.0 }
        } else {
            0.0
        };
        let s_rsi = self.streak_rsi.update(self.streak, self.streak_period as f64);
        let roc = if prev.is_finite() && prev != 0.0 { ((x - prev) / prev) * 100.0 } else { 0.0 };
        self.prev = x;
        let n = self.rocs.len();
        let less = self.rocs.iter().filter(|&r| r < roc).count();
        let rank = if n > 0 { (less as f64 / n as f64) * 100.0 } else { 50.0 };
        self.rocs.push(roc);
        self.value = ((p_rsi + s_rsi + rank) / 3.0).clamp(0.0, 100.0);
        self.value
    }
}

impl Display for ConnorsRsiCompensated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CRSI_COMP({}, {}, {})", self.rsi_period, self.streak_period, self.rank_period)
    }
}
