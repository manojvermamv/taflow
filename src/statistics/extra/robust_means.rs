use std::fmt::Display;

use super::shared1::run_slice;
use super::shared2::SortedWindow;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

/// Checks a per-tail percentage `0..=49`.
fn check_pct(name: &'static str, pct: usize) -> IndicatorResult<()> {
    check_range(name, pct as f64, 0.0, 49.0, "must be in 0..=49")
}

/// Trimmed mean moving average: the last `period` values are sorted, the lowest and highest
/// `trim_pct` percent are dropped, and the rest are averaged.
///
/// `period * trim_pct / 100` values (rounded down) are dropped from each tail. A trim of 0
/// is the simple moving average; a high trim approaches the median.
///
/// No warm-up, as in the original: until `period` values exist the window is padded with
/// zeros, so the first outputs are pulled towards 0. The original always reads the close;
/// here the input is whatever value series is fed.
///
/// Ported from mihakralj/pinescript (MIT), indicator `trim`.
///
/// Streaming: O(period) per update (a sorted copy of the window is kept); memory O(period).
#[derive(Debug, Clone)]
pub struct TrimmedMean {
    period: usize,
    trim_pct: usize,
    trim_count: usize,
    keep_count: usize,
    win: SortedWindow,
    count: usize,
    value: f64,
}

/// Short name for [`TrimmedMean`].
pub type TRIM = TrimmedMean;

impl TrimmedMean {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default percentage trimmed from each tail.
    pub const DEFAULT_TRIM_PCT: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD), or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `period` is below 3 or `trim_pct` above 49.
    pub fn new_checked(period: usize, trim_pct: usize) -> IndicatorResult<Self> {
        check_period("period", period, 3)?;
        check_pct("trim_pct", trim_pct)?;
        // trim_pct <= 49 keeps at least one value: 2 * (period * 49 / 100) < period.
        let trim_count = period * trim_pct / 100;
        let mut ind = Self {
            period,
            trim_pct,
            trim_count,
            keep_count: period - 2 * trim_count,
            win: SortedWindow::new(period),
            count: 0,
            value: f64::NAN,
        };
        ind.fill_zeros();
        Ok(ind)
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, trim_pct: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, trim_pct)?, data))
    }

    fn fill_zeros(&mut self) {
        self.win.clear();
        for _ in 0..self.period {
            self.win.push(0.0);
        }
    }
}

impl Default for TrimmedMean {
    /// Settings: period 20, trim 10 percent.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_TRIM_PCT).expect("default parameters are valid")
    }
}

impl Indicator for TrimmedMean {
    fn name(&self) -> &str {
        "TRIM"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.fill_zeros();
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for TrimmedMean {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.win.push(x);
        self.count += 1;
        let kept = &self.win.sorted()[self.trim_count..self.trim_count + self.keep_count];
        self.value = kept.iter().sum::<f64>() / self.keep_count as f64;
        self.value
    }
}

impl MovingAverage for TrimmedMean {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for TrimmedMean {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TRIM({}, {})", self.period, self.trim_pct)
    }
}

/// Winsorized mean moving average: the last `period` values are sorted, the lowest and
/// highest `win_pct` percent are replaced by the nearest value kept, and the whole window
/// is averaged.
///
/// `period * win_pct / 100` values (rounded down) are pulled in at each tail. Outliers lose
/// their pull while the sample keeps its size; 0 is the simple moving average.
///
/// Warm-up: NaN until the window is full (`period` values). The original always reads the
/// close; here the input is whatever value series is fed.
///
/// Ported from mihakralj/pinescript (MIT), indicator `wins`.
///
/// Streaming: O(period) per update (a sorted copy of the window is kept); memory O(period).
#[derive(Debug, Clone)]
pub struct WinsorizedMean {
    period: usize,
    win_pct: usize,
    win_count: usize,
    win: SortedWindow,
    count: usize,
    value: f64,
}

/// Short name for [`WinsorizedMean`].
pub type WINS = WinsorizedMean;

impl WinsorizedMean {
    /// Default window length.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default percentage winsorized at each tail.
    pub const DEFAULT_WIN_PCT: usize = 10;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD), or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `period` is below 3 or `win_pct` above 49.
    pub fn new_checked(period: usize, win_pct: usize) -> IndicatorResult<Self> {
        check_period("period", period, 3)?;
        check_pct("win_pct", win_pct)?;
        // With win_pct <= 49 this never exceeds (period - 1) / 2.
        let win_count = period * win_pct / 100;
        Ok(Self { period, win_pct, win_count, win: SortedWindow::new(period), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, win_pct: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, win_pct)?, data))
    }
}

impl Default for WinsorizedMean {
    /// Settings: period 20, winsorize 10 percent.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_WIN_PCT).expect("default parameters are valid")
    }
}

impl Indicator for WinsorizedMean {
    fn name(&self) -> &str {
        "WINS"
    }

    fn initialized(&self) -> bool {
        !self.value.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.win.clear();
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for WinsorizedMean {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.win.push(x);
        self.count += 1;
        if !self.win.is_full() {
            return self.value;
        }
        let s = self.win.sorted();
        let (w, p) = (self.win_count, self.period);
        let (lower, upper) = (s[w], s[p - 1 - w]);
        let sum: f64 = s
            .iter()
            .enumerate()
            .map(|(j, &v)| if j < w { lower } else if j >= p - w { upper } else { v })
            .sum();
        self.value = sum / p as f64;
        self.value
    }
}

impl MovingAverage for WinsorizedMean {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for WinsorizedMean {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WINS({}, {})", self.period, self.win_pct)
    }
}
