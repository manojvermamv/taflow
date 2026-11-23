use std::fmt::Display;

use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Parabolic stop and reverse with a separate start and step for the acceleration factor,
/// split by side (PSAR_SR).
///
/// The first bar starts long if it closed above its open (stop at its low, extreme at its
/// high), else short (stop at its high, extreme at its low). Each later bar moves the stop
/// `af * (extreme - stop)` towards the extreme, then caps it at the lows (long) or highs
/// (short) of the previous two bars. If the bar trades through the capped stop the side
/// flips: the stop jumps to the old extreme, the extreme becomes this bar's low or high and
/// `af` restarts at `af_start`. Otherwise a new extreme raises `af` by `af_increment` up to
/// `af_max`.
///
/// Outputs: [`sar`](Self::sar) (the stop, from the first bar on), [`above`](Self::above)
/// (the stop where it is above the close, else NaN) and [`below`](Self::below) (where it is
/// below the close, else NaN); both are NaN when the stop equals the close.
///
/// This differs from [`ParabolicSar`](crate::trend::ParabolicSar), which uses one value for
/// the start and the step, always starts long, caps against the current and previous bar,
/// and starts on the second bar.
///
/// A bar whose open, high, low or close is not finite is skipped.
///
/// Ported from mihakralj/pinescript (MIT), indicator `psar`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct ParabolicStopAndReverse {
    af_start: f64,
    af_increment: f64,
    af_max: f64,
    is_long: bool,
    sar: f64,
    ep: f64,
    af: f64,
    /// Low and high of the previous bar and of the bar before it.
    prev1: (f64, f64),
    prev2: (f64, f64),
    close: f64,
    count: usize,
}

/// Short name for [`ParabolicStopAndReverse`].
#[allow(non_camel_case_types)]
pub type PSAR_SR = ParabolicStopAndReverse;

impl ParabolicStopAndReverse {
    /// Default starting acceleration factor.
    pub const DEFAULT_AF_START: f64 = 0.02;
    /// Default acceleration step.
    pub const DEFAULT_AF_INCREMENT: f64 = 0.02;
    /// Default maximum acceleration factor.
    pub const DEFAULT_AF_MAX: f64 = 0.2;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if any
    /// factor is not finite or outside 0.001..=1, or `af_max` is below `af_start`.
    pub fn new_checked(af_start: f64, af_increment: f64, af_max: f64) -> IndicatorResult<Self> {
        for (name, v) in [("af_start", af_start), ("af_increment", af_increment), ("af_max", af_max)] {
            if !(v.is_finite() && (0.001..=1.0).contains(&v)) {
                return Err(IndicatorError::InvalidParameter { name, value: v, reason: "must be in 0.001..=1" });
            }
        }
        if af_max < af_start {
            return Err(IndicatorError::InvalidParameter { name: "af_max", value: af_max, reason: "must be >= af_start" });
        }
        Ok(Self {
            af_start,
            af_increment,
            af_max,
            is_long: true,
            sar: f64::NAN,
            ep: f64::NAN,
            af: af_start,
            prev1: (f64::NAN, f64::NAN),
            prev2: (f64::NAN, f64::NAN),
            close: f64::NAN,
            count: 0,
        })
    }

    /// The stop (the main output; NaN before the first bar).
    pub fn value(&self) -> f64 {
        self.sar
    }

    /// The stop (NaN before the first bar).
    pub fn sar(&self) -> f64 {
        self.sar
    }

    /// True while the stop trails a long position (below price).
    pub fn is_long(&self) -> bool {
        self.is_long
    }

    /// The stop where it is above the last close, else NaN.
    pub fn above(&self) -> f64 {
        if self.sar > self.close { self.sar } else { f64::NAN }
    }

    /// The stop where it is below the last close, else NaN.
    pub fn below(&self) -> f64 {
        if self.sar < self.close { self.sar } else { f64::NAN }
    }

    /// Batch version: returns `(above, below)`, one value each per bar. A bar with a
    /// non-finite open, high, low or close gives NaN at that position and does not change
    /// the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], af_start: f64, af_increment: f64, af_max: f64) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(af_start, af_increment, af_max)?;
        Ok(bars
            .iter()
            .map(|b| {
                if Self::usable(b) {
                    ind.update_bar(b);
                    (ind.above(), ind.below())
                } else {
                    (f64::NAN, f64::NAN)
                }
            })
            .unzip())
    }

    fn usable(bar: &Bar) -> bool {
        bar.open.is_finite() && bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Default for ParabolicStopAndReverse {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_AF_START, Self::DEFAULT_AF_INCREMENT, Self::DEFAULT_AF_MAX)
            .expect("default parameters are valid")
    }
}

impl Indicator for ParabolicStopAndReverse {
    fn name(&self) -> &str {
        "PSAR_SR"
    }

    fn initialized(&self) -> bool {
        !self.sar.is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.af_start, self.af_increment, self.af_max).expect("parameters were validated");
    }
}

impl BarIndicator for ParabolicStopAndReverse {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        if self.count == 0 {
            self.is_long = bar.close > bar.open;
            self.sar = if self.is_long { bar.low } else { bar.high };
            self.ep = if self.is_long { bar.high } else { bar.low };
            self.af = self.af_start;
        } else {
            let mut new_sar = self.sar + self.af * (self.ep - self.sar);
            if self.is_long {
                new_sar = new_sar.min(self.prev1.0);
                if self.count > 1 {
                    new_sar = new_sar.min(self.prev2.0);
                }
                if bar.low < new_sar {
                    self.is_long = false;
                    new_sar = self.ep;
                    self.ep = bar.low;
                    self.af = self.af_start;
                } else if bar.high > self.ep {
                    self.ep = bar.high;
                    self.af = (self.af + self.af_increment).min(self.af_max);
                }
            } else {
                new_sar = new_sar.max(self.prev1.1);
                if self.count > 1 {
                    new_sar = new_sar.max(self.prev2.1);
                }
                if bar.high > new_sar {
                    self.is_long = true;
                    new_sar = self.ep;
                    self.ep = bar.high;
                    self.af = self.af_start;
                } else if bar.low < self.ep {
                    self.ep = bar.low;
                    self.af = (self.af + self.af_increment).min(self.af_max);
                }
            }
            self.sar = new_sar;
        }
        self.prev2 = self.prev1;
        self.prev1 = (bar.low, bar.high);
        self.close = bar.close;
        self.count += 1;
    }
}

impl Display for ParabolicStopAndReverse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PSAR_SR({}, {}, {})", self.af_start, self.af_increment, self.af_max)
    }
}
