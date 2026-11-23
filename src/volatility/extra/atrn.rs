use std::fmt::Display;

use super::common::{collect, MonotonicExtreme, WilderCompensated};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::{check_period, MAX_PERIOD};

/// Average True Range Normalized (ATRN): where the current ATR sits between its lowest and
/// highest value of the last `10 * length` bars, from 0 to 1.
///
/// The ATR is a Wilder average (`alpha = 1 / length`) of the true range, started from 0
/// and divided by `1 - (1 - alpha)^n` while that is above `1e-10`. The first bar uses its
/// own close as the previous close. Output: `(atr - min) / (max - min)` over the window
/// (which grows until it holds `10 * length` bars), or 0.5 when `max == min`.
///
/// This is not taflow's NATR (ATR as a percentage of the close); see
/// [`AverageTrueRange::natr`](crate::volatility::AverageTrueRange::natr).
///
/// Warm-up: a value from the first bar on (0.5 there).
///
/// Ported from mihakralj/pinescript (MIT), indicator `atrn`.
///
/// Streaming: O(1) amortised per update (monotonic queues); memory O(10 * length).
#[derive(Debug, Clone)]
pub struct AverageTrueRangeNormalized {
    length: usize,
    rma: WilderCompensated,
    prev_close: f64,
    max: MonotonicExtreme,
    min: MonotonicExtreme,
    atr: f64,
    count: usize,
    value: f64,
}

/// Short name for [`AverageTrueRangeNormalized`].
pub type ATRN = AverageTrueRangeNormalized;

impl AverageTrueRangeNormalized {
    /// Default ATR length.
    pub const DEFAULT_LENGTH: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`] / 10.
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        if length > MAX_PERIOD / 10 {
            return Err(crate::core::types::IndicatorError::InvalidPeriod { period: length, max: MAX_PERIOD / 10 });
        }
        Ok(Self {
            length,
            rma: WilderCompensated::new(length),
            prev_close: f64::NAN,
            max: MonotonicExtreme::new(10 * length, true),
            min: MonotonicExtreme::new(10 * length, false),
            atr: f64::NAN,
            count: 0,
            value: f64::NAN,
        })
    }

    /// Normalised ATR (the main output, 0..=1).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// The bias-corrected ATR that is normalised.
    pub fn atr(&self) -> f64 {
        self.atr
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// A bar with a non-finite high, low or close gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], length: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(length)?;
        let [out] = collect(bars.iter().map(|b| {
            Self::usable(b).then(|| {
                ind.update_bar(b);
                [ind.value]
            })
        }));
        Ok(out)
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Default for AverageTrueRangeNormalized {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for AverageTrueRangeNormalized {
    fn name(&self) -> &str {
        "ATRN"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.rma.reset();
        self.prev_close = f64::NAN;
        self.max.reset();
        self.min.reset();
        self.atr = f64::NAN;
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl BarIndicator for AverageTrueRangeNormalized {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        if !self.prev_close.is_finite() {
            self.prev_close = bar.close;
        }
        let tr = (bar.high - bar.low).max((bar.high - self.prev_close).abs()).max((bar.low - self.prev_close).abs());
        self.prev_close = bar.close;
        self.count += 1;
        let atr = self.rma.update(tr);
        self.atr = atr;
        let hi = self.max.push(atr);
        let lo = self.min.push(atr);
        self.value = if lo < hi { (atr - lo) / (hi - lo) } else { 0.5 };
    }
}

impl Display for AverageTrueRangeNormalized {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ATRN({})", self.length)
    }
}
