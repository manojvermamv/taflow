use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};

/// Three-bar pivot alert (TTMSCALPER): flags the middle bar of a three-bar swing.
///
/// The previous bar is a pivot high when its high is above the highs of the bars on both
/// sides, and a pivot low when its low is below both neighbouring lows (or, with
/// `use_closes`, the same tests on closes). The pivot is known once the bar after it has
/// closed, so it is reported on that bar: [`pivot_high`](Self::pivot_high) and
/// [`pivot_low`](Self::pivot_low) hold the middle bar's price on the bar that confirms it
/// and NaN on every other bar. (A chart draws the marker one bar back, on the middle bar;
/// shift the outputs back by one bar to get that picture.)
///
/// [`initialized`](Indicator::initialized) is true from the third bar on, when the test
/// first runs. A bar whose high, low or close is not finite is skipped.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ttmscalper`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct ThreeBarPivotAlert {
    use_closes: bool,
    upper: RingBuffer<f64>,
    lower: RingBuffer<f64>,
    pivot_high: f64,
    pivot_low: f64,
    count: usize,
}

/// Short name for [`ThreeBarPivotAlert`].
pub type TTMSCALPER = ThreeBarPivotAlert;

impl ThreeBarPivotAlert {
    /// Default: test highs and lows, not closes.
    pub const DEFAULT_USE_CLOSES: bool = false;

    /// Creates the indicator. `use_closes` tests closes instead of highs and lows. Every
    /// setting is valid, so this never fails; the `Result` keeps the constructor uniform
    /// with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked(use_closes: bool) -> IndicatorResult<Self> {
        Ok(Self {
            use_closes,
            upper: RingBuffer::new(3),
            lower: RingBuffer::new(3),
            pivot_high: f64::NAN,
            pivot_low: f64::NAN,
            count: 0,
        })
    }

    /// The pivot high confirmed on this bar (the previous bar's high or close), else NaN.
    /// The main output.
    pub fn value(&self) -> f64 {
        self.pivot_high
    }

    /// The pivot high confirmed on this bar (the previous bar's high or close), else NaN.
    pub fn pivot_high(&self) -> f64 {
        self.pivot_high
    }

    /// The pivot low confirmed on this bar (the previous bar's low or close), else NaN.
    pub fn pivot_low(&self) -> f64 {
        self.pivot_low
    }

    /// Batch version: returns `(pivot_high, pivot_low)`, one value each per bar, on the
    /// confirming bar. A bar with a non-finite high, low or close gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// None; the `Result` keeps the batch functions uniform.
    pub fn compute_bars(bars: &[Bar], use_closes: bool) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(use_closes)?;
        Ok(bars
            .iter()
            .map(|b| {
                if Self::usable(b) {
                    ind.update_bar(b);
                    (ind.pivot_high, ind.pivot_low)
                } else {
                    (f64::NAN, f64::NAN)
                }
            })
            .unzip())
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Default for ThreeBarPivotAlert {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_USE_CLOSES).expect("no parameters to validate")
    }
}

impl Indicator for ThreeBarPivotAlert {
    fn name(&self) -> &str {
        "TTMSCALPER"
    }

    fn initialized(&self) -> bool {
        self.count >= 3
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.upper.clear();
        self.lower.clear();
        self.pivot_high = f64::NAN;
        self.pivot_low = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for ThreeBarPivotAlert {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        self.count += 1;
        let (up, lo) = if self.use_closes { (bar.close, bar.close) } else { (bar.high, bar.low) };
        self.upper.push(up);
        self.lower.push(lo);
        self.pivot_high = f64::NAN;
        self.pivot_low = f64::NAN;
        if !self.upper.is_full() {
            return;
        }
        let (u0, u1, u2) = (self.upper[2], self.upper[1], self.upper[0]);
        if u1 > u0 && u1 > u2 {
            self.pivot_high = u1;
        }
        let (l0, l1, l2) = (self.lower[2], self.lower[1], self.lower[0]);
        if l1 < l0 && l1 < l2 {
            self.pivot_low = l1;
        }
    }
}

impl Display for ThreeBarPivotAlert {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TTMSCALPER({})", self.use_closes)
    }
}
