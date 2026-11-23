use std::fmt::Display;

use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};

/// Heikin-Ashi candles (HA): smoothed synthetic bars.
///
/// `close = (open + high + low + close) / 4` of the real bar;
/// `open = (previous HA open + previous HA close) / 2`, or `(open + close) / 2` of the
/// real bar on the first bar; `high = max(high, HA open, HA close)` and
/// `low = min(low, HA open, HA close)`. There is a candle from the first bar on.
/// [`value`](Self::value) is the HA close.
///
/// A bar whose open, high, low or close is not finite is skipped.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ha`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct HeikinAshi {
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    count: usize,
}

/// Short name for [`HeikinAshi`].
pub type HA = HeikinAshi;

impl HeikinAshi {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { open: f64::NAN, high: f64::NAN, low: f64::NAN, close: f64::NAN, count: 0 })
    }

    /// The HA close (the main output; NaN before the first bar).
    pub fn value(&self) -> f64 {
        self.close
    }

    /// The HA open.
    pub fn open(&self) -> f64 {
        self.open
    }

    /// The HA high.
    pub fn high(&self) -> f64 {
        self.high
    }

    /// The HA low.
    pub fn low(&self) -> f64 {
        self.low
    }

    /// The HA close.
    pub fn close(&self) -> f64 {
        self.close
    }

    /// Batch version: returns `(open, high, low, close)`, one value each per bar. A bar with
    /// a non-finite open, high, low or close gives NaN at that position and does not change
    /// the state.
    ///
    /// # Errors
    /// None; the `Result` keeps the batch functions uniform.
    #[allow(clippy::type_complexity)]
    pub fn compute_bars(bars: &[Bar]) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked()?;
        let n = bars.len();
        let (mut o, mut h, mut l, mut c) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for b in bars {
            let row = if Self::usable(b) {
                ind.update_bar(b);
                [ind.open, ind.high, ind.low, ind.close]
            } else {
                [f64::NAN; 4]
            };
            o.push(row[0]);
            h.push(row[1]);
            l.push(row[2]);
            c.push(row[3]);
        }
        Ok((o, h, l, c))
    }

    fn usable(bar: &Bar) -> bool {
        bar.open.is_finite() && bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }
}

impl Default for HeikinAshi {
    fn default() -> Self {
        Self::new_checked().expect("no parameters to validate")
    }
}

impl Indicator for HeikinAshi {
    fn name(&self) -> &str {
        "HA"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

impl BarIndicator for HeikinAshi {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let close = (bar.open + bar.high + bar.low + bar.close) * 0.25;
        let open = if self.count > 0 { (self.open + self.close) * 0.5 } else { (bar.open + bar.close) * 0.5 };
        self.high = bar.high.max(open).max(close);
        self.low = bar.low.min(open).min(close);
        self.open = open;
        self.close = close;
        self.count += 1;
    }
}

impl Display for HeikinAshi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HA")
    }
}
