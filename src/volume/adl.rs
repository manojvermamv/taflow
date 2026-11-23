use std::fmt::Display;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::Bar;

/// Accumulation/Distribution Line (ADL)
#[derive(Debug, Clone)]
pub struct AccumulationDistributionLine {
    value: f64,
    count: usize,
}

impl AccumulationDistributionLine {
    pub fn new() -> Self {
        Self {
            value: 0.0,
            count: 0,
        }
    }

    pub fn compute_bars(bars: &[Bar]) -> Vec<f64> {
        let mut adl = Self::new();
        let mut out = Vec::with_capacity(bars.len());
        for bar in bars {
            adl.update_bar(bar);
            out.push(adl.value());
        }
        out
    }
}

impl Default for AccumulationDistributionLine {
    fn default() -> Self {
        Self::new()
    }
}

impl Indicator for AccumulationDistributionLine {
    fn name(&self) -> &str {
        "AccumulationDistributionLine"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.value = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for AccumulationDistributionLine {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;
        let hl = bar.high - bar.low;
        let clv = if hl > 1e-12 {
            ((bar.close - bar.low) - (bar.high - bar.close)) / hl
        } else {
            0.0
        };
        self.value += clv * bar.volume;
    }
}

impl ValueIndicator for AccumulationDistributionLine {
    fn value(&self) -> f64 {
        self.value
    }

    /// Close-only shortcut: treats `val` as a bar with open = high = low = close = `val`
    /// and volume 1.
    ///
    /// High = low, so the money-flow multiplier is 0 and the line stays flat. Not meaningful:
    /// use `update_bar`.
    fn update_raw(&mut self, val: f64) -> f64 {
        let bar = Bar::new(val, val, val, val, 1.0);
        self.update_bar(&bar);
        self.value
    }
}

impl Display for AccumulationDistributionLine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ADL(val={:.2})", self.value)
    }
}
