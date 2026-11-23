use std::fmt::Display;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::Bar;

/// Volume Weighted Average Price (VWAP)
#[derive(Debug, Clone)]
pub struct VolumeWeightedAveragePrice {
    cum_pv: f64,
    cum_vol: f64,
    value: f64,
    count: usize,
}

impl VolumeWeightedAveragePrice {
    pub fn new() -> Self {
        Self {
            cum_pv: 0.0,
            cum_vol: 0.0,
            value: 0.0,
            count: 0,
        }
    }

    pub fn compute_bars(bars: &[Bar]) -> Vec<f64> {
        let mut vwap = Self::new();
        let mut out = Vec::with_capacity(bars.len());
        for bar in bars {
            vwap.update_bar(bar);
            out.push(vwap.value());
        }
        out
    }
}

impl Default for VolumeWeightedAveragePrice {
    fn default() -> Self {
        Self::new()
    }
}

impl Indicator for VolumeWeightedAveragePrice {
    fn name(&self) -> &str {
        "VolumeWeightedAveragePrice"
    }

    fn initialized(&self) -> bool {
        self.count > 0 && self.cum_vol > 0.0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.cum_pv = 0.0;
        self.cum_vol = 0.0;
        self.value = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for VolumeWeightedAveragePrice {
    fn update_bar(&mut self, bar: &Bar) {
        let typical_price = bar.hlc3();
        let vol = bar.volume.max(0.0);
        self.cum_pv += typical_price * vol;
        self.cum_vol += vol;
        self.count += 1;

        self.value = if self.cum_vol > 0.0 {
            self.cum_pv / self.cum_vol
        } else {
            typical_price
        };
    }
}

impl ValueIndicator for VolumeWeightedAveragePrice {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, val: f64) -> f64 {
        self.cum_pv += val;
        self.cum_vol += 1.0;
        self.count += 1;
        self.value = self.cum_pv / self.cum_vol;
        self.value
    }
}

impl Display for VolumeWeightedAveragePrice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VWAP(val={:.4})", self.value)
    }
}
