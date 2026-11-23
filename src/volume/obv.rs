use std::fmt::Display;
use crate::average::ema::ExponentialMovingAverage;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorResult};

/// On-Balance Volume (OBV) and Smoothed OBV
#[derive(Debug, Clone)]
pub struct OnBalanceVolume {
    obv_value: f64,
    prev_close: Option<f64>,
    smooth_ema: Option<ExponentialMovingAverage>,
    smoothed_value: f64,
    count: usize,
}

impl OnBalanceVolume {
    pub fn new() -> Self {
        Self {
            obv_value: 0.0,
            prev_close: None,
            smooth_ema: None,
            smoothed_value: 0.0,
            count: 0,
        }
    }

    pub fn with_smoothing(smooth_period: usize) -> IndicatorResult<Self> {
        let ema = if smooth_period > 0 {
            Some(ExponentialMovingAverage::new_checked(smooth_period)?)
        } else {
            None
        };
        Ok(Self {
            obv_value: 0.0,
            prev_close: None,
            smooth_ema: ema,
            smoothed_value: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn obv(&self) -> f64 {
        self.obv_value
    }

    #[inline]
    pub fn smoothed(&self) -> f64 {
        self.smoothed_value
    }

    pub fn compute_bars(bars: &[Bar]) -> Vec<f64> {
        let mut obv = Self::new();
        let mut out = Vec::with_capacity(bars.len());
        for bar in bars {
            obv.update_bar(bar);
            out.push(obv.obv());
        }
        out
    }
}

impl Default for OnBalanceVolume {
    fn default() -> Self {
        Self::new()
    }
}

impl Indicator for OnBalanceVolume {
    fn name(&self) -> &str {
        "OnBalanceVolume"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.obv_value = 0.0;
        self.prev_close = None;
        if let Some(ref mut ema) = self.smooth_ema {
            ema.reset();
        }
        self.smoothed_value = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for OnBalanceVolume {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;

        if let Some(prev) = self.prev_close {
            if bar.close > prev {
                self.obv_value += bar.volume;
            } else if bar.close < prev {
                self.obv_value -= bar.volume;
            }
        } else {
            // Standard convention: OBV starts at the first bar's volume.
            self.obv_value = bar.volume;
        }

        self.prev_close = Some(bar.close);

        if let Some(ref mut ema) = self.smooth_ema {
            self.smoothed_value = ema.update_raw(self.obv_value);
        }
    }
}

impl ValueIndicator for OnBalanceVolume {
    fn value(&self) -> f64 {
        self.obv_value
    }

    /// Close-only shortcut: treats `val` as a bar with open = high = low = close = `val`
    /// and volume 1.
    ///
    /// Volume is 1, so the result counts up-closes minus down-closes. Use `update_bar` for
    /// real volume.
    fn update_raw(&mut self, val: f64) -> f64 {
        let bar = Bar::new(val, val, val, val, 1.0);
        self.update_bar(&bar);
        self.obv_value
    }
}

impl Display for OnBalanceVolume {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "OBV(val={:.2})", self.obv_value)
    }
}
