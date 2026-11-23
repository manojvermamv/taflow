use std::fmt::Display;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Parabolic Stop and Reverse (PSAR)
#[derive(Debug, Clone)]
pub struct ParabolicSar {
    af_step: f64,
    af_max: f64,
    af: f64,
    ep: f64,
    sar: f64,
    is_long: bool,
    prev_high: f64,
    prev_low: f64,
    count: usize,
}

impl ParabolicSar {
    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(af_step: f64, af_max: f64) -> Self {
        Self::new_checked(af_step, af_max).expect("Invalid PSAR parameters")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(af_step: f64, af_max: f64) -> IndicatorResult<Self> {
        if af_step <= 0.0 || af_max <= 0.0 || af_step > af_max {
            return Err(IndicatorError::InvalidParameter {
                name: "af_step",
                value: af_step,
                reason: "0 < af_step <= af_max required",
            });
        }
        Ok(Self {
            af_step,
            af_max,
            af: af_step,
            ep: 0.0,
            sar: 0.0,
            is_long: true,
            prev_high: 0.0,
            prev_low: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn sar(&self) -> f64 {
        self.sar
    }

    #[inline]
    pub fn is_long(&self) -> bool {
        self.is_long
    }

    pub fn compute_bars(bars: &[Bar], af_step: f64, af_max: f64) -> IndicatorResult<Vec<f64>> {
        let mut psar = Self::new_checked(af_step, af_max)?;
        let mut out = Vec::with_capacity(bars.len());
        for bar in bars {
            psar.update_bar(bar);
            out.push(if psar.initialized() { psar.sar() } else { f64::NAN });
        }
        Ok(out)
    }
}

impl Indicator for ParabolicSar {
    fn name(&self) -> &str {
        "ParabolicSar"
    }

    fn initialized(&self) -> bool {
        self.count >= 2
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.af = self.af_step;
        self.ep = 0.0;
        self.sar = 0.0;
        self.is_long = true;
        self.prev_high = 0.0;
        self.prev_low = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for ParabolicSar {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;

        if self.count == 1 {
            self.prev_high = bar.high;
            self.prev_low = bar.low;
            self.is_long = true;
            self.sar = bar.low;
            self.ep = bar.high;
            self.af = self.af_step;
            return;
        }

        let mut next_sar = self.sar + self.af * (self.ep - self.sar);

        if self.is_long {
            if next_sar > bar.low || next_sar > self.prev_low {
                next_sar = self.sar.min(self.prev_low).min(bar.low);
            }

            if bar.low < next_sar {
                // Reversal to short
                self.is_long = false;
                self.sar = self.ep.max(bar.high);
                self.ep = bar.low;
                self.af = self.af_step;
            } else {
                self.sar = next_sar;
                if bar.high > self.ep {
                    self.ep = bar.high;
                    self.af = (self.af + self.af_step).min(self.af_max);
                }
            }
        } else {
            if next_sar < bar.high || next_sar < self.prev_high {
                next_sar = self.sar.max(self.prev_high).max(bar.high);
            }

            if bar.high > next_sar {
                // Reversal to long
                self.is_long = true;
                self.sar = self.ep.min(bar.low);
                self.ep = bar.high;
                self.af = self.af_step;
            } else {
                self.sar = next_sar;
                if bar.low < self.ep {
                    self.ep = bar.low;
                    self.af = (self.af + self.af_step).min(self.af_max);
                }
            }
        }

        self.prev_high = bar.high;
        self.prev_low = bar.low;
    }
}

impl ValueIndicator for ParabolicSar {
    fn value(&self) -> f64 {
        self.sar
    }

    /// Close-only shortcut: treats `val` as a bar with open = high = low = close = `val`
    /// and volume 1.
    ///
    /// Gives a close-only SAR (extremes are tracked on closes). Use `update_bar` for the
    /// standard high/low SAR.
    fn update_raw(&mut self, val: f64) -> f64 {
        let bar = Bar::new(val, val, val, val, 1.0);
        self.update_bar(&bar);
        self.sar
    }
}

impl Display for ParabolicSar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PSAR(step={}, max={}) = {:.4}",
            self.af_step, self.af_max, self.sar
        )
    }
}
