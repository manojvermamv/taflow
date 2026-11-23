use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::volatility::atr::AverageTrueRange;

// =========================================================================
// 1. ICT Displacement Candles
// =========================================================================

#[derive(Debug, Clone)]
pub struct IctDisplacementCandles {
    pub atr_period: usize,
    pub multiplier: f64,
    pub is_bullish_displacement: bool,
    pub is_bearish_displacement: bool,
    pub count: usize,
    pub initialized: bool,
    atr: AverageTrueRange,
}

impl IctDisplacementCandles {
    /// ATR lookback.
    pub const DEFAULT_ATR_PERIOD: usize = 14;
    /// Body must exceed this many ATRs.
    pub const DEFAULT_MULTIPLIER: f64 = 1.5;

    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `atr_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `multiplier` is not finite or not > 0 (NaN included).
    pub fn new_checked(atr_period: usize, multiplier: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("atr_period", atr_period, 1)?;
        crate::core::validate::check_positive("multiplier", multiplier)?;
        Self::new(atr_period, multiplier)
    }

    /// Creates the indicator (lenient, kept for compatibility).
    ///
    /// # Fallbacks
    /// - `multiplier <= 0` is replaced by `1.5`.
    ///
    /// NaN is not caught by these fallbacks. Use [`Self::new_checked`] to get an error
    /// for invalid input instead.
    ///
    /// # Errors
    /// Returns an error if a period is invalid for this indicator.
    pub fn new(atr_period: usize, multiplier: f64) -> IndicatorResult<Self> {
        let m = if multiplier <= 0.0 { 1.5 } else { multiplier };
        Ok(Self {
            atr_period,
            multiplier: m,
            is_bullish_displacement: false,
            is_bearish_displacement: false,
            count: 0,
            initialized: false,
            atr: AverageTrueRange::new_checked(atr_period)?,
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> (bool, bool) {
        self.atr.update_bar(bar);
        let atr_val = self.atr.value();
        self.count += 1;

        if self.atr.initialized() {
            self.initialized = true;
            let body = (bar.close - bar.open).abs();
            let threshold = self.multiplier * atr_val;

            if body >= threshold {
                if bar.close > bar.open {
                    self.is_bullish_displacement = true;
                    self.is_bearish_displacement = false;
                } else {
                    self.is_bullish_displacement = false;
                    self.is_bearish_displacement = true;
                }
            } else {
                self.is_bullish_displacement = false;
                self.is_bearish_displacement = false;
            }
        } else {
            self.is_bullish_displacement = false;
            self.is_bearish_displacement = false;
        }

        (self.is_bullish_displacement, self.is_bearish_displacement)
    }
}

impl Display for IctDisplacementCandles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "IctDisplacement(atr={}, mult={:.1})",
            self.atr_period, self.multiplier
        )
    }
}

impl Indicator for IctDisplacementCandles {
    fn name(&self) -> &str {
        "IctDisplacementCandles"
    }
    fn initialized(&self) -> bool {
        self.initialized
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.is_bullish_displacement = false;
        self.is_bearish_displacement = false;
        self.count = 0;
        self.initialized = false;
        self.atr.reset();
    }
}

impl BarIndicator for IctDisplacementCandles {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_bar(bar);
    }
}

// =========================================================================
// 2. ICT Fair Value Gap (FVG)
// =========================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FairValueGapInfo {
    pub is_bullish_fvg: bool,
    pub is_bearish_fvg: bool,
    pub top: f64,
    pub bottom: f64,
}

#[derive(Debug, Clone)]
pub struct IctFairValueGap {
    pub current_gap: FairValueGapInfo,
    pub count: usize,
    pub initialized: bool,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
}

impl IctFairValueGap {
    pub fn new() -> IndicatorResult<Self> {
        Ok(Self {
            current_gap: FairValueGapInfo {
                is_bullish_fvg: false,
                is_bearish_fvg: false,
                top: f64::NAN,
                bottom: f64::NAN,
            },
            count: 0,
            initialized: false,
            highs: RingBuffer::new(3),
            lows: RingBuffer::new(3),
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> FairValueGapInfo {
        self.highs.push(bar.high);
        self.lows.push(bar.low);
        self.count += 1;

        if self.highs.is_full() {
            self.initialized = true;
            // highs[0] is current bar t
            // highs[2] is bar t-2
            let bar_0_low = self.lows[0];
            let bar_0_high = self.highs[0];
            let bar_2_high = self.highs[2];
            let bar_2_low = self.lows[2];

            // Bullish FVG: Bar 2 High < Bar 0 Low
            if bar_0_low > bar_2_high {
                self.current_gap = FairValueGapInfo {
                    is_bullish_fvg: true,
                    is_bearish_fvg: false,
                    top: bar_0_low,
                    bottom: bar_2_high,
                };
            }
            // Bearish FVG: Bar 0 High < Bar 2 Low
            else if bar_0_high < bar_2_low {
                self.current_gap = FairValueGapInfo {
                    is_bullish_fvg: false,
                    is_bearish_fvg: true,
                    top: bar_2_low,
                    bottom: bar_0_high,
                };
            } else {
                self.current_gap = FairValueGapInfo {
                    is_bullish_fvg: false,
                    is_bearish_fvg: false,
                    top: f64::NAN,
                    bottom: f64::NAN,
                };
            }
        } else {
            self.current_gap = FairValueGapInfo {
                is_bullish_fvg: false,
                is_bearish_fvg: false,
                top: f64::NAN,
                bottom: f64::NAN,
            };
        }

        self.current_gap
    }
}

impl Display for IctFairValueGap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IctFairValueGap")
    }
}

impl Indicator for IctFairValueGap {
    fn name(&self) -> &str {
        "IctFairValueGap"
    }
    fn initialized(&self) -> bool {
        self.initialized
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.current_gap = FairValueGapInfo {
            is_bullish_fvg: false,
            is_bearish_fvg: false,
            top: f64::NAN,
            bottom: f64::NAN,
        };
        self.count = 0;
        self.initialized = false;
        self.highs.clear();
        self.lows.clear();
    }
}

impl BarIndicator for IctFairValueGap {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_bar(bar);
    }
}
pub type FVG = IctFairValueGap;

impl Default for IctDisplacementCandles {
    /// Textbook settings: `IctDisplacementCandles(14, 1.5)`.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_ATR_PERIOD, Self::DEFAULT_MULTIPLIER).expect("default parameters are valid")
    }
}

impl Default for IctFairValueGap {
    /// Same as `new()`, which has no parameters.
    fn default() -> Self {
        Self::new().expect("no parameters to validate")
    }
}
