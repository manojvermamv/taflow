use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};

// =========================================================================
// 1. Classic Pivot Points
// =========================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ClassicPivotLevels {
    pub p: f64,
    pub r1: f64,
    pub s1: f64,
    pub r2: f64,
    pub s2: f64,
    pub r3: f64,
    pub s3: f64,
}

impl ClassicPivotLevels {
    pub fn compute(high: f64, low: f64, close: f64) -> Self {
        let p = (high + low + close) / 3.0;
        let diff = high - low;
        Self {
            p,
            r1: 2.0 * p - low,
            s1: 2.0 * p - high,
            r2: p + diff,
            s2: p - diff,
            r3: high + 2.0 * (p - low),
            s3: low - 2.0 * (high - p),
        }
    }
}

// =========================================================================
// 2. Fibonacci Pivot Points
// =========================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FibonacciPivotLevels {
    pub p: f64,
    pub r1: f64,
    pub s1: f64,
    pub r2: f64,
    pub s2: f64,
    pub r3: f64,
    pub s3: f64,
}

impl FibonacciPivotLevels {
    pub fn compute(high: f64, low: f64, close: f64) -> Self {
        let p = (high + low + close) / 3.0;
        let diff = high - low;
        Self {
            p,
            r1: p + 0.382 * diff,
            s1: p - 0.382 * diff,
            r2: p + 0.618 * diff,
            s2: p - 0.618 * diff,
            r3: p + 1.000 * diff,
            s3: p - 1.000 * diff,
        }
    }
}

// =========================================================================
// 3. Williams Fractals (5-bar pattern)
// =========================================================================

#[derive(Debug, Clone)]
pub struct WilliamsFractals {
    pub is_up_fractal: bool,
    pub is_down_fractal: bool,
    pub count: usize,
    pub initialized: bool,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
}

impl WilliamsFractals {
    pub fn new() -> IndicatorResult<Self> {
        Ok(Self {
            is_up_fractal: false,
            is_down_fractal: false,
            count: 0,
            initialized: false,
            highs: RingBuffer::new(5),
            lows: RingBuffer::new(5),
        })
    }

    pub fn update_bar(&mut self, bar: &Bar) -> (bool, bool) {
        self.highs.push(bar.high);
        self.lows.push(bar.low);
        self.count += 1;

        if self.highs.is_full() {
            self.initialized = true;
            // highs[2] is middle bar (t-2)
            let mid_h = self.highs[2];
            let mid_l = self.lows[2];

            // Up fractal: middle high higher than left two and right two
            self.is_up_fractal = mid_h > self.highs[0]
                && mid_h > self.highs[1]
                && mid_h > self.highs[3]
                && mid_h > self.highs[4];

            // Down fractal: middle low lower than left two and right two
            self.is_down_fractal = mid_l < self.lows[0]
                && mid_l < self.lows[1]
                && mid_l < self.lows[3]
                && mid_l < self.lows[4];
        } else {
            self.is_up_fractal = false;
            self.is_down_fractal = false;
        }

        (self.is_up_fractal, self.is_down_fractal)
    }
}

impl Display for WilliamsFractals {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WilliamsFractals")
    }
}

impl Indicator for WilliamsFractals {
    fn name(&self) -> &str {
        "WilliamsFractals"
    }
    fn initialized(&self) -> bool {
        self.initialized
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.is_up_fractal = false;
        self.is_down_fractal = false;
        self.count = 0;
        self.initialized = false;
        self.highs.clear();
        self.lows.clear();
    }
}

impl BarIndicator for WilliamsFractals {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_bar(bar);
    }
}
pub type Fractals = WilliamsFractals;

impl Default for WilliamsFractals {
    /// Same as `new()`, which has no parameters.
    fn default() -> Self {
        Self::new().expect("no parameters to validate")
    }
}

// Indicators ported from mihakralj/pinescript (MIT).
pub mod extra;
pub use extra::*;
