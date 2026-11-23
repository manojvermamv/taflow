use std::fmt::Display;

use super::common::columns;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Fractal Chaos Bands (FCB).
///
/// Tracks the last three-bar fractal high (a high above the highs on both sides) and fractal
/// low (a low below the lows on both sides). A fractal is confirmed one bar after its middle
/// bar. Before the first fractal the first bar's high and low stand in. The upper band is the
/// highest fractal high carried over the last `period` bars, the lower band the lowest
/// fractal low.
///
/// There is no warm-up: the window is partial during the first `period - 1` bars. The
/// source's fractal marker columns (written one bar back) are chart markers and are not
/// ported.
///
/// Ported from mihakralj/pinescript (MIT), indicator `fcb`.
///
/// Streaming: scans the window for its extremes (O(period) per update); memory O(period).
#[derive(Debug, Clone)]
pub struct FractalChaosBands {
    period: usize,
    /// `(high, low)` of the last two bars.
    prev: RingBuffer<(f64, f64)>,
    hi_fractal: f64,
    lo_fractal: f64,
    his: RingBuffer<f64>,
    los: RingBuffer<f64>,
    upper: f64,
    lower: f64,
}

/// Short name for [`FractalChaosBands`].
pub type FCB = FractalChaosBands;

impl FractalChaosBands {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self {
            period,
            prev: RingBuffer::new(2),
            hi_fractal: f64::NAN,
            lo_fractal: f64::NAN,
            his: RingBuffer::new(period),
            los: RingBuffer::new(period),
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Upper band (the main output).
    pub fn value(&self) -> f64 {
        self.upper
    }

    /// Upper band: highest fractal high in the window.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower band: lowest fractal low in the window.
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(upper, lower)`, one value per bar. A bar with a non-finite high or low gives
    /// NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period)?;
        let [u, l] = columns(bars.iter().map(|b| {
            if Self::usable(b) {
                ind.update_bar(b);
                [ind.upper, ind.lower]
            } else {
                [f64::NAN; 2]
            }
        }));
        Ok((u, l))
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite()
    }
}

impl Default for FractalChaosBands {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for FractalChaosBands {
    fn name(&self) -> &str {
        "FCB"
    }

    fn initialized(&self) -> bool {
        self.upper.is_finite()
    }

    fn has_inputs(&self) -> bool {
        !self.his.is_empty()
    }

    fn reset(&mut self) {
        self.prev.clear();
        self.hi_fractal = f64::NAN;
        self.lo_fractal = f64::NAN;
        self.his.clear();
        self.los.clear();
        self.upper = f64::NAN;
        self.lower = f64::NAN;
    }
}

impl BarIndicator for FractalChaosBands {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let (h0, l0) = (bar.high, bar.low);
        if self.his.is_empty() {
            self.hi_fractal = h0;
            self.lo_fractal = l0;
        }
        if let (Some((h2, l2)), Some((h1, l1))) = (self.prev.get_back(1), self.prev.get_back(0)) {
            if h1 > h2 && h1 > h0 {
                self.hi_fractal = h1;
            }
            if l1 < l2 && l1 < l0 {
                self.lo_fractal = l1;
            }
        }
        self.prev.push((h0, l0));
        self.his.push(self.hi_fractal);
        self.los.push(self.lo_fractal);
        self.upper = self.his.max();
        self.lower = self.los.min();
    }
}

impl Display for FractalChaosBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FCB({})", self.period)
    }
}
