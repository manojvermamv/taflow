use std::fmt::Display;

use super::common::run_pair;
use crate::core::compensated::CompensatedEma;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};

/// Archer On-Balance Volume (AOBV).
///
/// On-Balance Volume (a running total that adds the volume when the price rises, subtracts
/// it when the price falls, and starts at 0 on the first bar) smoothed by a fast and a slow
/// exponential average with the fixed lengths 4 and 14. The smoothing factor is
/// `2 / length` (not `2 / (length + 1)`).
///
/// Both averages use a bias-corrected warm-up (the raw average divided by
/// `1 - (1 - alpha)^n`), starting on the second bar; the first bar gives the raw OBV (0) on
/// both lines. So there is a value from the first bar on. This differs from taflow's
/// [`OBV`](crate::volume::OBV), which starts at the first bar's volume and has no fast/slow
/// pair.
///
/// Ported from mihakralj/pinescript (MIT), indicator `aobv`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct ArcherOnBalanceVolume {
    prev: f64,
    obv: f64,
    fast_ema: CompensatedEma,
    slow_ema: CompensatedEma,
    fast: f64,
    slow: f64,
    count: usize,
}

/// Short name for [`ArcherOnBalanceVolume`].
pub type AOBV = ArcherOnBalanceVolume;

impl ArcherOnBalanceVolume {
    /// Length of the fast average (fixed).
    pub const FAST_LENGTH: usize = 4;
    /// Length of the slow average (fixed).
    pub const SLOW_LENGTH: usize = 14;

    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self {
            prev: f64::NAN,
            obv: 0.0,
            fast_ema: CompensatedEma::new(2.0 / Self::FAST_LENGTH as f64),
            slow_ema: CompensatedEma::new(2.0 / Self::SLOW_LENGTH as f64),
            fast: f64::NAN,
            slow: f64::NAN,
            count: 0,
        })
    }

    /// Fast line (the main output).
    pub fn value(&self) -> f64 {
        self.fast
    }

    /// Fast line.
    pub fn fast(&self) -> f64 {
        self.fast
    }

    /// Slow line.
    pub fn slow(&self) -> f64 {
        self.slow
    }

    /// Feeds one price and its volume; returns the fast line. A non-finite input is skipped
    /// (the state is unchanged and the current value is returned).
    pub fn update(&mut self, price: f64, volume: f64) -> f64 {
        if !price.is_finite() || !volume.is_finite() {
            return self.fast;
        }
        if self.count == 0 {
            self.obv = 0.0;
            self.fast = 0.0;
            self.slow = 0.0;
        } else {
            if price > self.prev {
                self.obv += volume;
            } else if price < self.prev {
                self.obv -= volume;
            }
            self.fast = self.fast_ema.update(self.obv);
            self.slow = self.slow_ema.update(self.obv);
        }
        self.prev = price;
        self.count += 1;
        self.fast
    }

    /// Batch version: runs the streaming indicator over `price` and `volume`.
    ///
    /// Returns `(fast, slow)`, one value per input. A position where the price or the volume
    /// is not finite gives NaN and does not change the state.
    ///
    /// # Errors
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// inputs differ in length.
    pub fn compute_pair(price: &[f64], volume: &[f64]) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked()?;
        let [f, s] = run_pair(&mut ind, price, volume, |x, p, v| {
            x.update(p, v);
            [x.fast, x.slow]
        })?;
        Ok((f, s))
    }
}

impl Default for ArcherOnBalanceVolume {
    fn default() -> Self {
        Self::new_checked().expect("no parameters")
    }
}

impl Indicator for ArcherOnBalanceVolume {
    fn name(&self) -> &str {
        "AOBV"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked().expect("no parameters");
    }
}

/// Feeds the bar's close and volume.
impl BarIndicator for ArcherOnBalanceVolume {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.close, bar.volume);
    }
}

impl Display for ArcherOnBalanceVolume {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AOBV(4, 14)")
    }
}
