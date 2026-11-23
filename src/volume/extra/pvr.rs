use std::fmt::Display;

use super::common::run_pair;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};

/// Price Volume Rank (PVR).
///
/// Classifies each bar by the direction of price and volume against the previous bar:
/// `1.0` price up and volume up, `2.0` price up and volume not up, `3.0` price down and
/// volume down, `4.0` price down and volume not down, `0.0` price unchanged.
///
/// No warm-up: the first bar compares with itself and gives `0.0`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `pvr`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct PriceVolumeRank {
    prev_price: f64,
    prev_volume: f64,
    value: f64,
    count: usize,
}

/// Short name for [`PriceVolumeRank`].
pub type PVR = PriceVolumeRank;

impl PriceVolumeRank {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { prev_price: f64::NAN, prev_volume: f64::NAN, value: f64::NAN, count: 0 })
    }

    /// Current rank (0 to 4).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one price and its volume; returns the rank. A non-finite input is skipped (the
    /// state is unchanged and the current value is returned).
    pub fn update(&mut self, price: f64, volume: f64) -> f64 {
        if !price.is_finite() || !volume.is_finite() {
            return self.value;
        }
        let pp = if self.count > 0 { self.prev_price } else { price };
        let pv = if self.count > 0 { self.prev_volume } else { volume };
        self.value = if price > pp {
            if volume > pv { 1.0 } else { 2.0 }
        } else if price < pp {
            if volume < pv { 3.0 } else { 4.0 }
        } else {
            0.0
        };
        self.prev_price = price;
        self.prev_volume = volume;
        self.count += 1;
        self.value
    }

    /// Batch version: runs the streaming indicator over `price` and `volume`.
    ///
    /// One value per input. A position where the price or the volume is not finite gives NaN
    /// and does not change the state.
    ///
    /// # Errors
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// inputs differ in length.
    pub fn compute_pair(price: &[f64], volume: &[f64]) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked()?;
        let [out] = run_pair(&mut ind, price, volume, |x, p, v| [x.update(p, v)])?;
        Ok(out)
    }
}

impl Default for PriceVolumeRank {
    fn default() -> Self {
        Self::new_checked().expect("no parameters")
    }
}

impl Indicator for PriceVolumeRank {
    fn name(&self) -> &str {
        "PVR"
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
impl BarIndicator for PriceVolumeRank {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.close, bar.volume);
    }
}

impl Display for PriceVolumeRank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PVR")
    }
}
