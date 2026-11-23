use std::fmt::Display;

use super::common::run_pair;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_range;

/// Trade Volume Index (TVI).
///
/// A running total of volume whose sign follows the price direction. The direction turns up
/// when the price rises by more than `min_tick` from the previous price and turns down when
/// it falls by more than `min_tick`; smaller moves keep the last direction. The volume is
/// added while the direction is up and subtracted while it is down.
///
/// No warm-up: the direction starts up, so the first bar adds its volume.
///
/// Ported from mihakralj/pinescript (MIT), indicator `tvi`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct TradeVolumeIndex {
    min_tick: f64,
    prev: f64,
    up: bool,
    sum: f64,
    count: usize,
}

/// Short name for [`TradeVolumeIndex`].
pub type TVI = TradeVolumeIndex;

impl TradeVolumeIndex {
    /// Default minimum price move.
    pub const DEFAULT_MIN_TICK: f64 = 0.125;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `min_tick` is not finite or below `0.0001`.
    pub fn new_checked(min_tick: f64) -> IndicatorResult<Self> {
        check_range("min_tick", min_tick, 0.0001, f64::MAX, "must be finite and >= 0.0001")?;
        Ok(Self { min_tick, prev: f64::NAN, up: true, sum: 0.0, count: 0 })
    }

    /// Current value (NaN before the first input).
    pub fn value(&self) -> f64 {
        if self.count > 0 { self.sum } else { f64::NAN }
    }

    /// Feeds one price and its volume; returns the value. A non-finite input is skipped (the
    /// state is unchanged and the current value is returned).
    pub fn update(&mut self, price: f64, volume: f64) -> f64 {
        if !price.is_finite() || !volume.is_finite() {
            return self.value();
        }
        let prev = if self.count > 0 { self.prev } else { price };
        let change = price - prev;
        if change > self.min_tick {
            self.up = true;
        } else if change < -self.min_tick {
            self.up = false;
        }
        self.sum += if self.up { volume } else { -volume };
        self.prev = price;
        self.count += 1;
        self.sum
    }

    /// Batch version: runs the streaming indicator over `price` and `volume`.
    ///
    /// One value per input. A position where the price or the volume is not finite gives NaN
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`], and
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// inputs differ in length.
    pub fn compute_pair(price: &[f64], volume: &[f64], min_tick: f64) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(min_tick)?;
        let [out] = run_pair(&mut ind, price, volume, |x, p, v| [x.update(p, v)])?;
        Ok(out)
    }
}

impl Default for TradeVolumeIndex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_MIN_TICK).expect("default parameters are valid")
    }
}

impl Indicator for TradeVolumeIndex {
    fn name(&self) -> &str {
        "TVI"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.prev = f64::NAN;
        self.up = true;
        self.sum = 0.0;
        self.count = 0;
    }
}

/// Feeds the bar's close and volume.
impl BarIndicator for TradeVolumeIndex {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.close, bar.volume);
    }
}

impl Display for TradeVolumeIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TVI({})", self.min_tick)
    }
}
