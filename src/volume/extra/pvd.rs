use std::fmt::Display;

use super::common::{run_pair, WindowSum};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Price Volume Divergence (PVD).
///
/// Compares the direction of price momentum with the direction of volume momentum:
/// `raw = sign(price_roc) * -sign(volume_roc) * (|price_roc| + |volume_roc|)`, where the rates
/// of change are in percent over `price_period` and `volume_period` bars, and volume is
/// floored at 1. Positive values mean price and volume move in opposite directions. The
/// output is the mean of the last `smoothing` raw values.
///
/// Warm-up: on the first bar both rates of change are 0; until a full lookback exists, each
/// rate of change is measured against the first bar. A rate of change against a price that
/// is not above 0 is 0. There is a value from the first bar on (the mean of the raw values
/// seen so far).
///
/// Ported from mihakralj/pinescript (MIT), indicator `pvd`. The source's divergence
/// threshold input does not affect the output and is not ported.
///
/// Streaming: O(1) per update; memory O(price_period + volume_period + smoothing).
#[derive(Debug, Clone)]
pub struct PriceVolumeDivergence {
    price_period: usize,
    volume_period: usize,
    smoothing: usize,
    closes: RingBuffer<f64>,
    volumes: RingBuffer<f64>,
    first_close: f64,
    first_volume: f64,
    smoother: WindowSum,
    value: f64,
    count: usize,
}

/// Short name for [`PriceVolumeDivergence`].
pub type PVD = PriceVolumeDivergence;

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

impl PriceVolumeDivergence {
    /// Default price lookback.
    pub const DEFAULT_PRICE_PERIOD: usize = 14;
    /// Default volume lookback.
    pub const DEFAULT_VOLUME_PERIOD: usize = 14;
    /// Default smoothing length.
    pub const DEFAULT_SMOOTHING: usize = 3;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `price_period`
    /// or `volume_period` is outside 1..=100, or `smoothing` is outside 1..=20.
    pub fn new_checked(price_period: usize, volume_period: usize, smoothing: usize) -> IndicatorResult<Self> {
        for (p, max) in [(price_period, 100), (volume_period, 100), (smoothing, 20)] {
            if p == 0 || p > max {
                return Err(IndicatorError::InvalidPeriod { period: p, max });
            }
        }
        Ok(Self {
            price_period,
            volume_period,
            smoothing,
            closes: RingBuffer::new(price_period + 1),
            volumes: RingBuffer::new(volume_period + 1),
            first_close: f64::NAN,
            first_volume: f64::NAN,
            smoother: WindowSum::new(smoothing),
            value: f64::NAN,
            count: 0,
        })
    }

    /// Current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Feeds one close and its volume; returns the value. A non-finite input is skipped (the
    /// state is unchanged and the current value is returned).
    pub fn update(&mut self, close: f64, volume: f64) -> f64 {
        if !close.is_finite() || !volume.is_finite() {
            return self.value;
        }
        let vol = volume.max(1.0);
        self.closes.push(close);
        self.volumes.push(vol);
        if self.count == 0 {
            self.first_close = close;
            self.first_volume = vol;
        }
        let (prev_close, prev_vol) = if self.count == 0 {
            (f64::NAN, f64::NAN)
        } else {
            let pc = if self.closes.is_full() { self.closes.oldest().unwrap_or(f64::NAN) } else { self.first_close };
            let pv = if self.volumes.is_full() { self.volumes.oldest().unwrap_or(f64::NAN) } else { self.first_volume };
            (pc, pv)
        };
        let price_roc = if prev_close.is_finite() && prev_close > 0.0 { (close - prev_close) / prev_close * 100.0 } else { 0.0 };
        let volume_roc = if prev_vol.is_finite() && prev_vol > 0.0 { (vol - prev_vol) / prev_vol * 100.0 } else { 0.0 };
        let magnitude = price_roc.abs() + volume_roc.abs();
        let raw = sign(price_roc) * -sign(volume_roc) * magnitude;
        self.smoother.push(raw);
        self.value = self.smoother.sum() / self.smoother.len() as f64;
        self.count += 1;
        self.value
    }

    /// Batch version: runs the streaming indicator over `close` and `volume`.
    ///
    /// One value per input. A position where the close or the volume is not finite gives NaN
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`], and
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// inputs differ in length.
    pub fn compute_pair(
        close: &[f64],
        volume: &[f64],
        price_period: usize,
        volume_period: usize,
        smoothing: usize,
    ) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(price_period, volume_period, smoothing)?;
        let [out] = run_pair(&mut ind, close, volume, |x, c, v| [x.update(c, v)])?;
        Ok(out)
    }
}

impl Default for PriceVolumeDivergence {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PRICE_PERIOD, Self::DEFAULT_VOLUME_PERIOD, Self::DEFAULT_SMOOTHING)
            .expect("default parameters are valid")
    }
}

impl Indicator for PriceVolumeDivergence {
    fn name(&self) -> &str {
        "PVD"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.closes.clear();
        self.volumes.clear();
        self.first_close = f64::NAN;
        self.first_volume = f64::NAN;
        self.smoother.reset();
        self.value = f64::NAN;
        self.count = 0;
    }
}

/// Feeds the bar's close and volume.
impl BarIndicator for PriceVolumeDivergence {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.close, bar.volume);
    }
}

impl Display for PriceVolumeDivergence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PVD({}, {}, {})", self.price_period, self.volume_period, self.smoothing)
    }
}
