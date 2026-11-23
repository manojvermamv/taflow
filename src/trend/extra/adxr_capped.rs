use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Residual below which the Wilder warm-up compensation stops.
const WARMUP_EPSILON: f64 = 1e-10;

/// ADXR with capped DI and a separate rating lag.
///
/// Wilder smoothing (`x = (x * (period - 1) + new) / period`) of the true range and of
/// +DM / -DM, each started at its first value; then `+DI = min(100 * +DM / TR, 50)` and
/// `-DI = min(100 * -DM / TR, 50)` (each DI is capped at 50), `DX = 100 * |+DI - -DI| /
/// (+DI + -DI)` and the ADX as a Wilder average of DX started at 0. The smoothed values
/// are divided by `1 - (1 - 1/period)^k` (k = bars so far) while that residual is above
/// 1e-10, which removes the bias of the start values. The rating is
/// `(ADX + ADX[rating_period]) / 2`; before `rating_period` bars it compares with the
/// first bar, whose ADX is missing and counts as 0.
///
/// It differs from taflow's [`ADXR`](crate::trend::ADXR): the DI values are capped at 50,
/// the lag is `rating_period` bars (not `period - 1`), and the warm-up differs.
///
/// Warm-up: NaN on the first bar (all outputs); values from the second bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `adxr`.
///
/// Streaming: O(1) per update; memory O(rating_period).
#[derive(Debug, Clone)]
pub struct CappedDirectionalMovementRating {
    period: usize,
    rating_period: usize,
    prev: Option<(f64, f64, f64)>,
    e: f64,
    tr_raw: f64,
    pdm_raw: f64,
    mdm_raw: f64,
    adx_raw: f64,
    adx_hist: RingBuffer<f64>,
    adx: f64,
    plus_di: f64,
    minus_di: f64,
    value: f64,
    count: usize,
}

/// Short name for [`CappedDirectionalMovementRating`] (`ADXR` is taken by the Wilder version).
#[allow(non_camel_case_types)]
pub type ADXR_CAPPED = CappedDirectionalMovementRating;

impl CappedDirectionalMovementRating {
    /// Default DI / ADX period.
    pub const DEFAULT_PERIOD: usize = 14;
    /// Default rating lag in bars.
    pub const DEFAULT_RATING_PERIOD: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` or
    /// `rating_period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize, rating_period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_period("rating_period", rating_period, 1)?;
        Ok(Self {
            period,
            rating_period,
            prev: None,
            e: 1.0,
            tr_raw: f64::NAN,
            pdm_raw: f64::NAN,
            mdm_raw: f64::NAN,
            adx_raw: f64::NAN,
            adx_hist: RingBuffer::new(rating_period + 1),
            adx: f64::NAN,
            plus_di: f64::NAN,
            minus_di: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// The rating (NaN on the first bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// The ADX (NaN on the first bar).
    pub fn adx(&self) -> f64 {
        self.adx
    }

    /// +DI, capped at 50 (NaN on the first bar).
    pub fn plus_di(&self) -> f64 {
        self.plus_di
    }

    /// -DI, capped at 50 (NaN on the first bar).
    pub fn minus_di(&self) -> f64 {
        self.minus_di
    }

    /// Feeds one bar given as high, low and close; returns the rating.
    /// A non-finite input leaves the state unchanged.
    pub fn update_hlc(&mut self, high: f64, low: f64, close: f64) -> f64 {
        if !(high.is_finite() && low.is_finite() && close.is_finite()) {
            return self.value;
        }
        let (mut tr, mut plus_dm, mut minus_dm) = (high - low, 0.0, 0.0);
        if let Some((ph, pl, pc)) = self.prev {
            tr = (high - low).max((high - pc).abs().max((low - pc).abs()));
            let up_move = high - ph;
            let down_move = pl - low;
            if up_move > down_move && up_move > 0.0 {
                plus_dm = up_move;
            }
            if down_move > up_move && down_move > 0.0 {
                minus_dm = down_move;
            }
        }
        self.prev = Some((high, low, close));

        let p = self.period as f64;
        let wilder = |raw: f64, x: f64| if raw.is_finite() { (raw * (p - 1.0) + x) / p } else { x };
        self.tr_raw = wilder(self.tr_raw, tr);
        self.pdm_raw = wilder(self.pdm_raw, plus_dm);
        self.mdm_raw = wilder(self.mdm_raw, minus_dm);
        let dx_seeded = self.adx_raw.is_finite();

        let compensate = self.e > WARMUP_EPSILON;
        let denominator = 1.0 - self.e;
        let usable = !compensate || denominator != 0.0;
        let scale = if compensate { if denominator != 0.0 { 1.0 / denominator } else { f64::NAN } } else { 1.0 };
        let (tr_s, pdm_s, mdm_s) = if usable {
            (self.tr_raw * scale, self.pdm_raw * scale, self.mdm_raw * scale)
        } else {
            (f64::NAN, f64::NAN, f64::NAN)
        };

        let (mut plus_di, mut minus_di, mut dx) = (f64::NAN, f64::NAN, f64::NAN);
        if tr_s.is_finite() && pdm_s.is_finite() && mdm_s.is_finite() {
            plus_di = if tr_s != 0.0 { ((100.0 * pdm_s) / tr_s).min(50.0) } else { 0.0 };
            minus_di = if tr_s != 0.0 { ((100.0 * mdm_s) / tr_s).min(50.0) } else { 0.0 };
            let di_sum = plus_di + minus_di;
            dx = if di_sum != 0.0 { (100.0 * (plus_di - minus_di).abs()) / di_sum } else { 0.0 };
        }

        if !dx_seeded {
            self.adx_raw = 0.0;
        } else if dx.is_finite() {
            self.adx_raw = (self.adx_raw * (p - 1.0) + dx) / p;
        }
        let adx = if usable && self.adx_raw.is_finite() { self.adx_raw * scale } else { f64::NAN };

        self.plus_di = plus_di;
        self.minus_di = minus_di;
        self.adx = adx;
        self.adx_hist.push(adx);
        let back = self.rating_period.min(self.count);
        let historical = self.adx_hist.get_back(back).unwrap_or(f64::NAN);
        self.value = if adx.is_finite() {
            (adx + if historical.is_finite() { historical } else { 0.0 }) / 2.0
        } else {
            f64::NAN
        };
        self.e *= 1.0 - 1.0 / p;
        self.count += 1;
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars` (uses high, low and close).
    ///
    /// Returns `(adxr, adx, plus_di, minus_di)`, one value per bar. A bar with a non-finite
    /// high, low or close gives NaN at that position in all four and does not change the
    /// state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    #[allow(clippy::type_complexity)]
    pub fn compute_bars(
        bars: &[Bar],
        period: usize,
        rating_period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period, rating_period)?;
        let n = bars.len();
        let (mut r, mut a, mut p, mut m) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for b in bars {
            if b.high.is_finite() && b.low.is_finite() && b.close.is_finite() {
                r.push(ind.update_hlc(b.high, b.low, b.close));
                a.push(ind.adx);
                p.push(ind.plus_di);
                m.push(ind.minus_di);
            } else {
                for v in [&mut r, &mut a, &mut p, &mut m] {
                    v.push(f64::NAN);
                }
            }
        }
        Ok((r, a, p, m))
    }
}

impl Default for CappedDirectionalMovementRating {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_RATING_PERIOD).expect("valid defaults")
    }
}

impl Indicator for CappedDirectionalMovementRating {
    fn name(&self) -> &str {
        "ADXR_CAPPED"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.period, self.rating_period).expect("parameters were validated");
    }
}

impl BarIndicator for CappedDirectionalMovementRating {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_hlc(bar.high, bar.low, bar.close);
    }
}

impl Display for CappedDirectionalMovementRating {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ADXR_CAPPED({}, {})", self.period, self.rating_period)
    }
}
