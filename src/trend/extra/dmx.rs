use std::fmt::Display;

use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Residual below which the Wilder warm-up compensation stops.
const WARMUP_EPSILON: f64 = 1e-10;

/// Jurik Directional Movement Index (DMX).
///
/// Wilder-smoothed +DM and -DM (`alpha = 1 / period`, started at 0 with the warm-up
/// compensation `1 / (1 - (1 - alpha)^k)` until that residual drops to 1e-10; the first
/// bar uses the raw movement), then the normalised difference
/// `(+DI - -DI) / (+DI + -DI)` (0 when the sum is 0), smoothed by a Jurik moving average
/// with phase 0.5 and power 0.2 instead of the usual ADX smoothing. Directional movement
/// is 0 on the first bar. The output lies in about -1..1.
///
/// Warm-up: a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `dmx`.
///
/// Streaming: O(1) per update and O(1) memory (a 10-slot volatility window).
#[derive(Debug, Clone)]
pub struct JurikDirectionalMovementIndex {
    period: usize,
    wilder_alpha: f64,
    beta: f64,
    len1: f64,
    pow1: f64,
    len2: f64,
    avg_volty_alpha: f64,
    div: f64,
    prev: Option<(f64, f64)>,
    up_ema: f64,
    up_e: f64,
    up_warmup: bool,
    down_ema: f64,
    down_e: f64,
    down_warmup: bool,
    upper_band: f64,
    lower_band: f64,
    ma1: f64,
    jma: f64,
    v_sum: f64,
    det0: f64,
    det1: f64,
    avg_volty: f64,
    volty_hist: [f64; 10],
    volty_pos: usize,
    count: usize,
}

/// Short name for [`JurikDirectionalMovementIndex`].
pub type DMX = JurikDirectionalMovementIndex;

impl JurikDirectionalMovementIndex {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let p = period as f64;
        let power = 0.2;
        let len1 = ((0.5 * (p - 1.0)).sqrt().ln() / 2.0_f64.ln() + 2.0).max(0.0);
        Ok(Self {
            period,
            wilder_alpha: 1.0 / p,
            beta: (power * (p - 1.0)) / (power * (p - 1.0) + 2.0),
            len1,
            pow1: (len1 - 2.0).max(0.5),
            len2: (0.5 * (p - 1.0)).sqrt() * len1,
            avg_volty_alpha: 2.0 / ((4.0 * p).max(65.0) + 1.0),
            div: 1.0 / (10.0 + (10.0 * (p - 10.0).clamp(0.0, 100.0)) / 100.0),
            prev: None,
            up_ema: f64::NAN,
            up_e: 1.0,
            up_warmup: true,
            down_ema: f64::NAN,
            down_e: 1.0,
            down_warmup: true,
            upper_band: f64::NAN,
            lower_band: f64::NAN,
            ma1: f64::NAN,
            jma: f64::NAN,
            v_sum: 0.0,
            det0: 0.0,
            det1: 0.0,
            avg_volty: f64::NAN,
            volty_hist: [0.0; 10],
            volty_pos: 0,
            count: 0,
        })
    }

    /// Current value (NaN before the first valid bar).
    pub fn value(&self) -> f64 {
        self.jma
    }

    /// One Wilder stage with the warm-up compensation; returns the smoothed DI value.
    fn wilder(alpha: f64, dm: f64, ema: &mut f64, e: &mut f64, warmup: &mut bool) -> f64 {
        if !ema.is_finite() {
            *ema = 0.0;
            return dm;
        }
        *ema += alpha * (dm - *ema);
        if *warmup {
            *e *= 1.0 - alpha;
            let c = 1.0 / (1.0 - *e);
            if *e <= WARMUP_EPSILON {
                *warmup = false;
            }
            c * *ema
        } else {
            *ema
        }
    }

    /// Feeds one bar given as high and low; returns the current value.
    /// A non-finite input leaves the state unchanged.
    pub fn update_hl(&mut self, high: f64, low: f64) -> f64 {
        if !(high.is_finite() && low.is_finite()) {
            return self.jma;
        }
        let (mut up_dm, mut down_dm) = (0.0, 0.0);
        if let Some((ph, pl)) = self.prev {
            let up_move = high - ph;
            let down_move = pl - low;
            up_dm = if up_move > down_move && up_move > 0.0 { up_move } else { 0.0 };
            down_dm = if down_move > up_move && down_move > 0.0 { down_move } else { 0.0 };
        }
        self.prev = Some((high, low));
        let a = self.wilder_alpha;
        let up_di = Self::wilder(a, up_dm, &mut self.up_ema, &mut self.up_e, &mut self.up_warmup);
        let down_di = Self::wilder(a, down_dm, &mut self.down_ema, &mut self.down_e, &mut self.down_warmup);

        let sum_di = up_di + down_di;
        let source = if sum_di.is_finite() && sum_di != 0.0 { (up_di - down_di) / sum_di } else { 0.0 };

        // Jurik moving average of `source`.
        let del1 = source - if self.upper_band.is_finite() { self.upper_band } else { source };
        let del2 = source - if self.lower_band.is_finite() { self.lower_band } else { source };
        let (abs1, abs2) = (del1.abs(), del2.abs());
        let volty = if abs1 == abs2 { 0.0 } else { abs1.max(abs2) };

        let oldest = self.volty_hist[self.volty_pos];
        self.volty_hist[self.volty_pos] = if volty.is_finite() { volty } else { 0.0 };
        self.volty_pos = (self.volty_pos + 1) % self.volty_hist.len();

        self.v_sum += (volty - oldest) * self.div;
        let prev_avg = if self.avg_volty.is_finite() { self.avg_volty } else { self.v_sum };
        self.avg_volty = prev_avg + self.avg_volty_alpha * (self.v_sum - prev_avg);

        let avg_for_ratio = if self.avg_volty.is_finite() { self.avg_volty } else { 0.0 };
        let ratio = if avg_for_ratio > 0.0 {
            volty / if self.avg_volty.is_finite() { self.avg_volty } else { 1.0 }
        } else {
            1.0
        };
        let rvolty = ratio.max(1.0).min(self.len1.powf(1.0 / self.pow1));
        let pow2 = rvolty.powf(self.pow1);
        let kv = (self.len2 / (self.len2 + 1.0)).powf(pow2.sqrt());

        self.upper_band = if del1 > 0.0 { source } else { source - kv * del1 };
        self.lower_band = if del2 < 0.0 { source } else { source - kv * del2 };

        let alpha = self.beta.powf(pow2);
        let alpha_sq = alpha * alpha;
        let one_minus = 1.0 - alpha;
        let one_minus_sq = one_minus * one_minus;

        let prev_ma1 = if self.ma1.is_finite() { self.ma1 } else { source };
        self.ma1 = source + alpha * (prev_ma1 - source);
        self.det0 = (source - self.ma1) * (1.0 - self.beta) + self.beta * self.det0;
        let ma2 = self.ma1 + 0.5 * self.det0;
        let prev_jma = if self.jma.is_finite() { self.jma } else { source };
        self.det1 = (ma2 - prev_jma) * one_minus_sq + alpha_sq * self.det1;
        self.jma = prev_jma + self.det1;
        self.count += 1;
        self.jma
    }

    /// Batch version: runs the streaming indicator over `bars` (uses high and low).
    ///
    /// The output has one value per bar. A bar with a non-finite high or low gives NaN at
    /// that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked(period)?;
        Ok(bars
            .iter()
            .map(|b| if b.high.is_finite() && b.low.is_finite() { ind.update_hl(b.high, b.low) } else { f64::NAN })
            .collect())
    }
}

impl Default for JurikDirectionalMovementIndex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("valid defaults")
    }
}

impl Indicator for JurikDirectionalMovementIndex {
    fn name(&self) -> &str {
        "DMX"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.period).expect("period was validated");
    }
}

impl BarIndicator for JurikDirectionalMovementIndex {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_hl(bar.high, bar.low);
    }
}

impl Display for JurikDirectionalMovementIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DMX({})", self.period)
    }
}
