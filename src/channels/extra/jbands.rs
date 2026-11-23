use std::fmt::Display;

use super::common::columns;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult, PriceType};
use crate::core::validate::check_period;

/// Jurik volatility bands (JBANDS).
///
/// The adaptive envelope stage of the Jurik moving average. Each bar measures the volatility
/// `volty = max(|mid - upper|, |mid - lower|)` of the bar midpoint `(high + low) / 2` against
/// the previous bands, keeps a 10-bar running volatility sum and its EMA (`avg_volty`), and
/// forms the relative volatility `volty / avg_volty` clamped to `1..=len1^(1/pow1)`. A band
/// that the midpoint breaks out of jumps to the bar's high (or low); otherwise it closes in
/// on the midpoint by `1 - Kv`, where `Kv = (len2 / (len2 + 1))^sqrt(rvolty^pow1)`. The
/// constants `len1`, `pow1`, `len2` and the sum weight depend on `period` as in the source.
///
/// Both bands start on the first bar's source price (the close by default); the source price
/// is used for nothing else. There is no warm-up.
///
/// Ported from mihakralj/pinescript (MIT), indicator `jbands`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct JurikVolatilityBands {
    period: usize,
    source: PriceType,
    len2: f64,
    pow1: f64,
    avg_volty_alpha: f64,
    div: f64,
    rvolty_cap: f64,
    volty_hist: RingBuffer<f64>,
    v_sum: f64,
    avg_volty: f64,
    count: usize,
    band_up: f64,
    band_dn: f64,
    upper: f64,
    lower: f64,
}

/// Short name for [`JurikVolatilityBands`].
pub type JBANDS = JurikVolatilityBands;

impl JurikVolatilityBands {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 10;

    /// Creates the indicator, validating every parameter. `source` only sets the starting
    /// value of both bands (the default is the close).
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize, source: PriceType) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let p = period as f64;
        let len1 = ((0.5 * (p - 1.0)).sqrt().ln() / std::f64::consts::LN_2 + 2.0).max(0.0);
        let pow1 = (len1 - 2.0).max(0.5);
        let len2 = (0.5 * (p - 1.0)).sqrt() * len1;
        let avg_volty_alpha = 2.0 / ((4.0 * p).max(65.0) + 1.0);
        let div = 1.0 / (10.0 + 10.0 * ((p - 10.0).clamp(0.0, 100.0) / 100.0));
        let rvolty_cap = len1.powf(1.0 / pow1);
        Ok(Self {
            period,
            source,
            len2,
            pow1,
            avg_volty_alpha,
            div,
            rvolty_cap,
            volty_hist: RingBuffer::new(10),
            v_sum: 0.0,
            avg_volty: 0.0,
            count: 0,
            band_up: f64::NAN,
            band_dn: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Upper band (the main output).
    pub fn value(&self) -> f64 {
        self.upper
    }

    /// Upper band.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower band.
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(upper, lower)`, one value per bar. A bar with a non-finite high, low or
    /// source price gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize, source: PriceType) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period, source)?;
        let [u, l] = columns(bars.iter().map(|b| {
            if ind.usable(b) {
                ind.update_bar(b);
                [ind.upper, ind.lower]
            } else {
                [f64::NAN; 2]
            }
        }));
        Ok((u, l))
    }

    fn usable(&self, bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && self.source.extract(bar).is_finite()
    }
}

impl Default for JurikVolatilityBands {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, PriceType::Close).expect("default parameters are valid")
    }
}

impl Indicator for JurikVolatilityBands {
    fn name(&self) -> &str {
        "JBANDS"
    }

    fn initialized(&self) -> bool {
        self.upper.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.volty_hist.clear();
        self.v_sum = 0.0;
        self.avg_volty = 0.0;
        self.count = 0;
        self.band_up = f64::NAN;
        self.band_dn = f64::NAN;
        self.upper = f64::NAN;
        self.lower = f64::NAN;
    }
}

impl BarIndicator for JurikVolatilityBands {
    fn update_bar(&mut self, bar: &Bar) {
        if !self.usable(bar) {
            return;
        }
        if self.count == 0 {
            self.band_up = self.source.extract(bar);
            self.band_dn = self.band_up;
        }
        self.count += 1;
        let (high, low) = (bar.high, bar.low);
        let mid = (low + high) * 0.5;
        let del1 = mid - self.band_up;
        let del2 = mid - self.band_dn;
        let volty = del1.abs().max(del2.abs());

        let past = if self.volty_hist.is_full() { self.volty_hist.oldest().unwrap_or(0.0) } else { 0.0 };
        self.volty_hist.push(volty);
        self.v_sum += (volty - past) * self.div;
        self.avg_volty += self.avg_volty_alpha * (self.v_sum - self.avg_volty);

        let mut rvolty = 1.0;
        if self.avg_volty > 0.0 {
            // Not `clamp`: the cap is below 1 when period is 1.
            rvolty = (volty / self.avg_volty).max(1.0).min(self.rvolty_cap);
        }
        let kv = (self.len2 / (self.len2 + 1.0)).powf(rvolty.powf(self.pow1).sqrt());

        self.band_up = if del1 > 0.0 { high } else { high - kv * del1 };
        self.band_dn = if del2 < 0.0 { low } else { low - kv * del2 };
        if self.band_up.is_finite() && self.band_dn.is_finite() {
            self.upper = self.band_up;
            self.lower = self.band_dn;
        } else {
            self.upper = f64::NAN;
            self.lower = f64::NAN;
        }
    }
}

impl Display for JurikVolatilityBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JBANDS({})", self.period)
    }
}
