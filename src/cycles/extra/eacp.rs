//! Ehlers autocorrelation periodogram.

use std::f64::consts::PI;
use std::fmt::Display;

use super::{back0, check_int_range, round_half_up, run_outputs};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};

/// Ehlers autocorrelation periodogram (EACP): dominant cycle length from the power spectrum
/// of the autocorrelation of a band-passed price.
///
/// Steps per bar:
/// 1. High-pass (2-pole, cutoff `max_period`) then super smoother (cutoff `min_period`):
///    `filt`.
/// 2. Pearson correlation of `filt` with itself at every lag `2..=max_period`, over a window
///    of `avg_length` bars (`avg_length = 0` uses the lag; at least 2). History before the
///    first input reads as 0.
/// 3. For each period `p` in `min_period..=max_period`: the squared magnitude `sq` of the
///    discrete transform of those correlations, smoothed as `s[p] = 0.2 sq^2 + 0.8 s[p]`.
/// 4. A running peak of `s` that decays by `10^(-0.15 / (max - min))` per bar; normalised
///    power `pwr[p] = s[p] / peak` (cubed when `enhance`).
/// 5. The centre of gravity of the periods with `pwr >= 0.5` (kept from the previous bar when
///    their total power is below 0.25), smoothed as `dom += 0.2 (base - dom)`. During
///    warm-up `dom` itself is divided by `1 - 0.8^n` (this feeds back into the state, which
///    gives a large opening transient, as in the reference) until `0.8^n <= 1e-10`.
///
/// Outputs: `value()` / [`Self::dominant_cycle`] is `dom` in bars; [`Self::normalized_power`]
/// is `pwr` at `round(dom)` (clamped to the period range).
///
/// Warm-up: none (`dom` starts at `(min_period + max_period) / 2`).
///
/// Ported from mihakralj/pinescript (MIT), indicator `eacp`.
///
/// Streaming: O(max_period * (window + max_period - min_period)) per update; memory
/// O(max_period * (max_period - min_period)) for the transform tables.
#[derive(Debug, Clone)]
pub struct EhlersAutocorrelationPeriodogram {
    min_period: usize,
    max_period: usize,
    avg_length: usize,
    enhance: bool,
    hp_gain: f64,
    hp_b: f64,
    hp_c: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    decay_k: f64,
    cos_table: Vec<Vec<f64>>,
    sin_table: Vec<Vec<f64>>,
    src: RingBuffer<f64>,
    hp: RingBuffer<f64>,
    filt: RingBuffer<f64>,
    corr: Vec<f64>,
    power: Vec<f64>,
    smooth: Vec<f64>,
    dom: f64,
    max_pwr: f64,
    e: f64,
    warmup: bool,
    norm_power: f64,
    value: f64,
    count: usize,
}

/// Short name for [`EhlersAutocorrelationPeriodogram`].
pub type EACP = EhlersAutocorrelationPeriodogram;

impl EhlersAutocorrelationPeriodogram {
    /// Default shortest period.
    pub const DEFAULT_MIN_PERIOD: usize = 8;
    /// Default longest period.
    pub const DEFAULT_MAX_PERIOD: usize = 48;
    /// Default correlation window (0 = use the lag).
    pub const DEFAULT_AVG_LENGTH: usize = 3;
    /// Default for cubing the normalised power.
    pub const DEFAULT_ENHANCE: bool = true;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `min_period` is outside 3..=500, `max_period` is outside 4..=500 or not above
    /// `min_period`, or `avg_length` is above 500.
    pub fn new_checked(min_period: usize, max_period: usize, avg_length: usize, enhance: bool) -> IndicatorResult<Self> {
        check_int_range("min_period", min_period, 3, 500, "must be within 3..=500")?;
        check_int_range("max_period", max_period, 4, 500, "must be within 4..=500")?;
        if max_period <= min_period {
            return Err(IndicatorError::InvalidParameter {
                name: "max_period",
                value: max_period as f64,
                reason: "must be greater than min_period",
            });
        }
        check_int_range("avg_length", avg_length, 0, 500, "must be within 0..=500")?;

        let root_two_pi = std::f64::consts::SQRT_2 * PI;
        let cos_hp = (root_two_pi / max_period as f64).cos();
        let sin_hp = (root_two_pi / max_period as f64).sin();
        let alpha_hp = if cos_hp != 0.0 { (cos_hp + sin_hp - 1.0) / cos_hp } else { 0.0 };
        let a1 = (-root_two_pi / min_period as f64).exp();
        let b1 = 2.0 * a1 * (root_two_pi / min_period as f64).cos();
        let c2 = b1;
        let c3 = -(a1 * a1);

        let mut cos_table = Vec::with_capacity(max_period - min_period + 1);
        let mut sin_table = Vec::with_capacity(max_period - min_period + 1);
        for p in min_period..=max_period {
            let mut cos_row = vec![0.0; max_period + 1];
            let mut sin_row = vec![0.0; max_period + 1];
            for k in 2..=max_period {
                let angle = (2.0 * PI * k as f64) / p as f64;
                cos_row[k] = angle.cos();
                sin_row[k] = angle.sin();
            }
            cos_table.push(cos_row);
            sin_table.push(sin_row);
        }
        let diff = (max_period - min_period) as f64;
        let window_max = if avg_length == 0 { max_period } else { avg_length.max(2) };

        Ok(Self {
            min_period,
            max_period,
            avg_length,
            enhance,
            hp_gain: (1.0 - alpha_hp / 2.0).powi(2),
            hp_b: 2.0 * (1.0 - alpha_hp),
            hp_c: (1.0 - alpha_hp).powi(2),
            c1: 1.0 - c2 - c3,
            c2,
            c3,
            decay_k: 10f64.powf(-0.15 / diff),
            cos_table,
            sin_table,
            src: RingBuffer::new(3),
            hp: RingBuffer::new(3),
            filt: RingBuffer::new(max_period + window_max),
            corr: vec![0.0; max_period + 1],
            power: vec![0.0; max_period + 1],
            smooth: vec![0.0; max_period + 1],
            dom: (min_period + max_period) as f64 * 0.5,
            max_pwr: 0.0,
            e: 1.0,
            warmup: true,
            norm_power: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Dominant cycle length in bars (same as `value()`).
    pub fn dominant_cycle(&self) -> f64 {
        self.value
    }

    /// Normalised power at the dominant cycle.
    pub fn normalized_power(&self) -> f64 {
        self.norm_power
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(dominant_cycle, normalized_power)`, one value per input each. A non-finite
    /// input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        min_period: usize,
        max_period: usize,
        avg_length: usize,
        enhance: bool,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let ind = Self::new_checked(min_period, max_period, avg_length, enhance)?;
        let [d, p] = run_outputs(ind, data, |x| [x.value, x.norm_power]);
        Ok((d, p))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.src.push(x);
        let price1 = back0(&self.src, 1);
        let price2 = back0(&self.src, 2);
        let hp1 = back0(&self.hp, 0);
        let hp2 = back0(&self.hp, 1);
        let hp = self.hp_gain * (x - 2.0 * price1 + price2) + self.hp_b * hp1 - self.hp_c * hp2;
        self.hp.push(hp);
        let f1 = back0(&self.filt, 0);
        let f2 = back0(&self.filt, 1);
        let filt = self.c1 * (hp + hp1) * 0.5 + self.c2 * f1 + self.c3 * f2;
        self.filt.push(filt);

        let max_p = self.max_period;
        let min_p = self.min_period;
        for lag in 0..=max_p {
            if lag < 2 {
                self.corr[lag] = 0.0;
                continue;
            }
            let window = (if self.avg_length == 0 { lag } else { self.avg_length }).max(2);
            let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for k in 0..window {
                let xv = back0(&self.filt, k);
                let yv = back0(&self.filt, lag + k);
                sx += xv;
                sy += yv;
                sxx += xv * xv;
                syy += yv * yv;
                sxy += xv * yv;
            }
            let valid = window as f64;
            let denom = (valid * sxx - sx * sx) * (valid * syy - sy * sy);
            self.corr[lag] = if denom > 0.0 { (valid * sxy - sx * sy) / denom.sqrt() } else { 0.0 };
        }

        for p in min_p..=max_p {
            let cos_row = &self.cos_table[p - min_p];
            let sin_row = &self.sin_table[p - min_p];
            let (mut cos_acc, mut sin_acc) = (0.0, 0.0);
            for k in 2..=max_p {
                let c = self.corr[k];
                cos_acc += c * cos_row[k];
                sin_acc += c * sin_row[k];
            }
            let sq = cos_acc * cos_acc + sin_acc * sin_acc;
            self.smooth[p] = 0.2 * sq * sq + 0.8 * self.smooth[p];
        }

        let local_max = self.smooth[min_p..=max_p].iter().fold(0.0, |m, &v| if v > m { v } else { m });
        if local_max > self.max_pwr {
            self.max_pwr = local_max;
        } else {
            self.max_pwr *= self.decay_k;
        }

        let (mut weighted, mut sum_weight) = (0.0, 0.0);
        for p in min_p..=max_p {
            let mut pwr = if self.max_pwr > 0.0 { self.smooth[p] / self.max_pwr } else { 0.0 };
            if self.enhance {
                pwr = pwr.powf(3.0);
            }
            self.power[p] = pwr;
            if pwr >= 0.5 {
                weighted += p as f64 * pwr;
                sum_weight += pwr;
            }
        }
        let base = if sum_weight >= 0.25 { weighted / sum_weight } else { self.dom };
        self.dom += 0.2 * (base - self.dom);
        if self.warmup {
            self.e *= 1.0 - 0.2;
            let c = if 1.0 - self.e != 0.0 { 1.0 / (1.0 - self.e) } else { 1.0 };
            self.dom *= c;
            self.warmup = self.e > 1e-10;
        }
        let mut idx = round_half_up(self.dom);
        if !idx.is_finite() {
            idx = min_p as f64;
        }
        let idx = idx.clamp(min_p as f64, max_p as f64) as usize;
        self.norm_power = self.power[idx];
        self.dom
    }

    fn clear(&mut self) {
        *self = Self::new_checked(self.min_period, self.max_period, self.avg_length, self.enhance).expect("validated");
    }
}

impl Default for EhlersAutocorrelationPeriodogram {
    fn default() -> Self {
        Self::new_checked(
            Self::DEFAULT_MIN_PERIOD,
            Self::DEFAULT_MAX_PERIOD,
            Self::DEFAULT_AVG_LENGTH,
            Self::DEFAULT_ENHANCE,
        )
        .expect("valid defaults")
    }
}

value_cycle_indicator!(EhlersAutocorrelationPeriodogram, "EACP");

impl Display for EhlersAutocorrelationPeriodogram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EACP({}, {}, {}, {})", self.min_period, self.max_period, self.avg_length, self.enhance)
    }
}
