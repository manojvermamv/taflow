use std::f64::consts::PI;
use std::fmt::Display;

use super::shared1::{check_max, run_values};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Ehlers MESA Stochastic (MSTOCH).
///
/// Three stages: a two-pole highpass filter (cutoff `hp_length`) removes the trend and a
/// super smoother (cutoff `ss_length`) removes the noise; a stochastic
/// `(filt - lowest) / (highest - lowest)` is taken over the last `stoch_length` filtered values
/// (0.5 when the range is 0); the same super smoother then smooths the stochastic, and the
/// result is clamped to `[0, 1]`.
///
/// No NaN warm-up: on the first bars the missing history reads as the earliest values (the
/// highpass state starts at 0), and the stochastic window covers the values seen so far.
///
/// Ported from mihakralj/pinescript (MIT), indicator `mstoch`.
///
/// Streaming: scans the stochastic window for its extremes (O(stoch_length) per update);
/// memory O(stoch_length).
#[derive(Debug, Clone)]
pub struct EhlersMesaStochastic {
    stoch_length: usize,
    hp_length: usize,
    ss_length: usize,
    hp_c: [f64; 3],
    ss_c: [f64; 3],
    count: usize,
    src1: f64,
    src2: f64,
    hp1: f64,
    hp2: f64,
    filt1: f64,
    filt2: f64,
    stoc1: f64,
    mstoc1: f64,
    mstoc2: f64,
    window: RingBuffer<f64>,
    value: f64,
}

/// Short name for [`EhlersMesaStochastic`].
pub type MSTOCH = EhlersMesaStochastic;

impl EhlersMesaStochastic {
    /// Default stochastic window.
    pub const DEFAULT_STOCH_LENGTH: usize = 20;
    /// Default highpass cutoff period.
    pub const DEFAULT_HP_LENGTH: usize = 48;
    /// Default super smoother cutoff period.
    pub const DEFAULT_SS_LENGTH: usize = 10;
    /// Largest accepted `stoch_length`.
    pub const MAX_STOCH_LENGTH: usize = 500;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `stoch_length` is 1.
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a length is
    ///   0, `stoch_length` is above [`Self::MAX_STOCH_LENGTH`] or another length above
    ///   [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(stoch_length: usize, hp_length: usize, ss_length: usize) -> IndicatorResult<Self> {
        check_period("stoch_length", stoch_length, 2)?;
        check_max(stoch_length, Self::MAX_STOCH_LENGTH)?;
        check_period("hp_length", hp_length, 1)?;
        check_period("ss_length", ss_length, 1)?;
        let sqrt2_pi = 2.0_f64.sqrt() * PI;
        let hp_arg = sqrt2_pi / hp_length as f64;
        let hp_exp = (-hp_arg).exp();
        let hp_c2 = 2.0 * hp_exp * hp_arg.cos();
        let hp_c3 = -hp_exp * hp_exp;
        let hp_c1 = (1.0 + hp_c2 - hp_c3) / 4.0;
        let ss_arg = sqrt2_pi / ss_length as f64;
        let ss_exp = (-ss_arg).exp();
        let ss_c2 = 2.0 * ss_exp * ss_arg.cos();
        let ss_c3 = -ss_exp * ss_exp;
        let ss_c1 = 1.0 - ss_c2 - ss_c3;
        Ok(Self {
            stoch_length,
            hp_length,
            ss_length,
            hp_c: [hp_c1, hp_c2, hp_c3],
            ss_c: [ss_c1, ss_c2, ss_c3],
            count: 0,
            src1: 0.0,
            src2: 0.0,
            hp1: 0.0,
            hp2: 0.0,
            filt1: 0.0,
            filt2: 0.0,
            stoc1: 0.0,
            mstoc1: 0.0,
            mstoc2: 0.0,
            window: RingBuffer::new(stoch_length),
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], stoch_length: usize, hp_length: usize, ss_length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(stoch_length, hp_length, ss_length)?, data))
    }
}

impl Default for EhlersMesaStochastic {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_STOCH_LENGTH, Self::DEFAULT_HP_LENGTH, Self::DEFAULT_SS_LENGTH)
            .expect("default parameters are valid")
    }
}

impl Indicator for EhlersMesaStochastic {
    fn name(&self) -> &str {
        "MSTOCH"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.stoch_length, self.hp_length, self.ss_length).expect("parameters were validated");
    }
}

impl ValueIndicator for EhlersMesaStochastic {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let i = self.count;
        let [hc1, hc2, hc3] = self.hp_c;
        let [sc1, sc2, sc3] = self.ss_c;
        let src1 = if i >= 1 { self.src1 } else { x };
        let src2 = if i >= 2 { self.src2 } else { src1 };
        let hp1 = if i >= 1 { self.hp1 } else { 0.0 };
        let hp2 = if i >= 2 { self.hp2 } else { 0.0 };
        let hp = hc1 * (x - 2.0 * src1 + src2) + hc2 * hp1 + hc3 * hp2;

        let hp_prev = if i >= 1 { self.hp1 } else { hp };
        let filt_prev = if i >= 1 { self.filt1 } else { hp };
        let filt_prev2 = if i >= 2 { self.filt2 } else { hp_prev };
        let filt = (sc1 * (hp + hp_prev)) / 2.0 + sc2 * filt_prev + sc3 * filt_prev2;

        self.window.push(filt);
        let (highest, lowest) = (self.window.max(), self.window.min());
        let range = highest - lowest;
        let stoc = if range > 0.0 { (filt - lowest) / range } else { 0.5 };

        let stoc_prev = if i >= 1 { self.stoc1 } else { stoc };
        let mstoc_prev = if i >= 1 { self.mstoc1 } else { stoc };
        let mstoc_prev2 = if i >= 2 { self.mstoc2 } else { stoc_prev };
        let mstoc = (sc1 * (stoc + stoc_prev)) / 2.0 + sc2 * mstoc_prev + sc3 * mstoc_prev2;

        self.src2 = self.src1;
        self.src1 = x;
        self.hp2 = self.hp1;
        self.hp1 = hp;
        self.filt2 = self.filt1;
        self.filt1 = filt;
        self.stoc1 = stoc;
        self.mstoc2 = self.mstoc1;
        self.mstoc1 = mstoc;
        self.count += 1;
        self.value = mstoc.clamp(0.0, 1.0);
        self.value
    }
}

impl Display for EhlersMesaStochastic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MSTOCH({}, {}, {})", self.stoch_length, self.hp_length, self.ss_length)
    }
}
