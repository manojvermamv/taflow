use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, MovingAverage, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Two-pole Decycler.
///
/// The price minus a two-pole high-pass filter of the price, which leaves the trend and
/// removes cycles shorter than about `period` bars:
/// `hp = (1 - a/2)^2 * (x - 2 x[1] + x[2]) + 2 (1 - a) * hp[1] - (1 - a)^2 * hp[2]`,
/// `decycler = x - hp`, with `a = (cos w + sin w - 1) / cos w` and `w = 0.707 * 2 pi / period`
/// (`a = 0` when `|cos w| <= 1e-10`). The high-pass output is 0 on the first two bars, so
/// the decycler equals the price there; there is a value from the first bar on.
///
/// This differs from taflow's [`EhlersDecycler`](crate::average::EhlersDecycler), which
/// subtracts a one-pole high-pass filter.
///
/// Ported from mihakralj/pinescript (MIT), indicator `decycler`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct TwoPoleDecycler {
    period: usize,
    a1: f64,
    b1: f64,
    c1: f64,
    x1: f64,
    x2: f64,
    hp: f64,
    hp1: f64,
    value: f64,
    count: usize,
}

/// Short name for [`TwoPoleDecycler`] (taflow's `Decycler` is the one-pole version).
pub type DECYCLER2 = TwoPoleDecycler;

impl TwoPoleDecycler {
    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        let arg = (0.707 * 2.0 * std::f64::consts::PI) / period as f64;
        let cos_arg = arg.cos();
        let alpha = if cos_arg.abs() > 1e-10 { (cos_arg + arg.sin() - 1.0) / cos_arg } else { 0.0 };
        let omah = 1.0 - alpha * 0.5;
        let oma = 1.0 - alpha;
        Ok(Self {
            period,
            a1: omah * omah,
            b1: 2.0 * oma,
            c1: -(oma * oma),
            x1: 0.0,
            x2: 0.0,
            hp: 0.0,
            hp1: 0.0,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period)?, data))
    }
}

impl Indicator for TwoPoleDecycler {
    fn name(&self) -> &str {
        "DECYCLER2"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.hp = 0.0;
        self.hp1 = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for TwoPoleDecycler {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let diff = x - 2.0 * self.x1 + self.x2;
        let new_hp = if self.count < 2 { 0.0 } else { self.a1 * diff + self.b1 * self.hp + self.c1 * self.hp1 };
        self.hp1 = self.hp;
        self.hp = new_hp;
        self.x2 = self.x1;
        self.x1 = x;
        self.count += 1;
        self.value = x - new_hp;
        self.value
    }
}

impl MovingAverage for TwoPoleDecycler {
    fn period(&self) -> usize {
        self.period
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Display for TwoPoleDecycler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DECYCLER2({})", self.period)
    }
}
