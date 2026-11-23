use std::f64::consts::PI;
use std::fmt::Display;

use super::shared1::run_values;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Two-pole Butterworth high-pass coefficients `(a1, b1, c1)` for one cutoff period, or
/// `None` when the cosine term is 0 or not finite.
fn hp_coeffs(period: usize) -> Option<(f64, f64, f64)> {
    let arg = (0.707 * 2.0 * PI) / period as f64;
    let cos_arg = arg.cos();
    if !cos_arg.is_finite() || cos_arg == 0.0 {
        return None;
    }
    let alpha = (cos_arg + arg.sin() - 1.0) / cos_arg;
    let omah = 1.0 - alpha * 0.5;
    let oma = 1.0 - alpha;
    Some((omah * omah, 2.0 * oma, -(oma * oma)))
}

/// Ehlers Decycler Oscillator (DECO).
///
/// The difference between two two-pole Butterworth high-pass filters of the price, one cut
/// at `long_period` and one at `short_period`: `hp_long - hp_short`. Only the cycles between
/// the two periods survive, and the trend is removed.
///
/// Both filters output 0 on the first two prices (before two earlier prices exist); there
/// is a value from the first price on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `deco`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct EhlersDecyclerOscillator {
    short_period: usize,
    long_period: usize,
    cs: (f64, f64, f64),
    cl: (f64, f64, f64),
    x1: f64,
    x2: f64,
    hp_s: f64,
    hp_s1: f64,
    hp_l: f64,
    hp_l1: f64,
    count: usize,
    value: f64,
}

/// Short name for [`EhlersDecyclerOscillator`].
pub type DECO = EhlersDecyclerOscillator;

impl EhlersDecyclerOscillator {
    /// Default short cutoff period.
    pub const DEFAULT_SHORT_PERIOD: usize = 30;
    /// Default long cutoff period.
    pub const DEFAULT_LONG_PERIOD: usize = 60;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if
    ///   `short_period` is 0, or a period is above
    ///   [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `long_period` is below 2, `short_period >= long_period`, or a period gives a
    ///   degenerate filter (cosine term of 0).
    pub fn new_checked(short_period: usize, long_period: usize) -> IndicatorResult<Self> {
        check_period("short_period", short_period, 1)?;
        check_period("long_period", long_period, 2)?;
        if short_period >= long_period {
            return Err(IndicatorError::InvalidParameter {
                name: "short_period",
                value: short_period as f64,
                reason: "must be < long_period",
            });
        }
        let degenerate = |name, p: usize| IndicatorError::InvalidParameter {
            name,
            value: p as f64,
            reason: "gives a degenerate high-pass filter",
        };
        let cs = hp_coeffs(short_period).ok_or_else(|| degenerate("short_period", short_period))?;
        let cl = hp_coeffs(long_period).ok_or_else(|| degenerate("long_period", long_period))?;
        Ok(Self {
            short_period,
            long_period,
            cs,
            cl,
            x1: 0.0,
            x2: 0.0,
            hp_s: 0.0,
            hp_s1: 0.0,
            hp_l: 0.0,
            hp_l1: 0.0,
            count: 0,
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
    pub fn compute_slice(data: &[f64], short_period: usize, long_period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(short_period, long_period)?, data))
    }
}

impl Default for EhlersDecyclerOscillator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_SHORT_PERIOD, Self::DEFAULT_LONG_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for EhlersDecyclerOscillator {
    fn name(&self) -> &str {
        "DECO"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.hp_s = 0.0;
        self.hp_s1 = 0.0;
        self.hp_l = 0.0;
        self.hp_l1 = 0.0;
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for EhlersDecyclerOscillator {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let diff = x - 2.0 * self.x1 + self.x2;
        let (new_s, new_l) = if self.count < 2 {
            (0.0, 0.0)
        } else {
            let (a, b, c) = self.cs;
            let s = a * diff + b * self.hp_s + c * self.hp_s1;
            let (a, b, c) = self.cl;
            (s, a * diff + b * self.hp_l + c * self.hp_l1)
        };
        self.hp_s1 = self.hp_s;
        self.hp_s = new_s;
        self.hp_l1 = self.hp_l;
        self.hp_l = new_l;
        self.x2 = self.x1;
        self.x1 = x;
        self.count += 1;
        self.value = new_l - new_s;
        self.value
    }
}

impl Display for EhlersDecyclerOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DECO({}, {})", self.short_period, self.long_period)
    }
}
