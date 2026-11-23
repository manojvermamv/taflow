//! Calendar cycles that depend only on the bar time: lunar phase and solar cycle.
//!
//! Both read [`Bar::ts`] as UTC seconds since 1970-01-01 (the bar's open time) and ignore
//! the prices, so a bar with non-finite prices still gives a value. They implement
//! [`BarIndicator`]; `compute_times` runs on plain timestamps, and `value_at` gives the
//! value for one timestamp.

use std::f64::consts::PI;
use std::fmt::Display;

use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};

/// Julian centuries since J2000.0 for `ts` UTC seconds.
fn julian_centuries(ts: f64) -> f64 {
    let jd = ts / 86400.0 + 2440587.5;
    (jd - 2451545.0) / 36525.0
}

/// Implements the shared parts of a time-only indicator.
macro_rules! time_indicator {
    ($t:ty, $name:expr) => {
        impl $t {
            /// Creates the indicator. It has no parameters, so this never fails; it exists
            /// for the same shape as the other indicators. [`Default`] gives the same result.
            ///
            /// # Errors
            /// None.
            pub fn new_checked() -> IndicatorResult<Self> {
                Ok(Self { value: f64::NAN, count: 0 })
            }

            /// Batch version over bars: one value per bar, from [`Bar::ts`].
            ///
            /// # Errors
            /// None (kept for the same shape as the other indicators).
            pub fn compute_bars(bars: &[Bar]) -> IndicatorResult<Vec<f64>> {
                Ok(bars.iter().map(|b| Self::value_at(b.ts as f64)).collect())
            }

            /// Batch version over timestamps (UTC seconds; negative values are before 1970).
            ///
            /// # Errors
            /// None (kept for the same shape as the other indicators).
            pub fn compute_times(times: &[i64]) -> IndicatorResult<Vec<f64>> {
                Ok(times.iter().map(|&t| Self::value_at(t as f64)).collect())
            }

            /// Current value (NaN before the first bar).
            pub fn value(&self) -> f64 {
                self.value
            }
        }

        impl Default for $t {
            fn default() -> Self {
                Self::new_checked().expect("no parameters")
            }
        }

        impl Indicator for $t {
            fn name(&self) -> &str {
                $name
            }

            fn initialized(&self) -> bool {
                self.value.is_finite()
            }

            fn has_inputs(&self) -> bool {
                self.count > 0
            }

            fn reset(&mut self) {
                *self = Self::default();
            }
        }

        impl BarIndicator for $t {
            fn update_bar(&mut self, bar: &Bar) {
                self.value = Self::value_at(bar.ts as f64);
                self.count += 1;
            }
        }

        impl Display for $t {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, $name)
            }
        }
    };
}

/// Lunar phase (LUNAR): illuminated fraction of the Moon at the bar time, 0 (new moon) to
/// 1 (full moon).
///
/// From the Moon's mean longitude and the main perturbation terms (the six largest
/// longitude terms of the lunar theory) and the Sun's mean longitude, all as polynomials of
/// Julian centuries since J2000.0: the elongation `e = L_moon - L_sun` gives
/// `(1 - cos e) / 2`.
///
/// Uses [`Bar::ts`] as UTC seconds (see the module docs); prices are ignored. Bars made with
/// [`Bar::new`] have `ts = 0` (1970-01-01), so use [`Bar::with_ts`] to get real dates.
///
/// Warm-up: none.
///
/// Ported from mihakralj/pinescript (MIT), indicator `lunar`. The reference also draws
/// markers for new, full and quarter moons; those are not ported.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct LunarPhase {
    value: f64,
    count: usize,
}

/// Short name for [`LunarPhase`].
pub type LUNAR = LunarPhase;

impl LunarPhase {
    /// Illuminated fraction for `ts` UTC seconds (NaN if `ts` is not finite).
    pub fn value_at(ts: f64) -> f64 {
        if !ts.is_finite() {
            return f64::NAN;
        }
        let deg = PI / 180.0;
        let t = julian_centuries(ts);
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t3 * t;
        let lp = (218.3164477 + 481267.88123421 * t - 0.0015786 * t2 + t3 / 538841.0 - t4 / 65194000.0) % 360.0;
        let d = (297.8501921 + 445267.1114034 * t - 0.0018819 * t2 + t3 / 545868.0 - t4 / 113065000.0) % 360.0;
        let m = (357.5291092 + 35999.0502909 * t - 0.0001536 * t2 + t3 / 24490000.0) % 360.0;
        let mp = (134.9633964 + 477198.8675055 * t + 0.0087414 * t2 + t3 / 69699.0 - t4 / 14712000.0) % 360.0;
        let f = (93.272095 + 483202.0175233 * t - 0.0036539 * t2 - t3 / 3526000.0 + t4 / 863310000.0) % 360.0;
        let (d, m, mp, f) = (d * deg, m * deg, mp * deg, f * deg);
        let dl = 6288.016 * mp.sin()
            + 1274.242 * (2.0 * d - mp).sin()
            + 658.314 * (2.0 * d).sin()
            + 214.818 * (2.0 * mp).sin()
            + 186.986 * m.sin()
            + 109.154 * (2.0 * f).sin();
        let l_moon = lp + dl / 1000000.0;
        let l_sun = (280.46646 + 36000.76983 * t + 0.0003032 * t2) % 360.0;
        let phase_angle = ((l_moon - l_sun) % 360.0) * deg;
        (1.0 - phase_angle.cos()) / 2.0
    }
}

time_indicator!(LunarPhase, "LUNAR");

/// Solar cycle (SOLAR): sine of the Sun's apparent ecliptic longitude at the bar time.
///
/// -1 at the December solstice, 0 at the equinoxes, +1 at the June solstice. The longitude
/// is the Sun's mean longitude plus the equation of centre (three terms of the mean
/// anomaly), all as polynomials of Julian centuries since J2000.0.
///
/// Uses [`Bar::ts`] as UTC seconds (see the module docs); prices are ignored. Bars made with
/// [`Bar::new`] have `ts = 0` (1970-01-01), so use [`Bar::with_ts`] to get real dates.
///
/// Warm-up: none.
///
/// Ported from mihakralj/pinescript (MIT), indicator `solar`. The reference also draws
/// solstice and equinox markers; those are not ported.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct SolarCycle {
    value: f64,
    count: usize,
}

/// Short name for [`SolarCycle`].
pub type SOLAR = SolarCycle;

impl SolarCycle {
    /// Solar cycle value for `ts` UTC seconds (NaN if `ts` is not finite).
    pub fn value_at(ts: f64) -> f64 {
        if !ts.is_finite() {
            return f64::NAN;
        }
        let wrap = |v: f64| ((v % 360.0) + 360.0) % 360.0;
        let t = julian_centuries(ts);
        let l0 = wrap(280.46646 + 36000.76983 * t + 0.0003032 * t * t);
        let m = wrap(357.52911 + 35999.05029 * t - 0.0001537 * t * t - 0.00000025 * t * t * t);
        let m_rad = (m * PI) / 180.0;
        let c = (1.914602 - 0.004817 * t - 0.000014 * t * t) * m_rad.sin()
            + (0.019993 - 0.000101 * t) * (2.0 * m_rad).sin()
            + 0.000289 * (3.0 * m_rad).sin();
        let lambda = wrap(l0 + c);
        ((lambda * PI) / 180.0).sin()
    }
}

time_indicator!(SolarCycle, "SOLAR");
