//! Ehlers' Swiss Army Knife: one second-order recursion that becomes nine different filters.

use std::f64::consts::PI;
use std::fmt::Display;

use super::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::{check_period, check_range};

/// The filter a [`SwissArmyKnifeFilter`] computes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SwissArmyKnifeMode {
    /// Exponential moving average.
    Ema,
    /// Simple moving average over `n` bars (recursive form).
    Sma,
    /// Two-pole Gaussian low-pass.
    Gauss,
    /// Two-pole Butterworth low-pass.
    Butter,
    /// Two-pole FIR smoother `(x + 2 x[1] + x[2]) / 4` scaled by `alpha^2`.
    Smooth,
    /// One-pole high-pass.
    Hp,
    /// Two-pole high-pass.
    TwoPoleHp,
    /// Band-pass (the default).
    #[default]
    Bp,
    /// Band-stop.
    Bs,
}

impl SwissArmyKnifeMode {
    /// Looks a mode up by its short name: `EMA`, `SMA`, `Gauss`, `Butter`, `Smooth`, `HP`,
    /// `2PHP`, `BP` or `BS` (exact spelling). Returns `None` for any other name.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "EMA" => Self::Ema,
            "SMA" => Self::Sma,
            "Gauss" => Self::Gauss,
            "Butter" => Self::Butter,
            "Smooth" => Self::Smooth,
            "HP" => Self::Hp,
            "2PHP" => Self::TwoPoleHp,
            "BP" => Self::Bp,
            "BS" => Self::Bs,
            _ => return None,
        })
    }

    /// The short name of the mode (the inverse of [`from_name`](Self::from_name)).
    pub fn name(self) -> &'static str {
        match self {
            Self::Ema => "EMA",
            Self::Sma => "SMA",
            Self::Gauss => "Gauss",
            Self::Butter => "Butter",
            Self::Smooth => "Smooth",
            Self::Hp => "HP",
            Self::TwoPoleHp => "2PHP",
            Self::Bp => "BP",
            Self::Bs => "BS",
        }
    }
}

/// Ehlers Swiss Army Knife filter (SAK).
///
/// One recursion, `y = c0 (b0 x + b1 x[1] + b2 x[2]) + a1 y[1] + a2 y[2]`, whose coefficients
/// select the filter ([`SwissArmyKnifeMode`]). With `w = 2 pi / period`:
///
/// - band-pass / band-stop: `g = 1 / cos(w delta)`, `beta = cos w`,
///   `alpha = g - sqrt(g^2 - 1)`; BP: `c0 = (1 - alpha) / 2`, `b = (1, 0, -1)`; BS:
///   `c0 = (1 + alpha) / 2`, `b = (1, -2 beta, 1)`; both `a1 = beta (1 + alpha)`, `a2 = -alpha`.
/// - Gauss, Butter and 2PHP: `beta = 2.415 (1 - cos w)`, `alpha = -beta + sqrt(beta^2 + 2 beta)`;
///   Gauss `c0 = alpha^2`, `b = (1, 0, 0)`; Butter `c0 = alpha^2 / 4`, `b = (1, 2, 1)`; 2PHP
///   `c0 = (1 - alpha / 2)^2`, `b = (1, -2, 1)`; all `a1 = 2 (1 - alpha)`,
///   `a2 = -(1 - alpha)^2`.
/// - EMA, HP and Smooth: `alpha = (cos w + sin w - 1) / cos w`; EMA `c0 = 1`, `b = (alpha, 0, 0)`,
///   `a1 = 1 - alpha`; HP `c0 = 1 - alpha / 2`, `b = (1, -1, 0)`, `a1 = 1 - alpha`; Smooth
///   `c0 = alpha^2 / 4`, `b = (1, 2, 1)`, no feedback.
/// - SMA: `y = (x - x[n]) / n + y[1]`.
///
/// The reference applies it to the close. A non-finite result gives NaN and is stored as 0.
///
/// Warm-up: earlier inputs and outputs that do not exist count as 0, so there is a value
/// from the first input on (the band-pass and high-pass settle toward zero, the low-pass
/// modes rise from 0 toward the price).
///
/// Ported from mihakralj/pinescript (MIT), indicator `sak`.
///
/// Streaming: O(1) per update; memory O(n) in SMA mode, constant otherwise.
#[derive(Debug, Clone)]
pub struct SwissArmyKnifeFilter {
    mode: SwissArmyKnifeMode,
    period: usize,
    n: usize,
    delta: f64,
    c0: f64,
    c1: f64,
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    hist: RingBuffer<f64>,
    r1: f64,
    r2: f64,
    value: f64,
    count: usize,
}

/// Short name for [`SwissArmyKnifeFilter`].
pub type SAK = SwissArmyKnifeFilter;

impl SwissArmyKnifeFilter {
    /// Default mode (band-pass).
    pub const DEFAULT_MODE: SwissArmyKnifeMode = SwissArmyKnifeMode::Bp;
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default SMA length (SMA mode only).
    pub const DEFAULT_N: usize = 10;
    /// Default bandwidth (BP and BS modes only).
    pub const DEFAULT_DELTA: f64 = 0.1;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    ///   is below 2 or `n` is 0 (or either is above
    ///   [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD)).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `delta`
    ///   is not finite or below 0.01, or if the mode's coefficients are not finite for this
    ///   `period` (for example EMA with period 4, where `cos w` is 0).
    pub fn new_checked(mode: SwissArmyKnifeMode, period: usize, n: usize, delta: f64) -> IndicatorResult<Self> {
        use SwissArmyKnifeMode as M;
        check_period("period", period, 2)?;
        check_period("n", n, 1)?;
        check_range("delta", delta, 0.01, f64::MAX, "must be finite and >= 0.01")?;
        let two_pi = 2.0 * PI;
        let safe_div = |a: f64, b: f64| if b.is_finite() && b.abs() > 1e-12 { a / b } else { f64::NAN };
        let p = period as f64;
        let (alpha, beta1) = match mode {
            M::Bp | M::Bs => {
                let gamma1 = safe_div(1.0, (two_pi * delta / p).cos());
                let beta1 = (two_pi / p).cos();
                (gamma1 - (gamma1 * gamma1 - 1.0).max(0.0).sqrt(), beta1)
            }
            M::Gauss | M::Butter | M::TwoPoleHp => {
                let beta1 = 2.415 * (1.0 - (two_pi / p).cos());
                (-beta1 + (beta1 * beta1 + 2.0 * beta1).max(0.0).sqrt(), beta1)
            }
            _ => {
                let cos_w = (two_pi / p).cos();
                (safe_div(cos_w + (two_pi / p).sin() - 1.0, cos_w), 0.0)
            }
        };
        let (mut c0, mut c1, mut b0, mut b1, mut b2, mut a1, mut a2) = (1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0);
        match mode {
            M::Ema => {
                b0 = alpha;
                a1 = 1.0 - alpha;
            }
            M::Sma => {
                c1 = 1.0 / n as f64;
                b0 = 1.0 / n as f64;
                a1 = 1.0;
            }
            M::Gauss => {
                c0 = alpha * alpha;
                a1 = 2.0 * (1.0 - alpha);
                a2 = -(1.0 - alpha) * (1.0 - alpha);
            }
            M::Butter => {
                c0 = alpha * alpha / 4.0;
                b1 = 2.0;
                b2 = 1.0;
                a1 = 2.0 * (1.0 - alpha);
                a2 = -(1.0 - alpha) * (1.0 - alpha);
            }
            M::Smooth => {
                c0 = alpha * alpha / 4.0;
                b1 = 2.0;
                b2 = 1.0;
            }
            M::Hp => {
                c0 = 1.0 - alpha / 2.0;
                b1 = -1.0;
                a1 = 1.0 - alpha;
            }
            M::TwoPoleHp => {
                c0 = (1.0 - alpha / 2.0) * (1.0 - alpha / 2.0);
                b1 = -2.0;
                b2 = 1.0;
                a1 = 2.0 * (1.0 - alpha);
                a2 = -(1.0 - alpha) * (1.0 - alpha);
            }
            M::Bp => {
                c0 = (1.0 - alpha) / 2.0;
                b2 = -1.0;
                a1 = beta1 * (1.0 + alpha);
                a2 = -alpha;
            }
            M::Bs => {
                c0 = (1.0 + alpha) / 2.0;
                b1 = -2.0 * beta1;
                b2 = 1.0;
                a1 = beta1 * (1.0 + alpha);
                a2 = -alpha;
            }
        }
        if ![c0, c1, b0, b1, b2, a1, a2].iter().all(|c| c.is_finite()) {
            return Err(IndicatorError::InvalidParameter {
                name: "period",
                value: p,
                reason: "gives non-finite filter coefficients for this mode",
            });
        }
        let cap = if mode == M::Sma { n } else { 2 };
        Ok(Self {
            mode,
            period,
            n,
            delta,
            c0,
            c1,
            b0,
            b1,
            b2,
            a1,
            a2,
            hist: RingBuffer::new(cap),
            r1: 0.0,
            r2: 0.0,
            value: f64::NAN,
            count: 0,
        })
    }

    /// The selected mode.
    pub fn mode(&self) -> SwissArmyKnifeMode {
        self.mode
    }

    /// Batch version: runs the streaming filter over `data` (the reference uses the close).
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        mode: SwissArmyKnifeMode,
        period: usize,
        n: usize,
        delta: f64,
    ) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(mode, period, n, delta)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let res = if self.mode == SwissArmyKnifeMode::Sma {
            // x[n]: the input n bars back, 0 before the first input.
            let s_n = if self.hist.is_full() { self.hist.oldest().unwrap_or(0.0) } else { 0.0 };
            self.c1 * x + self.a1 * self.r1 - self.c1 * s_n
        } else {
            let s1 = self.hist.get_back(0).unwrap_or(0.0);
            let s2 = self.hist.get_back(1).unwrap_or(0.0);
            self.c0 * (self.b0 * x + self.b1 * s1 + self.b2 * s2) + self.a1 * self.r1 + self.a2 * self.r2
        };
        self.hist.push(x);
        self.r2 = self.r1;
        self.r1 = if res.is_finite() { res } else { 0.0 };
        if res.is_finite() {
            res
        } else {
            f64::NAN
        }
    }

    fn clear(&mut self) {
        self.hist.clear();
        self.r1 = 0.0;
        self.r2 = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for SwissArmyKnifeFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_MODE, Self::DEFAULT_PERIOD, Self::DEFAULT_N, Self::DEFAULT_DELTA)
            .expect("default parameters are valid")
    }
}

single_output_filter!(SwissArmyKnifeFilter, "SAK");

impl Display for SwissArmyKnifeFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SAK({}, {}, {}, {})", self.mode.name(), self.period, self.n, self.delta)
    }
}
