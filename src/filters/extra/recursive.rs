//! Small recursive filters: the modular filter, a second-order notch and the One Euro filter.

use std::f64::consts::PI;
use std::fmt::Display;

use super::run_slice;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::{check_period, check_range};

// =========================================================================
// Modular filter
// =========================================================================

/// Modular filter (MODF): two one-sided exponential bands and a latched side.
///
/// With `alpha = 2 / (period + 1)` and input `a` (the price, or with `feedback` on,
/// `fb_weight * x + (1 - fb_weight) * out[1]`):
///
/// ```text
/// b = max(a, alpha a + (1 - alpha) b[1])     (snaps up to price)
/// c = min(a, alpha a + (1 - alpha) c[1])     (snaps down to price)
/// os = 1 if a == b, 0 if a == c, else os[1]
/// out = os (beta b + (1 - beta) c) + (1 - os) (beta c + (1 - beta) b)
/// ```
///
/// `beta = 1` gives a smooth filter, `beta = 0` a trailing stop.
///
/// Warm-up: `b`, `c`, `os` and the output start at 0, so the first values are pulled toward
/// 0 (this follows the reference). There is a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `modf`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct ModularFilter {
    period: usize,
    beta: f64,
    feedback: bool,
    fb_weight: f64,
    alpha: f64,
    b: f64,
    c: f64,
    os: f64,
    ts: f64,
    value: f64,
    count: usize,
}

/// Short name for [`ModularFilter`].
pub type MODF = ModularFilter;

impl ModularFilter {
    /// Default smoothing period.
    pub const DEFAULT_PERIOD: usize = 14;
    /// Default blend weight.
    pub const DEFAULT_BETA: f64 = 0.8;
    /// Default for the feedback switch.
    pub const DEFAULT_FEEDBACK: bool = false;
    /// Default feedback weight (used only with feedback on).
    pub const DEFAULT_FB_WEIGHT: f64 = 0.5;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    ///   is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `beta`
    ///   is not finite or outside `0..=1`, or `fb_weight` is not finite or outside `0.01..=1`.
    pub fn new_checked(period: usize, beta: f64, feedback: bool, fb_weight: f64) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        check_range("beta", beta, 0.0, 1.0, "must be finite and in 0..=1")?;
        check_range("fb_weight", fb_weight, 0.01, 1.0, "must be finite and in 0.01..=1")?;
        Ok(Self {
            period,
            beta,
            feedback,
            fb_weight,
            alpha: 2.0 / (period as f64 + 1.0),
            b: 0.0,
            c: 0.0,
            os: 0.0,
            ts: 0.0,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, beta: f64, feedback: bool, fb_weight: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, beta, feedback, fb_weight)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let a = if self.feedback { self.fb_weight * x + (1.0 - self.fb_weight) * self.ts } else { x };
        let alpha = self.alpha;
        let one_minus = 1.0 - alpha;
        let ema_b = alpha * a + one_minus * self.b;
        self.b = if a > ema_b { a } else { ema_b };
        let ema_c = alpha * a + one_minus * self.c;
        self.c = if a < ema_c { a } else { ema_c };
        if a == self.b {
            self.os = 1.0;
        } else if a == self.c {
            self.os = 0.0;
        }
        let beta = self.beta;
        let upper = beta * self.b + (1.0 - beta) * self.c;
        let lower = beta * self.c + (1.0 - beta) * self.b;
        self.ts = self.os * upper + (1.0 - self.os) * lower;
        self.ts
    }

    fn clear(&mut self) {
        self.b = 0.0;
        self.c = 0.0;
        self.os = 0.0;
        self.ts = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for ModularFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_BETA, Self::DEFAULT_FEEDBACK, Self::DEFAULT_FB_WEIGHT)
            .expect("default parameters are valid")
    }
}

single_output_filter!(ModularFilter, "MODF");

impl Display for ModularFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MODF({}, {}, {}, {})", self.period, self.beta, self.feedback, self.fb_weight)
    }
}

// =========================================================================
// Notch
// =========================================================================

/// Second-order IIR notch filter (NOTCH): removes one cycle length and leaves the rest
/// nearly untouched.
///
/// With `w = 2 pi / period`, `t = tan(clamp(bandwidth * w / 2, 0.0001, 0.499 pi))`,
/// `alpha = (1 - t) / (1 + t)`, `a1 = -2 cos(w) alpha`, `a2 = alpha^2` and
/// `b0 = b2 = (1 + alpha^2) / 2`, `b1 = a1`:
/// `y = b0 x + b1 x[1] + b2 x[2] - a1 y[1] - a2 y[2]`. `bandwidth` is the notch width as a
/// fraction of its centre frequency.
///
/// Warm-up: on the first input the earlier inputs and outputs are all set to the input, so
/// the filter starts at rest; there is a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `notch`.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct NotchFilter {
    period: usize,
    bandwidth: f64,
    a1: f64,
    a2: f64,
    b0: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
    value: f64,
    count: usize,
}

/// Short name for [`NotchFilter`].
pub type NOTCH = NotchFilter;

impl NotchFilter {
    /// Default cycle length to remove.
    pub const DEFAULT_PERIOD: usize = 14;
    /// Default relative bandwidth.
    pub const DEFAULT_BANDWIDTH: f64 = 0.3;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    ///   is below 2 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `bandwidth` is not finite or outside `0.01..=0.99`.
    pub fn new_checked(period: usize, bandwidth: f64) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        check_range("bandwidth", bandwidth, 0.01, 0.99, "must be finite and in 0.01..=0.99")?;
        let omega = 2.0 * PI / period as f64;
        let bw_abs = bandwidth * omega;
        let tan_arg = (bw_abs / 2.0).clamp(0.0001, PI * 0.499);
        let t = tan_arg.tan();
        let alpha = (1.0 - t) / (1.0 + t);
        let a1 = -2.0 * omega.cos() * alpha;
        Ok(Self {
            period,
            bandwidth,
            a1,
            a2: alpha * alpha,
            b0: (1.0 + alpha * alpha) / 2.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], period: usize, bandwidth: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(period, bandwidth)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        if self.count == 0 {
            self.x1 = x;
            self.x2 = x;
            self.y1 = x;
            self.y2 = x;
        }
        let y = self.b0 * x + self.a1 * self.x1 + self.b0 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.y2 = self.y1;
        self.y1 = y;
        self.x2 = self.x1;
        self.x1 = x;
        if y.is_finite() {
            y
        } else {
            f64::NAN
        }
    }

    fn clear(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for NotchFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_BANDWIDTH).expect("default parameters are valid")
    }
}

single_output_filter!(NotchFilter, "NOTCH");

impl Display for NotchFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NOTCH({}, {})", self.period, self.bandwidth)
    }
}

// =========================================================================
// One Euro
// =========================================================================

/// One Euro filter (ONEEURO): an exponential smoother whose cutoff rises with speed.
///
/// The speed is the input difference smoothed with `alpha_d = r_d / (r_d + 1)`,
/// `r_d = 2 pi d_cutoff`: `dx_hat = alpha_d (x - x[1]) + (1 - alpha_d) dx_hat[1]`. The cutoff
/// is `fc = min_cutoff + beta |dx_hat|`, and with `alpha = r / (r + 1)`, `r = 2 pi fc`, the
/// output is `alpha x + (1 - alpha) out[1]`. A low `min_cutoff` removes jitter when price is
/// still; a high `beta` removes lag when price moves fast.
///
/// Warm-up: the first output is the input (speed 0); there is a value from the first input
/// on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `oneeuro`. The reference restarts from
/// the next input after a missing one; here a non-finite input is skipped like everywhere in
/// this crate.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct OneEuroFilter {
    min_cutoff: f64,
    beta: f64,
    d_cutoff: f64,
    alpha_d: f64,
    dx_hat: f64,
    x_prev: f64,
    value: f64,
    count: usize,
}

/// Short name for [`OneEuroFilter`].
pub type ONEEURO = OneEuroFilter;

impl OneEuroFilter {
    /// Default minimum cutoff frequency.
    pub const DEFAULT_MIN_CUTOFF: f64 = 1.0;
    /// Default speed coefficient.
    pub const DEFAULT_BETA: f64 = 0.007;
    /// Default cutoff frequency of the speed estimate.
    pub const DEFAULT_D_CUTOFF: f64 = 1.0;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if a
    /// parameter is not finite, `min_cutoff` or `d_cutoff` is below 0.001, or `beta` is
    /// negative.
    pub fn new_checked(min_cutoff: f64, beta: f64, d_cutoff: f64) -> IndicatorResult<Self> {
        check_range("min_cutoff", min_cutoff, 0.001, f64::MAX, "must be finite and >= 0.001")?;
        check_range("beta", beta, 0.0, f64::MAX, "must be finite and >= 0")?;
        check_range("d_cutoff", d_cutoff, 0.001, f64::MAX, "must be finite and >= 0.001")?;
        let r_d = 2.0 * PI * d_cutoff;
        Ok(Self {
            min_cutoff,
            beta,
            d_cutoff,
            alpha_d: r_d / (r_d + 1.0),
            dx_hat: 0.0,
            x_prev: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], min_cutoff: f64, beta: f64, d_cutoff: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(min_cutoff, beta, d_cutoff)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        if !self.value.is_finite() {
            self.x_prev = x;
            self.dx_hat = 0.0;
            return x;
        }
        let dx = x - self.x_prev;
        self.dx_hat = self.alpha_d * dx + (1.0 - self.alpha_d) * self.dx_hat;
        let fc = self.min_cutoff + self.beta * self.dx_hat.abs();
        let r = 2.0 * PI * fc;
        let alpha = r / (r + 1.0);
        self.x_prev = x;
        alpha * x + (1.0 - alpha) * self.value
    }

    fn clear(&mut self) {
        self.dx_hat = 0.0;
        self.x_prev = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for OneEuroFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_MIN_CUTOFF, Self::DEFAULT_BETA, Self::DEFAULT_D_CUTOFF).expect("default parameters are valid")
    }
}

single_output_filter!(OneEuroFilter, "ONEEURO");

impl Display for OneEuroFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ONEEURO({}, {}, {})", self.min_cutoff, self.beta, self.d_cutoff)
    }
}
