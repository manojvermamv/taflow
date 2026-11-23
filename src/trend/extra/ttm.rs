use std::fmt::Display;

use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// TTM Trend.
///
/// An EMA of the price (`alpha = 2 / (period + 1)`, seeded with the first price; the
/// original uses `hlc3` as its default price) with its slope sign as the trend
/// (`1.0`, `-1.0`, or `0.0` when flat) and a band around it whose half-width is
/// `ema * strength / 100`, where `strength = |ema - ema_prev| / max(ema_prev, 1e-10) * 100`.
///
/// Warm-up: values from the first input on; the first bar has a zero slope (trend 0 and a
/// zero-width band).
///
/// Ported from mihakralj/pinescript (MIT), indicators `ttm` and `ttmtrend` (the two give
/// identical numbers).
///
/// Streaming: O(1) per update and O(1) memory.
#[derive(Debug, Clone)]
pub struct TtmTrend {
    period: usize,
    alpha: f64,
    ema: f64,
    trend: f64,
    upper: f64,
    lower: f64,
    count: usize,
}

/// Short name for [`TtmTrend`].
pub type TTM = TtmTrend;

impl TtmTrend {
    /// Default EMA period.
    pub const DEFAULT_PERIOD: usize = 6;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self {
            period,
            alpha: 2.0 / (period as f64 + 1.0),
            ema: f64::NAN,
            trend: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
            count: 0,
        })
    }

    /// Slope sign of the EMA: `1.0`, `-1.0` or `0.0` (NaN before the first input).
    pub fn trend(&self) -> f64 {
        self.trend
    }

    /// Upper band (NaN before the first input).
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower band (NaN before the first input).
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(ttm, upper, lower, trend)`, one value per input. A non-finite input gives
    /// NaN at that position in all four and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    #[allow(clippy::type_complexity)]
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period)?;
        let n = data.len();
        let (mut t, mut u, mut l, mut d) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for &x in data {
            if x.is_finite() {
                t.push(ind.update_raw(x));
                u.push(ind.upper);
                l.push(ind.lower);
                d.push(ind.trend);
            } else {
                for v in [&mut t, &mut u, &mut l, &mut d] {
                    v.push(f64::NAN);
                }
            }
        }
        Ok((t, u, l, d))
    }
}

impl Default for TtmTrend {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("valid defaults")
    }
}

impl Indicator for TtmTrend {
    fn name(&self) -> &str {
        "TTM"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.ema = f64::NAN;
        self.trend = f64::NAN;
        self.upper = f64::NAN;
        self.lower = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for TtmTrend {
    /// The EMA line.
    fn value(&self) -> f64 {
        self.ema
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.ema;
        }
        if self.count == 0 {
            self.ema = x;
        }
        let prev = self.ema;
        self.ema += self.alpha * (x - self.ema);
        let delta = self.ema - prev;
        self.trend = super::sign(delta);
        let strength = (delta.abs() / prev.max(1e-10)) * 100.0;
        if strength.is_finite() {
            let half = self.ema * strength * 0.01;
            self.upper = self.ema + half;
            self.lower = self.ema - half;
        } else {
            self.upper = f64::NAN;
            self.lower = f64::NAN;
        }
        self.count += 1;
        self.ema
    }
}

impl Display for TtmTrend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TTM({})", self.period)
    }
}
