//! Band-pass FIR filters of the business-cycle kind: Baxter-King and
//! Christiano-Fitzgerald, both in a causal (trailing) form.

use std::f64::consts::PI;
use std::fmt::Display;

use super::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Checks `p_low >= 2` and `p_high > p_low`.
fn check_band(p_low: usize, p_high: usize) -> IndicatorResult<()> {
    check_period("p_low", p_low, 2)?;
    check_period("p_high", p_high, 3)?;
    if p_high <= p_low {
        return Err(IndicatorError::InvalidParameter {
            name: "p_high",
            value: p_high as f64,
            reason: "must be greater than p_low",
        });
    }
    Ok(())
}

// =========================================================================
// Baxter-King
// =========================================================================

/// Baxter-King band-pass filter (BAXTERKING), trailing form.
///
/// The symmetric filter with `2K + 1` weights keeps cycles between `p_low` and `p_high`
/// bars. Ideal weights: `B0 = (b - a) / pi`, `Bj = (sin(j b) - sin(j a)) / (pi j)` with
/// `a = 2 pi / p_high`, `b = 2 pi / p_low`; each has `theta = (B0 + 2 sum Bj) / (2K + 1)`
/// subtracted so the weights sum to zero (this also removes a linear trend).
///
/// The filter is centred on the bar `K` bars back and uses the `2K + 1` most recent
/// inputs, so the value at bar `t` is the cycle estimate for bar `t - K`, delivered without
/// using any future data (it lags by `K` bars).
///
/// Warm-up: NaN until `2K + 1` inputs have been seen.
///
/// Ported from mihakralj/pinescript (MIT), indicator `baxterking` (the reference applies it
/// to the close).
///
/// Streaming: O(`K`) per update; memory O(`K`).
#[derive(Debug, Clone)]
pub struct BaxterKingFilter {
    p_low: usize,
    p_high: usize,
    k: usize,
    weights: Vec<f64>,
    window: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`BaxterKingFilter`].
pub type BAXTERKING = BaxterKingFilter;

impl BaxterKingFilter {
    /// Default shortest cycle passed (bars).
    pub const DEFAULT_P_LOW: usize = 6;
    /// Default longest cycle passed (bars).
    pub const DEFAULT_P_HIGH: usize = 32;
    /// Default half-length `K` (number of leads and lags).
    pub const DEFAULT_K: usize = 12;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `p_low`
    ///   is below 2, `p_high` is not above `p_low`, `k` is 0, or any of them is above
    ///   [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(p_low: usize, p_high: usize, k: usize) -> IndicatorResult<Self> {
        check_band(p_low, p_high)?;
        check_period("k", k, 1)?;
        let a = 2.0 * PI / p_high as f64;
        let b = 2.0 * PI / p_low as f64;
        let mut ideal = vec![0.0; k + 1];
        ideal[0] = (b - a) / PI;
        let mut sum_bj = 0.0;
        for (j, w) in ideal.iter_mut().enumerate().skip(1) {
            let jf = j as f64;
            *w = ((jf * b).sin() - (jf * a).sin()) / (PI * jf);
            sum_bj += *w;
        }
        let theta = (ideal[0] + 2.0 * sum_bj) / (2 * k + 1) as f64;
        let weights = ideal.iter().map(|w| w - theta).collect();
        Ok(Self { p_low, p_high, k, weights, window: RingBuffer::new(2 * k + 1), value: f64::NAN, count: 0 })
    }

    /// Batch version: runs the streaming filter over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], p_low: usize, p_high: usize, k: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(p_low, p_high, k)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.window.push(x);
        if !self.window.is_full() {
            return f64::NAN;
        }
        let k = self.k;
        let w = &self.window;
        let mut acc = self.weights[0] * w[k];
        for j in 1..=k {
            acc += self.weights[j] * (w[k - j] + w[k + j]);
        }
        acc
    }

    fn clear(&mut self) {
        self.window.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for BaxterKingFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_P_LOW, Self::DEFAULT_P_HIGH, Self::DEFAULT_K).expect("default parameters are valid")
    }
}

single_output_filter!(BaxterKingFilter, "BAXTERKING");

impl Display for BaxterKingFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BAXTERKING({}, {}, {})", self.p_low, self.p_high, self.k)
    }
}

// =========================================================================
// Christiano-Fitzgerald
// =========================================================================

/// Christiano-Fitzgerald band-pass filter (CFITZ), one-sided (trailing) form.
///
/// Estimates the cycle between `p_low` and `p_high` bars at the newest bar from past data
/// only. With `wl = 2 pi / p_high`, `wh = 2 pi / p_low`, `B0 = (wh - wl) / pi` and
/// `Bj = (sin(j wh) - sin(j wl)) / (pi j)`:
/// `c = B0 / 2 * x + sum_{j=1..J} Bj x[j] + Bt * x[D]`, where `J = min(max_lookback - 1, n - 1)`,
/// `D = min(n, max_lookback)` (`n` = inputs before this one) and the endpoint weight
/// `Bt = -B0 / 2 - sum_{j=1..J} Bj` makes all weights sum to zero.
///
/// Warm-up: the first output is 0 and the second `B0 / 2 * (x - x[1])`; until
/// `max_lookback` inputs exist the endpoint is the first input.
///
/// Ported from mihakralj/pinescript (MIT), indicator `cfitz` (the reference applies it to
/// the close).
///
/// Streaming: O(`max_lookback`) per update (weighted window sum); memory O(`max_lookback`).
#[derive(Debug, Clone)]
pub struct ChristianoFitzgeraldFilter {
    p_low: usize,
    p_high: usize,
    max_lookback: usize,
    b0: f64,
    bj: Vec<f64>,
    bj_prefix: Vec<f64>,
    window: RingBuffer<f64>,
    value: f64,
    count: usize,
}

/// Short name for [`ChristianoFitzgeraldFilter`].
pub type CFITZ = ChristianoFitzgeraldFilter;

impl ChristianoFitzgeraldFilter {
    /// Default shortest cycle passed (bars).
    pub const DEFAULT_P_LOW: usize = 6;
    /// Default longest cycle passed (bars).
    pub const DEFAULT_P_HIGH: usize = 32;
    /// Default maximum history used (bars).
    pub const DEFAULT_MAX_LOOKBACK: usize = 500;
    /// Largest accepted `max_lookback`.
    pub const MAX_LOOKBACK: usize = 5000;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `p_low`
    ///   is below 2, `p_high` is not above `p_low`, or either is above
    ///   [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `max_lookback` is below 10 or above [`Self::MAX_LOOKBACK`].
    pub fn new_checked(p_low: usize, p_high: usize, max_lookback: usize) -> IndicatorResult<Self> {
        check_band(p_low, p_high)?;
        check_period("max_lookback", max_lookback, 10)?;
        if max_lookback > Self::MAX_LOOKBACK {
            return Err(IndicatorError::InvalidParameter {
                name: "max_lookback",
                value: max_lookback as f64,
                reason: "must be <= 5000",
            });
        }
        let wl = 2.0 * PI / p_high as f64;
        let wh = 2.0 * PI / p_low as f64;
        let max_j = max_lookback - 1;
        let mut bj = vec![0.0; max_j + 1];
        let mut bj_prefix = vec![0.0; max_j + 1];
        for j in 1..=max_j {
            let jf = j as f64;
            bj[j] = ((jf * wh).sin() - (jf * wl).sin()) / (PI * jf);
            bj_prefix[j] = bj_prefix[j - 1] + bj[j];
        }
        Ok(Self {
            p_low,
            p_high,
            max_lookback,
            b0: (wh - wl) / PI,
            bj,
            bj_prefix,
            window: RingBuffer::new(max_lookback + 1),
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
    pub fn compute_slice(
        data: &[f64],
        p_low: usize,
        p_high: usize,
        max_lookback: usize,
    ) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(p_low, p_high, max_lookback)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        self.window.push(x);
        let i = self.count;
        let w = &self.window;
        match i {
            0 => 0.0,
            1 => 0.5 * self.b0 * (x - w[1]),
            _ => {
                let mut sum = 0.5 * self.b0 * x;
                let j_max = (self.max_lookback - 1).min(i - 1);
                for j in 1..=j_max {
                    sum += self.bj[j] * w[j];
                }
                let btilde = -0.5 * self.b0 - self.bj_prefix[j_max];
                let depth = i.min(self.max_lookback);
                sum + btilde * w[depth]
            }
        }
    }

    fn clear(&mut self) {
        self.window.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for ChristianoFitzgeraldFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_P_LOW, Self::DEFAULT_P_HIGH, Self::DEFAULT_MAX_LOOKBACK)
            .expect("default parameters are valid")
    }
}

single_output_filter!(ChristianoFitzgeraldFilter, "CFITZ");

impl Display for ChristianoFitzgeraldFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CFITZ({}, {}, {})", self.p_low, self.p_high, self.max_lookback)
    }
}
