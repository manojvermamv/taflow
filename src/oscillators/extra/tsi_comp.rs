use std::fmt::Display;

use super::shared2::{run_value_cols, FirstPassEma};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// True Strength Index with bias-corrected EMAs (TSI_COMP).
///
/// `TSI = 100 * EMA_short(EMA_long(mom)) / EMA_short(EMA_long(|mom|))` with
/// `mom = price - previous price`, and a signal EMA of the TSI (0 when the denominator is 0).
/// Every EMA uses `alpha = 2 / length` (not `2 / (length + 1)`): its first input passes
/// through, the accumulator then starts at 0 and is multiplied by `1 / (1 - (1 - alpha)^n)`
/// until `(1 - alpha)^n` falls to `1e-10`.
///
/// This differs from taflow's [`TrueStrengthIndex`](crate::oscillators::TSI) in the smoothing
/// constant (`2 / length`) and the warm-up. As in the source, the price before the first one
/// counts as 0, so the first momentum is the first price itself and the first TSI is ±100.
///
/// Ported from mihakralj/pinescript (MIT), indicator `tsi`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct TrueStrengthIndexCompensated {
    long_length: usize,
    short_length: usize,
    signal_length: usize,
    mom_long: FirstPassEma,
    mom_short: FirstPassEma,
    abs_long: FirstPassEma,
    abs_short: FirstPassEma,
    signal_ema: FirstPassEma,
    prev: f64,
    count: usize,
    tsi: f64,
    signal: f64,
}

/// Short name for [`TrueStrengthIndexCompensated`].
#[allow(non_camel_case_types)]
pub type TSI_COMP = TrueStrengthIndexCompensated;

impl TrueStrengthIndexCompensated {
    /// Default long smoothing length.
    pub const DEFAULT_LONG_LENGTH: usize = 25;
    /// Default short smoothing length.
    pub const DEFAULT_SHORT_LENGTH: usize = 13;
    /// Default signal length.
    pub const DEFAULT_SIGNAL_LENGTH: usize = 13;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a length is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(long_length: usize, short_length: usize, signal_length: usize) -> IndicatorResult<Self> {
        check_period("long_length", long_length, 1)?;
        check_period("short_length", short_length, 1)?;
        check_period("signal_length", signal_length, 1)?;
        Ok(Self {
            long_length,
            short_length,
            signal_length,
            mom_long: FirstPassEma::new(long_length),
            mom_short: FirstPassEma::new(short_length),
            abs_long: FirstPassEma::new(long_length),
            abs_short: FirstPassEma::new(short_length),
            signal_ema: FirstPassEma::new(signal_length),
            prev: 0.0,
            count: 0,
            tsi: f64::NAN,
            signal: f64::NAN,
        })
    }

    /// TSI line (the main output).
    pub fn tsi(&self) -> f64 {
        self.tsi
    }

    /// Signal line: EMA of the TSI.
    pub fn signal(&self) -> f64 {
        self.signal
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(tsi, signal)`, one value per input. A non-finite input gives NaN at that
    /// position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        long_length: usize,
        short_length: usize,
        signal_length: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let ind = Self::new_checked(long_length, short_length, signal_length)?;
        let [t, s] = run_value_cols(ind, data, |x| [x.tsi, x.signal]);
        Ok((t, s))
    }
}

impl Default for TrueStrengthIndexCompensated {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LONG_LENGTH, Self::DEFAULT_SHORT_LENGTH, Self::DEFAULT_SIGNAL_LENGTH)
            .expect("default parameters are valid")
    }
}

impl Indicator for TrueStrengthIndexCompensated {
    fn name(&self) -> &str {
        "TSI_COMP"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.mom_long.reset();
        self.mom_short.reset();
        self.abs_long.reset();
        self.abs_short.reset();
        self.signal_ema.reset();
        self.prev = 0.0;
        self.count = 0;
        self.tsi = f64::NAN;
        self.signal = f64::NAN;
    }
}

impl ValueIndicator for TrueStrengthIndexCompensated {
    fn value(&self) -> f64 {
        self.tsi
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.tsi;
        }
        let mom = x - self.prev;
        self.prev = x;
        self.count += 1;
        let ds_mom = self.mom_short.update_mul(self.mom_long.update_mul(mom));
        let ds_abs = self.abs_short.update_mul(self.abs_long.update_mul(mom.abs()));
        self.tsi = if ds_abs.is_finite() && ds_abs != 0.0 && ds_mom.is_finite() { 100.0 * (ds_mom / ds_abs) } else { 0.0 };
        self.signal = self.signal_ema.update_mul(self.tsi);
        self.tsi
    }
}

impl Display for TrueStrengthIndexCompensated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TSI_COMP({}, {}, {})", self.long_length, self.short_length, self.signal_length)
    }
}
