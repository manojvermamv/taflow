//! Parameter checks shared by the strict `new_checked` constructors.
//!
//! Rule used across the crate: an invalid value returns an error; it is never silently
//! replaced. (Some older `new` constructors keep their documented fallbacks for
//! compatibility; their `new_checked` counterparts use these checks instead.)

use crate::core::types::{IndicatorError, IndicatorResult};

/// Largest lookback accepted by the strict constructors that have no tighter limit.
pub const MAX_PERIOD: usize = 100_000;

/// Checks `min <= period <= MAX_PERIOD` (and `period > 0`).
pub(crate) fn check_period(name: &'static str, period: usize, min: usize) -> IndicatorResult<()> {
    if period == 0 || period > MAX_PERIOD {
        return Err(IndicatorError::InvalidPeriod { period, max: MAX_PERIOD });
    }
    if period < min {
        let reason = match min {
            2 => "must be >= 2",
            5 => "must be >= 5",
            10 => "must be >= 10",
            _ => "is below the minimum for this indicator",
        };
        return Err(IndicatorError::InvalidParameter { name, value: period as f64, reason });
    }
    Ok(())
}

/// Checks that `value` is finite and strictly positive (rejects NaN and infinities).
pub(crate) fn check_positive(name: &'static str, value: f64) -> IndicatorResult<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(IndicatorError::InvalidParameter { name, value, reason: "must be finite and > 0" })
    }
}

/// Checks that `value` is finite and within `lo..=hi`.
pub(crate) fn check_range(
    name: &'static str,
    value: f64,
    lo: f64,
    hi: f64,
    reason: &'static str,
) -> IndicatorResult<()> {
    if value.is_finite() && (lo..=hi).contains(&value) {
        Ok(())
    } else {
        Err(IndicatorError::InvalidParameter { name, value, reason })
    }
}
