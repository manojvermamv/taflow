//! Parameter sweeps: one indicator over many periods, in parallel with the `parallel` feature.
//!
//! [`sweep_periods`] runs a single-period batch function once per period and returns one
//! output row per period. With the crate feature `parallel` the periods run on all CPU
//! cores (rayon); without it they run one after the other. The result is the same either way,
//! bit for bit, because every period is computed independently by the same function.
//!
//! ```
//! use taflow::sweep::sweep_periods;
//! use taflow::Batch;
//!
//! let data: Vec<f64> = (1..=50).map(f64::from).collect();
//! let rows = sweep_periods(&data, &[5, 10, 20], Batch::sma).unwrap();
//! assert_eq!(rows.len(), 3);
//! let single = Batch::sma(&data, 5).unwrap();
//! // NaN != NaN, so compare the bits.
//! assert!(rows[0].iter().zip(&single).all(|(a, b)| a.to_bits() == b.to_bits()));
//! ```

use crate::core::types::IndicatorResult;

/// Runs `f(data, period)` for every period and returns one output row per period, in the
/// order of `periods`.
///
/// `f` is any single-period batch function, for example `Batch::sma` or
/// `RelativeStrengthIndex::compute_slice`. With the `parallel` feature the periods are
/// computed in parallel; without it, one after the other. The rows are identical either way.
///
/// # Errors
/// Returns the error of `f` for the first period (in the order given) that fails, for example
/// `InvalidPeriod` for a period of 0. No partial result is returned.
pub fn sweep_periods<F>(data: &[f64], periods: &[usize], f: F) -> IndicatorResult<Vec<Vec<f64>>>
where
    F: Fn(&[f64], usize) -> IndicatorResult<Vec<f64>> + Sync,
{
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        // An indexed parallel iterator keeps the order; collecting into a Result returns
        // the error of the lowest-index failing period.
        periods.par_iter().map(|&p| f(data, p)).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        periods.iter().map(|&p| f(data, p)).collect()
    }
}
