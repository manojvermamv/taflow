//! Ehlers adaptive Laguerre filter.

use std::fmt::Display;

use super::run_slice;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// Ehlers adaptive Laguerre filter (ALAGUERRE).
///
/// A four-element Laguerre filter, `(L0 + 2 L1 + 2 L2 + L3) / 6`, whose damping adapts to
/// the tracking error. Each bar: `diff = |x - previous output|`; with `hh` and `ll` the
/// highest and lowest `diff` over the last `length` bars, `coeff = (diff - ll) / (hh - ll)`
/// (0.5 if `hh - ll <= 1e-15`); `alpha` is the median `coeff` over the last
/// `median_length` bars and `gamma = 1 - alpha`. Then
/// `L0 = alpha x + gamma L0[1]`, `L1 = -gamma L0 + L0[1] + gamma L1[1]`,
/// `L2 = -gamma L1 + L1[1] + gamma L2[1]`, `L3 = -gamma L2 + L2[1] + gamma L3[1]`.
///
/// Warm-up: the first input sets all four elements and is the first output; it also puts
/// a seed `diff = 0` and `coeff = 0.5` into the two windows, where they stay until pushed
/// out. There is a value from the first input on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `alaguerre`.
///
/// Streaming: O(`length` + `median_length` log `median_length`) per update (window scan and
/// a sort for the median); memory O(`length` + `median_length`).
#[derive(Debug, Clone)]
pub struct EhlersAdaptiveLaguerreFilter {
    length: usize,
    median_length: usize,
    diffs: RingBuffer<f64>,
    coeffs: RingBuffer<f64>,
    sorted: Vec<f64>,
    l: [f64; 4],
    value: f64,
    count: usize,
}

/// Short name for [`EhlersAdaptiveLaguerreFilter`].
pub type ALAGUERRE = EhlersAdaptiveLaguerreFilter;

impl EhlersAdaptiveLaguerreFilter {
    /// Default lookback of the tracking-error range.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Default lookback of the median of the adaptive alpha.
    pub const DEFAULT_MEDIAN_LENGTH: usize = 5;
    /// Largest accepted `length`.
    pub const MAX_LENGTH: usize = 200;
    /// Largest accepted `median_length`.
    pub const MAX_MEDIAN_LENGTH: usize = 50;

    /// Creates the filter, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` or
    ///   `median_length` is 0.
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `length`
    ///   is above [`Self::MAX_LENGTH`] or `median_length` above [`Self::MAX_MEDIAN_LENGTH`].
    pub fn new_checked(length: usize, median_length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        check_period("median_length", median_length, 1)?;
        if length > Self::MAX_LENGTH {
            return Err(IndicatorError::InvalidParameter { name: "length", value: length as f64, reason: "must be <= 200" });
        }
        if median_length > Self::MAX_MEDIAN_LENGTH {
            return Err(IndicatorError::InvalidParameter {
                name: "median_length",
                value: median_length as f64,
                reason: "must be <= 50",
            });
        }
        Ok(Self {
            length,
            median_length,
            diffs: RingBuffer::new(length),
            coeffs: RingBuffer::new(median_length),
            sorted: Vec::with_capacity(median_length),
            l: [0.0; 4],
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
    pub fn compute_slice(data: &[f64], length: usize, median_length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length, median_length)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        if self.count == 0 {
            self.l = [x; 4];
            self.diffs.push(0.0);
            self.coeffs.push(0.5);
        } else {
            let diff = (x - self.value).abs();
            self.diffs.push(diff);
            let (mut hh, mut ll) = (f64::NEG_INFINITY, f64::INFINITY);
            for d in self.diffs.iter() {
                if d > hh {
                    hh = d;
                }
                if d < ll {
                    ll = d;
                }
            }
            let coeff = if hh - ll > 1e-15 { (diff - ll) / (hh - ll) } else { 0.5 };
            self.coeffs.push(coeff);
            self.sorted.clear();
            self.sorted.extend(self.coeffs.iter());
            self.sorted.sort_by(f64::total_cmp);
            let sz = self.sorted.len();
            let alpha =
                if sz % 2 == 1 { self.sorted[sz / 2] } else { (self.sorted[sz / 2 - 1] + self.sorted[sz / 2]) / 2.0 };
            let gamma = 1.0 - alpha;
            let [p0, p1, p2, p3] = self.l;
            let l0 = alpha * x + gamma * p0;
            let l1 = -gamma * l0 + p0 + gamma * p1;
            let l2 = -gamma * l1 + p1 + gamma * p2;
            let l3 = -gamma * l2 + p2 + gamma * p3;
            self.l = [l0, l1, l2, l3];
        }
        let [l0, l1, l2, l3] = self.l;
        (l0 + 2.0 * l1 + 2.0 * l2 + l3) / 6.0
    }

    fn clear(&mut self) {
        self.diffs.clear();
        self.coeffs.clear();
        self.l = [0.0; 4];
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl Default for EhlersAdaptiveLaguerreFilter {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_MEDIAN_LENGTH).expect("default parameters are valid")
    }
}

single_output_filter!(EhlersAdaptiveLaguerreFilter, "ALAGUERRE");

impl Display for EhlersAdaptiveLaguerreFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ALAGUERRE({}, {})", self.length, self.median_length)
    }
}
