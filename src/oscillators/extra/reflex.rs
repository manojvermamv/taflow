use std::f64::consts::PI;
use std::fmt::Display;

use super::shared1::run_values;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Ehlers Reflex indicator (REFLEX).
///
/// A two-pole super smoother (cutoff `period / 2`) filters the price. A straight line is drawn
/// from the filtered value `period` bars ago to the current one; the mean distance between
/// that line and the filtered values of the last `period` bars, divided by its own root mean
/// square (an exponential mean square with weight 0.04), gives an oscillator in roughly
/// standard-deviation units around 0.
///
/// The filter and its history start at 0 (the price before the first one counts as 0). The
/// output is 0 for the first `period - 1` prices; from then on it is computed even though
/// the history still holds the starting zeros (as in the source).
///
/// Ported from mihakralj/pinescript (MIT), indicator `reflex`.
///
/// Streaming: sums over the window (O(period) per update); memory O(period).
#[derive(Debug, Clone)]
pub struct EhlersReflex {
    period: usize,
    c: [f64; 3],
    filt: f64,
    filt1: f64,
    prev_price: f64,
    buf: Vec<f64>,
    head: usize,
    count: usize,
    ms: f64,
    value: f64,
}

/// Short name for [`EhlersReflex`].
pub type REFLEX = EhlersReflex;

impl EhlersReflex {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `period` is 1.
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 2)?;
        let half = period as f64 * 0.5;
        let a1 = ((-1.414 * PI) / half).exp();
        let b1 = 2.0 * a1 * ((1.414 * PI) / half).cos();
        let c2 = b1;
        let c3 = -(a1 * a1);
        let c1 = 1.0 - c2 - c3;
        Ok(Self {
            period,
            c: [c1, c2, c3],
            filt: 0.0,
            filt1: 0.0,
            prev_price: 0.0,
            buf: vec![0.0; period + 1],
            head: 0,
            count: 0,
            ms: 0.0,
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
    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(period)?, data))
    }
}

impl Default for EhlersReflex {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for EhlersReflex {
    fn name(&self) -> &str {
        "REFLEX"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.filt = 0.0;
        self.filt1 = 0.0;
        self.prev_price = 0.0;
        self.buf.iter_mut().for_each(|v| *v = 0.0);
        self.head = 0;
        self.count = 0;
        self.ms = 0.0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for EhlersReflex {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, price: f64) -> f64 {
        if !price.is_finite() {
            return self.value;
        }
        let [c1, c2, c3] = self.c;
        let filt2 = self.filt1;
        self.filt1 = self.filt;
        self.filt = c1 * (price + self.prev_price) * 0.5 + c2 * self.filt1 + c3 * filt2;
        self.prev_price = price;
        let p = self.period;
        let size = p + 1;
        let filt = self.filt;
        self.buf[self.head] = filt;
        self.count += 1;
        let filt_lag = self.buf[(self.head + 1) % size];
        let slope = (filt_lag - filt) / p as f64;
        let mut sum = 0.0;
        if self.count >= p {
            for k in 1..=p {
                let idx = (self.head + size - k) % size;
                sum += filt + k as f64 * slope - self.buf[idx];
            }
            sum /= p as f64;
        }
        self.head = (self.head + 1) % size;
        self.ms = 0.04 * sum * sum + 0.96 * self.ms;
        self.value = if self.ms > 0.0 { sum / self.ms.sqrt() } else { 0.0 };
        self.value
    }
}

impl Display for EhlersReflex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "REFLEX({})", self.period)
    }
}
