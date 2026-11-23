use std::fmt::Display;

use super::common::{check_min, columns, WindowSum};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Moving average used for the centre line of [`MaTypeEnvelope`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EnvelopeMaType {
    /// Simple mean of the last `period` prices (of all prices so far during warm-up).
    Sma,
    /// Exponential average, `alpha = 2 / (period + 1)`, divided by its collected weight
    /// `1 - (1 - alpha)^n`, so it starts on the first price.
    #[default]
    Ema,
    /// Linearly weighted average over `period` slots (newest heaviest). During warm-up the
    /// missing older prices count as 0, as in the source, so the first values are pulled
    /// towards zero.
    Wma,
}

impl Display for EnvelopeMaType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Sma => "SMA",
            Self::Ema => "EMA",
            Self::Wma => "WMA",
        })
    }
}

#[derive(Debug, Clone)]
enum EnvelopeMa {
    Sma(WindowSum),
    Ema { alpha: f64, sum: f64, weight: f64 },
    Wma { buf: RingBuffer<f64>, norm: f64 },
}

/// Moving average envelope with a selectable average (MAENV).
///
/// A moving average of the price (EMA by default; SMA or WMA selectable) with bands
/// `percentage` percent above and below it: `upper = ma + ma * percentage / 100`,
/// `lower = ma - ma * percentage / 100`. Note `percentage` is in percent (1.0 = 1 %).
///
/// Every average gives a value from the first bar on; see [`EnvelopeMaType`] for how each
/// one warms up. taflow's [`MovingAverageEnvelope`](crate::channels::MovingAverageEnvelope)
/// is the SMA-only version with a NaN warm-up and the percentage as a fraction.
///
/// Ported from mihakralj/pinescript (MIT), indicator `maenv`.
///
/// Streaming: SMA and EMA are O(1) per update; WMA scans its window (O(period)).
/// Memory O(period).
#[derive(Debug, Clone)]
pub struct MaTypeEnvelope {
    period: usize,
    percentage: f64,
    ma_type: EnvelopeMaType,
    ma: EnvelopeMa,
    count: usize,
    middle: f64,
    upper: f64,
    lower: f64,
}

/// Short name for [`MaTypeEnvelope`].
pub type MAENV = MaTypeEnvelope;

impl MaTypeEnvelope {
    /// Default period.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default band distance in percent.
    pub const DEFAULT_PERCENTAGE: f64 = 1.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `percentage` is not finite or below 0.001.
    pub fn new_checked(period: usize, percentage: f64, ma_type: EnvelopeMaType) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_min("percentage", percentage, 0.001, "must be finite and >= 0.001")?;
        let ma = match ma_type {
            EnvelopeMaType::Sma => EnvelopeMa::Sma(WindowSum::new(period)),
            EnvelopeMaType::Ema => EnvelopeMa::Ema { alpha: 2.0 / (period as f64 + 1.0), sum: 0.0, weight: 0.0 },
            EnvelopeMaType::Wma => {
                let mut norm = 0.0;
                for j in 0..period {
                    norm += ((period - j) * period) as f64;
                }
                EnvelopeMa::Wma { buf: RingBuffer::new(period), norm }
            }
        };
        Ok(Self {
            period,
            percentage,
            ma_type,
            ma,
            count: 0,
            middle: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Middle line: the moving average.
    pub fn middle(&self) -> f64 {
        self.middle
    }

    /// Upper band.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower band.
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(middle, upper, lower)`, one value per input. A non-finite input gives NaN at
    /// that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        period: usize,
        percentage: f64,
        ma_type: EnvelopeMaType,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period, percentage, ma_type)?;
        let [m, u, l] = columns(data.iter().map(|&x| {
            if x.is_finite() {
                ind.update_raw(x);
                [ind.middle, ind.upper, ind.lower]
            } else {
                [f64::NAN; 3]
            }
        }));
        Ok((m, u, l))
    }
}

impl Default for MaTypeEnvelope {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, Self::DEFAULT_PERCENTAGE, EnvelopeMaType::Ema)
            .expect("default parameters are valid")
    }
}

impl Indicator for MaTypeEnvelope {
    fn name(&self) -> &str {
        "MAENV"
    }

    fn initialized(&self) -> bool {
        self.middle.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.period, self.percentage, self.ma_type).expect("parameters were validated");
    }
}

impl ValueIndicator for MaTypeEnvelope {
    /// The moving average (middle line).
    fn value(&self) -> f64 {
        self.middle
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.middle;
        }
        self.count += 1;
        let period = self.period;
        let mid = match &mut self.ma {
            EnvelopeMa::Sma(sum) => {
                sum.push(x);
                sum.mean()
            }
            EnvelopeMa::Ema { alpha, sum, weight } => {
                *sum = *sum * (1.0 - *alpha) + x * *alpha;
                *weight = *weight * (1.0 - *alpha) + *alpha;
                if *weight != 0.0 { *sum / *weight } else { f64::NAN }
            }
            EnvelopeMa::Wma { buf, norm } => {
                buf.push(x);
                let mut s = 0.0;
                for j in 0..period {
                    let v = buf.get_back(j).unwrap_or(0.0);
                    s += v * ((period - j) * period) as f64;
                }
                if *norm > 0.0 { s / *norm } else { f64::NAN }
            }
        };
        self.middle = mid;
        if mid.is_finite() {
            let dist = (mid * self.percentage) / 100.0;
            self.upper = mid + dist;
            self.lower = mid - dist;
        } else {
            self.upper = f64::NAN;
            self.lower = f64::NAN;
        }
        self.middle
    }
}

impl Display for MaTypeEnvelope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MAENV({}, {}, {})", self.period, self.ma_type, self.percentage)
    }
}
