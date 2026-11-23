use std::fmt::Display;

use super::common::{check_min, columns, WindowSum};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_period;

/// Moving average used for the centre line of [`AberrationBands`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AberrationMaType {
    /// Simple moving average (NaN until `period` values exist).
    #[default]
    Sma,
    /// Exponential moving average, `alpha = 2 / (period + 1)`, seeded with the SMA of the
    /// first `period` values.
    Ema,
    /// Linearly weighted moving average (weights 1..=period, newest heaviest).
    Wma,
    /// Wilder's moving average, `alpha = 1 / period`, seeded with the SMA of the first
    /// `period` values.
    Rma,
    /// Hull moving average: a WMA of length `round(sqrt(period))` over
    /// `2 * WMA(period / 2) - WMA(period)` (integer division, each length at least 1).
    Hma,
}

impl Display for AberrationMaType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            Self::Sma => "SMA",
            Self::Ema => "EMA",
            Self::Wma => "WMA",
            Self::Rma => "RMA",
            Self::Hma => "HMA",
        };
        f.write_str(s)
    }
}

/// Weighted moving average over a full window (window scan).
#[derive(Debug, Clone)]
struct WindowWma {
    buf: RingBuffer<f64>,
}

impl WindowWma {
    fn new(len: usize) -> Self {
        Self { buf: RingBuffer::new(len) }
    }

    fn push(&mut self, x: f64) -> f64 {
        self.buf.push(x);
        if !self.buf.is_full() {
            return f64::NAN;
        }
        let (mut s, mut d) = (0.0, 0.0);
        for (k, v) in self.buf.iter().enumerate() {
            let w = (k + 1) as f64;
            s += v * w;
            d += w;
        }
        s / d
    }
}

#[derive(Debug, Clone)]
enum CenterMa {
    Sma(WindowSum),
    Smooth { n: usize, alpha: f64, seed_sum: f64, seen: usize, prev: f64 },
    Wma(WindowWma),
    Hma { fast: WindowWma, slow: WindowWma, smooth: WindowWma },
}

impl CenterMa {
    fn new(kind: AberrationMaType, n: usize) -> Self {
        let smooth = |alpha: f64| Self::Smooth { n, alpha, seed_sum: 0.0, seen: 0, prev: f64::NAN };
        match kind {
            AberrationMaType::Sma => Self::Sma(WindowSum::new(n)),
            AberrationMaType::Ema => smooth(2.0 / (n as f64 + 1.0)),
            AberrationMaType::Rma => smooth(1.0 / n as f64),
            AberrationMaType::Wma => Self::Wma(WindowWma::new(n)),
            AberrationMaType::Hma => {
                let half = (n / 2).max(1);
                let root = ((n as f64).sqrt().round() as usize).max(1);
                Self::Hma { fast: WindowWma::new(half), slow: WindowWma::new(n), smooth: WindowWma::new(root) }
            }
        }
    }

    fn push(&mut self, x: f64) -> f64 {
        match self {
            Self::Sma(sum) => {
                sum.push(x);
                if sum.is_full() { sum.mean() } else { f64::NAN }
            }
            Self::Smooth { n, alpha, seed_sum, seen, prev } => {
                if prev.is_finite() {
                    *prev = *alpha * x + (1.0 - *alpha) * *prev;
                } else {
                    *seed_sum += x;
                    *seen += 1;
                    if *seen == *n {
                        *prev = *seed_sum / *n as f64;
                    }
                }
                *prev
            }
            Self::Wma(w) => w.push(x),
            Self::Hma { fast, slow, smooth } => {
                let f = fast.push(x);
                let s = slow.push(x);
                if f.is_finite() && s.is_finite() { smooth.push(2.0 * f - s) } else { f64::NAN }
            }
        }
    }
}

/// Aberration bands (ABERR).
///
/// A moving average of the price (SMA by default; EMA, WMA, RMA or HMA selectable) with
/// bands `multiplier` times the average absolute deviation away:
/// `deviation = |price - ma|`, `avg_dev = SMA(deviation, period)`,
/// `upper = ma + multiplier * avg_dev`, `lower = ma - multiplier * avg_dev`.
///
/// Warm-up, as in the source: the average is NaN until it has enough values (for SMA, EMA,
/// WMA and RMA the first `period - 1` inputs; HMA needs `round(sqrt(period)) - 1` more).
/// While it is NaN the deviation reads it as 0, so the first deviations are `|price|`; they
/// stay in the deviation average until they leave its window, making the first bands very
/// wide. Outputs are NaN until the average exists.
///
/// Ported from mihakralj/pinescript (MIT), indicator `aberr`.
///
/// Streaming: SMA, EMA and RMA are O(1) per update; WMA and HMA scan their windows
/// (O(period)). Memory O(period).
#[derive(Debug, Clone)]
pub struct AberrationBands {
    period: usize,
    multiplier: f64,
    ma_type: AberrationMaType,
    ma: CenterMa,
    dev: WindowSum,
    count: usize,
    middle: f64,
    upper: f64,
    lower: f64,
}

/// Short name for [`AberrationBands`].
pub type ABERR = AberrationBands;

impl AberrationBands {
    /// Default lookback.
    pub const DEFAULT_PERIOD: usize = 20;
    /// Default band multiplier.
    pub const DEFAULT_MULTIPLIER: f64 = 2.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `multiplier` is not finite or below 0.1.
    pub fn new_checked(period: usize, ma_type: AberrationMaType, multiplier: f64) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        check_min("multiplier", multiplier, 0.1, "must be finite and >= 0.1")?;
        Ok(Self {
            period,
            multiplier,
            ma_type,
            ma: CenterMa::new(ma_type, period),
            dev: WindowSum::new(period),
            count: 0,
            middle: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Upper band (NaN during warm-up).
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower band (NaN during warm-up).
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Moving average (the centre line; NaN during warm-up).
    pub fn middle(&self) -> f64 {
        self.middle
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(upper, lower, middle)`, one value per input. A non-finite input gives NaN at
    /// that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        period: usize,
        ma_type: AberrationMaType,
        multiplier: f64,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period, ma_type, multiplier)?;
        let [u, l, m] = columns(data.iter().map(|&x| {
            if x.is_finite() {
                ind.update_raw(x);
                [ind.upper, ind.lower, ind.middle]
            } else {
                [f64::NAN; 3]
            }
        }));
        Ok((u, l, m))
    }
}

impl Default for AberrationBands {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD, AberrationMaType::Sma, Self::DEFAULT_MULTIPLIER)
            .expect("default parameters are valid")
    }
}

impl Indicator for AberrationBands {
    fn name(&self) -> &str {
        "ABERR"
    }

    fn initialized(&self) -> bool {
        self.middle.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.period, self.ma_type, self.multiplier).expect("parameters were validated");
    }
}

impl ValueIndicator for AberrationBands {
    /// The moving average (centre line).
    fn value(&self) -> f64 {
        self.middle
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.middle;
        }
        self.count += 1;
        let m = self.ma.push(x);
        let dev = (x - if m.is_finite() { m } else { 0.0 }).abs();
        self.dev.push(dev);
        self.middle = m;
        if m.is_finite() && self.dev.is_full() {
            let avg = self.dev.mean();
            self.upper = m + self.multiplier * avg;
            self.lower = m - self.multiplier * avg;
        } else {
            self.upper = f64::NAN;
            self.lower = f64::NAN;
        }
        self.middle
    }
}

impl Display for AberrationBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ABERR({}, {}, {})", self.period, self.ma_type, self.multiplier)
    }
}
