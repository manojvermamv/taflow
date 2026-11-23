use std::fmt::Display;

use super::common::{MedianWindow, WindowSums, EPSILON};
use crate::core::traits::Indicator;
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::{check_period, check_range};

/// Mean of the last `length` losses, or NaN until the window is full.
fn window_mean(win: &mut WindowSums<1>, loss: f64) -> f64 {
    let n = win.len() as f64;
    win.push([loss]).map_or(f64::NAN, |[s]| s / n)
}

/// `ln(cosh(x))`, using `|x| - ln 2` beyond `|x| > 20` so `exp` cannot overflow.
fn log_cosh(x: f64) -> f64 {
    let abs = x.abs();
    if abs > 20.0 { abs - std::f64::consts::LN_2 } else { ((x.exp() + (-x).exp()) / 2.0).ln() }
}

macro_rules! sma_loss {
    (
        $(#[$doc:meta])*
        $ty:ident, $alias:ident
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone)]
        pub struct $ty {
            length: usize,
            count: usize,
            value: f64,
            win: WindowSums<1>,
        }

        #[doc = concat!("Short name for [`", stringify!($ty), "`].")]
        pub type $alias = $ty;

        impl $ty {
            /// Default window length.
            pub const DEFAULT_LENGTH: usize = 14;

            /// Creates the indicator, validating every parameter.
            ///
            /// # Errors
            /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if
            /// `length` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
            pub fn new_checked(length: usize) -> IndicatorResult<Self> {
                check_period("length", length, 1)?;
                Ok(Self { length, count: 0, value: f64::NAN, win: WindowSums::new(length) })
            }
        }
    };
}

sma_loss! {
    /// Log-Cosh loss between an actual and a predicted series: the mean of
    /// `ln(cosh(actual - predicted))` over the last `length` pairs. It behaves like half the
    /// squared error for small misses and like the absolute error for large ones.
    ///
    /// Warm-up: NaN for the first `length - 1` pairs.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `logcosh`.
    ///
    /// Streaming: O(1) per update; memory O(length).
    LogCoshLoss, LOGCOSH
}

impl LogCoshLoss {
    fn step(&mut self, a: f64, p: f64) -> f64 {
        window_mean(&mut self.win, log_cosh(a - p))
    }
}
pair_metric!(LogCoshLoss, "LOGCOSH");

sma_loss! {
    /// Mean Arctangent Absolute Percentage Error (MAAPE): the mean of
    /// `atan(|actual - predicted| / |actual|)` over the last `length` pairs, so each error is
    /// bounded by `pi / 2`. A pair whose `|actual| <= 1e-10` counts as `pi / 2`.
    ///
    /// Warm-up: NaN for the first `length - 1` pairs.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `maape`.
    ///
    /// Streaming: O(1) per update; memory O(length).
    MeanArctangentAbsolutePercentageError, MAAPE
}

impl MeanArctangentAbsolutePercentageError {
    fn step(&mut self, a: f64, p: f64) -> f64 {
        let abs_actual = a.abs();
        let err = if abs_actual > EPSILON { ((a - p).abs() / abs_actual).atan() } else { std::f64::consts::FRAC_PI_2 };
        window_mean(&mut self.win, err)
    }
}
pair_metric!(MeanArctangentAbsolutePercentageError, "MAAPE");

sma_loss! {
    /// Mean Relative Absolute Error (MRAE): the mean of `|actual - predicted| / |actual|`
    /// over the last `length` pairs (a pair whose `|actual| <= 1e-10` counts as 0). 0 is a
    /// perfect forecast, 1 an error the size of the actual value.
    ///
    /// Warm-up: NaN for the first `length - 1` pairs.
    ///
    /// Ported from mihakralj/pinescript (MIT), indicator `mrae`.
    ///
    /// Streaming: O(1) per update; memory O(length).
    MeanRelativeAbsoluteError, MRAE
}

impl MeanRelativeAbsoluteError {
    fn step(&mut self, a: f64, p: f64) -> f64 {
        let abs_actual = a.abs();
        let err = if abs_actual > EPSILON { (a - p).abs() / abs_actual } else { 0.0 };
        window_mean(&mut self.win, err)
    }
}
pair_metric!(MeanRelativeAbsoluteError, "MRAE");

/// Median Absolute Error (MdAE): the median of `|actual - predicted|` over the last
/// `length` pairs. The median is taken by nearest rank, so on an even `length` it is the
/// lower of the two middle values.
///
/// Warm-up: NaN for the first `length - 1` pairs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `mdae`.
///
/// Streaming: O(length log length) per update (the window is sorted); memory O(length).
#[derive(Debug, Clone)]
pub struct MedianAbsoluteError {
    length: usize,
    count: usize,
    value: f64,
    win: MedianWindow,
}

/// Short name for [`MedianAbsoluteError`].
pub type MDAE = MedianAbsoluteError;

impl MedianAbsoluteError {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, count: 0, value: f64::NAN, win: MedianWindow::new(length) })
    }

    fn step(&mut self, a: f64, p: f64) -> f64 {
        self.win.push((a - p).abs())
    }
}
pair_metric!(MedianAbsoluteError, "MDAE");

/// Median Absolute Percentage Error (MdAPE): the median of
/// `100 * |actual - predicted| / |actual|` over the last `length` pairs (a pair whose
/// `|actual| <= 1e-10` counts as 0). The median is taken by nearest rank, so on an even
/// `length` it is the lower of the two middle values.
///
/// Warm-up: NaN for the first `length - 1` pairs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `mdape`.
///
/// Streaming: O(length log length) per update (the window is sorted); memory O(length).
#[derive(Debug, Clone)]
pub struct MedianAbsolutePercentageError {
    length: usize,
    count: usize,
    value: f64,
    win: MedianWindow,
}

/// Short name for [`MedianAbsolutePercentageError`].
pub type MDAPE = MedianAbsolutePercentageError;

impl MedianAbsolutePercentageError {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, count: 0, value: f64::NAN, win: MedianWindow::new(length) })
    }

    fn step(&mut self, a: f64, p: f64) -> f64 {
        let abs_actual = a.abs();
        let err = if abs_actual > EPSILON { (a - p).abs() / abs_actual * 100.0 } else { 0.0 };
        self.win.push(err)
    }
}
pair_metric!(MedianAbsolutePercentageError, "MDAPE");

/// Pseudo-Huber (Charbonnier) loss: the mean of
/// `delta^2 * (sqrt(1 + ((actual - predicted) / delta)^2) - 1)` over the last `length`
/// pairs. Quadratic for errors well below `delta`, linear well above it.
///
/// Warm-up: NaN for the first `length - 1` pairs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `pseudohuber`.
///
/// Streaming: O(1) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct PseudoHuberLoss {
    length: usize,
    delta: f64,
    count: usize,
    value: f64,
    win: WindowSums<1>,
}

/// Short name for [`PseudoHuberLoss`].
pub type PSEUDOHUBER = PseudoHuberLoss;

impl PseudoHuberLoss {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;
    /// Default transition scale.
    pub const DEFAULT_DELTA: f64 = 1.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is
    ///   0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `delta` is not finite or below 0.001.
    pub fn new_checked(length: usize, delta: f64) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        check_range("delta", delta, 0.001, f64::MAX, "must be finite and >= 0.001")?;
        Ok(Self { length, delta, count: 0, value: f64::NAN, win: WindowSums::new(length) })
    }

    fn step(&mut self, a: f64, p: f64) -> f64 {
        let ratio = (a - p) / self.delta;
        let loss = self.delta * self.delta * ((1.0 + ratio * ratio).sqrt() - 1.0);
        window_mean(&mut self.win, loss)
    }
}
pair_metric!(PseudoHuberLoss, "PSEUDOHUBER", delta: f64 = DEFAULT_DELTA);

/// Quantile (pinball) loss: with `d = actual - predicted`, the loss is `q * d` for
/// `d >= 0` and `(q - 1) * d` otherwise; the output is its mean over the last `length`
/// pairs. `q = 0.5` gives half the mean absolute error; `q` above 0.5 charges
/// under-prediction more, below 0.5 over-prediction.
///
/// Warm-up: NaN for the first `length - 1` pairs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `quantileloss`.
///
/// Streaming: O(1) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct QuantileLoss {
    length: usize,
    quantile: f64,
    count: usize,
    value: f64,
    win: WindowSums<1>,
}

/// Short name for [`QuantileLoss`].
pub type QUANTILELOSS = QuantileLoss;

impl QuantileLoss {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;
    /// Default quantile.
    pub const DEFAULT_QUANTILE: f64 = 0.5;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is
    ///   0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `quantile` is not in `0.01..=0.99`.
    pub fn new_checked(length: usize, quantile: f64) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        check_range("quantile", quantile, 0.01, 0.99, "must be in 0.01..=0.99")?;
        Ok(Self { length, quantile, count: 0, value: f64::NAN, win: WindowSums::new(length) })
    }

    fn step(&mut self, a: f64, p: f64) -> f64 {
        let diff = a - p;
        let loss = if diff >= 0.0 { self.quantile * diff } else { (self.quantile - 1.0) * diff };
        window_mean(&mut self.win, loss)
    }
}
pair_metric!(QuantileLoss, "QUANTILELOSS", quantile: f64 = DEFAULT_QUANTILE);

/// Tukey's biweight (bisquare) loss: with `d = actual - predicted` and `k = c^2 / 6`, the
/// loss is `k * (1 - (1 - (d / c)^2)^3)` while `|d| <= c` and `k` beyond it; the output is
/// its mean over the last `length` pairs. Errors beyond `c` stop adding weight.
///
/// Warm-up: NaN for the first `length - 1` pairs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `tukeybiweight`.
///
/// Streaming: O(1) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct TukeyBiweightLoss {
    length: usize,
    c: f64,
    count: usize,
    value: f64,
    win: WindowSums<1>,
}

/// Short name for [`TukeyBiweightLoss`].
pub type TUKEYBIWEIGHT = TukeyBiweightLoss;

impl TukeyBiweightLoss {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;
    /// Default threshold `c` (95% efficiency for normal errors).
    pub const DEFAULT_C: f64 = 4.685;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is
    ///   0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `c` is
    ///   not finite or below 0.1.
    pub fn new_checked(length: usize, c: f64) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        check_range("c", c, 0.1, f64::MAX, "must be finite and >= 0.1")?;
        Ok(Self { length, c, count: 0, value: f64::NAN, win: WindowSums::new(length) })
    }

    fn step(&mut self, a: f64, p: f64) -> f64 {
        let k = (self.c * self.c) / 6.0;
        let error = a - p;
        let loss = if error.abs() > self.c {
            k
        } else {
            let ratio = error / self.c;
            let one_minus = 1.0 - ratio * ratio;
            k * (1.0 - one_minus * one_minus * one_minus)
        };
        window_mean(&mut self.win, loss)
    }
}
pair_metric!(TukeyBiweightLoss, "TUKEYBIWEIGHT", c: f64 = DEFAULT_C);

/// Theil's U statistic: over the last `length` pairs,
/// `sqrt(sum (predicted - actual)^2) / sqrt(sum actual^2 + sum predicted^2)`, or 0 when the
/// denominator is at most `1e-10`. 0 is a perfect forecast.
///
/// Warm-up: NaN for the first `length - 1` pairs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `theilu`.
///
/// Streaming: O(1) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct TheilUStatistic {
    length: usize,
    count: usize,
    value: f64,
    win: WindowSums<3>,
}

/// Short name for [`TheilUStatistic`].
pub type THEILU = TheilUStatistic;

impl TheilUStatistic {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, count: 0, value: f64::NAN, win: WindowSums::new(length) })
    }

    fn step(&mut self, a: f64, p: f64) -> f64 {
        let err = p - a;
        self.win.push([err * err, a * a, p * p]).map_or(f64::NAN, |[se, sa, sp]| {
            let denom = (sa + sp).sqrt();
            if denom > EPSILON { se.sqrt() / denom } else { 0.0 }
        })
    }
}
pair_metric!(TheilUStatistic, "THEILU");

/// Weighted Mean Absolute Percentage Error (WMAPE): over the last `length` pairs,
/// `100 * sum |actual - predicted| / sum |actual|`, or 0 when `sum |actual| <= 1e-10`.
///
/// Warm-up: NaN for the first `length - 1` pairs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `wmape`.
///
/// Streaming: O(1) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct WeightedMeanAbsolutePercentageError {
    length: usize,
    count: usize,
    value: f64,
    win: WindowSums<2>,
}

/// Short name for [`WeightedMeanAbsolutePercentageError`].
pub type WMAPE = WeightedMeanAbsolutePercentageError;

impl WeightedMeanAbsolutePercentageError {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, count: 0, value: f64::NAN, win: WindowSums::new(length) })
    }

    fn step(&mut self, a: f64, p: f64) -> f64 {
        self.win
            .push([(a - p).abs(), a.abs()])
            .map_or(f64::NAN, |[se, sa]| if sa > EPSILON { (se / sa) * 100.0 } else { 0.0 })
    }
}
pair_metric!(WeightedMeanAbsolutePercentageError, "WMAPE");

/// Weighted Root Mean Squared Error (WRMSE): over the last `length` pairs,
/// `sqrt(sum w * (actual - predicted)^2 / sum w)`, or 0 when `sum w <= 1e-10`.
///
/// [`Self::update`] uses weight 1 (plain RMSE over the window);
/// [`Self::update_weighted`] takes a weight per pair, for example the bar volume. Negative
/// weights count as 0.
///
/// Warm-up: NaN for the first `length - 1` pairs.
///
/// Ported from mihakralj/pinescript (MIT), indicator `wrmse`.
///
/// Streaming: O(1) per update; memory O(length).
#[derive(Debug, Clone)]
pub struct WeightedRootMeanSquaredError {
    length: usize,
    count: usize,
    value: f64,
    win: WindowSums<2>,
}

/// Short name for [`WeightedRootMeanSquaredError`].
pub type WRMSE = WeightedRootMeanSquaredError;

impl WeightedRootMeanSquaredError {
    /// Default window length.
    pub const DEFAULT_LENGTH: usize = 14;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        Ok(Self { length, count: 0, value: f64::NAN, win: WindowSums::new(length) })
    }

    fn step(&mut self, a: f64, p: f64) -> f64 {
        self.step_weighted(a, p, 1.0)
    }

    fn step_weighted(&mut self, a: f64, p: f64, weight: f64) -> f64 {
        let diff = a - p;
        let w = weight.max(0.0);
        self.win
            .push([w * diff * diff, w])
            .map_or(f64::NAN, |[se, sw]| if sw > EPSILON { (se / sw).sqrt() } else { 0.0 })
    }

    /// Adds one pair of values with its weight and returns the current value.
    ///
    /// If any of the three values is not finite, the input is skipped: the state does not
    /// change and the current value is returned.
    pub fn update_weighted(&mut self, actual: f64, predicted: f64, weight: f64) -> f64 {
        if !actual.is_finite() || !predicted.is_finite() || !weight.is_finite() {
            return self.value;
        }
        self.count += 1;
        self.value = self.step_weighted(actual, predicted, weight);
        self.value
    }

    /// Batch version with a weight per pair: runs [`Self::update_weighted`] over the three
    /// series.
    ///
    /// An input with a non-finite value gives NaN at that position and does not change the
    /// state.
    ///
    /// # Errors
    /// [`MismatchedLength`](crate::core::types::IndicatorError::MismatchedLength) if the
    /// series differ in length, else the same as [`Self::new_checked`].
    pub fn compute_weighted(actual: &[f64], predicted: &[f64], weights: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        for other in [predicted.len(), weights.len()] {
            if other != actual.len() {
                return Err(IndicatorError::MismatchedLength { expected: actual.len(), actual: other });
            }
        }
        let mut ind = Self::new_checked(length)?;
        Ok((0..actual.len())
            .map(|i| {
                let (a, p, w) = (actual[i], predicted[i], weights[i]);
                if a.is_finite() && p.is_finite() && w.is_finite() { ind.update_weighted(a, p, w) } else { f64::NAN }
            })
            .collect())
    }
}
pair_metric!(WeightedRootMeanSquaredError, "WRMSE");
