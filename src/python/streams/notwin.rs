//! Streaming classes: notwin.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::*;


stream_class! {
/// Running (Wilder) moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Before the warm-up is over the value is 0.0 and not a result; check `initialized`.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyRma, "RMA", RunningMovingAverage;
    (period: usize) => RunningMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Tillson T3 moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///     volume_factor (float): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyT3, "T3", TillsonT3MovingAverage;
    (period: usize, volume_factor: f64) => TillsonT3MovingAverage::new_checked(period, volume_factor);
    single;
}

stream_class! {
/// Ehlers decycler: the price minus its high-pass part.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyDecycler, "Decycler", EhlersDecycler;
    (period: usize) => EhlersDecycler::new_checked(period);
    single;
}

stream_class! {
/// Rolling z-score of the price.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Before the warm-up is over the value is 0.0 and not a result; check `initialized`.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyZScore, "ZScore", ZScore;
    (period: usize) => ZScore::new_checked(period);
    single;
}

stream_class! {
/// Ehlers center of gravity oscillator.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyCg, "CG", CenterOfGravity;
    (period: usize) => CenterOfGravity::new_checked(period);
    single;
}

stream_class! {
/// Ehlers even better sinewave.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyEbsw, "EBSW", EvenBetterSinewave;
    (period: usize) => EvenBetterSinewave::new_checked(period);
    single;
}

stream_class! {
/// Ehlers two-pole Butterworth filter.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyButterworth, "Butterworth", EhlersButterworth2Pole;
    (period: usize) => EhlersButterworth2Pole::new_checked(period);
    single;
}

stream_class! {
/// Ehlers Laguerre filter.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     gamma (float): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyLaguerre, "Laguerre", EhlersLaguerreFilter;
    (gamma: f64) => EhlersLaguerreFilter::new_checked(gamma);
    single;
}

stream_class! {
/// One-dimensional Kalman filter (process noise q, measurement noise r).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     q (float): Parameter of the indicator.
///     r (float): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyKalman, "Kalman", KalmanFilter;
    (q: f64, r: f64) => KalmanFilter::new_checked(q, r);
    single;
}

stream_class! {
/// Change of the price over `period` bars.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyChange, "Change", Change;
    (period: usize) => Change::new_checked(period);
    single;
}

stream_class! {
/// Percent rank of the price within the last `period` values.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyPercentRank, "PercentRank", PercentRank;
    (period: usize) => PercentRank::new_checked(period);
    single;
}

stream_class! {
/// Min-max normalisation of the price over the last `period` values.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyMinMax, "MinMax", MinMaxNormalization;
    (period: usize) => MinMaxNormalization::new_checked(period);
    single;
}

stream_class! {
/// Coppock curve: a weighted average of the sum of two rates of change.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     wma_period (int): Parameter of the indicator.
///     fast_roc (int): Parameter of the indicator.
///     slow_roc (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyCoppock, "Coppock", CoppockCurve;
    (wma_period: usize, fast_roc: usize, slow_roc: usize) => CoppockCurve::new_checked(wma_period, fast_roc, slow_roc);
    single;
}

stream_class! {
/// Fisher transform of the price over `period` bars.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyFisherTransform, "FisherTransform", FisherTransform;
    (period: usize) => FisherTransform::new_checked(period);
    single;
}

stream_class! {
/// Historical volatility: annualised standard deviation of log returns.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///     annual_days (float): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyHv, "HV", HistoricalVolatility;
    (period: usize, annual_days: f64) => HistoricalVolatility::new_checked(period, annual_days);
    single;
}

stream_class! {
/// Ulcer index: the depth and length of drawdowns from the rolling high.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyUi, "UI", UlcerIndex;
    (period: usize) => UlcerIndex::new_checked(period);
    single;
}

stream_class! {
/// Bessel-weighted moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///     order (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyBwma, "BWMA", BesselWeightedMovingAverage;
    (period: usize, order: usize) => BesselWeightedMovingAverage::new_checked(period, order);
    single;
}

stream_class! {
/// Blackman-window moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyBlma, "BLMA", BlackmanMovingAverage;
    (period: usize) => BlackmanMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Fibonacci-weighted moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyFwma, "FWMA", FibonacciWeightedMovingAverage;
    (period: usize) => FibonacciWeightedMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Hamming-window moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyHamma, "HAMMA", HammingMovingAverage;
    (period: usize) => HammingMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Hann-window moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyHanma, "HANMA", HannMovingAverage;
    (period: usize) => HannMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Henderson moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyHend, "HEND", HendersonMovingAverage;
    (period: usize) => HendersonMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Kaiser-window moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///     beta (float): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyKaiser, "KAISER", KaiserMovingAverage;
    (period: usize, beta: f64) => KaiserMovingAverage::new_checked(period, beta);
    single;
}

stream_class! {
/// Lanczos-window moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyLanczos, "LANCZOS", LanczosMovingAverage;
    (period: usize) => LanczosMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Least-squares (linear regression) moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyLsma, "LSMA", LeastSquaresMovingAverage;
    (period: usize) => LeastSquaresMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Parzen-window moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyParzen, "PARZEN", ParzenMovingAverage;
    (period: usize) => ParzenMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Pascal-weighted moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyPwma, "PWMA", PascalWeightedMovingAverage;
    (period: usize) => PascalWeightedMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Sine-weighted moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PySinema, "SINEMA", SineWeightedMovingAverage;
    (period: usize) => SineWeightedMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Spencer 15-point moving average (fixed 15-bar window).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args: none.
///
/// Raises:
///     ValueError: If a parameter is out of range.
/// It gives early estimates from the first values; check `initialized` for a full window.
///
    PySp15, "SP15", Spencer15MovingAverage;
    () => Spencer15MovingAverage::new();
    single;
}

stream_class! {
/// Symmetric (triangular) weighted moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PySwma, "SWMA", SymmetricWeightedMovingAverage;
    (period: usize) => SymmetricWeightedMovingAverage::new_checked(period);
    single;
}

stream_class! {
/// Tukey-window moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// It gives early estimates from the first values; check `initialized` for a full window.
///
/// Args:
///     period (int): Parameter of the indicator.
///     alpha (float): Parameter of the indicator.
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyTukey, "TUKEY", TukeyMovingAverage;
    (period: usize, alpha: f64) => TukeyMovingAverage::new_checked(period, alpha);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRma>()?;
    m.add_class::<PyT3>()?;
    m.add_class::<PyDecycler>()?;
    m.add_class::<PyZScore>()?;
    m.add_class::<PyCg>()?;
    m.add_class::<PyEbsw>()?;
    m.add_class::<PyButterworth>()?;
    m.add_class::<PyLaguerre>()?;
    m.add_class::<PyKalman>()?;
    m.add_class::<PyChange>()?;
    m.add_class::<PyPercentRank>()?;
    m.add_class::<PyMinMax>()?;
    m.add_class::<PyCoppock>()?;
    m.add_class::<PyFisherTransform>()?;
    m.add_class::<PyHv>()?;
    m.add_class::<PyUi>()?;
    m.add_class::<PyBwma>()?;
    m.add_class::<PyBlma>()?;
    m.add_class::<PyFwma>()?;
    m.add_class::<PyHamma>()?;
    m.add_class::<PyHanma>()?;
    m.add_class::<PyHend>()?;
    m.add_class::<PyKaiser>()?;
    m.add_class::<PyLanczos>()?;
    m.add_class::<PyLsma>()?;
    m.add_class::<PyParzen>()?;
    m.add_class::<PyPwma>()?;
    m.add_class::<PySinema>()?;
    m.add_class::<PySp15>()?;
    m.add_class::<PySwma>()?;
    m.add_class::<PyTukey>()?;
    Ok(())
}
