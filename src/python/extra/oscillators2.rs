#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::core::types::{Bar, PriceType};
use crate::oscillators::extra::*;
use crate::python::{as_f64, gil_free, gil_free_owned, check_same_len, ArrayIn};

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(EhlersMesaStochastic::DEFAULT_STOCH_LENGTH == 20);
    assert!(EhlersMesaStochastic::DEFAULT_HP_LENGTH == 48);
    assert!(EhlersMesaStochastic::DEFAULT_SS_LENGTH == 10);
    assert!(PrettyGoodOscillator::DEFAULT_PERIOD == 14);
    assert!(PsychologicalLine::DEFAULT_PERIOD == 12);
    assert!(QuantitativeQualitativeEstimation::DEFAULT_RSI_PERIOD == 14);
    assert!(QuantitativeQualitativeEstimation::DEFAULT_SMOOTH_FACTOR == 5);
    assert!(QuantitativeQualitativeEstimation::DEFAULT_QQE_FACTOR == 4.236);
    assert!(EhlersReflex::DEFAULT_PERIOD == 20);
    assert!(EhlersReverseEma::DEFAULT_PERIOD == 20);
    assert!(StochasticMomentumIndex::DEFAULT_K_PERIOD == 10);
    assert!(StochasticMomentumIndex::DEFAULT_K_SMOOTH == 3);
    assert!(StochasticMomentumIndex::DEFAULT_D_SMOOTH == 3);
    assert!(StochasticMomentumIndex::DEFAULT_BLAU);
    assert!(SqueezeMomentum::DEFAULT_PERIOD == 20);
    assert!(SqueezeMomentum::DEFAULT_BB_MULT == 2.0);
    assert!(SqueezeMomentum::DEFAULT_KC_MULT == 1.5);
    assert!(TdSequential::DEFAULT_COMPARE_PERIOD == 4);
    assert!(EhlersTrendflex::DEFAULT_PERIOD == 20);
    assert!(AccumulationSwingIndex::DEFAULT_LIMIT_MOVE == 3.0);
    assert!(BiasOscillator::DEFAULT_LENGTH == 20);
    assert!(CompositeFractalBehavior::DEFAULT_DEPTH == 10);
    assert!(CompositeFractalBehavior::DEFAULT_LENGTH == 8);
    assert!(CompositeFractalBehavior::DEFAULT_JMA_PERIOD == 5);
    assert!(CompositeFractalBehavior::DEFAULT_JMA_PHASE == 0);
    assert!(PriceMomentumOscillator::DEFAULT_ROC_LENGTH == 35);
    assert!(PriceMomentumOscillator::DEFAULT_SMOOTH1 == 20);
    assert!(PriceMomentumOscillator::DEFAULT_SMOOTH2 == 10);
    assert!(PriceMomentumOscillator::DEFAULT_SIGNAL_LENGTH == 10);
    assert!(RelativeStrengthXtra::DEFAULT_LENGTH == 14);
    assert!(SmoothedAdaptiveMomentum::DEFAULT_ALPHA == 0.07);
    assert!(SmoothedAdaptiveMomentum::DEFAULT_CUTOFF == 8);
    assert!(JurikVelocity::DEFAULT_LENGTH == 10);
    assert!(BalanceOfPowerCompensated::DEFAULT_SMOOTHING == 14);
    assert!(PercentagePriceOscillatorCompensated::DEFAULT_FAST_LENGTH == 12);
    assert!(PercentagePriceOscillatorCompensated::DEFAULT_SLOW_LENGTH == 26);
    assert!(PercentagePriceOscillatorCompensated::DEFAULT_SIGNAL_LENGTH == 9);
    assert!(TrueStrengthIndexCompensated::DEFAULT_LONG_LENGTH == 25);
    assert!(TrueStrengthIndexCompensated::DEFAULT_SHORT_LENGTH == 13);
    assert!(TrueStrengthIndexCompensated::DEFAULT_SIGNAL_LENGTH == 13);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;

/// Bars from optional OHLC columns: missing fields are set to 0 (the functions here never
/// read a field they were not given).
fn make_bars(cols: [Option<&ArrayIn<'_>>; 4]) -> PyResult<Vec<Bar>> {
    let vals: Vec<Option<Vec<f64>>> = cols.iter().map(|c| c.map(|a| as_f64(a).into_owned())).collect();
    let lens: Vec<usize> = vals.iter().flatten().map(Vec::len).collect();
    check_same_len(&lens)?;
    let n = lens.first().copied().unwrap_or(0);
    let get = |k: usize, i: usize| vals[k].as_ref().map_or(0.0, |v| v[i]);
    Ok((0..n).map(|i| Bar::new(get(0, i), get(1, i), get(2, i), get(3, i), 0.0)).collect())
}

fn arrays<'py, const K: usize>(py: Python<'py>, cols: [Vec<f64>; K]) -> [Arr<'py>; K] {
    cols.map(|c| c.into_pyarray(py))
}

/// Price picked by a `source` name from high, low and close.
fn price_source(source: &str) -> PyResult<PriceType> {
    Ok(match source {
        "close" => PriceType::Close,
        "high" => PriceType::High,
        "low" => PriceType::Low,
        "hl2" => PriceType::Median,
        "hlc3" => PriceType::Typical,
        "hlcc4" => PriceType::Weighted,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown source {source:?}; use one of close, high, low, hl2, hlc3, hlcc4"
            )))
        }
    })
}

/// Ehlers MESA Stochastic (MSTOCH): a stochastic of the highpass- and super-smoother-filtered
/// price, smoothed again and clamped to 0..1.
///
/// Args:
///     data (array-like): Prices.
///     stoch_length (int): Stochastic window (2..=500).
///     hp_length (int): Highpass cutoff period (>= 1).
///     ss_length (int): Super smoother cutoff period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input (no warm-up gap); NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a length is out of range.
#[pyfunction]
#[pyo3(signature = (data, stoch_length=20, hp_length=48, ss_length=10))]
pub fn py_mstoch<'py>(py: Python<'py>, data: ArrayIn<'py>, stoch_length: usize, hp_length: usize, ss_length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| MSTOCH::compute_slice(s[0], stoch_length, hp_length, ss_length))?;
    Ok(out.into_pyarray(py))
}

/// Pretty Good Oscillator (PGO): distance of the price from its simple moving average in
/// units of the average true range.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): Window of the average and the ATR (1..=5000).
///     source (str): Price: "close", "high", "low", "hl2", "hlc3" or "hlcc4".
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where high, low or close is not finite or the
///     ATR is 0.
///
/// Raises:
///     ValueError: If the arrays differ in length, period is out of range or source is
///     unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14, source="close"))]
pub fn py_pgo<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, close: ArrayIn<'py>, period: usize, source: &str) -> PyResult<Arr<'py>> {
    let src = price_source(source)?;
    let bars = make_bars([None, Some(&high), Some(&low), Some(&close)])?;
    let out = gil_free_owned(py, bars.len(), || PGO::compute_bars(&bars, period, src))?;
    Ok(out.into_pyarray(py))
}

/// Psychological Line (PSL): percentage of the last `period` bars that closed above the
/// previous bar.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input (0..100, no warm-up gap); NaN where the input is
///     not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=12))]
pub fn py_psl<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| PSL::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Quantitative Qualitative Estimation (QQE): a smoothed RSI and a trailing line set by its
/// smoothed volatility.
///
/// Args:
///     data (array-like): Prices.
///     rsi_period (int): RSI period (>= 1).
///     smooth_factor (int): EMA length of the RSI (>= 1).
///     qqe_factor (float): Band width multiplier (>= 0.001).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (qqe, trail), one value per input; NaN where the
///     input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, rsi_period=14, smooth_factor=5, qqe_factor=4.236))]
pub fn py_qqe<'py>(py: Python<'py>, data: ArrayIn<'py>, rsi_period: usize, smooth_factor: usize, qqe_factor: f64) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (q, t) = gil_free(py, &[&*as_f64(&data)], |s| QQE::compute_slice(s[0], rsi_period, smooth_factor, qqe_factor))?;
    let [q, t] = arrays(py, [q, t]);
    Ok((q, t))
}

/// Ehlers Reflex indicator (REFLEX): mean distance of the filtered price from a line through
/// its history, normalised by its root mean square.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Period (>= 2).
///
/// Returns:
///     numpy.ndarray: One value per input (0 for the first period - 1 inputs); NaN where the
///     input is not finite.
///
/// Raises:
///     ValueError: If period is below 2.
#[pyfunction]
#[pyo3(signature = (data, period=20))]
pub fn py_reflex<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| REFLEX::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Reverse EMA (REVERSEEMA): an EMA minus eight cascaded reverse stages of it, a
/// zero-centred oscillator.
///
/// Args:
///     data (array-like): Prices.
///     period (int): EMA period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input (no warm-up gap); NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=20))]
pub fn py_reverseema<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| REVERSEEMA::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Stochastic Momentum Index (SMI): distance of the price from the midpoint of the high/low
/// range relative to half the range, double smoothed, with a signal line.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     k_period (int): High/low window (1..=100).
///     k_smooth (int): %K smoothing length (1..=20).
///     d_smooth (int): %D smoothing length (1..=20).
///     source (str): Price: "close", "high", "low", "hl2", "hlc3" or "hlcc4".
///     blau (bool): True smooths the ratio (Blau); False smooths numerator and denominator
///         apart (Chande and Kroll).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (k, d), one value per bar; NaN where high, low or
///     the source price is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a length is out of range or source is
///     unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, k_period=10, k_smooth=3, d_smooth=3, source="close", blau=true))]
pub fn py_smi<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    k_period: usize,
    k_smooth: usize,
    d_smooth: usize,
    source: &str,
    blau: bool,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let src = price_source(source)?;
    let bars = make_bars([None, Some(&high), Some(&low), Some(&close)])?;
    let (k, d) = gil_free_owned(py, bars.len(), || SMI::compute_bars(&bars, k_period, k_smooth, d_smooth, src, blau))?;
    let [k, d] = arrays(py, [k, d]);
    Ok((k, d))
}

/// Squeeze Momentum (SQUEEZE): regression momentum of the price against the Donchian and
/// SMA midpoint, and a flag that is 1.0 while the Bollinger Bands lie inside the Keltner
/// Channels.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): Window of every part (>= 1).
///     bb_mult (float): Bollinger width in standard deviations (>= 0.001).
///     kc_mult (float): Keltner width in ATRs (>= 0.001).
///     source (str): Price: "close", "high", "low", "hl2", "hlc3" or "hlcc4".
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (momentum, squeeze), one value per bar; NaN where
///     high, low, close or the source price is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a parameter is out of range or source is
///     unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=20, bb_mult=2.0, kc_mult=1.5, source="close"))]
pub fn py_squeeze<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
    bb_mult: f64,
    kc_mult: f64,
    source: &str,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let src = price_source(source)?;
    let bars = make_bars([None, Some(&high), Some(&low), Some(&close)])?;
    let (m, s) = gil_free_owned(py, bars.len(), || SQUEEZE::compute_bars(&bars, period, bb_mult, kc_mult, src))?;
    let [m, s] = arrays(py, [m, s]);
    Ok((m, s))
}

/// TD Sequential (TD_SEQ): the setup count (-9..=9) and the countdown (-13..=13).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     compare_period (int): Close lookback of the setup comparison (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (setup, countdown), one value per bar; NaN where
///     high, low or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or compare_period is 0.
#[pyfunction]
#[pyo3(signature = (high, low, close, compare_period=4))]
pub fn py_td_seq<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, close: ArrayIn<'py>, compare_period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let bars = make_bars([None, Some(&high), Some(&low), Some(&close)])?;
    let (s, c) = gil_free_owned(py, bars.len(), || TD_SEQ::compute_bars(&bars, compare_period))?;
    let [s, c] = arrays(py, [s, c]);
    Ok((s, c))
}

/// Ehlers Trendflex indicator (TRENDFLEX): mean distance of the filtered price from its
/// recent history, normalised by its root mean square.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input (no warm-up gap); NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=20))]
pub fn py_trendflex<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| TRENDFLEX::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Accumulation Swing Index (ASI): running total of Wilder's Swing Index.
///
/// Args:
///     open (array-like): Bar opens.
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     limit_move (float): Limit move T (>= 0.001).
///
/// Returns:
///     numpy.ndarray: One value per bar (starts at 0); NaN where open, high, low or close is
///     not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or limit_move is out of range.
#[pyfunction]
#[pyo3(signature = (open, high, low, close, limit_move=3.0))]
pub fn py_asi<'py>(py: Python<'py>, open: ArrayIn<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, close: ArrayIn<'py>, limit_move: f64) -> PyResult<Arr<'py>> {
    let bars = make_bars([Some(&open), Some(&high), Some(&low), Some(&close)])?;
    let out = gil_free_owned(py, bars.len(), || ASI::compute_bars(&bars, limit_move))?;
    Ok(out.into_pyarray(py))
}

/// Bias (BIAS): distance of the price from its simple moving average, as a fraction of it.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Window (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input (no warm-up gap); NaN where the input is not finite
///     or the average is 0.
///
/// Raises:
///     ValueError: If length is 0.
#[pyfunction]
#[pyo3(signature = (data, length=20))]
pub fn py_bias<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| BIAS::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// Composite Fractal Behavior (CFB): a dominant cycle length in whole bars, smoothed by two
/// Jurik moving averages.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     depth (int): Ladder depth (1..=10).
///     length (int): EMA length of each measure (>= 1).
///     jma_period (int): Jurik period (>= 1).
///     jma_phase (int): Jurik phase (-100..=100).
///     source (str): Price: "hlcc4", "close", "high", "low", "hl2" or "hlc3".
///
/// Returns:
///     numpy.ndarray: One value per bar (>= 1); NaN where the source price is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, a parameter is out of range or source is
///     unknown.
#[pyfunction]
#[pyo3(signature = (high, low, close, depth=10, length=8, jma_period=5, jma_phase=0, source="hlcc4"))]
pub fn py_cfb<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    depth: usize,
    length: usize,
    jma_period: usize,
    jma_phase: i32,
    source: &str,
) -> PyResult<Arr<'py>> {
    let src = price_source(source)?;
    let bars = make_bars([None, Some(&high), Some(&low), Some(&close)])?;
    let out = gil_free_owned(py, bars.len(), || CFB::compute_bars(&bars, depth, length, jma_period, jma_phase, src))?;
    Ok(out.into_pyarray(py))
}

/// Price Momentum Oscillator (PMO): a doubly smoothed rate of change and its signal line.
///
/// Args:
///     data (array-like): Prices.
///     roc_length (int): Rate-of-change lookback (>= 1).
///     smooth1 (int): First smoothing length (>= 1).
///     smooth2 (int): Second smoothing length (>= 1).
///     signal_length (int): Signal length (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (pmo, signal), one value per input; NaN where the
///     input is not finite.
///
/// Raises:
///     ValueError: If a length is 0.
#[pyfunction]
#[pyo3(signature = (data, roc_length=35, smooth1=20, smooth2=10, signal_length=10))]
pub fn py_pmo<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    roc_length: usize,
    smooth1: usize,
    smooth2: usize,
    signal_length: usize,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (p, s) = gil_free(py, &[&*as_f64(&data)], |s| PMO::compute_slice(s[0], roc_length, smooth1, smooth2, signal_length))?;
    let [p, s] = arrays(py, [p, s]);
    Ok((p, s))
}

/// Relative Strength Xtra (RSX): an RSI whose up and down moves are smoothed by Jurik moving
/// averages.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Smoothing period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input (NaN for the first); NaN where the input is not
///     finite.
///
/// Raises:
///     ValueError: If length is 0.
#[pyfunction]
#[pyo3(signature = (data, length=14))]
pub fn py_rsx<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| RSX::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// Smoothed Adaptive Momentum (SAM): momentum over the measured dominant cycle, filtered by
/// a super smoother.
///
/// Args:
///     data (array-like): Closing prices.
///     alpha (float): Smoothing weight of the cycle measurement (0.01..=1).
///     cutoff (int): Super smoother cutoff period (>= 2).
///
/// Returns:
///     numpy.ndarray: One value per input (no warm-up gap); NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, alpha=0.07, cutoff=8))]
pub fn py_sam<'py>(py: Python<'py>, data: ArrayIn<'py>, alpha: f64, cutoff: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| SAM::compute_slice(s[0], alpha, cutoff))?;
    Ok(out.into_pyarray(py))
}

/// Jurik Velocity (VEL): the price change over `length` bars smoothed by a Jurik moving
/// average.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Lookback and smoothing period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input (NaN for the first `length`); NaN where the input
///     is not finite.
///
/// Raises:
///     ValueError: If length is 0.
#[pyfunction]
#[pyo3(signature = (data, length=10))]
pub fn py_vel<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| VEL::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// Balance of Power with bias-corrected smoothing (BOP_COMP): EMA of
/// (close - open) / (high - low).
///
/// Args:
///     open (array-like): Bar opens.
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     smoothing (int): EMA length (0 = no smoothing).
///
/// Returns:
///     numpy.ndarray: One value per bar (no warm-up gap); NaN where open, high, low or close
///     is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or smoothing is too large.
#[pyfunction]
#[pyo3(signature = (open, high, low, close, smoothing=14))]
pub fn py_bop_comp<'py>(py: Python<'py>, open: ArrayIn<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, close: ArrayIn<'py>, smoothing: usize) -> PyResult<Arr<'py>> {
    let bars = make_bars([Some(&open), Some(&high), Some(&low), Some(&close)])?;
    let out = gil_free_owned(py, bars.len(), || BOP_COMP::compute_bars(&bars, smoothing))?;
    Ok(out.into_pyarray(py))
}

/// Percentage Price Oscillator with bias-corrected EMAs (PPO_COMP), smoothing constant
/// 2 / length.
///
/// Args:
///     data (array-like): Prices.
///     fast_length (int): Fast EMA length (>= 1).
///     slow_length (int): Slow EMA length (>= 1).
///     signal_length (int): Signal EMA length (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (ppo, signal, histogram), one
///     value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a length is 0.
#[pyfunction]
#[pyo3(signature = (data, fast_length=12, slow_length=26, signal_length=9))]
pub fn py_ppo_comp<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    fast_length: usize,
    slow_length: usize,
    signal_length: usize,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let (p, s, h) = gil_free(py, &[&*as_f64(&data)], |s| PPO_COMP::compute_slice(s[0], fast_length, slow_length, signal_length))?;
    let [p, s, h] = arrays(py, [p, s, h]);
    Ok((p, s, h))
}

/// True Strength Index with bias-corrected EMAs (TSI_COMP), smoothing constant 2 / length.
///
/// Args:
///     data (array-like): Prices.
///     long_length (int): First smoothing length (>= 1).
///     short_length (int): Second smoothing length (>= 1).
///     signal_length (int): Signal EMA length (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (tsi, signal), one value per input; NaN where
///     the input is not finite.
///
/// Raises:
///     ValueError: If a length is 0.
#[pyfunction]
#[pyo3(signature = (data, long_length=25, short_length=13, signal_length=13))]
pub fn py_tsi_comp<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    long_length: usize,
    short_length: usize,
    signal_length: usize,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (t, s) = gil_free(py, &[&*as_f64(&data)], |s| TSI_COMP::compute_slice(s[0], long_length, short_length, signal_length))?;
    let [t, s] = arrays(py, [t, s]);
    Ok((t, s))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_mstoch, m)?)?;
    m.add_function(wrap_pyfunction!(py_pgo, m)?)?;
    m.add_function(wrap_pyfunction!(py_psl, m)?)?;
    m.add_function(wrap_pyfunction!(py_qqe, m)?)?;
    m.add_function(wrap_pyfunction!(py_reflex, m)?)?;
    m.add_function(wrap_pyfunction!(py_reverseema, m)?)?;
    m.add_function(wrap_pyfunction!(py_smi, m)?)?;
    m.add_function(wrap_pyfunction!(py_squeeze, m)?)?;
    m.add_function(wrap_pyfunction!(py_td_seq, m)?)?;
    m.add_function(wrap_pyfunction!(py_trendflex, m)?)?;
    m.add_function(wrap_pyfunction!(py_asi, m)?)?;
    m.add_function(wrap_pyfunction!(py_bias, m)?)?;
    m.add_function(wrap_pyfunction!(py_cfb, m)?)?;
    m.add_function(wrap_pyfunction!(py_pmo, m)?)?;
    m.add_function(wrap_pyfunction!(py_rsx, m)?)?;
    m.add_function(wrap_pyfunction!(py_sam, m)?)?;
    m.add_function(wrap_pyfunction!(py_vel, m)?)?;
    m.add_function(wrap_pyfunction!(py_bop_comp, m)?)?;
    m.add_function(wrap_pyfunction!(py_ppo_comp, m)?)?;
    m.add_function(wrap_pyfunction!(py_tsi_comp, m)?)?;
    Ok(())
}
