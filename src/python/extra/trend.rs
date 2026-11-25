#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::core::types::Bar;
use crate::python::{as_f64, gil_free, gil_free_owned, check_same_len, ArrayIn};
use crate::trend::extra::*;

type Arr<'py> = Bound<'py, PyArray1<f64>>;

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(ArcherMovingAveragesTrends::DEFAULT_FAST == 10);
    assert!(ArcherMovingAveragesTrends::DEFAULT_SLOW == 50);
    assert!(JurikDirectionalMovementIndex::DEFAULT_PERIOD == 14);
    assert!(GannHighLowActivator::DEFAULT_PERIOD == 3);
    assert!(PolarizedFractalEfficiency::DEFAULT_PERIOD == 10);
    assert!(PolarizedFractalEfficiency::DEFAULT_SMOOTH == 5);
    assert!(Qstick::DEFAULT_LENGTH == 14);
    assert!(!Qstick::DEFAULT_EMA);
    assert!(RangeActionVerificationIndex::DEFAULT_SHORT_PERIOD == 7);
    assert!(RangeActionVerificationIndex::DEFAULT_LONG_PERIOD == 65);
    assert!(TtmTrend::DEFAULT_PERIOD == 6);
    assert!(VerticalHorizontalFilter::DEFAULT_PERIOD == 28);
    assert!(CappedDirectionalMovementRating::DEFAULT_PERIOD == 14);
    assert!(CappedDirectionalMovementRating::DEFAULT_RATING_PERIOD == 14);
    assert!(AroonPeriodWindow::DEFAULT_PERIOD == 25);
};

/// Bars from high, low and close arrays (open = close, volume 0), after a length check.
fn hlc_bars(high: &[f64], low: &[f64], close: &[f64]) -> PyResult<Vec<Bar>> {
    check_same_len(&[high.len(), low.len(), close.len()])?;
    Ok((0..close.len()).map(|i| Bar::new(close[i], high[i], low[i], close[i], 0.0)).collect())
}

/// Archer Moving Averages Trends (AMAT): trend state and spread of a fast and a slow EMA.
///
/// Args:
///     data (array-like): Prices.
///     fast (int): Fast EMA period (>= 1).
///     slow (int): Slow EMA period (>= 2).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (trend, strength). trend is 1.0 (both EMAs
///     rising, fast above slow), -1.0 (both falling, fast below slow) or 0.0; strength is
///     |fast - slow| / slow * 100. NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example slow 1).
#[pyfunction]
#[pyo3(signature = (data, fast=10, slow=50))]
pub fn py_amat<'py>(py: Python<'py>, data: ArrayIn<'py>, fast: usize, slow: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (t, s) = gil_free(py, &[&*as_f64(&data)], |s| AMAT::compute_slice(s[0], fast, slow))?;
    Ok((t.into_pyarray(py), s.into_pyarray(py)))
}

/// Jurik Directional Movement Index (DMX): the normalised +DI / -DI difference smoothed by
/// a Jurik moving average.
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     period (int): Period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per bar (about -1 to 1); NaN where high or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is 0.
#[pyfunction]
#[pyo3(signature = (high, low, period=14))]
pub fn py_dmx<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let (h, l) = (as_f64(&high), as_f64(&low));
    let bars = hlc_bars(&h, &l, &l)?;
    let out = gil_free_owned(py, bars.len(), || DMX::compute_bars(&bars, period))?;
    Ok(out.into_pyarray(py))
}

/// Gann High-Low Activator (GHLA).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): SMA period (1 to 100).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (line, trend). line is the SMA of the lows in
///     a bullish state and of the highs in a bearish state (NaN for the first period - 1
///     bars); trend is 1.0 (bullish) or -1.0 (bearish). NaN where an input is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is out of range.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=3))]
pub fn py_ghla<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let bars = hlc_bars(&as_f64(&high), &as_f64(&low), &as_f64(&close))?;
    let (line, trend) = gil_free_owned(py, bars.len(), || GHLA::compute_bars(&bars, period))?;
    Ok((line.into_pyarray(py), trend.into_pyarray(py)))
}

/// Hilbert Transform Trend Mode (HT_TRENDMODE): 1.0 in trend mode, 0.0 in cycle mode.
///
/// Args:
///     data (array-like): Prices (the original uses (high + low + close) / 3).
///
/// Returns:
///     numpy.ndarray: One value per input (1.0 or 0.0); NaN where the input is not finite.
///
/// Raises:
///     ValueError: Never for valid arrays (there are no parameters).
#[pyfunction]
#[pyo3(signature = (data))]
pub fn py_ht_trendmode<'py>(py: Python<'py>, data: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| HT_TRENDMODE::compute_slice(s[0]))?;
    Ok(out.into_pyarray(py))
}

/// Polarized Fractal Efficiency (PFE).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback (2 to 200).
///     smooth (int): EMA smoothing period (1 to 100).
///
/// Returns:
///     numpy.ndarray: One value per input (NaN for the first period inputs and where the
///     input is not finite).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 1).
#[pyfunction]
#[pyo3(signature = (data, period=10, smooth=5))]
pub fn py_pfe<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, smooth: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| PFE::compute_slice(s[0], period, smooth))?;
    Ok(out.into_pyarray(py))
}

/// Qstick: a moving average of close - open.
///
/// Args:
///     open (array-like): Bar opens.
///     close (array-like): Bar closes.
///     length (int): Average length (>= 1).
///     ma_type (str): "SMA" (expanding, then rolling mean) or "EMA" (starts at 0).
///
/// Returns:
///     numpy.ndarray: One value per bar; NaN where open or close is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length, length is 0 or ma_type is unknown.
#[pyfunction]
#[pyo3(signature = (open, close, length=14, ma_type="SMA"))]
pub fn py_qstick<'py>(
    py: Python<'py>,
    open: ArrayIn<'py>,
    close: ArrayIn<'py>,
    length: usize,
    ma_type: &str,
) -> PyResult<Arr<'py>> {
    let ema = match ma_type {
        "SMA" => false,
        "EMA" => true,
        _ => return Err(PyValueError::new_err(format!("unknown ma_type {ma_type:?}; expected SMA or EMA"))),
    };
    let (o, c) = (as_f64(&open), as_f64(&close));
    check_same_len(&[o.len(), c.len()])?;
    let out = gil_free(py, &[&*o, &*c], |s| QSTICK::compute_pair(s[0], s[1], length, ema))?;
    Ok(out.into_pyarray(py))
}

/// Chande Range Action Verification Index (RAVI): |SMA(short) - SMA(long)| / |SMA(long)| * 100.
///
/// Args:
///     data (array-like): Prices.
///     short_period (int): Fast SMA period (>= 1, below long_period).
///     long_period (int): Slow SMA period (>= 2).
///
/// Returns:
///     numpy.ndarray: One value per input (NaN for the first long_period - 1 inputs and
///     where the input is not finite).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example short_period >= long_period).
#[pyfunction]
#[pyo3(signature = (data, short_period=7, long_period=65))]
pub fn py_ravi<'py>(py: Python<'py>, data: ArrayIn<'py>, short_period: usize, long_period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| RAVI::compute_slice(s[0], short_period, long_period))?;
    Ok(out.into_pyarray(py))
}

/// TTM Trend: an EMA with its slope sign and a band sized by the slope.
///
/// Args:
///     data (array-like): Prices (the original uses (high + low + close) / 3).
///     period (int): EMA period (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
///     (ttm, upper, lower, trend); trend is 1.0, -1.0 or 0.0. NaN where the input is not
///     finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=6))]
pub fn py_ttm<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>)> {
    let (t, u, l, d) = gil_free(py, &[&*as_f64(&data)], |s| TTM::compute_slice(s[0], period))?;
    Ok((t.into_pyarray(py), u.into_pyarray(py), l.into_pyarray(py), d.into_pyarray(py)))
}

/// Vertical Horizontal Filter (VHF): (highest - lowest) / sum of absolute changes.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Number of changes in the window (>= 2).
///
/// Returns:
///     numpy.ndarray: One value per input (NaN for the first period inputs, in a flat
///     window and where the input is not finite).
///
/// Raises:
///     ValueError: If period is below 2.
#[pyfunction]
#[pyo3(signature = (data, period=28))]
pub fn py_vhf<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| VHF::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// ADXR with DI capped at 50 and a separate rating lag (ADXR_CAPPED).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     close (array-like): Bar closes.
///     period (int): DI / ADX period (>= 1).
///     rating_period (int): Lag of the rating in bars (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
///     (adxr, adx, plus_di, minus_di). NaN on the first bar and where an input is not
///     finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or a period is 0.
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14, rating_period=14))]
pub fn py_adxr_capped<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
    rating_period: usize,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>)> {
    let bars = hlc_bars(&as_f64(&high), &as_f64(&low), &as_f64(&close))?;
    let (r, a, p, m) = gil_free_owned(py, bars.len(), || ADXR_CAPPED::compute_bars(&bars, period, rating_period))?;
    Ok((r.into_pyarray(py), a.into_pyarray(py), p.into_pyarray(py), m.into_pyarray(py)))
}

/// Aroon over a period-bar window (AROON_PW).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     period (int): Window in bars (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (up, down), NaN for the first period - 1 bars
///     and where high or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is 0.
#[pyfunction]
#[pyo3(signature = (high, low, period=25))]
pub fn py_aroon_pw<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (h, l) = (as_f64(&high), as_f64(&low));
    let bars = hlc_bars(&h, &l, &l)?;
    let (u, d, _) = gil_free_owned(py, bars.len(), || AROON_PW::compute_bars(&bars, period))?;
    Ok((u.into_pyarray(py), d.into_pyarray(py)))
}

/// Aroon oscillator over a period-bar window (up - down of AROON_PW).
///
/// Args:
///     high (array-like): Bar highs.
///     low (array-like): Bar lows.
///     period (int): Window in bars (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per bar, NaN for the first period - 1 bars and where high
///     or low is not finite.
///
/// Raises:
///     ValueError: If the arrays differ in length or period is 0.
#[pyfunction]
#[pyo3(signature = (high, low, period=25))]
pub fn py_aroonosc_pw<'py>(py: Python<'py>, high: ArrayIn<'py>, low: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let (h, l) = (as_f64(&high), as_f64(&low));
    let bars = hlc_bars(&h, &l, &l)?;
    let out = gil_free_owned(py, bars.len(), || AROON_PW::compute_bars(&bars, period))?;
    Ok(out.2.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_amat, m)?)?;
    m.add_function(wrap_pyfunction!(py_dmx, m)?)?;
    m.add_function(wrap_pyfunction!(py_ghla, m)?)?;
    m.add_function(wrap_pyfunction!(py_ht_trendmode, m)?)?;
    m.add_function(wrap_pyfunction!(py_pfe, m)?)?;
    m.add_function(wrap_pyfunction!(py_qstick, m)?)?;
    m.add_function(wrap_pyfunction!(py_ravi, m)?)?;
    m.add_function(wrap_pyfunction!(py_ttm, m)?)?;
    m.add_function(wrap_pyfunction!(py_vhf, m)?)?;
    m.add_function(wrap_pyfunction!(py_adxr_capped, m)?)?;
    m.add_function(wrap_pyfunction!(py_aroon_pw, m)?)?;
    m.add_function(wrap_pyfunction!(py_aroonosc_pw, m)?)?;
    Ok(())
}
