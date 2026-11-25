#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::cycles::extra::*;
use crate::python::{as_f64, gil_free, gil_free_owned, ArrayIn};

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(EhlersCorrelationCycle::DEFAULT_PERIOD == 20);
    assert!(EhlersCorrelationCycle::DEFAULT_THRESHOLD == 9.0);
    assert!(EhlersCyberCycle::DEFAULT_ALPHA == 0.07);
    assert!(DetrendedSyntheticPrice::DEFAULT_PERIOD == 40);
    assert!(EhlersAutocorrelationPeriodogram::DEFAULT_MIN_PERIOD == 8);
    assert!(EhlersAutocorrelationPeriodogram::DEFAULT_MAX_PERIOD == 48);
    assert!(EhlersAutocorrelationPeriodogram::DEFAULT_AVG_LENGTH == 3);
    assert!(EhlersAutocorrelationPeriodogram::DEFAULT_ENHANCE);
    assert!(HomodyneDiscriminator::DEFAULT_MIN_PERIOD == 6.0);
    assert!(HomodyneDiscriminator::DEFAULT_MAX_PERIOD == 50.0);
    assert!(EhlersPhasorAnalysis::DEFAULT_PERIOD == 28);
    assert!(EhlersSineWave::DEFAULT_HP_LENGTH == 40);
    assert!(EhlersSineWave::DEFAULT_SSF_LENGTH == 10);
    assert!(SuperSmootherDetrendedSyntheticPrice::DEFAULT_PERIOD == 40);
    assert!(EhlersEvenBetterSinewave::DEFAULT_HP_LENGTH == 40);
    assert!(EhlersEvenBetterSinewave::DEFAULT_SSF_LENGTH == 10);
    assert!(CenteredCenterOfGravity::DEFAULT_LENGTH == 10);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;
/// Integer timestamps (seconds); lists and other integer arrays are converted.
type TimeIn<'py> = numpy::PyArrayLike1<'py, i64, numpy::AllowTypeChange>;

/// Ehlers Correlation Cycle (CCOR): correlations of the window with a cosine and a negative
/// sine of one cycle, the phasor angle and the market state.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Cycle length in bars (>= 2).
///     threshold (float): Angle change in degrees below which the market reads as trending (>= 0.1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]: (real, imag, angle,
///     state); real and imag are times 100, state is 1.0 / -1.0 (trend) or 0.0 (cycle); NaN
///     where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 1).
#[pyfunction]
#[pyo3(signature = (data, period=20, threshold=9.0))]
pub fn py_ccor<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    threshold: f64,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>, Arr<'py>)> {
    let (r, i, a, s) = gil_free(py, &[&*as_f64(&data)], |s| CCOR::compute_slice(s[0], period, threshold))?;
    Ok((r.into_pyarray(py), i.into_pyarray(py), a.into_pyarray(py), s.into_pyarray(py)))
}

/// Ehlers Cyber Cycle (CCYC): two-pole high-pass of a four-tap smoothed price.
///
/// Args:
///     data (array-like): Prices (the reference uses (high + low) / 2).
///     alpha (float): Damping, 0.01 to 0.99.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (cycle, trigger); NaN where the input is not finite.
///
/// Raises:
///     ValueError: If alpha is out of range.
#[pyfunction]
#[pyo3(signature = (data, alpha=0.07))]
pub fn py_ccyc<'py>(py: Python<'py>, data: ArrayIn<'py>, alpha: f64) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (c, t) = gil_free(py, &[&*as_f64(&data)], |s| CCYC::compute_slice(s[0], alpha))?;
    Ok((c.into_pyarray(py), t.into_pyarray(py)))
}

/// Detrended Synthetic Price (DSP): quarter-cycle EMA minus half-cycle EMA.
///
/// Args:
///     data (array-like): Prices (the reference uses (high + low + close) / 3).
///     period (int): Dominant cycle period, 4 to 200.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=40))]
pub fn py_dsp<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| DSP::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Autocorrelation Periodogram (EACP): dominant cycle from the autocorrelation spectrum.
///
/// Args:
///     data (array-like): Prices.
///     min_period (int): Shortest period, 3 to 500.
///     max_period (int): Longest period, 4 to 500 and above min_period.
///     avg_length (int): Correlation window, 0 to 500 (0 uses the lag).
///     enhance (bool): Cube the normalised power.
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (dominant_cycle, normalized_power); NaN where the
///     input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example max_period <= min_period).
#[pyfunction]
#[pyo3(signature = (data, min_period=8, max_period=48, avg_length=3, enhance=true))]
pub fn py_eacp<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    min_period: usize,
    max_period: usize,
    avg_length: usize,
    enhance: bool,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (d, p) = gil_free(py, &[&*as_f64(&data)], |s| EACP::compute_slice(s[0], min_period, max_period, avg_length, enhance))?;
    Ok((d.into_pyarray(py), p.into_pyarray(py)))
}

/// Homodyne Discriminator dominant cycle (HOMOD), in bars.
///
/// Args:
///     data (array-like): Prices (the reference uses (high + low + close) / 3).
///     min_period (float): Shortest reported cycle (>= 1).
///     max_period (float): Longest reported cycle (>= min_period + 0.5).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyfunction]
#[pyo3(signature = (data, min_period=6.0, max_period=50.0))]
pub fn py_homod<'py>(py: Python<'py>, data: ArrayIn<'py>, min_period: f64, max_period: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| HOMOD::compute_slice(s[0], min_period, max_period))?;
    Ok(out.into_pyarray(py))
}

/// Hilbert Transform Dominant Cycle Period (HT_DCPERIOD), in bars (6 to 50, smoothed).
///
/// Args:
///     data (array-like): Prices (the reference uses (high + low + close) / 3).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: Never for valid arrays (no parameters).
#[pyfunction]
#[pyo3(signature = (data,))]
pub fn py_ht_dcperiod<'py>(py: Python<'py>, data: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| HT_DCPERIOD::compute_slice(s[0]))?;
    Ok(out.into_pyarray(py))
}

/// Hilbert Transform Dominant Cycle Phase (HT_DCPHASE), in radians.
///
/// Args:
///     data (array-like): Prices (the reference uses (high + low + close) / 3).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: Never for valid arrays (no parameters).
#[pyfunction]
#[pyo3(signature = (data,))]
pub fn py_ht_dcphase<'py>(py: Python<'py>, data: ArrayIn<'py>) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| HT_DCPHASE::compute_slice(s[0]))?;
    Ok(out.into_pyarray(py))
}

/// Hilbert Transform Phasor components (HT_PHASOR).
///
/// Args:
///     data (array-like): Prices (the reference uses (high + low + close) / 3).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (inphase, quadrature); NaN where the input is not finite.
///
/// Raises:
///     ValueError: Never for valid arrays (no parameters).
#[pyfunction]
#[pyo3(signature = (data,))]
pub fn py_ht_phasor<'py>(py: Python<'py>, data: ArrayIn<'py>) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (i, q) = gil_free(py, &[&*as_f64(&data)], |s| HT_PHASOR::compute_slice(s[0]))?;
    Ok((i.into_pyarray(py), q.into_pyarray(py)))
}

/// Hilbert Transform Sine Wave (HT_SINE).
///
/// Args:
///     data (array-like): Prices (the reference uses (high + low + close) / 3).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (sine, lead_sine); NaN where the input is not finite.
///
/// Raises:
///     ValueError: Never for valid arrays (no parameters).
#[pyfunction]
#[pyo3(signature = (data,))]
pub fn py_ht_sine<'py>(py: Python<'py>, data: ArrayIn<'py>) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (s, l) = gil_free(py, &[&*as_f64(&data)], |s| HT_SINE::compute_slice(s[0]))?;
    Ok((s.into_pyarray(py), l.into_pyarray(py)))
}

/// Lunar Phase (LUNAR): illuminated fraction of the Moon, 0 (new) to 1 (full).
///
/// Args:
///     time (array-like of int): Bar open times in UTC seconds since 1970-01-01.
///
/// Returns:
///     numpy.ndarray: One value per timestamp.
///
/// Raises:
///     ValueError: Never for valid arrays (no parameters).
#[pyfunction]
#[pyo3(signature = (time,))]
pub fn py_lunar<'py>(py: Python<'py>, time: TimeIn<'py>) -> PyResult<Arr<'py>> {
    let t = time.as_array().to_vec();
    let out = gil_free_owned(py, t.len(), || LUNAR::compute_times(&t))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Phasor Analysis (PHASOR): phasor angle, derived period and trend state.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Cycle length in bars (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (angle, derived_period,
///     trend_state); trend_state is 1.0 (trend), -1.0 (cycle at a stall) or 0.0; NaN where
///     the input is not finite.
///
/// Raises:
///     ValueError: If period is 0.
#[pyfunction]
#[pyo3(signature = (data, period=28))]
pub fn py_phasor<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let (a, d, t) = gil_free(py, &[&*as_f64(&data)], |s| PHASOR::compute_slice(s[0], period))?;
    Ok((a.into_pyarray(py), d.into_pyarray(py), t.into_pyarray(py)))
}

/// Ehlers Sine Wave (SINE): normalised in-phase component, -1 to 1.
///
/// Args:
///     data (array-like): Prices.
///     hp_length (int): High-pass (detrending) length (>= 1).
///     ssf_length (int): Super smoother length (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a length is 0.
#[pyfunction]
#[pyo3(signature = (data, hp_length=40, ssf_length=10))]
pub fn py_sine<'py>(py: Python<'py>, data: ArrayIn<'py>, hp_length: usize, ssf_length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| SINE::compute_slice(s[0], hp_length, ssf_length))?;
    Ok(out.into_pyarray(py))
}

/// Solar Cycle (SOLAR): sine of the Sun's ecliptic longitude, -1 to 1.
///
/// Args:
///     time (array-like of int): Bar open times in UTC seconds since 1970-01-01.
///
/// Returns:
///     numpy.ndarray: One value per timestamp.
///
/// Raises:
///     ValueError: Never for valid arrays (no parameters).
#[pyfunction]
#[pyo3(signature = (time,))]
pub fn py_solar<'py>(py: Python<'py>, time: TimeIn<'py>) -> PyResult<Arr<'py>> {
    let t = time.as_array().to_vec();
    let out = gil_free_owned(py, t.len(), || SOLAR::compute_times(&t))?;
    Ok(out.into_pyarray(py))
}

/// Super-smoother Detrended Synthetic Price (SSFDSP).
///
/// Args:
///     data (array-like): Prices (the reference uses (high + low + close) / 3).
///     period (int): Dominant cycle period, 4 to 200.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If period is out of range.
#[pyfunction]
#[pyo3(signature = (data, period=40))]
pub fn py_ssfdsp<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| SSFDSP::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Even Better Sinewave, normalised form (EBSW_NORM), -1 to 1.
///
/// Args:
///     data (array-like): Prices.
///     hp_length (int): High-pass length (>= 1).
///     ssf_length (int): Super smoother length (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a length is 0.
#[pyfunction]
#[pyo3(signature = (data, hp_length=40, ssf_length=10))]
pub fn py_ebsw_norm<'py>(py: Python<'py>, data: ArrayIn<'py>, hp_length: usize, ssf_length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EBSW_NORM::compute_slice(s[0], hp_length, ssf_length))?;
    Ok(out.into_pyarray(py))
}

/// Centre of Gravity, zero-centred form (CG_CENTERED).
///
/// Args:
///     data (array-like): Prices.
///     length (int): Window length (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If length is 0.
#[pyfunction]
#[pyo3(signature = (data, length=10))]
pub fn py_cg_centered<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| CG_CENTERED::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_ccor, m)?)?;
    m.add_function(wrap_pyfunction!(py_ccyc, m)?)?;
    m.add_function(wrap_pyfunction!(py_cg_centered, m)?)?;
    m.add_function(wrap_pyfunction!(py_dsp, m)?)?;
    m.add_function(wrap_pyfunction!(py_eacp, m)?)?;
    m.add_function(wrap_pyfunction!(py_ebsw_norm, m)?)?;
    m.add_function(wrap_pyfunction!(py_homod, m)?)?;
    m.add_function(wrap_pyfunction!(py_ht_dcperiod, m)?)?;
    m.add_function(wrap_pyfunction!(py_ht_dcphase, m)?)?;
    m.add_function(wrap_pyfunction!(py_ht_phasor, m)?)?;
    m.add_function(wrap_pyfunction!(py_ht_sine, m)?)?;
    m.add_function(wrap_pyfunction!(py_lunar, m)?)?;
    m.add_function(wrap_pyfunction!(py_phasor, m)?)?;
    m.add_function(wrap_pyfunction!(py_sine, m)?)?;
    m.add_function(wrap_pyfunction!(py_solar, m)?)?;
    m.add_function(wrap_pyfunction!(py_ssfdsp, m)?)?;
    Ok(())
}
