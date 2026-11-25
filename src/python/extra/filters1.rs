#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

use crate::filters::extra::*;
use crate::python::{as_f64, gil_free, ArrayIn};

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(EhlersAutomaticGainControl::DEFAULT_DECAY == 0.991);
    assert!(EhlersAutomaticGainControl::DEFAULT_HP_LENGTH == 48);
    assert!(EhlersAutomaticGainControl::DEFAULT_SS_LENGTH == 10);
    assert!(EhlersAdaptiveLaguerreFilter::DEFAULT_LENGTH == 20);
    assert!(EhlersAdaptiveLaguerreFilter::DEFAULT_MEDIAN_LENGTH == 5);
    assert!(BaxterKingFilter::DEFAULT_P_LOW == 6);
    assert!(BaxterKingFilter::DEFAULT_P_HIGH == 32);
    assert!(BaxterKingFilter::DEFAULT_K == 12);
    assert!(BilateralFilter::DEFAULT_LENGTH == 20);
    assert!(BilateralFilter::DEFAULT_SIGMA_S_RATIO == 0.5);
    assert!(BilateralFilter::DEFAULT_SIGMA_R_MULT == 1.0);
    assert!(BandpassFilter::DEFAULT_LOWER == 10);
    assert!(BandpassFilter::DEFAULT_UPPER == 20);
    assert!(ChristianoFitzgeraldFilter::DEFAULT_P_LOW == 6);
    assert!(ChristianoFitzgeraldFilter::DEFAULT_P_HIGH == 32);
    assert!(ChristianoFitzgeraldFilter::DEFAULT_MAX_LOOKBACK == 500);
    assert!(ChebyshevType1Filter::DEFAULT_LENGTH == 20);
    assert!(ChebyshevType1Filter::DEFAULT_RIPPLE == 1.0);
    assert!(ChebyshevType2Filter::DEFAULT_LENGTH == 10);
    assert!(ChebyshevType2Filter::DEFAULT_ATTENUATION == 5.0);
    assert!(GaussianFilter::DEFAULT_SIGMA == 1.0);
    assert!(HodrickPrescottFilter::DEFAULT_LAMBDA == 677.0);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;

/// Ehlers Automatic Gain Control (AGC): roofing filter divided by its decaying peak.
///
/// Args:
///     data (array-like): Prices.
///     decay (float): Peak decay per bar (0.9 to 0.9999).
///     hp_length (int): High-pass cutoff period (>= 1).
///     ss_length (int): Super smoother cutoff period (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (agc, filter); NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example decay 0.5).
#[pyfunction]
#[pyo3(signature = (data, decay=0.991, hp_length=48, ss_length=10))]
pub fn py_agc<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    decay: f64,
    hp_length: usize,
    ss_length: usize,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (a, f) = gil_free(py, &[&*as_f64(&data)], |s| AGC::compute_slice(s[0], decay, hp_length, ss_length))?;
    Ok((a.into_pyarray(py), f.into_pyarray(py)))
}

/// Ehlers Adaptive Laguerre Filter (ALAGUERRE).
///
/// Args:
///     data (array-like): Prices.
///     length (int): Lookback of the tracking-error range (1 to 200).
///     median_length (int): Lookback of the median of the adaptive alpha (1 to 50).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 0).
#[pyfunction]
#[pyo3(signature = (data, length=20, median_length=5))]
pub fn py_alaguerre<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize, median_length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| ALAGUERRE::compute_slice(s[0], length, median_length))?;
    Ok(out.into_pyarray(py))
}

/// Baxter-King band-pass filter (BAXTERKING), trailing form: the value at bar t is the
/// cycle estimate for bar t - k.
///
/// Args:
///     data (array-like): Prices (the reference uses the close).
///     p_low (int): Shortest cycle passed (>= 2).
///     p_high (int): Longest cycle passed (> p_low).
///     k (int): Half-length of the filter (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN during the first 2k inputs and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example p_high <= p_low).
#[pyfunction]
#[pyo3(signature = (data, p_low=6, p_high=32, k=12))]
pub fn py_baxterking<'py>(py: Python<'py>, data: ArrayIn<'py>, p_low: usize, p_high: usize, k: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| BAXTERKING::compute_slice(s[0], p_low, p_high, k))?;
    Ok(out.into_pyarray(py))
}

/// Bessel 2nd order filter (BESSEL).
///
/// Args:
///     data (array-like): Prices.
///     length (int): Cutoff period (>= 2).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 1).
#[pyfunction]
#[pyo3(signature = (data, length=20))]
pub fn py_bessel<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| BESSEL::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// Bilateral filter (BILATERAL): edge-preserving weighted average.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Window length (>= 2).
///     sigma_s_ratio (float): Spatial sigma as a fraction of length (>= 0.01).
///     sigma_r_mult (float): Range sigma as a multiple of the window stdev (>= 0.01).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN during warm-up and where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 1).
#[pyfunction]
#[pyo3(signature = (data, length=20, sigma_s_ratio=0.5, sigma_r_mult=1.0))]
pub fn py_bilateral<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    length: usize,
    sigma_s_ratio: f64,
    sigma_r_mult: f64,
) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| BILATERAL::compute_slice(s[0], length, sigma_s_ratio, sigma_r_mult))?;
    Ok(out.into_pyarray(py))
}

/// Band-pass filter (BPF), returned as price minus band-pass.
///
/// Args:
///     data (array-like): Prices.
///     lower (int): High-pass cutoff period (>= 1).
///     upper (int): Low-pass cutoff period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example lower 0).
#[pyfunction]
#[pyo3(signature = (data, lower=10, upper=20))]
pub fn py_bpf<'py>(py: Python<'py>, data: ArrayIn<'py>, lower: usize, upper: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| BPF::compute_slice(s[0], lower, upper))?;
    Ok(out.into_pyarray(py))
}

/// Butterworth 2nd order filter (BUTTER), biquad form.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Cutoff period (>= 2).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 1).
#[pyfunction]
#[pyo3(signature = (data, length=20))]
pub fn py_butter<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| BUTTER::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers 3-pole Butterworth filter (BUTTER3).
///
/// Args:
///     data (array-like): Prices.
///     length (int): Cutoff period (>= 2).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 1).
#[pyfunction]
#[pyo3(signature = (data, length=20))]
pub fn py_butter3<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| BUTTER3::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// Christiano-Fitzgerald band-pass filter (CFITZ), one-sided form.
///
/// Args:
///     data (array-like): Prices (the reference uses the close).
///     p_low (int): Shortest cycle passed (>= 2).
///     p_high (int): Longest cycle passed (> p_low).
///     max_lookback (int): Maximum history used (10 to 5000).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example max_lookback 5).
#[pyfunction]
#[pyo3(signature = (data, p_low=6, p_high=32, max_lookback=500))]
pub fn py_cfitz<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    p_low: usize,
    p_high: usize,
    max_lookback: usize,
) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| CFITZ::compute_slice(s[0], p_low, p_high, max_lookback))?;
    Ok(out.into_pyarray(py))
}

/// Chebyshev type I filter (CHEBY1).
///
/// Args:
///     data (array-like): Prices.
///     length (int): Cutoff period (>= 2).
///     ripple (float): Passband ripple in dB (>= 0.01).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example ripple 0).
#[pyfunction]
#[pyo3(signature = (data, length=20, ripple=1.0))]
pub fn py_cheby1<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize, ripple: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| CHEBY1::compute_slice(s[0], length, ripple))?;
    Ok(out.into_pyarray(py))
}

/// Chebyshev type II filter (CHEBY2).
///
/// Args:
///     data (array-like): Prices.
///     length (int): Cutoff period (>= 2).
///     attenuation (float): Stopband attenuation in dB (>= 0.1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example attenuation 0).
#[pyfunction]
#[pyo3(signature = (data, length=10, attenuation=5.0))]
pub fn py_cheby2<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize, attenuation: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| CHEBY2::compute_slice(s[0], length, attenuation))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Distance Coefficient Filter (EDCF).
///
/// Args:
///     data (array-like): Prices (the reference uses (high + low) / 2).
///     length (int): Window length (2 to 50).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 51).
#[pyfunction]
#[pyo3(signature = (data, length=15))]
pub fn py_edcf<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| EDCF::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// Elliptic 2nd order filter (ELLIPTIC), 1 dB ripple and 40 dB attenuation.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Cutoff period (>= 2).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 1).
#[pyfunction]
#[pyo3(signature = (data, length=20))]
pub fn py_elliptic<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| ELLIPTIC::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// Gaussian kernel filter (GAUSS), causal and lagged.
///
/// Args:
///     data (array-like): Prices.
///     sigma (float): Kernel standard deviation in bars (0.1 to 10).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example sigma 0).
#[pyfunction]
#[pyo3(signature = (data, sigma=1.0))]
pub fn py_gauss<'py>(py: Python<'py>, data: ArrayIn<'py>, sigma: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| GAUSS::compute_slice(s[0], sigma))?;
    Ok(out.into_pyarray(py))
}

/// One-sided Hodrick-Prescott filter (HP).
///
/// Args:
///     data (array-like): Prices.
///     lambda_ (float): Smoothing parameter (>= 0.1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (trend, cycle); NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example lambda_ 0).
#[pyfunction]
#[pyo3(signature = (data, lambda_=677.0))]
pub fn py_hp<'py>(py: Python<'py>, data: ArrayIn<'py>, lambda_: f64) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (t, c) = gil_free(py, &[&*as_f64(&data)], |s| HP::compute_slice(s[0], lambda_))?;
    Ok((t.into_pyarray(py), c.into_pyarray(py)))
}

/// 2-pole high-pass filter (HPF), returned as price minus high-pass.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Cutoff period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 0).
#[pyfunction]
#[pyo3(signature = (data, length=40))]
pub fn py_hpf<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| HPF::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// 2-pole super smoother filter on the raw price (SSF2).
///
/// Args:
///     data (array-like): Prices.
///     length (int): Cutoff period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 0).
#[pyfunction]
#[pyo3(signature = (data, length=20))]
pub fn py_ssf2<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| SSF2::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// 3-pole super smoother filter on the raw price (SSF3).
///
/// Args:
///     data (array-like): Prices.
///     length (int): Cutoff period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 0).
#[pyfunction]
#[pyo3(signature = (data, length=20))]
pub fn py_ssf3<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| SSF3::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_ssf3, m)?)?;
    m.add_function(wrap_pyfunction!(py_agc, m)?)?;
    m.add_function(wrap_pyfunction!(py_alaguerre, m)?)?;
    m.add_function(wrap_pyfunction!(py_baxterking, m)?)?;
    m.add_function(wrap_pyfunction!(py_bessel, m)?)?;
    m.add_function(wrap_pyfunction!(py_bilateral, m)?)?;
    m.add_function(wrap_pyfunction!(py_bpf, m)?)?;
    m.add_function(wrap_pyfunction!(py_butter, m)?)?;
    m.add_function(wrap_pyfunction!(py_butter3, m)?)?;
    m.add_function(wrap_pyfunction!(py_cfitz, m)?)?;
    m.add_function(wrap_pyfunction!(py_cheby1, m)?)?;
    m.add_function(wrap_pyfunction!(py_cheby2, m)?)?;
    m.add_function(wrap_pyfunction!(py_edcf, m)?)?;
    m.add_function(wrap_pyfunction!(py_elliptic, m)?)?;
    m.add_function(wrap_pyfunction!(py_gauss, m)?)?;
    m.add_function(wrap_pyfunction!(py_hp, m)?)?;
    m.add_function(wrap_pyfunction!(py_hpf, m)?)?;
    m.add_function(wrap_pyfunction!(py_ssf2, m)?)?;
    Ok(())
}
