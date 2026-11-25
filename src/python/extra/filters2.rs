#![allow(clippy::useless_conversion, clippy::too_many_arguments, clippy::type_complexity)] // pyo3 signatures are fixed by the API
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::filters::extra::*;
use crate::python::{as_f64, gil_free, ArrayIn};

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(LeastMeanSquaresFilter::DEFAULT_ORDER == 16);
    assert!(LeastMeanSquaresFilter::DEFAULT_MU == 0.5);
    assert!(LoessFilter::DEFAULT_LENGTH == 7);
    assert!(ModularFilter::DEFAULT_PERIOD == 14);
    assert!(ModularFilter::DEFAULT_BETA == 0.8);
    assert!(!ModularFilter::DEFAULT_FEEDBACK);
    assert!(ModularFilter::DEFAULT_FB_WEIGHT == 0.5);
    assert!(NotchFilter::DEFAULT_PERIOD == 14);
    assert!(NotchFilter::DEFAULT_BANDWIDTH == 0.3);
    assert!(NadarayaWatsonFilter::DEFAULT_PERIOD == 64);
    assert!(NadarayaWatsonFilter::DEFAULT_BANDWIDTH == 8.0);
    assert!(OneEuroFilter::DEFAULT_MIN_CUTOFF == 1.0);
    assert!(OneEuroFilter::DEFAULT_BETA == 0.007);
    assert!(OneEuroFilter::DEFAULT_D_CUTOFF == 1.0);
    assert!(RecursiveLeastSquaresFilter::DEFAULT_ORDER == 16);
    assert!(RecursiveLeastSquaresFilter::DEFAULT_LAMBDA == 0.99);
    assert!(EhlersRoofingFilter::DEFAULT_HP_LENGTH == 48);
    assert!(EhlersRoofingFilter::DEFAULT_SS_LENGTH == 10);
    assert!(matches!(SwissArmyKnifeFilter::DEFAULT_MODE, SwissArmyKnifeMode::Bp));
    assert!(SwissArmyKnifeFilter::DEFAULT_PERIOD == 20);
    assert!(SwissArmyKnifeFilter::DEFAULT_N == 10);
    assert!(SwissArmyKnifeFilter::DEFAULT_DELTA == 0.1);
    assert!(SavitzkyGolayFilter::DEFAULT_WINDOW == 21);
    assert!(SavitzkyGolayFilter::DEFAULT_ORDER == 2);
    assert!(EhlersSuperPassbandFilter::DEFAULT_SHORT_PERIOD == 40);
    assert!(EhlersSuperPassbandFilter::DEFAULT_LONG_PERIOD == 60);
    assert!(EhlersSuperPassbandFilter::DEFAULT_RMS_PERIOD == 50);
    assert!(EhlersVossPredictiveFilter::DEFAULT_PERIOD == 20);
    assert!(EhlersVossPredictiveFilter::DEFAULT_PREDICT == 3);
    assert!(EhlersVossPredictiveFilter::DEFAULT_BANDWIDTH == 0.25);
    assert!(WaveletDenoisingFilter::DEFAULT_LEVELS == 4);
    assert!(WaveletDenoisingFilter::DEFAULT_THRESHOLD == 1.0);
    assert!(WienerFilter::DEFAULT_LENGTH == 20);
    assert!(WienerFilter::DEFAULT_SMOOTH == 10);
};

type Arr<'py> = Bound<'py, PyArray1<f64>>;

/// Least Mean Squares adaptive filter (LMS): normalised Widrow-Hoff predictor.
///
/// Args:
///     data (array-like): Prices.
///     order (int): Number of taps (2 to 128).
///     mu (float): Learning rate (0.01 to 1.99).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first `order` inputs and where the
///     input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example order 1).
#[pyfunction]
#[pyo3(signature = (data, order=16, mu=0.5))]
pub fn py_lms<'py>(py: Python<'py>, data: ArrayIn<'py>, order: usize, mu: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| LMS::compute_slice(s[0], order, mu))?;
    Ok(out.into_pyarray(py))
}

/// LOESS filter (LOESS): tricube-weighted line fit over a trailing window, read at the
/// window centre.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Window length, odd (3 to 1000).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN on the second input (singular fit) and where
///     the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example an even length).
#[pyfunction]
#[pyo3(signature = (data, length=7))]
pub fn py_loess<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| LOESS::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// Modular filter (MODF): two one-sided exponential bands blended by a latched side.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Smoothing period (>= 2).
///     beta (float): Blend weight (0 to 1): 1 is a smooth filter, 0 a trailing stop.
///     feedback (bool): Feed the previous output back into the input.
///     fb_weight (float): Feedback weight (0.01 to 1), used only with feedback on.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example beta 2).
#[pyfunction]
#[pyo3(signature = (data, period=14, beta=0.8, feedback=false, fb_weight=0.5))]
pub fn py_modf<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    beta: f64,
    feedback: bool,
    fb_weight: f64,
) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| MODF::compute_slice(s[0], period, beta, feedback, fb_weight))?;
    Ok(out.into_pyarray(py))
}

/// Notch filter (NOTCH): second-order IIR that removes one cycle length.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Cycle length to remove (>= 2).
///     bandwidth (float): Notch width relative to its centre frequency (0.01 to 0.99).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 1).
#[pyfunction]
#[pyo3(signature = (data, period=14, bandwidth=0.3))]
pub fn py_notch<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, bandwidth: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| NOTCH::compute_slice(s[0], period, bandwidth))?;
    Ok(out.into_pyarray(py))
}

/// Nadaraya-Watson kernel regression (NW): Gaussian-weighted average of the last inputs.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Window length (>= 1).
///     bandwidth (float): Gaussian kernel width in bars (>= 0.1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyfunction]
#[pyo3(signature = (data, period=64, bandwidth=8.0))]
pub fn py_nw<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, bandwidth: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| NW::compute_slice(s[0], period, bandwidth))?;
    Ok(out.into_pyarray(py))
}

/// One Euro filter (ONEEURO): exponential smoother whose cutoff rises with speed.
///
/// Args:
///     data (array-like): Prices.
///     min_cutoff (float): Minimum cutoff frequency (>= 0.001).
///     beta (float): Speed coefficient (>= 0).
///     d_cutoff (float): Cutoff frequency of the speed estimate (>= 0.001).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example beta -1).
#[pyfunction]
#[pyo3(signature = (data, min_cutoff=1.0, beta=0.007, d_cutoff=1.0))]
pub fn py_oneeuro<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    min_cutoff: f64,
    beta: f64,
    d_cutoff: f64,
) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| ONEEURO::compute_slice(s[0], min_cutoff, beta, d_cutoff))?;
    Ok(out.into_pyarray(py))
}

/// Recursive Least Squares adaptive filter (RLS): a-priori prediction of an adaptive FIR.
///
/// Args:
///     data (array-like): Prices.
///     order (int): Number of taps (2 to 64).
///     lambda_ (float): Forgetting factor, in (0, 1].
///
/// Returns:
///     numpy.ndarray: One value per input; NaN until the weights have moved off zero
///     (normally the first two inputs) and where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example lambda_ 1.5).
#[pyfunction]
#[pyo3(signature = (data, order=16, lambda_=0.99))]
pub fn py_rls<'py>(py: Python<'py>, data: ArrayIn<'py>, order: usize, lambda_: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| RLS::compute_slice(s[0], order, lambda_))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Recursive Median filter (RMED): exponential smoother of the 5-bar median.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Cutoff period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyfunction]
#[pyo3(signature = (data, period=12))]
pub fn py_rmed<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| RMED::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Roofing filter (ROOFING): two-pole high-pass followed by a super smoother.
///
/// Args:
///     data (array-like): Prices.
///     hp_length (int): High-pass cutoff period (>= 1).
///     ss_length (int): Super smoother cutoff period (>= 1).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example hp_length 0).
#[pyfunction]
#[pyo3(signature = (data, hp_length=48, ss_length=10))]
pub fn py_roofing<'py>(py: Python<'py>, data: ArrayIn<'py>, hp_length: usize, ss_length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| ROOFING::compute_slice(s[0], hp_length, ss_length))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Swiss Army Knife filter (SAK): one second-order recursion, nine filters.
///
/// Args:
///     data (array-like): Prices (the reference uses the close).
///     filter_type (str): "EMA", "SMA", "Gauss", "Butter", "Smooth", "HP", "2PHP", "BP" or
///         "BS".
///     period (int): Period (>= 2).
///     n (int): SMA length (>= 1), used only in SMA mode.
///     delta (float): Bandwidth (>= 0.01), used only in BP and BS modes.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If filter_type is unknown or a parameter is out of range (for example
///         period 1, or EMA with period 4, where the coefficients are not finite).
#[pyfunction]
#[pyo3(signature = (data, filter_type="BP", period=20, n=10, delta=0.1))]
pub fn py_sak<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    filter_type: &str,
    period: usize,
    n: usize,
    delta: f64,
) -> PyResult<Arr<'py>> {
    let mode = SwissArmyKnifeMode::from_name(filter_type).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown filter_type {filter_type:?}; expected EMA, SMA, Gauss, Butter, Smooth, HP, 2PHP, BP or BS"
        ))
    })?;
    let out = gil_free(py, &[&*as_f64(&data)], |s| SAK::compute_slice(s[0], mode, period, n, delta))?;
    Ok(out.into_pyarray(py))
}

/// Savitzky-Golay filter (SGF): polynomial smoothing weights over a trailing window.
///
/// Args:
///     data (array-like): Prices.
///     window (int): Window length, odd (3 to 1000).
///     order (int): Polynomial order (2 to 4, below window).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example an even window).
#[pyfunction]
#[pyo3(signature = (data, window=21, order=2))]
pub fn py_sgf<'py>(py: Python<'py>, data: ArrayIn<'py>, window: usize, order: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| SGF::compute_slice(s[0], window, order))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Super Passband filter (SPBF) with its RMS envelope.
///
/// Args:
///     data (array-like): Prices.
///     short_period (int): Short EMA period, alpha = 5 / period (>= 1).
///     long_period (int): Long EMA period, alpha = 5 / period (>= 1).
///     rms_period (int): RMS window (>= 1).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: (pb, rms_upper, rms_lower); NaN
///     where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example rms_period 0).
#[pyfunction]
#[pyo3(signature = (data, short_period=40, long_period=60, rms_period=50))]
pub fn py_spbf<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    short_period: usize,
    long_period: usize,
    rms_period: usize,
) -> PyResult<(Arr<'py>, Arr<'py>, Arr<'py>)> {
    let (pb, up, lo) = gil_free(py, &[&*as_f64(&data)], |s| SPBF::compute_slice(s[0], short_period, long_period, rms_period))?;
    Ok((pb.into_pyarray(py), up.into_pyarray(py), lo.into_pyarray(py)))
}

/// Ultrasmooth filter (USF): input minus a two-pole high-pass, a low-lag smoother.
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
pub fn py_usf<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| USF::compute_slice(s[0], length))?;
    Ok(out.into_pyarray(py))
}

/// Ehlers Voss predictive filter (VOSS) with its band-pass input.
///
/// Args:
///     data (array-like): Prices.
///     period (int): Cycle period (2 to 5000).
///     predict (int): Prediction in bars (1 to 100).
///     bandwidth (float): Band-pass width relative to the period (0.01 to 0.99).
///
/// Returns:
///     tuple[numpy.ndarray, numpy.ndarray]: (voss, filt); NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example predict 0).
#[pyfunction]
#[pyo3(signature = (data, period=20, predict=3, bandwidth=0.25))]
pub fn py_voss<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    predict: usize,
    bandwidth: f64,
) -> PyResult<(Arr<'py>, Arr<'py>)> {
    let (v, f) = gil_free(py, &[&*as_f64(&data)], |s| VOSS::compute_slice(s[0], period, predict, bandwidth))?;
    Ok((v.into_pyarray(py), f.into_pyarray(py)))
}

/// Wavelet denoising filter (WAVELET): causal Haar decomposition with soft thresholding.
///
/// Args:
///     data (array-like): Prices.
///     levels (int): Decomposition levels (1 to 8).
///     threshold (float): Noise threshold multiplier (0 to 5); 0 passes the input through.
///
/// Returns:
///     numpy.ndarray: One value per input; NaN where the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example levels 9).
#[pyfunction]
#[pyo3(signature = (data, levels=4, threshold=1.0))]
pub fn py_wavelet<'py>(py: Python<'py>, data: ArrayIn<'py>, levels: usize, threshold: f64) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| WAVELET::compute_slice(s[0], levels, threshold))?;
    Ok(out.into_pyarray(py))
}

/// Adaptive Wiener filter (WIENER): blends the mean and the input by the signal-to-noise
/// gain.
///
/// Args:
///     data (array-like): Prices.
///     length (int): Noise window (5 to 500).
///     smooth (int): Mean and signal-power window (2 to 100).
///
/// Returns:
///     numpy.ndarray: One value per input; NaN for the first 2 * smooth - 2 inputs and where
///     the input is not finite.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 4).
#[pyfunction]
#[pyo3(signature = (data, length=20, smooth=10))]
pub fn py_wiener<'py>(py: Python<'py>, data: ArrayIn<'py>, length: usize, smooth: usize) -> PyResult<Arr<'py>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| WIENER::compute_slice(s[0], length, smooth))?;
    Ok(out.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_lms, m)?)?;
    m.add_function(wrap_pyfunction!(py_loess, m)?)?;
    m.add_function(wrap_pyfunction!(py_modf, m)?)?;
    m.add_function(wrap_pyfunction!(py_notch, m)?)?;
    m.add_function(wrap_pyfunction!(py_nw, m)?)?;
    m.add_function(wrap_pyfunction!(py_oneeuro, m)?)?;
    m.add_function(wrap_pyfunction!(py_rls, m)?)?;
    m.add_function(wrap_pyfunction!(py_rmed, m)?)?;
    m.add_function(wrap_pyfunction!(py_roofing, m)?)?;
    m.add_function(wrap_pyfunction!(py_sak, m)?)?;
    m.add_function(wrap_pyfunction!(py_sgf, m)?)?;
    m.add_function(wrap_pyfunction!(py_spbf, m)?)?;
    m.add_function(wrap_pyfunction!(py_usf, m)?)?;
    m.add_function(wrap_pyfunction!(py_voss, m)?)?;
    m.add_function(wrap_pyfunction!(py_wavelet, m)?)?;
    m.add_function(wrap_pyfunction!(py_wiener, m)?)?;
    Ok(())
}
