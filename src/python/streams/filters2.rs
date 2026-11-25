//! Streaming classes: filters2.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::filters::extra::*;

use pyo3::exceptions::PyValueError;

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(LMS::DEFAULT_ORDER == 16);
    assert!(LMS::DEFAULT_MU == 0.5);
    assert!(LOESS::DEFAULT_LENGTH == 7);
    assert!(MODF::DEFAULT_PERIOD == 14);
    assert!(MODF::DEFAULT_BETA == 0.8);
    assert!(!MODF::DEFAULT_FEEDBACK);
    assert!(MODF::DEFAULT_FB_WEIGHT == 0.5);
    assert!(NOTCH::DEFAULT_PERIOD == 14);
    assert!(NOTCH::DEFAULT_BANDWIDTH == 0.3);
    assert!(NW::DEFAULT_PERIOD == 64);
    assert!(NW::DEFAULT_BANDWIDTH == 8.0);
    assert!(ONEEURO::DEFAULT_MIN_CUTOFF == 1.0);
    assert!(ONEEURO::DEFAULT_BETA == 0.007);
    assert!(ONEEURO::DEFAULT_D_CUTOFF == 1.0);
    assert!(RLS::DEFAULT_ORDER == 16);
    assert!(RLS::DEFAULT_LAMBDA == 0.99);
    assert!(ROOFING::DEFAULT_HP_LENGTH == 48);
    assert!(ROOFING::DEFAULT_SS_LENGTH == 10);
    assert!(matches!(SAK::DEFAULT_MODE, SwissArmyKnifeMode::Bp));
    assert!(SAK::DEFAULT_PERIOD == 20);
    assert!(SAK::DEFAULT_N == 10);
    assert!(SAK::DEFAULT_DELTA == 0.1);
    assert!(SGF::DEFAULT_WINDOW == 21);
    assert!(SGF::DEFAULT_ORDER == 2);
    assert!(SPBF::DEFAULT_SHORT_PERIOD == 40);
    assert!(SPBF::DEFAULT_LONG_PERIOD == 60);
    assert!(SPBF::DEFAULT_RMS_PERIOD == 50);
    assert!(VOSS::DEFAULT_PERIOD == 20);
    assert!(VOSS::DEFAULT_PREDICT == 3);
    assert!(VOSS::DEFAULT_BANDWIDTH == 0.25);
    assert!(WAVELET::DEFAULT_LEVELS == 4);
    assert!(WAVELET::DEFAULT_THRESHOLD == 1.0);
    assert!(WIENER::DEFAULT_LENGTH == 20);
    assert!(WIENER::DEFAULT_SMOOTH == 10);
};

stream_class! {
/// Least Mean Squares adaptive filter (LMS): normalised Widrow-Hoff predictor.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     order (int): Number of taps (2 to 128).
///     mu (float): Learning rate (0.01 to 1.99).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example order 1).
    PyLms, "LMS", LMS;
    (order: usize = 16, mu: f64 = 0.5) => LMS::new_checked(order, mu);
    single;
}

stream_class! {
/// LOESS filter (LOESS): tricube-weighted line fit over a trailing window, read at the window centre.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length, odd (3 to 1000).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example an even length).
    PyLoess, "LOESS", LOESS;
    (length: usize = 7) => LOESS::new_checked(length);
    single;
}

stream_class! {
/// Modular filter (MODF): two one-sided exponential bands blended by a latched side.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Smoothing period (>= 2).
///     beta (float): Blend weight (0 to 1): 1 is a smooth filter, 0 a trailing stop.
///     feedback (bool): Feed the previous output back into the input.
///     fb_weight (float): Feedback weight (0.01 to 1), used only with feedback on.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example beta 2).
    PyModf, "MODF", MODF;
    (period: usize = 14, beta: f64 = 0.8, feedback: bool = false, fb_weight: f64 = 0.5) => MODF::new_checked(period, beta, feedback, fb_weight);
    single;
}

stream_class! {
/// Notch filter (NOTCH): second-order IIR that removes one cycle length.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Cycle length to remove (>= 2).
///     bandwidth (float): Notch width relative to its centre frequency (0.01 to 0.99).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 1).
    PyNotch, "NOTCH", NOTCH;
    (period: usize = 14, bandwidth: f64 = 0.3) => NOTCH::new_checked(period, bandwidth);
    single;
}

stream_class! {
/// Nadaraya-Watson kernel regression (NW): Gaussian-weighted average of the last inputs.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window length (>= 1).
///     bandwidth (float): Gaussian kernel width in bars (>= 0.1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
    PyNw, "NW", NW;
    (period: usize = 64, bandwidth: f64 = 8.0) => NW::new_checked(period, bandwidth);
    single;
}

stream_class! {
/// One Euro filter (ONEEURO): exponential smoother whose cutoff rises with speed.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     min_cutoff (float): Minimum cutoff frequency (>= 0.001).
///     beta (float): Speed coefficient (>= 0).
///     d_cutoff (float): Cutoff frequency of the speed estimate (>= 0.001).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example beta -1).
    PyOneeuro, "ONEEURO", ONEEURO;
    (min_cutoff: f64 = 1.0, beta: f64 = 0.007, d_cutoff: f64 = 1.0) => ONEEURO::new_checked(min_cutoff, beta, d_cutoff);
    single;
}

stream_class! {
/// Recursive Least Squares adaptive filter (RLS): a-priori prediction of an adaptive FIR.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     order (int): Number of taps (2 to 64).
///     lambda_ (float): Forgetting factor, in (0, 1].
///
/// Raises:
///     ValueError: If a parameter is out of range (for example lambda_ 1.5).
    PyRls, "RLS", RLS;
    (order: usize = 16, lambda_: f64 = 0.99) => RLS::new_checked(order, lambda_);
    single;
}

stream_class! {
/// Ehlers Recursive Median filter (RMED): exponential smoother of the 5-bar median.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Cutoff period (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
    PyRmed, "RMED", RMED;
    (period: usize = 12) => RMED::new_checked(period);
    single;
}

stream_class! {
/// Ehlers Roofing filter (ROOFING): two-pole high-pass followed by a super smoother.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     hp_length (int): High-pass cutoff period (>= 1).
///     ss_length (int): Super smoother cutoff period (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example hp_length 0).
    PyRoofing, "ROOFING", ROOFING;
    (hp_length: usize = 48, ss_length: usize = 10) => ROOFING::new_checked(hp_length, ss_length);
    single;
}

stream_class! {
/// Ehlers Swiss Army Knife filter (SAK): one second-order recursion, nine filters.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     filter_type (str): "EMA", "SMA", "Gauss", "Butter", "Smooth", "HP", "2PHP", "BP" or "BS".
///     period (int): Period (>= 2).
///     n (int): SMA length (>= 1), used only in SMA mode.
///     delta (float): Bandwidth (>= 0.01), used only in BP and BS modes.
///
/// Raises:
///     ValueError: If filter_type is unknown or a parameter is out of range (for example period 1, or EMA with period 4, where the coefficients are not finite).
    PySak, "SAK", SAK;
    (filter_type: &str = "BP", period: usize = 20, n: usize = 10, delta: f64 = 0.1) => SAK::new_checked(
            SwissArmyKnifeMode::from_name(filter_type).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unknown filter_type {filter_type:?}; expected EMA, SMA, Gauss, Butter, Smooth, HP, 2PHP, BP or BS"
                ))
            })?,
            period,
            n,
            delta,
        );
    single;
}

stream_class! {
/// Savitzky-Golay filter (SGF): polynomial smoothing weights over a trailing window.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     window (int): Window length, odd (3 to 1000).
///     order (int): Polynomial order (2 to 4, below window).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example an even window).
    PySgf, "SGF", SGF;
    (window: usize = 21, order: usize = 2) => SGF::new_checked(window, order);
    single;
}

stream_class! {
/// Ehlers Super Passband filter (SPBF) with its RMS envelope.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, rms_upper, rms_lower)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     short_period (int): Short EMA period, alpha = 5 / period (>= 1).
///     long_period (int): Long EMA period, alpha = 5 / period (>= 1).
///     rms_period (int): RMS window (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example rms_period 0).
    PySpbf, "SPBF", SPBF;
    (short_period: usize = 40, long_period: usize = 60, rms_period: usize = 50) => SPBF::new_checked(short_period, long_period, rms_period);
    multi [value, rms_upper, rms_lower] get [rms_upper, rms_lower];
}

stream_class! {
/// Ultrasmooth filter (USF): input minus a two-pole high-pass, a low-lag smoother.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Cutoff period (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 0).
    PyUsf, "USF", USF;
    (length: usize = 20) => USF::new_checked(length);
    single;
}

stream_class! {
/// Ehlers Voss predictive filter (VOSS) with its band-pass input.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, filt)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): Cycle period (2 to 5000).
///     predict (int): Prediction in bars (1 to 100).
///     bandwidth (float): Band-pass width relative to the period (0.01 to 0.99).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example predict 0).
    PyVoss, "VOSS", VOSS;
    (period: usize = 20, predict: usize = 3, bandwidth: f64 = 0.25) => VOSS::new_checked(period, predict, bandwidth);
    multi [value, filt] get [filt];
}

stream_class! {
/// Wavelet denoising filter (WAVELET): causal Haar decomposition with soft thresholding.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     levels (int): Decomposition levels (1 to 8).
///     threshold (float): Noise threshold multiplier (0 to 5); 0 passes the input through.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example levels 9).
    PyWavelet, "WAVELET", WAVELET;
    (levels: usize = 4, threshold: f64 = 1.0) => WAVELET::new_checked(levels, threshold);
    single;
}

stream_class! {
/// Adaptive Wiener filter (WIENER): blends the mean and the input by the signal-to-noise gain.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Noise window (5 to 500).
///     smooth (int): Mean and signal-power window (2 to 100).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 4).
    PyWiener, "WIENER", WIENER;
    (length: usize = 20, smooth: usize = 10) => WIENER::new_checked(length, smooth);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyLms>()?;
    m.add_class::<PyLoess>()?;
    m.add_class::<PyModf>()?;
    m.add_class::<PyNotch>()?;
    m.add_class::<PyNw>()?;
    m.add_class::<PyOneeuro>()?;
    m.add_class::<PyRls>()?;
    m.add_class::<PyRmed>()?;
    m.add_class::<PyRoofing>()?;
    m.add_class::<PySak>()?;
    m.add_class::<PySgf>()?;
    m.add_class::<PySpbf>()?;
    m.add_class::<PyUsf>()?;
    m.add_class::<PyVoss>()?;
    m.add_class::<PyWavelet>()?;
    m.add_class::<PyWiener>()?;
    Ok(())
}
