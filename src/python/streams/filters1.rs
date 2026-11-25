//! Streaming classes: filters1.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::filters::extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(AGC::DEFAULT_DECAY == 0.991);
    assert!(AGC::DEFAULT_HP_LENGTH == 48);
    assert!(AGC::DEFAULT_SS_LENGTH == 10);
    assert!(ALAGUERRE::DEFAULT_LENGTH == 20);
    assert!(ALAGUERRE::DEFAULT_MEDIAN_LENGTH == 5);
    assert!(BAXTERKING::DEFAULT_P_LOW == 6);
    assert!(BAXTERKING::DEFAULT_P_HIGH == 32);
    assert!(BAXTERKING::DEFAULT_K == 12);
    assert!(BILATERAL::DEFAULT_LENGTH == 20);
    assert!(BILATERAL::DEFAULT_SIGMA_S_RATIO == 0.5);
    assert!(BILATERAL::DEFAULT_SIGMA_R_MULT == 1.0);
    assert!(BPF::DEFAULT_LOWER == 10);
    assert!(BPF::DEFAULT_UPPER == 20);
    assert!(CFITZ::DEFAULT_P_LOW == 6);
    assert!(CFITZ::DEFAULT_P_HIGH == 32);
    assert!(CFITZ::DEFAULT_MAX_LOOKBACK == 500);
    assert!(CHEBY1::DEFAULT_LENGTH == 20);
    assert!(CHEBY1::DEFAULT_RIPPLE == 1.0);
    assert!(CHEBY2::DEFAULT_LENGTH == 10);
    assert!(CHEBY2::DEFAULT_ATTENUATION == 5.0);
    assert!(GAUSS::DEFAULT_SIGMA == 1.0);
    assert!(HP::DEFAULT_LAMBDA == 677.0);
};

stream_class! {
/// Ehlers Automatic Gain Control (AGC): roofing filter divided by its decaying peak.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, filter)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     decay (float): Peak decay per bar (0.9 to 0.9999).
///     hp_length (int): High-pass cutoff period (>= 1).
///     ss_length (int): Super smoother cutoff period (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example decay 0.5).
    PyAgc, "AGC", AGC;
    (decay: f64 = 0.991, hp_length: usize = 48, ss_length: usize = 10) => AGC::new_checked(decay, hp_length, ss_length);
    multi [value, filter] get [filter];
}

stream_class! {
/// Ehlers Adaptive Laguerre Filter (ALAGUERRE).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Lookback of the tracking-error range (1 to 200).
///     median_length (int): Lookback of the median of the adaptive alpha (1 to 50).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 0).
    PyAlaguerre, "ALAGUERRE", ALAGUERRE;
    (length: usize = 20, median_length: usize = 5) => ALAGUERRE::new_checked(length, median_length);
    single;
}

stream_class! {
/// Baxter-King band-pass filter (BAXTERKING), trailing form: the value at bar t is the cycle estimate for bar t - k.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     p_low (int): Shortest cycle passed (>= 2).
///     p_high (int): Longest cycle passed (> p_low).
///     k (int): Half-length of the filter (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example p_high <= p_low).
    PyBaxterking, "BAXTERKING", BAXTERKING;
    (p_low: usize = 6, p_high: usize = 32, k: usize = 12) => BAXTERKING::new_checked(p_low, p_high, k);
    single;
}

stream_class! {
/// Bessel 2nd order filter (BESSEL).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Cutoff period (>= 2).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 1).
    PyBessel, "BESSEL", BESSEL;
    (length: usize = 20) => BESSEL::new_checked(length);
    single;
}

stream_class! {
/// Bilateral filter (BILATERAL): edge-preserving weighted average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length (>= 2).
///     sigma_s_ratio (float): Spatial sigma as a fraction of length (>= 0.01).
///     sigma_r_mult (float): Range sigma as a multiple of the window stdev (>= 0.01).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 1).
    PyBilateral, "BILATERAL", BILATERAL;
    (length: usize = 20, sigma_s_ratio: f64 = 0.5, sigma_r_mult: f64 = 1.0) => BILATERAL::new_checked(length, sigma_s_ratio, sigma_r_mult);
    single;
}

stream_class! {
/// Band-pass filter (BPF), returned as price minus band-pass.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     lower (int): High-pass cutoff period (>= 1).
///     upper (int): Low-pass cutoff period (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example lower 0).
    PyBpf, "BPF", BPF;
    (lower: usize = 10, upper: usize = 20) => BPF::new_checked(lower, upper);
    single;
}

stream_class! {
/// Butterworth 2nd order filter (BUTTER), biquad form.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Cutoff period (>= 2).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 1).
    PyButter, "BUTTER", BUTTER;
    (length: usize = 20) => BUTTER::new_checked(length);
    single;
}

stream_class! {
/// Ehlers 3-pole Butterworth filter (BUTTER3).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Cutoff period (>= 2).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 1).
    PyButter3, "BUTTER3", BUTTER3;
    (length: usize = 20) => BUTTER3::new_checked(length);
    single;
}

stream_class! {
/// Christiano-Fitzgerald band-pass filter (CFITZ), one-sided form.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     p_low (int): Shortest cycle passed (>= 2).
///     p_high (int): Longest cycle passed (> p_low).
///     max_lookback (int): Maximum history used (10 to 5000).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example max_lookback 5).
    PyCfitz, "CFITZ", CFITZ;
    (p_low: usize = 6, p_high: usize = 32, max_lookback: usize = 500) => CFITZ::new_checked(p_low, p_high, max_lookback);
    single;
}

stream_class! {
/// Chebyshev type I filter (CHEBY1).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Cutoff period (>= 2).
///     ripple (float): Passband ripple in dB (>= 0.01).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example ripple 0).
    PyCheby1, "CHEBY1", CHEBY1;
    (length: usize = 20, ripple: f64 = 1.0) => CHEBY1::new_checked(length, ripple);
    single;
}

stream_class! {
/// Chebyshev type II filter (CHEBY2).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Cutoff period (>= 2).
///     attenuation (float): Stopband attenuation in dB (>= 0.1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example attenuation 0).
    PyCheby2, "CHEBY2", CHEBY2;
    (length: usize = 10, attenuation: f64 = 5.0) => CHEBY2::new_checked(length, attenuation);
    single;
}

stream_class! {
/// Ehlers Distance Coefficient Filter (EDCF).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length (2 to 50).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 51).
    PyEdcf, "EDCF", EDCF;
    (length: usize = 15) => EDCF::new_checked(length);
    single;
}

stream_class! {
/// Elliptic 2nd order filter (ELLIPTIC), 1 dB ripple and 40 dB attenuation.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Cutoff period (>= 2).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 1).
    PyElliptic, "ELLIPTIC", ELLIPTIC;
    (length: usize = 20) => ELLIPTIC::new_checked(length);
    single;
}

stream_class! {
/// Gaussian kernel filter (GAUSS), causal and lagged.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     sigma (float): Kernel standard deviation in bars (0.1 to 10).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example sigma 0).
    PyGauss, "GAUSS", GAUSS;
    (sigma: f64 = 1.0) => GAUSS::new_checked(sigma);
    single;
}

stream_class! {
/// One-sided Hodrick-Prescott filter (HP).
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, cycle)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     lambda_ (float): Smoothing parameter (>= 0.1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example lambda_ 0).
    PyHp, "HP", HP;
    (lambda_: f64 = 677.0) => HP::new_checked(lambda_);
    multi [value, cycle] get [cycle];
}

stream_class! {
/// 2-pole high-pass filter (HPF), returned as price minus high-pass.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Cutoff period (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 0).
    PyHpf, "HPF", HPF;
    (length: usize = 40) => HPF::new_checked(length);
    single;
}

stream_class! {
/// 2-pole super smoother filter on the raw price (SSF2).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Cutoff period (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 0).
    PySsf2, "SSF2", SSF2;
    (length: usize = 20) => SSF2::new_checked(length);
    single;
}

stream_class! {
/// 3-pole super smoother filter on the raw price (SSF3).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Cutoff period (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example length 0).
    PySsf3, "SSF3", SSF3;
    (length: usize = 20) => SSF3::new_checked(length);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAgc>()?;
    m.add_class::<PyAlaguerre>()?;
    m.add_class::<PyBaxterking>()?;
    m.add_class::<PyBessel>()?;
    m.add_class::<PyBilateral>()?;
    m.add_class::<PyBpf>()?;
    m.add_class::<PyButter>()?;
    m.add_class::<PyButter3>()?;
    m.add_class::<PyCfitz>()?;
    m.add_class::<PyCheby1>()?;
    m.add_class::<PyCheby2>()?;
    m.add_class::<PyEdcf>()?;
    m.add_class::<PyElliptic>()?;
    m.add_class::<PyGauss>()?;
    m.add_class::<PyHp>()?;
    m.add_class::<PyHpf>()?;
    m.add_class::<PySsf2>()?;
    m.add_class::<PySsf3>()?;
    Ok(())
}
