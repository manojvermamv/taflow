//! Streaming classes: cycles.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::cycles::extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(CCOR::DEFAULT_PERIOD == 20);
    assert!(CCOR::DEFAULT_THRESHOLD == 9.0);
    assert!(CCYC::DEFAULT_ALPHA == 0.07);
    assert!(CG_CENTERED::DEFAULT_LENGTH == 10);
    assert!(DSP::DEFAULT_PERIOD == 40);
    assert!(EACP::DEFAULT_MIN_PERIOD == 8);
    assert!(EACP::DEFAULT_MAX_PERIOD == 48);
    assert!(EACP::DEFAULT_AVG_LENGTH == 3);
    assert!(EACP::DEFAULT_ENHANCE);
    assert!(EBSW_NORM::DEFAULT_HP_LENGTH == 40);
    assert!(EBSW_NORM::DEFAULT_SSF_LENGTH == 10);
    assert!(HOMOD::DEFAULT_MIN_PERIOD == 6.0);
    assert!(HOMOD::DEFAULT_MAX_PERIOD == 50.0);
    assert!(PHASOR::DEFAULT_PERIOD == 28);
    assert!(SINE::DEFAULT_HP_LENGTH == 40);
    assert!(SINE::DEFAULT_SSF_LENGTH == 10);
    assert!(SSFDSP::DEFAULT_PERIOD == 40);
};

stream_class! {
/// Ehlers Correlation Cycle (CCOR): correlations of the window with a cosine and a negative sine of one cycle, the phasor angle and the market state.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(real, imag, angle, state)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): Cycle length in bars (>= 2).
///     threshold (float): Angle change in degrees below which the market reads as trending (>= 0.1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 1).
    PyCcor, "CCOR", CCOR;
    (period: usize = 20, threshold: f64 = 9.0) => CCOR::new_checked(period, threshold);
    multi [real, imag, angle, state] get [real, imag, angle, state];
}

stream_class! {
/// Ehlers Cyber Cycle (CCYC): two-pole high-pass of a four-tap smoothed price.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(cycle, trigger)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     alpha (float): Damping, 0.01 to 0.99.
///
/// Raises:
///     ValueError: If alpha is out of range.
    PyCcyc, "CCYC", CCYC;
    (alpha: f64 = 0.07) => CCYC::new_checked(alpha);
    multi [cycle, trigger] get [cycle, trigger];
}

stream_class! {
/// Centre of Gravity, zero-centred form (CG_CENTERED).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window length (>= 1).
///
/// Raises:
///     ValueError: If length is 0.
    PyCgCentered, "CG_CENTERED", CG_CENTERED;
    (length: usize = 10) => CG_CENTERED::new_checked(length);
    single;
}

stream_class! {
/// Detrended Synthetic Price (DSP): quarter-cycle EMA minus half-cycle EMA.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Dominant cycle period, 4 to 200.
///
/// Raises:
///     ValueError: If period is out of range.
    PyDsp, "DSP", DSP;
    (period: usize = 40) => DSP::new_checked(period);
    single;
}

stream_class! {
/// Ehlers Autocorrelation Periodogram (EACP): dominant cycle from the autocorrelation spectrum.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(dominant_cycle, normalized_power)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     min_period (int): Shortest period, 3 to 500.
///     max_period (int): Longest period, 4 to 500 and above min_period.
///     avg_length (int): Correlation window, 0 to 500 (0 uses the lag).
///     enhance (bool): Cube the normalised power.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example max_period <= min_period).
    PyEacp, "EACP", EACP;
    (min_period: usize = 8, max_period: usize = 48, avg_length: usize = 3, enhance: bool = true) => EACP::new_checked(min_period, max_period, avg_length, enhance);
    multi [dominant_cycle, normalized_power] get [dominant_cycle, normalized_power];
}

stream_class! {
/// Ehlers Even Better Sinewave, normalised form (EBSW_NORM), -1 to 1.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     hp_length (int): High-pass length (>= 1).
///     ssf_length (int): Super smoother length (>= 1).
///
/// Raises:
///     ValueError: If a length is 0.
    PyEbswNorm, "EBSW_NORM", EBSW_NORM;
    (hp_length: usize = 40, ssf_length: usize = 10) => EBSW_NORM::new_checked(hp_length, ssf_length);
    single;
}

stream_class! {
/// Homodyne Discriminator dominant cycle (HOMOD), in bars.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     min_period (float): Shortest reported cycle (>= 1).
///     max_period (float): Longest reported cycle (>= min_period + 0.5).
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyHomod, "HOMOD", HOMOD;
    (min_period: f64 = 6.0, max_period: f64 = 50.0) => HOMOD::new_checked(min_period, max_period);
    single;
}

stream_class! {
/// Hilbert Transform Dominant Cycle Period (HT_DCPERIOD), in bars (6 to 50, smoothed).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args: none.
///
/// Raises:
///     ValueError: Never for valid arrays (no parameters).
    PyHtDcperiod, "HT_DCPERIOD", HT_DCPERIOD;
    () => HT_DCPERIOD::new_checked();
    single;
}

stream_class! {
/// Hilbert Transform Dominant Cycle Phase (HT_DCPHASE), in radians.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args: none.
///
/// Raises:
///     ValueError: Never for valid arrays (no parameters).
    PyHtDcphase, "HT_DCPHASE", HT_DCPHASE;
    () => HT_DCPHASE::new_checked();
    single;
}

stream_class! {
/// Hilbert Transform Phasor components (HT_PHASOR).
///
/// Streaming: `update(x)` takes one value and returns the tuple `(inphase, quadrature)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args: none.
///
/// Raises:
///     ValueError: Never for valid arrays (no parameters).
    PyHtPhasor, "HT_PHASOR", HT_PHASOR;
    () => HT_PHASOR::new_checked();
    multi [inphase, quadrature] get [inphase, quadrature];
}

stream_class! {
/// Hilbert Transform Sine Wave (HT_SINE).
///
/// Streaming: `update(x)` takes one value and returns the tuple `(sine, lead_sine)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args: none.
///
/// Raises:
///     ValueError: Never for valid arrays (no parameters).
    PyHtSine, "HT_SINE", HT_SINE;
    () => HT_SINE::new_checked();
    multi [sine, lead_sine] get [sine, lead_sine];
}

stream_class! {
/// Ehlers Phasor Analysis (PHASOR): phasor angle, derived period and trend state.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(angle, derived_period, trend_state)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): Cycle length in bars (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyPhasor, "PHASOR", PHASOR;
    (period: usize = 28) => PHASOR::new_checked(period);
    multi [angle, derived_period, trend_state] get [angle, derived_period, trend_state];
}

stream_class! {
/// Ehlers Sine Wave (SINE): normalised in-phase component, -1 to 1.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     hp_length (int): High-pass (detrending) length (>= 1).
///     ssf_length (int): Super smoother length (>= 1).
///
/// Raises:
///     ValueError: If a length is 0.
    PySine, "SINE", SINE;
    (hp_length: usize = 40, ssf_length: usize = 10) => SINE::new_checked(hp_length, ssf_length);
    single;
}

stream_class! {
/// Super-smoother Detrended Synthetic Price (SSFDSP).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Dominant cycle period, 4 to 200.
///
/// Raises:
///     ValueError: If period is out of range.
    PySsfdsp, "SSFDSP", SSFDSP;
    (period: usize = 40) => SSFDSP::new_checked(period);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCcor>()?;
    m.add_class::<PyCcyc>()?;
    m.add_class::<PyCgCentered>()?;
    m.add_class::<PyDsp>()?;
    m.add_class::<PyEacp>()?;
    m.add_class::<PyEbswNorm>()?;
    m.add_class::<PyHomod>()?;
    m.add_class::<PyHtDcperiod>()?;
    m.add_class::<PyHtDcphase>()?;
    m.add_class::<PyHtPhasor>()?;
    m.add_class::<PyHtSine>()?;
    m.add_class::<PyPhasor>()?;
    m.add_class::<PySine>()?;
    m.add_class::<PySsfdsp>()?;
    Ok(())
}
