//! Streaming classes: oscillators1.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::oscillators::extra::*;

use super::bad_choice;

// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(BBI::DEFAULT_P1 == 3);
    assert!(BBI::DEFAULT_P2 == 6);
    assert!(BBI::DEFAULT_P3 == 12);
    assert!(BBI::DEFAULT_P4 == 24);
    assert!(CFO::DEFAULT_PERIOD == 14);
    assert!(CRSI_COMP::DEFAULT_RSI_PERIOD == 3);
    assert!(CRSI_COMP::DEFAULT_STREAK_PERIOD == 2);
    assert!(CRSI_COMP::DEFAULT_RANK_PERIOD == 100);
    assert!(CTI::DEFAULT_PERIOD == 20);
    assert!(DECO::DEFAULT_SHORT_PERIOD == 30);
    assert!(DECO::DEFAULT_LONG_PERIOD == 60);
    assert!(DOSC::DEFAULT_RSI_PERIOD == 14);
    assert!(DOSC::DEFAULT_EMA1_PERIOD == 5);
    assert!(DOSC::DEFAULT_EMA2_PERIOD == 3);
    assert!(DOSC::DEFAULT_SIG_PERIOD == 9);
    assert!(DYMOI::DEFAULT_BASE_PERIOD == 14);
    assert!(DYMOI::DEFAULT_SHORT_PERIOD == 5);
    assert!(DYMOI::DEFAULT_LONG_PERIOD == 10);
    assert!(DYMOI::DEFAULT_MIN_PERIOD == 3);
    assert!(DYMOI::DEFAULT_MAX_PERIOD == 30);
    assert!(ER::DEFAULT_PERIOD == 10);
    assert!(FISHER_EMA::DEFAULT_PERIOD == 10);
    assert!(INERTIA::DEFAULT_LENGTH == 20);
    assert!(KRI::DEFAULT_PERIOD == 14);
    assert!(LRSI::DEFAULT_GAMMA == 0.5);
    assert!(matches!(STC_COMP::DEFAULT_SMOOTHING, StcSmoothing::Sigmoid));
    assert!(STC_COMP::DEFAULT_CYCLE_LENGTH == 12);
    assert!(STC_COMP::DEFAULT_FAST_LENGTH == 26);
    assert!(STC_COMP::DEFAULT_SLOW_LENGTH == 50);
};

stream_class! {
/// Bulls Bears Index (BBI): the average of four simple moving averages of the price.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     p1 (int): Ultra-short length (1..=5000).
///     p2 (int): Short length (1..=5000).
///     p3 (int): Medium length (1..=5000).
///     p4 (int): Long length (1..=5000).
///
/// Raises:
///     ValueError: If a length is out of range.
    PyBbi, "BBI", BBI;
    (p1: usize = 3, p2: usize = 6, p3: usize = 12, p4: usize = 24) => BBI::new_checked(p1, p2, p3, p4);
    single;
}

stream_class! {
/// Chande Forecast Oscillator (CFO): percentage distance of the price from its linear regression forecast for the current bar.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Regression length (2..=5000).
///
/// Raises:
///     ValueError: If period is out of range.
    PyCfo, "CFO", CFO;
    (period: usize = 14) => CFO::new_checked(period);
    single;
}

stream_class! {
/// Connors RSI with bias-corrected RSIs and a previous-values percent rank (CRSI_COMP).
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     rsi_period (int): Price RSI period (1..=500).
///     streak_period (int): Streak RSI period (1..=500).
///     rank_period (int): Percent-rank lookback (1..=1000).
///
/// Raises:
///     ValueError: If a period is out of range.
    PyCrsiComp, "CRSI_COMP", CRSI_COMP;
    (rsi_period: usize = 3, streak_period: usize = 2, rank_period: usize = 100) => CRSI_COMP::new_checked(rsi_period, streak_period, rank_period);
    single;
}

stream_class! {
/// Correlation Trend Indicator (CTI): correlation of the price with a straight time index.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window (>= 2).
///
/// Raises:
///     ValueError: If period is below 2.
    PyCti, "CTI", CTI;
    (period: usize = 20) => CTI::new_checked(period);
    single;
}

stream_class! {
/// Ehlers Decycler Oscillator (DECO): difference of two two-pole high-pass filters.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     short_period (int): Short cutoff period (>= 1, below long_period).
///     long_period (int): Long cutoff period (>= 2).
///
/// Raises:
///     ValueError: If a period is out of range or short_period >= long_period.
    PyDeco, "DECO", DECO;
    (short_period: usize = 30, long_period: usize = 60) => DECO::new_checked(short_period, long_period);
    single;
}

stream_class! {
/// Derivative Oscillator (DOSC): double-smoothed RSI minus its simple moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     rsi_period (int): RSI period (>= 1).
///     ema1_period (int): First EMA period (>= 1).
///     ema2_period (int): Second EMA period (>= 1).
///     sig_period (int): Signal SMA period (>= 1).
///
/// Raises:
///     ValueError: If a period is 0.
    PyDosc, "DOSC", DOSC;
    (rsi_period: usize = 14, ema1_period: usize = 5, ema2_period: usize = 3, sig_period: usize = 9) => DOSC::new_checked(rsi_period, ema1_period, ema2_period, sig_period);
    single;
}

stream_class! {
/// Dynamic Momentum Index (DYMOI): an RSI whose period adapts to the ratio of a short to a long standard deviation.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     base_period (int): Base RSI period (>= 2).
///     short_period (int): Short deviation window (>= 2).
///     long_period (int): Long deviation window (> short_period).
///     min_period (int): Smallest RSI period (>= 2).
///     max_period (int): Largest RSI period (>= min_period).
///
/// Raises:
///     ValueError: If a period is out of range.
    PyDymoi, "DYMOI", DYMOI;
    (base_period: usize = 14, short_period: usize = 5, long_period: usize = 10, min_period: usize = 3, max_period: usize = 30) => DYMOI::new_checked(base_period, short_period, long_period, min_period, max_period);
    single;
}

stream_class! {
/// Kaufman Efficiency Ratio (ER): net move over the period divided by the sum of all bar-to-bar moves, 0..1.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window (1..=500).
///     undefined_value (float): Value where the ratio is undefined (flat path, under two prices, or a window not yet full without partial_window). Default 0.
///     partial_window (bool): Use the prices seen so far until the window is full. With undefined_value=1.0 and partial_window=True the path is summed afresh each bar and nothing is clamped. Default False.
///
/// Raises:
///     ValueError: If period is out of range.
    PyEr, "ER", ER;
    (period: usize = 10, undefined_value: f64 = 0.0, partial_window: bool = false) => ER::with_options(period, ErOptions { undefined_value, partial_window });
    single;
}

stream_class! {
/// Fisher Transform with an exponential signal line (FISHER_EMA). The usual input is the bar midpoint (high + low) / 2.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(value, signal)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     period (int): Range window (1..=500).
///
/// Raises:
///     ValueError: If period is out of range.
    PyFisherEma, "FISHER_EMA", FISHER_EMA;
    (period: usize = 10) => FISHER_EMA::new_checked(period);
    multi [value, signal] get [signal];
}

stream_class! {
/// Inertia oscillator: price minus its least-squares regression value for the current bar.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Regression length (>= 1).
///
/// Raises:
///     ValueError: If length is 0.
    PyInertia, "INERTIA", INERTIA;
    (length: usize = 20) => INERTIA::new_checked(length);
    single;
}

stream_class! {
/// Kairi Relative Index (KRI): percentage distance of the price from its simple moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Average length (1..=5000).
///
/// Raises:
///     ValueError: If period is out of range.
    PyKri, "KRI", KRI;
    (period: usize = 14) => KRI::new_checked(period);
    single;
}

stream_class! {
/// Laguerre RSI (LRSI): an RSI over four cascaded Laguerre stages, 0..1.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     gamma (float): Damping factor in [0, 1]; higher is smoother.
///
/// Raises:
///     ValueError: If gamma is NaN or outside [0, 1].
    PyLrsi, "LRSI", LRSI;
    (gamma: f64 = 0.5) => LRSI::new_checked(gamma);
    single;
}

stream_class! {
/// Schaff Trend Cycle with bias-corrected averages (STC_COMP): a double stochastic of the MACD line followed by a final step.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     cycle_length (int): Stochastic window (>= 2).
///     fast_length (int): Fast average length (>= 2).
///     slow_length (int): Slow average length (>= 2).
///     smoothing (str): Final step: "none", "ema", "sigmoid" or "digital".
///
/// Raises:
///     ValueError: If a length is below 2 or smoothing is unknown.
    PyStcComp, "STC_COMP", STC_COMP;
    (cycle_length: usize = 12, fast_length: usize = 26, slow_length: usize = 50, smoothing: &str = "sigmoid") => STC_COMP::new_checked(cycle_length, fast_length, slow_length, match smoothing {
            "none" => StcSmoothing::None,
            "ema" => StcSmoothing::Ema,
            "sigmoid" => StcSmoothing::Sigmoid,
            "digital" => StcSmoothing::Digital,
            _ => return Err(bad_choice("smoothing", smoothing, "none, ema, sigmoid, digital")),
        });
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBbi>()?;
    m.add_class::<PyCfo>()?;
    m.add_class::<PyCrsiComp>()?;
    m.add_class::<PyCti>()?;
    m.add_class::<PyDeco>()?;
    m.add_class::<PyDosc>()?;
    m.add_class::<PyDymoi>()?;
    m.add_class::<PyEr>()?;
    m.add_class::<PyFisherEma>()?;
    m.add_class::<PyInertia>()?;
    m.add_class::<PyKri>()?;
    m.add_class::<PyLrsi>()?;
    m.add_class::<PyStcComp>()?;
    Ok(())
}
