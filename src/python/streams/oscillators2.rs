//! Streaming classes: oscillators2.

use pyo3::prelude::*;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::oscillators::extra::*;


// The literal defaults in the signatures below must match the Rust constants.
const _: () = {
    assert!(BIAS::DEFAULT_LENGTH == 20);
    assert!(MSTOCH::DEFAULT_STOCH_LENGTH == 20);
    assert!(MSTOCH::DEFAULT_HP_LENGTH == 48);
    assert!(MSTOCH::DEFAULT_SS_LENGTH == 10);
    assert!(PMO::DEFAULT_ROC_LENGTH == 35);
    assert!(PMO::DEFAULT_SMOOTH1 == 20);
    assert!(PMO::DEFAULT_SMOOTH2 == 10);
    assert!(PMO::DEFAULT_SIGNAL_LENGTH == 10);
    assert!(PPO_COMP::DEFAULT_FAST_LENGTH == 12);
    assert!(PPO_COMP::DEFAULT_SLOW_LENGTH == 26);
    assert!(PPO_COMP::DEFAULT_SIGNAL_LENGTH == 9);
    assert!(PSL::DEFAULT_PERIOD == 12);
    assert!(QQE::DEFAULT_RSI_PERIOD == 14);
    assert!(QQE::DEFAULT_SMOOTH_FACTOR == 5);
    assert!(QQE::DEFAULT_QQE_FACTOR == 4.236);
    assert!(REFLEX::DEFAULT_PERIOD == 20);
    assert!(REVERSEEMA::DEFAULT_PERIOD == 20);
    assert!(RSX::DEFAULT_LENGTH == 14);
    assert!(SAM::DEFAULT_ALPHA == 0.07);
    assert!(SAM::DEFAULT_CUTOFF == 8);
    assert!(TRENDFLEX::DEFAULT_PERIOD == 20);
    assert!(TSI_COMP::DEFAULT_LONG_LENGTH == 25);
    assert!(TSI_COMP::DEFAULT_SHORT_LENGTH == 13);
    assert!(TSI_COMP::DEFAULT_SIGNAL_LENGTH == 13);
    assert!(VEL::DEFAULT_LENGTH == 10);
};

stream_class! {
/// Bias (BIAS): distance of the price from its simple moving average, as a fraction of it.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Window (>= 1).
///
/// Raises:
///     ValueError: If length is 0.
    PyBias, "BIAS", BIAS;
    (length: usize = 20) => BIAS::new_checked(length);
    single;
}

stream_class! {
/// Ehlers MESA Stochastic (MSTOCH): a stochastic of the highpass- and super-smoother-filtered price, smoothed again and clamped to 0..1.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     stoch_length (int): Stochastic window (2..=500).
///     hp_length (int): Highpass cutoff period (>= 1).
///     ss_length (int): Super smoother cutoff period (>= 1).
///
/// Raises:
///     ValueError: If a length is out of range.
    PyMstoch, "MSTOCH", MSTOCH;
    (stoch_length: usize = 20, hp_length: usize = 48, ss_length: usize = 10) => MSTOCH::new_checked(stoch_length, hp_length, ss_length);
    single;
}

stream_class! {
/// Price Momentum Oscillator (PMO): a doubly smoothed rate of change and its signal line.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(pmo, signal)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     roc_length (int): Rate-of-change lookback (>= 1).
///     smooth1 (int): First smoothing length (>= 1).
///     smooth2 (int): Second smoothing length (>= 1).
///     signal_length (int): Signal length (>= 1).
///
/// Raises:
///     ValueError: If a length is 0.
    PyPmo, "PMO", PMO;
    (roc_length: usize = 35, smooth1: usize = 20, smooth2: usize = 10, signal_length: usize = 10) => PMO::new_checked(roc_length, smooth1, smooth2, signal_length);
    multi [pmo, signal] get [pmo, signal];
}

stream_class! {
/// Percentage Price Oscillator with bias-corrected EMAs (PPO_COMP), smoothing constant 2 / length.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(ppo, signal, histogram)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     fast_length (int): Fast EMA length (>= 1).
///     slow_length (int): Slow EMA length (>= 1).
///     signal_length (int): Signal EMA length (>= 1).
///
/// Raises:
///     ValueError: If a length is 0.
    PyPpoComp, "PPO_COMP", PPO_COMP;
    (fast_length: usize = 12, slow_length: usize = 26, signal_length: usize = 9) => PPO_COMP::new_checked(fast_length, slow_length, signal_length);
    multi [ppo, signal, histogram] get [ppo, signal, histogram];
}

stream_class! {
/// Psychological Line (PSL): percentage of the last `period` bars that closed above the previous bar.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Window (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyPsl, "PSL", PSL;
    (period: usize = 12) => PSL::new_checked(period);
    single;
}

stream_class! {
/// Quantitative Qualitative Estimation (QQE): a smoothed RSI and a trailing line set by its smoothed volatility.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(qqe, trail)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     rsi_period (int): RSI period (>= 1).
///     smooth_factor (int): EMA length of the RSI (>= 1).
///     qqe_factor (float): Band width multiplier (>= 0.001).
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PyQqe, "QQE", QQE;
    (rsi_period: usize = 14, smooth_factor: usize = 5, qqe_factor: f64 = 4.236) => QQE::new_checked(rsi_period, smooth_factor, qqe_factor);
    multi [qqe, trail] get [qqe, trail];
}

stream_class! {
/// Ehlers Reflex indicator (REFLEX): mean distance of the filtered price from a line through its history, normalised by its root mean square.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Period (>= 2).
///
/// Raises:
///     ValueError: If period is below 2.
    PyReflex, "REFLEX", REFLEX;
    (period: usize = 20) => REFLEX::new_checked(period);
    single;
}

stream_class! {
/// Ehlers Reverse EMA (REVERSEEMA): an EMA minus eight cascaded reverse stages of it, a zero-centred oscillator.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): EMA period (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyReverseema, "REVERSEEMA", REVERSEEMA;
    (period: usize = 20) => REVERSEEMA::new_checked(period);
    single;
}

stream_class! {
/// Relative Strength Xtra (RSX): an RSI whose up and down moves are smoothed by Jurik moving averages.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Smoothing period (>= 1).
///
/// Raises:
///     ValueError: If length is 0.
    PyRsx, "RSX", RSX;
    (length: usize = 14) => RSX::new_checked(length);
    single;
}

stream_class! {
/// Smoothed Adaptive Momentum (SAM): momentum over the measured dominant cycle, filtered by a super smoother.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     alpha (float): Smoothing weight of the cycle measurement (0.01..=1).
///     cutoff (int): Super smoother cutoff period (>= 2).
///
/// Raises:
///     ValueError: If a parameter is out of range.
    PySam, "SAM", SAM;
    (alpha: f64 = 0.07, cutoff: usize = 8) => SAM::new_checked(alpha, cutoff);
    single;
}

stream_class! {
/// Ehlers Trendflex indicator (TRENDFLEX): mean distance of the filtered price from its recent history, normalised by its root mean square.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     period (int): Period (>= 1).
///
/// Raises:
///     ValueError: If period is 0.
    PyTrendflex, "TRENDFLEX", TRENDFLEX;
    (period: usize = 20) => TRENDFLEX::new_checked(period);
    single;
}

stream_class! {
/// True Strength Index with bias-corrected EMAs (TSI_COMP), smoothing constant 2 / length.
///
/// Streaming: `update(x)` takes one value and returns the tuple `(tsi, signal)`;
/// each output is also a read-only attribute. Outputs are NaN until the warm-up is over.
///
/// Args:
///     long_length (int): First smoothing length (>= 1).
///     short_length (int): Second smoothing length (>= 1).
///     signal_length (int): Signal EMA length (>= 1).
///
/// Raises:
///     ValueError: If a length is 0.
    PyTsiComp, "TSI_COMP", TSI_COMP;
    (long_length: usize = 25, short_length: usize = 13, signal_length: usize = 13) => TSI_COMP::new_checked(long_length, short_length, signal_length);
    multi [tsi, signal] get [tsi, signal];
}

stream_class! {
/// Jurik Velocity (VEL): the price change over `length` bars smoothed by a Jurik moving average.
///
/// Streaming: `update(x)` takes one value and returns the current value; it is NaN until the
/// warm-up is over. A value that is not finite is skipped.
///
/// Args:
///     length (int): Lookback and smoothing period (>= 1).
///
/// Raises:
///     ValueError: If length is 0.
    PyVel, "VEL", VEL;
    (length: usize = 10) => VEL::new_checked(length);
    single;
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBias>()?;
    m.add_class::<PyMstoch>()?;
    m.add_class::<PyPmo>()?;
    m.add_class::<PyPpoComp>()?;
    m.add_class::<PyPsl>()?;
    m.add_class::<PyQqe>()?;
    m.add_class::<PyReflex>()?;
    m.add_class::<PyReverseema>()?;
    m.add_class::<PyRsx>()?;
    m.add_class::<PySam>()?;
    m.add_class::<PyTrendflex>()?;
    m.add_class::<PyTsiComp>()?;
    m.add_class::<PyVel>()?;
    Ok(())
}
