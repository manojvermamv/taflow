#![allow(clippy::useless_conversion, clippy::type_complexity, clippy::too_many_arguments)] // pyo3 macro false positive; Python signatures are fixed by the API
#[cfg(feature = "python")]
pub mod ta_batch;
#[cfg(feature = "python")]
pub mod extra;
#[cfg(feature = "python")]
pub mod robust;
#[cfg(feature = "python")]
pub mod streams;
#[cfg(feature = "python")]
pub mod catalog;

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1};

// Python signatures repeat the Rust defaults as literals so help() and inspect show real
// numbers (PyO3 shows a constant path as `...`). These compile-time checks keep both in sync.
#[cfg(feature = "python")]
const _: () = {
    assert!(KaufmanAdaptiveMovingAverage::DEFAULT_PERIOD == 10);
    assert!(KaufmanAdaptiveMovingAverage::DEFAULT_FAST == 2);
    assert!(KaufmanAdaptiveMovingAverage::DEFAULT_SLOW == 30);
    assert!(MovingAverageConvergenceDivergence::DEFAULT_FAST == 12);
    assert!(MovingAverageConvergenceDivergence::DEFAULT_SLOW == 26);
    assert!(MovingAverageConvergenceDivergence::DEFAULT_SIGNAL == 9);
    assert!(BollingerBands::DEFAULT_PERIOD == 20);
    assert!(BollingerBands::DEFAULT_K == 2.0);
    assert!(Supertrend::DEFAULT_PERIOD == 10);
    assert!(Supertrend::DEFAULT_MULTIPLIER == 3.0);
    assert!(StochasticOscillator::DEFAULT_K_PERIOD == 14);
    assert!(StochasticOscillator::DEFAULT_D_PERIOD == 3);
    assert!(crate::average::McGinleyDynamic::DEFAULT_PERIOD == 14);
    assert!(crate::average::McGinleyDynamic::DEFAULT_K == 0.6);
    assert!(crate::oscillators::CRSI::DEFAULT_RSI_PERIOD == 3);
    assert!(crate::oscillators::CRSI::DEFAULT_STREAK_PERIOD == 2);
    assert!(crate::oscillators::CRSI::DEFAULT_RANK_PERIOD == 100);
    assert!(crate::ict::IctDisplacementCandles::DEFAULT_ATR_PERIOD == 14);
    assert!(crate::ict::IctDisplacementCandles::DEFAULT_MULTIPLIER == 1.5);
    assert!(RelativeStrengthIndex::DEFAULT_PERIOD == 14);
    assert!(AverageTrueRange::DEFAULT_PERIOD == 14);
    assert!(AverageDirectionalIndex::DEFAULT_PERIOD == 14);
    assert!(crate::volatility::ChoppinessIndex::DEFAULT_PERIOD == 14);
    assert!(crate::momentum::WilliamsR::DEFAULT_PERIOD == 14);
    assert!(crate::momentum::CommodityChannelIndex::DEFAULT_PERIOD == 20);
    assert!(crate::volume::MoneyFlowIndex::DEFAULT_PERIOD == 14);
    assert!(crate::volume::ChaikinMoneyFlow::DEFAULT_PERIOD == 20);
    assert!(crate::volatility::KeltnerChannel::DEFAULT_PERIOD == 20);
    assert!(crate::volatility::KeltnerChannel::DEFAULT_MULTIPLIER == 2.0);
    assert!(crate::volatility::DonchianChannel::DEFAULT_PERIOD == 20);
    assert!(crate::oscillators::advanced::RelativeVigorIndex::DEFAULT_PERIOD == 10);
    assert!(crate::oscillators::advanced::KnowSureThing::DEFAULT_ROC_LENGTHS[0] == 10);
    assert!(crate::oscillators::advanced::KnowSureThing::DEFAULT_ROC_LENGTHS[1] == 15);
    assert!(crate::oscillators::advanced::KnowSureThing::DEFAULT_ROC_LENGTHS[2] == 20);
    assert!(crate::oscillators::advanced::KnowSureThing::DEFAULT_ROC_LENGTHS[3] == 30);
    assert!(crate::oscillators::advanced::KnowSureThing::DEFAULT_SMA_LENGTHS[0] == 10);
    assert!(crate::oscillators::advanced::KnowSureThing::DEFAULT_SMA_LENGTHS[1] == 10);
    assert!(crate::oscillators::advanced::KnowSureThing::DEFAULT_SMA_LENGTHS[2] == 10);
    assert!(crate::oscillators::advanced::KnowSureThing::DEFAULT_SMA_LENGTHS[3] == 15);
    assert!(crate::oscillators::advanced::KnowSureThing::DEFAULT_SIGNAL_LENGTH == 9);
    assert!(crate::oscillators::SchaffTrendCycle::DEFAULT_FAST == 23);
    assert!(crate::oscillators::SchaffTrendCycle::DEFAULT_SLOW == 50);
    assert!(crate::oscillators::SchaffTrendCycle::DEFAULT_CYCLE == 10);
    assert!(crate::oscillators::SchaffTrendCycle::DEFAULT_D1 == 3);
    assert!(crate::oscillators::SchaffTrendCycle::DEFAULT_D2 == 3);
    assert!(crate::oscillators::FastStochastic::DEFAULT_K_PERIOD == 5);
    assert!(crate::oscillators::FastStochastic::DEFAULT_D_PERIOD == 3);
    assert!(crate::oscillators::StochasticRsi::DEFAULT_RSI_PERIOD == 14);
    assert!(crate::oscillators::StochasticRsi::DEFAULT_STOCH_PERIOD == 14);
    assert!(crate::oscillators::StochasticRsi::DEFAULT_K_PERIOD == 3);
    assert!(crate::oscillators::StochasticRsi::DEFAULT_D_PERIOD == 3);
    assert!(crate::oscillators::Trix::DEFAULT_LENGTH == 18);
    assert!(crate::oscillators::TrueStrengthIndex::DEFAULT_LONG == 25);
    assert!(crate::oscillators::TrueStrengthIndex::DEFAULT_SHORT == 13);
    assert!(crate::oscillators::TrueStrengthIndex::DEFAULT_SIGNAL == 13);
    assert!(crate::oscillators::UltimateOscillator::DEFAULT_PERIODS[0] == 7);
    assert!(crate::oscillators::UltimateOscillator::DEFAULT_PERIODS[1] == 14);
    assert!(crate::oscillators::UltimateOscillator::DEFAULT_PERIODS[2] == 28);
    assert!(crate::oscillators::VortexIndicator::DEFAULT_PERIOD == 14);
    assert!(crate::oscillators::RelativeVolatilityIndex::DEFAULT_STDEV_PERIOD == 10);
    assert!(crate::oscillators::RelativeVolatilityIndex::DEFAULT_RSI_PERIOD == 14);
    assert!(crate::trend::DirectionalMovement::DEFAULT_PERIOD == 14);
    assert!(crate::trend::AverageDirectionalMovementRating::DEFAULT_PERIOD == 14);
    assert!(crate::volatility::MedianBands::DEFAULT_MEDIAN_LENGTH == 20);
    assert!(crate::volatility::MedianBands::DEFAULT_ATR_LENGTH == 14);
    assert!(crate::volatility::MedianBands::DEFAULT_ATR_MULT == 2.0);
    assert!(crate::volatility::RandomWalkIndex::DEFAULT_PERIOD == 14);
    assert!(crate::volume::KlingerVolumeOscillator::DEFAULT_TRIGGER == 13);
    assert!(crate::volume::KlingerVolumeOscillator::DEFAULT_FAST == 34);
    assert!(crate::volume::KlingerVolumeOscillator::DEFAULT_SLOW == 55);
    assert!(crate::volume::NVI_BASE == 1000.0);
    assert!(crate::volume::NegativeVolumeIndex::DEFAULT_SIGNAL_LENGTH == 255);
    assert!(crate::volume::PositiveVolumeIndex::DEFAULT_SIGNAL_LENGTH == 255);
    assert!(crate::volume::SmoothedOnBalanceVolume::DEFAULT_LENGTH == 20);
    assert!(crate::statistics::RollingVariance::DEFAULT_PERIOD == 20);
};

/// Input type for every vectorized function. Accepts any NumPy array-like (lists, int or
/// float32 arrays, strided / sliced / Fortran-order views) and converts it to float64.
pub type ArrayIn<'py> = numpy::PyArrayLike1<'py, f64, numpy::AllowTypeChange>;

/// Raises `ValueError` unless every input array has the same length.
pub(crate) fn check_same_len(lens: &[usize]) -> PyResult<()> {
    match lens.iter().find(|&&n| n != lens[0]) {
        Some(&actual) => Err(crate::core::types::IndicatorError::MismatchedLength {
            expected: lens[0],
            actual,
        }
        .into()),
        None => Ok(()),
    }
}

/// Inputs at least this long are computed with the GIL released, so other Python threads keep
/// running meanwhile. Shorter inputs are computed with the GIL held (a release would cost more
/// than it saves). Available in Python as `taflow.GIL_RELEASE_MIN_LEN`.
pub const GIL_RELEASE_MIN_LEN: usize = 20_000;

/// Runs `f` on the input arrays, releasing the GIL for long inputs.
///
/// While the GIL is released another Python thread could write to the caller's NumPy arrays,
/// so long inputs are first copied and `f` only sees the copies. Short inputs are passed
/// through without copying, with the GIL held.
#[cfg(feature = "python")]
pub(crate) fn gil_free<R: Send>(py: Python<'_>, inputs: &[&[f64]], f: impl FnOnce(&[&[f64]]) -> R + Send) -> R {
    let longest = inputs.iter().map(|s| s.len()).max().unwrap_or(0);
    if longest < GIL_RELEASE_MIN_LEN {
        return f(inputs);
    }
    let owned: Vec<Vec<f64>> = inputs.iter().map(|s| s.to_vec()).collect();
    py.detach(move || {
        let views: Vec<&[f64]> = owned.iter().map(Vec::as_slice).collect();
        f(&views)
    })
}

/// Runs `f` with the GIL released when `len >= GIL_RELEASE_MIN_LEN`. For work on data the
/// function already owns (for example bars built from the inputs), so nothing is shared with
/// Python while the GIL is released.
#[cfg(feature = "python")]
pub(crate) fn gil_free_owned<R: Send>(py: Python<'_>, len: usize, f: impl FnOnce() -> R + Send) -> R {
    if len < GIL_RELEASE_MIN_LEN { f() } else { py.detach(f) }
}

/// Borrows contiguous input without copying; copies a non-contiguous view once.
pub(crate) fn as_f64<'a>(a: &'a ArrayIn<'_>) -> std::borrow::Cow<'a, [f64]> {
    match a.as_slice() {
        Ok(s) => std::borrow::Cow::Borrowed(s),
        Err(_) => std::borrow::Cow::Owned(a.as_array().to_vec()),
    }
}

#[cfg(feature = "python")]
use crate::average::{
    alma::ArnaudLegouxMovingAverage, ema::ExponentialMovingAverage, hma::HullMovingAverage,
    kama::KaufmanAdaptiveMovingAverage, sma::SimpleMovingAverage, wma::WeightedMovingAverage,
};
#[cfg(feature = "python")]
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
#[cfg(feature = "python")]
use crate::core::types::Bar;
#[cfg(feature = "python")]
use crate::helpers::logic::{crossunder_slice, crossover_slice};
#[cfg(feature = "python")]
use crate::momentum::{
    macd::MovingAverageConvergenceDivergence, rsi::RelativeStrengthIndex,
    stochastics::StochasticOscillator,
};
#[cfg(feature = "python")]
use crate::batch::Batch;
#[cfg(feature = "python")]
use crate::trend::dm::AverageDirectionalIndex;
#[cfg(feature = "python")]
use crate::volatility::{
    atr::AverageTrueRange, bb::BollingerBands, supertrend::Supertrend,
};
#[cfg(feature = "python")]
use crate::volume::obv::OnBalanceVolume;

#[cfg(feature = "python")]
/// One OHLCV bar.
///
/// Args:
///     open, high, low, close (float): Prices.
///     volume (float): Volume. Default 0.0.
#[pyclass(module = "taflow", name = "Bar")]
#[derive(Clone, Copy)]
pub struct PyBar {
    #[pyo3(get, set)]
    pub open: f64,
    #[pyo3(get, set)]
    pub high: f64,
    #[pyo3(get, set)]
    pub low: f64,
    #[pyo3(get, set)]
    pub close: f64,
    #[pyo3(get, set)]
    pub volume: f64,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyBar {
    #[new]
    #[pyo3(signature = (open, high, low, close, volume=0.0))]
    pub fn new(open: f64, high: f64, low: f64, close: f64, volume: f64) -> Self {
        Self {
            open,
            high,
            low,
            close,
            volume,
        }
    }

    pub fn __repr__(&self) -> String {
        format!(
            "Bar(O={:.4}, H={:.4}, L={:.4}, C={:.4}, V={:.2})",
            self.open, self.high, self.low, self.close, self.volume
        )
    }
}

// ----------------- Python Streaming Indicator Classes -----------------

#[cfg(feature = "python")]
/// Simple Moving Average (streaming, O(1) per update).
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
///
/// Example:
///     >>> sma = SMA(20); sma.update(101.2)
#[pyclass(module = "taflow", name = "SMA")]
pub struct PySMA {
    inner: SimpleMovingAverage,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySMA {
    #[new]
    pub fn new(period: usize) -> PyResult<Self> {
        let inner = SimpleMovingAverage::new_checked(period)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }

    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Exponential Moving Average, alpha = 2 / (period + 1).
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///     seed (str): "sma" (default) starts from the mean of the first `period` values, with
///         no value before that; "first" starts from the first value and has a value from
///         the first update on (updating as alpha * x + (1 - alpha) * previous).
///
/// `EMA.from_alpha(alpha)` builds one from its smoothing factor, started from the first value.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0 or an unknown seed).
#[pyclass(module = "taflow", name = "EMA")]
pub struct PyEMA {
    inner: ExponentialMovingAverage,
}

/// Parses an EMA seed name: "sma" or "first".
#[cfg(feature = "python")]
pub(crate) fn parse_ema_seed(seed: &str) -> PyResult<crate::average::EmaSeed> {
    match seed {
        "sma" => Ok(crate::average::EmaSeed::Sma),
        "first" => Ok(crate::average::EmaSeed::FirstValue),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!("seed must be \"sma\" or \"first\", not {other:?}"))),
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl PyEMA {
    #[new]
    #[pyo3(signature = (period, seed="sma"))]
    pub fn new(period: usize, seed: &str) -> PyResult<Self> {
        let inner = ExponentialMovingAverage::with_seed(period, parse_ema_seed(seed)?)?;
        Ok(Self { inner })
    }

    /// EMA from its smoothing factor alpha (0 < alpha <= 1), started from the first value.
    #[staticmethod]
    pub fn from_alpha(alpha: f64) -> PyResult<Self> {
        Ok(Self { inner: ExponentialMovingAverage::from_alpha(alpha)? })
    }

    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }

    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Linearly Weighted Moving Average (newest bar weighted most, O(1) per update).
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "WMA")]
pub struct PyWMA {
    inner: WeightedMovingAverage,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyWMA {
    #[new]
    pub fn new(period: usize) -> PyResult<Self> {
        let inner = WeightedMovingAverage::new_checked(period)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }

    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Hull Moving Average.
///
/// Args:
///     period (int): Lookback in bars (>= 2).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "HMA")]
pub struct PyHMA {
    inner: HullMovingAverage,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyHMA {
    #[new]
    pub fn new(period: usize) -> PyResult<Self> {
        let inner = HullMovingAverage::new_checked(period)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }

    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Arnaud Legoux Moving Average (Gaussian-weighted).
///
/// Args:
///     period (int): Window length. Default 50.
///     offset (float): Peak position, 0..1. Default 0.85.
///     sigma (float): Gaussian width. Default 6.0.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "ALMA")]
pub struct PyALMA {
    inner: ArnaudLegouxMovingAverage,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyALMA {
    #[new]
    #[pyo3(signature = (period=50, offset=0.85, sigma=6.0))]
    pub fn new(period: usize, offset: f64, sigma: f64) -> PyResult<Self> {
        let inner = ArnaudLegouxMovingAverage::new_checked(period, offset, sigma)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }

    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Kaufman's Adaptive Moving Average.
///
/// Args:
///     period (int): Efficiency-ratio lookback. Default 10.
///     fast_period (int): Fastest smoothing. Default 2.
///     slow_period (int): Slowest smoothing. Default 30.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "KAMA")]
pub struct PyKAMA {
    inner: KaufmanAdaptiveMovingAverage,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyKAMA {
    #[new]
    #[pyo3(signature = (period=10, fast_period=2, slow_period=30))]
    pub fn new(period: usize, fast_period: usize, slow_period: usize) -> PyResult<Self> {
        let inner = KaufmanAdaptiveMovingAverage::new_checked(period, fast_period, slow_period)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }

    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Relative Strength Index (Wilder smoothing).
///
/// Args:
///     period (int): Lookback in bars. Default 14.
///     flat_value (float): Value of a completely flat series (0..100). Default 50.
///     divided_smoothing (bool): Smooth as (old * (period - 1) + x) / period, Wilder's own
///         recurrence, instead of the default alpha * x + (1 - alpha) * old. Same maths; with
///         flat_value=100 this matches the classic reference RSI bit for bit.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
///
/// Example:
///     >>> rsi = RSI(); rsi.update(101.2)
#[pyclass(module = "taflow", name = "RSI")]
pub struct PyRSI {
    inner: RelativeStrengthIndex,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyRSI {
    #[new]
    #[pyo3(signature = (period=14, flat_value=50.0, divided_smoothing=false))]
    pub fn new(period: usize, flat_value: f64, divided_smoothing: bool) -> PyResult<Self> {
        let opts = crate::momentum::RsiOptions { flat_value, divided_smoothing };
        let inner = RelativeStrengthIndex::with_options(period, opts)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }

    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Moving Average Convergence Divergence.
///
/// `update(price)` returns `(macd, signal, histogram)`.
///
/// Args:
///     fast_period (int): Default 12.
///     slow_period (int): Must be > fast_period. Default 26.
///     signal_period (int): Default 9.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "MACD")]
pub struct PyMACD {
    inner: MovingAverageConvergenceDivergence,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMACD {
    #[new]
    #[pyo3(signature = (fast_period=12, slow_period=26, signal_period=9))]
    pub fn new(fast_period: usize, slow_period: usize, signal_period: usize) -> PyResult<Self> {
        let inner = MovingAverageConvergenceDivergence::new_checked(
            fast_period,
            slow_period,
            signal_period,
        )?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, val: f64) -> (f64, f64, f64) {
        self.inner.update_raw(val);
        (
            self.inner.macd(),
            self.inner.signal(),
            self.inner.histogram(),
        )
    }

    #[getter]
    pub fn macd(&self) -> f64 {
        self.inner.macd()
    }

    #[getter]
    pub fn signal(&self) -> f64 {
        self.inner.signal()
    }

    #[getter]
    pub fn histogram(&self) -> f64 {
        self.inner.histogram()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Bollinger Bands (population standard deviation).
///
/// `update(price)` returns `(middle, upper, lower)`.
///
/// Args:
///     period (int): Lookback (>= 2). Default 20.
///     k (float): Standard-deviation multiplier (> 0). Default 2.0.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "BollingerBands")]
pub struct PyBollingerBands {
    inner: BollingerBands,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyBollingerBands {
    #[new]
    #[pyo3(signature = (period=20, k=2.0))]
    pub fn new(period: usize, k: f64) -> PyResult<Self> {
        let inner = BollingerBands::new_checked(period, k)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, val: f64) -> (f64, f64, f64) {
        self.inner.update_raw(val);
        (self.inner.middle(), self.inner.upper(), self.inner.lower())
    }

    #[getter]
    pub fn middle(&self) -> f64 {
        self.inner.middle()
    }

    #[getter]
    pub fn upper(&self) -> f64 {
        self.inner.upper()
    }

    #[getter]
    pub fn lower(&self) -> f64 {
        self.inner.lower()
    }

    #[getter]
    pub fn percent_b(&self) -> f64 {
        self.inner.percent_b()
    }

    #[getter]
    pub fn bandwidth(&self) -> f64 {
        self.inner.bandwidth()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Average True Range (Wilder smoothing; the first bar seeds the previous close).
///
/// `update(high, low, close)` returns the ATR.
///
/// Args:
///     period (int): Lookback in bars. Default 14.
///     first_bar_range (bool): Count the first bar's high - low, so the first ATR is the mean
///         of the first `period` bars' ranges (one bar earlier). Default False.
///     divided_smoothing (bool): Smooth as (old * (period - 1) + tr) / period, Wilder's own
///         recurrence. With both options True this matches the classic reference ATR bit for bit.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "ATR")]
pub struct PyATR {
    inner: AverageTrueRange,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyATR {
    #[new]
    #[pyo3(signature = (period=14, first_bar_range=false, divided_smoothing=false))]
    pub fn new(period: usize, first_bar_range: bool, divided_smoothing: bool) -> PyResult<Self> {
        let opts = crate::volatility::AtrOptions { first_bar_range, divided_smoothing };
        let inner = AverageTrueRange::with_options(period, opts)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, high: f64, low: f64, close: f64) -> f64 {
        let bar = Bar::new(close, high, low, close, 1.0);
        self.inner.update_bar(&bar);
        self.inner.atr()
    }

    #[getter]
    pub fn atr(&self) -> f64 {
        self.inner.atr()
    }

    #[getter]
    pub fn tr(&self) -> f64 {
        self.inner.tr()
    }

    #[getter]
    pub fn natr(&self) -> f64 {
        self.inner.natr()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Supertrend (ATR bands that flip with the trend).
///
/// `update(high, low, close)` returns `(supertrend, direction)`; direction is +1 or -1.
///
/// Args:
///     period (int): ATR lookback. Default 10.
///     multiplier (float): ATR multiplier. Default 3.0.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "Supertrend")]
pub struct PySupertrend {
    inner: Supertrend,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySupertrend {
    #[new]
    #[pyo3(signature = (period=10, multiplier=3.0))]
    pub fn new(period: usize, multiplier: f64) -> PyResult<Self> {
        let inner = Supertrend::new_checked(period, multiplier)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, i32) {
        let bar = Bar::new(close, high, low, close, 1.0);
        self.inner.update_bar(&bar);
        (self.inner.supertrend(), self.inner.direction())
    }

    #[getter]
    pub fn supertrend(&self) -> f64 {
        self.inner.supertrend()
    }

    #[getter]
    pub fn direction(&self) -> i32 {
        self.inner.direction()
    }

    #[getter]
    pub fn upper_band(&self) -> f64 {
        self.inner.upper_band()
    }

    #[getter]
    pub fn lower_band(&self) -> f64 {
        self.inner.lower_band()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Stochastic Oscillator.
///
/// `update(high, low, close)` returns `(k, d)`.
///
/// Args:
///     k_period (int): %K lookback. Default 14.
///     d_period (int): %D smoothing. Default 3.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "Stochastic")]
pub struct PyStochastic {
    inner: StochasticOscillator,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStochastic {
    #[new]
    #[pyo3(signature = (k_period=14, d_period=3))]
    pub fn new(k_period: usize, d_period: usize) -> PyResult<Self> {
        let inner = StochasticOscillator::new_checked(k_period, d_period)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64) {
        let bar = Bar::new(close, high, low, close, 1.0);
        self.inner.update_bar(&bar);
        (self.inner.k(), self.inner.d())
    }

    #[getter]
    pub fn k(&self) -> f64 {
        self.inner.k()
    }

    #[getter]
    pub fn d(&self) -> f64 {
        self.inner.d()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Average Directional Index with +DI / -DI.
///
/// `update(high, low, close)` returns `(adx, plus_di, minus_di)`.
///
/// Args:
///     period (int): Wilder lookback. Default 14.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "ADX")]
pub struct PyADX {
    inner: AverageDirectionalIndex,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyADX {
    #[new]
    #[pyo3(signature = (period=14))]
    pub fn new(period: usize) -> PyResult<Self> {
        let inner = AverageDirectionalIndex::new_checked(period)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64, f64) {
        let bar = Bar::new(close, high, low, close, 1.0);
        self.inner.update_bar(&bar);
        (self.inner.adx(), self.inner.plus_di(), self.inner.minus_di())
    }

    #[getter]
    pub fn adx(&self) -> f64 {
        self.inner.adx()
    }

    #[getter]
    pub fn plus_di(&self) -> f64 {
        self.inner.plus_di()
    }

    #[getter]
    pub fn minus_di(&self) -> f64 {
        self.inner.minus_di()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// On-Balance Volume; starts at the first bar's volume.
///
/// `update(close, volume)` returns the OBV.
///
/// Args:
///     smooth_period (int): Optional EMA smoothing of OBV; 0 disables it. Default 0.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "OBV")]
pub struct PyOBV {
    inner: OnBalanceVolume,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyOBV {
    #[new]
    #[pyo3(signature = (smooth_period=0))]
    pub fn new(smooth_period: usize) -> PyResult<Self> {
        let inner = OnBalanceVolume::with_smoothing(smooth_period)?;
        Ok(Self { inner })
    }

    pub fn update(&mut self, close: f64, volume: f64) -> f64 {
        let bar = Bar::new(close, close, close, close, volume);
        self.inner.update_bar(&bar);
        self.inner.obv()
    }

    #[getter]
    pub fn obv(&self) -> f64 {
        self.inner.obv()
    }

    #[getter]
    pub fn smoothed(&self) -> f64 {
        self.inner.smoothed()
    }

    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

// ----------------- Python Vectorized / Batch Functions -----------------

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_sma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = gil_free(py, &[slice], |s| Batch::sma(s[0], period))?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
/// Exponential moving average of `data` (alpha = 2 / (period + 1)).
///
/// Args:
///     data (array-like): Values.
///     period (int): Lookback in bars (>= 1).
///     seed (str): "sma" (default; NaN before bar `period - 1`) or "first" (starts from the
///         first value, a value from bar 0 on).
///
/// Raises:
///     ValueError: If period is 0 or seed is unknown.
#[pyo3(signature = (data, period=14, seed="sma"))]
pub fn py_ema<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, seed: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let seed = parse_ema_seed(seed)?;
    let out = gil_free(py, &[slice], |sl| match seed {
        crate::average::EmaSeed::Sma => Batch::ema(sl[0], period),
        s => ExponentialMovingAverage::compute_slice_with_seed(sl[0], period, s),
    })?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
/// Exponential moving average from its smoothing factor, started from the first value:
/// `y[0] = x[0]`, then `y = alpha * x + (1 - alpha) * y[-1]`.
///
/// Args:
///     data (array-like): Values.
///     alpha (float): Smoothing factor, 0 < alpha <= 1.
///
/// Raises:
///     ValueError: If alpha is outside (0, 1].
#[pyo3(signature = (data, alpha))]
pub fn py_ema_alpha<'py>(py: Python<'py>, data: ArrayIn<'py>, alpha: f64) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let out = gil_free(py, &[&*as_f64(&data)], |s| ExponentialMovingAverage::compute_slice_alpha(s[0], alpha))?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_wma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = gil_free(py, &[slice], |s| WeightedMovingAverage::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_hma<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = gil_free(py, &[slice], |s| HullMovingAverage::compute_slice(s[0], period))?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=50, offset=0.85, sigma=6.0))]
pub fn py_alma<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    offset: f64,
    sigma: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = gil_free(py, &[slice], |s| ArnaudLegouxMovingAverage::compute_slice(s[0], period, offset, sigma))?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
/// Relative Strength Index of `data` (NaN until bar `period`).
///
/// Args:
///     data (array-like): Prices.
///     period (int): Lookback (>= 1). Default 14.
///     flat_value (float): Value of a flat series (0..100). Default 50.
///     divided_smoothing (bool): Wilder's own recurrence (see the RSI class). Default False.
///
/// Raises:
///     ValueError: If a parameter is out of range.
#[pyo3(signature = (data, period=14, flat_value=50.0, divided_smoothing=false))]
pub fn py_rsi<'py>(py: Python<'py>, data: ArrayIn<'py>, period: usize, flat_value: f64, divided_smoothing: bool) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let opts = crate::momentum::RsiOptions { flat_value, divided_smoothing };
    let out = gil_free(py, &[slice], |s| {
        if opts == crate::momentum::RsiOptions::default() {
            Batch::rsi(s[0], period)
        } else {
            RelativeStrengthIndex::compute_slice_with_options(s[0], period, opts)
        }
    })?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, fast=12, slow=26, signal=9))]
pub fn py_macd<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    fast: usize,
    slow: usize,
    signal: usize,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let slice = &*as_f64(&data);
    let (macd, sig, hist) = gil_free(py, &[slice], |s| Batch::macd(s[0], fast, slow, signal))?;
    Ok((
        macd.into_pyarray(py),
        sig.into_pyarray(py),
        hist.into_pyarray(py),
    ))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=20, dev_up=2.0, dev_dn=2.0))]
pub fn py_bollinger_bands<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    dev_up: f64,
    dev_dn: f64,
) -> PyResult<(
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let slice = &*as_f64(&data);
    let (mid, up, low) = gil_free(py, &[slice], |s| Batch::bbands(s[0], period, dev_up, dev_dn))?;
    Ok((
        mid.into_pyarray(py),
        up.into_pyarray(py),
        low.into_pyarray(py),
    ))
}

#[cfg(feature = "python")]
#[pyfunction]
/// Average True Range (Wilder; NaN during warm-up).
///
/// Args:
///     high, low, close (array-like): Bar prices, equal lengths.
///     period (int): Lookback (>= 1). Default 14.
///     first_bar_range (bool): Count the first bar's high - low (first ATR one bar earlier).
///     divided_smoothing (bool): Wilder's own recurrence (see the ATR class).
///
/// Raises:
///     ValueError: If the lengths differ or period is out of range.
#[pyo3(signature = (high, low, close, period=14, first_bar_range=false, divided_smoothing=false))]
pub fn py_atr<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
    first_bar_range: bool,
    divided_smoothing: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let opts = crate::volatility::AtrOptions { first_bar_range, divided_smoothing };
    let out = gil_free(py, &[h, l, c], |s| {
        if opts == crate::volatility::AtrOptions::default() {
            Batch::atr(s[0], s[1], s[2], period)
        } else {
            let (h, l, c) = (s[0], s[1], s[2]);
            let bars: Vec<Bar> = (0..c.len()).map(|i| Bar::new(c[i], h[i], l[i], c[i], 0.0)).collect();
            AverageTrueRange::compute_bars_with_options(&bars, period, opts)
        }
    })?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, period=10, multiplier=3.0))]
pub fn py_supertrend<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
    multiplier: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i32>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    let n = h.len();
    if n != l.len() || n != c.len() {
        return Err(pyo3::exceptions::PyValueError::new_err("Mismatched array lengths"));
    }
    let bars: Vec<Bar> = (0..n)
        .map(|i| Bar::new(c[i], h[i], l[i], c[i], 1.0))
        .collect();
    let (vals, dirs) = gil_free_owned(py, bars.len(), || Supertrend::compute_bars(&bars, period, multiplier))?;
    Ok((vals.into_pyarray(py), dirs.into_pyarray(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (close, volume))]
pub fn py_obv<'py>(
    py: Python<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let c = &*as_f64(&close);
    let v = &*as_f64(&volume);
    check_same_len(&[c.len(), v.len()])?;
    let out = gil_free(py, &[c, v], |s| Batch::obv(s[0], s[1]))?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, period=20))]
pub fn py_cci<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let out = gil_free(py, &[h, l, c], |s| Batch::cci(s[0], s[1], s[2], period))?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14))]
pub fn py_adx<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let out = gil_free(py, &[h, l, c], |s| Batch::adx(s[0], s[1], s[2], period))?;
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (a, b))]
pub fn py_crossover<'py>(
    py: Python<'py>,
    a: ArrayIn<'py>,
    b: ArrayIn<'py>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let a_slice = &*as_f64(&a);
    let b_slice = &*as_f64(&b);
    check_same_len(&[a_slice.len(), b_slice.len()])?;
    let out = gil_free(py, &[a_slice, b_slice], |s| crossover_slice(s[0], s[1]));
    Ok(out.into_pyarray(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (a, b))]
pub fn py_crossunder<'py>(
    py: Python<'py>,
    a: ArrayIn<'py>,
    b: ArrayIn<'py>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let a_slice = &*as_f64(&a);
    let b_slice = &*as_f64(&b);
    check_same_len(&[a_slice.len(), b_slice.len()])?;
    let out = gil_free(py, &[a_slice, b_slice], |s| crossunder_slice(s[0], s[1]));
    Ok(out.into_pyarray(py))
}

// ----------------- Additional Pure Rust Indicators (Python) -----------------

#[cfg(feature = "python")]
/// Double Exponential Moving Average.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "DEMA")]
pub struct PyDEMA {
    inner: crate::average::DEMA,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyDEMA {
    #[new]
    pub fn new(period: usize) -> PyResult<Self> {
        let inner = crate::average::DEMA::new(period)?;
        Ok(Self { inner })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Triple Exponential Moving Average.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "TEMA")]
pub struct PyTEMA {
    inner: crate::average::TEMA,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyTEMA {
    #[new]
    pub fn new(period: usize) -> PyResult<Self> {
        let inner = crate::average::TEMA::new(period)?;
        Ok(Self { inner })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Zero-Lag Exponential Moving Average.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "ZLEMA")]
pub struct PyZLEMA {
    inner: crate::average::ZLEMA,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyZLEMA {
    #[new]
    pub fn new(period: usize) -> PyResult<Self> {
        let inner = crate::average::ZLEMA::new(period)?;
        Ok(Self { inner })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// McGinley Dynamic.
///
/// Args:
///     period (int): Lookback (>= 1). Default 14.
///     k (float): McGinley constant. Default 0.6. A value <= 0 is replaced by 0.6.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "McGinleyDynamic")]
pub struct PyMcGinleyDynamic {
    inner: crate::average::McGinleyDynamic,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMcGinleyDynamic {
    #[new]
    #[pyo3(signature = (period=14, k=0.6))]
    pub fn new(period: usize, k: f64) -> PyResult<Self> {
        let inner = crate::average::McGinleyDynamic::new(period, k)?;
        Ok(Self { inner })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Ehlers 2-pole Super Smoother filter.
///
/// Args:
///     period (int): Critical period (>= 2).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "SuperSmoother")]
pub struct PySuperSmoother {
    inner: crate::filters::SSF,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySuperSmoother {
    #[new]
    pub fn new(period: usize) -> PyResult<Self> {
        let inner = crate::filters::SSF::new(period)?;
        Ok(Self { inner })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Connors RSI.
///
/// Args:
///     rsi_period (int): Price RSI period. Default 3.
///     streak_period (int): Streak RSI period. Default 2.
///     rank_period (int): Percent-rank lookback. Default 100.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "CRSI")]
pub struct PyCRSI {
    inner: crate::oscillators::CRSI,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyCRSI {
    #[new]
    #[pyo3(signature = (rsi_period=3, streak_period=2, rank_period=100))]
    pub fn new(rsi_period: usize, streak_period: usize, rank_period: usize) -> PyResult<Self> {
        let inner = crate::oscillators::CRSI::new(rsi_period, streak_period, rank_period)?;
        Ok(Self { inner })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Choppiness Index (100 = choppy, 0 = trending).
///
/// `update(high, low, close)` returns the index.
///
/// Args:
///     period (int): Lookback (>= 2). Default 14.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "CHOP")]
pub struct PyCHOP {
    inner: crate::volatility::CHOP,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyCHOP {
    #[new]
    #[pyo3(signature = (period=14))]
    pub fn new(period: usize) -> PyResult<Self> {
        let inner = crate::volatility::CHOP::new(period)?;
        Ok(Self { inner })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> f64 {
        let bar = Bar::new(close, high, low, close, 0.0);
        self.inner.update_bar(&bar)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// ICT displacement candle detector: body larger than `multiplier` x ATR.
///
/// `update(open, high, low, close)` returns `(bullish, bearish)`.
///
/// Args:
///     atr_period (int): ATR lookback. Default 14.
///     multiplier (float): ATR multiple. Default 1.5. A value <= 0 is replaced by 1.5.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "IctDisplacement")]
pub struct PyIctDisplacement {
    inner: crate::ict::IctDisplacementCandles,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyIctDisplacement {
    #[new]
    #[pyo3(signature = (atr_period=14, multiplier=1.5))]
    pub fn new(atr_period: usize, multiplier: f64) -> PyResult<Self> {
        let inner = crate::ict::IctDisplacementCandles::new(atr_period, multiplier)?;
        Ok(Self { inner })
    }
    pub fn update(&mut self, open: f64, high: f64, low: f64, close: f64) -> (bool, bool) {
        let bar = Bar::new(open, high, low, close, 0.0);
        self.inner.update_bar(&bar)
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

// ----------------- More Streaming Classes -----------------

#[cfg(feature = "python")]
/// Williams %R (-100..0).
///
/// `update(high, low, close)` returns %R.
///
/// Args:
///     period (int): Lookback in bars. Default 14.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "WilliamsR")]
pub struct PyWilliamsR {
    inner: crate::momentum::WilliamsR,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyWilliamsR {
    #[new]
    #[pyo3(signature = (period=14))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self { inner: crate::momentum::WilliamsR::new_checked(period)? })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> f64 {
        self.inner.update_bar(&Bar::new(close, high, low, close, 0.0));
        self.inner.value()
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Commodity Channel Index (Lambert), on typical price.
///
/// `update(high, low, close)` returns CCI.
///
/// Args:
///     period (int): Lookback in bars. Default 20.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "CCI")]
pub struct PyCCI {
    inner: crate::momentum::CommodityChannelIndex,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyCCI {
    #[new]
    #[pyo3(signature = (period=20))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self { inner: crate::momentum::CommodityChannelIndex::new_checked(period)? })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> f64 {
        self.inner.update_bar(&Bar::new(close, high, low, close, 0.0));
        self.inner.value()
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Rate of Change in percent.
///
/// `update(price)` returns ROC.
///
/// Args:
///     period (int): Lookback in bars (>= 1).
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "ROC")]
pub struct PyROC {
    inner: crate::momentum::RateOfChange,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyROC {
    #[new]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self { inner: crate::momentum::RateOfChange::new_checked(period)? })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn momentum(&self) -> f64 {
        self.inner.momentum()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Money Flow Index (volume-weighted RSI, 0..100).
///
/// `update(high, low, close, volume)` returns MFI.
///
/// Args:
///     period (int): Lookback in bars. Default 14.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "MFI")]
pub struct PyMFI {
    inner: crate::volume::MoneyFlowIndex,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMFI {
    #[new]
    #[pyo3(signature = (period=14))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self { inner: crate::volume::MoneyFlowIndex::new_checked(period)? })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64, volume: f64) -> f64 {
        self.inner.update_bar(&Bar::new(close, high, low, close, volume));
        self.inner.value()
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Chaikin Money Flow (-1..1).
///
/// `update(high, low, close, volume)` returns CMF.
///
/// Args:
///     period (int): Lookback in bars. Default 20.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "CMF")]
pub struct PyCMF {
    inner: crate::volume::ChaikinMoneyFlow,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyCMF {
    #[new]
    #[pyo3(signature = (period=20))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self { inner: crate::volume::ChaikinMoneyFlow::new_checked(period)? })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64, volume: f64) -> f64 {
        self.inner.update_bar(&Bar::new(close, high, low, close, volume));
        self.inner.value()
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Volume Weighted Average Price (cumulative, on typical price).
///
/// `update(high, low, close, volume)` returns VWAP. Call `reset()` at each session start.
#[pyclass(module = "taflow", name = "VWAP")]
pub struct PyVWAP {
    inner: crate::average::VolumeWeightedAveragePrice,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyVWAP {
    #[new]
    #[allow(clippy::new_without_default)] // Python constructor; Default is meaningless here
    pub fn new() -> Self {
        Self { inner: crate::average::VolumeWeightedAveragePrice::new() }
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64, volume: f64) -> f64 {
        self.inner.update_bar(&Bar::new(close, high, low, close, volume));
        self.inner.value()
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Keltner Channel (EMA middle, ATR bands).
///
/// `update(high, low, close)` returns `(middle, upper, lower)`.
///
/// Args:
///     period (int): Lookback in bars. Default 20.
///     multiplier (float): ATR multiplier (> 0). Default 2.0.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "KeltnerChannel")]
pub struct PyKeltnerChannel {
    inner: crate::volatility::KeltnerChannel,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyKeltnerChannel {
    #[new]
    #[pyo3(signature = (period=20, multiplier=2.0))]
    pub fn new(period: usize, multiplier: f64) -> PyResult<Self> {
        Ok(Self { inner: crate::volatility::KeltnerChannel::new_checked(period, multiplier)? })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64, f64) {
        self.inner.update_bar(&Bar::new(close, high, low, close, 0.0));
        (self.inner.middle(), self.inner.upper(), self.inner.lower())
    }
    #[getter]
    pub fn middle(&self) -> f64 {
        self.inner.middle()
    }
    #[getter]
    pub fn upper(&self) -> f64 {
        self.inner.upper()
    }
    #[getter]
    pub fn lower(&self) -> f64 {
        self.inner.lower()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Donchian Channel (highest high / lowest low).
///
/// `update(high, low, close)` returns `(middle, upper, lower)`.
///
/// Args:
///     period (int): Lookback in bars. Default 20.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example period 0).
#[pyclass(module = "taflow", name = "DonchianChannel")]
pub struct PyDonchianChannel {
    inner: crate::volatility::DonchianChannel,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyDonchianChannel {
    #[new]
    #[pyo3(signature = (period=20))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self { inner: crate::volatility::DonchianChannel::new_checked(period)? })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64, f64) {
        self.inner.update_bar(&Bar::new(close, high, low, close, 0.0));
        (self.inner.middle(), self.inner.upper(), self.inner.lower())
    }
    #[getter]
    pub fn middle(&self) -> f64 {
        self.inner.middle()
    }
    #[getter]
    pub fn upper(&self) -> f64 {
        self.inner.upper()
    }
    #[getter]
    pub fn lower(&self) -> f64 {
        self.inner.lower()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Know Sure Thing (Pring): weighted sum of four smoothed rates of change.
///
/// `update(price)` returns `(kst, signal)`. Parameter names match `py_kst`.
///
/// Args:
///     roclen1..roclen4 (int): ROC lengths. Default 10, 15, 20, 30.
///     smalen1..smalen4 (int): SMA length for each ROC. Default 10, 10, 10, 15.
///     siglen (int): Signal SMA length. Default 9.
///
/// Raises:
///     ValueError: If any length is 0.
#[pyclass(module = "taflow", name = "KST")]
pub struct PyKST {
    inner: crate::oscillators::advanced::KnowSureThing,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyKST {
    #[new]
    #[pyo3(signature = (roclen1=10, roclen2=15, roclen3=20, roclen4=30, smalen1=10, smalen2=10, smalen3=10, smalen4=15, siglen=9))]
    pub fn new(
        roclen1: usize,
        roclen2: usize,
        roclen3: usize,
        roclen4: usize,
        smalen1: usize,
        smalen2: usize,
        smalen3: usize,
        smalen4: usize,
        siglen: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: crate::oscillators::advanced::KnowSureThing::new_checked(
                [roclen1, roclen2, roclen3, roclen4],
                [smalen1, smalen2, smalen3, smalen4],
                siglen,
            )?,
        })
    }
    pub fn update(&mut self, val: f64) -> (f64, f64) {
        self.inner.update_raw(val);
        (self.inner.kst(), self.inner.signal())
    }
    #[getter]
    pub fn kst(&self) -> f64 {
        self.inner.kst()
    }
    #[getter]
    pub fn signal(&self) -> f64 {
        self.inner.signal()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Relative Vigor Index (Ehlers).
///
/// `update(open, high, low, close)` returns `(rvi, signal)`. Matches `py_rvi`.
///
/// Args:
///     period (int): Summation length. Default 10.
///
/// Raises:
///     ValueError: If period is 0.
#[pyclass(module = "taflow", name = "RVI")]
pub struct PyRVI {
    inner: crate::oscillators::advanced::RelativeVigorIndex,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyRVI {
    #[new]
    #[pyo3(signature = (period=10))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self { inner: crate::oscillators::advanced::RelativeVigorIndex::new_checked(period)? })
    }
    pub fn update(&mut self, open: f64, high: f64, low: f64, close: f64) -> (f64, f64) {
        self.inner.update_bar(&Bar::new(open, high, low, close, 0.0));
        (self.inner.rvi(), self.inner.signal())
    }
    #[getter]
    pub fn rvi(&self) -> f64 {
        self.inner.rvi()
    }
    #[getter]
    pub fn signal(&self) -> f64 {
        self.inner.signal()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

// ----------------- Streaming versions of former batch-only indicators -----------------

#[cfg(feature = "python")]
/// Schaff Trend Cycle (0..100). Matches `py_stc`.
///
/// `update(price)` returns the STC value.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "STC")]
pub struct PySTC {
    inner: crate::oscillators::SchaffTrendCycle,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySTC {
    #[new]
    #[pyo3(signature = (fast_length=23, slow_length=50, cycle_length=10, d1_length=3, d2_length=3))]
    pub fn new(fast_length: usize, slow_length: usize, cycle_length: usize, d1_length: usize, d2_length: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::oscillators::SchaffTrendCycle::new_checked(fast_length, slow_length, cycle_length, d1_length, d2_length)?,
        })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Fast Stochastic. Matches `py_stochf`.
///
/// `update(high, low, close)` returns `(k, d)`.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "FastStochastic")]
pub struct PyFastStochastic {
    inner: crate::oscillators::FastStochastic,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyFastStochastic {
    #[new]
    #[pyo3(signature = (fastk_period=5, fastd_period=3))]
    pub fn new(fastk_period: usize, fastd_period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::oscillators::FastStochastic::new_checked(fastk_period, fastd_period)?,
        })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64) {
        self.inner.update_bar(&Bar::new(close, high, low, close, 0.0));
        (self.inner.k(), self.inner.d())
    }
    #[getter]
    pub fn k(&self) -> f64 {
        self.inner.k()
    }
    #[getter]
    pub fn d(&self) -> f64 {
        self.inner.d()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Stochastic RSI. Matches `py_stochrsi`.
///
/// `update(price)` returns `(k, d)`.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "StochRSI")]
pub struct PyStochRSI {
    inner: crate::oscillators::StochasticRsi,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStochRSI {
    #[new]
    #[pyo3(signature = (rsi_period=14, stoch_period=14, k_period=3, d_period=3))]
    pub fn new(rsi_period: usize, stoch_period: usize, k_period: usize, d_period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::oscillators::StochasticRsi::new_checked(rsi_period, stoch_period, k_period, d_period)?,
        })
    }
    pub fn update(&mut self, val: f64) -> (f64, f64) {
        self.inner.update_raw(val);
        (self.inner.k(), self.inner.d())
    }
    #[getter]
    pub fn k(&self) -> f64 {
        self.inner.k()
    }
    #[getter]
    pub fn d(&self) -> f64 {
        self.inner.d()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// TRIX: rate of change of a triple EMA of log price (x 10000). Matches `py_trix`.
///
/// `update(price)` returns TRIX.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "TRIX")]
pub struct PyTRIX {
    inner: crate::oscillators::Trix,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyTRIX {
    #[new]
    #[pyo3(signature = (length=18))]
    pub fn new(length: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::oscillators::Trix::new_checked(length)?,
        })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// True Strength Index. Matches `py_tsi`.
///
/// `update(price)` returns `(tsi, signal)`.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "TSI")]
pub struct PyTSI {
    inner: crate::oscillators::TrueStrengthIndex,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyTSI {
    #[new]
    #[pyo3(signature = (long_period=25, short_period=13, signal_period=13))]
    pub fn new(long_period: usize, short_period: usize, signal_period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::oscillators::TrueStrengthIndex::new_checked(long_period, short_period, signal_period)?,
        })
    }
    pub fn update(&mut self, val: f64) -> (f64, f64) {
        self.inner.update_raw(val);
        (self.inner.tsi(), self.inner.signal())
    }
    #[getter]
    pub fn tsi(&self) -> f64 {
        self.inner.tsi()
    }
    #[getter]
    pub fn signal(&self) -> f64 {
        self.inner.signal()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Ultimate Oscillator (0..100). Matches `py_ultimate_oscillator`.
///
/// `update(high, low, close)` returns the value.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "UltimateOscillator")]
pub struct PyUltimateOscillator {
    inner: crate::oscillators::UltimateOscillator,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyUltimateOscillator {
    #[new]
    #[pyo3(signature = (period1=7, period2=14, period3=28))]
    pub fn new(period1: usize, period2: usize, period3: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::oscillators::UltimateOscillator::new_checked(period1, period2, period3)?,
        })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> f64 {
        self.inner.update_bar(&Bar::new(close, high, low, close, 0.0));
        self.inner.value()
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Vortex Indicator. Matches `py_vortex`.
///
/// `update(high, low, close)` returns `(vi_plus, vi_minus)`.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "Vortex")]
pub struct PyVortex {
    inner: crate::oscillators::VortexIndicator,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyVortex {
    #[new]
    #[pyo3(signature = (period=14))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::oscillators::VortexIndicator::new_checked(period)?,
        })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64) {
        self.inner.update_bar(&Bar::new(close, high, low, close, 0.0));
        (self.inner.plus(), self.inner.minus())
    }
    #[getter]
    pub fn plus(&self) -> f64 {
        self.inner.plus()
    }
    #[getter]
    pub fn minus(&self) -> f64 {
        self.inner.minus()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Relative Volatility Index (0..100). Matches `py_rvi_volatility`.
///
/// `update(price)` returns the value.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "RVIVolatility")]
pub struct PyRVIVolatility {
    inner: crate::oscillators::RelativeVolatilityIndex,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyRVIVolatility {
    #[new]
    #[pyo3(signature = (stdev_period=10, rsi_period=14))]
    pub fn new(stdev_period: usize, rsi_period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::oscillators::RelativeVolatilityIndex::new_checked(stdev_period, rsi_period)?,
        })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Wilder-smoothed +DM, -DM and DX. Matches `py_plus_dm`, `py_minus_dm` and `py_dx`.
///
/// `update(high, low, close)` returns `(plus_dm, minus_dm, dx)`.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "DirectionalMovement")]
pub struct PyDirectionalMovement {
    inner: crate::trend::DirectionalMovement,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyDirectionalMovement {
    #[new]
    #[pyo3(signature = (period=14))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::trend::DirectionalMovement::new_checked(period)?,
        })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64, f64) {
        self.inner.update_bar(&Bar::new(close, high, low, close, 0.0));
        (self.inner.plus_dm(), self.inner.minus_dm(), self.inner.dx())
    }
    #[getter]
    pub fn plus_dm(&self) -> f64 {
        self.inner.plus_dm()
    }
    #[getter]
    pub fn minus_dm(&self) -> f64 {
        self.inner.minus_dm()
    }
    #[getter]
    pub fn dx(&self) -> f64 {
        self.inner.dx()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Average Directional Movement Rating. Matches `py_adxr`.
///
/// `update(high, low, close)` returns ADXR.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "ADXR")]
pub struct PyADXR {
    inner: crate::trend::AverageDirectionalMovementRating,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyADXR {
    #[new]
    #[pyo3(signature = (period=14))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::trend::AverageDirectionalMovementRating::new_checked(period)?,
        })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> f64 {
        self.inner.update_bar(&Bar::new(close, high, low, close, 0.0));
        self.inner.value()
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn adx(&self) -> f64 {
        self.inner.adx()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Median Bands. Matches `py_median_bands`.
///
/// `update(high, low, close)` returns `(median, upper, lower, ema)`.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "MedianBands")]
pub struct PyMedianBands {
    inner: crate::volatility::MedianBands,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyMedianBands {
    #[new]
    #[pyo3(signature = (median_length=20, atr_length=14, atr_mult=2.0))]
    pub fn new(median_length: usize, atr_length: usize, atr_mult: f64) -> PyResult<Self> {
        Ok(Self {
            inner: crate::volatility::MedianBands::new_checked(median_length, atr_length, atr_mult)?,
        })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64, f64, f64) {
        self.inner.update_bar(&Bar::new(close, high, low, close, 0.0));
        (self.inner.median(), self.inner.upper(), self.inner.lower(), self.inner.ema())
    }
    #[getter]
    pub fn median(&self) -> f64 {
        self.inner.median()
    }
    #[getter]
    pub fn upper(&self) -> f64 {
        self.inner.upper()
    }
    #[getter]
    pub fn lower(&self) -> f64 {
        self.inner.lower()
    }
    #[getter]
    pub fn ema(&self) -> f64 {
        self.inner.ema()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Random Walk Index. Matches `py_rwi`.
///
/// `update(high, low, close)` returns `(rwi_high, rwi_low)`.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "RWI")]
pub struct PyRWI {
    inner: crate::volatility::RandomWalkIndex,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyRWI {
    #[new]
    #[pyo3(signature = (period=14))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::volatility::RandomWalkIndex::new_checked(period)?,
        })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64) {
        self.inner.update_bar(&Bar::new(close, high, low, close, 0.0));
        (self.inner.rwi_high(), self.inner.rwi_low())
    }
    #[getter]
    pub fn high(&self) -> f64 {
        self.inner.rwi_high()
    }
    #[getter]
    pub fn low(&self) -> f64 {
        self.inner.rwi_low()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Klinger Volume Oscillator. Matches `py_kvo`.
///
/// `update(high, low, close, volume)` returns `(kvo, trigger)`.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "KVO")]
pub struct PyKVO {
    inner: crate::volume::KlingerVolumeOscillator,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyKVO {
    #[new]
    #[pyo3(signature = (trig_len=13, fast_x=34, slow_x=55))]
    pub fn new(trig_len: usize, fast_x: usize, slow_x: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::volume::KlingerVolumeOscillator::new_checked(trig_len, fast_x, slow_x)?,
        })
    }
    pub fn update(&mut self, high: f64, low: f64, close: f64, volume: f64) -> (f64, f64) {
        self.inner.update_bar(&Bar::new(close, high, low, close, volume));
        (self.inner.kvo(), self.inner.trigger())
    }
    #[getter]
    pub fn kvo(&self) -> f64 {
        self.inner.kvo()
    }
    #[getter]
    pub fn trigger(&self) -> f64 {
        self.inner.trigger()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Negative Volume Index (starts at 1000). Matches `py_nvi` / `py_nvi_with_ema`.
///
/// `update(close, volume)` returns `(nvi, ema_signal)`.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "NVI")]
pub struct PyNVI {
    inner: crate::volume::NegativeVolumeIndex,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyNVI {
    #[new]
    #[pyo3(signature = (initial_value=1000.0, signal_length=255))]
    pub fn new(initial_value: f64, signal_length: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::volume::NegativeVolumeIndex::new_checked(initial_value, signal_length)?,
        })
    }
    pub fn update(&mut self, close: f64, volume: f64) -> (f64, f64) {
        self.inner.update_bar(&Bar::new(close, close, close, close, volume));
        (self.inner.index(), self.inner.signal())
    }
    #[getter]
    pub fn index(&self) -> f64 {
        self.inner.index()
    }
    #[getter]
    pub fn signal(&self) -> f64 {
        self.inner.signal()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Positive Volume Index. Matches `py_pvi` / `py_pvi_with_signal`.
///
/// `update(close, volume)` returns `(pvi, ema_signal)`.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "PVI")]
pub struct PyPVI {
    inner: crate::volume::PositiveVolumeIndex,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyPVI {
    #[new]
    #[pyo3(signature = (initial_value=100.0, signal_length=255))]
    pub fn new(initial_value: f64, signal_length: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::volume::PositiveVolumeIndex::new_checked(initial_value, signal_length)?,
        })
    }
    pub fn update(&mut self, close: f64, volume: f64) -> (f64, f64) {
        self.inner.update_bar(&Bar::new(close, close, close, close, volume));
        (self.inner.index(), self.inner.signal())
    }
    #[getter]
    pub fn index(&self) -> f64 {
        self.inner.index()
    }
    #[getter]
    pub fn signal(&self) -> f64 {
        self.inner.signal()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// OBV smoothed by an SMA or EMA. Matches `py_obv_smoothed`.
///
/// `update(close, volume)` returns the smoothed OBV.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "SmoothedOBV")]
pub struct PySmoothedOBV {
    inner: crate::volume::SmoothedOnBalanceVolume,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySmoothedOBV {
    #[new]
    #[pyo3(signature = (ma_type="SMA", ma_length=20))]
    pub fn new(ma_type: &str, ma_length: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::volume::SmoothedOnBalanceVolume::new_checked(match ma_type.to_uppercase().as_str() {
                "SMA" => crate::volume::ObvSmoothing::Sma,
                "EMA" => crate::volume::ObvSmoothing::Ema,
                _ => return Err(pyo3::exceptions::PyValueError::new_err("ma_type must be \"SMA\" or \"EMA\"")),
            }, ma_length)?,
        })
    }
    pub fn update(&mut self, close: f64, volume: f64) -> f64 {
        self.inner.update_bar(&Bar::new(close, close, close, close, volume));
        self.inner.value()
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn obv(&self) -> f64 {
        self.inner.obv()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Rolling population variance (O(1) per update). Matches `py_variance`; `stdev` matches `py_stdev`.
///
/// `update(x)` returns the variance.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "RollingVariance")]
pub struct PyRollingVariance {
    inner: crate::statistics::RollingVariance,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyRollingVariance {
    #[new]
    #[pyo3(signature = (period=20))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::statistics::RollingVariance::new_checked(period)?,
        })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn stdev(&self) -> f64 {
        self.inner.stdev()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Rolling median. Matches `py_median`.
///
/// `update(x)` returns the median.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "RollingMedian")]
pub struct PyRollingMedian {
    inner: crate::statistics::RollingMedian,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyRollingMedian {
    #[new]
    #[pyo3(signature = (period=3))]
    pub fn new(period: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::statistics::RollingMedian::new_checked(period)?,
        })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[cfg(feature = "python")]
/// Rolling mode (centre of the fullest of `bins` equal-width bins). Matches `py_mode`.
///
/// `update(x)` returns the mode.
///
/// Raises:
///     ValueError: If a parameter is out of range (for example a length of 0).
#[pyclass(module = "taflow", name = "RollingMode")]
pub struct PyRollingMode {
    inner: crate::statistics::RollingMode,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyRollingMode {
    #[new]
    #[pyo3(signature = (period=20, bins=10))]
    pub fn new(period: usize, bins: usize) -> PyResult<Self> {
        Ok(Self {
            inner: crate::statistics::RollingMode::new_checked(period, bins)?,
        })
    }
    pub fn update(&mut self, val: f64) -> f64 {
        self.inner.update_raw(val)
    }
    #[getter]
    pub fn value(&self) -> f64 {
        self.inner.value()
    }
    #[getter]
    pub fn initialized(&self) -> bool {
        self.inner.initialized()
    }
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

// ----------------- PyO3 Module Registration -----------------

#[cfg(feature = "python")]
pub fn register_python_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Core Bar Class
    m.add_class::<PyBar>()?;

    // Streaming Classes
    m.add_class::<PySMA>()?;
    m.add_class::<PyEMA>()?;
    m.add_class::<PyWMA>()?;
    m.add_class::<PyHMA>()?;
    m.add_class::<PyALMA>()?;
    m.add_class::<PyKAMA>()?;
    m.add_class::<PyRSI>()?;
    m.add_class::<PyMACD>()?;
    m.add_class::<PyBollingerBands>()?;
    m.add_class::<PyATR>()?;
    m.add_class::<PySupertrend>()?;
    m.add_class::<PyStochastic>()?;
    m.add_class::<PyADX>()?;
    m.add_class::<PyOBV>()?;

    // Additional streaming indicators
    m.add_class::<PyDEMA>()?;
    m.add_class::<PyTEMA>()?;
    m.add_class::<PyZLEMA>()?;
    m.add_class::<PyMcGinleyDynamic>()?;
    m.add_class::<PySuperSmoother>()?;
    m.add_class::<PyCRSI>()?;
    m.add_class::<PyCHOP>()?;
    m.add_class::<PyIctDisplacement>()?;
    m.add_class::<PyWilliamsR>()?;
    m.add_class::<PyCCI>()?;
    m.add_class::<PyROC>()?;
    m.add_class::<PyMFI>()?;
    m.add_class::<PyCMF>()?;
    m.add_class::<PyVWAP>()?;
    m.add_class::<PyKeltnerChannel>()?;
    m.add_class::<PyDonchianChannel>()?;
    m.add_class::<PyKST>()?;
    m.add_class::<PyRVI>()?;
    m.add_class::<PySTC>()?;
    m.add_class::<PyFastStochastic>()?;
    m.add_class::<PyStochRSI>()?;
    m.add_class::<PyTRIX>()?;
    m.add_class::<PyTSI>()?;
    m.add_class::<PyUltimateOscillator>()?;
    m.add_class::<PyVortex>()?;
    m.add_class::<PyRVIVolatility>()?;
    m.add_class::<PyDirectionalMovement>()?;
    m.add_class::<PyADXR>()?;
    m.add_class::<PyMedianBands>()?;
    m.add_class::<PyRWI>()?;
    m.add_class::<PyKVO>()?;
    m.add_class::<PyNVI>()?;
    m.add_class::<PyPVI>()?;
    m.add_class::<PySmoothedOBV>()?;
    m.add_class::<PyRollingVariance>()?;
    m.add_class::<PyRollingMedian>()?;
    m.add_class::<PyRollingMode>()?;

    // Batch Functions
    m.add_function(wrap_pyfunction!(py_sma, m)?)?;
    m.add_function(wrap_pyfunction!(py_ema, m)?)?;
    m.add_function(wrap_pyfunction!(py_ema_alpha, m)?)?;
    m.add_function(wrap_pyfunction!(py_wma, m)?)?;
    m.add_function(wrap_pyfunction!(py_hma, m)?)?;
    m.add_function(wrap_pyfunction!(py_alma, m)?)?;
    m.add_function(wrap_pyfunction!(py_rsi, m)?)?;
    m.add_function(wrap_pyfunction!(py_macd, m)?)?;
    m.add_function(wrap_pyfunction!(py_bollinger_bands, m)?)?;
    m.add_function(wrap_pyfunction!(py_atr, m)?)?;
    m.add_function(wrap_pyfunction!(py_supertrend, m)?)?;
    m.add_function(wrap_pyfunction!(py_obv, m)?)?;
    m.add_function(wrap_pyfunction!(py_cci, m)?)?;
    m.add_function(wrap_pyfunction!(py_adx, m)?)?;
    m.add_function(wrap_pyfunction!(py_crossover, m)?)?;
    m.add_function(wrap_pyfunction!(py_crossunder, m)?)?;

    // Extended vectorized functions
    ta_batch::register_batch_functions(m)?;

    // Indicators ported from mihakralj/pinescript (MIT)
    extra::register(m)?;

    // Robust z-score, expanding range, slope sign
    robust::register(m)?;

    // Streaming classes for indicators that only had batch functions
    streams::register(m)?;

    // catalog(), parameter sweeps
    catalog::register(m)?;
    m.add("GIL_RELEASE_MIN_LEN", GIL_RELEASE_MIN_LEN)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    Ok(())
}
