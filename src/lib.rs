//! # taflow: Standalone High-Performance Technical Analysis & Quantitative Indicators
//!
//! A pluggable, zero-framework-lock-in technical analysis and quantitative finance library
//! engineered in Rust for high-throughput live trading engines, backtesting, and quantitative research.
//!
//! ## Architecture & Core Highlights
//! - **Dual-Mode Engine:**
//!   1. **Streaming / Online O(1):** Stateful ring-buffered indicators (`SMA`, `EMA`, `RSI`, `Supertrend`, `MACD`, `ATR`, etc.) updating bar-by-bar or tick-by-tick with constant memory and numerical drift prevention.
//!   2. **Batch / Vectorized:** Slice functions (`compute_slice`, `compute_bars`, [`Batch`]) that run the same pure-Rust code as the streaming structs.
//! - **Uniform lifecycle traits:** [`Indicator`], [`MovingAverage`], [`ValueIndicator`], and [`BarIndicator`].
//! - **Usage:**
//!   - Rust: `[dependencies] taflow = { path = "..." }`
//!   - Python: `import taflow` (PyO3/NumPy bindings, built with maturin).
//!
//! ## Constructors
//! - `new_checked(..)` is the strict constructor every parameterised indicator has. It
//!   returns [`IndicatorError`] for invalid input and never substitutes a value.
//! - `new(..)` keeps each type's historical shape: either it panics on invalid input
//!   (documented under `# Panics`), or it returns a `Result` and may apply documented
//!   fallbacks (under `# Fallbacks`).
//! - `Default` (and `DEFAULT_*` constants) exist where a textbook setting exists, such as
//!   RSI 14, Bollinger 20 / 2.0 and MACD 12 / 26 / 9. Plain moving averages have none.
//!
//! ```
//! use taflow::{IndicatorError, ValueIndicator, DEMA, RSI};
//!
//! let rsi = RSI::default(); // RSI(14)
//! assert_eq!(RSI::DEFAULT_PERIOD, 14);
//! assert!(RSI::new_checked(0).is_err()); // strict: error instead of panic
//!
//! let mut dema = DEMA::new_checked(10)?;
//! dema.update_raw(101.5);
//! # let _ = rsi;
//! # Ok::<(), IndicatorError>(())
//! ```

pub mod average;
pub mod channels;
pub mod core;
pub mod cycles;
pub mod metrics;
pub mod filters;
pub mod helpers;
pub mod ict;
pub mod momentum;
pub mod numerics;
pub mod oscillators;
pub mod reversals;
pub mod statistics;
pub mod batch;
pub mod sweep;
pub mod trend;
pub mod volatility;
pub mod volume;

#[cfg(feature = "python")]
pub mod python;

/// Runs every ```rust block in README.md as a doc test (`cargo test` only), so the
/// README examples cannot drift away from the real API.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

/// Old name of [`metrics`], kept so existing `taflow::errors::...` paths still compile.
#[doc(hidden)]
pub use crate::metrics as errors;

// Re-export common traits and types at crate root
pub use crate::core::ring_buffer::RingBuffer;
pub use crate::core::traits::{BarIndicator, Indicator, MovingAverage, ValueIndicator};
pub use crate::core::types::{Bar, IndicatorError, IndicatorResult, PriceType, Quote, Trade};

// Re-export major indicators directly at crate root
pub use crate::average::{
    ArnaudLegouxMovingAverage, BesselWeightedMovingAverage, BlackmanMovingAverage, Decycler,
    DoubleExponentialMovingAverage, EhlersDecycler, EmaSeed, ExponentialMovingAverage,
    FibonacciWeightedMovingAverage, FirMovingAverage, HammingMovingAverage, HannMovingAverage,
    HendersonMovingAverage, HullMovingAverage, KaiserMovingAverage, KaufmanAdaptiveMovingAverage,
    LanczosMovingAverage, LeastSquaresMovingAverage, McGinleyDynamic, ParzenMovingAverage,
    PascalWeightedMovingAverage, RunningMovingAverage, SimpleMovingAverage,
    SineWeightedMovingAverage, Spencer15MovingAverage, SymmetricWeightedMovingAverage,
    TillsonT3MovingAverage, TripleExponentialMovingAverage, TukeyMovingAverage,
    VolumeWeightedAveragePrice, WeightedMovingAverage, ZeroLagExponentialMovingAverage, ZScore,
    ALMA, BLMA, BWMA, DEMA, EMA, FWMA, HAMMA, HANMA, HEND, HMA, KAISER, KAMA, LANCZOS, LSMA,
    PARZEN, PWMA, RMA, SINEMA, SMA, SP15, SWMA, T3, TEMA, VWAP, WMA, ZLEMA,
};
pub use crate::channels::{AccelerationBands, MovingAverageEnvelope, StarcBands, ACCBANDS, Envelope, STARC};
pub use crate::cycles::{CenterOfGravity, EvenBetterSinewave, CG, EBSW};
pub use crate::metrics::{MeanAbsoluteError, RootMeanSquaredError, MAE, RMSE};
pub use crate::filters::{
    Butterworth, EhlersButterworth2Pole, EhlersLaguerreFilter, EhlersSuperSmoother, Kalman,
    KalmanFilter, Laguerre, SSF,
};
pub use crate::helpers::{
    average_price, avgprice_slice, crossover, crossover_slice, crossunder, crossunder_slice,
    highest_slice, lowest_slice, median_price, medprice_slice, true_range_slice, typical_price,
    typprice_slice, weighted_close_price, wclprice_slice, PivotPoints,
};
pub use crate::ict::{FairValueGapInfo, IctDisplacementCandles, IctFairValueGap, FVG};
pub use crate::momentum::{
    CommodityChannelIndex, MovingAverageConvergenceDivergence, RateOfChange, RelativeStrengthIndex, RsiOptions,
    StochasticOscillator, WilliamsR, CCI, MACD, ROC, RSI, STOCH, WillR,
};
pub use crate::numerics::{Change, MinMax, MinMaxNormalization, PercentRank};
pub use crate::oscillators::{
    AcceleratorOscillator, AwesomeOscillator, ConnorsRsi, Coppock, CoppockCurve, FisherTransform,
    AbsolutePriceOscillator, BalanceOfPower, ChandeMomentumOscillator, DetrendedPriceOscillator,
    ElderRay, KnowSureThing, PercentagePriceOscillator, RelativeVigorIndex, AC, AO, APO, BOP, CMO,
    CRSI, DPO, KST, PPO, RVI, STC,
};
pub use crate::reversals::{ClassicPivotLevels, FibonacciPivotLevels, Fractals, WilliamsFractals};
pub use crate::statistics::{
    rolling_beta_slice, rolling_correlation_slice, rolling_median_slice, rolling_mode_slice,
    rolling_stdev_slice, rolling_variance_slice, Correlation, LinearRegression, Correl, LinReg,
};
pub use crate::batch::Batch;
pub use crate::trend::{
    adxr_slice, dx_slice, minus_dm_slice, plus_dm_slice, Alligator, Aroon, AroonOscillator,
    AverageDirectionalIndex, ChandeKrollStop, ChandelierExit, DirectionalMovementIndex,
    FractalAdaptiveMovingAverage, GatorOscillator, IchimokuKinkoHyo, ParabolicSar,
    VariableIndexDynamicAverage, VolumeWeightedMovingAverage, ADX, DMI, FRAMA, Ichimoku, PSAR,
    VIDYA, VWMA,
};
pub use crate::volatility::{
    bbands_bandwidth_slice, bbands_percent_b_slice, AtrOptions, AverageTrueRange, BollingerBands,
    ChaikinVolatility, ChoppinessIndex, DonchianChannel, HistoricalVolatility, KeltnerChannel,
    MassIndex, ParkinsonVolatility, Supertrend, UlcerIndex, ATR, BB,
    CHOP, DC, HV, KC, PV, UI,
};
pub use crate::volume::{
    AccumulationDistributionLine, ChaikinMoneyFlow, ChaikinOscillator, EaseOfMovement, ForceIndex,
    MoneyFlowIndex, OnBalanceVolume, RelativeVolume, VolumeOscillator,
    VolumePriceTrend, VolumeRateOfChange, ADL, CMF, CHO, EFI, EOM, MFI, OBV,
    RVOL, VOLOSC, VPT, VROC,
};

// Streaming versions of indicators that used to be batch-only.
pub use crate::oscillators::{
    FastStochastic, RelativeVolatilityIndex, SchaffTrendCycle, StochasticRsi, TrueStrengthIndex,
    Trix, UltimateOscillator, VortexIndicator, RVOLI, STOCHF, STOCHRSI, TRIX, TSI, UO, VI,
};
pub use crate::statistics::{
    ExpandingRange, QuartileMethod, RobustZScore, RollingMedian, RollingMode, RollingVariance, MEDIAN,
    MODE, VAR,
};
pub use crate::trend::{AverageDirectionalMovementRating, DirectionalMovement, ADXR, DX};
pub use crate::volatility::{MedianBands, RandomWalkIndex, RWI};
pub use crate::volume::{
    KlingerVolumeOscillator, NegativeVolumeIndex, ObvSmoothing, PositiveVolumeIndex,
    SmoothedOnBalanceVolume, KVO, NVI, PVI,
};

// Indicators ported from mihakralj/pinescript (MIT). Each family module is re-exported
// whole. The compiler warns when two of these globs export the same name, but a name that
// matches an explicit `pub use` above is hidden silently: grep before adding a public name.
pub use crate::average::fir_extra::*;
pub use crate::average::iir_extra::*;
pub use crate::channels::extra::*;
pub use crate::cycles::extra::*;
pub use crate::filters::extra::*;
pub use crate::helpers::extra::*;
pub use crate::metrics::extra::*;
pub use crate::numerics::extra::*;
pub use crate::oscillators::extra::*;
pub use crate::reversals::extra::*;
pub use crate::statistics::extra::*;
pub use crate::trend::extra::*;
pub use crate::volatility::extra::*;
pub use crate::volume::extra::*;

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn taflow(m: &Bound<'_, PyModule>) -> PyResult<()> {
    python::register_python_module(m)
}
