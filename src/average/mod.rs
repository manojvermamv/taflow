pub mod alma;
pub mod ema;
pub mod fir;
pub mod hma;
pub mod iir;
pub mod kama;
pub mod rma;
pub mod sma;
pub mod vwap;
pub mod wma;
pub mod zscore;

pub use alma::ArnaudLegouxMovingAverage;
pub use ema::{EmaSeed, ExponentialMovingAverage};
pub use hma::HullMovingAverage;
pub use kama::KaufmanAdaptiveMovingAverage;
pub use rma::RunningMovingAverage;
pub use sma::SimpleMovingAverage;
pub use vwap::VolumeWeightedAveragePrice;
pub use wma::WeightedMovingAverage;
pub use zscore::ZScore;

// FIR re-exports
pub use fir::{
    bessel_weights, blackman_weights, fibonacci_weights, gaussian_weights, hamming_weights,
    hann_weights, henderson_weights, kaiser_weights, lanczos_weights, least_squares_weights,
    linear_weights, parzen_weights, pascal_weights, sine_weights, symmetric_triangular_weights,
    tukey_weights, BesselWeightedMovingAverage, BlackmanMovingAverage, FibonacciWeightedMovingAverage,
    FirMovingAverage, HammingMovingAverage, HannMovingAverage, HendersonMovingAverage,
    KaiserMovingAverage, LanczosMovingAverage, LeastSquaresMovingAverage, ParzenMovingAverage,
    PascalWeightedMovingAverage, SineWeightedMovingAverage, Spencer15MovingAverage,
    SymmetricWeightedMovingAverage, TukeyMovingAverage, BLMA, BWMA, FWMA, HAMMA, HANMA, HEND,
    KAISER, LANCZOS, LSMA, PARZEN, PWMA, SINEMA, SP15, SWMA,
};

// IIR re-exports
pub use iir::{
    Decycler, DoubleExponentialMovingAverage, EhlersDecycler, McGinleyDynamic,
    TillsonT3MovingAverage, TripleExponentialMovingAverage, ZeroLagExponentialMovingAverage, DEMA,
    T3, TEMA, ZLEMA,
};

// Convenient aliases
pub type SMA = SimpleMovingAverage;
pub type EMA = ExponentialMovingAverage;
pub type WMA = WeightedMovingAverage;
pub type HMA = HullMovingAverage;
pub type ALMA = ArnaudLegouxMovingAverage;
pub type KAMA = KaufmanAdaptiveMovingAverage;
pub type RMA = RunningMovingAverage;
pub type VWAP = VolumeWeightedAveragePrice;

// Indicators ported from mihakralj/pinescript (MIT).
pub mod iir_extra;
pub use iir_extra::*;

// Indicators ported from mihakralj/pinescript (MIT).
pub mod fir_extra;
pub use fir_extra::*;
