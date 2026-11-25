pub mod advanced;
pub mod atr;
pub mod bb;
pub mod dc;
pub mod kc;
pub mod range;
pub mod supertrend;

pub use advanced::{
    ChoppinessIndex, HistoricalVolatility, ParkinsonVolatility, UlcerIndex, CHOP, HV, PV, UI,
};
pub use atr::{AtrOptions, AverageTrueRange};
pub use bb::BollingerBands;
pub use dc::DonchianChannel;
pub use kc::KeltnerChannel;
pub use range::*;
pub use supertrend::Supertrend;

// Convenient aliases
pub type ATR = AverageTrueRange;
pub type BB = BollingerBands;
pub type KC = KeltnerChannel;
pub type DC = DonchianChannel;

// Indicators ported from mihakralj/pinescript (MIT).
pub mod extra;
pub use extra::*;
