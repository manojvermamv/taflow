pub mod cci;
pub mod macd;
pub mod roc;
pub mod rsi;
pub mod stochastics;
pub mod williams_r;

pub use cci::CommodityChannelIndex;
pub use macd::MovingAverageConvergenceDivergence;
pub use roc::RateOfChange;
pub use rsi::{RelativeStrengthIndex, RsiOptions};
pub use stochastics::StochasticOscillator;
pub use williams_r::WilliamsR;

// Convenient aliases
pub type RSI = RelativeStrengthIndex;
pub type MACD = MovingAverageConvergenceDivergence;
pub type STOCH = StochasticOscillator;
pub type CCI = CommodityChannelIndex;
pub type ROC = RateOfChange;
pub type WillR = WilliamsR;
