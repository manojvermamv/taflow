use std::fmt::Debug;
use crate::core::types::Bar;

/// Base lifecycle trait shared by all streaming indicators.
pub trait Indicator: Debug + Send + Sync {
    /// Returns the descriptive name of the indicator.
    fn name(&self) -> &str;

    /// Returns true if the indicator has received enough inputs to produce valid output.
    fn initialized(&self) -> bool;

    /// Returns true if the indicator has received any input.
    fn has_inputs(&self) -> bool;

    /// Resets the internal state of the indicator back to zero.
    fn reset(&mut self);
}

/// Single-value streaming indicator trait (e.g. SMA, EMA, RSI, ATR)
pub trait ValueIndicator: Indicator {
    /// Current calculated value of the indicator.
    fn value(&self) -> f64;

    /// Feeds a new numeric value and returns the updated indicator value.
    fn update_raw(&mut self, value: f64) -> f64;
}

/// Bar-driven streaming indicator trait (e.g. Ichimoku, Supertrend, ATR, MFI, PSAR)
pub trait BarIndicator: Indicator {
    /// Updates indicator state from a new OHLCV Bar.
    fn update_bar(&mut self, bar: &Bar);
}

/// Moving-average trait extending `ValueIndicator` with period and count.
pub trait MovingAverage: ValueIndicator {
    /// Window lookback period.
    fn period(&self) -> usize;

    /// Number of observations processed so far.
    fn count(&self) -> usize;
}
