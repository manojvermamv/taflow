use std::fmt::Display;
use thiserror::Error;

#[derive(Error, Debug, Clone, PartialEq)]
pub enum IndicatorError {
    #[error("Invalid period: {period}, must be > 0 and <= {max}")]
    InvalidPeriod { period: usize, max: usize },

    #[error("Invalid parameter: {name} = {value}: {reason}")]
    InvalidParameter {
        name: &'static str,
        value: f64,
        reason: &'static str,
    },

    #[error("Not enough data points: have {have}, require {require}")]
    NotEnoughData { have: usize, require: usize },

    #[error("Input slice lengths must match: {expected} != {actual}")]
    MismatchedLength { expected: usize, actual: usize },

    #[error("Calculation error: {0}")]
    CalculationError(String),
}

pub type IndicatorResult<T> = Result<T, IndicatorError>;

/// Price source extractor type
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum PriceType {
    Open,
    High,
    Low,
    #[default]
    Close,
    Median,   // (High + Low) / 2
    Typical,  // (High + Low + Close) / 3
    Weighted, // (High + Low + 2 * Close) / 4
    Average,  // (Open + High + Low + Close) / 4
}

impl PriceType {
    #[inline]
    pub fn extract(&self, bar: &Bar) -> f64 {
        match self {
            Self::Open => bar.open,
            Self::High => bar.high,
            Self::Low => bar.low,
            Self::Close => bar.close,
            Self::Median => (bar.high + bar.low) * 0.5,
            Self::Typical => (bar.high + bar.low + bar.close) / 3.0,
            Self::Weighted => (bar.high + bar.low + 2.0 * bar.close) * 0.25,
            Self::Average => (bar.open + bar.high + bar.low + bar.close) * 0.25,
        }
    }
}

/// Standard OHLCV Bar data structure for all indicators
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct Bar {
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
    /// Bar time in **seconds** since 1970-01-01 00:00 UTC (not milliseconds).
    ///
    /// Only session- and calendar-based indicators read it (for example the session VWAP
    /// bands, TWAP, period pivots, lunar and solar cycles); all others ignore it.
    /// [`Bar::new`] sets it to 0.
    pub ts: u64,
}

impl Bar {
    #[inline]
    pub fn new(open: f64, high: f64, low: f64, close: f64, volume: f64) -> Self {
        Self {
            open,
            high,
            low,
            close,
            volume,
            ts: 0,
        }
    }

    #[inline]
    pub fn with_ts(open: f64, high: f64, low: f64, close: f64, volume: f64, ts: u64) -> Self {
        Self {
            open,
            high,
            low,
            close,
            volume,
            ts,
        }
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.open.is_finite()
            && self.high.is_finite()
            && self.low.is_finite()
            && self.close.is_finite()
            && self.volume.is_finite()
            && self.high >= self.low
    }

    #[inline]
    pub fn hl2(&self) -> f64 {
        (self.high + self.low) * 0.5
    }

    #[inline]
    pub fn hlc3(&self) -> f64 {
        (self.high + self.low + self.close) / 3.0
    }

    #[inline]
    pub fn ohlc4(&self) -> f64 {
        (self.open + self.high + self.low + self.close) * 0.25
    }

    #[inline]
    pub fn tr(&self, prev_close: Option<f64>) -> f64 {
        let hl = self.high - self.low;
        if let Some(pc) = prev_close {
            hl.max((self.high - pc).abs()).max((self.low - pc).abs())
        } else {
            hl
        }
    }
}

impl Display for Bar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Bar(O={:.4}, H={:.4}, L={:.4}, C={:.4}, V={:.2})",
            self.open, self.high, self.low, self.close, self.volume
        )
    }
}

/// Tick Quote data structure
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct Quote {
    pub bid: f64,
    pub ask: f64,
    pub bid_size: f64,
    pub ask_size: f64,
    pub ts: u64,
}

impl Quote {
    #[inline]
    pub fn mid(&self) -> f64 {
        (self.bid + self.ask) * 0.5
    }

    #[inline]
    pub fn spread(&self) -> f64 {
        self.ask - self.bid
    }
}

/// Trade data structure
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub struct Trade {
    pub price: f64,
    pub size: f64,
    pub ts: u64,
}

#[cfg(feature = "python")]
impl From<IndicatorError> for pyo3::PyErr {
    /// Every indicator error surfaces in Python as `ValueError` with the same message.
    fn from(e: IndicatorError) -> Self {
        pyo3::exceptions::PyValueError::new_err(e.to_string())
    }
}
