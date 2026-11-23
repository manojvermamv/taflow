//! Pivot level formulas: one struct per style, computed from one period's prices.

/// Camarilla pivot levels from one period's high, low and close.
///
/// `p = (high + low + close) / 3`; the four resistances and supports sit at
/// `close +- range * f / 12` with `range = high - low` and `f` = 1.0833, 1.1666, 1.25 and
/// 1.5 for levels 1 to 4.
///
/// Ported from mihakralj/pinescript (MIT), indicator `pivotcam`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CamarillaPivotLevels {
    /// Classic pivot point `(high + low + close) / 3`.
    pub p: f64,
    /// Resistance 1: `close + range * 1.0833 / 12`.
    pub r1: f64,
    /// Support 1: `close - range * 1.0833 / 12`.
    pub s1: f64,
    /// Resistance 2: `close + range * 1.1666 / 12`.
    pub r2: f64,
    /// Support 2: `close - range * 1.1666 / 12`.
    pub s2: f64,
    /// Resistance 3: `close + range * 1.25 / 12`.
    pub r3: f64,
    /// Support 3: `close - range * 1.25 / 12`.
    pub s3: f64,
    /// Resistance 4: `close + range * 1.5 / 12`.
    pub r4: f64,
    /// Support 4: `close - range * 1.5 / 12`.
    pub s4: f64,
}

impl CamarillaPivotLevels {
    /// Computes the levels from one period's high, low and close.
    pub fn compute(high: f64, low: f64, close: f64) -> Self {
        let range = high - low;
        Self {
            p: (high + low + close) / 3.0,
            r1: close + (range * 1.0833) / 12.0,
            s1: close - (range * 1.0833) / 12.0,
            r2: close + (range * 1.1666) / 12.0,
            s2: close - (range * 1.1666) / 12.0,
            r3: close + (range * 1.25) / 12.0,
            s3: close - (range * 1.25) / 12.0,
            r4: close + (range * 1.5) / 12.0,
            s4: close - (range * 1.5) / 12.0,
        }
    }
}

/// DeMark pivot levels from one period's open, high, low and close.
///
/// `x = high + 2 * low + close` if the period closed below its open,
/// `2 * high + low + close` if above, else `high + low + 2 * close`; then `p = x / 4`,
/// `r1 = x / 2 - low` and `s1 = x / 2 - high`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `pivotdem`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemarkPivotLevels {
    /// Pivot point `x / 4`.
    pub p: f64,
    /// Resistance `x / 2 - low`.
    pub r1: f64,
    /// Support `x / 2 - high`.
    pub s1: f64,
}

impl DemarkPivotLevels {
    /// Computes the levels from one period's open, high, low and close.
    pub fn compute(open: f64, high: f64, low: f64, close: f64) -> Self {
        let x = if close < open {
            high + 2.0 * low + close
        } else if close > open {
            2.0 * high + low + close
        } else {
            high + low + 2.0 * close
        };
        Self { p: x / 4.0, r1: x / 2.0 - low, s1: x / 2.0 - high }
    }
}

/// Woodie pivot levels from one period's high, low and close.
///
/// `p = (high + low + 2 * close) / 4` (the close counts twice); the supports and
/// resistances follow the classic steps around it: `r1 = 2p - low`, `s1 = 2p - high`,
/// `r2 = p + range`, `s2 = p - range`, `r3 = high + 2 (p - low)`, `s3 = low - 2 (high - p)`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `pivotwood`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WoodiePivotLevels {
    /// Pivot point `(high + low + 2 * close) / 4`.
    pub p: f64,
    /// Resistance 1: `2p - low`.
    pub r1: f64,
    /// Support 1: `2p - high`.
    pub s1: f64,
    /// Resistance 2: `p + (high - low)`.
    pub r2: f64,
    /// Support 2: `p - (high - low)`.
    pub s2: f64,
    /// Resistance 3: `high + 2 (p - low)`.
    pub r3: f64,
    /// Support 3: `low - 2 (high - p)`.
    pub s3: f64,
}

impl WoodiePivotLevels {
    /// Computes the levels from one period's high, low and close.
    pub fn compute(high: f64, low: f64, close: f64) -> Self {
        let p = (high + low + 2.0 * close) / 4.0;
        let span = high - low;
        Self {
            p,
            r1: 2.0 * p - low,
            s1: 2.0 * p - high,
            r2: p + span,
            s2: p - span,
            r3: high + 2.0 * (p - low),
            s3: low - 2.0 * (high - p),
        }
    }
}

/// Extended classic pivot levels from one period's high, low and close: the classic
/// pivot and levels 1 to 3, plus a fourth and fifth step.
///
/// `p = (high + low + close) / 3`, `r1 = 2p - low`, `s1 = 2p - high`, `r2 = p + range`,
/// `s2 = p - range`, and for `k` = 2, 3, 4 (levels 3, 4, 5): `r = high + k (p - low)` and
/// `s = low - k (high - p)`.
///
/// Ported from mihakralj/pinescript (MIT), indicator `pivotext`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtendedPivotLevels {
    /// Pivot point `(high + low + close) / 3`.
    pub p: f64,
    /// Resistance 1: `2p - low`.
    pub r1: f64,
    /// Support 1: `2p - high`.
    pub s1: f64,
    /// Resistance 2: `p + (high - low)`.
    pub r2: f64,
    /// Support 2: `p - (high - low)`.
    pub s2: f64,
    /// Resistance 3: `high + 2 (p - low)`.
    pub r3: f64,
    /// Support 3: `low - 2 (high - p)`.
    pub s3: f64,
    /// Resistance 4: `high + 3 (p - low)`.
    pub r4: f64,
    /// Support 4: `low - 3 (high - p)`.
    pub s4: f64,
    /// Resistance 5: `high + 4 (p - low)`.
    pub r5: f64,
    /// Support 5: `low - 4 (high - p)`.
    pub s5: f64,
}

impl ExtendedPivotLevels {
    /// Computes the levels from one period's high, low and close.
    pub fn compute(high: f64, low: f64, close: f64) -> Self {
        let p = (high + low + close) / 3.0;
        let span = high - low;
        Self {
            p,
            r1: 2.0 * p - low,
            s1: 2.0 * p - high,
            r2: p + span,
            s2: p - span,
            r3: high + 2.0 * (p - low),
            s3: low - 2.0 * (high - p),
            r4: high + 3.0 * (p - low),
            s4: low - 3.0 * (high - p),
            r5: high + 4.0 * (p - low),
            s5: low - 4.0 * (high - p),
        }
    }
}
