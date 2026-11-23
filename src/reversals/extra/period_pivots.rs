use std::fmt::Display;

use super::pivot_levels::{CamarillaPivotLevels, DemarkPivotLevels, ExtendedPivotLevels, WoodiePivotLevels};
use crate::core::calendar::{day_index, week_index, year_month};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::reversals::{ClassicPivotLevels, FibonacciPivotLevels};

/// The pivot formula used by [`PeriodPivotPoints`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PivotStyle {
    /// Classic floor pivots ([`ClassicPivotLevels`]): `pp`, `r1..r3`, `s1..s3`.
    Classic,
    /// Fibonacci pivots ([`FibonacciPivotLevels`]): `pp`, `r1..r3`, `s1..s3`.
    Fibonacci,
    /// Camarilla pivots ([`CamarillaPivotLevels`]): `pp`, `r1..r4`, `s1..s4`.
    Camarilla,
    /// DeMark pivots ([`DemarkPivotLevels`]): `pp`, `r1`, `s1`.
    DeMark,
    /// Woodie pivots ([`WoodiePivotLevels`]): `pp`, `r1..r3`, `s1..s3`.
    Woodie,
    /// Extended classic pivots ([`ExtendedPivotLevels`]): `pp`, `r1..r5`, `s1..s5`.
    Extended,
}

impl Display for PivotStyle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Classic => "Classic",
            Self::Fibonacci => "Fibonacci",
            Self::Camarilla => "Camarilla",
            Self::DeMark => "DeMark",
            Self::Woodie => "Woodie",
            Self::Extended => "Extended",
        })
    }
}

/// The period whose prices feed [`PeriodPivotPoints`], in UTC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PivotTimeframe {
    /// Calendar days (UTC).
    Daily,
    /// Weeks starting on Monday 00:00 UTC.
    Weekly,
    /// Calendar months (UTC).
    Monthly,
}

impl Display for PivotTimeframe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Daily => "D",
            Self::Weekly => "W",
            Self::Monthly => "M",
        })
    }
}

/// Number of level slots in [`PeriodPivotPoints::levels`].
const SLOTS: usize = 11;

/// Pivot points from the previous completed day, week or month (PERIODPIVOTS).
///
/// The bars are grouped into periods by [`Bar::ts`](crate::core::types::Bar::ts) in UTC
/// seconds ([`PivotTimeframe`]). Each bar reads the levels of the [`PivotStyle`] computed
/// from the last completed period: its open (the first bar's open), its high and low, and
/// its close (the last bar's close). The levels are NaN until one period has completed, and
/// stay constant through each period. Outputs a style does not have are NaN.
///
/// The six styles match the `pivot` (Classic), `pivotfib` (Fibonacci), `pivotcam`
/// (Camarilla), `pivotdem` (DeMark), `pivotwood` (Woodie) and `pivotext` (Extended)
/// indicators of the same sources.
///
/// A bar whose open, high, low or close is not finite is skipped.
///
/// Ported from mihakralj/pinescript (MIT), indicator `pivotcam` (and `pivot`, `pivotfib`,
/// `pivotdem`, `pivotwood`, `pivotext`).
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct PeriodPivotPoints {
    style: PivotStyle,
    timeframe: PivotTimeframe,
    started: bool,
    key: i64,
    /// Open, high, low, close of the period being built.
    cur: [f64; 4],
    levels: [f64; SLOTS],
    count: usize,
}

/// Short name for [`PeriodPivotPoints`].
pub type PERIODPIVOTS = PeriodPivotPoints;

impl PeriodPivotPoints {
    /// Names of the outputs in the order of [`Self::levels`] and [`Self::compute_bars`].
    pub const LEVEL_NAMES: [&'static str; SLOTS] = ["pp", "r1", "r2", "r3", "r4", "r5", "s1", "s2", "s3", "s4", "s5"];

    /// Creates the indicator. Every style and timeframe is valid, so this never fails; the
    /// `Result` keeps the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked(style: PivotStyle, timeframe: PivotTimeframe) -> IndicatorResult<Self> {
        Ok(Self { style, timeframe, started: false, key: 0, cur: [f64::NAN; 4], levels: [f64::NAN; SLOTS], count: 0 })
    }

    /// The pivot formula.
    pub fn style(&self) -> PivotStyle {
        self.style
    }

    /// The period length.
    pub fn timeframe(&self) -> PivotTimeframe {
        self.timeframe
    }

    /// All levels in the order of [`Self::LEVEL_NAMES`]: `pp, r1..r5, s1..s5`.
    pub fn levels(&self) -> [f64; SLOTS] {
        self.levels
    }

    /// The pivot point (the main output).
    pub fn value(&self) -> f64 {
        self.levels[0]
    }

    /// The pivot point.
    pub fn pp(&self) -> f64 {
        self.levels[0]
    }

    /// Resistance 1.
    pub fn r1(&self) -> f64 {
        self.levels[1]
    }

    /// Resistance 2 (NaN for DeMark).
    pub fn r2(&self) -> f64 {
        self.levels[2]
    }

    /// Resistance 3 (NaN for DeMark).
    pub fn r3(&self) -> f64 {
        self.levels[3]
    }

    /// Resistance 4 (Camarilla and Extended only, else NaN).
    pub fn r4(&self) -> f64 {
        self.levels[4]
    }

    /// Resistance 5 (Extended only, else NaN).
    pub fn r5(&self) -> f64 {
        self.levels[5]
    }

    /// Support 1.
    pub fn s1(&self) -> f64 {
        self.levels[6]
    }

    /// Support 2 (NaN for DeMark).
    pub fn s2(&self) -> f64 {
        self.levels[7]
    }

    /// Support 3 (NaN for DeMark).
    pub fn s3(&self) -> f64 {
        self.levels[8]
    }

    /// Support 4 (Camarilla and Extended only, else NaN).
    pub fn s4(&self) -> f64 {
        self.levels[9]
    }

    /// Support 5 (Extended only, else NaN).
    pub fn s5(&self) -> f64 {
        self.levels[10]
    }

    /// Batch version: one column per level in the order of [`Self::LEVEL_NAMES`]
    /// (`pp, r1..r5, s1..s5`), one value per bar. A bar with a non-finite open, high, low or
    /// close gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// None; the `Result` keeps the batch functions uniform.
    pub fn compute_bars(bars: &[Bar], style: PivotStyle, timeframe: PivotTimeframe) -> IndicatorResult<[Vec<f64>; SLOTS]> {
        let mut ind = Self::new_checked(style, timeframe)?;
        let mut cols: [Vec<f64>; SLOTS] = std::array::from_fn(|_| Vec::with_capacity(bars.len()));
        for b in bars {
            let row = if Self::usable(b) {
                ind.update_bar(b);
                ind.levels
            } else {
                [f64::NAN; SLOTS]
            };
            for (c, v) in cols.iter_mut().zip(row) {
                c.push(v);
            }
        }
        Ok(cols)
    }

    fn usable(bar: &Bar) -> bool {
        bar.open.is_finite() && bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
    }

    fn period_key(&self, ts: u64) -> i64 {
        let day = day_index(ts as i64);
        match self.timeframe {
            PivotTimeframe::Daily => day,
            PivotTimeframe::Weekly => week_index(day),
            PivotTimeframe::Monthly => {
                let (y, m) = year_month(day);
                y * 12 + m
            }
        }
    }

    fn compute_levels(&self, [o, h, l, c]: [f64; 4]) -> [f64; SLOTS] {
        let n = f64::NAN;
        match self.style {
            PivotStyle::Classic => {
                let v = ClassicPivotLevels::compute(h, l, c);
                [v.p, v.r1, v.r2, v.r3, n, n, v.s1, v.s2, v.s3, n, n]
            }
            PivotStyle::Fibonacci => {
                let v = FibonacciPivotLevels::compute(h, l, c);
                [v.p, v.r1, v.r2, v.r3, n, n, v.s1, v.s2, v.s3, n, n]
            }
            PivotStyle::Camarilla => {
                let v = CamarillaPivotLevels::compute(h, l, c);
                [v.p, v.r1, v.r2, v.r3, v.r4, n, v.s1, v.s2, v.s3, v.s4, n]
            }
            PivotStyle::DeMark => {
                let v = DemarkPivotLevels::compute(o, h, l, c);
                [v.p, v.r1, n, n, n, n, v.s1, n, n, n, n]
            }
            PivotStyle::Woodie => {
                let v = WoodiePivotLevels::compute(h, l, c);
                [v.p, v.r1, v.r2, v.r3, n, n, v.s1, v.s2, v.s3, n, n]
            }
            PivotStyle::Extended => {
                let v = ExtendedPivotLevels::compute(h, l, c);
                [v.p, v.r1, v.r2, v.r3, v.r4, v.r5, v.s1, v.s2, v.s3, v.s4, v.s5]
            }
        }
    }
}

impl Default for PeriodPivotPoints {
    /// Classic pivots from the previous day.
    fn default() -> Self {
        Self::new_checked(PivotStyle::Classic, PivotTimeframe::Daily).expect("no parameters to validate")
    }
}

impl Indicator for PeriodPivotPoints {
    fn name(&self) -> &str {
        "PERIODPIVOTS"
    }

    fn initialized(&self) -> bool {
        !self.levels[0].is_nan()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.style, self.timeframe).expect("no parameters to validate");
    }
}

impl BarIndicator for PeriodPivotPoints {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        self.count += 1;
        let key = self.period_key(bar.ts);
        let fresh = [bar.open, bar.high, bar.low, bar.close];
        if !self.started {
            self.started = true;
            self.key = key;
            self.cur = fresh;
        } else if key != self.key {
            self.levels = self.compute_levels(self.cur);
            self.key = key;
            self.cur = fresh;
        } else {
            self.cur[1] = self.cur[1].max(bar.high);
            self.cur[2] = self.cur[2].min(bar.low);
            self.cur[3] = bar.close;
        }
    }
}

impl Display for PeriodPivotPoints {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PERIODPIVOTS({}, {})", self.style, self.timeframe)
    }
}
