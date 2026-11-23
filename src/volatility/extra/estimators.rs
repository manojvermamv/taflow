//! Range-based volatility estimators (open, high, low, close of each bar).

use std::fmt::Display;

use super::common::{annual_scale, check_annual_periods, collect, WindowSums, EPSILON};
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

fn ohlc_finite(bar: &Bar) -> bool {
    bar.open.is_finite() && bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite()
}

fn hl_finite(bar: &Bar) -> bool {
    bar.high.is_finite() && bar.low.is_finite()
}

/// Runs a bar indicator over `bars`: NaN where `usable` fails, else `value` after the bar.
fn run_bars<T: BarIndicator>(mut ind: T, bars: &[Bar], usable: fn(&Bar) -> bool, value: fn(&T) -> f64) -> Vec<f64> {
    let [out] = collect(bars.iter().map(|b| {
        usable(b).then(|| {
            ind.update_bar(b);
            [value(&ind)]
        })
    }));
    out
}

/// Seeded, bias-corrected Wilder average used by GKV and HLV: the first input seeds it,
/// then `raw = (raw * (len - 1) + x) / len`, and `e` carries `(1 - 1/len)^n`.
#[derive(Debug, Clone)]
struct SeededWilder {
    len: f64,
    raw: f64,
    e: f64,
}

impl SeededWilder {
    fn new(len: usize) -> Self {
        Self { len: len as f64, raw: f64::NAN, e: f64::NAN }
    }

    fn update(&mut self, x: f64) {
        let decay = 1.0 - 1.0 / self.len;
        if self.raw.is_finite() {
            self.raw = (self.raw * (self.len - 1.0) + x) / self.len;
        } else {
            self.raw = x;
        }
        self.e = if self.e.is_finite() { decay * self.e } else { decay };
    }

    /// Bias-corrected value (NaN before the first input).
    fn corrected(&self) -> f64 {
        if self.e.is_finite() && self.e > EPSILON && self.raw.is_finite() { self.raw / (1.0 - self.e) } else { self.raw }
    }
}

macro_rules! annualized_params {
    () => {
        /// Default length.
        pub const DEFAULT_LENGTH: usize = 20;
        /// Annualised by default.
        pub const DEFAULT_ANNUALIZE: bool = true;
        /// Default number of periods per year.
        pub const DEFAULT_ANNUAL_PERIODS: usize = 252;
    };
}

/// Garman-Klass Volatility (GKV): the square root of a bias-corrected Wilder average
/// (`alpha = 1 / length`) of the Garman-Klass estimator
/// `0.5 * ln(high / low)^2 - (2 ln 2 - 1) * ln(close / open)^2`, optionally annualised by
/// `sqrt(annual_periods)`.
///
/// The average is seeded with the first estimator and divided by `1 - (1 - alpha)^n`
/// while that weight is above `1e-10`. A bar with a non-positive price has no estimator:
/// the average is kept and the output repeats from it. A negative average gives NaN.
///
/// Warm-up: a value from the first bar on, unless the average is negative.
///
/// Ported from mihakralj/pinescript (MIT), indicator `gkv`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct GarmanKlassVolatility {
    length: usize,
    annualize: bool,
    annual_periods: usize,
    avg: SeededWilder,
    count: usize,
    value: f64,
}

/// Short name for [`GarmanKlassVolatility`].
pub type GKV = GarmanKlassVolatility;

impl GarmanKlassVolatility {
    annualized_params!();

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is
    ///   0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `annual_periods` is outside `1..=100000`.
    pub fn new_checked(length: usize, annualize: bool, annual_periods: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        check_annual_periods(annual_periods)?;
        Ok(Self { length, annualize, annual_periods, avg: SeededWilder::new(length), count: 0, value: f64::NAN })
    }

    /// Current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// A bar with a non-finite open, high, low or close gives NaN at that position and does
    /// not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], length: usize, annualize: bool, annual_periods: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_bars(Self::new_checked(length, annualize, annual_periods)?, bars, ohlc_finite, |x| x.value))
    }
}

impl Default for GarmanKlassVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_ANNUALIZE, Self::DEFAULT_ANNUAL_PERIODS)
            .expect("default parameters are valid")
    }
}

impl Indicator for GarmanKlassVolatility {
    fn name(&self) -> &str {
        "GKV"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.avg = SeededWilder::new(self.length);
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl BarIndicator for GarmanKlassVolatility {
    fn update_bar(&mut self, bar: &Bar) {
        const C_2LN2_1: f64 = 0.3862941611;
        if !ohlc_finite(bar) {
            return;
        }
        self.count += 1;
        let mut gk = f64::NAN;
        if bar.high > 0.0 && bar.low > 0.0 && bar.open > 0.0 && bar.close > 0.0 {
            let hl = bar.high.ln() - bar.low.ln();
            let co = bar.close.ln() - bar.open.ln();
            gk = 0.5 * (hl * hl) - C_2LN2_1 * (co * co);
        }
        if gk.is_finite() {
            self.avg.update(gk);
        }
        let corrected = self.avg.corrected();
        let smoothed = if corrected.is_finite() { corrected } else { gk };
        self.value = if smoothed.is_finite() && smoothed >= 0.0 {
            smoothed.sqrt() * annual_scale(self.annualize, self.annual_periods)
        } else {
            f64::NAN
        };
    }
}

impl Display for GarmanKlassVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GKV({}, {}, {})", self.length, self.annualize, self.annual_periods)
    }
}

/// High-Low Volatility (HLV): the square root of a bias-corrected Wilder average
/// (`alpha = 1 / length`) of the Parkinson estimator `(ln high - ln low)^2 / (4 ln 2)`,
/// optionally annualised by `sqrt(annual_periods)`.
///
/// If the first bar has an estimator, it seeds the average; otherwise the average starts
/// from 0. The average is divided by `1 - (1 - alpha)^n` while that weight is above
/// `1e-10`. A bar with a non-positive price has no estimator: the average is kept and the
/// output repeats from it.
///
/// This differs from taflow's [`ParkinsonVolatility`](crate::volatility::ParkinsonVolatility),
/// which takes a simple mean over a window. The source's `pv` indicator (a Wilder average of
/// the same term, seeded with a simple mean) gives the same values once warmed up.
///
/// Warm-up: a value from the first usable bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `hlv`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct HighLowVolatility {
    length: usize,
    annualize: bool,
    annual_periods: usize,
    raw: f64,
    e: f64,
    count: usize,
    value: f64,
}

/// Short name for [`HighLowVolatility`].
pub type HLV = HighLowVolatility;

impl HighLowVolatility {
    annualized_params!();

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is
    ///   0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `annual_periods` is outside `1..=100000`.
    pub fn new_checked(length: usize, annualize: bool, annual_periods: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        check_annual_periods(annual_periods)?;
        Ok(Self { length, annualize, annual_periods, raw: 0.0, e: 1.0, count: 0, value: f64::NAN })
    }

    /// Current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// A bar with a non-finite high or low gives NaN at that position and does not change
    /// the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], length: usize, annualize: bool, annual_periods: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_bars(Self::new_checked(length, annualize, annual_periods)?, bars, hl_finite, |x| x.value))
    }
}

impl Default for HighLowVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_ANNUALIZE, Self::DEFAULT_ANNUAL_PERIODS)
            .expect("default parameters are valid")
    }
}

impl Indicator for HighLowVolatility {
    fn name(&self) -> &str {
        "HLV"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.raw = 0.0;
        self.e = 1.0;
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl BarIndicator for HighLowVolatility {
    fn update_bar(&mut self, bar: &Bar) {
        const C_4LN2_INV: f64 = 0.3606737602;
        if !hl_finite(bar) {
            return;
        }
        let diff = bar.high.ln() - bar.low.ln();
        let parkinson = C_4LN2_INV * diff * diff;
        if parkinson.is_finite() {
            let len = self.length as f64;
            let decay = 1.0 - 1.0 / len;
            if self.count == 0 {
                self.raw = parkinson;
                self.e = decay;
            } else {
                self.raw = (self.raw * (len - 1.0) + parkinson) / len;
                self.e *= decay;
            }
        }
        self.count += 1;
        let corrected = if self.e > EPSILON && self.raw.is_finite() { self.raw / (1.0 - self.e) } else { self.raw };
        let smoothed = if corrected.is_finite() { corrected } else { parkinson };
        let vol = if smoothed.is_finite() && smoothed >= 0.0 { smoothed.sqrt() } else { f64::NAN };
        self.value = if self.annualize && vol.is_finite() { vol * (self.annual_periods as f64).sqrt() } else { vol };
    }
}

impl Display for HighLowVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HLV({}, {}, {})", self.length, self.annualize, self.annual_periods)
    }
}

/// Rogers-Satchell Volatility (RSV): the square root of the simple moving average over
/// `length` bars of the Rogers-Satchell variance
/// `ln(high / open) * ln(high / close) + ln(low / open) * ln(low / close)`, optionally
/// annualised by `sqrt(annual_periods)`. Prices are floored at `1e-7`; a negative average
/// counts as 0.
///
/// Warm-up: NaN for the first `length - 1` bars.
///
/// Ported from mihakralj/pinescript (MIT), indicator `rsv`.
///
/// Streaming: O(1) per update (running sum); memory O(length).
#[derive(Debug, Clone)]
pub struct RogersSatchellVolatility {
    length: usize,
    annualize: bool,
    annual_periods: usize,
    sums: WindowSums,
    value: f64,
}

/// Short name for [`RogersSatchellVolatility`].
pub type RSV = RogersSatchellVolatility;

impl RogersSatchellVolatility {
    annualized_params!();

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is
    ///   0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `annual_periods` is outside `1..=100000`.
    pub fn new_checked(length: usize, annualize: bool, annual_periods: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        check_annual_periods(annual_periods)?;
        Ok(Self { length, annualize, annual_periods, sums: WindowSums::new(length), value: f64::NAN })
    }

    /// Current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// A bar with a non-finite open, high, low or close gives NaN at that position and does
    /// not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], length: usize, annualize: bool, annual_periods: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_bars(Self::new_checked(length, annualize, annual_periods)?, bars, ohlc_finite, |x| x.value))
    }
}

impl Default for RogersSatchellVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_ANNUALIZE, Self::DEFAULT_ANNUAL_PERIODS)
            .expect("default parameters are valid")
    }
}

impl Indicator for RogersSatchellVolatility {
    fn name(&self) -> &str {
        "RSV"
    }

    fn initialized(&self) -> bool {
        self.sums.is_full()
    }

    fn has_inputs(&self) -> bool {
        self.sums.len() > 0
    }

    fn reset(&mut self) {
        self.sums.reset();
        self.value = f64::NAN;
    }
}

impl BarIndicator for RogersSatchellVolatility {
    fn update_bar(&mut self, bar: &Bar) {
        const FLOOR: f64 = 0.0000001;
        if !ohlc_finite(bar) {
            return;
        }
        let (h, l, o, c) = (bar.high.max(FLOOR), bar.low.max(FLOOR), bar.open.max(FLOOR), bar.close.max(FLOOR));
        let variance = (h / o).ln() * (h / c).ln() + (l / o).ln() * (l / c).ln();
        self.sums.push(variance);
        if self.sums.is_full() {
            let mean = self.sums.sum() / self.length as f64;
            self.value = mean.max(0.0).sqrt() * annual_scale(self.annualize, self.annual_periods);
        }
    }
}

impl Display for RogersSatchellVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RSV({}, {}, {})", self.length, self.annualize, self.annual_periods)
    }
}

/// Yang-Zhang Volatility (YZV): the square root of a bias-corrected Wilder average
/// (`alpha = 1 / length`) of the daily Yang-Zhang variance
/// `ro^2 + k * rc^2 + (1 - k) * rs`, where `ro = ln(open / previous close)` (the open
/// stands in for the previous close on the first bar), `rc = ln(close / open)`,
/// `rs = rh * (rh - rc) + rl * (rl - rc)` with `rh = ln(high / open)`,
/// `rl = ln(low / open)`, and `k = 0.34 / (1.34 + (length + 1) / (length - 1))` (the ratio
/// is 1 when `length` is 1).
///
/// The first bar seeds the average; it is divided by `1 - (1 - alpha)^n` while that
/// weight is above `1e-10`. A bar with a non-positive price gives NaN and leaves the
/// average unchanged; a negative average gives NaN.
///
/// Warm-up: a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `yzv`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct YangZhangVolatility {
    length: usize,
    k: f64,
    raw: f64,
    e: f64,
    prev_close: f64,
    count: usize,
    value: f64,
}

/// Short name for [`YangZhangVolatility`].
pub type YZV = YangZhangVolatility;

impl YangZhangVolatility {
    /// Default length.
    pub const DEFAULT_LENGTH: usize = 20;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        let n = length as f64;
        let ratio = if length <= 1 { 1.0 } else { (n + 1.0) / (n - 1.0) };
        Ok(Self { length, k: 0.34 / (1.34 + ratio), raw: 0.0, e: 1.0, prev_close: f64::NAN, count: 0, value: f64::NAN })
    }

    /// Current value.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// A bar with a non-finite open, high, low or close gives NaN at that position and does
    /// not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], length: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_bars(Self::new_checked(length)?, bars, ohlc_finite, |x| x.value))
    }
}

impl Default for YangZhangVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for YangZhangVolatility {
    fn name(&self) -> &str {
        "YZV"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.length).expect("parameters were validated");
    }
}

impl BarIndicator for YangZhangVolatility {
    fn update_bar(&mut self, bar: &Bar) {
        if !ohlc_finite(bar) {
            return;
        }
        let (o, h, l, c) = (bar.open, bar.high, bar.low, bar.close);
        let pc = if self.prev_close.is_finite() { self.prev_close } else { o };
        self.prev_close = c;
        let first = self.count == 0;
        self.count += 1;
        self.value = f64::NAN;
        if !(o > 0.0 && h > 0.0 && l > 0.0 && c > 0.0 && pc > 0.0) {
            return;
        }
        let ro = (o / pc).ln();
        let rc = (c / o).ln();
        let rh = (h / o).ln();
        let rl = (l / o).ln();
        let rs = rh * (rh - rc) + rl * (rl - rc);
        let daily = ro * ro + self.k * (rc * rc) + (1.0 - self.k) * rs;
        if !daily.is_finite() {
            return;
        }
        let len = self.length as f64;
        self.raw = if first { daily } else { (self.raw * (len - 1.0) + daily) / len };
        self.e *= 1.0 - 1.0 / len;
        let d = 1.0 - self.e;
        let smoothed = if self.e > EPSILON && d != 0.0 { self.raw / d } else { self.raw };
        self.value = if smoothed >= 0.0 { smoothed.sqrt() } else { f64::NAN };
    }
}

impl Display for YangZhangVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "YZV({})", self.length)
    }
}
