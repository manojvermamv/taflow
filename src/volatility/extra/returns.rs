//! Volatility estimators built from close-to-close log returns.

use std::fmt::Display;

use super::common::{annual_scale, check_annual_periods, run_slice, WilderCompensated, WindowSums, EPSILON};
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::{check_period, check_range};

/// Smoothing used by [`CloseToCloseVolatility`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CcvSmoothing {
    /// The raw annualised deviation.
    #[default]
    Sma,
    /// Wilder smoothing (`alpha = 1 / length`) with a bias-corrected warm-up.
    Ema,
    /// As in the source, the weighted sum weights the current value by every weight, so
    /// this equals [`CcvSmoothing::Sma`] up to rounding.
    Wma,
}

/// Close-to-Close Volatility (CCV): the annualised (`* sqrt(252)`) root mean square of the
/// log returns `ln(close / previous close)` in the last `length` slots, optionally smoothed
/// ([`CcvSmoothing`]).
///
/// As in the source, the dispersion is measured about zero (not about the window mean),
/// and the divisor is a slot count that also counts slots holding no return (the first
/// bar, or a non-positive price); once such a slot leaves the window the divisor keeps
/// the extra count. On the test data this means a divisor of `length + 1` from bar
/// `length` on.
///
/// Warm-up: NaN on the first value (no return yet); values from the second on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ccv`.
///
/// Streaming: O(length) per update (window scan); memory O(length).
#[derive(Debug, Clone)]
pub struct CloseToCloseVolatility {
    length: usize,
    method: CcvSmoothing,
    slots: Vec<f64>,
    head: usize,
    slot_count: f64,
    prev: f64,
    ema: WilderCompensated,
    count: usize,
    value: f64,
}

/// Short name for [`CloseToCloseVolatility`].
pub type CCV = CloseToCloseVolatility;

impl CloseToCloseVolatility {
    /// Default length.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Largest length the source accepts.
    pub const MAX_LENGTH: usize = 500;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    /// or above [`Self::MAX_LENGTH`] (500).
    pub fn new_checked(length: usize, method: CcvSmoothing) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        if length > Self::MAX_LENGTH {
            return Err(IndicatorError::InvalidPeriod { period: length, max: Self::MAX_LENGTH });
        }
        Ok(Self {
            length,
            method,
            slots: vec![f64::NAN; length],
            head: 0,
            slot_count: 0.0,
            prev: f64::NAN,
            ema: WilderCompensated::new(length),
            count: 0,
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `close`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(close: &[f64], length: usize, method: CcvSmoothing) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length, method)?, close))
    }
}

impl Default for CloseToCloseVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, CcvSmoothing::Sma).expect("default parameters are valid")
    }
}

impl Indicator for CloseToCloseVolatility {
    fn name(&self) -> &str {
        "CCV"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.length, self.method).expect("parameters were validated");
    }
}

impl ValueIndicator for CloseToCloseVolatility {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, close: f64) -> f64 {
        if !close.is_finite() {
            return self.value;
        }
        let ret = if self.prev.is_finite() && close > 0.0 && self.prev > 0.0 { (close / self.prev).ln() } else { f64::NAN };
        self.prev = close;
        let size = self.length;
        if self.slots[self.head].is_finite() {
            self.slot_count -= 1.0;
        }
        self.slot_count += 1.0;
        self.slots[self.head] = ret;
        self.head = (self.head + 1) % size;

        let mut squared = 0.0;
        for k in 0..size {
            let v = self.slots[(self.head + 2 * size - k - 1) % size];
            if v.is_finite() {
                squared += v * v;
            }
        }
        let dev = if self.slot_count > 0.0 { (squared / self.slot_count).sqrt() * 252f64.sqrt() } else { f64::NAN };
        let result = match self.method {
            CcvSmoothing::Sma => dev,
            CcvSmoothing::Ema => self.ema.update(dev),
            CcvSmoothing::Wma => {
                let mut weighted = 0.0;
                let mut weight = self.length as f64;
                for _ in 0..self.length {
                    weighted += dev * weight;
                    weight -= 1.0;
                }
                weighted / ((self.length * (self.length + 1)) / 2) as f64
            }
        };
        self.count += 1;
        self.value = if self.count == 1 { f64::NAN } else { result };
        self.value
    }
}

impl Display for CloseToCloseVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CCV({}, {:?})", self.length, self.method)
    }
}

/// Conditional Volatility (CV): a GARCH(1,1) variance of the clamped log returns,
/// annualised as `100 * sqrt(252 * variance)`.
///
/// Each close gives `r = ln(close / previous close)` (prices floored at `1e-10`, `r`
/// clamped to `-0.2..=0.2`, and 0 on the first bar). For the first `length` bars the
/// variance level is the running mean of `r^2`; at bar `length` the constant
/// `omega = (1 - alpha - beta) * level` is fixed. Every bar:
/// `variance = max(omega + alpha * r^2 + beta * previous, 1e-7)`, where `previous` is the
/// running mean during the first `length + 1` bars and the last variance after that
/// (`omega` is 0 before bar `length`).
///
/// Warm-up: a value from the first bar on.
///
/// Ported from mihakralj/pinescript (MIT), indicator `cv`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct ConditionalVolatility {
    length: usize,
    alpha: f64,
    beta: f64,
    omega: f64,
    long_run: f64,
    prev_variance: f64,
    prev: f64,
    count: usize,
    value: f64,
}

/// Short name for [`ConditionalVolatility`].
pub type CV = ConditionalVolatility;

impl ConditionalVolatility {
    /// Default estimation length.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Default weight of the last squared return.
    pub const DEFAULT_ALPHA: f64 = 0.2;
    /// Default weight of the last variance.
    pub const DEFAULT_BETA: f64 = 0.7;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `length` is outside `10..=500`.
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `alpha` or `beta` is outside `0.01..=0.99`, or `alpha + beta >= 1`.
    pub fn new_checked(length: usize, alpha: f64, beta: f64) -> IndicatorResult<Self> {
        check_period("length", length, 10)?;
        if length > 500 {
            return Err(IndicatorError::InvalidPeriod { period: length, max: 500 });
        }
        check_range("alpha", alpha, 0.01, 0.99, "must be in 0.01..=0.99")?;
        check_range("beta", beta, 0.01, 0.99, "must be in 0.01..=0.99")?;
        if alpha + beta >= 1.0 {
            return Err(IndicatorError::InvalidParameter { name: "beta", value: beta, reason: "alpha + beta must be < 1" });
        }
        Ok(Self {
            length,
            alpha,
            beta,
            omega: 0.0,
            long_run: 0.0,
            prev_variance: 0.0,
            prev: f64::NAN,
            count: 0,
            value: f64::NAN,
        })
    }

    /// Batch version: runs the streaming indicator over `close`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(close: &[f64], length: usize, alpha: f64, beta: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length, alpha, beta)?, close))
    }
}

impl Default for ConditionalVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_ALPHA, Self::DEFAULT_BETA)
            .expect("default parameters are valid")
    }
}

impl Indicator for ConditionalVolatility {
    fn name(&self) -> &str {
        "CV"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.length, self.alpha, self.beta).expect("parameters were validated");
    }
}

impl ValueIndicator for ConditionalVolatility {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, close: f64) -> f64 {
        const MIN_PRICE: f64 = 1e-10;
        if !close.is_finite() {
            return self.value;
        }
        let safe_close = close.max(MIN_PRICE);
        let safe_prev = if self.prev.is_finite() { self.prev } else { safe_close }.max(MIN_PRICE);
        self.prev = close;
        let mut r = if safe_close > 0.0 && safe_prev > 0.0 { (safe_close / safe_prev).ln() } else { 0.0 };
        if r.abs() > 0.2 {
            r = r.signum() * 0.2;
        }
        let sq = r * r;
        let i = self.count;
        if i < self.length {
            self.long_run = (i as f64 * self.long_run + sq) / (i as f64 + 1.0);
            self.prev_variance = self.long_run;
        } else if i == self.length {
            self.omega = (1.0 - self.alpha - self.beta) * self.long_run;
            self.prev_variance = self.long_run;
        }
        let variance = (self.omega + self.alpha * sq + self.beta * self.prev_variance).max(0.0000001);
        self.prev_variance = variance;
        self.count += 1;
        self.value = (252.0 * variance).sqrt() * 100.0;
        self.value
    }
}

impl Display for ConditionalVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CV({}, {}, {})", self.length, self.alpha, self.beta)
    }
}

/// Exponentially Weighted Moving Average Volatility (EWMA): the square root of a
/// bias-corrected Wilder average (`alpha = 1 / length`) of the squared log returns
/// `ln(x / previous x)`, optionally annualised by `sqrt(annual_periods)`.
///
/// A missing (first value) or non-positive ratio counts as a zero return. The average
/// starts on the first squared return and is divided by `1 - (1 - alpha)^n` while that
/// weight is above `1e-10`.
///
/// Warm-up: a value from the first input on (0 there).
///
/// Ported from mihakralj/pinescript (MIT), indicator `ewma`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct EwmaVolatility {
    length: usize,
    annualize: bool,
    annual_periods: usize,
    raw: f64,
    e: f64,
    prev: f64,
    count: usize,
    value: f64,
}

/// Short name for [`EwmaVolatility`].
pub type EWMA = EwmaVolatility;

impl EwmaVolatility {
    /// Default length.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Annualised by default.
    pub const DEFAULT_ANNUALIZE: bool = true;
    /// Default number of periods per year.
    pub const DEFAULT_ANNUAL_PERIODS: usize = 252;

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
        Ok(Self { length, annualize, annual_periods, raw: f64::NAN, e: f64::NAN, prev: f64::NAN, count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize, annualize: bool, annual_periods: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length, annualize, annual_periods)?, data))
    }
}

impl Default for EwmaVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_ANNUALIZE, Self::DEFAULT_ANNUAL_PERIODS)
            .expect("default parameters are valid")
    }
}

impl Indicator for EwmaVolatility {
    fn name(&self) -> &str {
        "EWMA"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new_checked(self.length, self.annualize, self.annual_periods).expect("parameters were validated");
    }
}

impl ValueIndicator for EwmaVolatility {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let mut ret = 0.0;
        if self.prev.is_finite() && x > 0.0 && self.prev > 0.0 {
            let r = (x / self.prev).ln();
            if r.is_finite() {
                ret = r;
            }
        }
        self.prev = x;
        let sq = ret * ret;
        let len = self.length as f64;
        let decay = 1.0 - 1.0 / len;
        if self.count == 0 {
            self.raw = sq;
            self.e = decay;
        } else {
            self.raw = (self.raw * (len - 1.0) + sq) / len;
            self.e *= decay;
        }
        self.count += 1;
        let denom = 1.0 - self.e;
        let corrected = if self.e > EPSILON && self.raw.is_finite() && denom > EPSILON { self.raw / denom } else { self.raw };
        let current = if corrected.is_finite() { corrected } else { sq };
        self.value = if current.is_finite() && current >= 0.0 {
            current.sqrt() * annual_scale(self.annualize, self.annual_periods)
        } else {
            f64::NAN
        };
        self.value
    }
}

impl Display for EwmaVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EWMA({}, {}, {})", self.length, self.annualize, self.annual_periods)
    }
}

/// Realized Volatility (RV): the simple moving average over `length` bars of the absolute
/// close-to-close log return `|ln(close / previous close)|` (the square root of each
/// bar's squared return), optionally annualised by `sqrt(annual_periods)`.
///
/// Each bar's realised variance comes from its single close-to-close return (no intrabar
/// data is used). A bar with no return (the first, or a non-positive price) leaves a gap,
/// and any window holding a gap gives NaN.
///
/// Warm-up: NaN until `length` returns exist (the first value is at bar `length`).
///
/// Ported from mihakralj/pinescript (MIT), indicator `rv`.
///
/// Streaming: O(1) per update (running sum); memory O(length).
#[derive(Debug, Clone)]
pub struct RealizedVolatility {
    length: usize,
    annualize: bool,
    annual_periods: usize,
    sums: WindowSums,
    prev: f64,
    value: f64,
}

/// Short name for [`RealizedVolatility`].
pub type RV = RealizedVolatility;

impl RealizedVolatility {
    /// Default smoothing length.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Annualised by default.
    pub const DEFAULT_ANNUALIZE: bool = true;
    /// Default number of periods per year.
    pub const DEFAULT_ANNUAL_PERIODS: usize = 252;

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
        Ok(Self { length, annualize, annual_periods, sums: WindowSums::new(length), prev: f64::NAN, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `close`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(close: &[f64], length: usize, annualize: bool, annual_periods: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length, annualize, annual_periods)?, close))
    }
}

impl Default for RealizedVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_ANNUALIZE, Self::DEFAULT_ANNUAL_PERIODS)
            .expect("default parameters are valid")
    }
}

impl Indicator for RealizedVolatility {
    fn name(&self) -> &str {
        "RV"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.prev.is_finite()
    }

    fn reset(&mut self) {
        self.sums.reset();
        self.prev = f64::NAN;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for RealizedVolatility {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, close: f64) -> f64 {
        if !close.is_finite() {
            return self.value;
        }
        let vol = if self.prev.is_finite() && self.prev > 0.0 && close > 0.0 {
            let r = (close / self.prev).ln();
            (r * r).sqrt()
        } else {
            f64::NAN
        };
        self.prev = close;
        self.sums.push(vol);
        self.value = if self.sums.is_full() && self.sums.nan_count() == 0 {
            self.sums.sum() / self.length as f64 * annual_scale(self.annualize, self.annual_periods)
        } else {
            f64::NAN
        };
        self.value
    }
}

impl Display for RealizedVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RV({}, {}, {})", self.length, self.annualize, self.annual_periods)
    }
}

/// Historical volatility with the population standard deviation (`hv` of the ported
/// library): the population standard deviation of the last `length` log returns
/// `ln(x / previous x)`, optionally annualised by `sqrt(annual_periods)`.
///
/// taflow's [`HistoricalVolatility`](crate::volatility::HistoricalVolatility) uses the
/// sample standard deviation (divisor `n - 1`) and is unchanged; this type divides by `n`.
/// An input with no valid return (the first, or a ratio that is not positive) gives NaN
/// and leaves the window unchanged.
///
/// Warm-up: NaN on the first value, 0 on the second (one return), then the deviation of
/// the returns seen so far until `length` exist.
///
/// Ported from mihakralj/pinescript (MIT), indicator `hv`.
///
/// Streaming: O(1) per update (running sums); memory O(length).
#[derive(Debug, Clone)]
pub struct PopulationHistoricalVolatility {
    length: usize,
    annualize: bool,
    annual_periods: usize,
    sums: WindowSums,
    prev: f64,
    value: f64,
}

/// Short name for [`PopulationHistoricalVolatility`] (`HV` is taken).
pub type HVPOP = PopulationHistoricalVolatility;

impl PopulationHistoricalVolatility {
    /// Default length.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Annualised by default.
    pub const DEFAULT_ANNUALIZE: bool = true;
    /// Default number of periods per year.
    pub const DEFAULT_ANNUAL_PERIODS: usize = 252;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    ///   [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `length` is below 2 or too large.
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `annual_periods` is outside `1..=100000`.
    pub fn new_checked(length: usize, annualize: bool, annual_periods: usize) -> IndicatorResult<Self> {
        check_period("length", length, 2)?;
        check_annual_periods(annual_periods)?;
        Ok(Self { length, annualize, annual_periods, sums: WindowSums::new(length), prev: f64::NAN, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// A non-finite input gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], length: usize, annualize: bool, annual_periods: usize) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(length, annualize, annual_periods)?, data))
    }
}

impl Default for PopulationHistoricalVolatility {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_ANNUALIZE, Self::DEFAULT_ANNUAL_PERIODS)
            .expect("default parameters are valid")
    }
}

impl Indicator for PopulationHistoricalVolatility {
    fn name(&self) -> &str {
        "HVPOP"
    }

    fn initialized(&self) -> bool {
        self.value.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.prev.is_finite()
    }

    fn reset(&mut self) {
        self.sums.reset();
        self.prev = f64::NAN;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for PopulationHistoricalVolatility {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        let prev = self.prev;
        self.prev = x;
        let mut ret = f64::NAN;
        if prev.is_finite() && prev != 0.0 {
            let ratio = x / prev;
            if ratio > 0.0 {
                ret = ratio.ln();
            }
        }
        if !ret.is_finite() {
            self.value = f64::NAN;
            return self.value;
        }
        self.sums.push(ret);
        self.value = self.sums.pop_stdev() * annual_scale(self.annualize, self.annual_periods);
        self.value
    }
}

impl Display for PopulationHistoricalVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HVPOP({}, {}, {})", self.length, self.annualize, self.annual_periods)
    }
}
