use std::fmt::Display;

use super::shared1::{check_at_least, run_slice};
use super::shared2::WindowMean;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorResult};

/// Implements `Indicator` for a bar type with the fields `count: usize` and `value: f64`
/// and an inherent `fn reset_state(&mut self)`.
macro_rules! bar_common {
    ($ty:ident, $name:literal) => {
        impl Indicator for $ty {
            fn name(&self) -> &str {
                $name
            }

            fn initialized(&self) -> bool {
                !self.value.is_nan()
            }

            fn has_inputs(&self) -> bool {
                self.count > 0
            }

            fn reset(&mut self) {
                self.count = 0;
                self.value = f64::NAN;
            }
        }

        impl Display for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str($name)
            }
        }

        impl Default for $ty {
            fn default() -> Self {
                Self { count: 0, value: f64::NAN }
            }
        }
    };
}

/// Open-close midpoint (OC2): `(open + close) / 2` of each bar, the centre of the candle
/// body, ignoring the wicks.
///
/// No warm-up and no memory of earlier bars. A bar whose open or close is not finite is
/// skipped (the value stays as it was).
///
/// Ported from mihakralj/pinescript (MIT), indicator `oc2`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct OpenCloseMidpoint {
    count: usize,
    value: f64,
}

/// Short name for [`OpenCloseMidpoint`].
pub type OC2 = OpenCloseMidpoint;

impl OpenCloseMidpoint {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self::default())
    }

    /// The current midpoint (NaN before the first usable bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    fn usable(bar: &Bar) -> bool {
        bar.open.is_finite() && bar.close.is_finite()
    }

    /// Batch version: one value per bar; NaN where the open or close is not finite.
    ///
    /// # Errors
    /// None; the `Result` keeps the batch functions uniform.
    pub fn compute_bars(bars: &[Bar]) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked()?;
        Ok(bars
            .iter()
            .map(|b| {
                if Self::usable(b) {
                    ind.update_bar(b);
                    ind.value
                } else {
                    f64::NAN
                }
            })
            .collect())
    }
}

bar_common!(OpenCloseMidpoint, "OC2");

impl BarIndicator for OpenCloseMidpoint {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        self.count += 1;
        self.value = (bar.open + bar.close) * 0.5;
    }
}

/// Open-high-low average (OHL3): `(open + high + low) * 0.333333` of each bar, a reference
/// price that leaves out where the bar closed.
///
/// The sources multiply by the constant `0.333333` rather than dividing by 3, so the value
/// is about 3.3e-7 relative below the exact mean; this is kept. No warm-up and no memory of
/// earlier bars. A bar whose open, high or low is not finite is skipped.
///
/// Ported from mihakralj/pinescript (MIT), indicator `ohl3`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct OpenHighLowAverage {
    count: usize,
    value: f64,
}

/// Short name for [`OpenHighLowAverage`].
pub type OHL3 = OpenHighLowAverage;

impl OpenHighLowAverage {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self::default())
    }

    /// The current average (NaN before the first usable bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    fn usable(bar: &Bar) -> bool {
        bar.open.is_finite() && bar.high.is_finite() && bar.low.is_finite()
    }

    /// Batch version: one value per bar; NaN where the open, high or low is not finite.
    ///
    /// # Errors
    /// None; the `Result` keeps the batch functions uniform.
    pub fn compute_bars(bars: &[Bar]) -> IndicatorResult<Vec<f64>> {
        let mut ind = Self::new_checked()?;
        Ok(bars
            .iter()
            .map(|b| {
                if Self::usable(b) {
                    ind.update_bar(b);
                    ind.value
                } else {
                    f64::NAN
                }
            })
            .collect())
    }
}

bar_common!(OpenHighLowAverage, "OHL3");

impl BarIndicator for OpenHighLowAverage {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        self.count += 1;
        self.value = (bar.open + bar.high + bar.low) * 0.333333;
    }
}

/// Square root transformation (SQRT): `sqrt(x)` of each value, which compresses large values
/// more than small ones.
///
/// No warm-up and no memory of earlier values. A negative value has no real root: the
/// output is NaN there. The `sqrttrans` indicator of the same sources is the same formula.
///
/// Ported from mihakralj/pinescript (MIT), indicator `sqrt`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct SquareRootTransform {
    count: usize,
    value: f64,
}

/// Short name for [`SquareRootTransform`].
pub type SQRT = SquareRootTransform;

impl SquareRootTransform {
    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite or negative input gives NaN at that position.
    ///
    /// # Errors
    /// None; the `Result` keeps the batch functions uniform.
    pub fn compute_slice(data: &[f64]) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked()?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        if x < 0.0 { f64::NAN } else { x.sqrt() }
    }

    fn clear(&mut self) {}
}

impl Default for SquareRootTransform {
    fn default() -> Self {
        Self { count: 0, value: f64::NAN }
    }
}

value_common!(SquareRootTransform, "SQRT");

impl Display for SquareRootTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SQRT")
    }
}

/// Rectified linear unit (RELU) of the deviation from the 20-bar simple moving average,
/// split into two one-sided outputs: `up = max(0, x - sma)` and `down = -max(0, sma - x)`.
///
/// On every bar one of the two is 0. Both are NaN until 20 values exist (the moving
/// average is a full-window mean; the window length 20 is fixed by the sources).
/// [`value`](ValueIndicator::value) is the upper output; [`down`](Self::down) the lower.
///
/// Ported from mihakralj/pinescript (MIT), indicator `relu`.
///
/// Streaming: O(1) per update; memory O(20). The running sum is recomputed exactly every
/// 10,000 updates so it cannot drift.
#[derive(Debug, Clone)]
pub struct RectifiedLinearUnit {
    mean: WindowMean,
    down: f64,
    count: usize,
    value: f64,
}

/// Short name for [`RectifiedLinearUnit`].
pub type RELU = RectifiedLinearUnit;

impl RectifiedLinearUnit {
    /// The fixed moving-average window.
    pub const SMA_PERIOD: usize = 20;

    /// Creates the indicator. It has no parameters, so this never fails; the `Result` keeps
    /// the constructor uniform with the other indicators.
    ///
    /// # Errors
    /// None.
    pub fn new_checked() -> IndicatorResult<Self> {
        Ok(Self { mean: WindowMean::new(Self::SMA_PERIOD), down: f64::NAN, count: 0, value: f64::NAN })
    }

    /// The upper output, `max(0, x - sma)` (same as [`value`](ValueIndicator::value)).
    pub fn up(&self) -> f64 {
        self.value
    }

    /// The lower output, `-max(0, sma - x)` (0 or negative).
    pub fn down(&self) -> f64 {
        self.down
    }

    /// Batch version: returns `(up, down)`, one value each per input. A non-finite input
    /// gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// None; the `Result` keeps the batch functions uniform.
    pub fn compute_slice(data: &[f64]) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked()?;
        Ok(data
            .iter()
            .map(|&x| {
                if x.is_finite() {
                    ind.update_raw(x);
                    (ind.value, ind.down)
                } else {
                    (f64::NAN, f64::NAN)
                }
            })
            .unzip())
    }

    fn step(&mut self, x: f64) -> f64 {
        let basis = self.mean.push(x);
        if basis.is_nan() {
            self.down = f64::NAN;
            return f64::NAN;
        }
        self.down = -(basis - x).max(0.0);
        (x - basis).max(0.0)
    }

    fn clear(&mut self) {
        self.mean.clear();
        self.down = f64::NAN;
    }
}

impl Default for RectifiedLinearUnit {
    fn default() -> Self {
        Self::new_checked().expect("no parameters to validate")
    }
}

value_common!(RectifiedLinearUnit, "RELU");

impl Display for RectifiedLinearUnit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RELU")
    }
}

/// Logistic function (SIGMOID) of the deviation from the 200-bar simple moving average:
/// `1 / (1 + e^(-k * (x - sma)))`, in the open range 0..1 and 0.5 where the value sits on
/// its average.
///
/// NaN until 200 values exist (the average is a full-window mean; the window length 200 is
/// fixed by the sources). A very large deviation saturates at 0 or 1.
///
/// Ported from mihakralj/pinescript (MIT), indicator `sigmoid`.
///
/// Streaming: O(1) per update; memory O(200). The running sum is recomputed exactly every
/// 10,000 updates so it cannot drift.
#[derive(Debug, Clone)]
pub struct LogisticSigmoid {
    steepness: f64,
    mean: WindowMean,
    count: usize,
    value: f64,
}

/// Short name for [`LogisticSigmoid`].
pub type SIGMOID = LogisticSigmoid;

impl LogisticSigmoid {
    /// The fixed moving-average window.
    pub const SMA_PERIOD: usize = 200;
    /// Default steepness `k`.
    pub const DEFAULT_STEEPNESS: f64 = 0.5;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `steepness` is not finite or below 0.000001.
    pub fn new_checked(steepness: f64) -> IndicatorResult<Self> {
        check_at_least("steepness", steepness, 0.000001, "must be finite and >= 0.000001")?;
        Ok(Self { steepness, mean: WindowMean::new(Self::SMA_PERIOD), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], steepness: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(steepness)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let mid = self.mean.push(x);
        if mid.is_nan() {
            return f64::NAN;
        }
        let y = 1.0 / (1.0 + (-self.steepness * (x - mid)).exp());
        if y.is_finite() { y } else { f64::NAN }
    }

    fn clear(&mut self) {
        self.mean.clear();
    }
}

impl Default for LogisticSigmoid {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_STEEPNESS).expect("default parameters are valid")
    }
}

value_common!(LogisticSigmoid, "SIGMOID");

impl Display for LogisticSigmoid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SIGMOID({})", self.steepness)
    }
}

/// Hyperbolic tangent (TANH) of the deviation from the 200-bar simple moving average:
/// `tanh(k * (x - sma))`, in the open range -1..1 and 0 where the value sits on its average.
///
/// NaN until 200 values exist (the average is a full-window mean; the window length 200 is
/// fixed by the sources). A very large deviation saturates at -1 or 1.
///
/// Ported from mihakralj/pinescript (MIT), indicator `tanh`.
///
/// Streaming: O(1) per update; memory O(200). The running sum is recomputed exactly every
/// 10,000 updates so it cannot drift.
#[derive(Debug, Clone)]
pub struct HyperbolicTangent {
    steepness: f64,
    mean: WindowMean,
    count: usize,
    value: f64,
}

/// Short name for [`HyperbolicTangent`].
pub type TANH = HyperbolicTangent;

impl HyperbolicTangent {
    /// The fixed moving-average window.
    pub const SMA_PERIOD: usize = 200;
    /// Default steepness `k`.
    pub const DEFAULT_STEEPNESS: f64 = 0.5;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    /// `steepness` is not finite or below 0.1.
    pub fn new_checked(steepness: f64) -> IndicatorResult<Self> {
        check_at_least("steepness", steepness, 0.1, "must be finite and >= 0.1")?;
        Ok(Self { steepness, mean: WindowMean::new(Self::SMA_PERIOD), count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// One value per input. A non-finite input gives NaN at that position and does not
    /// change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], steepness: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_slice(Self::new_checked(steepness)?, data))
    }

    fn step(&mut self, x: f64) -> f64 {
        let x0 = self.mean.push(x);
        if x0.is_nan() {
            return f64::NAN;
        }
        (self.steepness * (x - x0)).tanh()
    }

    fn clear(&mut self) {
        self.mean.clear();
    }
}

impl Default for HyperbolicTangent {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_STEEPNESS).expect("default parameters are valid")
    }
}

value_common!(HyperbolicTangent, "TANH");

impl Display for HyperbolicTangent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TANH({})", self.steepness)
    }
}
