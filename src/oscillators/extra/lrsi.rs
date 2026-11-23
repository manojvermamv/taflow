use std::fmt::Display;

use super::shared1::run_values;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::IndicatorResult;
use crate::core::validate::check_range;

/// Laguerre RSI (LRSI), Ehlers.
///
/// Four cascaded Laguerre stages with damping `gamma` replace the lookback window of an
/// ordinary RSI: `L0 = (1 - gamma) * price + gamma * L0[1]` and
/// `Lk = -gamma * L(k-1) + L(k-1)[1] + gamma * Lk[1]` for k = 1..3. The output is
/// `CU / (CU + CD)`, where CU sums the rises and CD the falls between neighbouring stages;
/// 0.5 when both are 0. Range 0..1.
///
/// All stages start at 0, so the first output is 1 for a positive price; there is no NaN
/// warm-up.
///
/// Ported from mihakralj/pinescript (MIT), indicator `lrsi`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct LaguerreRsi {
    gamma: f64,
    l: [f64; 4],
    count: usize,
    value: f64,
}

/// Short name for [`LaguerreRsi`].
pub type LRSI = LaguerreRsi;

impl LaguerreRsi {
    /// Default damping factor.
    pub const DEFAULT_GAMMA: f64 = 0.5;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `gamma`
    /// is NaN or outside `[0, 1]`.
    pub fn new_checked(gamma: f64) -> IndicatorResult<Self> {
        check_range("gamma", gamma, 0.0, 1.0, "must be within [0, 1]")?;
        Ok(Self { gamma, l: [0.0; 4], count: 0, value: f64::NAN })
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// The output has one value per input. A non-finite input gives NaN at that position
    /// and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(data: &[f64], gamma: f64) -> IndicatorResult<Vec<f64>> {
        Ok(run_values(Self::new_checked(gamma)?, data))
    }
}

impl Default for LaguerreRsi {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_GAMMA).expect("default parameters are valid")
    }
}

impl Indicator for LaguerreRsi {
    fn name(&self) -> &str {
        "LRSI"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.l = [0.0; 4];
        self.count = 0;
        self.value = f64::NAN;
    }
}

impl ValueIndicator for LaguerreRsi {
    fn value(&self) -> f64 {
        self.value
    }

    fn update_raw(&mut self, close: f64) -> f64 {
        if !close.is_finite() {
            return self.value;
        }
        let g = self.gamma;
        let [p0, p1, p2, p3] = self.l;
        let l0 = (1.0 - g) * close + g * p0;
        let l1 = -g * l0 + p0 + g * p1;
        let l2 = -g * l1 + p1 + g * p2;
        let l3 = -g * l2 + p2 + g * p3;
        self.l = [l0, l1, l2, l3];
        self.count += 1;
        let up = |a: f64, b: f64| if a > b { a - b } else { 0.0 };
        let cu = up(l0, l1) + up(l1, l2) + up(l2, l3);
        let cd = up(l1, l0) + up(l2, l1) + up(l3, l2);
        let total = cu + cd;
        self.value = if total != 0.0 && total.is_finite() { cu / total } else { 0.5 };
        self.value
    }
}

impl Display for LaguerreRsi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LRSI({})", self.gamma)
    }
}
