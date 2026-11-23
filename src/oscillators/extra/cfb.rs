use std::fmt::Display;

use super::shared1::check_max;
use super::shared2::run_bar_cols;
use crate::average::JurikMovingAverage;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult, PriceType};
use crate::core::validate::check_period;

/// Composite Fractal Behavior (CFB), Jurik: a dominant cycle length in bars.
///
/// For each lookback in a ladder of `2 * depth` lengths (2, 3, 4, 6, 8, 12, 16, ...: each pair
/// of steps doubles the increment) it measures how directly the price travelled: the distance
/// between `n` times the current price and the sum of the window, divided by the
/// recency-weighted sum of the absolute bar-to-bar moves, scaled by `(n + 1) / (length + 1)`
/// where `n` is the part of the window that exists. Each measure is smoothed by an EMA of
/// length `length` (started at 0). The smoothed measures are turned into weights by
/// alternating cumulative products, and the output is the squared-weight average of the
/// lookback lengths (at least 1), smoothed by two Jurik moving averages
/// ([`JurikMovingAverage`], power 0.45) and rounded up to a whole number of bars (at least 1).
///
/// As in the source, the price history is kept in a ring of `2 + 2^(depth-1) * 2 depth`
/// values, and the last move of each window is taken against the oldest value in that ring
/// once it is full (0 before that). There is a value from the first bar.
///
/// Ported from mihakralj/pinescript (MIT), indicator `cfb`.
///
/// Streaming: O(sum of the ladder lengths) per update (about 5,100 for depth 10); memory
/// O(2^depth * depth).
#[derive(Debug, Clone)]
pub struct CompositeFractalBehavior {
    depth: usize,
    length: usize,
    jma_period: usize,
    jma_phase: i32,
    source: PriceType,
    periods: Vec<usize>,
    ring: Vec<f64>,
    pushed: usize,
    smoothed: Vec<f64>,
    weighted: Vec<f64>,
    jma1: JurikMovingAverage,
    jma2: JurikMovingAverage,
    value: f64,
}

/// Short name for [`CompositeFractalBehavior`].
pub type CFB = CompositeFractalBehavior;

impl CompositeFractalBehavior {
    /// Default ladder depth.
    pub const DEFAULT_DEPTH: usize = 10;
    /// Default EMA length of each measure.
    pub const DEFAULT_LENGTH: usize = 8;
    /// Default Jurik period.
    pub const DEFAULT_JMA_PERIOD: usize = 5;
    /// Default Jurik phase.
    pub const DEFAULT_JMA_PHASE: i32 = 0;
    /// Largest accepted `depth`.
    pub const MAX_DEPTH: usize = 10;
    /// Jurik power used by both smoothers.
    const JMA_POWER: f64 = 0.45;

    /// Creates the indicator, validating every parameter. `source` picks the price; the
    /// source's default is [`PriceType::Weighted`] (`(high + low + 2 close) / 4`).
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `depth`,
    ///   `length` or `jma_period` is 0, `depth` is above [`Self::MAX_DEPTH`] or another length
    ///   above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `jma_phase` is outside `-100..=100`.
    pub fn new_checked(depth: usize, length: usize, jma_period: usize, jma_phase: i32, source: PriceType) -> IndicatorResult<Self> {
        check_period("depth", depth, 1)?;
        check_max(depth, Self::MAX_DEPTH)?;
        check_period("length", length, 1)?;
        check_period("jma_period", jma_period, 1)?;
        if !(-100..=100).contains(&jma_phase) {
            return Err(IndicatorError::InvalidParameter {
                name: "jma_phase",
                value: f64::from(jma_phase),
                reason: "must be in -100..=100",
            });
        }
        let num = depth * 2;
        let max_size = 2 + (1usize << (depth - 1)) * depth * 2;
        let mut periods = Vec::with_capacity(num);
        let mut cum = 2usize;
        for i in 0..num {
            periods.push(cum);
            cum += 1usize << (i / 2);
        }
        let jma = JurikMovingAverage::new_checked(jma_period, f64::from(jma_phase), Self::JMA_POWER)?;
        Ok(Self {
            depth,
            length,
            jma_period,
            jma_phase,
            source,
            periods,
            ring: vec![0.0; max_size],
            pushed: 0,
            smoothed: vec![0.0; num],
            weighted: vec![0.0; num],
            jma1: jma.clone(),
            jma2: jma,
            value: f64::NAN,
        })
    }

    /// The cycle length in bars (NaN before the first bar).
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// The output has one value per bar. A bar whose source price is not finite gives NaN at
    /// that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        depth: usize,
        length: usize,
        jma_period: usize,
        jma_phase: i32,
        source: PriceType,
    ) -> IndicatorResult<Vec<f64>> {
        let ind = Self::new_checked(depth, length, jma_period, jma_phase, source)?;
        let [out] = run_bar_cols(ind, bars, Self::usable, |x| [x.value]);
        Ok(out)
    }

    fn usable(&self, bar: &Bar) -> bool {
        self.source.extract(bar).is_finite()
    }

    /// The raw (unsmoothed) blended cycle length after pushing the newest price.
    fn raw_cycle(&mut self) -> f64 {
        let max_size = self.ring.len();
        let pushed = self.pushed;
        let count = pushed.min(max_size);
        let s = |b: usize| self.ring[b % max_size];
        let current = s(pushed - 1);
        let alpha = 2.0 / (self.length as f64 + 1.0);
        for (d, &period) in self.periods.iter().enumerate() {
            let eff = period.min(count - 1);
            let mut aux = 0.0;
            if eff > 0 {
                let mut sum_weighted = 0.0;
                let mut sum_level = 0.0;
                for i in 0..eff {
                    let b1 = pushed - eff + i;
                    let b2 = b1 + 1;
                    let val1 = s(b1);
                    let val2 = if b2 < pushed {
                        s(b2)
                    } else if pushed >= max_size {
                        s(pushed - max_size)
                    } else {
                        0.0
                    };
                    sum_weighted += (val1 - val2).abs() * (eff - i) as f64;
                    sum_level += val2;
                }
                let level_compare = (eff as f64 * current - sum_level).abs();
                let result = if sum_weighted > 0.0 { level_compare / sum_weighted } else { 0.0 };
                aux = result * ((eff + 1) as f64 / (period + 1) as f64);
            }
            self.smoothed[d] = alpha * aux + (1.0 - alpha) * self.smoothed[d];
        }
        let (mut fa, mut fb) = (1.0, 1.0);
        for (d, &sv) in self.smoothed.iter().enumerate() {
            if d % 2 == 0 {
                self.weighted[d] = fb * sv;
                fb *= 1.0 - sv;
            } else {
                self.weighted[d] = fa * sv;
                fa *= 1.0 - sv;
            }
        }
        let (mut sum_sq, mut sum_wsq) = (0.0, 0.0);
        for (w, &p) in self.weighted.iter().zip(&self.periods) {
            let wsq = w * w;
            sum_sq += wsq;
            sum_wsq += wsq * p as f64;
        }
        let blended = if sum_sq > 0.0 { sum_wsq / sum_sq } else { 0.0 };
        blended.max(1.0)
    }
}

impl Default for CompositeFractalBehavior {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_DEPTH, Self::DEFAULT_LENGTH, Self::DEFAULT_JMA_PERIOD, Self::DEFAULT_JMA_PHASE, PriceType::Weighted)
            .expect("default parameters are valid")
    }
}

impl Indicator for CompositeFractalBehavior {
    fn name(&self) -> &str {
        "CFB"
    }

    fn initialized(&self) -> bool {
        self.pushed > 0
    }

    fn has_inputs(&self) -> bool {
        self.pushed > 0
    }

    fn reset(&mut self) {
        self.ring.iter_mut().for_each(|v| *v = 0.0);
        self.pushed = 0;
        self.smoothed.iter_mut().for_each(|v| *v = 0.0);
        self.weighted.iter_mut().for_each(|v| *v = 0.0);
        self.jma1.reset();
        self.jma2.reset();
        self.value = f64::NAN;
    }
}

impl BarIndicator for CompositeFractalBehavior {
    fn update_bar(&mut self, bar: &Bar) {
        if !self.usable(bar) {
            return;
        }
        let x = self.source.extract(bar);
        let max_size = self.ring.len();
        self.ring[self.pushed % max_size] = x;
        self.pushed += 1;
        let raw = self.raw_cycle();
        let once = self.jma1.update_raw(raw);
        let twice = self.jma2.update_raw(once);
        self.value = if twice.is_finite() { twice.ceil().max(1.0) } else { f64::NAN };
    }
}

impl Display for CompositeFractalBehavior {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CFB({}, {}, {}, {}, {:?})",
            self.depth, self.length, self.jma_period, self.jma_phase, self.source
        )
    }
}
