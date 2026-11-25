//! Robust z-score (median-free, IQR based) and an expanding (session) range.

use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{Indicator, ValueIndicator};
use crate::core::types::{IndicatorError, IndicatorResult};
use crate::core::validate::check_period;

/// How [`RobustZScore`] picks the quartiles from the sorted window `s` of `n` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuartileMethod {
    /// `q1 = s[n / 4]`, `q3 = s[3 * n / 4]` (integer division, no interpolation).
    #[default]
    Index,
    /// Linear interpolation at rank `q * (n - 1)`, like [`RollingPercentile`](crate::statistics::RollingPercentile).
    Interpolate,
}

/// Rolling robust z-score: `(x - midhinge) / sigma` against the last `maxlen` values.
///
/// - `midhinge = (q1 + q3) / 2` and `sigma = (q3 - q1) / 1.349` (the IQR of a normal
///   distribution is 1.349 standard deviations).
/// - When the IQR is below `1e-12` (for example a flat window), `sigma` falls back to the
///   **sample** standard deviation about the midhinge, `sqrt(sum((s - midhinge)^2) / (n - 1))`
///   (0 for a single value). When `sigma` is not above `1e-12` the score is 0.
/// - The score is NaN until the window holds `min_samples` values.
///
/// **Score before add:** [`ValueIndicator::update_raw`] scores the new value against the
/// window *without* it, then adds it. [`Self::score`] and [`Self::add`] do the two steps
/// separately.
///
/// Streaming: each score sorts a copy of the window, O(maxlen log maxlen); memory O(maxlen).
#[derive(Debug, Clone)]
pub struct RobustZScore {
    maxlen: usize,
    min_samples: usize,
    method: QuartileMethod,
    window: RingBuffer<f64>,
    sorted: Vec<f64>,
    value: f64,
    count: usize,
}

impl RobustZScore {
    /// Window length used by the original robust z-score.
    pub const DEFAULT_MAXLEN: usize = 30;

    /// The default warm-up for a window length: `max(5, maxlen / 3)`.
    #[must_use]
    pub fn default_min_samples(maxlen: usize) -> usize {
        (maxlen / 3).max(5)
    }

    /// Creates the indicator. `min_samples = None` means [`Self::default_min_samples`].
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `maxlen` is 0 or
    /// above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD); [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// if `min_samples` is 0 or above `maxlen`.
    pub fn new_checked(maxlen: usize, min_samples: Option<usize>, method: QuartileMethod) -> IndicatorResult<Self> {
        check_period("maxlen", maxlen, 1)?;
        let min_samples = min_samples.unwrap_or_else(|| Self::default_min_samples(maxlen));
        if min_samples == 0 || min_samples > maxlen {
            return Err(IndicatorError::InvalidParameter {
                name: "min_samples",
                value: min_samples as f64,
                reason: "must be in 1..=maxlen",
            });
        }
        Ok(Self {
            maxlen,
            min_samples,
            method,
            window: RingBuffer::new(maxlen),
            sorted: Vec::with_capacity(maxlen),
            value: f64::NAN,
            count: 0,
        })
    }

    /// Batch version: for each value, its score against the values before it, then adds it.
    /// A non-finite input gives NaN and is not added.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        maxlen: usize,
        min_samples: Option<usize>,
        method: QuartileMethod,
    ) -> IndicatorResult<Vec<f64>> {
        let mut z = Self::new_checked(maxlen, min_samples, method)?;
        Ok(data.iter().map(|&x| if x.is_finite() { z.update_raw(x) } else { f64::NAN }).collect())
    }

    /// The window length.
    #[must_use]
    pub fn maxlen(&self) -> usize {
        self.maxlen
    }

    /// Values needed before a score is given.
    #[must_use]
    pub fn min_samples(&self) -> usize {
        self.min_samples
    }

    /// Number of values in the window.
    #[must_use]
    pub fn len(&self) -> usize {
        self.window.len()
    }

    /// True when the window is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.window.is_empty()
    }

    /// Scores `x` against the current window without adding it. NaN while the window holds
    /// fewer than `min_samples` values or when `x` is not finite.
    pub fn score(&mut self, x: f64) -> f64 {
        if !x.is_finite() || self.window.len() < self.min_samples {
            return f64::NAN;
        }
        self.sorted.clear();
        self.sorted.extend(self.window.iter());
        self.sorted.sort_by(f64::total_cmp);
        let s = &self.sorted;
        let n = s.len();
        let (q1, q3) = match self.method {
            QuartileMethod::Index => (s[n / 4], s[(3 * n) / 4]),
            QuartileMethod::Interpolate => (interpolate(s, 0.25), interpolate(s, 0.75)),
        };
        let iqr = q3 - q1;
        let mid = (q1 + q3) / 2.0;
        let sigma = if iqr < 1e-12 {
            if n > 1 {
                let ss = s.iter().fold(0.0, |acc, &v| acc + (v - mid) * (v - mid));
                (ss / (n - 1) as f64).sqrt()
            } else {
                0.0
            }
        } else {
            iqr / 1.349
        };
        if sigma > 1e-12 { (x - mid) / sigma } else { 0.0 }
    }

    /// Adds `x` to the window (non-finite values are ignored).
    pub fn add(&mut self, x: f64) {
        if x.is_finite() {
            self.window.push(x);
            self.count += 1;
        }
    }
}

/// Linear interpolation at rank `q * (n - 1)` of an ascending, non-empty slice.
fn interpolate(s: &[f64], q: f64) -> f64 {
    let rank = q * (s.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    s[lo] + (rank - lo as f64) * (s[hi] - s[lo])
}

impl Default for RobustZScore {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_MAXLEN, None, QuartileMethod::Index).expect("default parameters are valid")
    }
}

impl Indicator for RobustZScore {
    fn name(&self) -> &str {
        "RobustZScore"
    }

    /// True once the window holds `min_samples` values, so the next update gives a score.
    fn initialized(&self) -> bool {
        self.window.len() >= self.min_samples
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.window.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for RobustZScore {
    fn value(&self) -> f64 {
        self.value
    }

    /// Scores `x` against the window, then adds it; returns the score.
    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.value;
        }
        self.value = self.score(x);
        self.add(x);
        self.value
    }
}

impl Display for RobustZScore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RobustZScore({}, {})", self.maxlen, self.min_samples)
    }
}

/// Expanding range: the highest and lowest value since the start (or the last `reset`), for
/// example a session high and low when reset at each session start.
///
/// With `include_current = false`, [`Self::high`] and [`Self::low`] after an update are the
/// extremes of the values *before* it (NaN after the first update), which is what a breakout
/// test compares the new value against.
///
/// Streaming: O(1) per update; constant memory.
#[derive(Debug, Clone)]
pub struct ExpandingRange {
    include_current: bool,
    high: f64,
    low: f64,
    prior_high: f64,
    prior_low: f64,
    count: usize,
}

impl ExpandingRange {
    /// Creates the indicator.
    #[must_use]
    pub fn new(include_current: bool) -> Self {
        Self {
            include_current,
            high: f64::NAN,
            low: f64::NAN,
            prior_high: f64::NAN,
            prior_low: f64::NAN,
            count: 0,
        }
    }

    /// Feeds one value (non-finite values are skipped).
    pub fn update(&mut self, x: f64) {
        if !x.is_finite() {
            return;
        }
        self.prior_high = self.high;
        self.prior_low = self.low;
        self.high = if self.count == 0 { x } else { self.high.max(x) };
        self.low = if self.count == 0 { x } else { self.low.min(x) };
        self.count += 1;
    }

    /// The high: of all values so far, or of those before the last one (see the type docs).
    #[must_use]
    pub fn high(&self) -> f64 {
        if self.include_current { self.high } else { self.prior_high }
    }

    /// The low: of all values so far, or of those before the last one (see the type docs).
    #[must_use]
    pub fn low(&self) -> f64 {
        if self.include_current { self.low } else { self.prior_low }
    }

    /// Batch version: `(high, low)` per input; NaN where the input is not finite.
    #[must_use]
    pub fn compute_slice(data: &[f64], include_current: bool) -> (Vec<f64>, Vec<f64>) {
        let mut r = Self::new(include_current);
        data.iter()
            .map(|&x| {
                if x.is_finite() {
                    r.update(x);
                    (r.high(), r.low())
                } else {
                    (f64::NAN, f64::NAN)
                }
            })
            .unzip()
    }
}

impl Default for ExpandingRange {
    /// Includes the current value.
    fn default() -> Self {
        Self::new(true)
    }
}

impl Indicator for ExpandingRange {
    fn name(&self) -> &str {
        "ExpandingRange"
    }

    fn initialized(&self) -> bool {
        if self.include_current { self.count > 0 } else { self.count > 1 }
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        *self = Self::new(self.include_current);
    }
}

impl ValueIndicator for ExpandingRange {
    /// The high.
    fn value(&self) -> f64 {
        self.high()
    }

    /// Feeds one value and returns the high.
    fn update_raw(&mut self, x: f64) -> f64 {
        self.update(x);
        self.high()
    }
}

impl Display for ExpandingRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ExpandingRange")
    }
}
