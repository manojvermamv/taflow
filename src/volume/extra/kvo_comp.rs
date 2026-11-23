use std::fmt::Display;

use super::common::run_bars;
use crate::core::compensated::WARMUP_EPSILON;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Klinger Volume Oscillator with a range multiplier and bias-corrected averages (KVO_COMP).
///
/// Volume force per bar: `trend * volume * cm`, where `trend` is `+1` after `hlc3` rises and
/// `-1` after it falls (an unchanged `hlc3` keeps the last trend; it starts at `+1`), and
/// `cm = |2 * (high - close) / (high - low) - 1|` (0 for a bar with no range). The oscillator
/// is a fast minus a slow exponential average of the force (smoothing factors
/// `2 / (length + 1)`), with a signal line (an exponential average of the oscillator) and the
/// histogram `kvo - signal`.
///
/// The averages start at 0 with a bias-corrected warm-up (the raw average divided by
/// `1 - (1 - alpha)^n`). The correction ends for all three together once the signal
/// average's `(1 - alpha)^n` has fallen to `1e-10` or below on an earlier bar. There is a
/// value from the first bar on.
///
/// This differs from taflow's [`KVO`](crate::volume::KVO), whose force is `±volume * 100`
/// with no range multiplier, whose trend is negative on an unchanged `hlc3`, and whose
/// averages start from an SMA seed.
///
/// Ported from mihakralj/pinescript (MIT), indicator `kvo`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct KlingerCompensatedOscillator {
    fast_period: usize,
    slow_period: usize,
    signal_period: usize,
    alpha: [f64; 3],
    decay: [f64; 3],
    raw: [f64; 3],
    warmup: bool,
    trend: f64,
    prev_hlc3: f64,
    kvo: f64,
    signal: f64,
    count: usize,
}

/// Short name for [`KlingerCompensatedOscillator`] (`KVO` is taken by
/// [`KlingerVolumeOscillator`](crate::volume::KlingerVolumeOscillator)).
#[allow(non_camel_case_types)]
pub type KVO_COMP = KlingerCompensatedOscillator;

impl KlingerCompensatedOscillator {
    /// Default fast length.
    pub const DEFAULT_FAST_PERIOD: usize = 34;
    /// Default slow length.
    pub const DEFAULT_SLOW_PERIOD: usize = 55;
    /// Default signal length.
    pub const DEFAULT_SIGNAL_PERIOD: usize = 13;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(fast_period: usize, slow_period: usize, signal_period: usize) -> IndicatorResult<Self> {
        check_period("fast_period", fast_period, 1)?;
        check_period("slow_period", slow_period, 1)?;
        check_period("signal_period", signal_period, 1)?;
        Ok(Self {
            fast_period,
            slow_period,
            signal_period,
            alpha: [fast_period, slow_period, signal_period].map(|p| 2.0 / (p as f64 + 1.0)),
            decay: [1.0; 3],
            raw: [0.0; 3],
            warmup: true,
            trend: 1.0,
            prev_hlc3: f64::NAN,
            kvo: f64::NAN,
            signal: f64::NAN,
            count: 0,
        })
    }

    /// Oscillator line (the main output).
    pub fn value(&self) -> f64 {
        self.kvo
    }

    /// Oscillator line.
    pub fn kvo(&self) -> f64 {
        self.kvo
    }

    /// Signal line.
    pub fn signal(&self) -> f64 {
        self.signal
    }

    /// Histogram: `kvo - signal`.
    pub fn histogram(&self) -> f64 {
        self.kvo - self.signal
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(kvo, signal, histogram)`, one value per bar. A bar with a non-finite high,
    /// low, close or volume gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        fast_period: usize,
        slow_period: usize,
        signal_period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(fast_period, slow_period, signal_period)?;
        let [k, s, h] = run_bars(&mut ind, bars, |_, b| Self::usable(b), |x, b| {
            x.update_bar(b);
            [x.kvo, x.signal, x.histogram()]
        });
        Ok((k, s, h))
    }

    fn usable(bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && bar.close.is_finite() && bar.volume.is_finite()
    }
}

impl Default for KlingerCompensatedOscillator {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_FAST_PERIOD, Self::DEFAULT_SLOW_PERIOD, Self::DEFAULT_SIGNAL_PERIOD)
            .expect("default parameters are valid")
    }
}

impl Indicator for KlingerCompensatedOscillator {
    fn name(&self) -> &str {
        "KVO_COMP"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.decay = [1.0; 3];
        self.raw = [0.0; 3];
        self.warmup = true;
        self.trend = 1.0;
        self.prev_hlc3 = f64::NAN;
        self.kvo = f64::NAN;
        self.signal = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for KlingerCompensatedOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        if !Self::usable(bar) {
            return;
        }
        let (high, low, close) = (bar.high, bar.low, bar.close);
        let hlc3 = (high + low + close) / 3.0;
        let prev = if self.count > 0 { self.prev_hlc3 } else { hlc3 };
        if hlc3 > prev {
            self.trend = 1.0;
        } else if hlc3 < prev {
            self.trend = -1.0;
        }
        self.prev_hlc3 = hlc3;
        let range = high - low;
        let cm = if range > 0.0 { (2.0 * ((range - (close - low)) / range) - 1.0).abs() } else { 0.0 };
        let dm = self.trend * bar.volume * cm;

        let a = self.alpha;
        self.raw[0] = a[0] * (dm - self.raw[0]) + self.raw[0];
        self.raw[1] = a[1] * (dm - self.raw[1]) + self.raw[1];
        let (fast, slow) = if self.warmup {
            self.decay[0] *= 1.0 - a[0];
            self.decay[1] *= 1.0 - a[1];
            let fast = 1.0 / (1.0 - self.decay[0]) * self.raw[0];
            let slow = 1.0 / (1.0 - self.decay[1]) * self.raw[1];
            // The flag reads the signal decay of the previous bar, as in the source.
            self.warmup = self.decay[2] > WARMUP_EPSILON;
            (fast, slow)
        } else {
            (self.raw[0], self.raw[1])
        };
        let kvo = fast - slow;
        self.raw[2] = a[2] * (kvo - self.raw[2]) + self.raw[2];
        self.signal = if self.warmup {
            self.decay[2] *= 1.0 - a[2];
            1.0 / (1.0 - self.decay[2]) * self.raw[2]
        } else {
            self.raw[2]
        };
        self.kvo = kvo;
        self.count += 1;
    }
}

impl Display for KlingerCompensatedOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KVO_COMP({}, {}, {})", self.fast_period, self.slow_period, self.signal_period)
    }
}
