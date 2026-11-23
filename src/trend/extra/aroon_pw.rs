use std::fmt::Display;

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorResult};
use crate::core::validate::check_period;

/// Aroon over a `period`-bar window, with its oscillator.
///
/// `up = 100 * (period - s_high) / period` and `down = 100 * (period - s_low) / period`,
/// where `s_high` / `s_low` count the bars since the highest high / lowest low of the last
/// `period` bars (on a tie the most recent bar wins). The oscillator is `up - down`.
///
/// It differs from taflow's [`Aroon`](crate::trend::Aroon), which looks at `period + 1`
/// bars: here the window holds `period` bars, so the lines never reach 0.
///
/// Warm-up: NaN for the first `period - 1` bars.
///
/// Ported from mihakralj/pinescript (MIT), indicators `aroon` and `aroonosc`.
///
/// Streaming: O(period) per update (the window is scanned); memory O(period).
#[derive(Debug, Clone)]
pub struct AroonPeriodWindow {
    period: usize,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
    up: f64,
    down: f64,
    count: usize,
}

/// Short name for [`AroonPeriodWindow`] (`Aroon` is taken by the `period + 1` version).
#[allow(non_camel_case_types)]
pub type AROON_PW = AroonPeriodWindow;

impl AroonPeriodWindow {
    /// Default window.
    pub const DEFAULT_PERIOD: usize = 25;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        check_period("period", period, 1)?;
        Ok(Self {
            period,
            highs: RingBuffer::new(period),
            lows: RingBuffer::new(period),
            up: f64::NAN,
            down: f64::NAN,
            count: 0,
        })
    }

    /// The oscillator `up - down` (NaN until `period` bars).
    pub fn value(&self) -> f64 {
        self.up - self.down
    }

    /// Aroon up (NaN until `period` bars).
    pub fn up(&self) -> f64 {
        self.up
    }

    /// Aroon down (NaN until `period` bars).
    pub fn down(&self) -> f64 {
        self.down
    }

    /// Offset (`<= 0`) of the extreme of `buf`; `better(v, best)` keeps the later of ties.
    fn offset(buf: &RingBuffer<f64>, better: impl Fn(f64, f64) -> bool) -> f64 {
        let mut best_k = 0;
        let mut best = f64::NAN;
        for (k, v) in buf.iter().enumerate() {
            if k == 0 || better(v, best) {
                best_k = k;
                best = v;
            }
        }
        best_k as f64 - (buf.len() as f64 - 1.0)
    }

    /// Feeds one bar given as high and low; returns the oscillator.
    /// A non-finite input leaves the state unchanged.
    pub fn update_hl(&mut self, high: f64, low: f64) -> f64 {
        if !(high.is_finite() && low.is_finite()) {
            return self.value();
        }
        self.highs.push(high);
        self.lows.push(low);
        self.count += 1;
        if self.highs.is_full() {
            let p = self.period as f64;
            let hp = Self::offset(&self.highs, |v, best| v >= best);
            let lp = Self::offset(&self.lows, |v, best| v <= best);
            self.up = (100.0 * (p + hp)) / p;
            self.down = (100.0 * (p + lp)) / p;
        }
        self.value()
    }

    /// Batch version: runs the streaming indicator over `bars` (uses high and low).
    ///
    /// Returns `(up, down, oscillator)`, one value per bar. A bar with a non-finite high or
    /// low gives NaN at that position in all three and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(bars: &[Bar], period: usize) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(period)?;
        let n = bars.len();
        let (mut u, mut d, mut o) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for b in bars {
            if b.high.is_finite() && b.low.is_finite() {
                o.push(ind.update_hl(b.high, b.low));
                u.push(ind.up);
                d.push(ind.down);
            } else {
                for v in [&mut u, &mut d, &mut o] {
                    v.push(f64::NAN);
                }
            }
        }
        Ok((u, d, o))
    }
}

impl Default for AroonPeriodWindow {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("valid defaults")
    }
}

impl Indicator for AroonPeriodWindow {
    fn name(&self) -> &str {
        "AROON_PW"
    }

    fn initialized(&self) -> bool {
        self.up.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.highs.clear();
        self.lows.clear();
        self.up = f64::NAN;
        self.down = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for AroonPeriodWindow {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_hl(bar.high, bar.low);
    }
}

impl Display for AroonPeriodWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "AROON_PW({})", self.period)
    }
}
