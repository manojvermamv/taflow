use std::fmt::Display;

use super::common::{check_min, columns, UltraSmooth};
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorResult, PriceType};
use crate::core::validate::check_period;

/// Ehlers' Ultimate Bands (UBANDS).
///
/// The middle line is Ehlers' two-pole ultrasmooth filter of the price over `length`. The
/// bands sit `multiplier` times the root mean square of the residuals `price - middle` over
/// the last `length` bars (fewer during warm-up) above and below it.
///
/// The filter passes the first two prices straight through, so there is a value from the
/// first bar on (with zero band width on that bar).
///
/// Ported from mihakralj/pinescript (MIT), indicator `ubands`.
///
/// Streaming: the filter is O(1); the RMS scans the residual window (O(length)) per update.
/// Memory O(length).
#[derive(Debug, Clone)]
pub struct UltimateBands {
    length: usize,
    multiplier: f64,
    smooth: UltraSmooth,
    residuals: RingBuffer<f64>,
    middle: f64,
    upper: f64,
    lower: f64,
}

/// Short name for [`UltimateBands`].
pub type UBANDS = UltimateBands;

impl UltimateBands {
    /// Default length.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Default RMS multiplier.
    pub const DEFAULT_MULTIPLIER: f64 = 1.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0
    ///   or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `multiplier` is not finite or below 0.01.
    pub fn new_checked(length: usize, multiplier: f64) -> IndicatorResult<Self> {
        check_period("length", length, 1)?;
        check_min("multiplier", multiplier, 0.01, "must be finite and >= 0.01")?;
        Ok(Self {
            length,
            multiplier,
            smooth: UltraSmooth::new(length),
            residuals: RingBuffer::new(length),
            middle: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Middle line: the ultrasmooth filter.
    pub fn middle(&self) -> f64 {
        self.middle
    }

    /// Upper band.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower band.
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `data`.
    ///
    /// Returns `(middle, upper, lower)`, one value per input. A non-finite input gives NaN at
    /// that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice(
        data: &[f64],
        length: usize,
        multiplier: f64,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(length, multiplier)?;
        let [m, u, l] = columns(data.iter().map(|&x| {
            if x.is_finite() {
                ind.update_raw(x);
                [ind.middle, ind.upper, ind.lower]
            } else {
                [f64::NAN; 3]
            }
        }));
        Ok((m, u, l))
    }
}

impl Default for UltimateBands {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH, Self::DEFAULT_MULTIPLIER).expect("default parameters are valid")
    }
}

impl Indicator for UltimateBands {
    fn name(&self) -> &str {
        "UBANDS"
    }

    fn initialized(&self) -> bool {
        self.middle.is_finite()
    }

    fn has_inputs(&self) -> bool {
        !self.residuals.is_empty()
    }

    fn reset(&mut self) {
        self.smooth.reset();
        self.residuals.clear();
        self.middle = f64::NAN;
        self.upper = f64::NAN;
        self.lower = f64::NAN;
    }
}

impl ValueIndicator for UltimateBands {
    /// The middle line.
    fn value(&self) -> f64 {
        self.middle
    }

    fn update_raw(&mut self, x: f64) -> f64 {
        if !x.is_finite() {
            return self.middle;
        }
        let mid = self.smooth.update(x);
        self.residuals.push(x - mid);
        let mut sum_sq = 0.0;
        for k in 0..self.residuals.len() {
            let r = self.residuals.get_back(k).unwrap_or(0.0);
            sum_sq += r * r;
        }
        let rms = (sum_sq / self.residuals.len() as f64).sqrt();
        self.middle = mid;
        self.upper = mid + self.multiplier * rms;
        self.lower = mid - self.multiplier * rms;
        self.middle
    }
}

impl Display for UltimateBands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UBANDS({}, {})", self.length, self.multiplier)
    }
}

/// Ehlers' Ultimate Channel (UCHANNEL).
///
/// The middle line is Ehlers' two-pole ultrasmooth filter of the source price over `length`.
/// The channel half-width is `multiplier` times the same filter, over `str_length`, of a
/// true range anchored on the previous source price:
/// `max(high, prev) - min(low, prev)` (on the first bar, `high - low`).
///
/// Both filters pass their first two inputs straight through, so there is a value from the
/// first bar on. The high and low always come from the bar's high and low; `source` (the
/// close by default) sets the centre line and the true-range anchor.
///
/// Ported from mihakralj/pinescript (MIT), indicator `uchannel`.
///
/// Streaming: O(1) per update; memory O(1).
#[derive(Debug, Clone)]
pub struct UltimateChannel {
    str_length: usize,
    length: usize,
    multiplier: f64,
    source: PriceType,
    range: UltraSmooth,
    center: UltraSmooth,
    prev_center: f64,
    count: usize,
    middle: f64,
    upper: f64,
    lower: f64,
}

/// Short name for [`UltimateChannel`].
pub type UCHANNEL = UltimateChannel;

impl UltimateChannel {
    /// Default smoothing length of the true range.
    pub const DEFAULT_STR_LENGTH: usize = 20;
    /// Default smoothing length of the centre line.
    pub const DEFAULT_LENGTH: usize = 20;
    /// Default number of smoothed true ranges in the half-width.
    pub const DEFAULT_MULTIPLIER: f64 = 1.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `str_length`
    ///   or `length` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    /// - [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
    ///   `multiplier` is not finite or below 0.01.
    pub fn new_checked(str_length: usize, length: usize, multiplier: f64, source: PriceType) -> IndicatorResult<Self> {
        check_period("str_length", str_length, 1)?;
        check_period("length", length, 1)?;
        check_min("multiplier", multiplier, 0.01, "must be finite and >= 0.01")?;
        Ok(Self {
            str_length,
            length,
            multiplier,
            source,
            range: UltraSmooth::new(str_length),
            center: UltraSmooth::new(length),
            prev_center: f64::NAN,
            count: 0,
            middle: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    /// Middle line (the main output).
    pub fn value(&self) -> f64 {
        self.middle
    }

    /// Middle line: the smoothed source.
    pub fn middle(&self) -> f64 {
        self.middle
    }

    /// Upper channel line.
    pub fn upper(&self) -> f64 {
        self.upper
    }

    /// Lower channel line.
    pub fn lower(&self) -> f64 {
        self.lower
    }

    /// Batch version: runs the streaming indicator over `bars`.
    ///
    /// Returns `(middle, upper, lower)`, one value per bar. A bar with a non-finite high, low
    /// or source price gives NaN at that position and does not change the state.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_bars(
        bars: &[Bar],
        str_length: usize,
        length: usize,
        multiplier: f64,
        source: PriceType,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut ind = Self::new_checked(str_length, length, multiplier, source)?;
        let [m, u, l] = columns(bars.iter().map(|b| {
            if ind.usable(b) {
                ind.update_bar(b);
                [ind.middle, ind.upper, ind.lower]
            } else {
                [f64::NAN; 3]
            }
        }));
        Ok((m, u, l))
    }

    fn usable(&self, bar: &Bar) -> bool {
        bar.high.is_finite() && bar.low.is_finite() && self.source.extract(bar).is_finite()
    }
}

impl Default for UltimateChannel {
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_STR_LENGTH, Self::DEFAULT_LENGTH, Self::DEFAULT_MULTIPLIER, PriceType::Close)
            .expect("default parameters are valid")
    }
}

impl Indicator for UltimateChannel {
    fn name(&self) -> &str {
        "UCHANNEL"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.range.reset();
        self.center.reset();
        self.prev_center = f64::NAN;
        self.count = 0;
        self.middle = f64::NAN;
        self.upper = f64::NAN;
        self.lower = f64::NAN;
    }
}

impl BarIndicator for UltimateChannel {
    fn update_bar(&mut self, bar: &Bar) {
        if !self.usable(bar) {
            return;
        }
        let (h, l, c) = (bar.high, bar.low, self.source.extract(bar));
        let (th, tl) = if self.count > 0 {
            (h.max(self.prev_center), l.min(self.prev_center))
        } else {
            (h, l)
        };
        let str_value = self.range.update(th - tl);
        let mid = self.center.update(c);
        self.prev_center = c;
        self.count += 1;
        self.middle = mid;
        self.upper = mid + self.multiplier * str_value;
        self.lower = mid - self.multiplier * str_value;
    }
}

impl Display for UltimateChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UCHANNEL({}, {}, {})", self.str_length, self.length, self.multiplier)
    }
}
