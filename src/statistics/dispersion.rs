use crate::core::traits::Indicator;
use crate::statistics::correlation::Correlation;

/// Rolling variance of a data slice over a given lookback period
pub fn rolling_variance_slice(data: &[f64], period: usize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if period < 2 || n < period {
        return out;
    }

    let p = period as f64;
    for i in (period - 1)..n {
        let window = &data[(i + 1 - period)..=i];
        let mean = window.iter().sum::<f64>() / p;
        let var = window.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / p;
        out[i] = var;
    }

    out
}

/// Rolling standard deviation of a data slice over a given lookback period
pub fn rolling_stdev_slice(data: &[f64], period: usize) -> Vec<f64> {
    let mut var = rolling_variance_slice(data, period);
    for v in var.iter_mut() {
        if v.is_finite() {
            *v = v.sqrt();
        }
    }
    var
}

/// Rolling median of a data slice over a given lookback period
pub fn rolling_median_slice(data: &[f64], period: usize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 || n < period {
        return out;
    }

    for i in (period - 1)..n {
        let mut window: Vec<f64> = data[(i + 1 - period)..=i].to_vec();
        window.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        out[i] = if period % 2 == 1 {
            window[period / 2]
        } else {
            (window[period / 2 - 1] + window[period / 2]) * 0.5
        };
    }

    out
}

/// Rolling mode of a data slice discretized into bins
pub fn rolling_mode_slice(data: &[f64], period: usize, bins: usize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if period == 0 || bins == 0 || n < period {
        return out;
    }

    for i in (period - 1)..n {
        let window = &data[(i + 1 - period)..=i];
        let min_val = window.iter().copied().fold(f64::INFINITY, f64::min);
        let max_val = window.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        if max_val > min_val {
            let bin_width = (max_val - min_val) / (bins as f64);
            let mut counts = vec![0usize; bins];

            for &val in window {
                let mut b = ((val - min_val) / bin_width).floor() as usize;
                if b >= bins {
                    b = bins - 1;
                }
                counts[b] += 1;
            }

            let mut max_count = 0;
            let mut mode_bin = 0;
            for (idx, &cnt) in counts.iter().enumerate() {
                if cnt > max_count {
                    max_count = cnt;
                    mode_bin = idx;
                }
            }

            out[i] = min_val + (mode_bin as f64 + 0.5) * bin_width;
        } else {
            out[i] = min_val;
        }
    }

    out
}

/// Rolling beta of asset returns against market returns
pub fn rolling_beta_slice(asset: &[f64], market: &[f64], period: usize) -> Vec<f64> {
    let n = asset.len().min(market.len());
    let mut out = vec![f64::NAN; n];
    if period < 2 || n < period {
        return out;
    }

    let mut correl = match Correlation::new_checked(period) {
        Ok(c) => c,
        Err(_) => return out,
    };

    for i in 0..n {
        let (_, b) = correl.update(asset[i], market[i]);
        if correl.initialized() {
            out[i] = b;
        }
    }

    out
}

/// Rolling correlation between two data series
pub fn rolling_correlation_slice(data1: &[f64], data2: &[f64], period: usize) -> Vec<f64> {
    let n = data1.len().min(data2.len());
    let mut out = vec![f64::NAN; n];
    if period < 2 || n < period {
        return out;
    }

    let mut correl = match Correlation::new_checked(period) {
        Ok(c) => c,
        Err(_) => return out,
    };

    for i in 0..n {
        let (c, _) = correl.update(data1[i], data2[i]);
        if correl.initialized() {
            out[i] = c;
        }
    }

    out
}


// =========================================================================
// Streaming versions of the rolling statistics above.
// (Rolling correlation and beta already stream via `Correlation`.)
// =========================================================================

use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::ValueIndicator;
use crate::core::types::IndicatorResult;

/// Rolling population variance and standard deviation (streaming, O(1) per update).
/// Same values as [`rolling_variance_slice`] / [`rolling_stdev_slice`] (within rounding).
#[derive(Debug, Clone)]
pub struct RollingVariance {
    period: usize,
    buf: RingBuffer<f64>,
    mean: f64,
    m2: f64,
    value: f64,
    since_reseed: usize,
}

impl RollingVariance {
    pub const DEFAULT_PERIOD: usize = 20;
    /// Recompute mean and spread exactly from the window every this many updates.
    pub const RESEED_INTERVAL: usize = 10_000;

    /// Creates the indicator, validating `period`.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) /
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `period`
    /// is below 2 or too large.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 2)?;
        Ok(Self { period, buf: RingBuffer::new(period), mean: 0.0, m2: 0.0, value: f64::NAN, since_reseed: 0 })
    }

    /// Population variance (same as `value()`).
    pub fn variance(&self) -> f64 {
        self.value
    }

    /// Population standard deviation.
    pub fn stdev(&self) -> f64 {
        self.value.sqrt()
    }
}

impl Default for RollingVariance {
    /// Settings: 20.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for RollingVariance {
    fn name(&self) -> &str {
        "RollingVariance"
    }
    fn initialized(&self) -> bool {
        self.buf.len() == self.period
    }
    fn has_inputs(&self) -> bool {
        !self.buf.is_empty()
    }
    fn reset(&mut self) {
        self.buf.clear();
        self.mean = 0.0;
        self.m2 = 0.0;
        self.value = f64::NAN;
        self.since_reseed = 0;
    }
}

impl ValueIndicator for RollingVariance {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }
        // Sliding Welford update (numerically stable), with a periodic exact recompute.
        if let Some(old) = self.buf.push(val) {
            let n = self.buf.len() as f64;
            let old_mean = self.mean;
            self.mean += (val - old) / n;
            self.m2 += (val - old) * (val - self.mean + old - old_mean);
        } else {
            let k = self.buf.len() as f64;
            let delta = val - self.mean;
            self.mean += delta / k;
            self.m2 += delta * (val - self.mean);
        }
        self.since_reseed += 1;
        if self.since_reseed >= Self::RESEED_INTERVAL {
            let n = self.buf.len() as f64;
            self.mean = self.buf.sum() / n;
            self.m2 = self.buf.iter().map(|x| (x - self.mean).powi(2)).sum();
            self.since_reseed = 0;
        }
        self.m2 = self.m2.max(0.0);
        self.value = if self.buf.len() == self.period { self.m2 / self.period as f64 } else { f64::NAN };
        self.value
    }
}

/// Rolling median (streaming). Same values as [`rolling_median_slice`].
/// Sorts the window each update: O(`period` log `period`).
#[derive(Debug, Clone)]
pub struct RollingMedian {
    period: usize,
    buf: RingBuffer<f64>,
    value: f64,
}

impl RollingMedian {
    /// Creates the indicator, validating `period`.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or too large.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        Ok(Self { period, buf: RingBuffer::new(period), value: f64::NAN })
    }
}

impl Indicator for RollingMedian {
    fn name(&self) -> &str {
        "RollingMedian"
    }
    fn initialized(&self) -> bool {
        self.buf.len() == self.period
    }
    fn has_inputs(&self) -> bool {
        !self.buf.is_empty()
    }
    fn reset(&mut self) {
        self.buf.clear();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for RollingMedian {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }
        self.buf.push(val);
        if self.buf.len() == self.period {
            self.value = crate::core::rolling::median(&self.buf);
        }
        self.value
    }
}

/// Rolling mode (streaming): centre of the most populated of `bins` equal-width bins.
/// Same values as [`rolling_mode_slice`]. O(`period`) per update.
#[derive(Debug, Clone)]
pub struct RollingMode {
    period: usize,
    bins: usize,
    buf: RingBuffer<f64>,
    value: f64,
}

impl RollingMode {
    /// Creates the indicator, validating `period` and `bins`.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` or
    /// `bins` is 0 or too large.
    pub fn new_checked(period: usize, bins: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        crate::core::validate::check_period("bins", bins, 1)?;
        Ok(Self { period, bins, buf: RingBuffer::new(period), value: f64::NAN })
    }
}

impl Indicator for RollingMode {
    fn name(&self) -> &str {
        "RollingMode"
    }
    fn initialized(&self) -> bool {
        self.buf.len() == self.period
    }
    fn has_inputs(&self) -> bool {
        !self.buf.is_empty()
    }
    fn reset(&mut self) {
        self.buf.clear();
        self.value = f64::NAN;
    }
}

impl ValueIndicator for RollingMode {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }
        self.buf.push(val);
        if self.buf.len() < self.period {
            return self.value;
        }
        let (lo, hi) = crate::core::rolling::min_max(&self.buf);
        self.value = if hi > lo {
            let width = (hi - lo) / self.bins as f64;
            let mut counts = vec![0usize; self.bins];
            for x in self.buf.iter() {
                let b = (((x - lo) / width).floor() as usize).min(self.bins - 1);
                counts[b] += 1;
            }
            let mut best = (0, 0);
            for (idx, &c) in counts.iter().enumerate() {
                if c > best.1 {
                    best = (idx, c);
                }
            }
            lo + (best.0 as f64 + 0.5) * width
        } else {
            lo
        };
        self.value
    }
}

pub type VAR = RollingVariance;
pub type MEDIAN = RollingMedian;
pub type MODE = RollingMode;
