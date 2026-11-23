use std::fmt::Display;
use crate::average::ema::ExponentialMovingAverage;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::volatility::bb::BollingerBands;

/// Chaikin Volatility
///
/// Measures the percentage change in the exponential moving average of the
/// high-low range over a given period:
/// 1. hl_ema = EMA(High - Low, ema_period)
/// 2. Chaikin Volatility = 100 * (hl_ema\[t\] - hl_ema\[t - roc_period\]) / hl_ema\[t - roc_period\]
#[derive(Debug, Clone)]
pub struct ChaikinVolatility {
    ema_period: usize,
    roc_period: usize,
    ema: ExponentialMovingAverage,
    buf: RingBuffer<f64>,
    value: f64,
    count: usize,
}

impl ChaikinVolatility {
    pub const DEFAULT_EMA_PERIOD: usize = 10;
    pub const DEFAULT_ROC_PERIOD: usize = 10;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(ema_period: usize, roc_period: usize) -> Self {
        Self::new_checked(ema_period, roc_period).expect("Invalid Chaikin Volatility parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_EMA_PERIOD, Self::DEFAULT_ROC_PERIOD)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(ema_period: usize, roc_period: usize) -> IndicatorResult<Self> {
        if ema_period == 0 || roc_period == 0 {
            return Err(IndicatorError::CalculationError(
                "Periods must be greater than 0".to_string(),
            ));
        }

        Ok(Self {
            ema_period,
            roc_period,
            ema: ExponentialMovingAverage::new_checked(ema_period)?,
            buf: RingBuffer::new(roc_period + 1),
            value: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn update(&mut self, high: f64, low: f64) -> f64 {
        if !high.is_finite() || !low.is_finite() {
            return self.value;
        }

        self.count += 1;
        let span = high - low;
        let e = self.ema.update_raw(span);
        self.buf.push(e);

        if self.count >= self.ema_period + self.roc_period {
            let prev_e = self.buf.oldest().unwrap_or(e);
            if prev_e.abs() > 1e-12 {
                self.value = 100.0 * (e - prev_e) / prev_e;
            } else {
                self.value = 0.0;
            }
        }

        self.value
    }

    pub fn compute_slice(
        high: &[f64],
        low: &[f64],
        ema_period: usize,
        roc_period: usize,
    ) -> IndicatorResult<Vec<f64>> {
        let n = high.len().min(low.len());
        let mut cv = Self::new_checked(ema_period, roc_period)?;
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            out.push(cv.update(high[i], low[i]));
        }

        Ok(out)
    }
}

impl Indicator for ChaikinVolatility {
    fn name(&self) -> &str {
        "ChaikinVolatility"
    }

    fn initialized(&self) -> bool {
        self.count >= self.ema_period + self.roc_period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.ema.reset();
        self.buf.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for ChaikinVolatility {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.high, bar.low);
    }
}

impl ValueIndicator for ChaikinVolatility {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val, 0.0)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl Display for ChaikinVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ChaikinVolatility({}, {})", self.ema_period, self.roc_period)
    }
}

/// Mass Index
///
/// Predicts trend reversals by examining the range between high and low prices:
/// Ratio = EMA(High - Low, 9) / EMA(EMA(High - Low, 9), 9)
/// Mass Index = sum(Ratio, length)
#[derive(Debug, Clone)]
pub struct MassIndex {
    length: usize,
    e1: ExponentialMovingAverage,
    e2: ExponentialMovingAverage,
    ratio_buf: RingBuffer<f64>,
    sum_ratio: f64,
    value: f64,
    count: usize,
}

impl MassIndex {
    pub const DEFAULT_LENGTH: usize = 25;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(length: usize) -> Self {
        Self::new_checked(length).expect("Invalid MassIndex parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_LENGTH)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        if length == 0 {
            return Err(IndicatorError::CalculationError(
                "Length must be greater than 0".to_string(),
            ));
        }

        Ok(Self {
            length,
            e1: ExponentialMovingAverage::new_checked(9)?,
            e2: ExponentialMovingAverage::new_checked(9)?,
            ratio_buf: RingBuffer::new(length),
            sum_ratio: 0.0,
            value: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn update(&mut self, high: f64, low: f64) -> f64 {
        if !high.is_finite() || !low.is_finite() {
            return self.value;
        }

        self.count += 1;
        let span = high - low;
        let v1 = self.e1.update_raw(span);
        let v2 = self.e2.update_raw(v1);

        let ratio = if v2.abs() > 1e-12 { v1 / v2 } else { 1.0 };

        if let Some(old) = self.ratio_buf.push(ratio) {
            self.sum_ratio -= old;
        }
        self.sum_ratio += ratio;

        if self.count >= 18 + self.length {
            self.value = self.sum_ratio;
        }

        self.value
    }

    pub fn compute_slice(high: &[f64], low: &[f64], length: usize) -> IndicatorResult<Vec<f64>> {
        let n = high.len().min(low.len());
        let mut mi = Self::new_checked(length)?;
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            out.push(mi.update(high[i], low[i]));
        }

        Ok(out)
    }
}

impl Indicator for MassIndex {
    fn name(&self) -> &str {
        "MassIndex"
    }

    fn initialized(&self) -> bool {
        self.count >= 18 + self.length
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.e1.reset();
        self.e2.reset();
        self.ratio_buf.clear();
        self.sum_ratio = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for MassIndex {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.high, bar.low);
    }
}

impl ValueIndicator for MassIndex {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val, 0.0)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl Display for MassIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MassIndex({})", self.length)
    }
}

/// Median Bands
///
/// Computes Median baseline flanked by ATR bands and EMA of Median:
/// - Median = rolling median of HL2 (or source)
/// - Upper = Median + atr_mult * ATR(atr_length)
/// - Lower = Median - atr_mult * ATR(atr_length)
/// - EMA = EMA(Median, median_length)
pub fn median_bands_slice(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    median_length: usize,
    atr_length: usize,
    atr_mult: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = high.len().min(low.len()).min(close.len());
    let mut med_out = vec![f64::NAN; n];
    let mut upper_out = vec![f64::NAN; n];
    let mut lower_out = vec![f64::NAN; n];
    let mut ema_out = vec![f64::NAN; n];

    if median_length == 0 || atr_length == 0 || n < median_length.max(atr_length) {
        return (med_out, upper_out, lower_out, ema_out);
    }

    let mut hl2 = vec![0.0; n];
    for i in 0..n {
        hl2[i] = (high[i] + low[i]) * 0.5;
    }

    // Rolling median
    for i in (median_length - 1)..n {
        let mut window: Vec<f64> = hl2[(i + 1 - median_length)..=i].to_vec();
        window.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let m = if median_length % 2 == 1 {
            window[median_length / 2]
        } else {
            (window[median_length / 2 - 1] + window[median_length / 2]) * 0.5
        };
        med_out[i] = m;
    }

    // True Range & ATR Wilder
    let mut tr = vec![0.0; n];
    tr[0] = high[0] - low[0];
    for i in 1..n {
        let hl = high[i] - low[i];
        let hc = (high[i] - close[i - 1]).abs();
        let lc = (low[i] - close[i - 1]).abs();
        tr[i] = hl.max(hc).max(lc);
    }

    let mut atr = vec![f64::NAN; n];
    let mut s_tr: f64 = tr.iter().take(atr_length).sum();
    s_tr /= atr_length as f64;
    atr[atr_length - 1] = s_tr;

    let p = atr_length as f64;
    for i in atr_length..n {
        s_tr = (s_tr * (p - 1.0) + tr[i]) / p;
        atr[i] = s_tr;
    }

    // Bands & EMA of Median
    let mut ema = match ExponentialMovingAverage::new_checked(median_length) {
        Ok(e) => e,
        Err(_) => return (med_out, upper_out, lower_out, ema_out),
    };

    for i in 0..n {
        let m = med_out[i];
        if m.is_finite() {
            let e = ema.update_raw(m);
            ema_out[i] = e;
            if atr[i].is_finite() {
                let spread = atr[i] * atr_mult;
                upper_out[i] = m + spread;
                lower_out[i] = m - spread;
            }
        }
    }

    (med_out, upper_out, lower_out, ema_out)
}

/// Random Walk Index (RWI)
///
/// Designed by Michael Poulos:
/// - RWI High = (High\[t\] - Low\[t - period\]) / (ATR * sqrt(period))
/// - RWI Low = (High\[t - period\] - Low\[t\]) / (ATR * sqrt(period))
pub fn random_walk_index_slice(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = high.len().min(low.len()).min(close.len());
    let mut rh = vec![f64::NAN; n];
    let mut rl = vec![f64::NAN; n];

    if period == 0 || n <= period {
        return (rh, rl);
    }

    // True Range
    let mut tr = vec![0.0; n];
    tr[0] = high[0] - low[0];
    for i in 1..n {
        let hl = high[i] - low[i];
        let hc = (high[i] - close[i - 1]).abs();
        let lc = (low[i] - close[i - 1]).abs();
        tr[i] = hl.max(hc).max(lc);
    }

    // SMA of TR
    let mut atr = vec![f64::NAN; n];
    let mut sum: f64 = tr[..period].iter().sum();
    atr[period - 1] = sum / (period as f64);

    for i in period..n {
        sum += tr[i] - tr[i - period];
        atr[i] = sum / (period as f64);
    }

    let sq = (period as f64).sqrt();
    for i in period..n {
        if atr[i] > 1e-12 {
            let denom = atr[i] * sq;
            rh[i] = (high[i] - low[i - period]) / denom;
            rl[i] = (high[i - period] - low[i]) / denom;
        }
    }

    (rh, rl)
}

/// Bollinger Bands %B Slice
pub fn bbands_percent_b_slice(data: &[f64], period: usize, std_dev: f64) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    let mut bb = match BollingerBands::new_checked(period, std_dev) {
        Ok(b) => b,
        Err(_) => return out,
    };

    for i in 0..n {
        bb.update_raw(data[i]);
        if bb.initialized() {
            out[i] = bb.percent_b();
        }
    }

    out
}

/// Bollinger Bands Bandwidth Slice
pub fn bbands_bandwidth_slice(data: &[f64], period: usize, std_dev: f64) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    let mut bb = match BollingerBands::new_checked(period, std_dev) {
        Ok(b) => b,
        Err(_) => return out,
    };

    for i in 0..n {
        bb.update_raw(data[i]);
        if bb.initialized() {
            out[i] = bb.bandwidth();
        }
    }

    out
}

impl Default for ChaikinVolatility {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for MassIndex {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

// =========================================================================
// Streaming versions of median_bands_slice / random_walk_index_slice.
// =========================================================================

/// Median Bands (streaming): rolling median of (high + low) / 2, bands at
/// median +/- `atr_mult` x ATR, plus an EMA of the median. Same values as
/// [`median_bands_slice`]. The median costs O(`median_length` log `median_length`) per bar.
#[derive(Debug, Clone)]
pub struct MedianBands {
    median_length: usize,
    atr_length: usize,
    atr_mult: f64,
    hl2: RingBuffer<f64>,
    ema: ExponentialMovingAverage,
    prev_close: Option<f64>,
    atr_seed: f64,
    atr: f64,
    median: f64,
    upper: f64,
    lower: f64,
    ema_val: f64,
    count: usize,
}

impl MedianBands {
    pub const DEFAULT_MEDIAN_LENGTH: usize = 20;
    pub const DEFAULT_ATR_LENGTH: usize = 14;
    pub const DEFAULT_ATR_MULT: f64 = 2.0;

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) for a bad length, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if `atr_mult`
    /// is not finite and > 0.
    pub fn new_checked(median_length: usize, atr_length: usize, atr_mult: f64) -> IndicatorResult<Self> {
        crate::core::validate::check_period("median_length", median_length, 1)?;
        crate::core::validate::check_period("atr_length", atr_length, 1)?;
        crate::core::validate::check_positive("atr_mult", atr_mult)?;
        Ok(Self {
            median_length,
            atr_length,
            atr_mult,
            hl2: RingBuffer::new(median_length),
            ema: ExponentialMovingAverage::new_checked(median_length)?,
            prev_close: None,
            atr_seed: 0.0,
            atr: f64::NAN,
            median: f64::NAN,
            upper: f64::NAN,
            lower: f64::NAN,
            ema_val: f64::NAN,
            count: 0,
        })
    }

    /// Rolling median of (high + low) / 2.
    pub fn median(&self) -> f64 {
        self.median
    }
    /// Median + `atr_mult` x ATR.
    pub fn upper(&self) -> f64 {
        self.upper
    }
    /// Median - `atr_mult` x ATR.
    pub fn lower(&self) -> f64 {
        self.lower
    }
    /// EMA of the median.
    pub fn ema(&self) -> f64 {
        self.ema_val
    }
}

impl Default for MedianBands {
    /// Textbook settings: 20, 14, 2.0.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_MEDIAN_LENGTH, Self::DEFAULT_ATR_LENGTH, Self::DEFAULT_ATR_MULT)
            .expect("default parameters are valid")
    }
}

impl Indicator for MedianBands {
    fn name(&self) -> &str {
        "MedianBands"
    }
    fn initialized(&self) -> bool {
        self.upper.is_finite()
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        *self = Self::new_checked(self.median_length, self.atr_length, self.atr_mult).expect("validated");
    }
}

impl BarIndicator for MedianBands {
    fn update_bar(&mut self, bar: &Bar) {
        if !bar.is_valid() {
            return;
        }
        let i = self.count;
        self.count += 1;
        self.hl2.push((bar.high + bar.low) * 0.5);
        let tr = bar.tr(self.prev_close);
        self.prev_close = Some(bar.close);
        // ATR: simple average of the first `atr_length` true ranges, then Wilder smoothing.
        let p = self.atr_length as f64;
        if i < self.atr_length {
            self.atr_seed += tr;
            if i + 1 == self.atr_length {
                self.atr = self.atr_seed / p;
            }
        } else {
            self.atr = (self.atr * (p - 1.0) + tr) / p;
        }
        if self.hl2.len() == self.median_length {
            self.median = crate::core::rolling::median(&self.hl2);
            self.ema_val = self.ema.update_raw(self.median);
            if self.atr.is_finite() {
                let spread = self.atr * self.atr_mult;
                self.upper = self.median + spread;
                self.lower = self.median - spread;
            }
        }
    }
}

/// Random Walk Index (streaming). Same values as [`random_walk_index_slice`].
#[derive(Debug, Clone)]
pub struct RandomWalkIndex {
    period: usize,
    trs: RingBuffer<f64>,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
    tr_sum: f64,
    prev_close: Option<f64>,
    high_val: f64,
    low_val: f64,
    count: usize,
}

impl RandomWalkIndex {
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating `period`.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or too large.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        Ok(Self {
            period,
            trs: RingBuffer::new(period),
            highs: RingBuffer::new(period + 1),
            lows: RingBuffer::new(period + 1),
            tr_sum: 0.0,
            prev_close: None,
            high_val: f64::NAN,
            low_val: f64::NAN,
            count: 0,
        })
    }

    /// RWI of highs (strength of up moves).
    pub fn rwi_high(&self) -> f64 {
        self.high_val
    }

    /// RWI of lows (strength of down moves).
    pub fn rwi_low(&self) -> f64 {
        self.low_val
    }
}

impl Default for RandomWalkIndex {
    /// Textbook settings: 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for RandomWalkIndex {
    fn name(&self) -> &str {
        "RandomWalkIndex"
    }
    fn initialized(&self) -> bool {
        self.count > self.period
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        *self = Self::new_checked(self.period).expect("period was validated");
    }
}

impl BarIndicator for RandomWalkIndex {
    fn update_bar(&mut self, bar: &Bar) {
        if !bar.is_valid() {
            return;
        }
        self.count += 1;
        let tr = bar.tr(self.prev_close);
        self.prev_close = Some(bar.close);
        // Same arithmetic as the batch version: seed sum, then `sum += new - old`.
        match self.trs.push(tr) {
            Some(old) => self.tr_sum += tr - old,
            None => self.tr_sum += tr,
        }
        self.highs.push(bar.high);
        self.lows.push(bar.low);
        if self.count > self.period {
            let atr = self.tr_sum / self.period as f64;
            if atr > 1e-12 {
                let denom = atr * (self.period as f64).sqrt();
                self.high_val = (bar.high - self.lows[self.period]) / denom;
                self.low_val = (self.highs[self.period] - bar.low) / denom;
            } else {
                self.high_val = f64::NAN;
                self.low_val = f64::NAN;
            }
        }
    }
}

pub type RWI = RandomWalkIndex;
