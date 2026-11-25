use std::fmt::Display;
use crate::average::ema::ExponentialMovingAverage;
use crate::average::sma::SimpleMovingAverage;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::volume::obv::OnBalanceVolume;

/// Chaikin Oscillator (CHO)
///
/// Computes difference between fast and slow EMAs of the Accumulation/Distribution Line (ADL):
/// CHO = EMA(ADL, fast_period) - EMA(ADL, slow_period)
#[derive(Debug, Clone)]
pub struct ChaikinOscillator {
    fast_period: usize,
    slow_period: usize,
    fast_ema: ExponentialMovingAverage,
    slow_ema: ExponentialMovingAverage,
    cum_adl: f64,
    value: f64,
    count: usize,
}

impl ChaikinOscillator {
    pub const DEFAULT_FAST: usize = 3;
    pub const DEFAULT_SLOW: usize = 10;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(fast_period: usize, slow_period: usize) -> Self {
        Self::new_checked(fast_period, slow_period).expect("Invalid CHO parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_FAST, Self::DEFAULT_SLOW)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(fast_period: usize, slow_period: usize) -> IndicatorResult<Self> {
        if fast_period == 0 || slow_period == 0 || fast_period >= slow_period {
            return Err(IndicatorError::CalculationError(
                "CHO requires 0 < fast_period < slow_period".to_string(),
            ));
        }

        Ok(Self {
            fast_period,
            slow_period,
            fast_ema: ExponentialMovingAverage::new_checked(fast_period)?,
            slow_ema: ExponentialMovingAverage::new_checked(slow_period)?,
            cum_adl: 0.0,
            value: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn update(&mut self, high: f64, low: f64, close: f64, volume: f64) -> f64 {
        if !high.is_finite() || !low.is_finite() || !close.is_finite() || !volume.is_finite() {
            return self.value;
        }

        self.count += 1;
        let rng = high - low;
        let clv = if rng.abs() > 1e-12 {
            ((close - low) - (high - close)) / rng
        } else {
            0.0
        };

        self.cum_adl += clv * volume;
        let f = self.fast_ema.update_raw(self.cum_adl);
        let s = self.slow_ema.update_raw(self.cum_adl);

        if self.count >= self.slow_period {
            self.value = f - s;
        }

        self.value
    }

    pub fn compute_slice(
        high: &[f64],
        low: &[f64],
        close: &[f64],
        volume: &[f64],
        fast_period: usize,
        slow_period: usize,
    ) -> IndicatorResult<Vec<f64>> {
        let n = high.len().min(low.len()).min(close.len()).min(volume.len());
        let mut cho = Self::new_checked(fast_period, slow_period)?;
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            out.push(cho.update(high[i], low[i], close[i], volume[i]));
        }

        Ok(out)
    }
}

impl Indicator for ChaikinOscillator {
    fn name(&self) -> &str {
        "CHO"
    }

    fn initialized(&self) -> bool {
        self.count >= self.slow_period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.fast_ema.reset();
        self.slow_ema.reset();
        self.cum_adl = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for ChaikinOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.high, bar.low, bar.close, bar.volume);
    }
}

impl ValueIndicator for ChaikinOscillator {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val, val, val, 1.0)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl Display for ChaikinOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CHO({}, {})", self.fast_period, self.slow_period)
    }
}

pub type CHO = ChaikinOscillator;

/// Klinger Volume Oscillator (KVO)
///
/// Designed by Stephen Klinger to determine long-term money flow trend:
/// - Fast = EMA(XT, fast_x)
/// - Slow = EMA(XT, slow_x)
/// - KVO = Fast - Slow
/// - Trigger = EMA(KVO, trig_len)
pub fn kvo_slice(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    volume: &[f64],
    trig_len: usize,
    fast_x: usize,
    slow_x: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = high.len().min(low.len()).min(close.len()).min(volume.len());
    let mut kvo_out = vec![f64::NAN; n];
    let mut trig_out = vec![f64::NAN; n];

    if n == 0 {
        return (kvo_out, trig_out);
    }

    let mut hlc3 = vec![0.0; n];
    for i in 0..n {
        hlc3[i] = (high[i] + low[i] + close[i]) / 3.0;
    }

    let mut xt = vec![0.0; n];
    xt[0] = volume[0] * 100.0;
    for i in 1..n {
        if hlc3[i] > hlc3[i - 1] {
            xt[i] = volume[i] * 100.0;
        } else {
            xt[i] = -volume[i] * 100.0;
        }
    }

    let mut fast_ema = match ExponentialMovingAverage::new_checked(fast_x) {
        Ok(e) => e,
        Err(_) => return (kvo_out, trig_out),
    };
    let mut slow_ema = match ExponentialMovingAverage::new_checked(slow_x) {
        Ok(e) => e,
        Err(_) => return (kvo_out, trig_out),
    };
    let mut trig_ema = match ExponentialMovingAverage::new_checked(trig_len) {
        Ok(e) => e,
        Err(_) => return (kvo_out, trig_out),
    };

    for i in 0..n {
        let f = fast_ema.update_raw(xt[i]);
        let s = slow_ema.update_raw(xt[i]);
        let k = f - s;
        kvo_out[i] = k;
        trig_out[i] = trig_ema.update_raw(k);
    }

    (kvo_out, trig_out)
}

/// Negative Volume Index (NVI)
///
/// Tracks price change on bars where volume decreases (Fosback):
/// if volume\[t\] < volume\[t-1\]: NVI\[t\] = NVI\[t-1\] * (close\[t\] / close\[t-1\]),
/// otherwise NVI\[t\] = NVI\[t-1\]. Starts at [`NVI_BASE`] (1000).
pub fn nvi_slice(close: &[f64], volume: &[f64]) -> Vec<f64> {
    let n = close.len().min(volume.len());
    let mut out = vec![f64::NAN; n];
    if n == 0 {
        return out;
    }

    // Fosback's definition, mirroring `pvi_slice`: multiplicative from a base of 1000.
    let mut curr = NVI_BASE;
    out[0] = curr;
    for i in 1..n {
        if volume[i] < volume[i - 1] && close[i - 1].abs() > 1e-12 {
            curr *= close[i] / close[i - 1];
        }
        out[i] = curr;
    }

    out
}

/// Starting value of [`nvi_slice`] (the conventional base).
pub const NVI_BASE: f64 = 1000.0;

/// NVI accompanied by its Exponential Moving Average
pub fn nvi_with_ema_slice(close: &[f64], volume: &[f64], ema_length: usize) -> (Vec<f64>, Vec<f64>) {
    let nvi = nvi_slice(close, volume);
    let n = nvi.len();
    let mut nvi_ema = vec![f64::NAN; n];

    if let Ok(mut ema) = ExponentialMovingAverage::new_checked(ema_length) {
        for i in 0..n {
            let e = ema.update_raw(nvi[i]);
            if i >= ema_length - 1 {
                nvi_ema[i] = e;
            }
        }
    }

    (nvi, nvi_ema)
}

/// Positive Volume Index (PVI)
///
/// Tracks price changes on bars where volume increases:
/// if volume\[t\] > volume\[t-1\]: PVI\[t\] = PVI\[t-1\] * (close\[t\] / close\[t-1\])
pub fn pvi_slice(close: &[f64], volume: &[f64], initial_value: f64) -> Vec<f64> {
    let n = close.len().min(volume.len());
    let mut out = vec![f64::NAN; n];
    if n == 0 {
        return out;
    }

    out[0] = initial_value;
    let mut curr = initial_value;
    for i in 1..n {
        if volume[i] > volume[i - 1] && close[i - 1].abs() > 1e-12 {
            curr *= close[i] / close[i - 1];
        }
        out[i] = curr;
    }

    out
}

/// PVI accompanied by a signal moving average line
pub fn pvi_with_signal_slice(
    close: &[f64],
    volume: &[f64],
    initial_value: f64,
    signal_length: usize,
) -> (Vec<f64>, Vec<f64>) {
    let pvi = pvi_slice(close, volume, initial_value);
    let n = pvi.len();
    let mut sig_out = vec![f64::NAN; n];

    if let Ok(mut ema) = ExponentialMovingAverage::new_checked(signal_length) {
        for i in 0..n {
            let e = ema.update_raw(pvi[i]);
            if i >= signal_length - 1 {
                sig_out[i] = e;
            }
        }
    }

    (pvi, sig_out)
}

/// Relative Volume (RVOL)
///
/// RVOL = Volume\[t\] / SMA(Volume, period)\[t\]
///
/// [`RelativeVolume::with_include_current`] with `false` divides by the mean of the `period`
/// volumes *before* the current one instead, and gives NaN when that mean is not above 0.
#[derive(Debug, Clone)]
pub struct RelativeVolume {
    period: usize,
    sma: SimpleMovingAverage,
    value: f64,
    count: usize,
    /// The previous `period` volumes, when the current bar is left out of the average
    /// ([`RelativeVolume::with_include_current`]).
    previous: Option<crate::core::ring_buffer::RingBuffer<f64>>,
}

impl RelativeVolume {
    pub const DEFAULT_PERIOD: usize = 20;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid RVOL parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        if period == 0 {
            return Err(IndicatorError::CalculationError(
                "RVOL period must be greater than 0".to_string(),
            ));
        }

        Ok(Self {
            period,
            sma: SimpleMovingAverage::new_checked(period)?,
            value: f64::NAN,
            count: 0,
            previous: None,
        })
    }

    /// Creates the indicator, choosing whether the current volume is part of the average.
    ///
    /// `include_current = true` is [`Self::new_checked`]. With `false`, the value is the current
    /// volume divided by the mean of the `period` volumes before it (summed oldest first), from
    /// the bar after `period` volumes on; NaN while fewer exist, or when that mean is not above
    /// 0 or the volume is negative.
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn with_include_current(period: usize, include_current: bool) -> IndicatorResult<Self> {
        let mut rvol = Self::new_checked(period)?;
        if !include_current {
            rvol.previous = Some(crate::core::ring_buffer::RingBuffer::new(period));
        }
        Ok(rvol)
    }

    /// Batch version of [`Self::with_include_current`].
    ///
    /// # Errors
    /// The same as [`Self::new_checked`].
    pub fn compute_slice_with_include_current(volume: &[f64], period: usize, include_current: bool) -> IndicatorResult<Vec<f64>> {
        let mut rvol = Self::with_include_current(period, include_current)?;
        Ok(volume
            .iter()
            .map(|&v| {
                if !v.is_finite() {
                    return f64::NAN;
                }
                rvol.update(v);
                if rvol.initialized() { rvol.value } else { f64::NAN }
            })
            .collect())
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn update(&mut self, volume: f64) -> f64 {
        if !volume.is_finite() {
            return self.value;
        }

        self.count += 1;
        if let Some(prev) = self.previous.as_mut() {
            self.value = if prev.is_full() {
                let avg = prev.iter().fold(0.0, |s, x| s + x) / self.period as f64;
                if avg > 0.0 && volume >= 0.0 { volume / avg } else { f64::NAN }
            } else {
                f64::NAN
            };
            prev.push(volume);
            return self.value;
        }
        let avg = self.sma.update_raw(volume);

        if self.count >= self.period {
            self.value = if avg > 1e-12 { volume / avg } else { 1.0 };
        }

        self.value
    }

    pub fn compute_slice(volume: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let n = volume.len();
        let mut rvol = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(n);

        for &v in volume {
            out.push(rvol.update(v));
        }

        Ok(out)
    }
}

impl Indicator for RelativeVolume {
    fn name(&self) -> &str {
        "RVOL"
    }

    fn initialized(&self) -> bool {
        if self.previous.is_some() { self.count > self.period } else { self.count >= self.period }
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.sma.reset();
        self.value = f64::NAN;
        self.count = 0;
        if let Some(prev) = self.previous.as_mut() {
            prev.clear();
        }
    }
}

impl ValueIndicator for RelativeVolume {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl Display for RelativeVolume {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RVOL({})", self.period)
    }
}

pub type RVOL = RelativeVolume;

/// Volume Oscillator (VOLOSC)
///
/// VOLOSC = 100 * (EMA(volume, short) - EMA(volume, long)) / EMA(volume, long)
#[derive(Debug, Clone)]
pub struct VolumeOscillator {
    short_length: usize,
    long_length: usize,
    short_ema: ExponentialMovingAverage,
    long_ema: ExponentialMovingAverage,
    value: f64,
    count: usize,
}

impl VolumeOscillator {
    pub const DEFAULT_SHORT: usize = 5;
    pub const DEFAULT_LONG: usize = 10;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(short_length: usize, long_length: usize) -> Self {
        Self::new_checked(short_length, long_length).expect("Invalid VolumeOscillator parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_SHORT, Self::DEFAULT_LONG)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(short_length: usize, long_length: usize) -> IndicatorResult<Self> {
        if short_length == 0 || long_length == 0 || short_length >= long_length {
            return Err(IndicatorError::CalculationError(
                "VOLOSC requires 0 < short_length < long_length".to_string(),
            ));
        }

        Ok(Self {
            short_length,
            long_length,
            short_ema: ExponentialMovingAverage::new_checked(short_length)?,
            long_ema: ExponentialMovingAverage::new_checked(long_length)?,
            value: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn update(&mut self, volume: f64) -> f64 {
        if !volume.is_finite() {
            return self.value;
        }

        self.count += 1;
        let se = self.short_ema.update_raw(volume);
        let le = self.long_ema.update_raw(volume);

        if self.count >= self.long_length {
            self.value = if le.abs() > 1e-12 {
                100.0 * (se - le) / le
            } else {
                0.0
            };
        }

        self.value
    }

    pub fn compute_slice(
        volume: &[f64],
        short_length: usize,
        long_length: usize,
    ) -> IndicatorResult<Vec<f64>> {
        let n = volume.len();
        let mut vo = Self::new_checked(short_length, long_length)?;
        let mut out = Vec::with_capacity(n);

        for &v in volume {
            out.push(vo.update(v));
        }

        Ok(out)
    }
}

impl Indicator for VolumeOscillator {
    fn name(&self) -> &str {
        "VOLOSC"
    }

    fn initialized(&self) -> bool {
        self.count >= self.long_length
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.short_ema.reset();
        self.long_ema.reset();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for VolumeOscillator {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl Display for VolumeOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VOLOSC({}, {})", self.short_length, self.long_length)
    }
}

pub type VOLOSC = VolumeOscillator;

/// Volume Rate of Change (VROC)
///
/// VROC = 100 * (Volume\[t\] - Volume\[t - period\]) / Volume\[t - period\]
#[derive(Debug, Clone)]
pub struct VolumeRateOfChange {
    period: usize,
    buf: RingBuffer<f64>,
    value: f64,
    count: usize,
}

impl VolumeRateOfChange {
    pub const DEFAULT_PERIOD: usize = 25;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid VROC parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        if period == 0 {
            return Err(IndicatorError::CalculationError(
                "VROC period must be greater than 0".to_string(),
            ));
        }

        Ok(Self {
            period,
            buf: RingBuffer::new(period + 1),
            value: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn update(&mut self, volume: f64) -> f64 {
        if !volume.is_finite() {
            return self.value;
        }

        self.count += 1;
        self.buf.push(volume);

        if self.count > self.period {
            let prev = self.buf.oldest().unwrap_or(volume);
            self.value = if prev.abs() > 1e-12 {
                100.0 * (volume - prev) / prev
            } else {
                0.0
            };
        }

        self.value
    }

    pub fn compute_slice(volume: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let n = volume.len();
        let mut vroc = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(n);

        for &v in volume {
            out.push(vroc.update(v));
        }

        Ok(out)
    }
}

impl Indicator for VolumeRateOfChange {
    fn name(&self) -> &str {
        "VROC"
    }

    fn initialized(&self) -> bool {
        self.count > self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for VolumeRateOfChange {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl Display for VolumeRateOfChange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "VROC({})", self.period)
    }
}

pub type VROC = VolumeRateOfChange;

/// Smoothed On Balance Volume (OBV Smoothed)
///
/// Base OBV smoothed by an SMA or EMA, with optional Bollinger Bands.
pub fn obv_smoothed_slice(
    close: &[f64],
    volume: &[f64],
    ma_type: &str,
    ma_length: usize,
) -> Vec<f64> {
    let n = close.len().min(volume.len());
    let mut obv_ind = OnBalanceVolume::new();
    let mut raw_obv = Vec::with_capacity(n);

    for i in 0..n {
        let bar = Bar::new(close[i], close[i], close[i], close[i], volume[i]);
        obv_ind.update_bar(&bar);
        raw_obv.push(obv_ind.value());
    }

    match ma_type.to_uppercase().as_str() {
        "EMA" => {
            if let Ok(mut ema) = ExponentialMovingAverage::new_checked(ma_length) {
                let mut out = Vec::with_capacity(n);
                for (i, &v) in raw_obv.iter().enumerate() {
                    let e = ema.update_raw(v);
                    out.push(if i >= ma_length - 1 { e } else { f64::NAN });
                }
                out
            } else {
                raw_obv
            }
        }
        "SMA" => {
            if let Ok(mut sma) = SimpleMovingAverage::new_checked(ma_length) {
                let mut out = Vec::with_capacity(n);
                for (i, &v) in raw_obv.iter().enumerate() {
                    let s = sma.update_raw(v);
                    out.push(if i >= ma_length - 1 { s } else { f64::NAN });
                }
                out
            } else {
                raw_obv
            }
        }
        _ => raw_obv,
    }
}

impl Default for ChaikinOscillator {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for RelativeVolume {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for VolumeOscillator {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for VolumeRateOfChange {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

// =========================================================================
// Streaming versions of kvo_slice, nvi_slice / nvi_with_ema_slice,
// pvi_slice / pvi_with_signal_slice and obv_smoothed_slice.
// =========================================================================

/// Klinger Volume Oscillator (streaming). Same values as [`kvo_slice`].
#[derive(Debug, Clone)]
pub struct KlingerVolumeOscillator {
    fast: ExponentialMovingAverage,
    slow: ExponentialMovingAverage,
    trigger: ExponentialMovingAverage,
    prev_hlc3: Option<f64>,
    kvo: f64,
    trig: f64,
}

impl KlingerVolumeOscillator {
    pub const DEFAULT_TRIGGER: usize = 13;
    pub const DEFAULT_FAST: usize = 34;
    pub const DEFAULT_SLOW: usize = 55;

    /// Creates the indicator, validating every length.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a length is 0 or too large.
    pub fn new_checked(trigger: usize, fast: usize, slow: usize) -> IndicatorResult<Self> {
        Ok(Self {
            fast: ExponentialMovingAverage::new_checked(fast)?,
            slow: ExponentialMovingAverage::new_checked(slow)?,
            trigger: ExponentialMovingAverage::new_checked(trigger)?,
            prev_hlc3: None,
            kvo: f64::NAN,
            trig: f64::NAN,
        })
    }

    /// KVO line.
    pub fn kvo(&self) -> f64 {
        self.kvo
    }

    /// Trigger (signal) line.
    pub fn trigger(&self) -> f64 {
        self.trig
    }
}

impl Default for KlingerVolumeOscillator {
    /// Textbook settings: trigger 13, fast 34, slow 55.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_TRIGGER, Self::DEFAULT_FAST, Self::DEFAULT_SLOW).expect("default parameters are valid")
    }
}

impl Indicator for KlingerVolumeOscillator {
    fn name(&self) -> &str {
        "KlingerVolumeOscillator"
    }
    /// True once the slow EMA has a full window.
    fn initialized(&self) -> bool {
        self.slow.initialized()
    }
    fn has_inputs(&self) -> bool {
        self.prev_hlc3.is_some()
    }
    fn reset(&mut self) {
        self.fast.reset();
        self.slow.reset();
        self.trigger.reset();
        self.prev_hlc3 = None;
        self.kvo = f64::NAN;
        self.trig = f64::NAN;
    }
}

impl BarIndicator for KlingerVolumeOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        if !bar.is_valid() {
            return;
        }
        let hlc3 = (bar.high + bar.low + bar.close) / 3.0;
        let xt = match self.prev_hlc3 {
            Some(p) if hlc3 <= p => -bar.volume * 100.0,
            _ => bar.volume * 100.0,
        };
        self.prev_hlc3 = Some(hlc3);
        self.kvo = self.fast.update_raw(xt) - self.slow.update_raw(xt);
        self.trig = self.trigger.update_raw(self.kvo);
    }
}

/// Shared state for NVI and PVI: a multiplicative index that moves only on bars
/// where volume falls (NVI) or rises (PVI), plus an EMA signal line.
#[derive(Debug, Clone)]
struct VolumeIndex {
    initial: f64,
    on_rise: bool,
    signal_length: usize,
    ema: ExponentialMovingAverage,
    prev: Option<(f64, f64)>,
    index: f64,
    signal: f64,
    count: usize,
}

impl VolumeIndex {
    fn new(initial: f64, on_rise: bool, signal_length: usize) -> IndicatorResult<Self> {
        Ok(Self {
            initial,
            on_rise,
            signal_length,
            ema: ExponentialMovingAverage::new_checked(signal_length)?,
            prev: None,
            index: f64::NAN,
            signal: f64::NAN,
            count: 0,
        })
    }

    fn update(&mut self, close: f64, volume: f64) {
        self.index = match self.prev {
            None => self.initial,
            Some((pc, pv)) => {
                let moved = if self.on_rise { volume > pv } else { volume < pv };
                if moved && pc.abs() > 1e-12 { self.index * (close / pc) } else { self.index }
            }
        };
        self.prev = Some((close, volume));
        let e = self.ema.update_raw(self.index);
        self.signal = if self.count + 1 >= self.signal_length { e } else { f64::NAN };
        self.count += 1;
    }

    fn reset(&mut self) {
        self.ema.reset();
        self.prev = None;
        self.index = f64::NAN;
        self.signal = f64::NAN;
        self.count = 0;
    }
}

macro_rules! volume_index_type {
    ($name:ident, $alias:ident, $doc:literal, $on_rise:expr, $init_doc:literal) => {
        #[doc = $doc]
        #[derive(Debug, Clone)]
        pub struct $name {
            inner: VolumeIndex,
        }

        impl $name {
            /// Default EMA signal length.
            pub const DEFAULT_SIGNAL_LENGTH: usize = 255;

            #[doc = $init_doc]
            ///
            /// # Errors
            /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if
            /// `signal_length` is 0 or too large, or
            /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter) if
            /// `initial_value` is not finite and > 0.
            pub fn new_checked(initial_value: f64, signal_length: usize) -> IndicatorResult<Self> {
                crate::core::validate::check_positive("initial_value", initial_value)?;
                Ok(Self { inner: VolumeIndex::new(initial_value, $on_rise, signal_length)? })
            }

            /// Current index value.
            pub fn index(&self) -> f64 {
                self.inner.index
            }

            /// EMA signal line (NaN for the first `signal_length - 1` bars).
            pub fn signal(&self) -> f64 {
                self.inner.signal
            }
        }

        impl Indicator for $name {
            fn name(&self) -> &str {
                stringify!($name)
            }
            fn initialized(&self) -> bool {
                self.inner.count > 0
            }
            fn has_inputs(&self) -> bool {
                self.inner.count > 0
            }
            fn reset(&mut self) {
                self.inner.reset();
            }
        }

        impl BarIndicator for $name {
            fn update_bar(&mut self, bar: &Bar) {
                if bar.is_valid() {
                    self.inner.update(bar.close, bar.volume);
                }
            }
        }

        pub type $alias = $name;
    };
}

volume_index_type!(
    NegativeVolumeIndex,
    NVI,
    "Negative Volume Index (streaming). Same values as [`nvi_slice`] / [`nvi_with_ema_slice`].",
    false,
    "Creates the index. The standard start is [`NVI_BASE`] (1000)."
);
volume_index_type!(
    PositiveVolumeIndex,
    PVI,
    "Positive Volume Index (streaming). Same values as [`pvi_slice`] / [`pvi_with_signal_slice`].",
    true,
    "Creates the index starting at `initial_value` (the batch default is 100)."
);

impl Default for NegativeVolumeIndex {
    /// Starts at 1000 with a 255-bar EMA signal.
    fn default() -> Self {
        Self::new_checked(NVI_BASE, Self::DEFAULT_SIGNAL_LENGTH).expect("default parameters are valid")
    }
}

impl Default for PositiveVolumeIndex {
    /// Starts at 100 with a 255-bar EMA signal.
    fn default() -> Self {
        Self::new_checked(100.0, Self::DEFAULT_SIGNAL_LENGTH).expect("default parameters are valid")
    }
}

/// How [`SmoothedOnBalanceVolume`] smooths OBV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObvSmoothing {
    Sma,
    Ema,
}

#[derive(Debug, Clone)]
enum Smoother {
    Sma(SimpleMovingAverage),
    Ema(ExponentialMovingAverage),
}

/// OBV smoothed by an SMA or EMA (streaming). Same values as [`obv_smoothed_slice`]
/// with `"SMA"` or `"EMA"`.
#[derive(Debug, Clone)]
pub struct SmoothedOnBalanceVolume {
    obv: OnBalanceVolume,
    smoother: Smoother,
    length: usize,
    value: f64,
    count: usize,
}

impl SmoothedOnBalanceVolume {
    pub const DEFAULT_LENGTH: usize = 20;

    /// Creates the indicator, validating `length`.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0 or too large.
    pub fn new_checked(kind: ObvSmoothing, length: usize) -> IndicatorResult<Self> {
        let smoother = match kind {
            ObvSmoothing::Sma => Smoother::Sma(SimpleMovingAverage::new_checked(length)?),
            ObvSmoothing::Ema => Smoother::Ema(ExponentialMovingAverage::new_checked(length)?),
        };
        Ok(Self { obv: OnBalanceVolume::new(), smoother, length, value: f64::NAN, count: 0 })
    }

    /// The raw (unsmoothed) OBV.
    pub fn obv(&self) -> f64 {
        self.obv.obv()
    }
}

impl Default for SmoothedOnBalanceVolume {
    /// SMA of OBV over 20 bars.
    fn default() -> Self {
        Self::new_checked(ObvSmoothing::Sma, Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for SmoothedOnBalanceVolume {
    fn name(&self) -> &str {
        "SmoothedOnBalanceVolume"
    }
    fn initialized(&self) -> bool {
        self.value.is_finite()
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.obv.reset();
        match &mut self.smoother {
            Smoother::Sma(s) => s.reset(),
            Smoother::Ema(e) => e.reset(),
        }
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for SmoothedOnBalanceVolume {
    fn update_bar(&mut self, bar: &Bar) {
        if !bar.is_valid() {
            return;
        }
        self.obv.update_bar(bar);
        let raw = self.obv.obv();
        let v = match &mut self.smoother {
            Smoother::Sma(s) => s.update_raw(raw),
            Smoother::Ema(e) => e.update_raw(raw),
        };
        self.count += 1;
        self.value = if self.count >= self.length { v } else { f64::NAN };
    }
}

impl SmoothedOnBalanceVolume {
    /// Smoothed OBV (NaN for the first `length - 1` bars).
    pub fn value(&self) -> f64 {
        self.value
    }
}

pub type KVO = KlingerVolumeOscillator;
