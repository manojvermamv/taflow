use std::fmt::Display;
use crate::average::ema::ExponentialMovingAverage;
use crate::average::sma::SimpleMovingAverage;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::momentum::rsi::RelativeStrengthIndex;

/// Absolute Price Oscillator (APO)
///
/// APO = MovingAverage(fast) - MovingAverage(slow)
#[derive(Debug, Clone)]
pub struct AbsolutePriceOscillator {
    fast_period: usize,
    slow_period: usize,
    fast_ema: ExponentialMovingAverage,
    slow_ema: ExponentialMovingAverage,
    value: f64,
    count: usize,
}

impl AbsolutePriceOscillator {
    pub const DEFAULT_FAST: usize = 12;
    pub const DEFAULT_SLOW: usize = 26;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(fast_period: usize, slow_period: usize) -> Self {
        Self::new_checked(fast_period, slow_period).expect("Invalid APO parameters")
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
                "APO requires 0 < fast_period < slow_period".to_string(),
            ));
        }

        Ok(Self {
            fast_period,
            slow_period,
            fast_ema: ExponentialMovingAverage::new_checked(fast_period)?,
            slow_ema: ExponentialMovingAverage::new_checked(slow_period)?,
            value: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        let f = self.fast_ema.update_raw(val);
        let s = self.slow_ema.update_raw(val);

        if self.count >= self.slow_period {
            self.value = f - s;
        }

        self.value
    }

    pub fn compute_slice(data: &[f64], fast: usize, slow: usize) -> IndicatorResult<Vec<f64>> {
        let n = data.len();
        let mut apo = Self::new_checked(fast, slow)?;
        let mut out = Vec::with_capacity(n);

        for &val in data {
            out.push(apo.update_raw(val));
        }

        Ok(out)
    }
}

impl Indicator for AbsolutePriceOscillator {
    fn name(&self) -> &str {
        "APO"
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
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for AbsolutePriceOscillator {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl Display for AbsolutePriceOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "APO({}, {})", self.fast_period, self.slow_period)
    }
}

pub type APO = AbsolutePriceOscillator;
pub type PriceOscillator = AbsolutePriceOscillator;
pub type PO = AbsolutePriceOscillator;

/// Percentage Price Oscillator (PPO)
///
/// PPO = 100 * (EMA(fast) - EMA(slow)) / EMA(slow)
/// Signal = EMA(PPO, signal_period)
/// Histogram = PPO - Signal
#[derive(Debug, Clone)]
pub struct PercentagePriceOscillator {
    fast_period: usize,
    slow_period: usize,
    signal_period: usize,
    fast_ema: ExponentialMovingAverage,
    slow_ema: ExponentialMovingAverage,
    signal_ema: ExponentialMovingAverage,
    ppo_val: f64,
    signal_val: f64,
    hist_val: f64,
    count: usize,
}

impl PercentagePriceOscillator {
    pub const DEFAULT_FAST: usize = 12;
    pub const DEFAULT_SLOW: usize = 26;
    pub const DEFAULT_SIGNAL: usize = 9;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(fast_period: usize, slow_period: usize, signal_period: usize) -> Self {
        Self::new_checked(fast_period, slow_period, signal_period).expect("Invalid PPO parameters")
    }

    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_FAST, Self::DEFAULT_SLOW, Self::DEFAULT_SIGNAL)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(
        fast_period: usize,
        slow_period: usize,
        signal_period: usize,
    ) -> IndicatorResult<Self> {
        if fast_period == 0 || slow_period == 0 || signal_period == 0 || fast_period >= slow_period {
            return Err(IndicatorError::CalculationError(
                "PPO requires 0 < fast_period < slow_period and signal_period > 0".to_string(),
            ));
        }

        Ok(Self {
            fast_period,
            slow_period,
            signal_period,
            fast_ema: ExponentialMovingAverage::new_checked(fast_period)?,
            slow_ema: ExponentialMovingAverage::new_checked(slow_period)?,
            signal_ema: ExponentialMovingAverage::new_checked(signal_period)?,
            ppo_val: f64::NAN,
            signal_val: f64::NAN,
            hist_val: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn ppo(&self) -> f64 {
        self.ppo_val
    }

    #[inline]
    pub fn signal(&self) -> f64 {
        self.signal_val
    }

    #[inline]
    pub fn histogram(&self) -> f64 {
        self.hist_val
    }

    pub fn update_raw(&mut self, val: f64) -> (f64, f64, f64) {
        if !val.is_finite() {
            return (self.ppo_val, self.signal_val, self.hist_val);
        }

        self.count += 1;
        let f = self.fast_ema.update_raw(val);
        let s = self.slow_ema.update_raw(val);

        if self.count >= self.slow_period {
            self.ppo_val = if s.abs() > 1e-12 {
                100.0 * (f - s) / s
            } else {
                0.0
            };

            let sig = self.signal_ema.update_raw(self.ppo_val);
            if self.count >= self.slow_period + self.signal_period - 1 {
                self.signal_val = sig;
                self.hist_val = self.ppo_val - self.signal_val;
            }
        }

        (self.ppo_val, self.signal_val, self.hist_val)
    }

    pub fn compute_slice(
        data: &[f64],
        fast: usize,
        slow: usize,
        signal: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let n = data.len();
        let mut ppo = Self::new_checked(fast, slow, signal)?;
        let mut ppo_out = Vec::with_capacity(n);
        let mut sig_out = Vec::with_capacity(n);
        let mut hist_out = Vec::with_capacity(n);

        for &val in data {
            let (p, s, h) = ppo.update_raw(val);
            ppo_out.push(p);
            sig_out.push(s);
            hist_out.push(h);
        }

        Ok((ppo_out, sig_out, hist_out))
    }
}

impl Indicator for PercentagePriceOscillator {
    fn name(&self) -> &str {
        "PPO"
    }

    fn initialized(&self) -> bool {
        self.count >= self.slow_period + self.signal_period - 1
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.fast_ema.reset();
        self.slow_ema.reset();
        self.signal_ema.reset();
        self.ppo_val = f64::NAN;
        self.signal_val = f64::NAN;
        self.hist_val = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for PercentagePriceOscillator {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val).0
    }

    fn value(&self) -> f64 {
        self.ppo_val
    }
}

impl Display for PercentagePriceOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "PPO({}, {}, {})",
            self.fast_period, self.slow_period, self.signal_period
        )
    }
}

pub type PPO = PercentagePriceOscillator;

/// Balance of Power (BOP)
///
/// BOP = (Close - Open) / (High - Low)
#[derive(Debug, Clone, Default)]
pub struct BalanceOfPower {
    value: f64,
    count: usize,
}

impl BalanceOfPower {
    pub fn new() -> Self {
        Self {
            value: f64::NAN,
            count: 0,
        }
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn update(&mut self, open: f64, high: f64, low: f64, close: f64) -> f64 {
        self.count += 1;
        let rng = high - low;
        self.value = if rng.abs() > 1e-12 {
            (close - open) / rng
        } else {
            0.0
        };
        self.value
    }

    pub fn compute_slice(open: &[f64], high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
        let n = open.len().min(high.len()).min(low.len()).min(close.len());
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let rng = high[i] - low[i];
            out.push(if rng.abs() > 1e-12 {
                (close[i] - open[i]) / rng
            } else {
                0.0
            });
        }
        out
    }
}

impl Indicator for BalanceOfPower {
    fn name(&self) -> &str {
        "BOP"
    }

    fn initialized(&self) -> bool {
        self.count > 0
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for BalanceOfPower {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.open, bar.high, bar.low, bar.close);
    }
}

impl ValueIndicator for BalanceOfPower {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update(val, val, val, val)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl Display for BalanceOfPower {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BOP")
    }
}

pub type BOP = BalanceOfPower;

/// Chande Momentum Oscillator (CMO)
///
/// CMO = 100 * (sum(up) - sum(down)) / (sum(up) + sum(down))
#[derive(Debug, Clone)]
pub struct ChandeMomentumOscillator {
    period: usize,
    buf: RingBuffer<f64>,
    value: f64,
    count: usize,
}

impl ChandeMomentumOscillator {
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid CMO parameters")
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
                "CMO period must be greater than 0".to_string(),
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

    pub fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        self.buf.push(val);

        if self.count > self.period {
            let mut gains = 0.0;
            let mut losses = 0.0;
            let len = self.buf.len();
            for i in 1..len {
                let diff = self.buf[i] - self.buf[i - 1];
                if diff > 0.0 {
                    gains += diff;
                } else {
                    losses += -diff;
                }
            }

            let denom = gains + losses;
            self.value = if denom > 1e-12 {
                100.0 * (gains - losses) / denom
            } else {
                0.0
            };
        }

        self.value
    }

    pub fn compute_slice(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        let n = data.len();
        let mut cmo = Self::new_checked(period)?;
        let mut out = Vec::with_capacity(n);

        for &val in data {
            out.push(cmo.update_raw(val));
        }

        Ok(out)
    }
}

impl Indicator for ChandeMomentumOscillator {
    fn name(&self) -> &str {
        "CMO"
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

impl ValueIndicator for ChandeMomentumOscillator {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl Display for ChandeMomentumOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CMO({})", self.period)
    }
}

pub type CMO = ChandeMomentumOscillator;

/// Detrended Price Oscillator (DPO)
///
/// DPO = Price\[t\] - SMA(period)[t - (period / 2 + 1)]
#[derive(Debug, Clone)]
pub struct DetrendedPriceOscillator {
    period: usize,
    bars_back: usize,
    sma: SimpleMovingAverage,
    sma_buf: RingBuffer<f64>,
    price_buf: RingBuffer<f64>,
    value: f64,
    count: usize,
}

impl DetrendedPriceOscillator {
    pub const DEFAULT_PERIOD: usize = 21;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid DPO parameters")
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
        if period < 2 {
            return Err(IndicatorError::CalculationError(
                "DPO period must be >= 2".to_string(),
            ));
        }

        let bars_back = period / 2 + 1;
        Ok(Self {
            period,
            bars_back,
            sma: SimpleMovingAverage::new_checked(period)?,
            sma_buf: RingBuffer::new(bars_back + 1),
            price_buf: RingBuffer::new(bars_back + 1),
            value: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn value(&self) -> f64 {
        self.value
    }

    pub fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }

        self.count += 1;
        let s = self.sma.update_raw(val);
        self.sma_buf.push(s);
        self.price_buf.push(val);

        if self.count >= self.period + self.bars_back {
            let past_sma = self.sma_buf.oldest().unwrap_or(s);
            self.value = val - past_sma;
        }

        self.value
    }

    pub fn compute_slice(data: &[f64], period: usize, is_centered: bool) -> IndicatorResult<Vec<f64>> {
        let n = data.len();
        let mut out = vec![f64::NAN; n];
        let bars_back = period / 2 + 1;
        if period == 0 || n < period || bars_back >= n {
            return Ok(out);
        }

        let mut sma = SimpleMovingAverage::new_checked(period)?;
        let mut sma_vals = Vec::with_capacity(n);
        for &val in data {
            let s = sma.update_raw(val);
            if sma.initialized() {
                sma_vals.push(s);
            } else {
                sma_vals.push(f64::NAN);
            }
        }

        if is_centered {
            for i in bars_back..n {
                let sh = sma_vals[i];
                if sh.is_finite() && (i >= bars_back) {
                    out[i] = data[i - bars_back] - sh;
                }
            }
        } else {
            for i in bars_back..n {
                let sh = sma_vals[i - bars_back];
                if sh.is_finite() {
                    out[i] = data[i] - sh;
                }
            }
        }

        Ok(out)
    }
}

impl Indicator for DetrendedPriceOscillator {
    fn name(&self) -> &str {
        "DPO"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period + self.bars_back
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.sma.reset();
        self.sma_buf.clear();
        self.price_buf.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for DetrendedPriceOscillator {
    fn update_raw(&mut self, val: f64) -> f64 {
        self.update_raw(val)
    }

    fn value(&self) -> f64 {
        self.value
    }
}

impl Display for DetrendedPriceOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DPO({})", self.period)
    }
}

pub type DPO = DetrendedPriceOscillator;

/// Elder Ray Index (Bull Power and Bear Power)
///
/// Designed by Dr. Alexander Elder:
/// - Bull Power = High - EMA(period)
/// - Bear Power = Low - EMA(period)
#[derive(Debug, Clone)]
pub struct ElderRay {
    period: usize,
    ema: ExponentialMovingAverage,
    bull_power: f64,
    bear_power: f64,
    count: usize,
}

impl ElderRay {
    pub const DEFAULT_PERIOD: usize = 13;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid ElderRay parameters")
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
                "ElderRay period must be greater than 0".to_string(),
            ));
        }

        Ok(Self {
            period,
            ema: ExponentialMovingAverage::new_checked(period)?,
            bull_power: f64::NAN,
            bear_power: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn bull(&self) -> f64 {
        self.bull_power
    }

    #[inline]
    pub fn bear(&self) -> f64 {
        self.bear_power
    }

    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64) {
        if !high.is_finite() || !low.is_finite() || !close.is_finite() {
            return (self.bull_power, self.bear_power);
        }

        self.count += 1;
        let e = self.ema.update_raw(close);

        if self.count >= self.period {
            self.bull_power = high - e;
            self.bear_power = low - e;
        }

        (self.bull_power, self.bear_power)
    }

    pub fn compute_slice(
        high: &[f64],
        low: &[f64],
        close: &[f64],
        period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let n = high.len().min(low.len()).min(close.len());
        let mut er = Self::new_checked(period)?;
        let mut bull_out = Vec::with_capacity(n);
        let mut bear_out = Vec::with_capacity(n);

        for i in 0..n {
            let (b, br) = er.update(high[i], low[i], close[i]);
            bull_out.push(b);
            bear_out.push(br);
        }

        Ok((bull_out, bear_out))
    }
}

impl Indicator for ElderRay {
    fn name(&self) -> &str {
        "ElderRay"
    }

    fn initialized(&self) -> bool {
        self.count >= self.period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.ema.reset();
        self.bull_power = f64::NAN;
        self.bear_power = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for ElderRay {
    fn update_bar(&mut self, bar: &Bar) {
        self.update(bar.high, bar.low, bar.close);
    }
}

impl Display for ElderRay {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ElderRay({})", self.period)
    }
}

/// Know Sure Thing (KST)
///
/// Martin Pring's momentum oscillator summing four smoothed ROC rates:
/// - RCMA1 = SMA(ROC(roclen1), smalen1) * 1
/// - RCMA2 = SMA(ROC(roclen2), smalen2) * 2
/// - RCMA3 = SMA(ROC(roclen3), smalen3) * 3
/// - RCMA4 = SMA(ROC(roclen4), smalen4) * 4
/// - KST = RCMA1 + RCMA2 + RCMA3 + RCMA4
/// - Signal = SMA(KST, siglen)
#[derive(Debug, Clone)]
pub struct KnowSureThing {
    roc_lengths: [usize; 4],
    sma_lengths: [usize; 4],
    signal_length: usize,
    /// Recent prices; index 0 is the newest (capacity = longest ROC length + 1).
    prices: RingBuffer<f64>,
    /// Rolling means of each ROC line.
    legs: [WindowMean; 4],
    signal: WindowMean,
    kst_val: f64,
    sig_val: f64,
    count: usize,
}

/// Rolling mean that is defined only when every value in the window is finite
/// (the same rule as [`KnowSureThing::compute_slice`]). O(1) per update.
#[derive(Debug, Clone)]
struct WindowMean {
    buf: RingBuffer<f64>,
    sum: f64,
    valid: usize,
}

impl WindowMean {
    fn new(len: usize) -> Self {
        Self { buf: RingBuffer::new(len), sum: 0.0, valid: 0 }
    }

    /// Adds `x` (NaN allowed) and returns the window mean, or NaN while the window has
    /// fewer than `len` finite values.
    fn push(&mut self, x: f64) -> f64 {
        if x.is_finite() {
            self.sum += x;
            self.valid += 1;
        }
        if let Some(old) = self.buf.push(x) {
            if old.is_finite() {
                self.sum -= old;
                self.valid -= 1;
            }
        }
        let len = self.buf.capacity();
        if self.valid == len {
            self.sum / len as f64
        } else {
            f64::NAN
        }
    }

    fn reset(&mut self) {
        self.buf.clear();
        self.sum = 0.0;
        self.valid = 0;
    }
}

impl KnowSureThing {
    /// Standard ROC lengths (Pring).
    pub const DEFAULT_ROC_LENGTHS: [usize; 4] = [10, 15, 20, 30];
    /// Standard SMA lengths applied to each ROC line.
    pub const DEFAULT_SMA_LENGTHS: [usize; 4] = [10, 10, 10, 15];
    /// Standard signal SMA length.
    pub const DEFAULT_SIGNAL_LENGTH: usize = 9;

    /// Creates a streaming KST, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any length is invalid: exactly the cases where [`Self::new_checked`] returns an error.
    #[must_use]
    pub fn new(roc_lengths: [usize; 4], sma_lengths: [usize; 4], signal_length: usize) -> Self {
        Self::new_checked(roc_lengths, sma_lengths, signal_length).expect("Invalid KST parameters")
    }

    /// Strict constructor: validates every length and never substitutes a value.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if any length is 0
    /// or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(
        roc_lengths: [usize; 4],
        sma_lengths: [usize; 4],
        signal_length: usize,
    ) -> IndicatorResult<Self> {
        for &len in roc_lengths.iter().chain(&sma_lengths).chain(std::iter::once(&signal_length)) {
            crate::core::validate::check_period("length", len, 1)?;
        }
        let longest = *roc_lengths.iter().max().unwrap_or(&1);
        Ok(Self {
            roc_lengths,
            sma_lengths,
            signal_length,
            prices: RingBuffer::new(longest + 1),
            legs: sma_lengths.map(WindowMean::new),
            signal: WindowMean::new(signal_length),
            kst_val: f64::NAN,
            sig_val: f64::NAN,
            count: 0,
        })
    }

    /// Pring's standard settings: ROC 10/15/20/30, SMA 10/10/10/15, signal 9.
    pub fn new_default() -> Self {
        Self::new(Self::DEFAULT_ROC_LENGTHS, Self::DEFAULT_SMA_LENGTHS, Self::DEFAULT_SIGNAL_LENGTH)
    }

    /// Current KST line (NaN until every ROC average is ready).
    #[inline]
    pub fn kst(&self) -> f64 {
        self.kst_val
    }

    /// Current signal line (NaN until `signal_length` KST values exist).
    #[inline]
    pub fn signal(&self) -> f64 {
        self.sig_val
    }

    /// Batch version. Same values as feeding the data through `update_raw`.
    #[allow(clippy::too_many_arguments)] // public signature kept for compatibility
    pub fn compute_slice(
        data: &[f64],
        roclen1: usize,
        roclen2: usize,
        roclen3: usize,
        roclen4: usize,
        smalen1: usize,
        smalen2: usize,
        smalen3: usize,
        smalen4: usize,
        siglen: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let n = data.len();
        let mut kst_out = vec![f64::NAN; n];
        let mut sig_out = vec![f64::NAN; n];

        let calc_rcma = |roclen: usize, smalen: usize| -> Vec<f64> {
            let mut roc = vec![f64::NAN; n];
            for i in roclen..n {
                let prev = data[i - roclen];
                if prev.abs() > 1e-12 {
                    roc[i] = (data[i] - prev) / prev * 100.0;
                }
            }
            let mut res = vec![f64::NAN; n];
            let mut sum = 0.0;
            let mut valid = 0;
            for i in 0..n {
                if roc[i].is_finite() {
                    sum += roc[i];
                    valid += 1;
                }
                if i >= smalen && roc[i - smalen].is_finite() {
                    sum -= roc[i - smalen];
                    valid -= 1;
                }
                if valid == smalen {
                    res[i] = sum / (smalen as f64);
                }
            }
            res
        };

        let sm1 = calc_rcma(roclen1, smalen1);
        let sm2 = calc_rcma(roclen2, smalen2);
        let sm3 = calc_rcma(roclen3, smalen3);
        let sm4 = calc_rcma(roclen4, smalen4);

        for i in 0..n {
            if sm1[i].is_finite() && sm2[i].is_finite() && sm3[i].is_finite() && sm4[i].is_finite() {
                kst_out[i] = sm1[i] * 1.0 + sm2[i] * 2.0 + sm3[i] * 3.0 + sm4[i] * 4.0;
            }
        }

        // Signal SMA
        let mut sum_k = 0.0;
        let mut valid_k = 0;
        for i in 0..n {
            if kst_out[i].is_finite() {
                sum_k += kst_out[i];
                valid_k += 1;
            }
            if i >= siglen && kst_out[i - siglen].is_finite() {
                sum_k -= kst_out[i - siglen];
                valid_k -= 1;
            }
            if valid_k == siglen {
                sig_out[i] = sum_k / (siglen as f64);
            }
        }

        Ok((kst_out, sig_out))
    }
}

impl Indicator for KnowSureThing {
    fn name(&self) -> &str {
        "KnowSureThing"
    }

    fn initialized(&self) -> bool {
        self.kst_val.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.prices.clear();
        self.legs.iter_mut().for_each(WindowMean::reset);
        self.signal.reset();
        self.kst_val = f64::NAN;
        self.sig_val = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for KnowSureThing {
    fn value(&self) -> f64 {
        self.kst_val
    }

    /// Feeds one price; returns the KST line (see [`KnowSureThing::signal`] for the signal).
    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.kst_val;
        }
        self.count += 1;
        self.prices.push(val);
        let mut means = [f64::NAN; 4];
        for (k, mean) in means.iter_mut().enumerate() {
            let len = self.roc_lengths[k];
            let roc = if self.prices.len() > len {
                let prev = self.prices[len];
                if prev.abs() > 1e-12 {
                    (val - prev) / prev * 100.0
                } else {
                    f64::NAN
                }
            } else {
                f64::NAN
            };
            *mean = self.legs[k].push(roc);
        }
        self.kst_val = if means.iter().all(|m| m.is_finite()) {
            means[0] * 1.0 + means[1] * 2.0 + means[2] * 3.0 + means[3] * 4.0
        } else {
            f64::NAN
        };
        self.sig_val = self.signal.push(self.kst_val);
        self.kst_val
    }
}

impl Display for KnowSureThing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KST({:?}, {:?}, {})", self.roc_lengths, self.sma_lengths, self.signal_length)
    }
}

pub type KST = KnowSureThing;

/// Relative Vigor Index (RVI)
///
/// Designed by John Ehlers:
/// - Body = SWMA(Close - Open)
/// - Range = SWMA(High - Low)
/// - RVI = sum(Body, period) / sum(Range, period)
/// - Signal = SWMA(RVI)
#[derive(Debug, Clone)]
pub struct RelativeVigorIndex {
    period: usize,
    rvi_val: f64,
    signal_val: f64,
    /// Last 4 raw bodies (close - open) and ranges (high - low); index 0 is the newest.
    bodies: RingBuffer<f64>,
    ranges: RingBuffer<f64>,
    /// Last `period` smoothed bodies / ranges and their running sums (O(1) updates).
    body_win: RingBuffer<f64>,
    range_win: RingBuffer<f64>,
    body_sum: f64,
    range_sum: f64,
    /// Last 4 RVI values for the signal line.
    rvis: RingBuffer<f64>,
    count: usize,
    updates_since_reseed: usize,
}

/// Symmetric weighted average of the 4 newest values in `buf` (weights 1, 2, 2, 1).
fn swma4(buf: &RingBuffer<f64>) -> f64 {
    (buf[0] + 2.0 * buf[1] + 2.0 * buf[2] + buf[3]) / 6.0
}

impl RelativeVigorIndex {
    pub const DEFAULT_PERIOD: usize = 10;
    /// Recompute the running sums exactly from the window every this many updates.
    pub const RESEED_INTERVAL: usize = 10_000;

    /// Current RVI line (NaN until `period + 3` bars).
    #[inline]
    pub fn rvi(&self) -> f64 {
        self.rvi_val
    }

    /// Current signal line (NaN until 3 bars after the first RVI value).
    #[inline]
    pub fn signal(&self) -> f64 {
        self.signal_val
    }

    /// Strict constructor: validates every parameter and never substitutes a value.
    ///
    /// # Errors
    /// - [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or above [`MAX_PERIOD`](crate::core::validate::MAX_PERIOD).
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        Ok(Self::new(period))
    }

    /// Creates the indicator without validating `period` (kept for compatibility).
    /// Use [`Self::new_checked`] to reject invalid input.
    /// With `period == 0` it never produces a value (like the batch version).
    pub fn new(period: usize) -> Self {
        Self {
            period,
            rvi_val: f64::NAN,
            signal_val: f64::NAN,
            bodies: RingBuffer::new(4),
            ranges: RingBuffer::new(4),
            body_win: RingBuffer::new(period.max(1)),
            range_win: RingBuffer::new(period.max(1)),
            body_sum: 0.0,
            range_sum: 0.0,
            rvis: RingBuffer::new(4),
            count: 0,
            updates_since_reseed: 0,
        }
    }

    pub fn compute_slice(
        open: &[f64],
        high: &[f64],
        low: &[f64],
        close: &[f64],
        period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let n = open.len().min(high.len()).min(low.len()).min(close.len());
        let mut rvi_out = vec![f64::NAN; n];
        let mut sig_out = vec![f64::NAN; n];

        if period == 0 || n < period + 3 {
            return Ok((rvi_out, sig_out));
        }

        // SWMA weights: [1, 2, 2, 1] / 6.0
        let swma_body = |idx: usize| -> f64 {
            let b0 = close[idx] - open[idx];
            let b1 = close[idx - 1] - open[idx - 1];
            let b2 = close[idx - 2] - open[idx - 2];
            let b3 = close[idx - 3] - open[idx - 3];
            (b0 + 2.0 * b1 + 2.0 * b2 + b3) / 6.0
        };

        let swma_range = |idx: usize| -> f64 {
            let r0 = high[idx] - low[idx];
            let r1 = high[idx - 1] - low[idx - 1];
            let r2 = high[idx - 2] - low[idx - 2];
            let r3 = high[idx - 3] - low[idx - 3];
            (r0 + 2.0 * r1 + 2.0 * r2 + r3) / 6.0
        };

        let mut bodies = vec![f64::NAN; n];
        let mut ranges = vec![f64::NAN; n];

        for i in 3..n {
            bodies[i] = swma_body(i);
            ranges[i] = swma_range(i);
        }

        for (i, out) in rvi_out.iter_mut().enumerate().skip(3 + period - 1) {
            let sum_b: f64 = bodies[i + 1 - period..=i].iter().sum();
            let sum_r: f64 = ranges[i + 1 - period..=i].iter().sum();
            *out = if sum_r.abs() > 1e-12 { sum_b / sum_r } else { 0.0 };
        }

        for i in 3..n {
            if rvi_out[i].is_finite()
                && rvi_out[i - 1].is_finite()
                && rvi_out[i - 2].is_finite()
                && rvi_out[i - 3].is_finite()
            {
                sig_out[i] =
                    (rvi_out[i] + 2.0 * rvi_out[i - 1] + 2.0 * rvi_out[i - 2] + rvi_out[i - 3]) / 6.0;
            }
        }

        Ok((rvi_out, sig_out))
    }
}

impl Indicator for RelativeVigorIndex {
    fn name(&self) -> &str {
        "RelativeVigorIndex"
    }

    fn initialized(&self) -> bool {
        self.rvi_val.is_finite()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.bodies.clear();
        self.ranges.clear();
        self.body_win.clear();
        self.range_win.clear();
        self.rvis.clear();
        self.body_sum = 0.0;
        self.range_sum = 0.0;
        self.rvi_val = f64::NAN;
        self.signal_val = f64::NAN;
        self.count = 0;
        self.updates_since_reseed = 0;
    }
}

impl BarIndicator for RelativeVigorIndex {
    fn update_bar(&mut self, bar: &Bar) {
        if !bar.is_valid() || self.period == 0 {
            return;
        }
        self.count += 1;
        self.bodies.push(bar.close - bar.open);
        self.ranges.push(bar.high - bar.low);
        if self.bodies.len() < 4 {
            return;
        }
        let (b, r) = (swma4(&self.bodies), swma4(&self.ranges));
        if let Some(old) = self.body_win.push(b) {
            self.body_sum -= old;
        }
        if let Some(old) = self.range_win.push(r) {
            self.range_sum -= old;
        }
        self.body_sum += b;
        self.range_sum += r;
        self.updates_since_reseed += 1;
        if self.updates_since_reseed >= Self::RESEED_INTERVAL {
            self.body_sum = self.body_win.sum();
            self.range_sum = self.range_win.sum();
            self.updates_since_reseed = 0;
        }
        if self.body_win.len() < self.period {
            return;
        }
        self.rvi_val = if self.range_sum.abs() > 1e-12 {
            self.body_sum / self.range_sum
        } else {
            0.0
        };
        self.rvis.push(self.rvi_val);
        if self.rvis.len() == 4 {
            self.signal_val = swma4(&self.rvis);
        }
    }
}

impl Display for RelativeVigorIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RVI({})", self.period)
    }
}

pub type RVI = RelativeVigorIndex;

/// Relative Volatility Index (RVI)
///
/// Donald Dorsey's RVI calculating standard deviation under Wilder's smoothing.
pub fn rvi_volatility_slice(data: &[f64], stdev_period: usize, rsi_period: usize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if stdev_period == 0 || rsi_period == 0 || n < stdev_period.max(rsi_period) + 1 {
        return out;
    }

    let mut stdev = vec![f64::NAN; n];
    for i in (stdev_period - 1)..n {
        let window = &data[(i + 1 - stdev_period)..=i];
        let mean = window.iter().sum::<f64>() / (stdev_period as f64);
        let var = window.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (stdev_period as f64);
        stdev[i] = var.sqrt();
    }

    let mut u = vec![0.0; n];
    let mut d = vec![0.0; n];
    for i in 1..n {
        if stdev[i].is_finite() {
            if data[i] > data[i - 1] {
                u[i] = stdev[i];
            } else if data[i] < data[i - 1] {
                d[i] = stdev[i];
            }
        }
    }

    // Wilder's RMA over rsi_period
    let mut rma_u = 0.0;
    let mut rma_d = 0.0;
    let start = stdev_period;
    if start + rsi_period > n {
        return out;
    }

    for i in start..(start + rsi_period) {
        rma_u += u[i];
        rma_d += d[i];
    }
    rma_u /= rsi_period as f64;
    rma_d /= rsi_period as f64;

    let p = rsi_period as f64;
    for i in (start + rsi_period - 1)..n {
        if i >= start + rsi_period {
            rma_u = (rma_u * (p - 1.0) + u[i]) / p;
            rma_d = (rma_d * (p - 1.0) + d[i]) / p;
        }
        let denom = rma_u + rma_d;
        out[i] = if denom > 1e-12 {
            100.0 * rma_u / denom
        } else {
            50.0
        };
    }

    out
}

/// Schaff Trend Cycle (STC)
///
/// Combines MACD with Stochastic oscillator for fast cycle detection.
pub fn stc_slice(
    data: &[f64],
    fast_length: usize,
    slow_length: usize,
    cycle_length: usize,
    d1_length: usize,
    d2_length: usize,
) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if n < slow_length.max(cycle_length) {
        return out;
    }

    // 1. MACD line
    let mut fast_ema = match ExponentialMovingAverage::new_checked(fast_length) {
        Ok(e) => e,
        Err(_) => return out,
    };
    let mut slow_ema = match ExponentialMovingAverage::new_checked(slow_length) {
        Ok(e) => e,
        Err(_) => return out,
    };

    let mut macd = Vec::with_capacity(n);
    for &val in data {
        let f = fast_ema.update_raw(val);
        let s = slow_ema.update_raw(val);
        macd.push(f - s);
    }

    // 2. Stochastic of MACD
    let mut k1 = vec![f64::NAN; n];
    for i in (cycle_length - 1)..n {
        let w = &macd[(i + 1 - cycle_length)..=i];
        let min_val = w.iter().copied().fold(f64::INFINITY, f64::min);
        let max_val = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let denom = max_val - min_val;
        k1[i] = if denom > 1e-12 {
            100.0 * (macd[i] - min_val) / denom
        } else {
            0.0
        };
    }

    // 3. EMA of K1 (D1)
    let mut d1_ema = match ExponentialMovingAverage::new_checked(d1_length) {
        Ok(e) => e,
        Err(_) => return out,
    };
    let mut d1 = Vec::with_capacity(n);
    for &val in &k1 {
        d1.push(d1_ema.update_raw(if val.is_finite() { val } else { 0.0 }));
    }

    // 4. Stochastic of D1
    let mut k2 = vec![f64::NAN; n];
    for i in (cycle_length - 1)..n {
        let w = &d1[(i + 1 - cycle_length)..=i];
        let min_val = w.iter().copied().fold(f64::INFINITY, f64::min);
        let max_val = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let denom = max_val - min_val;
        k2[i] = if denom > 1e-12 {
            100.0 * (d1[i] - min_val) / denom
        } else {
            0.0
        };
    }

    // 5. EMA of K2 (D2)
    let mut d2_ema = match ExponentialMovingAverage::new_checked(d2_length) {
        Ok(e) => e,
        Err(_) => return out,
    };
    for i in 0..n {
        let val = k2[i];
        let s = d2_ema.update_raw(if val.is_finite() { val } else { 0.0 });
        if i >= slow_length + cycle_length * 2 {
            out[i] = s.clamp(0.0, 100.0);
        }
    }

    out
}

pub type STC = SchaffTrendCycle;

/// Fast Stochastic Oscillator (STOCHF)
///
/// Fast %K = (Close - LowestLow) / (HighestHigh - LowestLow) * 100
/// Fast %D = SMA(Fast %K, fastd_period)
pub fn stochf_slice(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    fastk_period: usize,
    fastd_period: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = high.len().min(low.len()).min(close.len());
    let mut fastk = vec![f64::NAN; n];
    let mut fastd = vec![f64::NAN; n];

    if fastk_period == 0 || n < fastk_period {
        return (fastk, fastd);
    }

    for i in (fastk_period - 1)..n {
        let max_h = high[(i + 1 - fastk_period)..=i]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let min_l = low[(i + 1 - fastk_period)..=i]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let denom = max_h - min_l;
        fastk[i] = if denom > 1e-12 {
            100.0 * (close[i] - min_l) / denom
        } else {
            50.0
        };
    }

    let mut sum = 0.0;
    let mut valid = 0;
    for i in 0..n {
        if fastk[i].is_finite() {
            sum += fastk[i];
            valid += 1;
        }
        if i >= fastd_period && fastk[i - fastd_period].is_finite() {
            sum -= fastk[i - fastd_period];
            valid -= 1;
        }
        if valid == fastd_period {
            fastd[i] = sum / (fastd_period as f64);
        }
    }

    (fastk, fastd)
}

/// Stochastic RSI (StochRSI)
///
/// Stochastic formula applied to RSI values:
/// SR = (RSI - LowestLow(RSI)) / (HighestHigh(RSI) - LowestLow(RSI)) * 100
/// %K = SMA(SR, k_period)
/// %D = SMA(%K, d_period)
pub fn stochrsi_slice(
    data: &[f64],
    rsi_period: usize,
    stoch_period: usize,
    k_period: usize,
    d_period: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = data.len();
    let mut k_out = vec![f64::NAN; n];
    let mut d_out = vec![f64::NAN; n];

    let mut rsi_ind = match RelativeStrengthIndex::new_checked(rsi_period) {
        Ok(r) => r,
        Err(_) => return (k_out, d_out),
    };

    let mut rsi_vals = Vec::with_capacity(n);
    for &val in data {
        let r = rsi_ind.update_raw(val);
        if rsi_ind.initialized() {
            rsi_vals.push(r);
        } else {
            rsi_vals.push(f64::NAN);
        }
    }

    let mut sr = vec![f64::NAN; n];
    for i in (stoch_period - 1)..n {
        let window = &rsi_vals[(i + 1 - stoch_period)..=i];
        let valid_w: Vec<f64> = window.iter().copied().filter(|x| x.is_finite()).collect();
        if !valid_w.is_empty() {
            let max_r = valid_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let min_r = valid_w.iter().copied().fold(f64::INFINITY, f64::min);
            let denom = max_r - min_r;
            sr[i] = if denom > 1e-12 {
                100.0 * (rsi_vals[i] - min_r) / denom
            } else {
                50.0
            };
        }
    }

    // %K smoothing
    let mut sum_k = 0.0;
    let mut valid_k = 0;
    for i in 0..n {
        if sr[i].is_finite() {
            sum_k += sr[i];
            valid_k += 1;
        }
        if i >= k_period && sr[i - k_period].is_finite() {
            sum_k -= sr[i - k_period];
            valid_k -= 1;
        }
        if valid_k == k_period {
            k_out[i] = sum_k / (k_period as f64);
        }
    }

    // %D smoothing
    let mut sum_d = 0.0;
    let mut valid_d = 0;
    for i in 0..n {
        if k_out[i].is_finite() {
            sum_d += k_out[i];
            valid_d += 1;
        }
        if i >= d_period && k_out[i - d_period].is_finite() {
            sum_d -= k_out[i - d_period];
            valid_d -= 1;
        }
        if valid_d == d_period {
            d_out[i] = sum_d / (d_period as f64);
        }
    }

    (k_out, d_out)
}

/// TRIX Indicator
///
/// 1-period rate of change of triple-smoothed EMA of ln(data) * 10000.
pub fn trix_slice(data: &[f64], length: usize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if length == 0 || n < length * 3 {
        return out;
    }

    let mut e1_ind = match ExponentialMovingAverage::new_checked(length) {
        Ok(e) => e,
        Err(_) => return out,
    };
    let mut e2_ind = match ExponentialMovingAverage::new_checked(length) {
        Ok(e) => e,
        Err(_) => return out,
    };
    let mut e3_ind = match ExponentialMovingAverage::new_checked(length) {
        Ok(e) => e,
        Err(_) => return out,
    };

    let mut e3 = Vec::with_capacity(n);
    for &val in data {
        let log_val = if val > 0.0 { val.ln() } else { 0.0 };
        let e1 = e1_ind.update_raw(log_val);
        let e2 = e2_ind.update_raw(e1);
        let e3_val = e3_ind.update_raw(e2);
        e3.push(e3_val);
    }

    for i in 1..n {
        if i >= length * 3 - 2 {
            out[i] = (e3[i] - e3[i - 1]) * 10000.0;
        }
    }

    out
}

/// True Strength Index (TSI)
///
/// Double-smoothed price momentum / double-smoothed absolute momentum * 100.
pub fn tsi_slice(
    data: &[f64],
    long_period: usize,
    short_period: usize,
    signal_period: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = data.len();
    let mut tsi_out = vec![f64::NAN; n];
    let mut sig_out = vec![f64::NAN; n];

    if n < 2 {
        return (tsi_out, sig_out);
    }

    let mut pc = vec![0.0; n];
    let mut apc = vec![0.0; n];
    for i in 1..n {
        let diff = data[i] - data[i - 1];
        pc[i] = diff;
        apc[i] = diff.abs();
    }

    let mut pc_long = match ExponentialMovingAverage::new_checked(long_period) {
        Ok(e) => e,
        Err(_) => return (tsi_out, sig_out),
    };
    let mut pc_short = match ExponentialMovingAverage::new_checked(short_period) {
        Ok(e) => e,
        Err(_) => return (tsi_out, sig_out),
    };
    let mut apc_long = match ExponentialMovingAverage::new_checked(long_period) {
        Ok(e) => e,
        Err(_) => return (tsi_out, sig_out),
    };
    let mut apc_short = match ExponentialMovingAverage::new_checked(short_period) {
        Ok(e) => e,
        Err(_) => return (tsi_out, sig_out),
    };

    let mut sig_ema = match ExponentialMovingAverage::new_checked(signal_period) {
        Ok(e) => e,
        Err(_) => return (tsi_out, sig_out),
    };

    for i in 0..n {
        let e1_pc = pc_long.update_raw(pc[i]);
        let e2_pc = pc_short.update_raw(e1_pc);

        let e1_apc = apc_long.update_raw(apc[i]);
        let e2_apc = apc_short.update_raw(e1_apc);

        if e2_apc.abs() > 1e-12 {
            let t = 100.0 * (e2_pc / e2_apc);
            tsi_out[i] = t;
            sig_out[i] = sig_ema.update_raw(t);
        } else {
            tsi_out[i] = 0.0;
            sig_out[i] = sig_ema.update_raw(0.0);
        }
    }

    (tsi_out, sig_out)
}

/// Ultimate Oscillator (ULTOSC)
///
/// Combines price action over three periods (7, 14, 28).
pub fn ultimate_oscillator_slice(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period1: usize,
    period2: usize,
    period3: usize,
) -> Vec<f64> {
    let n = high.len().min(low.len()).min(close.len());
    let mut out = vec![f64::NAN; n];
    if n < period3.max(period2).max(period1) {
        return out;
    }

    let mut bp = vec![0.0; n];
    let mut tr = vec![0.0; n];

    if n > 0 {
        bp[0] = close[0] - low[0].min(close[0]);
        tr[0] = high[0] - low[0];
    }

    for i in 1..n {
        let prev_c = close[i - 1];
        let true_low = low[i].min(prev_c);
        let true_high = high[i].max(prev_c);
        bp[i] = close[i] - true_low;
        tr[i] = true_high - true_low;
    }

    let rolling_avg = |p: usize, i: usize| -> f64 {
        let start = i + 1 - p;
        let sum_bp: f64 = bp[start..=i].iter().sum();
        let sum_tr: f64 = tr[start..=i].iter().sum();
        if sum_tr > 1e-12 {
            sum_bp / sum_tr
        } else {
            0.0
        }
    };

    let max_p = period1.max(period2).max(period3);
    for (i, o) in out.iter_mut().enumerate().skip(max_p - 1) {
        let r1 = rolling_avg(period1, i);
        let r2 = rolling_avg(period2, i);
        let r3 = rolling_avg(period3, i);
        *o = 100.0 * (4.0 * r1 + 2.0 * r2 + r3) / 7.0;
    }

    out
}

/// Vortex Indicator (VI)
///
/// Measures positive (VI+) and negative (VI-) trend direction.
pub fn vortex_slice(
    high: &[f64],
    low: &[f64],
    close: &[f64],
    period: usize,
) -> (Vec<f64>, Vec<f64>) {
    let n = high.len().min(low.len()).min(close.len());
    let mut vi_plus = vec![f64::NAN; n];
    let mut vi_minus = vec![f64::NAN; n];

    if period == 0 || n <= period {
        return (vi_plus, vi_minus);
    }

    let mut vmp = vec![0.0; n];
    let mut vmm = vec![0.0; n];
    let mut tr = vec![0.0; n];

    tr[0] = high[0] - low[0];
    for i in 1..n {
        vmp[i] = (high[i] - low[i - 1]).abs();
        vmm[i] = (low[i] - high[i - 1]).abs();
        let hl = high[i] - low[i];
        let hc = (high[i] - close[i - 1]).abs();
        let lc = (low[i] - close[i - 1]).abs();
        tr[i] = hl.max(hc).max(lc);
    }

    for i in period..n {
        let start = i + 1 - period;
        let sum_vmp: f64 = vmp[start..=i].iter().sum();
        let sum_vmm: f64 = vmm[start..=i].iter().sum();
        let sum_tr: f64 = tr[start..=i].iter().sum();

        if sum_tr > 1e-12 {
            vi_plus[i] = sum_vmp / sum_tr;
            vi_minus[i] = sum_vmm / sum_tr;
        } else {
            vi_plus[i] = 0.0;
            vi_minus[i] = 0.0;
        }
    }

    (vi_plus, vi_minus)
}

impl Default for AbsolutePriceOscillator {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for PercentagePriceOscillator {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for ChandeMomentumOscillator {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for DetrendedPriceOscillator {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for ElderRay {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for KnowSureThing {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

// =========================================================================
// Streaming versions of the indicators above that used to be batch-only.
// Each one reproduces its `*_slice` function bar for bar (see tests).
// =========================================================================

use crate::core::rolling::{min_max, RollingSum};

/// 100 * (x - min) / (max - min), or `flat` when the window has no range.
fn stoch_of(x: f64, buf: &RingBuffer<f64>, flat: f64) -> f64 {
    let (lo, hi) = min_max(buf);
    let denom = hi - lo;
    if denom > 1e-12 {
        100.0 * (x - lo) / denom
    } else {
        flat
    }
}

/// Schaff Trend Cycle (streaming). Same values as [`stc_slice`].
#[derive(Debug, Clone)]
pub struct SchaffTrendCycle {
    slow_length: usize,
    cycle_length: usize,
    fast_ema: ExponentialMovingAverage,
    slow_ema: ExponentialMovingAverage,
    d1_ema: ExponentialMovingAverage,
    d2_ema: ExponentialMovingAverage,
    macd: RingBuffer<f64>,
    d1: RingBuffer<f64>,
    value: f64,
    count: usize,
}

impl SchaffTrendCycle {
    pub const DEFAULT_FAST: usize = 23;
    pub const DEFAULT_SLOW: usize = 50;
    pub const DEFAULT_CYCLE: usize = 10;
    pub const DEFAULT_D1: usize = 3;
    pub const DEFAULT_D2: usize = 3;

    /// Creates the indicator, validating every length.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if any length is 0
    /// or too large.
    pub fn new_checked(fast: usize, slow: usize, cycle: usize, d1: usize, d2: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("cycle_length", cycle, 1)?;
        Ok(Self {
            slow_length: slow,
            cycle_length: cycle,
            fast_ema: ExponentialMovingAverage::new_checked(fast)?,
            slow_ema: ExponentialMovingAverage::new_checked(slow)?,
            d1_ema: ExponentialMovingAverage::new_checked(d1)?,
            d2_ema: ExponentialMovingAverage::new_checked(d2)?,
            macd: RingBuffer::new(cycle),
            d1: RingBuffer::new(cycle),
            value: f64::NAN,
            count: 0,
        })
    }
}

impl Default for SchaffTrendCycle {
    /// Textbook settings: 23, 50, 10, 3, 3.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_FAST, Self::DEFAULT_SLOW, Self::DEFAULT_CYCLE, Self::DEFAULT_D1, Self::DEFAULT_D2)
            .expect("default parameters are valid")
    }
}

impl Indicator for SchaffTrendCycle {
    fn name(&self) -> &str {
        "SchaffTrendCycle"
    }
    fn initialized(&self) -> bool {
        self.value.is_finite()
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.fast_ema.reset();
        self.slow_ema.reset();
        self.d1_ema.reset();
        self.d2_ema.reset();
        self.macd.clear();
        self.d1.clear();
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for SchaffTrendCycle {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }
        let i = self.count;
        self.count += 1;
        let macd = self.fast_ema.update_raw(val) - self.slow_ema.update_raw(val);
        self.macd.push(macd);
        let k1 = if self.macd.len() == self.cycle_length { stoch_of(macd, &self.macd, 0.0) } else { f64::NAN };
        let d1 = self.d1_ema.update_raw(if k1.is_finite() { k1 } else { 0.0 });
        self.d1.push(d1);
        let k2 = if self.d1.len() == self.cycle_length { stoch_of(d1, &self.d1, 0.0) } else { f64::NAN };
        let s = self.d2_ema.update_raw(if k2.is_finite() { k2 } else { 0.0 });
        self.value = if i >= self.slow_length + self.cycle_length * 2 { s.clamp(0.0, 100.0) } else { f64::NAN };
        self.value
    }
}

/// Fast Stochastic (streaming). Same values as [`stochf_slice`].
#[derive(Debug, Clone)]
pub struct FastStochastic {
    k_period: usize,
    highs: RingBuffer<f64>,
    lows: RingBuffer<f64>,
    d: WindowMean,
    k_val: f64,
    d_val: f64,
    count: usize,
}

impl FastStochastic {
    pub const DEFAULT_K_PERIOD: usize = 5;
    pub const DEFAULT_D_PERIOD: usize = 3;

    /// Creates the indicator, validating both periods.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0 or too large.
    pub fn new_checked(k_period: usize, d_period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("fastk_period", k_period, 1)?;
        crate::core::validate::check_period("fastd_period", d_period, 1)?;
        Ok(Self {
            k_period,
            highs: RingBuffer::new(k_period),
            lows: RingBuffer::new(k_period),
            d: WindowMean::new(d_period),
            k_val: f64::NAN,
            d_val: f64::NAN,
            count: 0,
        })
    }

    /// Fast %K.
    pub fn k(&self) -> f64 {
        self.k_val
    }

    /// Fast %D (SMA of %K).
    pub fn d(&self) -> f64 {
        self.d_val
    }
}

impl Default for FastStochastic {
    /// Textbook settings: 5, 3.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_K_PERIOD, Self::DEFAULT_D_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for FastStochastic {
    fn name(&self) -> &str {
        "FastStochastic"
    }
    fn initialized(&self) -> bool {
        self.k_val.is_finite()
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.highs.clear();
        self.lows.clear();
        self.d.reset();
        self.k_val = f64::NAN;
        self.d_val = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for FastStochastic {
    fn update_bar(&mut self, bar: &Bar) {
        if !bar.is_valid() {
            return;
        }
        self.count += 1;
        self.highs.push(bar.high);
        self.lows.push(bar.low);
        self.k_val = if self.highs.len() == self.k_period {
            let denom = self.highs.max() - self.lows.min();
            if denom > 1e-12 { 100.0 * (bar.close - self.lows.min()) / denom } else { 50.0 }
        } else {
            f64::NAN
        };
        self.d_val = self.d.push(self.k_val);
    }
}

/// Stochastic RSI (streaming). Same values as [`stochrsi_slice`].
#[derive(Debug, Clone)]
pub struct StochasticRsi {
    stoch_period: usize,
    rsi: RelativeStrengthIndex,
    rsis: RingBuffer<f64>,
    k: WindowMean,
    d: WindowMean,
    k_val: f64,
    d_val: f64,
    count: usize,
}

impl StochasticRsi {
    pub const DEFAULT_RSI_PERIOD: usize = 14;
    pub const DEFAULT_STOCH_PERIOD: usize = 14;
    pub const DEFAULT_K_PERIOD: usize = 3;
    pub const DEFAULT_D_PERIOD: usize = 3;

    /// Creates the indicator, validating every period.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0 or too large.
    pub fn new_checked(rsi_period: usize, stoch_period: usize, k_period: usize, d_period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("stoch_period", stoch_period, 1)?;
        crate::core::validate::check_period("k_period", k_period, 1)?;
        crate::core::validate::check_period("d_period", d_period, 1)?;
        Ok(Self {
            stoch_period,
            rsi: RelativeStrengthIndex::new_checked(rsi_period)?,
            rsis: RingBuffer::new(stoch_period),
            k: WindowMean::new(k_period),
            d: WindowMean::new(d_period),
            k_val: f64::NAN,
            d_val: f64::NAN,
            count: 0,
        })
    }

    /// Smoothed %K.
    pub fn k(&self) -> f64 {
        self.k_val
    }

    /// %D (SMA of %K).
    pub fn d(&self) -> f64 {
        self.d_val
    }
}

impl Default for StochasticRsi {
    /// Textbook settings: 14, 14, 3, 3.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_RSI_PERIOD, Self::DEFAULT_STOCH_PERIOD, Self::DEFAULT_K_PERIOD, Self::DEFAULT_D_PERIOD)
            .expect("default parameters are valid")
    }
}

impl Indicator for StochasticRsi {
    fn name(&self) -> &str {
        "StochasticRsi"
    }
    fn initialized(&self) -> bool {
        self.k_val.is_finite()
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.rsi.reset();
        self.rsis.clear();
        self.k.reset();
        self.d.reset();
        self.k_val = f64::NAN;
        self.d_val = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for StochasticRsi {
    /// The smoothed %K line.
    fn value(&self) -> f64 {
        self.k_val
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.k_val;
        }
        self.count += 1;
        let r = self.rsi.update_raw(val);
        let r = if self.rsi.initialized() { r } else { f64::NAN };
        self.rsis.push(r);
        let sr = if self.rsis.len() == self.stoch_period && self.rsis.iter().any(|x| x.is_finite()) {
            // RingBuffer min/max skip NaN (f64::min / f64::max ignore NaN).
            stoch_of(r, &self.rsis, 50.0)
        } else {
            f64::NAN
        };
        self.k_val = self.k.push(sr);
        self.d_val = self.d.push(self.k_val);
        self.k_val
    }
}

/// TRIX (streaming): rate of change of a triple EMA of log price, x 10000.
/// Same values as [`trix_slice`].
#[derive(Debug, Clone)]
pub struct Trix {
    length: usize,
    e1: ExponentialMovingAverage,
    e2: ExponentialMovingAverage,
    e3: ExponentialMovingAverage,
    prev_e3: f64,
    value: f64,
    count: usize,
}

impl Trix {
    pub const DEFAULT_LENGTH: usize = 18;

    /// Creates the indicator, validating `length`.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `length` is 0 or too large.
    pub fn new_checked(length: usize) -> IndicatorResult<Self> {
        Ok(Self {
            length,
            e1: ExponentialMovingAverage::new_checked(length)?,
            e2: ExponentialMovingAverage::new_checked(length)?,
            e3: ExponentialMovingAverage::new_checked(length)?,
            prev_e3: f64::NAN,
            value: f64::NAN,
            count: 0,
        })
    }
}

impl Default for Trix {
    /// Textbook settings: 18.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LENGTH).expect("default parameters are valid")
    }
}

impl Indicator for Trix {
    fn name(&self) -> &str {
        "Trix"
    }
    fn initialized(&self) -> bool {
        self.value.is_finite()
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.e1.reset();
        self.e2.reset();
        self.e3.reset();
        self.prev_e3 = f64::NAN;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for Trix {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }
        let i = self.count;
        self.count += 1;
        let log_val = if val > 0.0 { val.ln() } else { 0.0 };
        let e1 = self.e1.update_raw(log_val);
        let e2 = self.e2.update_raw(e1);
        let e3 = self.e3.update_raw(e2);
        self.value = if i >= 1 && i + 2 >= self.length * 3 { (e3 - self.prev_e3) * 10000.0 } else { f64::NAN };
        self.prev_e3 = e3;
        self.value
    }
}

/// True Strength Index (streaming). Same values as [`tsi_slice`].
#[derive(Debug, Clone)]
pub struct TrueStrengthIndex {
    pc_long: ExponentialMovingAverage,
    pc_short: ExponentialMovingAverage,
    apc_long: ExponentialMovingAverage,
    apc_short: ExponentialMovingAverage,
    signal_ema: ExponentialMovingAverage,
    prev: f64,
    tsi: f64,
    signal: f64,
    count: usize,
}

impl TrueStrengthIndex {
    pub const DEFAULT_LONG: usize = 25;
    pub const DEFAULT_SHORT: usize = 13;
    pub const DEFAULT_SIGNAL: usize = 13;

    /// Creates the indicator, validating every period.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0 or too large.
    pub fn new_checked(long: usize, short: usize, signal: usize) -> IndicatorResult<Self> {
        Ok(Self {
            pc_long: ExponentialMovingAverage::new_checked(long)?,
            pc_short: ExponentialMovingAverage::new_checked(short)?,
            apc_long: ExponentialMovingAverage::new_checked(long)?,
            apc_short: ExponentialMovingAverage::new_checked(short)?,
            signal_ema: ExponentialMovingAverage::new_checked(signal)?,
            prev: f64::NAN,
            tsi: f64::NAN,
            signal: f64::NAN,
            count: 0,
        })
    }

    /// TSI line.
    pub fn tsi(&self) -> f64 {
        self.tsi
    }

    /// Signal line (EMA of TSI).
    pub fn signal(&self) -> f64 {
        self.signal
    }
}

impl Default for TrueStrengthIndex {
    /// Textbook settings: 25, 13, 13.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_LONG, Self::DEFAULT_SHORT, Self::DEFAULT_SIGNAL).expect("default parameters are valid")
    }
}

impl Indicator for TrueStrengthIndex {
    fn name(&self) -> &str {
        "TrueStrengthIndex"
    }
    /// True once both smoothing stages have a full window.
    fn initialized(&self) -> bool {
        self.pc_long.initialized() && self.pc_short.initialized()
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.pc_long.reset();
        self.pc_short.reset();
        self.apc_long.reset();
        self.apc_short.reset();
        self.signal_ema.reset();
        self.prev = f64::NAN;
        self.tsi = f64::NAN;
        self.signal = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for TrueStrengthIndex {
    fn value(&self) -> f64 {
        self.tsi
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.tsi;
        }
        let pc = if self.count == 0 { 0.0 } else { val - self.prev };
        self.count += 1;
        self.prev = val;
        let e2_pc = self.pc_short.update_raw(self.pc_long.update_raw(pc));
        let e2_apc = self.apc_short.update_raw(self.apc_long.update_raw(pc.abs()));
        self.tsi = if e2_apc.abs() > 1e-12 { 100.0 * (e2_pc / e2_apc) } else { 0.0 };
        self.signal = self.signal_ema.update_raw(self.tsi);
        self.tsi
    }
}

/// Ultimate Oscillator (streaming, O(1) per bar). Same values as
/// [`ultimate_oscillator_slice`] (within rounding).
#[derive(Debug, Clone)]
pub struct UltimateOscillator {
    max_period: usize,
    bp: [RollingSum; 3],
    tr: [RollingSum; 3],
    prev_close: Option<f64>,
    value: f64,
    count: usize,
}

impl UltimateOscillator {
    pub const DEFAULT_PERIODS: [usize; 3] = [7, 14, 28];

    /// Creates the indicator, validating the three periods.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0 or too large.
    pub fn new_checked(period1: usize, period2: usize, period3: usize) -> IndicatorResult<Self> {
        let p = [period1, period2, period3];
        for &x in &p {
            crate::core::validate::check_period("period", x, 1)?;
        }
        Ok(Self {
            max_period: period1.max(period2).max(period3),
            bp: p.map(RollingSum::new),
            tr: p.map(RollingSum::new),
            prev_close: None,
            value: f64::NAN,
            count: 0,
        })
    }
}

impl Default for UltimateOscillator {
    /// Textbook settings: 7, 14, 28.
    fn default() -> Self {
        let [a, b, c] = Self::DEFAULT_PERIODS;
        Self::new_checked(a, b, c).expect("default parameters are valid")
    }
}

impl Indicator for UltimateOscillator {
    fn name(&self) -> &str {
        "UltimateOscillator"
    }
    fn initialized(&self) -> bool {
        self.value.is_finite()
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.bp.iter_mut().chain(self.tr.iter_mut()).for_each(RollingSum::reset);
        self.prev_close = None;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for UltimateOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        if !bar.is_valid() {
            return;
        }
        self.count += 1;
        let (bp, tr) = match self.prev_close {
            None => (bar.close - bar.low.min(bar.close), bar.high - bar.low),
            Some(pc) => (bar.close - bar.low.min(pc), bar.high.max(pc) - bar.low.min(pc)),
        };
        self.prev_close = Some(bar.close);
        let mut r = [0.0; 3];
        let mut ready = true;
        for k in 0..3 {
            match (self.bp[k].push(bp), self.tr[k].push(tr)) {
                (Some(sb), Some(st)) => r[k] = if st > 1e-12 { sb / st } else { 0.0 },
                _ => ready = false,
            }
        }
        self.value = if ready && self.count >= self.max_period {
            100.0 * (4.0 * r[0] + 2.0 * r[1] + r[2]) / 7.0
        } else {
            f64::NAN
        };
    }
}

impl UltimateOscillator {
    /// Current value (NaN until the longest period is filled).
    pub fn value(&self) -> f64 {
        self.value
    }
}

/// Vortex Indicator (streaming, O(1) per bar). Same values as [`vortex_slice`]
/// (within rounding).
#[derive(Debug, Clone)]
pub struct VortexIndicator {
    vmp: RollingSum,
    vmm: RollingSum,
    tr: RollingSum,
    prev: Option<Bar>,
    plus: f64,
    minus: f64,
    count: usize,
    period: usize,
}

impl VortexIndicator {
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating `period`.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or too large.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        Ok(Self {
            vmp: RollingSum::new(period),
            vmm: RollingSum::new(period),
            tr: RollingSum::new(period),
            prev: None,
            plus: f64::NAN,
            minus: f64::NAN,
            count: 0,
            period,
        })
    }

    /// VI+.
    pub fn plus(&self) -> f64 {
        self.plus
    }

    /// VI-.
    pub fn minus(&self) -> f64 {
        self.minus
    }
}

impl Default for VortexIndicator {
    /// Textbook settings: 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for VortexIndicator {
    fn name(&self) -> &str {
        "VortexIndicator"
    }
    fn initialized(&self) -> bool {
        self.plus.is_finite()
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.vmp.reset();
        self.vmm.reset();
        self.tr.reset();
        self.prev = None;
        self.plus = f64::NAN;
        self.minus = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for VortexIndicator {
    fn update_bar(&mut self, bar: &Bar) {
        if !bar.is_valid() {
            return;
        }
        self.count += 1;
        let (vmp, vmm) = match self.prev {
            None => (0.0, 0.0),
            Some(p) => ((bar.high - p.low).abs(), (bar.low - p.high).abs()),
        };
        let tr = bar.tr(self.prev.map(|p| p.close));
        self.prev = Some(*bar);
        let sums = (self.vmp.push(vmp), self.vmm.push(vmm), self.tr.push(tr));
        (self.plus, self.minus) = match sums {
            (Some(sp), Some(sm), Some(st)) if self.count > self.period => {
                if st > 1e-12 { (sp / st, sm / st) } else { (0.0, 0.0) }
            }
            _ => (f64::NAN, f64::NAN),
        };
    }
}

/// Relative Volatility Index (streaming): RSI-style ratio of up/down standard deviation.
/// Same values as [`rvi_volatility_slice`]. O(`stdev_period`) per update.
#[derive(Debug, Clone)]
pub struct RelativeVolatilityIndex {
    stdev_period: usize,
    rsi_period: usize,
    window: RingBuffer<f64>,
    prev: f64,
    seed_u: f64,
    seed_d: f64,
    rma_u: f64,
    rma_d: f64,
    value: f64,
    count: usize,
}

impl RelativeVolatilityIndex {
    pub const DEFAULT_STDEV_PERIOD: usize = 10;
    pub const DEFAULT_RSI_PERIOD: usize = 14;

    /// Creates the indicator, validating both periods.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if a period is 0 or too large.
    pub fn new_checked(stdev_period: usize, rsi_period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("stdev_period", stdev_period, 1)?;
        crate::core::validate::check_period("rsi_period", rsi_period, 1)?;
        Ok(Self {
            stdev_period,
            rsi_period,
            window: RingBuffer::new(stdev_period),
            prev: f64::NAN,
            seed_u: 0.0,
            seed_d: 0.0,
            rma_u: 0.0,
            rma_d: 0.0,
            value: f64::NAN,
            count: 0,
        })
    }
}

impl Default for RelativeVolatilityIndex {
    /// Textbook settings: 10, 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_STDEV_PERIOD, Self::DEFAULT_RSI_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for RelativeVolatilityIndex {
    fn name(&self) -> &str {
        "RelativeVolatilityIndex"
    }
    fn initialized(&self) -> bool {
        self.value.is_finite()
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        self.window.clear();
        self.prev = f64::NAN;
        self.seed_u = 0.0;
        self.seed_d = 0.0;
        self.rma_u = 0.0;
        self.rma_d = 0.0;
        self.value = f64::NAN;
        self.count = 0;
    }
}

impl ValueIndicator for RelativeVolatilityIndex {
    fn value(&self) -> f64 {
        self.value
    }
    fn update_raw(&mut self, val: f64) -> f64 {
        if !val.is_finite() {
            return self.value;
        }
        let i = self.count;
        self.count += 1;
        self.window.push(val);
        let (mut u, mut d) = (0.0, 0.0);
        if i >= 1 && self.window.len() == self.stdev_period {
            let p = self.stdev_period as f64;
            let mean = self.window.iter().sum::<f64>() / p;
            let sd = (self.window.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / p).sqrt();
            if val > self.prev {
                u = sd;
            } else if val < self.prev {
                d = sd;
            }
        }
        self.prev = val;
        let (s, r) = (self.stdev_period, self.rsi_period);
        if i >= s && i < s + r {
            self.seed_u += u;
            self.seed_d += d;
        }
        if i + 1 == s + r {
            self.rma_u = self.seed_u / r as f64;
            self.rma_d = self.seed_d / r as f64;
        } else if i >= s + r {
            let p = r as f64;
            self.rma_u = (self.rma_u * (p - 1.0) + u) / p;
            self.rma_d = (self.rma_d * (p - 1.0) + d) / p;
        }
        if i + 1 >= s + r {
            let denom = self.rma_u + self.rma_d;
            self.value = if denom > 1e-12 { 100.0 * self.rma_u / denom } else { 50.0 };
        }
        self.value
    }
}

pub type STOCHF = FastStochastic;
pub type STOCHRSI = StochasticRsi;
pub type TRIX = Trix;
pub type TSI = TrueStrengthIndex;
pub type UO = UltimateOscillator;
pub type VI = VortexIndicator;
pub type RVOLI = RelativeVolatilityIndex;
