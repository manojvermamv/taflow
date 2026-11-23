use std::fmt::Display;
use crate::average::rma::RunningMovingAverage;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Directional Movement & Average Directional Index (ADX)
#[derive(Debug, Clone)]
pub struct AverageDirectionalIndex {
    period: usize,
    tr_rma: RunningMovingAverage,
    plus_dm_rma: RunningMovingAverage,
    minus_dm_rma: RunningMovingAverage,
    dx_rma: RunningMovingAverage,
    prev_high: Option<f64>,
    prev_low: Option<f64>,
    prev_close: Option<f64>,
    adx_value: f64,
    plus_di_value: f64,
    minus_di_value: f64,
    count: usize,
}

impl AverageDirectionalIndex {
    /// Wilder's original lookback.
    pub const DEFAULT_PERIOD: usize = 14;

    pub const MAX_PERIOD: usize = 10_000;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self::new_checked(period).expect("Invalid ADX period")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        if period == 0 || period > Self::MAX_PERIOD {
            return Err(IndicatorError::InvalidPeriod {
                period,
                max: Self::MAX_PERIOD,
            });
        }
        Ok(Self {
            period,
            tr_rma: RunningMovingAverage::new_checked(period)?,
            plus_dm_rma: RunningMovingAverage::new_checked(period)?,
            minus_dm_rma: RunningMovingAverage::new_checked(period)?,
            dx_rma: RunningMovingAverage::new_checked(period)?,
            prev_high: None,
            prev_low: None,
            prev_close: None,
            adx_value: 0.0,
            plus_di_value: 0.0,
            minus_di_value: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn adx(&self) -> f64 {
        self.adx_value
    }

    #[inline]
    pub fn plus_di(&self) -> f64 {
        self.plus_di_value
    }

    #[inline]
    pub fn minus_di(&self) -> f64 {
        self.minus_di_value
    }

    pub fn compute_bars(
        bars: &[Bar],
        period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let mut dm = Self::new_checked(period)?;
        let mut adx_out = Vec::with_capacity(bars.len());
        let mut pdi_out = Vec::with_capacity(bars.len());
        let mut mdi_out = Vec::with_capacity(bars.len());

        for bar in bars {
            dm.update_bar(bar);
            if dm.initialized() {
                adx_out.push(dm.adx());
                pdi_out.push(dm.plus_di());
                mdi_out.push(dm.minus_di());
            } else {
                adx_out.push(f64::NAN);
                pdi_out.push(f64::NAN);
                mdi_out.push(f64::NAN);
            }
        }
        Ok((adx_out, pdi_out, mdi_out))
    }
}

impl Indicator for AverageDirectionalIndex {
    fn name(&self) -> &str {
        "AverageDirectionalIndex"
    }

    fn initialized(&self) -> bool {
        self.dx_rma.initialized()
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.tr_rma.reset();
        self.plus_dm_rma.reset();
        self.minus_dm_rma.reset();
        self.dx_rma.reset();
        self.prev_high = None;
        self.prev_low = None;
        self.prev_close = None;
        self.adx_value = 0.0;
        self.plus_di_value = 0.0;
        self.minus_di_value = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for AverageDirectionalIndex {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;

        if let (Some(ph), Some(pl)) = (self.prev_high, self.prev_low) {
            let tr = bar.tr(self.prev_close);
            let up_move = bar.high - ph;
            let down_move = pl - bar.low;

            let plus_dm = if up_move > down_move && up_move > 0.0 {
                up_move
            } else {
                0.0
            };
            let minus_dm = if down_move > up_move && down_move > 0.0 {
                down_move
            } else {
                0.0
            };

            let smooth_tr = self.tr_rma.update_raw(tr);
            let smooth_pdm = self.plus_dm_rma.update_raw(plus_dm);
            let smooth_mdm = self.minus_dm_rma.update_raw(minus_dm);

            if smooth_tr > 1e-12 {
                self.plus_di_value = (smooth_pdm / smooth_tr) * 100.0;
                self.minus_di_value = (smooth_mdm / smooth_tr) * 100.0;
            }

            let di_sum = self.plus_di_value + self.minus_di_value;
            let di_diff = (self.plus_di_value - self.minus_di_value).abs();
            let dx = if di_sum > 1e-12 {
                (di_diff / di_sum) * 100.0
            } else {
                0.0
            };

            if self.tr_rma.initialized() {
                self.adx_value = self.dx_rma.update_raw(dx);
            }
        }

        self.prev_high = Some(bar.high);
        self.prev_low = Some(bar.low);
        self.prev_close = Some(bar.close);
    }
}

impl ValueIndicator for AverageDirectionalIndex {
    fn value(&self) -> f64 {
        self.adx_value
    }

    /// Close-only shortcut: treats `val` as a bar with open = high = low = close = `val`
    /// and volume 1.
    ///
    /// High = low = close, so directional movement is always 0 and ADX/DI stay near 0. Not
    /// meaningful: use `update_bar`.
    fn update_raw(&mut self, val: f64) -> f64 {
        let bar = Bar::new(val, val, val, val, 1.0);
        self.update_bar(&bar);
        self.adx_value
    }
}

impl Display for AverageDirectionalIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ADX({}) = {:.2} (+DI: {:.2}, -DI: {:.2})",
            self.period, self.adx_value, self.plus_di_value, self.minus_di_value
        )
    }
}

/// Directional Movement Index (DMI) (+DI, -DI)
#[derive(Debug, Clone)]
pub struct DirectionalMovementIndex {
    inner: AverageDirectionalIndex,
}

impl DirectionalMovementIndex {
    /// Wilder's original lookback.
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If `period` is invalid: exactly the cases where [`Self::new_checked`] returns an error.
    #[must_use]
    pub fn new(period: usize) -> Self {
        Self {
            inner: AverageDirectionalIndex::new(period),
        }
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        Ok(Self {
            inner: AverageDirectionalIndex::new_checked(period)?,
        })
    }

    #[inline]
    pub fn plus_di(&self) -> f64 {
        self.inner.plus_di()
    }

    #[inline]
    pub fn minus_di(&self) -> f64 {
        self.inner.minus_di()
    }

    pub fn update(&mut self, high: f64, low: f64, close: f64) -> (f64, f64) {
        let bar = Bar::new(close, high, low, close, 0.0);
        self.inner.update_bar(&bar);
        (self.inner.plus_di(), self.inner.minus_di())
    }

    pub fn compute_slice(
        high: &[f64],
        low: &[f64],
        close: &[f64],
        period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let n = high.len().min(low.len()).min(close.len());
        let mut dmi = Self::new_checked(period)?;
        let mut pdi_out = Vec::with_capacity(n);
        let mut mdi_out = Vec::with_capacity(n);

        for i in 0..n {
            let (pdi, mdi) = dmi.update(high[i], low[i], close[i]);
            if dmi.inner.count > period {
                pdi_out.push(pdi);
                mdi_out.push(mdi);
            } else {
                pdi_out.push(f64::NAN);
                mdi_out.push(f64::NAN);
            }
        }

        Ok((pdi_out, mdi_out))
    }
}

impl Indicator for DirectionalMovementIndex {
    fn name(&self) -> &str {
        "DMI"
    }

    fn initialized(&self) -> bool {
        self.inner.count > self.inner.period
    }

    fn has_inputs(&self) -> bool {
        self.inner.has_inputs()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

impl BarIndicator for DirectionalMovementIndex {
    fn update_bar(&mut self, bar: &Bar) {
        self.inner.update_bar(bar);
    }
}

/// Computes DX (Directional Movement Index) slice
pub fn dx_slice(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    let n = high.len().min(low.len()).min(close.len());
    let mut out = vec![f64::NAN; n];
    if period == 0 || n < period + 1 {
        return out;
    }

    let mut tr = vec![0.0; n];
    for i in 0..n {
        if i == 0 {
            tr[0] = high[0] - low[0];
        } else {
            let hl = high[i] - low[i];
            let hc = (high[i] - close[i - 1]).abs();
            let lc = (low[i] - close[i - 1]).abs();
            tr[i] = hl.max(hc).max(lc);
        }
    }

    let mut s_tr = 0.0;
    let mut s_p = 0.0;
    let mut s_m = 0.0;

    for i in 1..period {
        let dp = high[i] - high[i - 1];
        let dm = low[i - 1] - low[i];
        if dp > 0.0 && dp > dm {
            s_p += dp;
        } else if dm > 0.0 && dm > dp {
            s_m += dm;
        }
        s_tr += tr[i];
    }

    let p = period as f64;
    for i in period..n {
        let dp = high[i] - high[i - 1];
        let dm = low[i - 1] - low[i];
        s_tr = s_tr - s_tr / p + tr[i];
        s_p = s_p - s_p / p + if dp > 0.0 && dp > dm { dp } else { 0.0 };
        s_m = s_m - s_m / p + if dm > 0.0 && dm > dp { dm } else { 0.0 };

        if s_tr > 1e-12 {
            let pdi = 100.0 * s_p / s_tr;
            let mdi = 100.0 * s_m / s_tr;
            let den = pdi + mdi;
            out[i] = if den > 1e-12 {
                100.0 * (pdi - mdi).abs() / den
            } else {
                0.0
            };
        } else {
            out[i] = 0.0;
        }
    }

    out
}

/// Computes ADXR (Average Directional Movement Rating) slice: (ADX\[i\] + ADX\[i - (period - 1)\]) / 2
pub fn adxr_slice(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    let n = high.len().min(low.len()).min(close.len());
    let mut out = vec![f64::NAN; n];
    if period == 0 || n < period * 2 {
        return out;
    }

    let mut adx_ind = match AverageDirectionalIndex::new_checked(period) {
        Ok(a) => a,
        Err(_) => return out,
    };

    let mut adx_vals = Vec::with_capacity(n);
    for i in 0..n {
        let bar = Bar::new(close[i], high[i], low[i], close[i], 0.0);
        adx_ind.update_bar(&bar);
        if adx_ind.initialized() {
            adx_vals.push(adx_ind.adx());
        } else {
            adx_vals.push(f64::NAN);
        }
    }

    let off = period.saturating_sub(1);
    for i in off..n {
        let curr = adx_vals[i];
        let prev = adx_vals[i - off];
        if curr.is_finite() && prev.is_finite() {
            out[i] = (curr + prev) * 0.5;
        }
    }

    out
}

/// Computes Plus Directional Movement (+DM) Wilder running sum
pub fn plus_dm_slice(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    let n = high.len().min(low.len());
    let mut out = vec![f64::NAN; n];
    if period == 0 || n < period {
        return out;
    }

    let mut prev = 0.0;
    for i in 1..period {
        let dp = high[i] - high[i - 1];
        let dm = low[i - 1] - low[i];
        if dp > 0.0 && dp > dm {
            prev += dp;
        }
    }
    out[period - 1] = prev;

    let p = period as f64;
    for i in period..n {
        let dp = high[i] - high[i - 1];
        let dm = low[i - 1] - low[i];
        let add = if dp > 0.0 && dp > dm { dp } else { 0.0 };
        prev = prev - prev / p + add;
        out[i] = prev;
    }

    out
}

/// Computes Minus Directional Movement (-DM) Wilder running sum
pub fn minus_dm_slice(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    let n = high.len().min(low.len());
    let mut out = vec![f64::NAN; n];
    if period == 0 || n < period {
        return out;
    }

    let mut prev = 0.0;
    for i in 1..period {
        let dp = high[i] - high[i - 1];
        let dm = low[i - 1] - low[i];
        if dm > 0.0 && dm > dp {
            prev += dm;
        }
    }
    out[period - 1] = prev;

    let p = period as f64;
    for i in period..n {
        let dp = high[i] - high[i - 1];
        let dm = low[i - 1] - low[i];
        let add = if dm > 0.0 && dm > dp { dm } else { 0.0 };
        prev = prev - prev / p + add;
        out[i] = prev;
    }

    out
}

pub type DMI = DirectionalMovementIndex;
pub type ADX = AverageDirectionalIndex;

impl Default for AverageDirectionalIndex {
    /// Textbook settings: `ADX(14)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }
}

impl Default for DirectionalMovementIndex {
    /// Textbook settings: `DMI(14)`.
    fn default() -> Self {
        Self::new(Self::DEFAULT_PERIOD)
    }
}

// =========================================================================
// Streaming versions of dx_slice / plus_dm_slice / minus_dm_slice / adxr_slice.
// =========================================================================

/// Wilder-smoothed +DM, -DM and DX (streaming). Same values as [`plus_dm_slice`],
/// [`minus_dm_slice`] and [`dx_slice`].
#[derive(Debug, Clone)]
pub struct DirectionalMovement {
    period: usize,
    prev: Option<Bar>,
    s_tr: f64,
    s_plus: f64,
    s_minus: f64,
    plus_dm: f64,
    minus_dm: f64,
    dx: f64,
    count: usize,
}

impl DirectionalMovement {
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating `period`.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or too large.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        crate::core::validate::check_period("period", period, 1)?;
        Ok(Self {
            period,
            prev: None,
            s_tr: 0.0,
            s_plus: 0.0,
            s_minus: 0.0,
            plus_dm: f64::NAN,
            minus_dm: f64::NAN,
            dx: f64::NAN,
            count: 0,
        })
    }

    /// Wilder-smoothed +DM (sum form). Ready after `period` bars.
    pub fn plus_dm(&self) -> f64 {
        self.plus_dm
    }

    /// Wilder-smoothed -DM (sum form). Ready after `period` bars.
    pub fn minus_dm(&self) -> f64 {
        self.minus_dm
    }

    /// Directional Movement Index (DX). Ready after `period + 1` bars.
    pub fn dx(&self) -> f64 {
        self.dx
    }
}

impl Default for DirectionalMovement {
    /// Textbook settings: 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for DirectionalMovement {
    fn name(&self) -> &str {
        "DirectionalMovement"
    }
    /// True once DX is available.
    fn initialized(&self) -> bool {
        self.dx.is_finite()
    }
    fn has_inputs(&self) -> bool {
        self.count > 0
    }
    fn reset(&mut self) {
        *self = Self::new_checked(self.period).expect("period was validated");
    }
}

impl BarIndicator for DirectionalMovement {
    fn update_bar(&mut self, bar: &Bar) {
        if !bar.is_valid() {
            return;
        }
        let i = self.count;
        self.count += 1;
        if let Some(p) = self.prev {
            let dp = bar.high - p.high;
            let dm = p.low - bar.low;
            let add_p = if dp > 0.0 && dp > dm { dp } else { 0.0 };
            let add_m = if dm > 0.0 && dm > dp { dm } else { 0.0 };
            let tr = bar.tr(Some(p.close));
            if i < self.period {
                self.s_plus += add_p;
                self.s_minus += add_m;
                self.s_tr += tr;
            } else {
                let n = self.period as f64;
                self.s_tr = self.s_tr - self.s_tr / n + tr;
                self.s_plus = self.s_plus - self.s_plus / n + add_p;
                self.s_minus = self.s_minus - self.s_minus / n + add_m;
                self.dx = if self.s_tr > 1e-12 {
                    let pdi = 100.0 * self.s_plus / self.s_tr;
                    let mdi = 100.0 * self.s_minus / self.s_tr;
                    let den = pdi + mdi;
                    if den > 1e-12 { 100.0 * (pdi - mdi).abs() / den } else { 0.0 }
                } else {
                    0.0
                };
            }
        }
        if i + 1 >= self.period {
            self.plus_dm = self.s_plus;
            self.minus_dm = self.s_minus;
        }
        self.prev = Some(*bar);
    }
}

/// Average Directional Movement Rating (streaming): mean of today's ADX and the ADX
/// `period - 1` bars ago. Same values as [`adxr_slice`].
#[derive(Debug, Clone)]
pub struct AverageDirectionalMovementRating {
    adx: AverageDirectionalIndex,
    history: crate::core::ring_buffer::RingBuffer<f64>,
    offset: usize,
    value: f64,
}

impl AverageDirectionalMovementRating {
    pub const DEFAULT_PERIOD: usize = 14;

    /// Creates the indicator, validating `period`.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod) if `period` is 0 or too large.
    pub fn new_checked(period: usize) -> IndicatorResult<Self> {
        let offset = period.saturating_sub(1);
        Ok(Self {
            adx: AverageDirectionalIndex::new_checked(period)?,
            history: crate::core::ring_buffer::RingBuffer::new(offset + 1),
            offset,
            value: f64::NAN,
        })
    }

    /// The underlying ADX value.
    pub fn adx(&self) -> f64 {
        self.adx.adx()
    }
}

impl Default for AverageDirectionalMovementRating {
    /// Textbook settings: 14.
    fn default() -> Self {
        Self::new_checked(Self::DEFAULT_PERIOD).expect("default parameters are valid")
    }
}

impl Indicator for AverageDirectionalMovementRating {
    fn name(&self) -> &str {
        "AverageDirectionalMovementRating"
    }
    fn initialized(&self) -> bool {
        self.value.is_finite()
    }
    fn has_inputs(&self) -> bool {
        self.adx.has_inputs()
    }
    fn reset(&mut self) {
        self.adx.reset();
        self.history.clear();
        self.value = f64::NAN;
    }
}

impl BarIndicator for AverageDirectionalMovementRating {
    fn update_bar(&mut self, bar: &Bar) {
        self.adx.update_bar(bar);
        let curr = if self.adx.initialized() { self.adx.adx() } else { f64::NAN };
        self.history.push(curr);
        self.value = if self.history.len() > self.offset {
            let prev = self.history[self.offset];
            if curr.is_finite() && prev.is_finite() { (curr + prev) * 0.5 } else { f64::NAN }
        } else {
            f64::NAN
        };
    }
}

impl AverageDirectionalMovementRating {
    /// Current ADXR (NaN until ready).
    pub fn value(&self) -> f64 {
        self.value
    }
}

pub type DX = DirectionalMovement;
pub type ADXR = AverageDirectionalMovementRating;
