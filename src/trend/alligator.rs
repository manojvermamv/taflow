use std::fmt::Display;
use crate::average::rma::RunningMovingAverage;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator, ValueIndicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Bill Williams Alligator Indicator
///
/// Composed of three smoothed moving averages (Wilder's RMA) displaced into the future:
/// - Jaw (Blue line): 13-period smoothed moving average, displaced 8 bars forward
/// - Teeth (Red line): 8-period smoothed moving average, displaced 5 bars forward
/// - Lips (Green line): 5-period smoothed moving average, displaced 3 bars forward
#[derive(Debug, Clone)]
pub struct Alligator {
    jaw_period: usize,
    jaw_shift: usize,
    teeth_period: usize,
    teeth_shift: usize,
    lips_period: usize,
    lips_shift: usize,

    jaw_rma: RunningMovingAverage,
    teeth_rma: RunningMovingAverage,
    lips_rma: RunningMovingAverage,

    jaw_buf: RingBuffer<f64>,
    teeth_buf: RingBuffer<f64>,
    lips_buf: RingBuffer<f64>,

    jaw_val: f64,
    teeth_val: f64,
    lips_val: f64,
    count: usize,
}

impl Alligator {
    pub const DEFAULT_JAW_PERIOD: usize = 13;
    pub const DEFAULT_JAW_SHIFT: usize = 8;
    pub const DEFAULT_TEETH_PERIOD: usize = 8;
    pub const DEFAULT_TEETH_SHIFT: usize = 5;
    pub const DEFAULT_LIPS_PERIOD: usize = 5;
    pub const DEFAULT_LIPS_SHIFT: usize = 3;

    pub fn new(
        jaw_period: usize,
        jaw_shift: usize,
        teeth_period: usize,
        teeth_shift: usize,
        lips_period: usize,
        lips_shift: usize,
    ) -> Self {
        Self::new_checked(
            jaw_period,
            jaw_shift,
            teeth_period,
            teeth_shift,
            lips_period,
            lips_shift,
        )
        .expect("Invalid Alligator parameters")
    }

    pub fn new_default() -> Self {
        Self::new(
            Self::DEFAULT_JAW_PERIOD,
            Self::DEFAULT_JAW_SHIFT,
            Self::DEFAULT_TEETH_PERIOD,
            Self::DEFAULT_TEETH_SHIFT,
            Self::DEFAULT_LIPS_PERIOD,
            Self::DEFAULT_LIPS_SHIFT,
        )
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(
        jaw_period: usize,
        jaw_shift: usize,
        teeth_period: usize,
        teeth_shift: usize,
        lips_period: usize,
        lips_shift: usize,
    ) -> IndicatorResult<Self> {
        if jaw_period == 0 || teeth_period == 0 || lips_period == 0 {
            return Err(IndicatorError::CalculationError(
                "Alligator periods must be greater than 0".to_string(),
            ));
        }

        Ok(Self {
            jaw_period,
            jaw_shift,
            teeth_period,
            teeth_shift,
            lips_period,
            lips_shift,
            jaw_rma: RunningMovingAverage::new_checked(jaw_period)?,
            teeth_rma: RunningMovingAverage::new_checked(teeth_period)?,
            lips_rma: RunningMovingAverage::new_checked(lips_period)?,
            jaw_buf: RingBuffer::new(jaw_shift.max(1)),
            teeth_buf: RingBuffer::new(teeth_shift.max(1)),
            lips_buf: RingBuffer::new(lips_shift.max(1)),
            jaw_val: f64::NAN,
            teeth_val: f64::NAN,
            lips_val: f64::NAN,
            count: 0,
        })
    }

    #[inline]
    pub fn jaw(&self) -> f64 {
        self.jaw_val
    }

    #[inline]
    pub fn teeth(&self) -> f64 {
        self.teeth_val
    }

    #[inline]
    pub fn lips(&self) -> f64 {
        self.lips_val
    }

    pub fn update_raw(&mut self, val: f64) -> (f64, f64, f64) {
        if !val.is_finite() {
            return (self.jaw_val, self.teeth_val, self.lips_val);
        }

        self.count += 1;
        let j = self.jaw_rma.update_raw(val);
        let t = self.teeth_rma.update_raw(val);
        let l = self.lips_rma.update_raw(val);

        if self.jaw_shift > 0 {
            if self.jaw_buf.len() == self.jaw_shift {
                self.jaw_val = self.jaw_buf.oldest().unwrap_or(j);
            }
            self.jaw_buf.push(j);
        } else {
            self.jaw_val = j;
        }

        if self.teeth_shift > 0 {
            if self.teeth_buf.len() == self.teeth_shift {
                self.teeth_val = self.teeth_buf.oldest().unwrap_or(t);
            }
            self.teeth_buf.push(t);
        } else {
            self.teeth_val = t;
        }

        if self.lips_shift > 0 {
            if self.lips_buf.len() == self.lips_shift {
                self.lips_val = self.lips_buf.oldest().unwrap_or(l);
            }
            self.lips_buf.push(l);
        } else {
            self.lips_val = l;
        }

        (self.jaw_val, self.teeth_val, self.lips_val)
    }

    pub fn compute_slice(
        data: &[f64],
        jaw_p: usize,
        jaw_s: usize,
        teeth_p: usize,
        teeth_s: usize,
        lips_p: usize,
        lips_s: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let n = data.len();
        let mut alligator = Self::new_checked(jaw_p, jaw_s, teeth_p, teeth_s, lips_p, lips_s)?;
        let mut jaw_out = Vec::with_capacity(n);
        let mut teeth_out = Vec::with_capacity(n);
        let mut lips_out = Vec::with_capacity(n);

        for &val in data {
            let (j, t, l) = alligator.update_raw(val);
            jaw_out.push(j);
            teeth_out.push(t);
            lips_out.push(l);
        }

        Ok((jaw_out, teeth_out, lips_out))
    }
}

impl Indicator for Alligator {
    fn name(&self) -> &str {
        "Alligator"
    }

    fn initialized(&self) -> bool {
        self.count >= self.jaw_period + self.jaw_shift
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.jaw_rma.reset();
        self.teeth_rma.reset();
        self.lips_rma.reset();
        self.jaw_buf.clear();
        self.teeth_buf.clear();
        self.lips_buf.clear();
        self.jaw_val = f64::NAN;
        self.teeth_val = f64::NAN;
        self.lips_val = f64::NAN;
        self.count = 0;
    }
}

impl BarIndicator for Alligator {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_raw(bar.hl2());
    }
}

impl Display for Alligator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Alligator(Jaw={}+{}, Teeth={}+{}, Lips={}+{})",
            self.jaw_period,
            self.jaw_shift,
            self.teeth_period,
            self.teeth_shift,
            self.lips_period,
            self.lips_shift
        )
    }
}

/// Gator Oscillator
///
/// Derived from the Alligator indicator:
/// - Upper histogram: abs(Jaw - Teeth)
/// - Lower histogram: -abs(Teeth - Lips)
#[derive(Debug, Clone)]
pub struct GatorOscillator {
    alligator: Alligator,
    upper: f64,
    lower: f64,
}

impl GatorOscillator {
    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(jaw_p: usize, teeth_p: usize, lips_p: usize) -> Self {
        Self::new_checked(jaw_p, teeth_p, lips_p).expect("Invalid GatorOscillator parameters")
    }

    pub fn new_default() -> Self {
        Self::new(13, 8, 5)
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(jaw_p: usize, teeth_p: usize, lips_p: usize) -> IndicatorResult<Self> {
        let alligator = Alligator::new_checked(jaw_p, 8, teeth_p, 5, lips_p, 3)?;
        Ok(Self {
            alligator,
            upper: f64::NAN,
            lower: f64::NAN,
        })
    }

    #[inline]
    pub fn upper(&self) -> f64 {
        self.upper
    }

    #[inline]
    pub fn lower(&self) -> f64 {
        self.lower
    }

    pub fn update_raw(&mut self, val: f64) -> (f64, f64) {
        let (j, t, l) = self.alligator.update_raw(val);
        if j.is_finite() && t.is_finite() {
            self.upper = (j - t).abs();
        } else {
            self.upper = f64::NAN;
        }

        if t.is_finite() && l.is_finite() {
            self.lower = -(t - l).abs();
        } else {
            self.lower = f64::NAN;
        }

        (self.upper, self.lower)
    }

    pub fn compute_slice(
        high: &[f64],
        low: &[f64],
        jaw_p: usize,
        teeth_p: usize,
        lips_p: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        let n = high.len().min(low.len());
        let mut gator = Self::new_checked(jaw_p, teeth_p, lips_p)?;
        let mut up_out = Vec::with_capacity(n);
        let mut low_out = Vec::with_capacity(n);

        for i in 0..n {
            let hl2 = (high[i] + low[i]) * 0.5;
            let (u, l) = gator.update_raw(hl2);
            up_out.push(u);
            low_out.push(l);
        }

        Ok((up_out, low_out))
    }
}

impl Indicator for GatorOscillator {
    fn name(&self) -> &str {
        "GatorOscillator"
    }

    fn initialized(&self) -> bool {
        self.alligator.initialized()
    }

    fn has_inputs(&self) -> bool {
        self.alligator.has_inputs()
    }

    fn reset(&mut self) {
        self.alligator.reset();
        self.upper = f64::NAN;
        self.lower = f64::NAN;
    }
}

impl BarIndicator for GatorOscillator {
    fn update_bar(&mut self, bar: &Bar) {
        self.update_raw(bar.hl2());
    }
}

impl Display for GatorOscillator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GatorOscillator")
    }
}

impl Default for Alligator {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}

impl Default for GatorOscillator {
    /// Same values as [`Self::new_default`].
    fn default() -> Self {
        Self::new_default()
    }
}
