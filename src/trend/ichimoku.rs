use std::fmt::Display;
use crate::core::ring_buffer::RingBuffer;
use crate::core::traits::{BarIndicator, Indicator};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};

/// Ichimoku Kinko Hyo
#[derive(Debug, Clone)]
pub struct IchimokuKinkoHyo {
    tenkan_period: usize,
    kijun_period: usize,
    senkou_b_period: usize,
    tenkan_high: RingBuffer<f64>,
    tenkan_low: RingBuffer<f64>,
    kijun_high: RingBuffer<f64>,
    kijun_low: RingBuffer<f64>,
    senkou_b_high: RingBuffer<f64>,
    senkou_b_low: RingBuffer<f64>,
    tenkan: f64,
    kijun: f64,
    senkou_span_a: f64,
    senkou_span_b: f64,
    count: usize,
}

impl IchimokuKinkoHyo {
    /// Creates the indicator, panicking on invalid parameters.
    ///
    /// # Panics
    /// If any parameter is invalid: exactly the cases where [`Self::new_checked`]
    /// returns an error. Use `new_checked` to handle bad input without panicking.
    #[must_use]
    pub fn new(tenkan: usize, kijun: usize, senkou_b: usize) -> Self {
        Self::new_checked(tenkan, kijun, senkou_b).expect("Invalid Ichimoku parameters")
    }

    /// Creates the indicator, validating every parameter.
    ///
    /// # Errors
    /// [`InvalidPeriod`](crate::core::types::IndicatorError::InvalidPeriod)
    /// for an out-of-range period, or
    /// [`InvalidParameter`](crate::core::types::IndicatorError::InvalidParameter)
    /// for another invalid parameter.
    pub fn new_checked(
        tenkan: usize,
        kijun: usize,
        senkou_b: usize,
    ) -> IndicatorResult<Self> {
        if tenkan == 0 || kijun == 0 || senkou_b == 0 {
            return Err(IndicatorError::InvalidPeriod {
                period: tenkan.min(kijun).min(senkou_b),
                max: 10_000,
            });
        }
        Ok(Self {
            tenkan_period: tenkan,
            kijun_period: kijun,
            senkou_b_period: senkou_b,
            tenkan_high: RingBuffer::new(tenkan),
            tenkan_low: RingBuffer::new(tenkan),
            kijun_high: RingBuffer::new(kijun),
            kijun_low: RingBuffer::new(kijun),
            senkou_b_high: RingBuffer::new(senkou_b),
            senkou_b_low: RingBuffer::new(senkou_b),
            tenkan: 0.0,
            kijun: 0.0,
            senkou_span_a: 0.0,
            senkou_span_b: 0.0,
            count: 0,
        })
    }

    #[inline]
    pub fn tenkan(&self) -> f64 {
        self.tenkan
    }

    #[inline]
    pub fn kijun(&self) -> f64 {
        self.kijun
    }

    #[inline]
    pub fn senkou_span_a(&self) -> f64 {
        self.senkou_span_a
    }

    #[inline]
    pub fn senkou_span_b(&self) -> f64 {
        self.senkou_span_b
    }
}

impl Indicator for IchimokuKinkoHyo {
    fn name(&self) -> &str {
        "IchimokuKinkoHyo"
    }

    fn initialized(&self) -> bool {
        self.count >= self.senkou_b_period
    }

    fn has_inputs(&self) -> bool {
        self.count > 0
    }

    fn reset(&mut self) {
        self.tenkan_high.clear();
        self.tenkan_low.clear();
        self.kijun_high.clear();
        self.kijun_low.clear();
        self.senkou_b_high.clear();
        self.senkou_b_low.clear();
        self.tenkan = 0.0;
        self.kijun = 0.0;
        self.senkou_span_a = 0.0;
        self.senkou_span_b = 0.0;
        self.count = 0;
    }
}

impl BarIndicator for IchimokuKinkoHyo {
    fn update_bar(&mut self, bar: &Bar) {
        self.count += 1;
        self.tenkan_high.push(bar.high);
        self.tenkan_low.push(bar.low);
        self.kijun_high.push(bar.high);
        self.kijun_low.push(bar.low);
        self.senkou_b_high.push(bar.high);
        self.senkou_b_low.push(bar.low);

        if self.count >= self.tenkan_period {
            self.tenkan = (self.tenkan_high.max() + self.tenkan_low.min()) * 0.5;
        }
        if self.count >= self.kijun_period {
            self.kijun = (self.kijun_high.max() + self.kijun_low.min()) * 0.5;
            self.senkou_span_a = (self.tenkan + self.kijun) * 0.5;
        }
        if self.count >= self.senkou_b_period {
            self.senkou_span_b = (self.senkou_b_high.max() + self.senkou_b_low.min()) * 0.5;
        }
    }
}

impl Display for IchimokuKinkoHyo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Ichimoku({}, {}, {})",
            self.tenkan_period, self.kijun_period, self.senkou_b_period
        )
    }
}
