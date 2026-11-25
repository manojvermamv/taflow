//! Wilder smoothing with a choice of floating-point update form (internal).
//!
//! Both forms compute the same running average: a simple mean of the first `period`
//! values, then `new = old + (x - old) / period`. They differ only in the last bits:
//!
//! - **weighted** (taflow's historical form, used by [`RMA`](crate::average::RMA)):
//!   `alpha * x + (1 - alpha) * old`, with `alpha = 1 / period`;
//! - **divided** (Wilder's own recurrence, used by most reference implementations):
//!   `(old * (period - 1) + x) / period`.

/// A Wilder running average. The first `period` updates give the plain mean so far.
#[derive(Debug, Clone)]
pub(crate) struct WilderAverage {
    period: usize,
    alpha: f64,
    divided: bool,
    sum: f64,
    value: f64,
    count: usize,
}

impl WilderAverage {
    /// `period` must be at least 1; callers validate it.
    pub(crate) fn new(period: usize, divided: bool) -> Self {
        Self { period, alpha: 1.0 / period as f64, divided, sum: 0.0, value: 0.0, count: 0 }
    }

    /// Feeds one value and returns the average.
    pub(crate) fn update(&mut self, x: f64) -> f64 {
        self.count += 1;
        if self.count <= self.period {
            self.sum += x;
            self.value = self.sum / self.count as f64;
        } else if self.divided {
            let p = self.period as f64;
            self.value = (self.value * (p - 1.0) + x) / p;
        } else {
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value;
        }
        self.value
    }

    /// True once `period` values have been averaged.
    pub(crate) fn ready(&self) -> bool {
        self.count >= self.period
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new(self.period, self.divided);
    }
}
