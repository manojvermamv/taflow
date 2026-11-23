//! Cycle indicators ported from mihakralj/pinescript (MIT).

/// Implements `Indicator` and `ValueIndicator` for a value-input cycle indicator.
///
/// The type needs the fields `value: f64` (the main output) and `count: usize`, a method
/// `fn step(&mut self, x: f64) -> f64` (called with `count` = number of earlier inputs; it
/// returns the main output and sets the other outputs) and a method `fn clear(&mut self)`
/// that restores the initial state. The calling file must import `Indicator` and
/// `ValueIndicator`. Non-finite inputs are skipped and leave the state unchanged. The output
/// counts as ready once the main output is finite.
macro_rules! value_cycle_indicator {
    ($t:ty, $name:expr) => {
        impl Indicator for $t {
            fn name(&self) -> &str {
                $name
            }

            fn initialized(&self) -> bool {
                self.value.is_finite()
            }

            fn has_inputs(&self) -> bool {
                self.count > 0
            }

            fn reset(&mut self) {
                self.clear();
            }
        }

        impl ValueIndicator for $t {
            fn value(&self) -> f64 {
                self.value
            }

            fn update_raw(&mut self, x: f64) -> f64 {
                if !x.is_finite() {
                    return self.value;
                }
                self.value = self.step(x);
                self.count += 1;
                self.value
            }
        }
    };
}

/// Runs a value indicator over `data` and collects `K` outputs per input with `get`: NaN
/// where the input is not finite or the indicator is not ready yet.
fn run_outputs<T, const K: usize>(mut ind: T, data: &[f64], get: impl Fn(&T) -> [f64; K]) -> [Vec<f64>; K]
where
    T: crate::core::traits::ValueIndicator,
{
    let mut out: [Vec<f64>; K] = std::array::from_fn(|_| Vec::with_capacity(data.len()));
    for &x in data {
        let vals = if x.is_finite() {
            ind.update_raw(x);
            if ind.initialized() { get(&ind) } else { [f64::NAN; K] }
        } else {
            [f64::NAN; K]
        };
        for (col, v) in out.iter_mut().zip(vals) {
            col.push(v);
        }
    }
    out
}

/// Runs a single-output value indicator over `data` (see [`run_outputs`]).
fn run_slice<T: crate::core::traits::ValueIndicator>(ind: T, data: &[f64]) -> Vec<f64> {
    let [out] = run_outputs(ind, data, |x| [x.value()]);
    out
}

/// A missing (non-finite) value reads as 0.
fn nz(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

/// `k` values back in `buf` (0 = newest); 0 before that value exists or if it is not finite.
fn back0(buf: &crate::core::ring_buffer::RingBuffer<f64>, k: usize) -> f64 {
    buf.get_back(k).map_or(0.0, nz)
}

/// Rounds half up (towards positive infinity), the way the reference rounds.
fn round_half_up(x: f64) -> f64 {
    let f = x.floor();
    if x - f >= 0.5 { f + 1.0 } else { f }
}

/// Checks `lo <= value <= hi` for an integer parameter.
fn check_int_range(
    name: &'static str,
    value: usize,
    lo: usize,
    hi: usize,
    reason: &'static str,
) -> crate::core::types::IndicatorResult<()> {
    if (lo..=hi).contains(&value) {
        Ok(())
    } else {
        Err(crate::core::types::IndicatorError::InvalidParameter { name, value: value as f64, reason })
    }
}

mod astro;
mod correlation;
mod eacp;
mod ehlers;
mod hilbert;

pub use astro::*;
pub use correlation::*;
pub use eacp::*;
pub use ehlers::*;
pub use hilbert::*;
