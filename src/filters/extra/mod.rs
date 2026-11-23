//! Digital filters ported from mihakralj/pinescript (MIT).

/// Implements `Indicator` and `ValueIndicator` for a single-output filter.
///
/// The type needs the fields `value: f64` and `count: usize`, a method
/// `fn step(&mut self, x: f64) -> f64` (called with `count` = number of earlier inputs) and
/// a method `fn clear(&mut self)` that restores the initial state. The calling file must
/// import `Indicator` and `ValueIndicator`. Non-finite inputs are
/// skipped and leave the state unchanged. The output counts as ready once it is finite.
macro_rules! single_output_filter {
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

/// Runs a single-output filter over `data`: NaN where the input is not finite or the
/// output is not ready yet.
fn run_slice<T: crate::core::traits::ValueIndicator>(mut ind: T, data: &[f64]) -> Vec<f64> {
    data.iter()
        .map(|&x| {
            if x.is_finite() {
                ind.update_raw(x);
                if ind.initialized() { ind.value() } else { f64::NAN }
            } else {
                f64::NAN
            }
        })
        .collect()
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

mod adaptive_fir;
mod adaptive_laguerre;
mod bandpass_fir;
mod biquad;
mod denoise;
mod ehlers_iir;
mod ehlers_misc;
mod hodrick_prescott;
mod local_regression;
mod recursive;
mod swiss_army_knife;
mod window;

pub use adaptive_fir::*;
pub use adaptive_laguerre::*;
pub use bandpass_fir::*;
pub use biquad::*;
pub use denoise::*;
pub use ehlers_iir::*;
pub use ehlers_misc::*;
pub use hodrick_prescott::*;
pub use local_regression::*;
pub use recursive::*;
pub use swiss_army_knife::*;
pub use window::*;
