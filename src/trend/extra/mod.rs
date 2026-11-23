//! Trend dynamics indicators ported from mihakralj/pinescript (MIT).

mod adxr_capped;
mod amat;
mod aroon_pw;
mod dmx;
mod ghla;
mod ht_trendmode;
mod pfe;
mod qstick;
mod ravi;
mod ttm;
mod vhf;

pub use adxr_capped::*;
pub use amat::*;
pub use aroon_pw::*;
pub use dmx::*;
pub use ghla::*;
pub use ht_trendmode::*;
pub use pfe::*;
pub use qstick::*;
pub use ravi::*;
pub use ttm::*;
pub use vhf::*;

use crate::core::traits::ValueIndicator;

/// Runs a single-input streaming indicator over `data`: NaN where the input is not finite
/// or the indicator is not yet initialized, else the current value.
fn run_slice<T: ValueIndicator>(mut ind: T, data: &[f64]) -> Vec<f64> {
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

/// `1.0`, `-1.0` or `0.0` by the sign of `x` (zero stays zero, unlike `f64::signum`).
fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}
