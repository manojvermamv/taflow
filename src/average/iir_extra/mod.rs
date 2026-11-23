//! IIR moving averages ported from mihakralj/pinescript (MIT).

mod zldema;
mod adxvma;
mod ahrens;
mod coral;
mod decycler2;
mod dsma;
mod gdema;
mod hema;
mod holt;
mod htit;
mod jma;
mod lema;
mod vidya_sd;
mod mama;
mod mavp;
mod mcnma;
mod nma;
mod qema;
mod rema;
mod rgma;
mod trama;
mod vama;
mod yzvama;
mod zltema;

pub use zldema::*;
pub use adxvma::*;
pub use ahrens::*;
pub use coral::*;
pub use decycler2::*;
pub use dsma::*;
pub use gdema::*;
pub use hema::*;
pub use holt::*;
pub use htit::*;
pub use jma::*;
pub use lema::*;
pub use vidya_sd::*;
pub use mama::*;
pub use mavp::*;
pub use mcnma::*;
pub use nma::*;
pub use qema::*;
pub use rema::*;
pub use rgma::*;
pub use trama::*;
pub use vama::*;
pub use yzvama::*;
pub use zltema::*;

use crate::core::traits::ValueIndicator;

/// Runs a single-input streaming indicator over `data`: NaN where the input is not finite
/// or the indicator is not yet initialized, else the current value.
pub(crate) fn run_slice<T: ValueIndicator>(mut ind: T, data: &[f64]) -> Vec<f64> {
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
