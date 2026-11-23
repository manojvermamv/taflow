//! Error metrics ported from mihakralj/pinescript (MIT).

#[macro_use]
mod common;

mod ema_errors;
mod ema_relative;
mod pair_losses;

pub use ema_errors::*;
pub use ema_relative::*;
pub use pair_losses::*;
