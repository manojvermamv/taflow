//! FIR moving averages and forecasts ported from mihakralj/pinescript (MIT).

mod running;

mod kernel_ma;
mod mlp;
mod rain_rwma;
mod regression_ma;
mod wma_chain;

pub use kernel_ma::*;
pub use mlp::*;
pub use rain_rwma::*;
pub use regression_ma::*;
pub use wma_chain::*;
