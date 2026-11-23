//! Python functions for the indicators ported from mihakralj/pinescript (MIT).
//! One file per group; each has a `register` function.

pub mod iir_ma;
pub mod iir_ma2;
pub mod fir_ma;
pub mod filters1;
pub mod filters2;
pub mod channels;
pub mod cycles;
pub mod trend;
pub mod oscillators1;
pub mod oscillators2;
pub mod volatility;
pub mod volume;
pub mod metrics;
pub mod statistics1;
pub mod statistics2;
pub mod numerics1;
pub mod numerics2;

use pyo3::prelude::*;

/// Adds every function of every group to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    iir_ma::register(m)?;
    iir_ma2::register(m)?;
    fir_ma::register(m)?;
    filters1::register(m)?;
    filters2::register(m)?;
    channels::register(m)?;
    cycles::register(m)?;
    trend::register(m)?;
    oscillators1::register(m)?;
    oscillators2::register(m)?;
    volatility::register(m)?;
    volume::register(m)?;
    metrics::register(m)?;
    statistics1::register(m)?;
    statistics2::register(m)?;
    numerics1::register(m)?;
    numerics2::register(m)?;
    Ok(())
}
