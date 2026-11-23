pub mod correlation;
pub mod dispersion;
pub mod regression;

pub use correlation::Correlation;
pub use dispersion::*;
pub use regression::LinearRegression;

// Convenient aliases
pub type LinReg = LinearRegression;
pub type Correl = Correlation;

// Indicators ported from mihakralj/pinescript (MIT).
pub mod extra;
pub use extra::*;
