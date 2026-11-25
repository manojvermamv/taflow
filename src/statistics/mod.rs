pub mod correlation;
pub mod dispersion;
pub mod regression;
pub mod robust;

pub use correlation::Correlation;
pub use dispersion::*;
pub use regression::LinearRegression;
pub use robust::{ExpandingRange, QuartileMethod, RobustZScore};

// Convenient aliases
pub type LinReg = LinearRegression;
pub type Correl = Correlation;

// Indicators ported from mihakralj/pinescript (MIT).
pub mod extra;
pub use extra::*;
