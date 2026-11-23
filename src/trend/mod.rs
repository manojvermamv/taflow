pub mod adaptive;
pub mod alligator;
pub mod aroon;
pub mod dm;
pub mod ichimoku;
pub mod psar;
pub mod stops;
pub mod vwma;

pub use adaptive::{FractalAdaptiveMovingAverage, VariableIndexDynamicAverage, FRAMA, VIDYA};
pub use alligator::{Alligator, GatorOscillator};
pub use aroon::{Aroon, AroonOscillator};
pub use dm::{
    adxr_slice, dx_slice, minus_dm_slice, plus_dm_slice, AverageDirectionalIndex,
    AverageDirectionalMovementRating, DirectionalMovement, DirectionalMovementIndex, ADX, ADXR,
    DMI, DX,
};
pub use ichimoku::IchimokuKinkoHyo;
pub use psar::ParabolicSar;
pub use stops::{ChandeKrollStop, ChandelierExit};
pub use vwma::{VolumeWeightedMovingAverage, VWMA};

// Convenient aliases
pub type PSAR = ParabolicSar;
pub type Ichimoku = IchimokuKinkoHyo;

// Indicators ported from mihakralj/pinescript (MIT).
pub mod extra;
pub use extra::*;
