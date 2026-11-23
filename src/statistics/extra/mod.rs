//! Rolling statistics ported from mihakralj/pinescript (MIT).

mod shared1;
mod shared2;

mod cma;
mod cointegration;
mod covariance;
mod entropy;
mod granger;
mod hurst;
mod iqr;
mod kendall;
mod means;
mod mode_exact;
mod moments;

mod meandev;
mod percentile;
mod polyfit;
mod robust_means;
mod skew;
mod spearman;
mod stderr;
mod sum;
mod theil;
mod ztest;

pub use cma::*;
pub use cointegration::*;
pub use covariance::*;
pub use entropy::*;
pub use granger::*;
pub use hurst::*;
pub use iqr::*;
pub use kendall::*;
pub use means::*;
pub use mode_exact::*;
pub use moments::*;

pub use meandev::*;
pub use percentile::*;
pub use polyfit::*;
pub use robust_means::*;
pub use skew::*;
pub use spearman::*;
pub use stderr::*;
pub use sum::*;
pub use theil::*;
pub use ztest::*;
