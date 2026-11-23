//! Convenience batch (vectorized) API.
//!
//! Every function here runs the crate's own streaming implementation over a slice, so a
//! batch result is identical, value for value, to feeding the same data to the streaming
//! struct. Outputs have the same length as the input; warm-up positions are `f64::NAN`.

use crate::average::{ema::ExponentialMovingAverage, sma::SimpleMovingAverage};
use crate::core::types::{Bar, IndicatorError, IndicatorResult};
use crate::momentum::{
    cci::CommodityChannelIndex, macd::MovingAverageConvergenceDivergence,
    rsi::RelativeStrengthIndex, stochastics::StochasticOscillator, williams_r::WilliamsR,
};
use crate::trend::dm::AverageDirectionalIndex;
use crate::volatility::{atr::AverageTrueRange, bb::BollingerBands};
use crate::volume::obv::OnBalanceVolume;

/// Namespace for slice-in / vector-out indicator functions.
pub struct Batch;

/// Checks that all OHLC(V) input slices share one length.
fn same_len(n: usize, others: &[usize]) -> IndicatorResult<()> {
    match others.iter().find(|&&len| len != n) {
        Some(&actual) => Err(IndicatorError::MismatchedLength { expected: n, actual }),
        None => Ok(()),
    }
}

/// Builds bars from high/low/close (open = close, volume = 0).
fn hlc_bars(high: &[f64], low: &[f64], close: &[f64]) -> IndicatorResult<Vec<Bar>> {
    same_len(high.len(), &[low.len(), close.len()])?;
    Ok((0..high.len())
        .map(|i| Bar::new(close[i], high[i], low[i], close[i], 0.0))
        .collect())
}

impl Batch {
    pub fn sma(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        SimpleMovingAverage::compute_slice(data, period)
    }

    pub fn ema(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        ExponentialMovingAverage::compute_slice(data, period)
    }

    pub fn rsi(data: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        RelativeStrengthIndex::compute_slice(data, period)
    }

    /// Returns `(macd, signal, histogram)`.
    pub fn macd(
        data: &[f64],
        fast: usize,
        slow: usize,
        signal: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        MovingAverageConvergenceDivergence::compute_slice(data, fast, slow, signal)
    }

    /// Bollinger Bands with separate up/down deviation multipliers.
    /// Returns `(middle, upper, lower)`.
    pub fn bbands(
        data: &[f64],
        period: usize,
        dev_up: f64,
        dev_dn: f64,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        for (name, v) in [("dev_up", dev_up), ("dev_dn", dev_dn)] {
            if !v.is_finite() || v < 0.0 {
                return Err(IndicatorError::InvalidParameter {
                    name,
                    value: v,
                    reason: "deviation multiplier must be finite and >= 0",
                });
            }
        }
        // Run with k = 1 so (upper - middle) is exactly one standard deviation.
        let (mid, up1, _) = BollingerBands::compute_slice(data, period, 1.0)?;
        let upper = mid.iter().zip(&up1).map(|(m, u)| m + dev_up * (u - m)).collect();
        let lower = mid.iter().zip(&up1).map(|(m, u)| m - dev_dn * (u - m)).collect();
        Ok((mid, upper, lower))
    }

    pub fn atr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        AverageTrueRange::compute_bars(&hlc_bars(high, low, close)?, period)
    }

    pub fn adx(high: &[f64], low: &[f64], close: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        Ok(AverageDirectionalIndex::compute_bars(&hlc_bars(high, low, close)?, period)?.0)
    }

    /// Returns `(%K, %D)`.
    pub fn stoch(
        high: &[f64],
        low: &[f64],
        close: &[f64],
        k_period: usize,
        d_period: usize,
    ) -> IndicatorResult<(Vec<f64>, Vec<f64>)> {
        StochasticOscillator::compute_bars(&hlc_bars(high, low, close)?, k_period, d_period)
    }

    pub fn obv(close: &[f64], volume: &[f64]) -> IndicatorResult<Vec<f64>> {
        same_len(close.len(), &[volume.len()])?;
        let bars: Vec<Bar> = close
            .iter()
            .zip(volume)
            .map(|(&c, &v)| Bar::new(c, c, c, c, v))
            .collect();
        Ok(OnBalanceVolume::compute_bars(&bars))
    }

    pub fn cci(high: &[f64], low: &[f64], close: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        CommodityChannelIndex::compute_bars(&hlc_bars(high, low, close)?, period)
    }

    pub fn willr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> IndicatorResult<Vec<f64>> {
        WilliamsR::compute_bars(&hlc_bars(high, low, close)?, period)
    }
}
