#![allow(clippy::useless_conversion, clippy::type_complexity, clippy::too_many_arguments)] // pyo3 macro false positive; Python signatures are fixed by the API
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray1};

use super::{as_f64, check_same_len, ArrayIn};

use crate::helpers::{
    avgprice_slice, medprice_slice, midpoint_slice, midprice_slice, mom_slice, rocp_slice,
    rocr100_slice, rocr_slice, true_range_slice, typprice_slice, wclprice_slice,
};
use crate::oscillators::advanced::{
    rvi_volatility_slice, stc_slice, stochf_slice, stochrsi_slice, trix_slice, tsi_slice,
    ultimate_oscillator_slice, vortex_slice, AbsolutePriceOscillator, BalanceOfPower,
    ChandeMomentumOscillator, DetrendedPriceOscillator, ElderRay, KnowSureThing,
    PercentagePriceOscillator, RelativeVigorIndex,
};
use crate::statistics::{
    rolling_beta_slice, rolling_correlation_slice, rolling_median_slice, rolling_mode_slice,
    rolling_stdev_slice, rolling_variance_slice, LinearRegression,
};
use crate::trend::{
    adxr_slice, dx_slice, minus_dm_slice, plus_dm_slice, Alligator, Aroon, AroonOscillator,
    ChandeKrollStop, ChandelierExit, DirectionalMovementIndex, FractalAdaptiveMovingAverage,
    GatorOscillator, VariableIndexDynamicAverage, VolumeWeightedMovingAverage,
};
use crate::volatility::range::{
    bbands_bandwidth_slice, bbands_percent_b_slice, median_bands_slice, random_walk_index_slice,
    ChaikinVolatility, MassIndex,
};
use crate::volume::flow::{
    kvo_slice, nvi_slice, nvi_with_ema_slice, obv_smoothed_slice, pvi_slice, pvi_with_signal_slice,
    ChaikinOscillator, RelativeVolume, VolumeOscillator, VolumeRateOfChange,
};

// ----------------- Trend Following & Stops -----------------

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, jaw_period=13, jaw_shift=8, teeth_period=8, teeth_shift=5, lips_period=5, lips_shift=3))]
pub fn py_alligator<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    jaw_period: usize,
    jaw_shift: usize,
    teeth_period: usize,
    teeth_shift: usize,
    lips_period: usize,
    lips_shift: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let slice = &*as_f64(&data);
    let (j, t, l) = Alligator::compute_slice(slice, jaw_period, jaw_shift, teeth_period, teeth_shift, lips_period, lips_shift)?;
    Ok((j.into_pyarray_bound(py), t.into_pyarray_bound(py), l.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, jaw_period=13, teeth_period=8, lips_period=5))]
pub fn py_gator_oscillator<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    jaw_period: usize,
    teeth_period: usize,
    lips_period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    check_same_len(&[h.len(), l.len()])?;
    let (u, lo) = GatorOscillator::compute_slice(h, l, jaw_period, teeth_period, lips_period)?;
    Ok((u.into_pyarray_bound(py), lo.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, period=22, multiplier=3.0))]
pub fn py_chandelier_exit<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
    multiplier: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let (long_stop, short_stop) = ChandelierExit::compute_slice(h, l, c, period, multiplier)?;
    Ok((long_stop.into_pyarray_bound(py), short_stop.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, p=10, x=1.0, q=9))]
pub fn py_ckstop<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    p: usize,
    x: f64,
    q: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let (long_stop, short_stop) = ChandeKrollStop::compute_slice(h, l, c, p, x, q)?;
    Ok((long_stop.into_pyarray_bound(py), short_stop.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, period=26))]
pub fn py_frama<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    check_same_len(&[h.len(), l.len()])?;
    let out = FractalAdaptiveMovingAverage::compute_slice(h, l, period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=14, alpha=0.2))]
pub fn py_vidya<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    alpha: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = VariableIndexDynamicAverage::compute_slice(slice, period, alpha)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, period=14))]
pub fn py_aroon<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    check_same_len(&[h.len(), l.len()])?;
    let (u, d) = Aroon::compute_slice(h, l, period)?;
    Ok((u.into_pyarray_bound(py), d.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, period=14))]
pub fn py_aroon_oscillator<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    check_same_len(&[h.len(), l.len()])?;
    let out = AroonOscillator::compute_slice(h, l, period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, volume, period=20))]
pub fn py_vwma<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let d = &*as_f64(&data);
    let v = &*as_f64(&volume);
    check_same_len(&[d.len(), v.len()])?;
    let out = VolumeWeightedMovingAverage::compute_slice(d, v, period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14))]
pub fn py_dmi<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let (pdi, mdi) = DirectionalMovementIndex::compute_slice(h, l, c, period)?;
    Ok((pdi.into_pyarray_bound(py), mdi.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14))]
pub fn py_dx<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let out = dx_slice(h, l, c, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14))]
pub fn py_adxr<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let out = adxr_slice(h, l, c, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, period=14))]
pub fn py_plus_dm<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    check_same_len(&[h.len(), l.len()])?;
    let out = plus_dm_slice(h, l, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, period=14))]
pub fn py_minus_dm<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    check_same_len(&[h.len(), l.len()])?;
    let out = minus_dm_slice(h, l, period);
    Ok(out.into_pyarray_bound(py))
}

// ----------------- Oscillators & Momentum -----------------

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, fast_period=12, slow_period=26))]
pub fn py_apo<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    fast_period: usize,
    slow_period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = AbsolutePriceOscillator::compute_slice(slice, fast_period, slow_period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, fast_period=10, slow_period=20))]
pub fn py_po<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    fast_period: usize,
    slow_period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = AbsolutePriceOscillator::compute_slice(slice, fast_period, slow_period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, fast_period=12, slow_period=26, signal_period=9))]
pub fn py_ppo<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    fast_period: usize,
    slow_period: usize,
    signal_period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let slice = &*as_f64(&data);
    let (p, s, h) = PercentagePriceOscillator::compute_slice(slice, fast_period, slow_period, signal_period)?;
    Ok((p.into_pyarray_bound(py), s.into_pyarray_bound(py), h.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn py_bop<'py>(
    py: Python<'py>,
    open_prices: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let o = &*as_f64(&open_prices);
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[o.len(), h.len(), l.len(), c.len()])?;
    let out = BalanceOfPower::compute_slice(o, h, l, c);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_cmo<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = ChandeMomentumOscillator::compute_slice(slice, period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=21, is_centered=false))]
pub fn py_dpo<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    is_centered: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = DetrendedPriceOscillator::compute_slice(slice, period, is_centered)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, period=13))]
pub fn py_elderray<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let (bull, bear) = ElderRay::compute_slice(h, l, c, period)?;
    Ok((bull.into_pyarray_bound(py), bear.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, roclen1=10, roclen2=15, roclen3=20, roclen4=30, smalen1=10, smalen2=10, smalen3=10, smalen4=15, siglen=9))]
pub fn py_kst<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    roclen1: usize,
    roclen2: usize,
    roclen3: usize,
    roclen4: usize,
    smalen1: usize,
    smalen2: usize,
    smalen3: usize,
    smalen4: usize,
    siglen: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let slice = &*as_f64(&data);
    let (k, s) = KnowSureThing::compute_slice(slice, roclen1, roclen2, roclen3, roclen4, smalen1, smalen2, smalen3, smalen4, siglen)?;
    Ok((k.into_pyarray_bound(py), s.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (open_prices, high, low, close, period=10))]
pub fn py_rvi<'py>(
    py: Python<'py>,
    open_prices: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let o = &*as_f64(&open_prices);
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[o.len(), h.len(), l.len(), c.len()])?;
    let (rvi, sig) = RelativeVigorIndex::compute_slice(o, h, l, c, period)?;
    Ok((rvi.into_pyarray_bound(py), sig.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, stdev_period=10, rsi_period=14))]
pub fn py_rvi_volatility<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    stdev_period: usize,
    rsi_period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = rvi_volatility_slice(slice, stdev_period, rsi_period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, fast_length=23, slow_length=50, cycle_length=10, d1_length=3, d2_length=3))]
pub fn py_stc<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    fast_length: usize,
    slow_length: usize,
    cycle_length: usize,
    d1_length: usize,
    d2_length: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = stc_slice(slice, fast_length, slow_length, cycle_length, d1_length, d2_length);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, fastk_period=5, fastd_period=3))]
pub fn py_stochf<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    fastk_period: usize,
    fastd_period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let (k, d) = stochf_slice(h, l, c, fastk_period, fastd_period);
    Ok((k.into_pyarray_bound(py), d.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, rsi_period=14, stoch_period=14, k_period=3, d_period=3))]
pub fn py_stochrsi<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    rsi_period: usize,
    stoch_period: usize,
    k_period: usize,
    d_period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let slice = &*as_f64(&data);
    let (k, d) = stochrsi_slice(slice, rsi_period, stoch_period, k_period, d_period);
    Ok((k.into_pyarray_bound(py), d.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, length=18))]
pub fn py_trix<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    length: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = trix_slice(slice, length);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, long_period=25, short_period=13, signal_period=13))]
pub fn py_tsi<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    long_period: usize,
    short_period: usize,
    signal_period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let slice = &*as_f64(&data);
    let (t, s) = tsi_slice(slice, long_period, short_period, signal_period);
    Ok((t.into_pyarray_bound(py), s.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, period1=7, period2=14, period3=28))]
pub fn py_ultimate_oscillator<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period1: usize,
    period2: usize,
    period3: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let out = ultimate_oscillator_slice(h, l, c, period1, period2, period3);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14))]
pub fn py_vortex<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let (vp, vm) = vortex_slice(h, l, c, period);
    Ok((vp.into_pyarray_bound(py), vm.into_pyarray_bound(py)))
}

// ----------------- Volatility & Channels -----------------

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, ema_period=10, roc_period=10))]
pub fn py_chaikin<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    ema_period: usize,
    roc_period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    check_same_len(&[h.len(), l.len()])?;
    let out = ChaikinVolatility::compute_slice(h, l, ema_period, roc_period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, length=25))]
pub fn py_massindex<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    length: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    check_same_len(&[h.len(), l.len()])?;
    let out = MassIndex::compute_slice(h, l, length)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, median_length=20, atr_length=14, atr_mult=2.0))]
pub fn py_median_bands<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    median_length: usize,
    atr_length: usize,
    atr_mult: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let (m, u, lo, e) = median_bands_slice(h, l, c, median_length, atr_length, atr_mult);
    Ok((m.into_pyarray_bound(py), u.into_pyarray_bound(py), lo.into_pyarray_bound(py), e.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, period=14))]
pub fn py_rwi<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    period: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let (rh, rl) = random_walk_index_slice(h, l, c, period);
    Ok((rh.into_pyarray_bound(py), rl.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=20, std_dev=2.0))]
pub fn py_bbpercent<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    std_dev: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = bbands_percent_b_slice(slice, period, std_dev);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=20, std_dev=2.0))]
pub fn py_bbwidth<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    std_dev: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = bbands_bandwidth_slice(slice, period, std_dev);
    Ok(out.into_pyarray_bound(py))
}

// ----------------- Volume Indicators -----------------

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, volume, fast_period=3, slow_period=10))]
pub fn py_cho<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    fast_period: usize,
    slow_period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    let v = &*as_f64(&volume);
    check_same_len(&[h.len(), l.len(), c.len(), v.len()])?;
    let out = ChaikinOscillator::compute_slice(h, l, c, v, fast_period, slow_period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, close, volume, trig_len=13, fast_x=34, slow_x=55))]
pub fn py_kvo<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    trig_len: usize,
    fast_x: usize,
    slow_x: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    let v = &*as_f64(&volume);
    check_same_len(&[h.len(), l.len(), c.len(), v.len()])?;
    let (k, t) = kvo_slice(h, l, c, v, trig_len, fast_x, slow_x);
    Ok((k.into_pyarray_bound(py), t.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn py_nvi<'py>(
    py: Python<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let c = &*as_f64(&close);
    let v = &*as_f64(&volume);
    check_same_len(&[c.len(), v.len()])?;
    let out = nvi_slice(c, v);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (close, volume, ema_length=255))]
pub fn py_nvi_with_ema<'py>(
    py: Python<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    ema_length: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let c = &*as_f64(&close);
    let v = &*as_f64(&volume);
    check_same_len(&[c.len(), v.len()])?;
    let (n, e) = nvi_with_ema_slice(c, v, ema_length);
    Ok((n.into_pyarray_bound(py), e.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (close, volume, initial_value=100.0))]
pub fn py_pvi<'py>(
    py: Python<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    initial_value: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let c = &*as_f64(&close);
    let v = &*as_f64(&volume);
    check_same_len(&[c.len(), v.len()])?;
    let out = pvi_slice(c, v, initial_value);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (close, volume, initial_value=100.0, signal_length=255))]
pub fn py_pvi_with_signal<'py>(
    py: Python<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    initial_value: f64,
    signal_length: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let c = &*as_f64(&close);
    let v = &*as_f64(&volume);
    check_same_len(&[c.len(), v.len()])?;
    let (p, s) = pvi_with_signal_slice(c, v, initial_value, signal_length);
    Ok((p.into_pyarray_bound(py), s.into_pyarray_bound(py)))
}

#[cfg(feature = "python")]
#[pyfunction]
/// Relative volume: volume / mean volume over `period` bars.
///
/// Args:
///     volume (array-like): Volumes.
///     period (int): Bars in the average (>= 1). Default 20.
///     include_current (bool): True (default) averages the last `period` volumes including
///         the current one; False averages the `period` volumes before it (NaN until
///         `period` earlier volumes exist, or when that mean is not above 0).
///
/// Raises:
///     ValueError: If period is 0.
#[pyo3(signature = (volume, period=20, include_current=true))]
pub fn py_rvol<'py>(
    py: Python<'py>,
    volume: ArrayIn<'py>,
    period: usize,
    include_current: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let v = &*as_f64(&volume);
    let out = if include_current {
        RelativeVolume::compute_slice(v, period)?
    } else {
        RelativeVolume::compute_slice_with_include_current(v, period, false)?
    };
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (volume, short_length=5, long_length=10))]
pub fn py_volosc<'py>(
    py: Python<'py>,
    volume: ArrayIn<'py>,
    short_length: usize,
    long_length: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let v = &*as_f64(&volume);
    let out = VolumeOscillator::compute_slice(v, short_length, long_length)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (volume, period=25))]
pub fn py_vroc<'py>(
    py: Python<'py>,
    volume: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let v = &*as_f64(&volume);
    let out = VolumeRateOfChange::compute_slice(v, period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (close, volume, ma_type="SMA", ma_length=20))]
pub fn py_obv_smoothed<'py>(
    py: Python<'py>,
    close: ArrayIn<'py>,
    volume: ArrayIn<'py>,
    ma_type: &str,
    ma_length: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let c = &*as_f64(&close);
    let v = &*as_f64(&volume);
    check_same_len(&[c.len(), v.len()])?;
    let out = obv_smoothed_slice(c, v, ma_type, ma_length);
    Ok(out.into_pyarray_bound(py))
}

// ----------------- Statistics & Regression -----------------

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_linreg_angle<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = LinearRegression::compute_angle_slice(slice, period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_linreg_intercept<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = LinearRegression::compute_intercept_slice(slice, period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_linreg_slope<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = LinearRegression::compute_slope_slice(slice, period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_tsf<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = LinearRegression::compute_tsf_slice(slice, period)?;
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=20))]
pub fn py_variance<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = rolling_variance_slice(slice, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=20))]
pub fn py_stdev<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = rolling_stdev_slice(slice, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=3))]
pub fn py_median<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = rolling_median_slice(slice, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=20, bins=10))]
pub fn py_mode<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
    bins: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = rolling_mode_slice(slice, period, bins);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (asset, market, period=252))]
pub fn py_beta<'py>(
    py: Python<'py>,
    asset: ArrayIn<'py>,
    market: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let a = &*as_f64(&asset);
    let m = &*as_f64(&market);
    check_same_len(&[a.len(), m.len()])?;
    let out = rolling_beta_slice(a, m, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data1, data2, period=20))]
pub fn py_correlation<'py>(
    py: Python<'py>,
    data1: ArrayIn<'py>,
    data2: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let d1 = &*as_f64(&data1);
    let d2 = &*as_f64(&data2);
    check_same_len(&[d1.len(), d2.len()])?;
    let out = rolling_correlation_slice(d1, d2, period);
    Ok(out.into_pyarray_bound(py))
}

// ----------------- Price transforms & helpers -----------------

#[cfg(feature = "python")]
#[pyfunction]
pub fn py_true_range<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let out = true_range_slice(h, l, c);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn py_avgprice<'py>(
    py: Python<'py>,
    open_prices: ArrayIn<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let o = &*as_f64(&open_prices);
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[o.len(), h.len(), l.len(), c.len()])?;
    let out = avgprice_slice(o, h, l, c);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn py_medprice<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    check_same_len(&[h.len(), l.len()])?;
    let out = medprice_slice(h, l);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn py_typprice<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let out = typprice_slice(h, l, c);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
pub fn py_wclprice<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    close: ArrayIn<'py>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    let c = &*as_f64(&close);
    check_same_len(&[h.len(), l.len(), c.len()])?;
    let out = wclprice_slice(h, l, c);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=14))]
pub fn py_midpoint<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = midpoint_slice(slice, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (high, low, period=14))]
pub fn py_midprice<'py>(
    py: Python<'py>,
    high: ArrayIn<'py>,
    low: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let h = &*as_f64(&high);
    let l = &*as_f64(&low);
    check_same_len(&[h.len(), l.len()])?;
    let out = midprice_slice(h, l, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=10))]
pub fn py_mom<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = mom_slice(slice, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=10))]
pub fn py_rocp<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = rocp_slice(slice, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=10))]
pub fn py_rocr<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = rocr_slice(slice, period);
    Ok(out.into_pyarray_bound(py))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (data, period=10))]
pub fn py_rocr100<'py>(
    py: Python<'py>,
    data: ArrayIn<'py>,
    period: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let slice = &*as_f64(&data);
    let out = rocr100_slice(slice, period);
    Ok(out.into_pyarray_bound(py))
}

/// Helper function to register all functions in this module
#[cfg(feature = "python")]
pub fn register_batch_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_alligator, m)?)?;
    m.add_function(wrap_pyfunction!(py_gator_oscillator, m)?)?;
    m.add_function(wrap_pyfunction!(py_chandelier_exit, m)?)?;
    m.add_function(wrap_pyfunction!(py_ckstop, m)?)?;
    m.add_function(wrap_pyfunction!(py_frama, m)?)?;
    m.add_function(wrap_pyfunction!(py_vidya, m)?)?;
    m.add_function(wrap_pyfunction!(py_aroon, m)?)?;
    m.add_function(wrap_pyfunction!(py_aroon_oscillator, m)?)?;
    m.add_function(wrap_pyfunction!(py_vwma, m)?)?;
    m.add_function(wrap_pyfunction!(py_dmi, m)?)?;
    m.add_function(wrap_pyfunction!(py_dx, m)?)?;
    m.add_function(wrap_pyfunction!(py_adxr, m)?)?;
    m.add_function(wrap_pyfunction!(py_plus_dm, m)?)?;
    m.add_function(wrap_pyfunction!(py_minus_dm, m)?)?;

    m.add_function(wrap_pyfunction!(py_apo, m)?)?;
    m.add_function(wrap_pyfunction!(py_po, m)?)?;
    m.add_function(wrap_pyfunction!(py_ppo, m)?)?;
    m.add_function(wrap_pyfunction!(py_bop, m)?)?;
    m.add_function(wrap_pyfunction!(py_cmo, m)?)?;
    m.add_function(wrap_pyfunction!(py_dpo, m)?)?;
    m.add_function(wrap_pyfunction!(py_elderray, m)?)?;
    m.add_function(wrap_pyfunction!(py_kst, m)?)?;
    m.add_function(wrap_pyfunction!(py_rvi, m)?)?;
    m.add_function(wrap_pyfunction!(py_rvi_volatility, m)?)?;
    m.add_function(wrap_pyfunction!(py_stc, m)?)?;
    m.add_function(wrap_pyfunction!(py_stochf, m)?)?;
    m.add_function(wrap_pyfunction!(py_stochrsi, m)?)?;
    m.add_function(wrap_pyfunction!(py_trix, m)?)?;
    m.add_function(wrap_pyfunction!(py_tsi, m)?)?;
    m.add_function(wrap_pyfunction!(py_ultimate_oscillator, m)?)?;
    m.add_function(wrap_pyfunction!(py_vortex, m)?)?;

    m.add_function(wrap_pyfunction!(py_chaikin, m)?)?;
    m.add_function(wrap_pyfunction!(py_massindex, m)?)?;
    m.add_function(wrap_pyfunction!(py_median_bands, m)?)?;
    m.add_function(wrap_pyfunction!(py_rwi, m)?)?;
    m.add_function(wrap_pyfunction!(py_bbpercent, m)?)?;
    m.add_function(wrap_pyfunction!(py_bbwidth, m)?)?;

    m.add_function(wrap_pyfunction!(py_cho, m)?)?;
    m.add_function(wrap_pyfunction!(py_kvo, m)?)?;
    m.add_function(wrap_pyfunction!(py_nvi, m)?)?;
    m.add_function(wrap_pyfunction!(py_nvi_with_ema, m)?)?;
    m.add_function(wrap_pyfunction!(py_pvi, m)?)?;
    m.add_function(wrap_pyfunction!(py_pvi_with_signal, m)?)?;
    m.add_function(wrap_pyfunction!(py_rvol, m)?)?;
    m.add_function(wrap_pyfunction!(py_volosc, m)?)?;
    m.add_function(wrap_pyfunction!(py_vroc, m)?)?;
    m.add_function(wrap_pyfunction!(py_obv_smoothed, m)?)?;

    m.add_function(wrap_pyfunction!(py_linreg_angle, m)?)?;
    m.add_function(wrap_pyfunction!(py_linreg_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(py_linreg_slope, m)?)?;
    m.add_function(wrap_pyfunction!(py_tsf, m)?)?;
    m.add_function(wrap_pyfunction!(py_variance, m)?)?;
    m.add_function(wrap_pyfunction!(py_stdev, m)?)?;
    m.add_function(wrap_pyfunction!(py_median, m)?)?;
    m.add_function(wrap_pyfunction!(py_mode, m)?)?;
    m.add_function(wrap_pyfunction!(py_beta, m)?)?;
    m.add_function(wrap_pyfunction!(py_correlation, m)?)?;

    m.add_function(wrap_pyfunction!(py_true_range, m)?)?;
    m.add_function(wrap_pyfunction!(py_avgprice, m)?)?;
    m.add_function(wrap_pyfunction!(py_medprice, m)?)?;
    m.add_function(wrap_pyfunction!(py_typprice, m)?)?;
    m.add_function(wrap_pyfunction!(py_wclprice, m)?)?;
    m.add_function(wrap_pyfunction!(py_midpoint, m)?)?;
    m.add_function(wrap_pyfunction!(py_midprice, m)?)?;
    m.add_function(wrap_pyfunction!(py_mom, m)?)?;
    m.add_function(wrap_pyfunction!(py_rocp, m)?)?;
    m.add_function(wrap_pyfunction!(py_rocr, m)?)?;
    m.add_function(wrap_pyfunction!(py_rocr100, m)?)?;

    Ok(())
}
