use crate::core::types::Bar;

/// Computes Median Price: (High + Low) / 2
#[inline]
pub fn median_price(high: f64, low: f64) -> f64 {
    (high + low) * 0.5
}

/// Computes Typical Price: (High + Low + Close) / 3
#[inline]
pub fn typical_price(high: f64, low: f64, close: f64) -> f64 {
    (high + low + close) / 3.0
}

/// Computes Weighted Close Price: (High + Low + 2 * Close) / 4
#[inline]
pub fn weighted_close_price(high: f64, low: f64, close: f64) -> f64 {
    (high + low + 2.0 * close) * 0.25
}

/// Computes Average Price: (Open + High + Low + Close) / 4
#[inline]
pub fn average_price(open: f64, high: f64, low: f64, close: f64) -> f64 {
    (open + high + low + close) * 0.25
}

/// Vectorized price transforms from Bar slices
pub fn extract_hl2(bars: &[Bar]) -> Vec<f64> {
    bars.iter().map(|b| b.hl2()).collect()
}

pub fn extract_hlc3(bars: &[Bar]) -> Vec<f64> {
    bars.iter().map(|b| b.hlc3()).collect()
}

pub fn extract_ohlc4(bars: &[Bar]) -> Vec<f64> {
    bars.iter().map(|b| b.ohlc4()).collect()
}

/// Midpoint over period: (max + min) / 2
pub fn midpoint_slice(data: &[f64], period: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(data.len());
    for i in 0..data.len() {
        if i + 1 < period {
            out.push(f64::NAN);
        } else {
            let start = i + 1 - period;
            let window = &data[start..=i];
            let max_val = window.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let min_val = window.iter().copied().fold(f64::INFINITY, f64::min);
            out.push((max_val + min_val) * 0.5);
        }
    }
    out
}

/// Midpoint Price over period: (highest(high) + lowest(low)) / 2
pub fn midprice_slice(high: &[f64], low: &[f64], period: usize) -> Vec<f64> {
    let n = high.len().min(low.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if i + 1 < period {
            out.push(f64::NAN);
        } else {
            let start = i + 1 - period;
            let max_h = high[start..=i].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let min_l = low[start..=i].iter().copied().fold(f64::INFINITY, f64::min);
            out.push((max_h + min_l) * 0.5);
        }
    }
    out
}

/// Momentum: data\[i\] - data\[i - period\]
pub fn mom_slice(data: &[f64], period: usize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if period >= n {
        return out;
    }
    for i in period..n {
        out[i] = data[i] - data[i - period];
    }
    out
}

/// Rate of change percentage (ROCP): (data\[i\] - data\[i - period\]) / data\[i - period\]
pub fn rocp_slice(data: &[f64], period: usize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if period >= n {
        return out;
    }
    for i in period..n {
        let prev = data[i - period];
        out[i] = if prev.abs() > 1e-12 {
            (data[i] - prev) / prev
        } else {
            0.0
        };
    }
    out
}

/// Rate of change ratio (ROCR): data\[i\] / data\[i - period\]
pub fn rocr_slice(data: &[f64], period: usize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if period >= n {
        return out;
    }
    for i in period..n {
        let prev = data[i - period];
        out[i] = if prev.abs() > 1e-12 {
            data[i] / prev
        } else {
            1.0
        };
    }
    out
}

/// Rate of change ratio 100-scaled (ROCR100): (data\[i\] / data\[i - period\]) * 100
pub fn rocr100_slice(data: &[f64], period: usize) -> Vec<f64> {
    let n = data.len();
    let mut out = vec![f64::NAN; n];
    if period >= n {
        return out;
    }
    for i in period..n {
        let prev = data[i - period];
        out[i] = if prev.abs() > 1e-12 {
            (data[i] / prev) * 100.0
        } else {
            100.0
        };
    }
    out
}

/// Computes True Range slice
pub fn true_range_slice(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    let n = high.len().min(low.len()).min(close.len());
    let mut out = vec![0.0; n];
    if n == 0 {
        return out;
    }
    out[0] = high[0] - low[0];
    for i in 1..n {
        let hl = high[i] - low[i];
        let hc = (high[i] - close[i - 1]).abs();
        let lc = (low[i] - close[i - 1]).abs();
        out[i] = hl.max(hc).max(lc);
    }
    out
}

/// Vectorized average price: (open + high + low + close) / 4
pub fn avgprice_slice(open: &[f64], high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    let n = open.len().min(high.len()).min(low.len()).min(close.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push((open[i] + high[i] + low[i] + close[i]) * 0.25);
    }
    out
}

/// Vectorized median price: (high + low) / 2
pub fn medprice_slice(high: &[f64], low: &[f64]) -> Vec<f64> {
    let n = high.len().min(low.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push((high[i] + low[i]) * 0.5);
    }
    out
}

/// Vectorized typical price: (high + low + close) / 3
pub fn typprice_slice(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    let n = high.len().min(low.len()).min(close.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push((high[i] + low[i] + close[i]) / 3.0);
    }
    out
}

/// Vectorized weighted close price: (high + low + 2 * close) / 4
pub fn wclprice_slice(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    let n = high.len().min(low.len()).min(close.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push((high[i] + low[i] + 2.0 * close[i]) * 0.25);
    }
    out
}
