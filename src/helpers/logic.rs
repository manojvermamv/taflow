/// Returns true if series a crossed above series b at the latest bar
#[inline]
pub fn crossover(curr_a: f64, prev_a: f64, curr_b: f64, prev_b: f64) -> bool {
    prev_a <= prev_b && curr_a > curr_b
}

/// Returns true if series a crossed below series b at the latest bar
#[inline]
pub fn crossunder(curr_a: f64, prev_a: f64, curr_b: f64, prev_b: f64) -> bool {
    prev_a >= prev_b && curr_a < curr_b
}

/// Returns true if series a crossed series b in either direction
#[inline]
pub fn cross(curr_a: f64, prev_a: f64, curr_b: f64, prev_b: f64) -> bool {
    crossover(curr_a, prev_a, curr_b, prev_b) || crossunder(curr_a, prev_a, curr_b, prev_b)
}

/// Vectorized crossover detection
pub fn crossover_slice(a: &[f64], b: &[f64]) -> Vec<bool> {
    let n = a.len().min(b.len());
    let mut out = vec![false; n];
    for i in 1..n {
        out[i] = crossover(a[i], a[i - 1], b[i], b[i - 1]);
    }
    out
}

/// Vectorized crossunder detection
pub fn crossunder_slice(a: &[f64], b: &[f64]) -> Vec<bool> {
    let n = a.len().min(b.len());
    let mut out = vec![false; n];
    for i in 1..n {
        out[i] = crossunder(a[i], a[i - 1], b[i], b[i - 1]);
    }
    out
}

/// Vectorized cross detection (both crossover and crossunder)
pub fn cross_slice(a: &[f64], b: &[f64]) -> Vec<bool> {
    let n = a.len().min(b.len());
    let mut out = vec![false; n];
    for i in 1..n {
        out[i] = cross(a[i], a[i - 1], b[i], b[i - 1]);
    }
    out
}

/// Rising condition: true if data\[i\] > data\[i - length\]
pub fn rising(data: &[f64], length: usize) -> Vec<bool> {
    let n = data.len();
    let mut out = vec![false; n];
    if length == 0 || length >= n {
        return out;
    }
    for i in length..n {
        let prev = data[i - length];
        let curr = data[i];
        if !prev.is_nan() && !curr.is_nan() && curr > prev {
            out[i] = true;
        }
    }
    out
}

/// Falling condition: true if data\[i\] < data\[i - length\]
pub fn falling(data: &[f64], length: usize) -> Vec<bool> {
    let n = data.len();
    let mut out = vec![false; n];
    if length == 0 || length >= n {
        return out;
    }
    for i in length..n {
        let prev = data[i - length];
        let curr = data[i];
        if !prev.is_nan() && !curr.is_nan() && curr < prev {
            out[i] = true;
        }
    }
    out
}

/// Excess removal: keep the first primary signal, drop repeats until re-armed by secondary.
pub fn exrem(primary: &[bool], secondary: &[bool]) -> Vec<bool> {
    let n = primary.len().min(secondary.len());
    let mut out = vec![false; n];
    let mut armed = true;

    for i in 0..n {
        let p = primary[i];
        let s = secondary[i];
        if p && armed {
            out[i] = true;
            armed = false;
        }
        if s {
            armed = true;
        }
    }
    out
}

/// Flip function: boolean latch state that becomes true on primary until next secondary.
pub fn flip(primary: &[bool], secondary: &[bool]) -> Vec<bool> {
    let n = primary.len().min(secondary.len());
    let mut out = vec![false; n];
    let mut state = false;

    for i in 0..n {
        if primary[i] {
            state = true;
        } else if secondary[i] {
            state = false;
        }
        out[i] = state;
    }
    out
}

/// Value when condition was true for the n-th most recent occurrence (n >= 1).
pub fn valuewhen(expr: &[bool], array: &[f64], n: usize) -> Vec<f64> {
    let count = expr.len().min(array.len());
    let mut out = vec![f64::NAN; count];
    if n == 0 || count == 0 {
        return out;
    }

    let mut true_indices = Vec::new();
    for i in 0..count {
        if expr[i] {
            true_indices.push(i);
        }
        if true_indices.len() >= n {
            let idx = true_indices[true_indices.len() - n];
            out[i] = array[idx];
        }
    }
    out
}

/// Rolling highest over N periods
pub fn highest_slice(data: &[f64], period: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(data.len());
    for i in 0..data.len() {
        if i + 1 < period {
            out.push(f64::NAN);
        } else {
            let start = i + 1 - period;
            let max_val = data[start..=i].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            out.push(max_val);
        }
    }
    out
}

/// Rolling lowest over N periods
pub fn lowest_slice(data: &[f64], period: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(data.len());
    for i in 0..data.len() {
        if i + 1 < period {
            out.push(f64::NAN);
        } else {
            let start = i + 1 - period;
            let min_val = data[start..=i].iter().copied().fold(f64::INFINITY, f64::min);
            out.push(min_val);
        }
    }
    out
}

/// Sign of the least-squares slope of `values` (in order, x = 0, 1, 2, ...), with a dead band.
///
/// Returns `1.0` (rising), `-1.0` (falling) or `0.0` (flat). With fewer than 2 values it is
/// 0. With exactly 2 it is the sign of `last - first` (no dead band). Otherwise it is the sign
/// of the slope numerator `sum((x - mean_x) * (y - mean_y))`, taken as 0 when its magnitude is
/// not above `eps` (for example `1e-9`). Non-finite values give NaN.
pub fn slope_sign(values: &[f64], eps: f64) -> f64 {
    let n = values.len();
    if values.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    if n < 2 {
        return 0.0;
    }
    let sign = |d: f64, band: f64| if d > band { 1.0 } else if d < -band { -1.0 } else { 0.0 };
    if n == 2 {
        return sign(values[1] - values[0], 0.0);
    }
    let mean_x = (n - 1) as f64 / 2.0;
    let mean_y = values.iter().fold(0.0, |s, v| s + v) / n as f64;
    let num = values.iter().enumerate().fold(0.0, |s, (i, y)| s + (i as f64 - mean_x) * (y - mean_y));
    sign(num, eps)
}

/// [`slope_sign`] over the last `window` values at each position (fewer at the start, so the
/// first value is 0 and the second uses two values). `window` below 1 gives all zeros.
pub fn slope_sign_slice(data: &[f64], window: usize, eps: f64) -> Vec<f64> {
    (0..data.len())
        .map(|i| {
            let start = (i + 1).saturating_sub(window.max(1));
            slope_sign(&data[start..=i], eps)
        })
        .collect()
}

/// Standard Classical Pivot Points
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PivotPoints {
    pub p: f64,
    pub r1: f64,
    pub r2: f64,
    pub r3: f64,
    pub s1: f64,
    pub s2: f64,
    pub s3: f64,
}

impl PivotPoints {
    pub fn standard(high: f64, low: f64, close: f64) -> Self {
        let p = (high + low + close) / 3.0;
        let r1 = 2.0 * p - low;
        let s1 = 2.0 * p - high;
        let r2 = p + (high - low);
        let s2 = p - (high - low);
        let r3 = high + 2.0 * (p - low);
        let s3 = low - 2.0 * (high - p);
        Self { p, r1, r2, r3, s1, s2, s3 }
    }

    pub fn fibonacci(high: f64, low: f64, close: f64) -> Self {
        let p = (high + low + close) / 3.0;
        let range = high - low;
        let r1 = p + 0.382 * range;
        let s1 = p - 0.382 * range;
        let r2 = p + 0.618 * range;
        let s2 = p - 0.618 * range;
        let r3 = p + 1.000 * range;
        let s3 = p - 1.000 * range;
        Self { p, r1, r2, r3, s1, s2, s3 }
    }
}
