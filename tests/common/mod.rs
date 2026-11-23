//! Shared helpers for the tests of the indicators ported from mihakralj/pinescript.
//! Use with `mod common;` at the top of a test file.
#![allow(dead_code)]

use taflow::Bar;

/// Number of bars in the test market.
pub const N: usize = 800;
/// Timestamp of bar 0 (seconds, UTC); bar `i` is `T0 + i * 86_400`.
pub const T0: u64 = 1_700_000_000;

/// Deterministic random-walk OHLCV market. The JS reference runner builds the identical
/// series, so reference values taken from the JS apply to it.
pub struct Market {
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub volume: Vec<f64>,
    pub time: Vec<u64>,
}

pub fn market() -> Market {
    let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut m = Market { open: vec![], high: vec![], low: vec![], close: vec![], volume: vec![], time: vec![] };
    let mut price = 100.0;
    for i in 0..N {
        let open = price;
        price += rnd() - 0.5;
        let hi = open.max(price) + rnd() * 0.6;
        let lo = open.min(price) - rnd() * 0.6;
        m.open.push(open);
        m.high.push(hi);
        m.low.push(lo);
        m.close.push(price);
        let v = if i % 7 == 3 { *m.volume.last().unwrap() } else { 1000.0 + (rnd() * 4000.0).floor() };
        m.volume.push(v);
        m.time.push(T0 + i as u64 * 86_400);
    }
    m
}

impl Market {
    /// Bar `i`, with its timestamp in seconds.
    pub fn bar(&self, i: usize) -> Bar {
        Bar::with_ts(self.open[i], self.high[i], self.low[i], self.close[i], self.volume[i], self.time[i])
    }

    pub fn bars(&self) -> Vec<Bar> {
        (0..N).map(|i| self.bar(i)).collect()
    }
}

/// Same NaN positions, and values within `tol` (relative; 0.0 = bit-exact).
/// Requires more than half of the values to be compared.
pub fn check(name: &str, stream: &[f64], batch: &[f64], tol: f64) {
    assert_eq!(stream.len(), batch.len(), "{name}: length");
    let mut compared = 0;
    for (i, (&a, &b)) in stream.iter().zip(batch).enumerate() {
        assert_eq!(a.is_nan(), b.is_nan(), "{name} [{i}]: stream {a} vs batch {b} (warm-up differs)");
        if !a.is_nan() {
            assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{name} [{i}]: stream {a} vs batch {b}");
            compared += 1;
        }
    }
    assert!(compared > stream.len() / 2, "{name}: only {compared} values compared");
}

/// Reference values taken from the original JS on this market: `(index, value)`.
/// `f64::NAN` as a value means the reference has no value there.
pub fn reference(name: &str, series: &[f64], expected: &[(usize, f64)], tol: f64) {
    for &(i, e) in expected {
        let a = series[i];
        if e.is_nan() {
            assert!(a.is_nan(), "{name} [{i}]: expected NaN, got {a}");
        } else {
            assert!((a - e).abs() <= tol * (1.0 + e.abs()), "{name} [{i}]: got {a}, reference {e}");
        }
    }
}

/// Runs a streaming indicator over the market; `step` returns its outputs for bar `i`.
pub fn run<T>(mut ind: T, mut step: impl FnMut(&mut T, usize) -> Vec<f64>) -> Vec<Vec<f64>> {
    let mut cols: Vec<Vec<f64>> = Vec::new();
    for i in 0..N {
        let vals = step(&mut ind, i);
        if cols.is_empty() {
            cols = vec![Vec::with_capacity(N); vals.len()];
        }
        for (c, v) in cols.iter_mut().zip(vals) {
            c.push(v);
        }
    }
    cols
}
