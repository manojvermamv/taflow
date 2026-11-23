//! Cross-checks against an independent reference implementation (the `ta-lib` crate,
//! a dev-dependency only) plus streaming/batch parity, reset and drift checks.

use indicators::{
    Bar, Batch, BarIndicator, FibonacciWeightedMovingAverage, Indicator, ValueIndicator,
    ExponentialMovingAverage, OnBalanceVolume, SimpleMovingAverage, WeightedMovingAverage,
    ZScore, ATR, MACD, RSI,
};
use ta_lib::{Core, MAType};

const N: usize = 800;

/// Deterministic OHLCV random walk (no external RNG crate needed).
fn market() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64) // [0, 1)
    };
    let (mut h, mut l, mut c, mut v) = (vec![], vec![], vec![], vec![]);
    let mut price = 100.0;
    for _ in 0..N {
        price += rnd() - 0.5;
        let hi = price + rnd() * 0.8;
        let lo = price - rnd() * 0.8;
        h.push(hi);
        l.push(lo);
        c.push(lo + (hi - lo) * rnd());
        v.push(1000.0 + (rnd() * 5000.0).floor());
    }
    (h, l, c, v)
}

fn align(n: usize, beg: usize, count: usize, raw: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; n];
    out[beg..beg + count].copy_from_slice(&raw[..count]);
    out
}

fn first_valid(v: &[f64]) -> usize {
    v.iter().position(|x| !x.is_nan()).expect("no valid value")
}

/// Same first valid index, and values within `tol` (relative) from `first + settle` on.
fn assert_close(name: &str, ours: &[f64], reference: &[f64], settle: usize, tol: f64) {
    assert_eq!(ours.len(), reference.len(), "{name}: length");
    let start = first_valid(reference);
    assert_eq!(first_valid(ours), start, "{name}: first valid index");
    for i in (start + settle)..ours.len() {
        let (a, b) = (ours[i], reference[i]);
        assert!(
            (a - b).abs() <= tol * (1.0 + b.abs()),
            "{name}: index {i}: ours {a} vs reference {b}"
        );
    }
}

// Exponential seeds converge geometrically; after this many bars the seed effect is < 1e-10.
const SETTLE: usize = 300;

#[test]
fn reference_single_input() {
    let (_, _, c, _) = market();
    let core = Core::new();
    let mut raw = vec![0.0; N];

    let r = core.sma(0, N - 1, &c, 20, &mut raw).unwrap();
    assert_close("SMA", &Batch::sma(&c, 20).unwrap(), &align(N, r.beg_idx, r.count, &raw), 0, 1e-9);

    let r = core.wma(0, N - 1, &c, 20, &mut raw).unwrap();
    let ours = WeightedMovingAverage::compute_slice(&c, 20).unwrap();
    assert_close("WMA", &ours, &align(N, r.beg_idx, r.count, &raw), 0, 1e-9);

    let r = core.ema(0, N - 1, &c, 20, &mut raw).unwrap();
    assert_close("EMA", &Batch::ema(&c, 20).unwrap(), &align(N, r.beg_idx, r.count, &raw), 0, 1e-9);

    let r = core.rsi(0, N - 1, &c, 14, &mut raw).unwrap();
    assert_close("RSI", &Batch::rsi(&c, 14).unwrap(), &align(N, r.beg_idx, r.count, &raw), 0, 1e-9);

    let (mut m, mut s, mut hst) = (vec![0.0; N], vec![0.0; N], vec![0.0; N]);
    let r = core.macd(0, N - 1, &c, 12, 26, 9, &mut m, &mut s, &mut hst).unwrap();
    let (om, os, oh) = Batch::macd(&c, 12, 26, 9).unwrap();
    assert_close("MACD", &om, &align(N, r.beg_idx, r.count, &m), SETTLE, 1e-8);
    assert_close("MACD signal", &os, &align(N, r.beg_idx, r.count, &s), SETTLE, 1e-8);
    assert_close("MACD hist", &oh, &align(N, r.beg_idx, r.count, &hst), SETTLE, 1e-8);

    let (mut up, mut mid, mut lo) = (vec![0.0; N], vec![0.0; N], vec![0.0; N]);
    let r = core
        .bbands(0, N - 1, &c, 20, 2.0, 1.5, MAType::SMA, &mut up, &mut mid, &mut lo)
        .unwrap();
    let (om, ou, ol) = Batch::bbands(&c, 20, 2.0, 1.5).unwrap();
    assert_close("BB middle", &om, &align(N, r.beg_idx, r.count, &mid), 0, 1e-9);
    assert_close("BB upper", &ou, &align(N, r.beg_idx, r.count, &up), 0, 1e-9);
    assert_close("BB lower", &ol, &align(N, r.beg_idx, r.count, &lo), 0, 1e-9);
}

#[test]
fn reference_bar_input() {
    let (h, l, c, v) = market();
    let core = Core::new();
    let mut raw = vec![0.0; N];

    let r = core.atr(0, N - 1, &h, &l, &c, 14, &mut raw).unwrap();
    assert_close("ATR", &Batch::atr(&h, &l, &c, 14).unwrap(), &align(N, r.beg_idx, r.count, &raw), 0, 1e-9);

    let r = core.adx(0, N - 1, &h, &l, &c, 14, &mut raw).unwrap();
    assert_close("ADX", &Batch::adx(&h, &l, &c, 14).unwrap(), &align(N, r.beg_idx, r.count, &raw), SETTLE, 1e-6);

    let r = core.cci(0, N - 1, &h, &l, &c, 20, &mut raw).unwrap();
    assert_close("CCI", &Batch::cci(&h, &l, &c, 20).unwrap(), &align(N, r.beg_idx, r.count, &raw), 0, 1e-9);

    let r = core.willr(0, N - 1, &h, &l, &c, 14, &mut raw).unwrap();
    assert_close("WILLR", &Batch::willr(&h, &l, &c, 14).unwrap(), &align(N, r.beg_idx, r.count, &raw), 0, 1e-9);

    let r = core.obv(0, N - 1, &c, &v, &mut raw).unwrap();
    assert_close("OBV", &Batch::obv(&c, &v).unwrap(), &align(N, r.beg_idx, r.count, &raw), 0, 1e-12);
}

#[test]
fn streaming_matches_batch() {
    let (h, l, c, v) = market();

    let mut ema = ExponentialMovingAverage::new(20);
    let mut rsi = RSI::new(14);
    let mut macd = MACD::new(12, 26, 9);
    let mut atr = ATR::new(14);
    let mut obv = OnBalanceVolume::new();
    let (b_ema, b_rsi) = (Batch::ema(&c, 20).unwrap(), Batch::rsi(&c, 14).unwrap());
    let (b_macd, _, _) = Batch::macd(&c, 12, 26, 9).unwrap();
    let (b_atr, b_obv) = (Batch::atr(&h, &l, &c, 14).unwrap(), Batch::obv(&c, &v).unwrap());

    for i in 0..N {
        ema.update_raw(c[i]);
        rsi.update_raw(c[i]);
        macd.update_raw(c[i]);
        atr.update_bar(&Bar::new(c[i], h[i], l[i], c[i], 0.0));
        obv.update_bar(&Bar::new(c[i], c[i], c[i], c[i], v[i]));
        if ema.initialized() {
            assert_eq!(ema.value(), b_ema[i]);
        }
        if rsi.initialized() {
            assert_eq!(rsi.value(), b_rsi[i]);
        }
        if macd.initialized() {
            assert_eq!(macd.macd(), b_macd[i]);
        }
        if atr.initialized() {
            assert_eq!(atr.atr(), b_atr[i]);
        }
        assert_eq!(obv.obv(), b_obv[i]);
    }
}

#[test]
fn reset_reproduces_output() {
    let (_, _, c, _) = market();
    let mut sma = SimpleMovingAverage::new(10);
    let mut wma = WeightedMovingAverage::new(10);
    let run = |sma: &mut SimpleMovingAverage, wma: &mut WeightedMovingAverage| -> Vec<(f64, f64)> {
        c.iter().map(|&x| (sma.update_raw(x), wma.update_raw(x))).collect()
    };
    let first = run(&mut sma, &mut wma);
    sma.reset();
    wma.reset();
    assert!(!sma.has_inputs() && !wma.has_inputs());
    assert_eq!(first, run(&mut sma, &mut wma));
}

#[test]
fn wma_running_sums_do_not_drift() {
    // 100k updates at a large price level: O(1) running sums must match a direct recompute.
    let period = 30;
    let mut wma = WeightedMovingAverage::new(period);
    let mut window = std::collections::VecDeque::new();
    let mut x = 1.0e9;
    for i in 0..100_000u64 {
        x += ((i * 7919) % 13) as f64 * 0.01 - 0.06;
        wma.update_raw(x);
        window.push_back(x);
        if window.len() > period {
            window.pop_front();
        }
    }
    let wsum: f64 = (1..=period).map(|w| w as f64).sum();
    let direct: f64 = window.iter().enumerate().map(|(i, v)| (i + 1) as f64 * v).sum::<f64>() / wsum;
    assert!((wma.value() - direct).abs() < 1e-6, "{} vs {}", wma.value(), direct);
}

#[test]
fn zscore_is_precise_at_large_levels() {
    // Small variance on a large level is where naive sum/sum-of-squares breaks down.
    let period = 50;
    let mut z = ZScore::new(period);
    let data: Vec<f64> = (0..20_000).map(|i| 1.0e5 + ((i * 37) % 11) as f64 * 0.001).collect();
    for &x in &data {
        z.update_raw(x);
    }
    let w = &data[data.len() - period..];
    let mean = w.iter().sum::<f64>() / period as f64;
    let std = (w.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / period as f64).sqrt();
    let expected = (data[data.len() - 1] - mean) / std;
    assert!((z.value() - expected).abs() < 1e-6, "{} vs {}", z.value(), expected);
}

#[test]
fn fwma_weights_newest_bar_most() {
    // Fibonacci weights newest-first: [3, 2, 1, 1] / 7.
    let mut fwma = FibonacciWeightedMovingAverage::new(4).unwrap();
    for x in [0.0, 0.0, 0.0, 1.0] {
        fwma.update_raw(x);
    }
    assert!((fwma.value() - 3.0 / 7.0).abs() < 1e-12);
}

#[test]
fn rsi_flat_series_is_neutral() {
    let out = Batch::rsi(&[5.0; 40], 14).unwrap();
    assert_eq!(out[39], 50.0);
}

#[test]
fn batch_rejects_mismatched_lengths() {
    assert!(Batch::atr(&[1.0, 2.0], &[1.0], &[1.0, 2.0], 14).is_err());
    assert!(Batch::obv(&[1.0, 2.0], &[1.0]).is_err());
    assert!(Batch::sma(&[1.0, 2.0], 0).is_err());
}
