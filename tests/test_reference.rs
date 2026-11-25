//! Parity with reference implementations, using the fixtures in `tests/fixtures/reference/`
//! (made by `tools/reference_fixtures.py` from the reference SDK and a trading system's own
//! Python functions; see that script). Most checks are bit-exact (`to_bits`), because the
//! options exist to reproduce those numbers exactly.
//!
//! Each test also pins what the *default* constructors do differently, so the audit
//! findings behind the options stay proven.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use taflow::helpers::slope_sign_slice;
use taflow::reversals::extra::SwingHighLow;
use taflow::*;

fn fixture(name: &str) -> HashMap<String, Vec<f64>> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reference").join(format!("{name}.txt"));
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let mut parts = l.split_whitespace();
            let key = parts.next().unwrap().to_string();
            let vals = parts.map(|v| v.parse::<f64>().unwrap_or_else(|_| panic!("{name}/{key}: bad number {v}"))).collect();
            (key, vals)
        })
        .collect()
}

fn market() -> (Vec<Bar>, HashMap<String, Vec<f64>>) {
    let m = fixture("market");
    let bars = (0..m["close"].len())
        .map(|i| Bar::new(m["open"][i], m["high"][i], m["low"][i], m["close"][i], m["volume"][i]))
        .collect();
    (bars, m)
}

/// Bit-identical, NaN positions included.
fn exact(name: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "{name} [{i}]: got {g:?}, reference {w:?}");
    }
}

/// Largest relative difference over positions where both have a value; NaN positions must agree.
fn max_rel_diff(name: &str, got: &[f64], want: &[f64]) -> (f64, usize) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let (mut worst, mut equal) = (0.0f64, 0);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.is_nan(), w.is_nan(), "{name} [{i}]: got {g}, reference {w}");
        if !g.is_nan() {
            worst = worst.max((g - w).abs() / (1.0 + w.abs()));
            equal += usize::from(g.to_bits() == w.to_bits());
        }
    }
    (worst, equal)
}

#[test]
fn ema_first_value_seed_matches_reference() {
    let (_, m) = market();
    let e = fixture("ema");
    let c = &m["close"];
    for p in [9, 21] {
        let got = EMA::compute_slice_with_seed(c, p, EmaSeed::FirstValue).unwrap();
        exact(&format!("EMA({p}) first value vs SDK"), &got, &e[&format!("ema_first_{p}")]);
        exact(&format!("EMA({p}) first value vs provider _ema"), &got, &e[&format!("provider_ema_{p}")]);
        // The default (SMA seed) has no value before bar p - 1 and differs from the reference.
        let default = EMA::compute_slice(c, p).unwrap();
        assert!(default[p - 2].is_nan() && default[p - 1] != e[&format!("ema_first_{p}")][p - 1]);
    }
    // EWA(alpha 0.4) over the last up to 5 values = an EMA from alpha 0.4 run over that window.
    let ewa = &e["ewa_0.4_last5"];
    for i in 0..c.len() {
        let w = &c[i.saturating_sub(4)..=i];
        let got = *EMA::compute_slice_alpha(w, 0.4).unwrap().last().unwrap();
        assert_eq!(got.to_bits(), ewa[i].to_bits(), "EWA 0.4 [{i}]: got {got}, reference {}", ewa[i]);
    }
    // The SMA-seeded EMA over the last 64 closes: same maths, the update form differs.
    for p in [9, 21] {
        let want = &e[&format!("cross_ema_{p}_last64")];
        let got: Vec<f64> = (0..c.len())
            .map(|i| *EMA::compute_slice(&c[i.saturating_sub(63)..=i], p).unwrap().last().unwrap())
            .collect();
        let (worst, equal) = max_rel_diff(&format!("SMA-seeded EMA({p}) last 64"), &got, want);
        eprintln!("SMA-seeded EMA({p}) over the last 64 closes: max relative difference {worst:e}, {equal} bit-equal");
        assert!(worst < 1e-14, "SMA-seeded EMA({p}): {worst:e}");
    }
}

#[test]
fn rsi_options_match_reference() {
    let (_, m) = market();
    let r = fixture("rsi");
    let opts = RsiOptions { flat_value: 100.0, divided_smoothing: true };
    exact("RSI(14) reference options", &RSI::compute_slice_with_options(&m["close"], 14, opts).unwrap(), &r["rsi_14"]);
    exact("RSI(14) flat, reference options", &RSI::compute_slice_with_options(&r["flat_input"], 14, opts).unwrap(), &r["rsi_flat_14"]);
    // Default: same warm-up and maths, flat series reads 50, last bits may differ.
    let (worst, equal) = max_rel_diff("RSI(14) default", &RSI::compute_slice(&m["close"], 14).unwrap(), &r["rsi_14"]);
    eprintln!("RSI(14) default vs reference: max relative difference {worst:e}, {equal} bit-equal");
    assert!(worst < 1e-13);
    assert_eq!(RSI::compute_slice(&r["flat_input"], 14).unwrap()[20], 50.0);
    assert!(RSI::with_options(14, RsiOptions { flat_value: 101.0, divided_smoothing: false }).is_err());
}

#[test]
fn atr_options_match_reference() {
    let (bars, _) = market();
    let a = fixture("atr");
    let opts = AtrOptions { first_bar_range: true, divided_smoothing: true };
    let got = ATR::compute_bars_with_options(&bars, 14, opts).unwrap();
    exact("ATR(14) first bar range vs trail", &got, &a["trail_atr_14"]);
    exact("ATR(14) first bar range vs SDK", &got, &a["sdk_atr_14"]);
    let tr: Vec<f64> = bars.iter().enumerate().map(|(i, b)| b.tr(i.checked_sub(1).map(|k| bars[k].close))).collect();
    exact("true range", &tr, &a["true_range"]);
    // Default: the first bar's range is left out, so the first ATR comes one bar later.
    let default = ATR::compute_bars(&bars, 14).unwrap();
    assert!(default[13].is_nan() && got[13].is_finite() && default[14].is_finite());
}

#[test]
fn er_options_match_trail() {
    let (_, m) = market();
    let want = &fixture("er")["er_trail"];
    let opts = ErOptions { undefined_value: 1.0, partial_window: true };
    exact("ER(14) trail options", &ER::compute_slice_with_options(&m["close"], 14, opts).unwrap(), want);
    // Default: 0 during warm-up and on a flat window.
    let default = ER::compute_slice(&m["close"], 14).unwrap();
    assert_eq!(default[0], 0.0);
    assert_eq!(want[0], 1.0);
    assert!(ER::with_options(14, ErOptions { undefined_value: f64::NAN, partial_window: true }).is_err());
}

#[test]
fn rvol_without_current_bar_matches_reference() {
    let (_, m) = market();
    let want = &fixture("rvol")["rvol_prev_14"];
    exact("RVOL(14) without the current bar", &RVOL::compute_slice_with_include_current(&m["volume"], 14, false).unwrap(), want);
    // Default: the current bar is in the average.
    let default = RVOL::compute_slice(&m["volume"], 14).unwrap();
    assert!((default[20] - want[20]).abs() > 1e-9);
}

#[test]
fn session_vwap_matches_reference() {
    let (bars, _) = market();
    let v = fixture("vwap");
    let got = VWAP::compute_bars(&bars);
    let (worst, equal) = max_rel_diff("VWAP hlc3", &got, &v["vwap_hlc3"]);
    eprintln!("VWAP vs reference: max relative difference {worst:e}, {equal} of {} bit-equal", got.len());
    assert!(worst < 1e-14);
    let unit: Vec<Bar> = bars.iter().map(|b| Bar::new(b.open, b.high, b.low, b.close, 1.0)).collect();
    let (worst, _) = max_rel_diff("VWAP unit volume", &VWAP::compute_bars(&unit), &v["vwap_hlc3_unit_volume"]);
    assert!(worst < 1e-14);
}

#[test]
fn robust_zscore_matches_reference() {
    let z = fixture("robustz");
    let x = &z["oi_input"];
    for (key, maxlen, min) in [("z_30_default", 30, None), ("z_30_3", 30, Some(3)), ("z_8_default", 8, None)] {
        let got = RobustZScore::compute_slice(x, maxlen, min, QuartileMethod::Index).unwrap();
        exact(key, &got, &z[key]);
    }
    assert_eq!(RobustZScore::default_min_samples(30), 10);
    assert!(RobustZScore::new_checked(30, Some(31), QuartileMethod::Index).is_err());
    // Interpolated quartiles: same warm-up, different numbers.
    let interp = RobustZScore::compute_slice(x, 30, None, QuartileMethod::Interpolate).unwrap();
    assert!(interp[9].is_nan() && interp[10].is_finite());
}

#[test]
fn slope_sign_matches_reference() {
    let (_, m) = market();
    exact("slope sign, last 5", &slope_sign_slice(&m["close"], 5, 1e-9), &fixture("slope")["slope_last5"]);
}

#[test]
fn expanding_range_matches_breakout() {
    let (_, m) = market();
    let r = fixture("range");
    let (hi, lo) = ExpandingRange::compute_slice(&m["close"], false);
    let mut compared = 0;
    for i in 0..hi.len() {
        if r["breakout_high"][i].is_finite() {
            assert_eq!(hi[i].to_bits(), r["breakout_high"][i].to_bits(), "range high [{i}]");
            assert_eq!(lo[i].to_bits(), r["breakout_low"][i].to_bits(), "range low [{i}]");
            compared += 1;
        }
    }
    assert!(compared > 10, "only {compared} breakouts compared");
}

#[test]
fn strict_swings_match_reference() {
    let (bars, _) = market();
    let s = fixture("swings");
    for k in [1, 2, 3] {
        let (hi, lo) = SwingHighLow::swing_points(&bars, k, true).unwrap();
        exact(&format!("strict swing highs k={k}"), &hi, &s[&format!("swing_high_k{k}")]);
        exact(&format!("strict swing lows k={k}"), &lo, &s[&format!("swing_low_k{k}")]);
    }
    // Non-strict (the default) also accepts equal neighbours, so it finds at least as many.
    let (hi, _) = SwingHighLow::swing_points(&bars, 1, false).unwrap();
    assert!(hi.iter().sum::<f64>() >= s["swing_high_k1"].iter().sum::<f64>());
}
