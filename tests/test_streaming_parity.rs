//! Each streaming indicator that used to be batch-only must reproduce its `*_slice`
//! function bar for bar (same warm-up, same values).

use indicators::oscillators::{
    rvi_volatility_slice, stc_slice, stochf_slice, stochrsi_slice, trix_slice, tsi_slice,
    ultimate_oscillator_slice, vortex_slice,
};
use indicators::statistics::{rolling_median_slice, rolling_mode_slice, rolling_stdev_slice, rolling_variance_slice};
use indicators::trend::{adxr_slice, dx_slice, minus_dm_slice, plus_dm_slice};
use indicators::volatility::range::{median_bands_slice, random_walk_index_slice};
use indicators::volume::flow::{kvo_slice, nvi_with_ema_slice, obv_smoothed_slice, pvi_with_signal_slice};
use indicators::*;

const N: usize = 800;

struct Market {
    open: Vec<f64>,
    high: Vec<f64>,
    low: Vec<f64>,
    close: Vec<f64>,
    volume: Vec<f64>,
}

fn market() -> Market {
    let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut m = Market { open: vec![], high: vec![], low: vec![], close: vec![], volume: vec![] };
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
        // Repeat volume now and then so "unchanged volume" branches are exercised.
        let v = if i % 7 == 3 { *m.volume.last().unwrap() } else { 1000.0 + (rnd() * 4000.0).floor() };
        m.volume.push(v);
    }
    m
}

impl Market {
    fn bar(&self, i: usize) -> Bar {
        Bar::new(self.open[i], self.high[i], self.low[i], self.close[i], self.volume[i])
    }
}

/// Same NaN positions and values within `tol` (relative). `tol = 0.0` means bit-exact.
fn check(name: &str, stream: &[f64], batch: &[f64], tol: f64) {
    assert_eq!(stream.len(), batch.len(), "{name}: length");
    let mut compared = 0;
    for (i, (&a, &b)) in stream.iter().zip(batch).enumerate() {
        assert_eq!(a.is_nan(), b.is_nan(), "{name} [{i}]: stream {a} vs batch {b} (warm-up differs)");
        if !a.is_nan() {
            assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{name} [{i}]: stream {a} vs batch {b}");
            compared += 1;
        }
    }
    assert!(compared > N / 2, "{name}: only {compared} values compared");
}

fn run<T>(m: &Market, mut ind: T, mut step: impl FnMut(&mut T, usize) -> Vec<f64>) -> Vec<Vec<f64>> {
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
    let _ = m;
    cols
}

#[test]
fn oscillators_match_batch() {
    let m = market();
    let (h, l, c) = (&m.high, &m.low, &m.close);

    let s = run(&m, SchaffTrendCycle::default(), |x, i| vec![x.update_raw(c[i])]);
    check("STC", &s[0], &stc_slice(c, 23, 50, 10, 3, 3), 0.0);

    let s = run(&m, FastStochastic::default(), |x, i| { x.update_bar(&m.bar(i)); vec![x.k(), x.d()] });
    let (bk, bd) = stochf_slice(h, l, c, 5, 3);
    check("STOCHF k", &s[0], &bk, 0.0);
    check("STOCHF d", &s[1], &bd, 0.0);

    let s = run(&m, StochasticRsi::default(), |x, i| { x.update_raw(c[i]); vec![x.k(), x.d()] });
    let (bk, bd) = stochrsi_slice(c, 14, 14, 3, 3);
    check("STOCHRSI k", &s[0], &bk, 0.0);
    check("STOCHRSI d", &s[1], &bd, 0.0);

    let s = run(&m, Trix::default(), |x, i| vec![x.update_raw(c[i])]);
    check("TRIX", &s[0], &trix_slice(c, 18), 0.0);

    let s = run(&m, TrueStrengthIndex::default(), |x, i| { x.update_raw(c[i]); vec![x.tsi(), x.signal()] });
    let (bt, bs) = tsi_slice(c, 25, 13, 13);
    check("TSI", &s[0], &bt, 0.0);
    check("TSI signal", &s[1], &bs, 0.0);

    let s = run(&m, UltimateOscillator::default(), |x, i| { x.update_bar(&m.bar(i)); vec![x.value()] });
    check("UO", &s[0], &ultimate_oscillator_slice(h, l, c, 7, 14, 28), 1e-9);

    let s = run(&m, VortexIndicator::default(), |x, i| { x.update_bar(&m.bar(i)); vec![x.plus(), x.minus()] });
    let (bp, bm) = vortex_slice(h, l, c, 14);
    check("VI+", &s[0], &bp, 1e-9);
    check("VI-", &s[1], &bm, 1e-9);

    let s = run(&m, RelativeVolatilityIndex::default(), |x, i| vec![x.update_raw(c[i])]);
    check("RVI volatility", &s[0], &rvi_volatility_slice(c, 10, 14), 0.0);
}

#[test]
fn trend_and_volatility_match_batch() {
    let m = market();
    let (h, l, c) = (&m.high, &m.low, &m.close);

    let s = run(&m, DirectionalMovement::default(), |x, i| {
        x.update_bar(&m.bar(i));
        vec![x.plus_dm(), x.minus_dm(), x.dx()]
    });
    check("+DM", &s[0], &plus_dm_slice(h, l, 14), 0.0);
    check("-DM", &s[1], &minus_dm_slice(h, l, 14), 0.0);
    check("DX", &s[2], &dx_slice(h, l, c, 14), 0.0);

    let s = run(&m, AverageDirectionalMovementRating::default(), |x, i| { x.update_bar(&m.bar(i)); vec![x.value()] });
    check("ADXR", &s[0], &adxr_slice(h, l, c, 14), 0.0);

    let s = run(&m, MedianBands::default(), |x, i| {
        x.update_bar(&m.bar(i));
        vec![x.median(), x.upper(), x.lower(), x.ema()]
    });
    let (bm, bu, bl, be) = median_bands_slice(h, l, c, 20, 14, 2.0);
    check("MedianBands median", &s[0], &bm, 0.0);
    check("MedianBands upper", &s[1], &bu, 0.0);
    check("MedianBands lower", &s[2], &bl, 0.0);
    check("MedianBands ema", &s[3], &be, 0.0);

    let s = run(&m, RandomWalkIndex::default(), |x, i| { x.update_bar(&m.bar(i)); vec![x.rwi_high(), x.rwi_low()] });
    let (bh, bl) = random_walk_index_slice(h, l, c, 14);
    check("RWI high", &s[0], &bh, 0.0);
    check("RWI low", &s[1], &bl, 0.0);
}

#[test]
fn volume_and_statistics_match_batch() {
    let m = market();
    let (h, l, c, v) = (&m.high, &m.low, &m.close, &m.volume);

    let s = run(&m, KlingerVolumeOscillator::default(), |x, i| { x.update_bar(&m.bar(i)); vec![x.kvo(), x.trigger()] });
    let (bk, bt) = kvo_slice(h, l, c, v, 13, 34, 55);
    check("KVO", &s[0], &bk, 0.0);
    check("KVO trigger", &s[1], &bt, 0.0);

    let s = run(&m, NegativeVolumeIndex::new_checked(1000.0, 30).unwrap(), |x, i| {
        x.update_bar(&m.bar(i));
        vec![x.index(), x.signal()]
    });
    let (bn, be) = nvi_with_ema_slice(c, v, 30);
    check("NVI", &s[0], &bn, 0.0);
    check("NVI ema", &s[1], &be, 0.0);

    let s = run(&m, PositiveVolumeIndex::new_checked(100.0, 30).unwrap(), |x, i| {
        x.update_bar(&m.bar(i));
        vec![x.index(), x.signal()]
    });
    let (bp, bs) = pvi_with_signal_slice(c, v, 100.0, 30);
    check("PVI", &s[0], &bp, 0.0);
    check("PVI signal", &s[1], &bs, 0.0);

    for (kind, name) in [(ObvSmoothing::Sma, "SMA"), (ObvSmoothing::Ema, "EMA")] {
        let s = run(&m, SmoothedOnBalanceVolume::new_checked(kind, 20).unwrap(), |x, i| {
            x.update_bar(&m.bar(i));
            vec![x.value()]
        });
        check(&format!("OBV {name}"), &s[0], &obv_smoothed_slice(c, v, name, 20), 1e-9);
    }

    let s = run(&m, RollingVariance::default(), |x, i| { x.update_raw(c[i]); vec![x.variance(), x.stdev()] });
    check("Variance", &s[0], &rolling_variance_slice(c, 20), 1e-9);
    check("Stdev", &s[1], &rolling_stdev_slice(c, 20), 1e-9);

    let s = run(&m, RollingMedian::new_checked(9).unwrap(), |x, i| vec![x.update_raw(c[i])]);
    check("Median", &s[0], &rolling_median_slice(c, 9), 0.0);
    let s = run(&m, RollingMedian::new_checked(10).unwrap(), |x, i| vec![x.update_raw(c[i])]);
    check("Median (even)", &s[0], &rolling_median_slice(c, 10), 0.0);

    let s = run(&m, RollingMode::new_checked(20, 10).unwrap(), |x, i| vec![x.update_raw(c[i])]);
    check("Mode", &s[0], &rolling_mode_slice(c, 20, 10), 0.0);
}

#[test]
fn new_streaming_types_reset_and_validate() {
    let m = market();
    let mut uo = UltimateOscillator::default();
    let first: Vec<f64> = (0..N).map(|i| { uo.update_bar(&m.bar(i)); uo.value() }).collect();
    uo.reset();
    let again: Vec<f64> = (0..N).map(|i| { uo.update_bar(&m.bar(i)); uo.value() }).collect();
    assert_eq!(first.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), again.iter().map(|x| x.to_bits()).collect::<Vec<_>>());

    assert!(SchaffTrendCycle::new_checked(23, 50, 0, 3, 3).is_err());
    assert!(FastStochastic::new_checked(0, 3).is_err());
    assert!(StochasticRsi::new_checked(14, 0, 3, 3).is_err());
    assert!(Trix::new_checked(0).is_err());
    assert!(TrueStrengthIndex::new_checked(25, 0, 13).is_err());
    assert!(UltimateOscillator::new_checked(7, 0, 28).is_err());
    assert!(VortexIndicator::new_checked(0).is_err());
    assert!(RelativeVolatilityIndex::new_checked(0, 14).is_err());
    assert!(DirectionalMovement::new_checked(0).is_err());
    assert!(AverageDirectionalMovementRating::new_checked(0).is_err());
    assert!(MedianBands::new_checked(20, 14, f64::NAN).is_err());
    assert!(RandomWalkIndex::new_checked(0).is_err());
    assert!(KlingerVolumeOscillator::new_checked(13, 0, 55).is_err());
    assert!(NegativeVolumeIndex::new_checked(-1.0, 30).is_err());
    assert!(PositiveVolumeIndex::new_checked(100.0, 0).is_err());
    assert!(SmoothedOnBalanceVolume::new_checked(ObvSmoothing::Sma, 0).is_err());
    assert!(RollingVariance::new_checked(1).is_err());
    assert!(RollingMedian::new_checked(0).is_err());
    assert!(RollingMode::new_checked(20, 0).is_err());
}

#[test]
fn fir_averages_and_bop_match_batch() {
    let m = market();
    let c = &m.close;
    // After warm-up, streaming FIR output must equal the batch convolution. During warm-up the
    // streaming version gives early, re-weighted estimates where batch gives NaN (by design).
    macro_rules! fir {
        ($t:ty, $p:expr) => {{
            let mut s = <$t>::new($p).unwrap();
            let stream: Vec<f64> = c.iter().map(|&x| s.update_raw(x)).collect();
            let batch = <$t>::compute_slice(c, $p).unwrap();
            let mut compared = 0;
            for (i, (a, b)) in stream.iter().zip(&batch).enumerate() {
                if !b.is_nan() {
                    assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "{} [{i}]: {a} vs {b}", stringify!($t));
                    compared += 1;
                }
            }
            assert!(compared > N / 2, "{}: only {compared} compared", stringify!($t));
        }};
    }
    fir!(BlackmanMovingAverage, 10);
    fir!(HammingMovingAverage, 10);
    fir!(HannMovingAverage, 10);
    fir!(HendersonMovingAverage, 9);
    fir!(HendersonMovingAverage, 10);
    fir!(FibonacciWeightedMovingAverage, 8);
    fir!(LanczosMovingAverage, 10);
    fir!(PascalWeightedMovingAverage, 8);
    fir!(ParzenMovingAverage, 10);
    fir!(SineWeightedMovingAverage, 10);
    fir!(SymmetricWeightedMovingAverage, 10);
    fir!(LeastSquaresMovingAverage, 10);

    let mut k = KaiserMovingAverage::new(10, 3.0).unwrap();
    let stream: Vec<f64> = c.iter().map(|&x| k.update_raw(x)).collect();
    let batch = KaiserMovingAverage::compute_slice(c, 10, 3.0).unwrap();
    for (i, (a, b)) in stream.iter().zip(&batch).enumerate() {
        if !b.is_nan() {
            assert!((a - b).abs() <= 1e-12 * (1.0 + b.abs()), "Kaiser [{i}]: {a} vs {b}");
        }
    }

    let mut bop = BalanceOfPower::new();
    let batch = BalanceOfPower::compute_slice(&m.open, &m.high, &m.low, c);
    for (i, b) in batch.iter().enumerate() {
        bop.update_bar(&m.bar(i));
        assert_eq!(bop.value().to_bits(), b.to_bits(), "BOP [{i}]");
    }
}
