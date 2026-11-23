//! Constructor convention: strict `new_checked`, legacy `new` unchanged, `Default` valid.

use indicators::*;
use std::panic::{catch_unwind, UnwindSafe};

fn no_panic<T>(name: &str, f: impl FnOnce() -> T + UnwindSafe) {
    assert!(catch_unwind(f).is_ok(), "{name}: constructor panicked");
}

#[test]
fn result_returning_new_never_panics_on_zero() {
    // These `new` constructors return Result; bad input must give Err (or a documented
    // fallback), never a panic. ConnorsRsi(rank_period = 0) used to panic.
    no_panic("DEMA", || DEMA::new(0));
    no_panic("TEMA", || TEMA::new(0));
    no_panic("ZLEMA", || ZLEMA::new(0));
    no_panic("McGinley", || McGinleyDynamic::new(0, 0.0));
    no_panic("T3", || TillsonT3MovingAverage::new(0, 0.0));
    no_panic("Decycler", || EhlersDecycler::new(0));
    no_panic("AccBands", || AccelerationBands::new(0, 0.0));
    no_panic("Envelope", || MovingAverageEnvelope::new(0, 0.0));
    no_panic("STARC", || StarcBands::new(0, 0, 0.0));
    no_panic("CG", || CenterOfGravity::new(0));
    no_panic("EBSW", || EvenBetterSinewave::new(0));
    no_panic("MAE", || MeanAbsoluteError::new(0));
    no_panic("RMSE", || RootMeanSquaredError::new(0));
    no_panic("SSF", || EhlersSuperSmoother::new(0));
    no_panic("Butterworth", || EhlersButterworth2Pole::new(0));
    no_panic("Laguerre", || EhlersLaguerreFilter::new(f64::NAN));
    no_panic("Kalman", || KalmanFilter::new(0.0, 0.0));
    no_panic("Change", || Change::new(0));
    no_panic("PercentRank", || PercentRank::new(0));
    no_panic("MinMax", || MinMaxNormalization::new(0));
    no_panic("CRSI", || ConnorsRsi::new(3, 2, 0));
    no_panic("AO", || AwesomeOscillator::new(0, 0));
    no_panic("Coppock", || CoppockCurve::new(0, 0, 0));
    no_panic("Fisher", || FisherTransform::new(0));
    no_panic("CHOP", || ChoppinessIndex::new(0));
    no_panic("Parkinson", || ParkinsonVolatility::new(0, 0.0));
    no_panic("HV", || HistoricalVolatility::new(0, 0.0));
    no_panic("Ulcer", || UlcerIndex::new(0));
    no_panic("EOM", || EaseOfMovement::new(0, 0.0));
    no_panic("EFI", || ForceIndex::new(0));
    no_panic("ICT", || IctDisplacementCandles::new(0, 0.0));
    no_panic("Kaiser", || KaiserMovingAverage::new(0, 1.0));
    no_panic("Tukey", || TukeyMovingAverage::new(0, 0.5));
    no_panic("Bessel", || BesselWeightedMovingAverage::new(0, 1));
    no_panic("FWMA", || FibonacciWeightedMovingAverage::new(0));
    assert!(ConnorsRsi::new(3, 2, 0).is_err());
}

#[test]
fn new_checked_rejects_invalid_input() {
    let too_big = indicators::core::validate::MAX_PERIOD + 1;
    assert!(DEMA::new_checked(0).is_err());
    assert!(DEMA::new_checked(too_big).is_err());
    assert!(FibonacciWeightedMovingAverage::new_checked(0).is_err());
    assert!(FibonacciWeightedMovingAverage::new_checked(too_big).is_err());
    assert!(McGinleyDynamic::new_checked(14, 0.0).is_err());
    assert!(McGinleyDynamic::new_checked(14, f64::NAN).is_err());
    assert!(McGinleyDynamic::new_checked(14, -1.0).is_err());
    assert!(IctDisplacementCandles::new_checked(14, 0.0).is_err());
    assert!(IctDisplacementCandles::new_checked(14, f64::INFINITY).is_err());
    assert!(EhlersLaguerreFilter::new_checked(1.5).is_err());
    assert!(KalmanFilter::new_checked(0.0, 1.0).is_err());
    assert!(EvenBetterSinewave::new_checked(9).is_err());
    assert!(ChoppinessIndex::new_checked(1).is_err());
    assert!(AwesomeOscillator::new_checked(34, 5).is_err());
    assert!(EhlersDecycler::new_checked(4).is_err());
    assert!(EhlersDecycler::new_checked(5_000).is_err());
    assert!(TukeyMovingAverage::new_checked(10, 1.5).is_err());
    assert!(ConnorsRsi::new_checked(3, 2, 0).is_err());
    assert!(RelativeVigorIndex::new_checked(0).is_err());
    assert!(RSI::new_checked(0).is_err());

    // Errors are typed, not CalculationError strings.
    assert!(matches!(DEMA::new_checked(0), Err(IndicatorError::InvalidPeriod { .. })));
    assert!(matches!(
        McGinleyDynamic::new_checked(14, f64::NAN),
        Err(IndicatorError::InvalidParameter { name: "k", .. })
    ));
}

#[test]
fn new_checked_accepts_valid_input_like_new() {
    assert!(DEMA::new_checked(10).is_ok());
    assert!(McGinleyDynamic::new_checked(14, 0.6).is_ok());
    assert!(IctDisplacementCandles::new_checked(14, 1.5).is_ok());
    assert!(EhlersDecycler::new_checked(20).is_ok());
    assert!(EvenBetterSinewave::new_checked(40).is_ok());
    assert!(FibonacciWeightedMovingAverage::new_checked(8).is_ok());
    assert!(ConnorsRsi::new_checked(3, 2, 100).is_ok());

    let data: Vec<f64> = (0..200).map(|i| 100.0 + (i as f64 * 0.3).sin()).collect();
    let mut a = DEMA::new(10).unwrap();
    let mut b = DEMA::new_checked(10).unwrap();
    for &x in &data {
        assert_eq!(a.update_raw(x), b.update_raw(x));
    }
}

#[test]
fn legacy_fallbacks_are_unchanged() {
    // Documented `# Fallbacks` on the lenient `new` still apply (no API downgrade).
    let mut ict = IctDisplacementCandles::new(14, -1.0).unwrap();
    assert_eq!(ict.multiplier, 1.5);
    ict.update_bar(&Bar::new(1.0, 2.0, 0.5, 1.5, 0.0));
    assert!(Change::new(0).is_ok());
    assert!(EvenBetterSinewave::new(3).is_ok());
}

#[test]
fn defaults_are_valid_and_match_constants() {
    assert_eq!(RSI::default().to_string(), RSI::new(RSI::DEFAULT_PERIOD).to_string());
    assert_eq!(RSI::DEFAULT_PERIOD, 14);
    assert_eq!(ATR::DEFAULT_PERIOD, 14);
    assert_eq!((BB::DEFAULT_PERIOD, BB::DEFAULT_K), (20, 2.0));
    assert_eq!((MACD::DEFAULT_FAST, MACD::DEFAULT_SLOW, MACD::DEFAULT_SIGNAL), (12, 26, 9));
    // Every Default must construct without panicking.
    no_panic("defaults", || {
        let _ = (RSI::default(), ATR::default(), BB::default(), MACD::default(), STOCH::default());
        let _ = (ADX::default(), DMI::default(), Supertrend::default(), CCI::default());
        let _ = (WillR::default(), KAMA::default(), MFI::default(), CMF::default());
        let _ = (KeltnerChannel::default(), DonchianChannel::default());
        let _ = (IctDisplacementCandles::default(), ChoppinessIndex::default());
        let _ = (McGinleyDynamic::default(), ConnorsRsi::default());
        let _ = (IctFairValueGap::default(), AcceleratorOscillator::default());
        let _ = (WilliamsFractals::default(), Spencer15MovingAverage::default());
        let _ = VolumePriceTrend::default();
        let _ = (Alligator::default(), Aroon::default(), AroonOscillator::default());
        let _ = (ChandelierExit::default(), ChandeKrollStop::default());
        let _ = (FractalAdaptiveMovingAverage::default(), VariableIndexDynamicAverage::default());
        let _ = (ChaikinVolatility::default(), MassIndex::default(), ChaikinOscillator::default());
    });
}

#[test]
fn nvi_is_multiplicative_from_base_1000() {
    // Volume falls on bars 1 and 3 only, so only those price changes count.
    let close = [10.0, 11.0, 12.0, 9.0];
    let volume = [100.0, 90.0, 95.0, 80.0];
    let nvi = indicators::volume::flow::nvi_slice(&close, &volume);
    let expected = [1000.0, 1100.0, 1100.0, 1100.0 * 9.0 / 12.0];
    for (a, b) in nvi.iter().zip(expected) {
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }
}

#[test]
fn old_errors_module_path_still_compiles() {
    let a = indicators::errors::MeanAbsoluteError::new(5).unwrap();
    let b = indicators::metrics::MeanAbsoluteError::new(5).unwrap();
    assert_eq!(a.to_string(), b.to_string());
}

#[test]
fn kst_and_rvi_streaming_match_batch() {
    let n = 600;
    let close: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64 * 0.07).sin() * 5.0 + i as f64 * 0.01).collect();
    let open: Vec<f64> = close.iter().enumerate().map(|(i, c)| c - (i as f64 * 0.3).cos()).collect();
    let high: Vec<f64> = close.iter().zip(&open).map(|(c, o)| c.max(*o) + 0.5).collect();
    let low: Vec<f64> = close.iter().zip(&open).map(|(c, o)| c.min(*o) - 0.5).collect();

    // KST: identical arithmetic, so values match exactly.
    let (bk, bs) = KnowSureThing::compute_slice(&close, 10, 15, 20, 30, 10, 10, 10, 15, 9).unwrap();
    let mut kst = KnowSureThing::default();
    for i in 0..n {
        let k = kst.update_raw(close[i]);
        assert!(k.to_bits() == bk[i].to_bits() || (k.is_nan() && bk[i].is_nan()), "KST {i}: {k} vs {}", bk[i]);
        let s = kst.signal();
        assert!(s == bs[i] || (s.is_nan() && bs[i].is_nan()), "KST signal {i}");
    }
    assert!(kst.initialized());

    // RVI: running sums vs fresh sums, so allow rounding-level differences.
    let period = 10;
    let (br, bsig) = RelativeVigorIndex::compute_slice(&open, &high, &low, &close, period).unwrap();
    let mut rvi = RelativeVigorIndex::new_checked(period).unwrap();
    for i in 0..n {
        rvi.update_bar(&Bar::new(open[i], high[i], low[i], close[i], 0.0));
        for (a, b, what) in [(rvi.rvi(), br[i], "RVI"), (rvi.signal(), bsig[i], "signal")] {
            assert_eq!(a.is_nan(), b.is_nan(), "{what} {i}: readiness differs ({a} vs {b})");
            if !a.is_nan() {
                assert!((a - b).abs() < 1e-12, "{what} {i}: {a} vs {b}");
            }
        }
    }

    // reset() reproduces the run; period 0 stays valid and silent (as before).
    let first = kst.kst();
    kst.reset();
    for &c in &close {
        kst.update_raw(c);
    }
    assert_eq!(kst.kst().to_bits(), first.to_bits());
    let mut zero = RelativeVigorIndex::new(0);
    zero.update_bar(&Bar::new(1.0, 2.0, 0.5, 1.5, 0.0));
    assert!(zero.rvi().is_nan());
    assert!(KnowSureThing::new_checked([10, 0, 20, 30], [10; 4], 9).is_err());
}
