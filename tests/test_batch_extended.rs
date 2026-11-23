use indicators::*;

#[test]
fn test_trend_and_stops() {
    let n = 50;
    let high: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.5 + 2.0).collect();
    let low: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.5 - 2.0).collect();
    let close: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.5).collect();
    let volume: Vec<f64> = (0..n).map(|i| 1000.0 + (i as f64) * 10.0).collect();
    let hl2: Vec<f64> = (0..n).map(|i| (high[i] + low[i]) * 0.5).collect();

    // 1. Alligator & Gator
    let (j, t, l) = Alligator::compute_slice(&hl2, 13, 8, 8, 5, 5, 3).unwrap();
    assert_eq!(j.len(), n);
    assert_eq!(t.len(), n);
    assert_eq!(l.len(), n);

    let (gu, gl) = GatorOscillator::compute_slice(&high, &low, 13, 8, 5).unwrap();
    assert_eq!(gu.len(), n);
    assert_eq!(gl.len(), n);

    // 2. Chandelier Exit & Chande Kroll Stop
    let (ce_long, ce_short) = ChandelierExit::compute_slice(&high, &low, &close, 22, 3.0).unwrap();
    assert_eq!(ce_long.len(), n);
    assert_eq!(ce_short.len(), n);

    let (ck_long, ck_short) = ChandeKrollStop::compute_slice(&high, &low, &close, 10, 1.0, 9).unwrap();
    assert_eq!(ck_long.len(), n);
    assert_eq!(ck_short.len(), n);

    // 3. FRAMA & VIDYA
    let frama = FractalAdaptiveMovingAverage::compute_slice(&high, &low, 10).unwrap();
    assert_eq!(frama.len(), n);

    let vidya = VariableIndexDynamicAverage::compute_slice(&close, 10, 0.2).unwrap();
    assert_eq!(vidya.len(), n);

    // 4. Aroon & Aroon Oscillator
    let (aroon_up, aroon_dn) = Aroon::compute_slice(&high, &low, 14).unwrap();
    assert_eq!(aroon_up.len(), n);
    assert_eq!(aroon_dn.len(), n);

    let aroon_osc = AroonOscillator::compute_slice(&high, &low, 14).unwrap();
    assert_eq!(aroon_osc.len(), n);

    // 5. VWMA
    let vwma = VolumeWeightedMovingAverage::compute_slice(&close, &volume, 20).unwrap();
    assert_eq!(vwma.len(), n);

    // 6. DMI, DX, ADXR, +DM, -DM
    let (pdi, mdi) = DirectionalMovementIndex::compute_slice(&high, &low, &close, 14).unwrap();
    assert_eq!(pdi.len(), n);
    assert_eq!(mdi.len(), n);

    let dx = dx_slice(&high, &low, &close, 14);
    assert_eq!(dx.len(), n);

    let adxr = adxr_slice(&high, &low, &close, 14);
    assert_eq!(adxr.len(), n);

    let pdm = plus_dm_slice(&high, &low, 14);
    assert_eq!(pdm.len(), n);

    let mdm = minus_dm_slice(&high, &low, 14);
    assert_eq!(mdm.len(), n);
}

#[test]
fn test_oscillators_and_momentum() {
    let n = 50;
    let open: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.2).collect();
    let high: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.2 + 1.5).collect();
    let low: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.2 - 1.5).collect();
    let close: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.2 + 0.5).collect();

    // APO & PPO & BOP & CMO & DPO & ElderRay
    let apo = AbsolutePriceOscillator::compute_slice(&close, 12, 26).unwrap();
    assert_eq!(apo.len(), n);

    let (ppo, ppo_sig, ppo_hist) = PercentagePriceOscillator::compute_slice(&close, 12, 26, 9).unwrap();
    assert_eq!(ppo.len(), n);
    assert_eq!(ppo_sig.len(), n);
    assert_eq!(ppo_hist.len(), n);

    let bop = BalanceOfPower::compute_slice(&open, &high, &low, &close);
    assert_eq!(bop.len(), n);

    let cmo = ChandeMomentumOscillator::compute_slice(&close, 14).unwrap();
    assert_eq!(cmo.len(), n);

    let dpo = DetrendedPriceOscillator::compute_slice(&close, 14, false).unwrap();
    assert_eq!(dpo.len(), n);

    let (bull, bear) = ElderRay::compute_slice(&high, &low, &close, 13).unwrap();
    assert_eq!(bull.len(), n);
    assert_eq!(bear.len(), n);

    // KST, RVI, RVI Volatility, STC, STOCHF, StochRSI, TRIX, TSI, ULTOSC, Vortex
    let (kst, kst_sig) = KnowSureThing::compute_slice(&close, 10, 15, 20, 30, 10, 10, 10, 15, 9).unwrap();
    assert_eq!(kst.len(), n);
    assert_eq!(kst_sig.len(), n);

    let (rvi, rvi_sig) = RelativeVigorIndex::compute_slice(&open, &high, &low, &close, 10).unwrap();
    assert_eq!(rvi.len(), n);
    assert_eq!(rvi_sig.len(), n);

    let rvi_vol = oscillators::advanced::rvi_volatility_slice(&close, 10, 14);
    assert_eq!(rvi_vol.len(), n);

    let stc = oscillators::advanced::stc_slice(&close, 23, 50, 10, 3, 3);
    assert_eq!(stc.len(), n);

    let (fk, fd) = oscillators::advanced::stochf_slice(&high, &low, &close, 5, 3);
    assert_eq!(fk.len(), n);
    assert_eq!(fd.len(), n);

    let (sr_k, sr_d) = oscillators::advanced::stochrsi_slice(&close, 14, 14, 3, 3);
    assert_eq!(sr_k.len(), n);
    assert_eq!(sr_d.len(), n);

    let trix = oscillators::advanced::trix_slice(&close, 10);
    assert_eq!(trix.len(), n);

    let (tsi, tsi_sig) = oscillators::advanced::tsi_slice(&close, 25, 13, 13);
    assert_eq!(tsi.len(), n);
    assert_eq!(tsi_sig.len(), n);

    let uo = oscillators::advanced::ultimate_oscillator_slice(&high, &low, &close, 7, 14, 28);
    assert_eq!(uo.len(), n);

    let (vp, vm) = oscillators::advanced::vortex_slice(&high, &low, &close, 14);
    assert_eq!(vp.len(), n);
    assert_eq!(vm.len(), n);
}

#[test]
fn test_volatility_and_volume() {
    let n = 50;
    let high: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.3 + 2.0).collect();
    let low: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.3 - 2.0).collect();
    let close: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.3).collect();
    let volume: Vec<f64> = (0..n).map(|i| 1000.0 + (i as f64) * 5.0).collect();

    // Volatility
    let cv = ChaikinVolatility::compute_slice(&high, &low, 10, 10).unwrap();
    assert_eq!(cv.len(), n);

    let mi = MassIndex::compute_slice(&high, &low, 10).unwrap();
    assert_eq!(mi.len(), n);

    let (mb_m, mb_u, mb_l, mb_e) = volatility::range::median_bands_slice(&high, &low, &close, 10, 10, 2.0);
    assert_eq!(mb_m.len(), n);
    assert_eq!(mb_u.len(), n);
    assert_eq!(mb_l.len(), n);
    assert_eq!(mb_e.len(), n);

    let (rwi_h, rwi_l) = volatility::range::random_walk_index_slice(&high, &low, &close, 14);
    assert_eq!(rwi_h.len(), n);
    assert_eq!(rwi_l.len(), n);

    let bb_pct = bbands_percent_b_slice(&close, 20, 2.0);
    assert_eq!(bb_pct.len(), n);

    let bb_w = bbands_bandwidth_slice(&close, 20, 2.0);
    assert_eq!(bb_w.len(), n);

    // Volume
    let cho = ChaikinOscillator::compute_slice(&high, &low, &close, &volume, 3, 10).unwrap();
    assert_eq!(cho.len(), n);

    let (kvo, kvo_t) = volume::flow::kvo_slice(&high, &low, &close, &volume, 13, 34, 55);
    assert_eq!(kvo.len(), n);
    assert_eq!(kvo_t.len(), n);

    let nvi = volume::flow::nvi_slice(&close, &volume);
    assert_eq!(nvi.len(), n);

    let (nvi_val, nvi_ema) = volume::flow::nvi_with_ema_slice(&close, &volume, 20);
    assert_eq!(nvi_val.len(), n);
    assert_eq!(nvi_ema.len(), n);

    let pvi = volume::flow::pvi_slice(&close, &volume, 100.0);
    assert_eq!(pvi.len(), n);

    let (pvi_val, pvi_sig) = volume::flow::pvi_with_signal_slice(&close, &volume, 100.0, 20);
    assert_eq!(pvi_val.len(), n);
    assert_eq!(pvi_sig.len(), n);

    let rvol = RelativeVolume::compute_slice(&volume, 20).unwrap();
    assert_eq!(rvol.len(), n);

    let volosc = VolumeOscillator::compute_slice(&volume, 5, 10).unwrap();
    assert_eq!(volosc.len(), n);

    let vroc = VolumeRateOfChange::compute_slice(&volume, 20).unwrap();
    assert_eq!(vroc.len(), n);

    let obv_s = volume::flow::obv_smoothed_slice(&close, &volume, "SMA", 10);
    assert_eq!(obv_s.len(), n);
}

#[test]
fn test_statistics_and_price_helpers() {
    let n = 50;
    let open: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.4).collect();
    let high: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.4 + 1.5).collect();
    let low: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.4 - 1.5).collect();
    let close: Vec<f64> = (0..n).map(|i| 100.0 + (i as f64) * 0.4 + 0.5).collect();

    // Linear Regression derivations
    let angle = LinearRegression::compute_angle_slice(&close, 14).unwrap();
    assert_eq!(angle.len(), n);

    let intercept = LinearRegression::compute_intercept_slice(&close, 14).unwrap();
    assert_eq!(intercept.len(), n);

    let slope = LinearRegression::compute_slope_slice(&close, 14).unwrap();
    assert_eq!(slope.len(), n);

    let tsf = LinearRegression::compute_tsf_slice(&close, 14).unwrap();
    assert_eq!(tsf.len(), n);

    // Dispersion & Stats
    let var = rolling_variance_slice(&close, 20);
    assert_eq!(var.len(), n);

    let stdev = rolling_stdev_slice(&close, 20);
    assert_eq!(stdev.len(), n);

    let med = rolling_median_slice(&close, 20);
    assert_eq!(med.len(), n);

    let mode = rolling_mode_slice(&close, 20, 10);
    assert_eq!(mode.len(), n);

    let beta = rolling_beta_slice(&high, &low, 20);
    assert_eq!(beta.len(), n);

    let corr = rolling_correlation_slice(&high, &low, 20);
    assert_eq!(corr.len(), n);

    // Price helpers
    let tr = true_range_slice(&high, &low, &close);
    assert_eq!(tr.len(), n);

    let avg = avgprice_slice(&open, &high, &low, &close);
    assert_eq!(avg.len(), n);

    let medp = medprice_slice(&high, &low);
    assert_eq!(medp.len(), n);

    let typp = typprice_slice(&high, &low, &close);
    assert_eq!(typp.len(), n);

    let wclp = wclprice_slice(&high, &low, &close);
    assert_eq!(wclp.len(), n);
}
