use indicators::*;

#[test]
fn test_fir_moving_averages() {
    let prices = vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0];

    // BLMA
    let mut blma = BLMA::new(5).unwrap();
    for &p in &prices {
        blma.update_raw(p);
    }
    assert!(blma.initialized());
    assert!(blma.value() > 10.0 && blma.value() <= 19.0);

    // HAMMA
    let mut hamma = HAMMA::new(5).unwrap();
    for &p in &prices {
        hamma.update_raw(p);
    }
    assert!(hamma.initialized());

    // FWMA
    let mut fwma = FWMA::new(5).unwrap();
    for &p in &prices {
        fwma.update_raw(p);
    }
    assert!(fwma.initialized());

    // LSMA
    let mut lsma = LSMA::new(5).unwrap();
    for &p in &prices {
        lsma.update_raw(p);
    }
    assert!(lsma.initialized());

    // KAISER
    let mut kaiser = KaiserMovingAverage::new(5, 3.0).unwrap();
    for &p in &prices {
        kaiser.update_raw(p);
    }
    assert!(kaiser.value().is_finite());

    // SP15
    let mut sp15 = SP15::new().unwrap();
    for &p in &prices {
        sp15.update_raw(p);
    }
    assert!(sp15.value().is_finite());
}

#[test]
fn test_iir_moving_averages() {
    let prices = vec![10.0, 12.0, 11.5, 13.0, 14.5, 14.0, 15.5, 16.0];

    // DEMA
    let mut dema = DEMA::new(4).unwrap();
    for &p in &prices {
        dema.update_raw(p);
    }
    assert!(dema.initialized());

    // TEMA
    let mut tema = TEMA::new(4).unwrap();
    for &p in &prices {
        tema.update_raw(p);
    }
    assert!(tema.initialized());

    // ZLEMA
    let mut zlema = ZLEMA::new(4).unwrap();
    for &p in &prices {
        zlema.update_raw(p);
    }
    assert!(zlema.initialized());

    // McGinley Dynamic
    let mut md = McGinleyDynamic::new(10, 0.6).unwrap();
    for &p in &prices {
        md.update_raw(p);
    }
    assert!(md.initialized());
    assert!(md.value() > 10.0 && md.value() < 16.0);

    // Tillson T3
    let mut t3 = T3::new(4, 0.7).unwrap();
    for &p in &prices {
        t3.update_raw(p);
    }
    assert!(t3.initialized());

    // Decycler
    let mut decycler = Decycler::new(10).unwrap();
    for &p in &prices {
        decycler.update_raw(p);
    }
    assert!(decycler.initialized());
}

#[test]
fn test_dsp_filters() {
    let prices = vec![100.0, 102.0, 101.5, 103.0, 105.0, 104.5, 106.0, 107.0];

    // SuperSmoother
    let mut ssf = SSF::new(5).unwrap();
    for &p in &prices {
        ssf.update_raw(p);
    }
    assert!(ssf.initialized());
    assert!(ssf.value() > 99.0 && ssf.value() < 108.0);

    // Butterworth
    let mut butter = Butterworth::new(5).unwrap();
    for &p in &prices {
        butter.update_raw(p);
    }
    assert!(butter.initialized());

    // Laguerre
    let mut lag = Laguerre::new(0.5).unwrap();
    for &p in &prices {
        lag.update_raw(p);
    }
    assert!(lag.initialized());

    // Kalman
    let mut kf = Kalman::new(1.0, 10.0).unwrap();
    for &p in &prices {
        kf.update_raw(p);
    }
    assert!(kf.initialized());
}

#[test]
fn test_oscillators_and_channels() {
    let bars = vec![
        Bar::new(100.0, 105.0, 98.0, 102.0, 1000.0),
        Bar::new(102.0, 106.0, 100.0, 104.0, 1200.0),
        Bar::new(104.0, 108.0, 102.0, 103.0, 1100.0),
        Bar::new(103.0, 107.0, 101.0, 106.0, 1500.0),
        Bar::new(106.0, 110.0, 105.0, 109.0, 1800.0),
        Bar::new(109.0, 112.0, 108.0, 111.0, 2000.0),
    ];

    // CRSI
    let mut crsi = CRSI::new(3, 2, 5).unwrap();
    for b in &bars {
        crsi.update_raw(b.close);
    }
    assert!(crsi.value() >= 0.0 && crsi.value() <= 100.0);

    // AO & AC
    let mut ao = AO::new(2, 4).unwrap();
    let mut ac = AC::new().unwrap();
    for b in &bars {
        ao.update_bar(b);
        ac.update_bar(b);
    }
    assert!(ao.value().is_finite());
    assert!(ac.value().is_finite());

    // Acceleration Bands
    let mut ab = ACCBANDS::new(3, 2.0).unwrap();
    for b in &bars {
        ab.update_bar(b);
    }
    assert!(ab.upper() > ab.middle());
    assert!(ab.lower() < ab.middle());

    // STARC Bands
    let mut starc = STARC::new(3, 3, 1.5).unwrap();
    for b in &bars {
        starc.update_bar(b);
    }
    assert!(starc.upper > starc.middle);
    assert!(starc.lower < starc.middle);
}

#[test]
fn test_volatility_volume_and_cycles() {
    let bars = vec![
        Bar::new(10.0, 12.0, 9.0, 11.0, 100.0),
        Bar::new(11.0, 13.0, 10.5, 12.5, 120.0),
        Bar::new(12.5, 14.0, 11.5, 13.0, 110.0),
        Bar::new(13.0, 15.0, 12.0, 14.5, 150.0),
        Bar::new(14.0, 16.0, 13.5, 15.5, 180.0),
    ];

    // CHOP
    let mut chop = CHOP::new(3).unwrap();
    for b in &bars {
        chop.update_bar(b);
    }
    assert!(chop.value() >= 0.0 && chop.value() <= 100.0);

    // Parkinson Volatility
    let mut pv = PV::new(3, 252.0).unwrap();
    for b in &bars {
        pv.update_bar(b);
    }
    assert!(pv.value() > 0.0);

    // Ease of Movement
    let mut eom = EOM::new(3, 1000.0).unwrap();
    for b in &bars {
        eom.update_bar(b);
    }
    assert!(eom.value().is_finite());

    // Force Index
    let mut efi = EFI::new(3).unwrap();
    for b in &bars {
        efi.update_bar(b);
    }
    assert!(efi.value().is_finite());

    // Center of Gravity
    let mut cg = CG::new(4).unwrap();
    for b in &bars {
        cg.update_raw(b.close);
    }
    assert!(cg.value().is_finite());
}

#[test]
fn test_reversals_and_ict() {
    let bars = vec![
        Bar::new(100.0, 102.0, 99.0, 101.0, 100.0),
        Bar::new(101.0, 103.0, 100.0, 102.0, 110.0),
        Bar::new(102.0, 104.0, 101.0, 102.5, 105.0),
        // High displacement candle; ATR(3) is ready here (3 true ranges after bar 0).
        Bar::new(102.0, 115.0, 101.5, 114.0, 500.0),
        Bar::new(114.0, 116.0, 113.5, 115.0, 120.0),
        Bar::new(115.0, 117.0, 114.0, 116.0, 130.0),
    ];

    // Pivot levels
    let piv = ClassicPivotLevels::compute(105.0, 95.0, 100.0);
    assert_eq!(piv.p, 100.0);
    assert_eq!(piv.r1, 105.0);
    assert_eq!(piv.s1, 95.0);

    // Williams Fractals
    let mut fractals = Fractals::new().unwrap();
    for b in &bars {
        fractals.update_bar(b);
    }

    // ICT Displacement
    let mut disp = IctDisplacementCandles::new(3, 1.2).unwrap();
    let mut found_disp = false;
    for b in &bars {
        let (bull, bear) = disp.update_bar(b);
        if bull || bear {
            found_disp = true;
        }
    }
    assert!(found_disp);

    // ICT Fair Value Gap
    let mut fvg = FVG::new().unwrap();
    for b in &bars {
        fvg.update_bar(b);
    }
    assert!(fvg.initialized);
}
