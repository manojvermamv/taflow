use indicators::*;

#[test]
fn test_sma() {
    let mut sma = SMA::new(3);
    assert!(!sma.initialized());

    sma.update_raw(10.0);
    assert_eq!(sma.value(), 10.0);
    assert!(!sma.initialized());

    sma.update_raw(20.0);
    assert_eq!(sma.value(), 15.0);
    assert!(!sma.initialized());

    sma.update_raw(30.0);
    assert_eq!(sma.value(), 20.0);
    assert!(sma.initialized());

    sma.update_raw(40.0);
    assert_eq!(sma.value(), 30.0); // (20 + 30 + 40) / 3

    // Vectorized test
    let data = vec![10.0, 20.0, 30.0, 40.0];
    let res = SMA::compute_slice(&data, 3).unwrap();
    assert!(res[0].is_nan());
    assert!(res[1].is_nan());
    assert_eq!(res[2], 20.0);
    assert_eq!(res[3], 30.0);
}

#[test]
fn test_ema() {
    let mut ema = EMA::new(3);
    ema.update_raw(10.0);
    ema.update_raw(20.0);
    ema.update_raw(30.0);
    assert!(ema.initialized());
    // Seeded with SMA(10, 20, 30) = 20, then alpha = 2 / (3 + 1) = 0.5.
    assert_eq!(ema.value(), 20.0);
    assert_eq!(ema.update_raw(40.0), 30.0);
}

#[test]
fn test_rsi() {
    let mut rsi = RSI::new(14);
    for price in [
        44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89, 46.03,
        45.61, 46.28, 46.28, 46.00,
    ] {
        rsi.update_raw(price);
    }
    assert!(rsi.initialized());
    assert!(rsi.value() >= 0.0 && rsi.value() <= 100.0);
}

#[test]
fn test_macd() {
    let mut macd = MACD::new(12, 26, 9);
    for i in 1..=40 {
        macd.update_raw(i as f64);
    }
    assert!(macd.initialized());
}

#[test]
fn test_bollinger_bands() {
    let mut bb = BB::new(5, 2.0);
    for i in 1..=10 {
        bb.update_raw(i as f64);
    }
    assert!(bb.initialized());
    assert!(bb.upper() > bb.middle());
    assert!(bb.lower() < bb.middle());
    assert!(bb.bandwidth() > 0.0);
}

#[test]
fn test_atr_and_supertrend() {
    let mut st = Supertrend::new(3, 2.0);
    let bars = vec![
        Bar::new(10.0, 12.0, 9.0, 11.0, 100.0),
        Bar::new(11.0, 13.0, 10.5, 12.5, 120.0),
        Bar::new(12.5, 14.0, 11.5, 13.0, 110.0),
        Bar::new(13.0, 15.0, 12.0, 14.5, 150.0),
    ];

    for bar in &bars {
        st.update_bar(bar);
    }
    assert!(st.initialized());
    assert!(st.direction() == 1 || st.direction() == -1);
    assert!(st.supertrend().is_finite());
}

#[test]
fn test_alma() {
    let mut alma = ALMA::new(9, 0.85, 6.0);
    for i in 1..=15 {
        alma.update_raw(i as f64);
    }
    assert!(alma.initialized());
    assert!(alma.value() > 0.0);
}

#[test]
fn test_batch() {
    let close = vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0];
    let sma = Batch::sma(&close, 3).unwrap();
    assert_eq!(sma.len(), close.len());
    assert!(sma[0].is_nan());
    assert!(sma[1].is_nan());
    assert_eq!(sma[2], 11.0); // (10 + 11 + 12) / 3

    let rsi = Batch::rsi(&close, 5).unwrap();
    assert_eq!(rsi.len(), close.len());
}

#[test]
fn test_crossover() {
    let a = vec![1.0, 2.0, 5.0, 6.0];
    let b = vec![3.0, 3.0, 3.0, 3.0];
    let x = crossover_slice(&a, &b);
    assert_eq!(x, vec![false, false, true, false]);
}
