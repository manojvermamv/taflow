//! The Rust snippets shown in README.md must compile and behave as described.

use taflow::{Bar, BarIndicator, Batch, Indicator, IndicatorError, Supertrend, ValueIndicator, RSI, SMA};

#[test]
fn readme_streaming_example() {
    let mut rsi = RSI::new(14);
    for price in [100.0, 101.5, 101.0, 102.3] {
        rsi.update_raw(price);
    }
    assert!(!rsi.initialized()); // 4 prices are not enough for RSI(14)

    let mut st = Supertrend::default(); // period 10, multiplier 3.0
    st.update_bar(&Bar::new(100.0, 105.0, 98.0, 103.5, 1500.0)); // open, high, low, close, volume
    assert!(st.has_inputs());
}

#[test]
fn readme_batch_example() -> Result<(), IndicatorError> {
    let close = vec![10.0, 11.5, 12.0, 11.8, 13.0, 14.2];
    let sma = Batch::sma(&close, 3)?; // same as SMA::compute_slice(&close, 3)
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&sma), bits(&SMA::compute_slice(&close, 3)?));
    let (macd, _signal, _hist) = Batch::macd(&close, 12, 26, 9)?;
    assert_eq!(macd.len(), close.len());
    Ok(())
}

#[test]
fn readme_constructor_table() {
    assert!(RSI::new_checked(0).is_err());
    assert_eq!(RSI::DEFAULT_PERIOD, 14);
    let _ = RSI::default();
}
