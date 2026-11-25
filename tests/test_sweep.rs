//! Tests for `taflow::sweep::sweep_periods`. Run with and without `--features parallel`.

use taflow::sweep::sweep_periods;
use taflow::{Batch, IndicatorError, RelativeStrengthIndex, WeightedMovingAverage};

fn data() -> Vec<f64> {
    let mut x = 12345u64;
    (0..400)
        .map(|i| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            100.0 + (i as f64 * 0.1).sin() * 5.0 + ((x >> 33) as f64 / (1u64 << 31) as f64)
        })
        .collect()
}

fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn rows_equal_single_period_calls_bit_for_bit() {
    let d = data();
    let periods = [1usize, 2, 5, 14, 50, 399, 400, 500];
    let sma = sweep_periods(&d, &periods, Batch::sma).unwrap();
    let ema = sweep_periods(&d, &periods, Batch::ema).unwrap();
    let rsi = sweep_periods(&d, &periods, Batch::rsi).unwrap();
    let wma = sweep_periods(&d, &periods, WeightedMovingAverage::compute_slice).unwrap();
    let rsi2 = sweep_periods(&d, &periods, RelativeStrengthIndex::compute_slice).unwrap();
    assert_eq!(sma.len(), periods.len());
    for (i, &p) in periods.iter().enumerate() {
        assert!(same_bits(&sma[i], &Batch::sma(&d, p).unwrap()), "sma {p}");
        assert!(same_bits(&ema[i], &Batch::ema(&d, p).unwrap()), "ema {p}");
        assert!(same_bits(&rsi[i], &Batch::rsi(&d, p).unwrap()), "rsi {p}");
        assert!(same_bits(&wma[i], &WeightedMovingAverage::compute_slice(&d, p).unwrap()), "wma {p}");
        assert!(same_bits(&rsi2[i], &rsi[i]), "rsi variants {p}");
        assert_eq!(sma[i].len(), d.len());
    }
}

#[test]
fn order_of_periods_is_kept() {
    let d = data();
    let up = sweep_periods(&d, &[3, 7, 11, 19], Batch::sma).unwrap();
    let down = sweep_periods(&d, &[19, 11, 7, 3], Batch::sma).unwrap();
    for i in 0..4 {
        assert!(same_bits(&up[i], &down[3 - i]));
    }
    // Repeated periods give repeated rows.
    let rep = sweep_periods(&d, &[5, 5, 5], Batch::sma).unwrap();
    assert!(same_bits(&rep[0], &rep[1]) && same_bits(&rep[1], &rep[2]));
}

#[test]
fn first_error_is_returned() {
    let d = data();
    let r = sweep_periods(&d, &[5, 0, 10], Batch::sma);
    assert!(matches!(r, Err(IndicatorError::InvalidPeriod { .. })), "{r:?}");

    // With two failing periods, the one earlier in the list is reported.
    let r = sweep_periods(&d, &[5, 0, 10, 0], |x, p| {
        if p == 0 {
            Err(IndicatorError::InvalidParameter { name: "first", value: 0.0, reason: "x" })
        } else {
            Batch::sma(x, p)
        }
    });
    assert!(r.is_err());
    let r = sweep_periods(&d, &[7, 3], |_, p| {
        Err(IndicatorError::InvalidParameter { name: "p", value: p as f64, reason: "x" })
    });
    assert!(format!("{}", r.unwrap_err()).contains("p = 7"));
}

#[test]
fn empty_periods_give_empty_result() {
    let d = data();
    let r = sweep_periods(&d, &[], Batch::sma).unwrap();
    assert!(r.is_empty());
    let r = sweep_periods(&[], &[], Batch::sma).unwrap();
    assert!(r.is_empty());
}

#[test]
fn empty_data_gives_empty_rows_or_error_like_the_single_call() {
    let r = sweep_periods(&[], &[3, 4], Batch::sma);
    let single: Vec<_> = [3usize, 4].iter().map(|&p| Batch::sma(&[], p)).collect();
    match r {
        Ok(rows) => {
            for (row, s) in rows.iter().zip(&single) {
                assert_eq!(row, s.as_ref().unwrap());
            }
        }
        Err(_) => assert!(single[0].is_err()),
    }
}
