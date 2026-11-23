//! FIR moving averages and forecasts ported from mihakralj/pinescript: streaming = batch,
//! reference values from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run};
use taflow::average::fir_extra::*;
use taflow::{BarIndicator, Indicator, ValueIndicator};

const NAN: f64 = f64::NAN;

/// Streaming == batch (bit-exact) for a single-input indicator, and `reset` gives the same
/// outputs again.
fn stream_batch<T: ValueIndicator + Clone>(name: &str, ind: T, batch: &[f64]) {
    let m = market();
    let c = &m.close;
    let s = run(ind.clone(), |x, i| vec![x.update_raw(c[i])]);
    check(name, &s[0], batch, 0.0);
    let mut again = ind;
    for &x in c.iter() {
        again.update_raw(x);
    }
    again.reset();
    assert!(!again.has_inputs(), "{name}: reset");
    let s2 = run(again, |x, i| vec![x.update_raw(c[i])]);
    check(&format!("{name} after reset"), &s2[0], &s[0], 0.0);
}

/// Non-finite input gives NaN in batch and leaves the streaming state unchanged.
fn non_finite<T: ValueIndicator>(mut ind: T, batch: impl Fn(&[f64]) -> Vec<f64>) {
    ind.update_raw(10.0);
    ind.update_raw(11.0);
    let v = ind.value();
    assert_eq!(ind.update_raw(f64::NAN).to_bits(), v.to_bits());
    assert_eq!(ind.update_raw(f64::INFINITY).to_bits(), v.to_bits());
    let out = batch(&[10.0, 11.0, f64::NAN, 12.0, 13.0]);
    assert!(out[2].is_nan() && out[3].is_finite() && out[4].is_finite());
}

#[test]
fn crma() {
    let c = market().close;
    let b = CRMA::compute_slice(&c, 14).unwrap();
    stream_batch("CRMA", CRMA::new_checked(14).unwrap(), &b);
    reference(
        "CRMA(14)",
        &b,
        &[(0, 99.97211632394202), (1, 100.35092293960565), (3, 100.59197090366922), (5, 101.12038167930884), (100, 99.48228761882706), (400, 104.1666261818838), (799, 95.7491486713344)],
        1e-9,
    );
    let b6 = CRMA::compute_slice(&c, 6).unwrap();
    reference("CRMA(6)", &b6, &[(0, 99.97211632394202), (2, 100.74089893375069), (3, 100.59197090366922), (4, 100.94989969281136), (5, 101.12038167930884), (799, 95.79639897008397)], 1e-9);
    assert!(CRMA::new_checked(3).is_err() && CRMA::new_checked(0).is_err());
    non_finite(CRMA::new_checked(4).unwrap(), |d| CRMA::compute_slice(d, 4).unwrap());
}

#[test]
fn dwma() {
    let c = market().close;
    let b = DWMA::compute_slice(&c, 10).unwrap();
    stream_batch("DWMA", DWMA::new_checked(10).unwrap(), &b);
    reference(
        "DWMA(10)",
        &b,
        &[(0, 99.97211632394202), (1, 100.14047481979253), (3, 100.39755710092132), (5, 100.57756721032631), (100, 98.7616883773994), (400, 103.76916091788914), (799, 95.81867775938096)],
        1e-9,
    );
    let b4 = DWMA::compute_slice(&c, 4).unwrap();
    reference("DWMA(4)", &b4, &[(0, 99.97211632394202), (1, 100.14047481979253), (3, 100.39755710092132), (799, 95.67033450027232)], 1e-9);
    assert!(DWMA::new_checked(0).is_err());
    non_finite(DWMA::new_checked(3).unwrap(), |d| DWMA::compute_slice(d, 3).unwrap());
}

#[test]
fn ilrs() {
    let c = market().close;
    let b = ILRS::compute_slice(&c, 14).unwrap();
    stream_batch("ILRS", ILRS::new_checked(14).unwrap(), &b);
    reference(
        "ILRS(14)",
        &b,
        &[(0, 99.97211632394202), (1, 100.35092293960564), (3, 100.9602682178426), (5, 101.39448897015865), (100, 99.8594264498967), (400, 104.88133966186425), (799, 96.98665849358252)],
        1e-9,
    );
    let b5 = ILRS::compute_slice(&c, 5).unwrap();
    reference("ILRS(5)", &b5, &[(0, 99.97211632394202), (1, 100.35092293960564), (4, 101.18455529453335), (799, 96.16573071117091)], 1e-9);
    assert!(ILRS::new_checked(1).is_err() && ILRS::new_checked(0).is_err());
    non_finite(ILRS::new_checked(3).unwrap(), |d| ILRS::compute_slice(d, 3).unwrap());
}

#[test]
fn nlma() {
    let c = market().close;
    let b = NLMA::compute_slice(&c, 14).unwrap();
    stream_batch("NLMA", NLMA::new_checked(14).unwrap(), &b);
    reference(
        "NLMA(14)",
        &b,
        &[(0, 99.97211632394202), (1, 100.35092293960565), (67, 99.85531045892404), (68, 99.97858910995907), (69, 99.88576516040366), (400, 104.05169070949393), (799, 95.615391215894)],
        1e-9,
    );
    let b3 = NLMA::compute_slice(&c, 3).unwrap();
    reference("NLMA(3)", &b3, &[(0, 99.97211632394202), (13, 100.92722681831825), (14, 101.34280518768642), (15, 101.063292329219), (799, 95.75231113180811)], 1e-9);
    assert!(NLMA::new_checked(1).is_err() && NLMA::new_checked(201).is_err());
    non_finite(NLMA::new_checked(2).unwrap(), |d| NLMA::compute_slice(d, 2).unwrap());
}

#[test]
fn nyqma() {
    let c = market().close;
    let b = NYQMA::compute_slice(&c, 89, 21).unwrap();
    stream_batch("NYQMA", NYQMA::default(), &b);
    reference(
        "NYQMA(89, 21)",
        &b,
        &[(0, 99.97211632394202), (1, 100.2506506001653), (3, 100.56626073809537), (5, 100.86362733043384), (100, 99.81503254437216), (400, 103.5072598326885), (799, 95.81926821674513)],
        1e-9,
    );
    let b2 = NYQMA::compute_slice(&c, 20, 7).unwrap();
    reference("NYQMA(20, 7)", &b2, &[(0, 99.972116323942), (1, 100.26998135506213), (19, 101.04767828217794), (799, 95.75489625299286)], 1e-9);
    assert!(NYQMA::new_checked(2, 1).is_err());
    assert!(NYQMA::new_checked(20, 11).is_err());
    assert!(NYQMA::new_checked(20, 0).is_err());
    non_finite(NYQMA::new_checked(5, 2).unwrap(), |d| NYQMA::compute_slice(d, 5, 2).unwrap());
}

#[test]
fn pma() {
    let c = market().close;
    let (p, t) = PMA::compute_slice(&c, 7).unwrap();
    let s = run(PMA::new_checked(7).unwrap(), |x, i| {
        x.update_raw(c[i]);
        vec![x.value(), x.trigger()]
    });
    check("PMA", &s[0], &p, 0.0);
    check("PMA trigger", &s[1], &t, 0.0);
    stream_batch("PMA", PMA::new_checked(7).unwrap(), &p);
    reference(
        "PMA(7)",
        &p,
        &[(0, 99.97211632394202), (1, 100.30883331564303), (3, 100.65535142289514), (5, 101.01469278711984), (100, 99.43478288571113), (400, 104.12820313717464), (799, 95.64739836851578)],
        1e-9,
    );
    reference(
        "PMA(7) trigger",
        &t,
        &[(0, 99.97211632394202), (1, 100.25271381702619), (3, 100.56941998223719), (5, 100.86898426152199), (100, 99.25892345482775), (400, 104.02658845590516), (799, 95.69299851128817)],
        1e-9,
    );
    let (p12, t12) = PMA::compute_slice(&c, 12).unwrap();
    reference("PMA(12)", &p12, &[(0, 99.97211632394202), (1, 100.30883331564303), (11, 100.54993940201055), (799, 95.77632257402882)], 1e-9);
    reference("PMA(12) trigger", &t12, &[(0, 99.97211632394202), (1, 100.25271381702619), (11, 100.58802511946276), (799, 95.7802108511385)], 1e-9);
    assert!(PMA::new_checked(0).is_err());
    non_finite(PMA::new_checked(3).unwrap(), |d| PMA::compute_slice(d, 3).unwrap().0);
}

#[test]
fn qrma() {
    let c = market().close;
    let b = QRMA::compute_slice(&c, 14).unwrap();
    stream_batch("QRMA", QRMA::new_checked(14).unwrap(), &b);
    reference(
        "QRMA(14)",
        &b,
        &[(0, 99.97211632394202), (1, 100.35092293960565), (12, 100.62915570967311), (13, 100.4988217516007), (100, 99.5351697725041), (799, 95.54631138011638)],
        1e-9,
    );
    let b5 = QRMA::compute_slice(&c, 5).unwrap();
    reference("QRMA(5)", &b5, &[(0, 99.97211632394202), (3, 100.59197090366924), (4, 100.89801814548063), (799, 95.82356338849308)], 1e-9);
    assert!(QRMA::new_checked(2).is_err());
    non_finite(QRMA::new_checked(3).unwrap(), |d| QRMA::compute_slice(d, 3).unwrap());
}

#[test]
fn rain() {
    let c = market().close;
    let b = RAIN::compute_slice(&c, 2).unwrap();
    stream_batch("RAIN", RAIN::new_checked(2).unwrap(), &b);
    reference(
        "RAIN(2)",
        &b,
        &[(0, 99.97211632394199), (1, 100.04904292133192), (3, 100.41955243060015), (5, 100.75962908702779), (100, 99.16334386380802), (400, 103.97982369050199), (799, 95.71687963612433)],
        1e-9,
    );
    let b5 = RAIN::compute_slice(&c, 5).unwrap();
    reference("RAIN(5)", &b5, &[(0, 99.97211632394199), (1, 100.04904292133192), (4, 100.21232467369434), (799, 95.6955116733774)], 1e-9);
    assert!(RAIN::new_checked(0).is_err());
    non_finite(RAIN::new_checked(2).unwrap(), |d| RAIN::compute_slice(d, 2).unwrap());
}

#[test]
fn rwma() {
    let m = market();
    let bars = m.bars();
    let b = RWMA::compute_bars(&bars, 14).unwrap();
    let s = run(RWMA::new_checked(14).unwrap(), |x, i| {
        x.update_bar(&m.bar(i));
        vec![x.value()]
    });
    check("RWMA", &s[0], &b, 0.0);
    reference(
        "RWMA(14)",
        &b,
        &[(0, 99.97211632394202), (1, 100.35092293960565), (12, 100.62915570967311), (13, 100.63830604052302), (100, 98.77839396896104), (799, 95.80036229783792)],
        1e-9,
    );
    let b5 = RWMA::compute_bars(&bars, 5).unwrap();
    reference("RWMA(5)", &b5, &[(0, 99.97211632394202), (3, 100.59197090366924), (4, 100.57704636548831), (799, 95.68218113596168)], 1e-9);
    assert!(RWMA::new_checked(0).is_err());

    // Reset gives the same outputs again; a bar with a non-finite field is skipped.
    let mut r = RWMA::new_checked(14).unwrap();
    bars.iter().for_each(|x| r.update_bar(x));
    r.reset();
    assert!(!r.has_inputs());
    let s2 = run(r, |x, i| {
        x.update_bar(&m.bar(i));
        vec![x.value()]
    });
    check("RWMA after reset", &s2[0], &s[0], 0.0);
    let mut bad = bars[..20].to_vec();
    bad[5].low = f64::NAN;
    let out = RWMA::compute_bars(&bad, 3).unwrap();
    assert!(out[5].is_nan() && out[6].is_finite());
}

#[test]
fn sgma() {
    let c = market().close;
    let b = SGMA::compute_slice(&c, 9, 2).unwrap();
    stream_batch("SGMA", SGMA::default(), &b);
    reference(
        "SGMA(9, 2)",
        &b,
        &[(0, 99.97211632394202), (1, 100.35092293960565), (2, 100.35092293960565), (4, 100.6021138545707), (8, 100.87461965635092), (100, 98.94378245819587), (799, 95.75725841308545)],
        1e-9,
    );
    let b2 = SGMA::compute_slice(&c, 11, 3).unwrap();
    reference("SGMA(11, 3)", &b2, &[(0, 99.97211632394202), (1, 100.35092293960565), (10, 100.74999167628054), (799, 95.84180148972231)], 1e-9);
    assert!(SGMA::new_checked(8, 2).is_err());
    assert!(SGMA::new_checked(1, 0).is_err());
    assert!(SGMA::new_checked(9, 5).is_err());
    assert!(SGMA::new_checked(3, 3).is_err());
    non_finite(SGMA::new_checked(5, 2).unwrap(), |d| SGMA::compute_slice(d, 5, 2).unwrap());
}

#[test]
fn afirma() {
    let c = market().close;
    let b = AFIRMA::compute_slice(&c, 20, 4, false).unwrap();
    stream_batch("AFIRMA", AFIRMA::default(), &b);
    reference(
        "AFIRMA(20, 4)",
        &b,
        &[(0, 99.97211632394202), (1, 99.97213905097534), (3, 100.35262570449503), (5, 100.59670352024366), (100, 98.62242968777045), (400, 103.75597411972306), (799, 95.79761103970596)],
        1e-9,
    );
    let b2 = AFIRMA::compute_slice(&c, 15, 2, true).unwrap();
    stream_batch("AFIRMA ls", AFIRMA::new_checked(15, 2, true).unwrap(), &b2);
    reference("AFIRMA(15, 2, ls)", &b2, &[(0, 99.97211632394202), (1, 100.0303874214666), (2, 100.23813853805186), (5, 100.62118526903534), (799, 95.7602892500262)], 1e-9);
    assert!(AFIRMA::new_checked(0, 4, false).is_err());
    assert!(AFIRMA::new_checked(20, 0, false).is_err());
    assert!(AFIRMA::new_checked(20, 5, false).is_err());
    non_finite(AFIRMA::new_checked(5, 4, true).unwrap(), |d| AFIRMA::compute_slice(d, 5, 4, true).unwrap());
}

#[test]
fn hmar() {
    let c = market().close;
    let b = HMAR::compute_slice(&c, 10).unwrap();
    stream_batch("HMAR", HMAR::new_checked(10).unwrap(), &b);
    reference(
        "HMAR(10)",
        &b,
        &[(0, 99.97211632394202), (1, 100.14047481979253), (3, 100.4615949758185), (5, 100.78088929590808), (100, 99.34937745555415), (400, 104.13686223605775), (799, 95.58579742953539)],
        1e-9,
    );
    let b14 = HMAR::compute_slice(&c, 14).unwrap();
    reference("HMAR(14)", &b14, &[(0, 99.97211632394202), (1, 100.14047481979253), (13, 100.50219508120922), (799, 95.6700935931068)], 1e-9);
    assert!(HMAR::new_checked(0).is_err());
    non_finite(HMAR::new_checked(4).unwrap(), |d| HMAR::compute_slice(d, 4).unwrap());
}

#[test]
fn hendx() {
    let c = market().close;
    let b = HENDX::compute_slice(&c, 7).unwrap();
    stream_batch("HENDX", HENDX::new_checked(7).unwrap(), &b);
    reference("HENDX(7)", &b, &[(0, 99.97211632394202), (5, 101.09817478788027), (6, 100.78634549038563), (100, 99.00556439979955), (799, 95.59266760212066)], 1e-9);
    let b13 = HENDX::compute_slice(&c, 13).unwrap();
    reference("HENDX(13)", &b13, &[(0, 99.97211632394202), (11, 100.55950868065365), (12, 100.85547079765614), (799, 95.93962718782623)], 1e-9);
    assert!(HENDX::new_checked(3).is_err() && HENDX::new_checked(8).is_err());
    non_finite(HENDX::new_checked(5).unwrap(), |d| HENDX::compute_slice(d, 5).unwrap());
}

#[test]
fn parzenw() {
    let c = market().close;
    let b = PARZENW::compute_slice(&c, 14).unwrap();
    stream_batch("PARZENW", PARZENW::new_checked(14).unwrap(), &b);
    reference("PARZENW(14)", &b, &[(0, 99.97211632394202), (12, 100.62915570967311), (13, 100.75523089067484), (100, 98.56771273424486), (799, 95.93342439103496)], 1e-9);
    let b9 = PARZENW::compute_slice(&c, 9).unwrap();
    reference("PARZENW(9)", &b9, &[(0, 99.97211632394202), (7, 100.73791205694407), (8, 100.87051606623979), (799, 95.76818274073231)], 1e-9);
    assert!(PARZENW::new_checked(2).is_err());
    non_finite(PARZENW::new_checked(3).unwrap(), |d| PARZENW::compute_slice(d, 3).unwrap());
}

#[test]
fn mlp() {
    let m = market();
    let bars = m.bars();
    let b = MLP::compute_bars(&bars).unwrap();
    let s = run(MLP::default(), |x, i| {
        x.update_bar(&m.bar(i));
        vec![if x.initialized() { x.value() } else { NAN }]
    });
    check("MLP", &s[0], &b, 0.0);
    // The original draws the value made on bar t at bar t, but only once bar t + 5 exists
    // (its loop runs 5 bars behind), so its last 5 bars are empty; here they have values.
    reference(
        "MLP",
        &b,
        &[(0, NAN), (1, NAN), (120, NAN), (121, 99.92579651643295), (122, 100.13250691267476), (400, 104.43707634787134), (794, 96.33944981657105)],
        1e-9,
    );
    // Reference from the original run on 805 bars (the first 800 are this market).
    reference("MLP last bar", &b, &[(799, 96.12600876606837)], 1e-9);

    let mut r = MLP::new_checked().unwrap();
    bars.iter().for_each(|x| r.update_bar(x));
    r.reset();
    assert!(!r.has_inputs() && !r.initialized());
    let s2 = run(r, |x, i| {
        x.update_bar(&m.bar(i));
        vec![if x.initialized() { x.value() } else { NAN }]
    });
    check("MLP after reset", &s2[0], &s[0], 0.0);
    let mut bad = bars.clone();
    bad[300].close = f64::NAN;
    let out = MLP::compute_bars(&bad).unwrap();
    assert!(out[300].is_nan() && out[301].is_finite());
}
