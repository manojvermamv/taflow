//! IIR moving averages ported from mihakralj/pinescript: streaming = batch, reference
//! values from the original JS on the shared test market, and invalid input.

mod common;

use common::{check, market, reference, run};
use taflow::average::iir_extra::*;
use taflow::{BarIndicator, Indicator, ValueIndicator};

#[test]
fn zldema() {
    let m = market();
    let c = &m.close;
    let batch = ZLDEMA::compute_slice(c, 10).unwrap();
    let s = run(ZLDEMA::new_checked(10).unwrap(), |x, i| vec![x.update_raw(c[i])]);
    check("ZLDEMA", &s[0], &batch, 0.0);
    reference(
        "ZLDEMA(10)",
        &batch,
        &[(0, 99.97211632394203), (1, 100.27421459993377), (5, 101.64468259047605), (100, 99.69573384313588), (400, 104.2690688997593), (799, 95.5678956853603)],
        1e-9,
    );
    let b4 = ZLDEMA::compute_slice(c, 4).unwrap();
    reference("ZLDEMA(4)", &b4, &[(0, 99.97211632394202), (3, 100.68546052494183), (799, 95.76663728713211)], 1e-9);

    // Invalid parameters are errors; non-finite input gives NaN in batch and leaves state alone.
    assert!(ZLDEMA::new_checked(0).is_err());
    let mut z = ZLDEMA::new_checked(5).unwrap();
    assert!(!z.initialized());
    z.update_raw(10.0);
    assert_eq!(z.update_raw(f64::NAN), z.value());
    let out = ZLDEMA::compute_slice(&[1.0, f64::NAN, 2.0], 3).unwrap();
    assert!(out[1].is_nan() && out[0].is_finite() && out[2].is_finite());
    z.reset();
    assert!(!z.has_inputs());
}

/// Streaming output over the close (NaN while not initialized).
fn stream<T: ValueIndicator>(ind: &mut T, c: &[f64]) -> Vec<f64> {
    c.iter()
        .map(|&x| {
            ind.update_raw(x);
            if ind.initialized() { ind.value() } else { f64::NAN }
        })
        .collect()
}

/// Shared checks for a single-input indicator: streaming == batch (bit-exact), a
/// non-finite input leaves the state unchanged and gives NaN in batch, and `reset()`
/// returns to the initial state (the same outputs again).
fn common_checks<T: ValueIndicator + Clone>(name: &str, fresh: T, batch: &[f64], slice: impl Fn(&[f64]) -> Vec<f64>) {
    let c = &market().close;
    let mut ind = fresh.clone();
    let first = stream(&mut ind, c);
    check(name, &first, batch, 0.0);

    let before = ind.value();
    assert_eq!(ind.update_raw(f64::NAN).to_bits(), before.to_bits(), "{name}: NaN changed the value");
    assert_eq!(ind.update_raw(f64::INFINITY).to_bits(), before.to_bits(), "{name}: inf changed the value");
    let mut cont = fresh.clone();
    stream(&mut cont, c);
    assert_eq!(ind.update_raw(101.0).to_bits(), cont.update_raw(101.0).to_bits(), "{name}: NaN changed the state");

    let gappy = slice(&[100.0, f64::NAN, 101.0, 102.0, 101.5]);
    let clean = slice(&[100.0, 101.0, 102.0, 101.5]);
    assert!(gappy[1].is_nan(), "{name}: batch NaN input");
    for (g, cl) in [gappy[0], gappy[2], gappy[3], gappy[4]].iter().zip(&clean) {
        assert_eq!(g.to_bits(), cl.to_bits(), "{name}: batch gap changed the state");
    }

    ind.reset();
    assert!(!ind.has_inputs() && !ind.initialized() && ind.value().is_nan(), "{name}: reset");
    let again = stream(&mut ind, c);
    check(&format!("{name} after reset"), &again, &first, 0.0);
}

#[test]
fn adxvma() {
    let m = market();
    let bars = m.bars();
    let batch = ADXVMA::compute_bars(&bars, 14).unwrap();
    let mut ind = ADXVMA::new_checked(14).unwrap();
    let s = run(ind.clone(), |x, i| {
        x.update_bar(&bars[i]);
        vec![x.value()]
    });
    check("ADXVMA", &s[0], &batch, 0.0);
    reference(
        "ADXVMA(14)",
        &batch,
        &[(0, 99.97211632394202), (1, 100.16853456910094), (2, 100.56406241158285), (13, 100.75265166612687), (100, 99.06612468108226), (400, 103.91627931415464), (799, 95.72439830881402)],
        1e-9,
    );
    let b5 = ADXVMA::compute_bars(&bars, 5).unwrap();
    reference("ADXVMA(5)", &b5, &[(0, 99.97211632394202), (4, 100.92664959700494), (799, 95.73326131853219)], 1e-9);

    assert!(ADXVMA::new_checked(0).is_err());
    assert!(!ind.initialized());
    ind.update_hlc(10.5, 9.5, 10.0);
    assert!(ind.initialized() && ind.adx().is_finite());
    let v = ind.value();
    assert_eq!(ind.update_hlc(f64::NAN, 9.0, 10.0), v);
    let mut gap = bars[..5].to_vec();
    gap[2].close = f64::NAN;
    let out = ADXVMA::compute_bars(&gap, 14).unwrap();
    assert!(out[2].is_nan() && out[3].is_finite());
    ind.reset();
    assert!(!ind.has_inputs() && ind.value().is_nan());
    let again = run(ind, |x, i| {
        x.update_bar(&bars[i]);
        vec![x.value()]
    });
    check("ADXVMA after reset", &again[0], &batch, 0.0);
}

#[test]
fn ahrens() {
    let c = &market().close;
    let batch = AHRENS::compute_slice(c, 9).unwrap();
    common_checks("AHRENS", AHRENS::new_checked(9).unwrap(), &batch, |d| AHRENS::compute_slice(d, 9).unwrap());
    reference(
        "AHRENS(9)",
        &batch,
        &[(0, 99.97211632394202), (1, 99.99316113592333), (8, 100.26176468489372), (9, 100.2786244948438), (100, 98.78945281569385), (400, 103.88446702409885), (799, 95.77316474127993)],
        1e-9,
    );
    let b4 = AHRENS::compute_slice(c, 4).unwrap();
    reference("AHRENS(4)", &b4, &[(0, 99.97211632394202), (4, 100.39543702193802), (799, 95.71062147197938)], 1e-9);
    assert!(AHRENS::new_checked(0).is_err());
}

#[test]
fn coral() {
    let c = &market().close;
    let batch = CORAL::compute_slice(c, 21, 0.4).unwrap();
    common_checks("CORAL", CORAL::default(), &batch, |d| CORAL::compute_slice(d, 21, 0.4).unwrap());
    reference(
        "CORAL(21, 0.4)",
        &batch,
        &[(0, 1.097087696284686), (1, 3.706827974858359), (5, 26.83938142878722), (100, 98.83415274854835), (400, 103.81815463556964), (799, 95.70028672848605)],
        1e-9,
    );
    let b2 = CORAL::compute_slice(c, 10, 0.7).unwrap();
    reference("CORAL(10, 0.7)", &b2, &[(0, 9.5295122575724), (3, 65.30228472103374), (799, 95.77190643648584)], 1e-9);
    assert!(CORAL::new_checked(0, 0.4).is_err());
    assert!(CORAL::new_checked(21, -0.1).is_err());
    assert!(CORAL::new_checked(21, 1.1).is_err());
    assert!(CORAL::new_checked(21, f64::NAN).is_err());
}

#[test]
fn decycler2() {
    let c = &market().close;
    let batch = DECYCLER2::compute_slice(c, 60).unwrap();
    common_checks("DECYCLER2", DECYCLER2::new_checked(60).unwrap(), &batch, |d| DECYCLER2::compute_slice(d, 60).unwrap());
    reference(
        "DECYCLER2(60)",
        &batch,
        &[(0, 99.97211632394202), (1, 100.35092293960565), (2, 100.73051308761654), (3, 101.07378272399619), (100, 98.7201538747727), (400, 103.9441609724999), (799, 95.65147964972792)],
        1e-9,
    );
    let b2 = DECYCLER2::compute_slice(c, 20).unwrap();
    reference("DECYCLER2(20)", &b2, &[(0, 99.97211632394202), (2, 100.73185829663599), (799, 95.74794126263622)], 1e-9);
    assert!(DECYCLER2::new_checked(0).is_err());
}

#[test]
fn dsma() {
    let c = &market().close;
    let batch = DSMA::compute_slice(c, 25, 0.9).unwrap();
    common_checks("DSMA", DSMA::default(), &batch, |d| DSMA::compute_slice(d, 25, 0.9).unwrap());
    reference(
        "DSMA(25, 0.9)",
        &batch,
        &[(0, 99.97211632394202), (1, 100.31304227803929), (2, 100.68283763574696), (30, 100.54216434099462), (100, 98.9195770781319), (400, 103.81670206758817), (799, 95.78780678893739)],
        1e-9,
    );
    let b2 = DSMA::compute_slice(c, 10, 0.5).unwrap();
    reference("DSMA(10, 0.5)", &b2, &[(0, 99.97211632394202), (2, 100.62038619365507), (799, 95.74313052531328)], 1e-9);
    assert!(DSMA::new_checked(1, 0.9).is_err());
    assert!(DSMA::new_checked(25, 0.0).is_err());
    assert!(DSMA::new_checked(25, 0.95).is_err());
    assert!(DSMA::new_checked(25, f64::NAN).is_err());
}

#[test]
fn gdema() {
    let c = &market().close;
    let batch = GDEMA::compute_slice(c, 10, 1.0).unwrap();
    common_checks("GDEMA", GDEMA::default(), &batch, |d| GDEMA::compute_slice(d, 10, 1.0).unwrap());
    reference(
        "GDEMA(10, 1)",
        &batch,
        &[(0, 99.97211632394203), (1, 100.27421459993377), (5, 100.99781994158747), (100, 99.1236065885558), (400, 103.98926573200166), (799, 95.75973538670011)],
        1e-9,
    );
    let b2 = GDEMA::compute_slice(c, 7, 2.2).unwrap();
    reference("GDEMA(7, 2.2)", &b2, &[(0, 99.97211632394203), (3, 100.8342091956018), (799, 95.7106554051824)], 1e-9);
    assert!(GDEMA::new_checked(0, 1.0).is_err());
    assert!(GDEMA::new_checked(10, -0.5).is_err());
    assert!(GDEMA::new_checked(10, 3.5).is_err());
    assert!(GDEMA::new_checked(10, f64::NAN).is_err());
}

#[test]
fn hema() {
    let c = &market().close;
    let batch = HEMA::compute_slice(c, 10).unwrap();
    common_checks("HEMA", HEMA::new_checked(10).unwrap(), &batch, |d| HEMA::compute_slice(d, 10).unwrap());
    reference(
        "HEMA(10)",
        &batch,
        &[(0, 99.972116323942), (1, 100.17167410396458), (5, 100.8792602051621), (100, 99.24600035216429), (400, 104.03367851140639), (799, 95.72268090422286)],
        1e-9,
    );
    let b2 = HEMA::compute_slice(c, 5).unwrap();
    reference("HEMA(5)", &b2, &[(0, 99.97211632394199), (3, 100.6365147816852), (799, 95.74126088329287)], 1e-9);
    assert!(HEMA::new_checked(0).is_err());
    assert!(HEMA::new_checked(1).is_err());
}

#[test]
fn holt() {
    let c = &market().close;
    let batch = HOLT::compute_slice(c, 10, 0.0).unwrap();
    common_checks("HOLT", HOLT::default(), &batch, |d| HOLT::compute_slice(d, 10, 0.0).unwrap());
    reference(
        "HOLT(10, 0)",
        &batch,
        &[(0, 99.97211632394202), (1, 100.0535127868119), (2, 100.21373812799423), (100, 98.85700584269014), (400, 103.88187492715444), (799, 95.92765200688237)],
        1e-9,
    );
    let b2 = HOLT::compute_slice(c, 6, 0.3).unwrap();
    reference("HOLT(6, 0.3)", &b2, &[(0, 99.97211632394202), (2, 100.37857303756441), (799, 95.67300617509166)], 1e-9);
    assert!(HOLT::new_checked(0, 0.0).is_err());
    assert!(HOLT::new_checked(10, -0.1).is_err());
    assert!(HOLT::new_checked(10, 1.5).is_err());
    assert!(HOLT::new_checked(10, f64::NAN).is_err());
    let mut h = HOLT::default();
    h.update_raw(10.0);
    h.update_raw(11.0);
    assert!((h.level() + h.trend() - h.value()).abs() < 1e-12);
}

#[test]
fn htit() {
    let c = &market().close;
    let batch = HTIT::compute_slice(c).unwrap();
    common_checks("HTIT", HTIT::default(), &batch, |d| HTIT::compute_slice(d).unwrap());
    reference(
        "HTIT",
        &batch,
        &[(0, f64::NAN), (17, f64::NAN), (18, 101.33889117657635), (19, 101.37365077919581), (25, 100.4761985039993), (100, 99.22796247349747), (400, 104.02330782421994), (799, 95.64034455010743)],
        1e-9,
    );
    // HTIT has no parameters, so there is no invalid setting; the short series stays NaN.
    assert!(HTIT::compute_slice(&[1.0; 10]).unwrap().iter().all(|v| v.is_nan()));
    let h = HTIT::new_checked().unwrap();
    assert_eq!(h.period_estimate(), 10.0);
}

#[test]
fn hwma() {
    let c = &market().close;
    let batch = HWMA::compute_slice(c, 10).unwrap();
    common_checks("HWMA", HWMA::new_checked(10).unwrap(), &batch, |d| HWMA::compute_slice(d, 10).unwrap());
    reference(
        "HWMA(10)",
        &batch,
        &[(0, 99.97211632394202), (1, 100.04822201672535), (2, 100.19527144956916), (100, 98.57700541049455), (400, 103.79361594543106), (799, 95.69282434446116)],
        1e-9,
    );
    let b2 = HWMA::compute_slice(c, 4).unwrap();
    reference("HWMA(4)", &b2, &[(0, 99.97211632394202), (2, 100.51151404449675), (799, 95.40975288127898)], 1e-9);
    assert!(HWMA::new_checked(0).is_err());
}

#[test]
fn jma() {
    let c = &market().close;
    let batch = JMA::compute_slice(c, 10, 0.0, 0.45).unwrap();
    common_checks("JMA", JMA::default(), &batch, |d| JMA::compute_slice(d, 10, 0.0, 0.45).unwrap());
    reference(
        "JMA(10, 0, 0.45)",
        &batch,
        &[(0, 99.97211632394202), (1, 99.9995426598497), (2, 100.3706558132074), (11, 100.42658142579936), (100, 99.1193424939462), (400, 103.85968275876598), (799, 95.79232584718875)],
        1e-9,
    );
    let b2 = JMA::compute_slice(c, 20, 50.0, 0.8).unwrap();
    reference("JMA(20, 50, 0.8)", &b2, &[(0, 99.97211632394202), (2, 100.0370925701682), (799, 95.54520116809441)], 1e-9);
    assert!(JMA::new_checked(0, 0.0, 0.45).is_err());
    assert!(JMA::new_checked(10, -101.0, 0.45).is_err());
    assert!(JMA::new_checked(10, 101.0, 0.45).is_err());
    assert!(JMA::new_checked(10, 0.0, 0.05).is_err());
    assert!(JMA::new_checked(10, 0.0, 1.5).is_err());
    assert!(JMA::new_checked(10, f64::NAN, 0.45).is_err());
    assert!(JMA::new_checked(10, 0.0, f64::NAN).is_err());
}

#[test]
fn lema() {
    let c = &market().close;
    let batch = LEMA::compute_slice(c, 14).unwrap();
    common_checks("LEMA", LEMA::new_checked(14).unwrap(), &batch, |d| LEMA::compute_slice(d, 14).unwrap());
    reference(
        "LEMA(14)",
        &batch,
        &[(0, 99.97211632394202), (1, 100.26926692168836), (5, 100.97398934521898), (100, 98.94214411029276), (400, 103.96556015630739), (799, 95.7676153156077)],
        1e-9,
    );
    let b2 = LEMA::compute_slice(c, 5).unwrap();
    reference("LEMA(5)", &b2, &[(0, 99.97211632394202), (3, 100.65236142096907), (799, 95.71116313499319)], 1e-9);
    assert!(LEMA::new_checked(0).is_err());
}

#[test]
fn vidya_sd() {
    let c = &market().close;
    let batch = VIDYA_SD::compute_slice(c, 10, 0).unwrap();
    common_checks("VIDYA_SD", VIDYA_SD::default(), &batch, |d| VIDYA_SD::compute_slice(d, 10, 0).unwrap());
    reference(
        "VIDYA_SD(10, 0)",
        &batch,
        &[(0, 99.97211632394202), (1, 100.04099025406268), (5, 100.4698038966433), (12, 100.49927298456278), (100, 99.04727978209826), (400, 103.8398006150656), (799, 95.71903757629039)],
        1e-9,
    );
    let b2 = VIDYA_SD::compute_slice(c, 8, 20).unwrap();
    reference("VIDYA_SD(8, 20)", &b2, &[(0, 99.97211632394202), (3, 100.29366104148212), (799, 95.74516559424805)], 1e-9);
    assert!(VIDYA_SD::new_checked(0, 0).is_err());
    assert!(VIDYA_SD::new_checked(10, 100_001).is_err());
}
