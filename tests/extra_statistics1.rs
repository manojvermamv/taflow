//! Statistics indicators ported from mihakralj/pinescript (group 1): streaming = batch,
//! reference values from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, N};
use taflow::statistics::extra::*;
use taflow::{Indicator, ValueIndicator};

const NAN: f64 = f64::NAN;
const TOL: f64 = 1e-9;

/// Streaming equals `batch` bit for bit; non-finite inputs leave the value unchanged; after
/// `reset()` the indicator is empty and gives the same outputs again.
fn value_case<T: ValueIndicator + Clone>(name: &str, ind: T, data: &[f64], batch: &[f64]) {
    let first = run(ind.clone(), |x, i| vec![x.update_raw(data[i])]);
    check(name, &first[0], batch, 0.0);
    let mut used = ind;
    data.iter().for_each(|&x| {
        used.update_raw(x);
    });
    let before = used.value();
    assert_eq!(used.update_raw(f64::NAN).to_bits(), before.to_bits(), "{name}: NaN input changed the value");
    assert_eq!(used.update_raw(f64::INFINITY).to_bits(), before.to_bits(), "{name}: inf input changed the value");
    used.reset();
    assert!(!used.has_inputs() && !used.initialized() && used.value().is_nan(), "{name}: reset");
    let again = run(used, |x, i| vec![x.update_raw(data[i])]);
    check(&format!("{name} after reset"), &again[0], &first[0], 0.0);
}

/// The same for a two-series indicator, through `update(a, b)`.
fn pair_case<T: Indicator + Clone>(name: &str, ind: T, a: &[f64], b: &[f64], batch: &[f64], update: impl Fn(&mut T, f64, f64) -> f64) {
    let first = run(ind.clone(), |x, i| vec![update(x, a[i], b[i])]);
    check(name, &first[0], batch, 0.0);
    let mut used = ind;
    let mut before = NAN;
    for i in 0..N {
        before = update(&mut used, a[i], b[i]);
    }
    assert_eq!(update(&mut used, f64::NAN, 1.0).to_bits(), before.to_bits(), "{name}: NaN input changed the value");
    assert_eq!(update(&mut used, 1.0, f64::INFINITY).to_bits(), before.to_bits(), "{name}: inf input changed the value");
    used.reset();
    assert!(!used.has_inputs() && !used.initialized(), "{name}: reset");
    let again = run(used, |x, i| vec![update(x, a[i], b[i])]);
    check(&format!("{name} after reset"), &again[0], &first[0], 0.0);
}

/// Batch over `with_bad` (input 5 not finite) gives NaN at 5 and otherwise equals batch over
/// the same inputs with input 5 removed.
fn skips_bad(name: &str, with_bad: &[f64], without: &[f64]) {
    assert!(with_bad[5].is_nan(), "{name}: bad input must give NaN");
    let mut kept = with_bad.to_vec();
    kept.remove(5);
    for (i, (a, b)) in kept.iter().zip(without).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{name} [{i}]: skipped input changed the state");
    }
}

/// The first 60 closes with a NaN at 5, and the same closes without input 5.
fn bad_close() -> (Vec<f64>, Vec<f64>) {
    let c = &market().close;
    let mut with = c[..60].to_vec();
    with[5] = f64::NAN;
    let mut without = c[..60].to_vec();
    without.remove(5);
    (with, without)
}

fn hl2() -> Vec<f64> {
    let m = market();
    (0..N).map(|i| (m.high[i] + m.low[i]) / 2.0).collect()
}

/// Single-input checks: streaming = batch, skip of bad input.
fn single<T: ValueIndicator + Clone>(name: &str, ind: T, data: &[f64], batch: impl Fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
    let out = batch(data);
    value_case(name, ind, data, &out);
    let (b, w) = bad_close();
    skips_bad(name, &batch(&b), &batch(&w));
    out
}

#[test]
fn cma() {
    let m = market();
    let out = single("CMA", CMA::default(), &m.close, |d| CMA::compute_slice(d).unwrap());
    // The same reference also holds for the cumulative mean (`cummean`).
    reference("CMA", &out, &[(0, 99.97211632394202), (1, 100.16151963177384), (2, 100.35464606576612), (5, 100.62118526903534), (11, 100.59258441842825), (13, 100.61784187210716), (19, 100.8336131310041), (20, 100.8392336603244), (30, 100.72244681013349), (100, 100.27762516513583), (400, 101.54977154861739), (799, 99.76996230274835)], TOL);
    let h = hl2();
    let other = single("CMA hl2", CMA::new_checked().unwrap(), &h, |d| CMA::compute_slice(d).unwrap());
    reference("CMA hl2", &other, &[(0, 99.78668020124249), (1, 99.97451171189384), (2, 100.13740750669756), (5, 100.49184735101352), (11, 100.557564557792), (13, 100.59245885924474), (19, 100.80901700412937), (20, 100.83948788497902), (30, 100.74978212254932), (100, 100.27640623430423), (400, 101.54962653010833), (799, 99.7764148032199)], TOL);
}

#[test]
fn covariance() {
    let m = market();
    let out = COVARIANCE::compute_pair(&m.close, &m.open, 20).unwrap();
    pair_case("COVARIANCE", COVARIANCE::default(), &m.close, &m.open, &out, |x, a, b| x.update(a, b));
    reference("COVARIANCE", &out, &[(0, NAN), (1, -0.0026406302422401495), (2, 0.04521626876703522), (5, 0.11671763493177423), (11, 0.07545018533346592), (13, 0.06641645612762659), (19, 0.1512120067673095), (20, 0.11870094815458287), (30, 0.12370693695447699), (100, 0.1592416543062427), (400, 0.05760828749589564), (799, 0.07110627133442904)], TOL);
    let other = COVARIANCE::compute_pair(&m.high, &m.volume, 7).unwrap();
    pair_case("COVARIANCE 7", COVARIANCE::new_checked(7).unwrap(), &m.high, &m.volume, &other, |x, a, b| x.update(a, b));
    reference("COVARIANCE 7", &other, &[(0, NAN), (1, -263.3386176371423), (2, -152.05072417281917), (5, 139.0897060764255), (11, -98.57508582022274), (13, -51.85257341817487), (19, 54.42518443771405), (20, 139.95839028252522), (30, -29.869549758790527), (100, -57.754820678324904), (400, 292.33599316177424), (799, 18.8285429996904)], TOL);
    assert!(COVARIANCE::new_checked(1).is_err());
    assert!(COVARIANCE::new_checked(5001).is_err());
    assert!(COVARIANCE::compute_pair(&m.close, &m.open[1..], 20).is_err());
}

#[test]
fn cointegration() {
    let m = market();
    let out = COINTEGRATION::compute_pair(&m.close, &m.open, 20).unwrap();
    pair_case("COINTEGRATION", COINTEGRATION::default(), &m.close, &m.open, &out, |x, a, b| x.update(a, b));
    reference("COINTEGRATION", &out, &[(0, NAN), (1, NAN), (2, -1.4142133055239139), (5, -1.566917369866288), (11, -0.8580234328236653), (13, -0.7491652107747356), (19, -0.8591918648402894), (20, -0.9221110796790102), (30, -1.1129869901140215), (100, -0.9172927280694029), (400, -1.1639191709131465), (799, -1.0053160929232245)], TOL);
    let h = hl2();
    let other = COINTEGRATION::compute_pair(&m.close, &h, 9).unwrap();
    pair_case("COINTEGRATION 9", COINTEGRATION::new_checked(9).unwrap(), &m.close, &h, &other, |x, a, b| x.update(a, b));
    reference("COINTEGRATION 9", &other, &[(0, NAN), (1, NAN), (2, 1.414213562800429), (5, -1.8791246887518829), (11, -0.7322479342334282), (13, -0.8984330578741803), (19, -1.519848797237823), (20, -0.8662113430348106), (30, -1.6611751768266962), (100, -1.1340381439388472), (400, -0.999501693742957), (799, -1.0292392508443198)], TOL);
    assert!(COINTEGRATION::new_checked(1).is_err());
    assert!(COINTEGRATION::new_checked(0).is_err());
    assert!(COINTEGRATION::compute_pair(&m.close, &m.open[1..], 20).is_err());
}

#[test]
fn entropy() {
    let c = &market().close;
    let out = single("ENTROPY", ENTROPY::default(), c, |d| ENTROPY::compute_slice(d, 14).unwrap());
    reference("ENTROPY", &out, &[(0, NAN), (1, 0.6309297535714575), (2, 0.6131471927654584), (5, 0.5885190554114831), (11, 0.543846792142644), (13, 0.5515618752916917), (19, 0.5730640178391189), (20, 0.5730640178391189), (30, 0.5219438834048694), (100, 0.5300597327442644), (400, 0.478939598310015), (799, 0.405243660541404)], TOL);
    let h = hl2();
    let other = single("ENTROPY 5", ENTROPY::new_checked(5).unwrap(), &h, |d| ENTROPY::compute_slice(d, 5).unwrap());
    reference("ENTROPY 5", &other, &[(0, NAN), (1, 0.6309297535714575), (2, 0.6131471927654584), (5, 0.5372435736804817), (11, 0.4114080899322211), (13, 0.3930880481540663), (19, 0.2960523083884894), (20, 0.3534214803660261), (30, 0.3494850021680094), (100, 0.3494850021680094), (400, 0.3494850021680094), (799, 0.28927900303521314)], TOL);
    assert!(ENTROPY::new_checked(0).is_err());
}

#[test]
fn geomean_harmean() {
    let m = market();
    let out = single("GEOMEAN", GEOMEAN::default(), &m.close, |d| GEOMEAN::compute_slice(d, 14).unwrap());
    reference("GEOMEAN", &out, &[(0, 99.97211632394203), (1, 100.16134055279613), (2, 100.35415526532859), (5, 100.62047156726825), (11, 100.59211225803254), (13, 100.61740413880572), (19, 100.92385211651919), (20, 100.93340873631718), (30, 100.70101352452824), (100, 98.78064341802741), (400, 103.78634303955027), (799, 95.79743898765582)], TOL);
    let other = single("GEOMEAN 5", GEOMEAN::new_checked(5).unwrap(), &m.volume, |d| GEOMEAN::compute_slice(d, 5).unwrap());
    reference("GEOMEAN 5", &other, &[(0, 3440.999999999999), (1, 1856.8473281344366), (2, 2042.1287323437389), (5, 2335.43193657979), (11, 3192.8199110062346), (13, 3491.7295981594607), (19, 2389.7541292213277), (20, 3188.3109022270028), (30, 2913.2515828633395), (100, 3676.6137824602006), (400, 3204.3665668465846), (799, 3113.0869594843343)], TOL);
    // Non-positive values take a slot but are left out; a window of them has no value.
    let g = GEOMEAN::compute_slice(&[4.0, -1.0, 1.0, 0.0, 0.0], 2).unwrap();
    reference("GEOMEAN small", &g, &[(0, 4.0), (1, 4.0), (2, 1.0), (3, 1.0)], 1e-12);
    assert!(g[4].is_nan());
    assert!(GEOMEAN::new_checked(0).is_err());

    let out = single("HARMEAN", HARMEAN::default(), &m.close, |d| HARMEAN::compute_slice(d, 14).unwrap());
    reference("HARMEAN", &out, &[(0, 99.97211632394202), (1, 100.16116147413855), (2, 100.3536644830984), (5, 100.61975709516312), (11, 100.59163979634907), (13, 100.61696600156934), (19, 100.92305042164068), (20, 100.93261104687026), (30, 100.70026045512165), (100, 98.77987141306507), (400, 103.78603408182967), (799, 95.79715204018585)], TOL);
    let h = hl2();
    let other = single("HARMEAN 30", HARMEAN::new_checked(30).unwrap(), &h, |d| HARMEAN::compute_slice(d, 30).unwrap());
    reference("HARMEAN 30", &other, &[(0, 99.78668020124249), (1, 99.97415881518256), (2, 100.13664236529007), (5, 100.4900072921797), (11, 100.55642977518079), (13, 100.59140834639715), (19, 100.807118265676), (20, 100.83749537646204), (30, 100.78054649316456), (100, 99.2890637821946), (400, 103.71412440466975), (799, 95.61548325983492)], TOL);
    let hm = HARMEAN::compute_slice(&[2.0, -1.0, 6.0, 0.0, 0.0], 2).unwrap();
    reference("HARMEAN small", &hm, &[(0, 2.0), (1, 2.0), (2, 6.0), (3, 6.0)], 1e-12);
    assert!(hm[4].is_nan());
    assert!(HARMEAN::new_checked(0).is_err());
}

#[test]
fn granger() {
    let m = market();
    let out = GRANGER::compute_pair(&m.close, &m.volume, 20).unwrap();
    pair_case("GRANGER", GRANGER::default(), &m.close, &m.volume, &out, |x, a, b| x.update(a, b));
    reference("GRANGER", &out, &[(0, NAN), (1, NAN), (2, NAN), (5, 2.1968148873278275), (11, 0.7522694100459354), (13, 0.7545839305063149), (19, 0.9437197585060894), (20, 1.0504228744442516), (30, 1.8255264934897197), (100, 1.2220345478255699), (400, 0.9317067942084687), (799, 1.0786791615436273)], TOL);
    let h = hl2();
    let other = GRANGER::compute_pair(&h, &m.open, 6).unwrap();
    pair_case("GRANGER 6", GRANGER::new_checked(6).unwrap(), &h, &m.open, &other, |x, a, b| x.update(a, b));
    reference("GRANGER 6", &other, &[(0, NAN), (1, NAN), (2, NAN), (5, 0.3881152157927119), (11, 0.3226303721121555), (13, 0.2234021014550462), (19, 0.03985428120872229), (20, 0.03894574189228416), (30, 0.10130915656128885), (100, 0.25147110682464935), (400, 0.7125092632253529), (799, 0.7198644689862068)], TOL);
    assert!(GRANGER::new_checked(3).is_err());
    assert!(GRANGER::compute_pair(&m.close, &m.volume[1..], 20).is_err());
}

#[test]
fn hurst() {
    let c = &market().close;
    let out = single("HURST", HURST::default(), c, |d| HURST::compute_slice(d, 100).unwrap());
    reference("HURST", &out, &[(0, NAN), (1, NAN), (2, NAN), (5, NAN), (10, NAN), (11, 2.3617960958041158), (13, 1.9014260215195087), (19, 1.9050218236373273), (20, 0.8807351676554154), (30, 0.7383525916237184), (100, 0.6327442557492639), (400, 0.48681460432273216), (799, 0.52086956323016)], TOL);
    let h = hl2();
    let other = single("HURST 40", HURST::new_checked(40).unwrap(), &h, |d| HURST::compute_slice(d, 40).unwrap());
    reference("HURST 40", &other, &[(0, NAN), (1, NAN), (2, NAN), (5, NAN), (11, 4.2371018858495315), (13, 2.1315566418071725), (19, 1.9327641506004205), (20, 1.2287920775781087), (30, -0.36951826262376125), (100, 0.6159457790408238), (400, 0.5520874794494298), (799, 0.7116206031904826)], TOL);
    assert!(HURST::new_checked(19).is_err());
    assert!(HURST::new_checked(501).is_err());
}

#[test]
fn iqr() {
    let m = market();
    let out = single("IQR", IQR::default(), &m.close, |d| IQR::compute_slice(d, 20).unwrap());
    reference("IQR", &out, &[(0, 0.0), (1, 0.18940330783182446), (2, 0.3843913049043266), (5, 0.5038105968392301), (11, 0.4214611350812021), (13, 0.3955876499925779), (19, 0.5569341786358137), (20, 0.5209300183790191), (30, 0.6420129424983259), (100, 0.5782205479068239), (400, 0.4373631880428803), (799, 0.4764043208266173)], TOL);
    let other = single("IQR 7", IQR::new_checked(7).unwrap(), &m.volume, |d| IQR::compute_slice(d, 7).unwrap());
    reference("IQR 7", &other, &[(0, 0.0), (1, 1219.5), (2, 1219.5), (5, 776.0), (11, 665.5), (13, 536.0), (19, 2464.0), (20, 2865.5), (30, 2486.0), (100, 1306.0), (400, 2458.5), (799, 2019.0)], TOL);
    assert!(IQR::new_checked(1).is_err());
}

#[test]
fn jb() {
    let c = &market().close;
    let out = single("JB", JB::default(), c, |d| JB::compute_slice(d, 20).unwrap());
    reference("JB", &out, &[(0, NAN), (1, NAN), (2, NAN), (5, NAN), (11, NAN), (13, NAN), (18, NAN), (19, 0.6191876500228501), (20, 0.8687934462019907), (30, 1.9650275263501231), (100, 0.9839776927267097), (400, 0.7704502633045492), (799, 1.4415457961565745)], TOL);
    let h = hl2();
    let other = single("JB 50", JB::new_checked(50).unwrap(), &h, |d| JB::compute_slice(d, 50).unwrap());
    reference("JB 50", &other, &[(0, NAN), (1, NAN), (20, NAN), (30, NAN), (48, NAN), (100, 1.5259488600357751), (400, 1.934180901066887), (799, 1.5662043954251716)], TOL);
    assert!(JB::new_checked(9).is_err());
    assert!(JB::new_checked(201).is_err());
}

#[test]
fn kendall() {
    let m = market();
    let out = KENDALL::compute_pair(&m.close, &m.volume, 20).unwrap();
    pair_case("KENDALL", KENDALL::default(), &m.close, &m.volume, &out, |x, a, b| x.update(a, b));
    reference("KENDALL", &out, &[(0, NAN), (1, NAN), (2, NAN), (5, NAN), (11, NAN), (13, NAN), (18, NAN), (19, 0.05789473684210526), (20, 0.11052631578947368), (30, 0.21052631578947367), (100, 0.042105263157894736), (400, 0.21052631578947367), (799, 0.042105263157894736)], TOL);
    let other = KENDALL::compute_pair(&m.high, &m.open, 7).unwrap();
    pair_case("KENDALL 7", KENDALL::new_checked(7).unwrap(), &m.high, &m.open, &other, |x, a, b| x.update(a, b));
    reference("KENDALL 7", &other, &[(0, NAN), (1, NAN), (2, NAN), (5, NAN), (11, 0.5238095238095238), (13, 0.3333333333333333), (19, 0.7142857142857143), (20, 0.5238095238095238), (30, 0.23809523809523808), (100, 0.23809523809523808), (400, 0.42857142857142855), (799, 0.14285714285714285)], TOL);
    assert!(KENDALL::new_checked(1).is_err());
    assert!(KENDALL::new_checked(61).is_err());
    assert!(KENDALL::compute_pair(&m.close, &m.volume[1..], 20).is_err());
}

#[test]
fn kurtosis() {
    let c = &market().close;
    let out = single("KURTOSIS", KURTOSIS::default(), c, |d| KURTOSIS::compute_slice(d, 14).unwrap());
    reference("KURTOSIS", &out, &[(0, NAN), (1, NAN), (2, NAN), (3, -1.2273598418905762), (5, -0.9748398569364851), (11, -0.5987228400838824), (13, -0.3971268866771851), (19, -1.2513343567476456), (20, -1.2223910021056368), (30, -0.6960400082761127), (100, -0.7613048302166896), (400, -0.5506749808198599), (799, -0.6868098722723928)], TOL);
    let h = hl2();
    let other = single("KURTOSIS 30", KURTOSIS::new_checked(30).unwrap(), &h, |d| KURTOSIS::compute_slice(d, 30).unwrap());
    reference("KURTOSIS 30", &other, &[(0, NAN), (1, NAN), (2, NAN), (5, -0.9685989795373637), (11, 0.1445987246621545), (13, 0.5281460489597185), (19, -0.32061333180711493), (20, -0.41579382805139975), (30, -0.7163920929807635), (100, -0.9094028523595976), (400, -0.8214571182964354), (799, -0.7232049285475148)], TOL);
    assert_eq!(KURTOSIS::compute_slice(&[1.0; 6], 4).unwrap()[3..], [0.0, 0.0, 0.0]);
    assert!(KURTOSIS::new_checked(3).is_err());
}

#[test]
fn mode_exact() {
    let m = market();
    // Every close is distinct, so only the first bar has a mode.
    let out = MODE_EXACT::compute_slice(&m.close, 14).unwrap();
    reference("MODE_EXACT", &out, &[(0, 99.97211632394202), (1, NAN), (2, NAN), (5, NAN), (11, NAN), (13, NAN), (19, NAN), (20, NAN), (30, NAN), (100, NAN), (400, NAN), (799, NAN)], TOL);
    let v = &m.volume;
    let other = single("MODE_EXACT 10", MODE_EXACT::new_checked(10).unwrap(), v, |d| MODE_EXACT::compute_slice(d, 10).unwrap());
    reference("MODE_EXACT 10", &other, &[(0, 3441.0), (1, NAN), (2, NAN), (5, 2470.0), (11, 3506.0), (13, 3506.0), (19, 4636.0), (20, 4636.0), (30, 1251.0), (100, 2267.0), (400, 1667.0), (799, 2276.0)], TOL);
    // A tie goes to the most recent of the tied values.
    let t = MODE_EXACT::compute_slice(&[1.0, 2.0, 1.0, 2.0, 3.0], 5).unwrap();
    assert_eq!(t[3..], [2.0, 2.0]);
    assert!(MODE_EXACT::new_checked(0).is_err());
}
