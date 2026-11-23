//! Numeric transforms, distributions, pivots, reversal signals and Heikin-Ashi candles
//! ported from mihakralj/pinescript: streaming = batch, reference values from the original JS
//! on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, N};
use taflow::helpers::extra::*;
use taflow::numerics::extra::*;
use taflow::reversals::extra::*;
use taflow::{Bar, BarIndicator, ValueIndicator};

const NAN: f64 = f64::NAN;
const TOL: f64 = 1e-9;

/// A single-source indicator: streaming equals batch bit for bit; a non-finite input leaves
/// the state unchanged; `reset()` gives the same outputs again; a NaN input in the batch gives
/// NaN there and is skipped.
fn case<T: ValueIndicator + Clone>(name: &str, ind: T, data: &[f64], batch: &[f64], slice: impl Fn(&[f64]) -> Vec<f64>) {
    let first = run(ind.clone(), |x, i| {
        x.update_raw(data[i]);
        vec![if x.initialized() { x.value() } else { NAN }]
    });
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
    let again = run(used, |x, i| {
        x.update_raw(data[i]);
        vec![if x.initialized() { x.value() } else { NAN }]
    });
    check(&format!("{name} after reset"), &again[0], &first[0], 0.0);
    let mut bad = data[..150].to_vec();
    bad[5] = f64::NAN;
    let mut without = bad.clone();
    without.remove(5);
    let mut with_bad = slice(&bad);
    let clean = slice(&without);
    assert!(with_bad[5].is_nan(), "{name}: bad input must give NaN");
    with_bad.remove(5);
    for (i, (x, y)) in with_bad.iter().zip(&clean).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{name} [{i}]: skipped input changed the state");
    }
}

/// Bit-for-bit equality, NaN included.
fn same(name: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{name}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()), "{name} [{i}]: {x} vs {y}");
    }
}

/// A bar indicator: streaming outputs (`outs`) equal the batch columns bit for bit; a bar with
/// a NaN price leaves the state unchanged; `reset()` gives the same outputs again; in the batch
/// that bar gives NaN everywhere and is skipped.
fn bar_case<T: BarIndicator + Clone>(
    name: &str,
    ind: T,
    bars: &[Bar],
    outs: impl Fn(&T) -> Vec<f64>,
    batch: impl Fn(&[Bar]) -> Vec<Vec<f64>>,
) {
    let cols = batch(bars);
    let first = run(ind.clone(), |x, i| {
        x.update_bar(&bars[i]);
        outs(x)
    });
    assert_eq!(first.len(), cols.len(), "{name}: output count");
    for (k, (s, b)) in first.iter().zip(&cols).enumerate() {
        same(&format!("{name} output {k}"), s, b);
    }
    let mut used = ind;
    bars.iter().for_each(|b| used.update_bar(b));
    let before = outs(&used);
    let mut broken = bars[N - 1];
    broken.high = f64::NAN;
    broken.open = f64::NAN;
    broken.low = f64::NAN;
    broken.close = f64::NAN;
    used.update_bar(&broken);
    same(&format!("{name} NaN bar"), &outs(&used), &before);
    used.reset();
    assert!(!used.has_inputs() && !used.initialized(), "{name}: reset");
    let again = run(used, |x, i| {
        x.update_bar(&bars[i]);
        outs(x)
    });
    for (k, (s, f)) in again.iter().zip(&first).enumerate() {
        same(&format!("{name} output {k} after reset"), s, f);
    }
    let mut bad = bars[..150].to_vec();
    bad[40] = broken;
    bad[40].ts = bars[40].ts;
    let mut without = bad.clone();
    without.remove(40);
    let with_bad = batch(&bad);
    let clean = batch(&without);
    for (k, (w, c)) in with_bad.iter().zip(&clean).enumerate() {
        assert!(w[40].is_nan(), "{name} output {k}: bad bar must give NaN");
        let mut w = w.clone();
        w.remove(40);
        same(&format!("{name} output {k} skipped bar"), &w, c);
    }
}

#[test]
fn normdist() {
    let c = &market().close;
    let d = NORMDIST::compute_slice(c, 50, 0.0, 1.0).unwrap();
    let o = NORMDIST::compute_slice(c, 20, 0.5, 2.0).unwrap();
    case("NORMDIST", NORMDIST::default(), c, &d, |s| NORMDIST::compute_slice(s, 50, 0.0, 1.0).unwrap());
    case("NORMDIST 20", NORMDIST::new_checked(20, 0.5, 2.0).unwrap(), c, &o, |s| NORMDIST::compute_slice(s, 20, 0.5, 2.0).unwrap());
    reference("NORMDIST", &d, &[(0, 0.5), (1, 0.841351950063935), (2, 0.8907806527792277), (19, 0.9152051660800267), (49, 0.9727845574116278), (50, 0.9673690026773543), (400, 0.8911757529959953), (799, 0.5352240061566411)], TOL);
    reference("NORMDIST 20", &o, &[(0, 0.5), (1, 0.5987090210372762), (19, 0.6688381337486133), (20, 0.4377518442427906), (400, 0.503758349365079), (799, 0.47308563128999703)], TOL);
    assert!(NORMDIST::new_checked(1, 0.0, 1.0).is_err());
    assert!(NORMDIST::new_checked(5001, 0.0, 1.0).is_err());
    assert!(NORMDIST::new_checked(50, f64::NAN, 1.0).is_err());
    assert!(NORMDIST::new_checked(50, 0.0, 0.0099).is_err());
    assert!(NORMDIST::new_checked(50, 0.0, f64::INFINITY).is_err());
}

#[test]
fn poissondist() {
    let c = &market().close;
    let d = POISSONDIST::compute_slice(c, 50, 5, 10.0).unwrap();
    let o = POISSONDIST::compute_slice(c, 30, 2, 4.0).unwrap();
    case("POISSONDIST", POISSONDIST::default(), c, &d, |s| POISSONDIST::compute_slice(s, 50, 5, 10.0).unwrap());
    case("POISSONDIST 30", POISSONDIST::new_checked(30, 2, 4.0).unwrap(), c, &o, |s| POISSONDIST::compute_slice(s, 30, 2, 4.0).unwrap());
    reference("POISSONDIST", &d, &[(0, 0.6159606548386682), (1, 0.06708596287903168), (3, 0.18555022578730673), (20, 0.3794722480671301), (50, 0.08163504993235793), (400, 0.18195473735461198), (799, 0.7518967882333187)], TOL);
    reference("POISSONDIST 30", &o, &[(0, 0.6766764161837115), (1, 0.23810330555354398), (3, 0.3746852787956674), (20, 0.5256004354653179), (199, 0.2573170935121132), (400, 0.37535981071949553), (799, 0.7128061367979823)], TOL);
    assert!(POISSONDIST::new_checked(1, 5, 10.0).is_err());
    assert!(POISSONDIST::new_checked(5001, 5, 10.0).is_err());
    assert!(POISSONDIST::new_checked(50, 1001, 10.0).is_err());
    assert!(POISSONDIST::new_checked(50, 0, 10.0).is_ok());
    assert!(POISSONDIST::new_checked(50, 5, 0.0).is_err());
    assert!(POISSONDIST::new_checked(50, 5, f64::NAN).is_err());
}

#[test]
fn tdist() {
    let c = &market().close;
    let d = TDIST::compute_slice(c, 50, 5.0).unwrap();
    let o = TDIST::compute_slice(c, 20, 0.5).unwrap();
    case("TDIST", TDIST::default(), c, &d, |s| TDIST::compute_slice(s, 50, 5.0).unwrap());
    case("TDIST 20", TDIST::new_checked(20, 0.5).unwrap(), c, &o, |s| TDIST::compute_slice(s, 20, 0.5).unwrap());
    reference("TDIST", &d, &[(0, 0.989773288390333), (3, 0.9896872584110571), (19, 0.9897237262235012), (49, 0.9874113318182167), (50, 0.9875171362040547), (400, 0.9717407295729014), (799, 0.33912637462147577)], TOL);
    reference("TDIST 20", &o, &[(0, 0.867918805924774), (3, 0.867761376568956), (19, 0.8615442765521641), (20, 0.5564272584405883), (199, 0.8619570989288412), (400, 0.8364260482562476), (799, 0.5522716101850333)], TOL);
    assert!(TDIST::new_checked(0, 5.0).is_err());
    assert!(TDIST::new_checked(5001, 5.0).is_err());
    assert!(TDIST::new_checked(1, 5.0).is_ok());
    assert!(TDIST::new_checked(50, 0.09).is_err());
    assert!(TDIST::new_checked(50, f64::NAN).is_err());
}

#[test]
fn weibulldist() {
    let c = &market().close;
    let d = WEIBULLDIST::compute_slice(c, 50, 2.0, 0.5).unwrap();
    let o = WEIBULLDIST::compute_slice(c, 1, 0.7, 1.5).unwrap();
    case("WEIBULLDIST", WEIBULLDIST::default(), c, &d, |s| WEIBULLDIST::compute_slice(s, 50, 2.0, 0.5).unwrap());
    case("WEIBULLDIST 1", WEIBULLDIST::new_checked(1, 0.7, 1.5).unwrap(), c, &o, |s| WEIBULLDIST::compute_slice(s, 1, 0.7, 1.5).unwrap());
    reference("WEIBULLDIST", &d, &[(0, 0.9816843611112658), (3, 0.9814666250834198), (19, 0.9815589736669514), (49, 0.9755656242206951), (50, 0.9758455987434222), (400, 0.9276720939188531), (799, 0.5074523895707836)], TOL);
    reference("WEIBULLDIST 1", &o, &[(0, 0.5290003636144585), (1, 0.5290003636144585), (3, 0.0), (20, 0.0), (400, 0.5290003636144585), (799, 0.0)], TOL);
    assert!(WEIBULLDIST::new_checked(0, 2.0, 0.5).is_err());
    assert!(WEIBULLDIST::new_checked(1001, 2.0, 0.5).is_err());
    assert!(WEIBULLDIST::new_checked(50, 0.0, 0.5).is_err());
    assert!(WEIBULLDIST::new_checked(50, 2.0, 0.009).is_err());
    assert!(WEIBULLDIST::new_checked(50, 2.0, f64::NAN).is_err());
}

#[test]
fn sqrt_and_activations() {
    let c = &market().close;
    let s = SQRT::compute_slice(c).unwrap();
    case("SQRT", SQRT::default(), c, &s, |x| SQRT::compute_slice(x).unwrap());
    // The JS `sqrttrans` is the same formula.
    reference("SQRT", &s, &[(0, 9.998605718996124), (1, 10.017530780566918), (2, 10.0369765833019), (400, 10.202685986397116), (799, 9.78563737922269)], TOL);
    assert!(SQRT::compute_slice(&[-1.0, 4.0]).unwrap()[0].is_nan());

    let (up, dn) = RELU::compute_slice(c).unwrap();
    case("RELU", RELU::default(), c, &up, |x| RELU::compute_slice(x).unwrap().0);
    let lower = run(RELU::default(), |x, i| {
        x.update_raw(c[i]);
        vec![x.down()]
    });
    check("RELU down", &lower[0], &dn, 0.0);
    reference("RELU up", &up, &[(0, NAN), (18, NAN), (19, 0.5755590637014905), (20, 0.06905471958685894), (21, 0.0), (49, 0.9333058657569637), (400, 0.16354742762851515), (799, 0.11082835978581329)], TOL);
    reference("RELU down", &dn, &[(0, NAN), (18, NAN), (19, 0.0), (21, -0.285909304965827), (22, -0.34246627127869544), (400, 0.0), (799, 0.0)], TOL);

    let d = SIGMOID::compute_slice(c, 0.5).unwrap();
    let o = SIGMOID::compute_slice(c, 2.0).unwrap();
    case("SIGMOID", SIGMOID::default(), c, &d, |x| SIGMOID::compute_slice(x, 0.5).unwrap());
    case("SIGMOID 2", SIGMOID::new_checked(2.0).unwrap(), c, &o, |x| SIGMOID::compute_slice(x, 2.0).unwrap());
    reference("SIGMOID", &d, &[(0, NAN), (198, NAN), (199, 0.6173058548371604), (200, 0.6306386792507397), (400, 0.6414555943532244), (799, 0.38843462966674647)], TOL);
    reference("SIGMOID 2", &o, &[(0, NAN), (198, NAN), (199, 0.8713013284665247), (201, 0.9423762514476429), (400, 0.9110683455923023), (799, 0.1399641404814208)], TOL);
    assert!(SIGMOID::new_checked(0.0).is_err());
    assert!(SIGMOID::new_checked(f64::NAN).is_err());

    let d = TANH::compute_slice(c, 0.5).unwrap();
    let o = TANH::compute_slice(c, 0.2).unwrap();
    case("TANH", TANH::default(), c, &d, |x| TANH::compute_slice(x, 0.5).unwrap());
    case("TANH 0.2", TANH::new_checked(0.2).unwrap(), c, &o, |x| TANH::compute_slice(x, 0.2).unwrap());
    reference("TANH", &d, &[(0, NAN), (198, NAN), (199, 0.4447435536648604), (200, 0.48916167549268746), (400, 0.5238908162207575), (799, -0.42509703601142745)], TOL);
    reference("TANH 0.2", &o, &[(0, NAN), (198, NAN), (199, 0.18895321937865978), (202, 0.25896857667683787), (400, 0.22856512806438062), (799, -0.17958979816030055)], TOL);
    assert!(TANH::new_checked(0.09).is_err());
    assert!(TANH::new_checked(f64::INFINITY).is_err());
}

#[test]
fn oc2_ohl3() {
    let bars = market().bars();
    bar_case("OC2", OC2::default(), &bars, |x| vec![x.value()], |b| vec![OC2::compute_bars(b).unwrap()]);
    bar_case("OHL3", OHL3::default(), &bars, |x| vec![x.value()], |b| vec![OHL3::compute_bars(b).unwrap()]);
    // Parameterless: no other setting exists.
    let oc2 = OC2::compute_bars(&bars).unwrap();
    let ohl3 = OHL3::compute_bars(&bars).unwrap();
    reference("OC2", &oc2, &[(0, 99.98605816197102), (1, 100.16151963177384), (2, 100.54591093667817), (400, 104.06265360341558), (799, 95.7799208770953)], TOL);
    reference("OHL3", &ohl3, &[(0, 99.8576869430415), (1, 100.09883415740988), (2, 100.42567328496482), (400, 104.15846703702778), (799, 95.65675059737018)], TOL);
}

#[test]
fn heikin_ashi() {
    let bars = market().bars();
    let batch = |b: &[Bar]| {
        let (o, h, l, c) = HA::compute_bars(b).unwrap();
        vec![o, h, l, c]
    };
    bar_case("HA", HA::default(), &bars, |x| vec![x.open(), x.high(), x.low(), x.close()], batch);
    let (o, h, l, c) = HA::compute_bars(&bars).unwrap();
    reference("HA open", &o, &[(0, 99.98605816197102), (1, 99.93621367178888), (2, 100.0490725494742), (400, 103.88643433838631), (799, 95.68624397406049)], TOL);
    reference("HA high", &h, &[(0, 100.12983694160381), (1, 100.56171659332522), (2, 100.77148137162548), (400, 104.58877048468366), (799, 95.93950203259911)], TOL);
    reference("HA low", &l, &[(0, 99.44352346088115), (1, 99.76296985176515), (2, 100.0490725494742), (400, 103.85643723230623), (799, 95.22989389349995)], TOL);
    reference("HA close", &c, &[(0, 99.88636918160674), (1, 100.16193142715952), (2, 100.50455501649157), (400, 104.14262873095525), (799, 95.68230942007241)], TOL);
}

#[test]
fn pivot_levels() {
    let (h, l, c) = (110.0, 90.0, 104.0);
    let cam = CamarillaPivotLevels::compute(h, l, c);
    assert!((cam.p - 304.0 / 3.0).abs() < 1e-12 && (cam.r4 - (104.0 + 20.0 * 1.5 / 12.0)).abs() < 1e-12);
    assert!((cam.s1 - (104.0 - 20.0 * 1.0833 / 12.0)).abs() < 1e-12);
    let dem = DemarkPivotLevels::compute(100.0, h, l, c);
    assert_eq!((dem.p, dem.r1, dem.s1), ((2.0 * h + l + c) / 4.0, (2.0 * h + l + c) / 2.0 - l, (2.0 * h + l + c) / 2.0 - h));
    assert_eq!(DemarkPivotLevels::compute(105.0, h, l, c).p, (h + 2.0 * l + c) / 4.0);
    assert_eq!(DemarkPivotLevels::compute(104.0, h, l, c).p, (h + l + 2.0 * c) / 4.0);
    let wood = WoodiePivotLevels::compute(h, l, c);
    assert_eq!(wood.p, (h + l + 2.0 * c) / 4.0);
    assert_eq!(wood.r2, wood.p + 20.0);
    let ext = ExtendedPivotLevels::compute(h, l, c);
    let classic = taflow::reversals::ClassicPivotLevels::compute(h, l, c);
    assert_eq!((ext.p, ext.r1, ext.r2, ext.r3, ext.s1, ext.s2, ext.s3), (classic.p, classic.r1, classic.r2, classic.r3, classic.s1, classic.s2, classic.s3));
    assert_eq!(ext.r5, h + 4.0 * (ext.p - l));
    assert_eq!(ext.s4, l - 3.0 * (h - ext.p));
}

#[test]
fn period_pivots() {
    let bars = market().bars();
    let styles = [PivotStyle::Classic, PivotStyle::Fibonacci, PivotStyle::Camarilla, PivotStyle::DeMark, PivotStyle::Woodie, PivotStyle::Extended];
    let frames = [PivotTimeframe::Daily, PivotTimeframe::Weekly, PivotTimeframe::Monthly];
    for st in styles {
        for tf in frames {
            let name = format!("PERIODPIVOTS {st} {tf}");
            bar_case(&name, PERIODPIVOTS::new_checked(st, tf).unwrap(), &bars, |x| x.levels().to_vec(), |b| {
                PERIODPIVOTS::compute_bars(b, st, tf).unwrap().to_vec()
            });
        }
    }
    let col = |st, tf, k: &str| {
        let i = PERIODPIVOTS::LEVEL_NAMES.iter().position(|n| *n == k).unwrap();
        PERIODPIVOTS::compute_bars(&bars, st, tf).unwrap()[i].clone()
    };
    use PivotStyle::*;
    use PivotTimeframe::*;
    reference("CAM D r4", &col(Camarilla, Daily, "r4"), &[(0, NAN), (1, 100.05790550903235), (2, 100.45076628230066), (400, 104.09635929002941), (799, 95.87763182212855)], TOL);
    reference("CAM W s3", &col(Camarilla, Weekly, "s3"), &[(0, NAN), (5, NAN), (6, 100.8668845913253), (9, 100.8668845913253), (400, 103.87911482427367), (799, 95.40919705744774)], TOL);
    reference("DEM D pp", &col(DeMark, Daily, "pp"), &[(0, NAN), (1, 99.74725004682703), (2, 100.3093314945053), (400, 103.90187330546837), (799, 95.84360044038274)], TOL);
    reference("DEM M r1", &col(DeMark, Monthly, "r1"), &[(0, NAN), (16, NAN), (17, 102.79854746413011), (20, 102.79854746413011), (400, 105.918880194563), (799, 96.19411122585217)], TOL);
    reference("EXT D s5", &col(Extended, Daily, "s5"), &[(0, NAN), (1, 98.31814466303527), (2, 98.41691599139233), (400, 102.79987568072033), (799, 94.28648818353844)], TOL);
    reference("EXT W r5", &col(Extended, Weekly, "r5"), &[(0, NAN), (5, NAN), (6, 106.83062563304458), (9, 106.83062563304458), (400, 107.47632249265543), (799, 99.02676157426644)], TOL);
    reference("WOOD D r3", &col(Woodie, Daily, "r3"), &[(0, NAN), (1, 101.001586545026), (2, 101.54904305194576), (400, 104.82074691247531), (799, 96.71901066348957)], TOL);
    reference("WOOD M s2", &col(Woodie, Monthly, "s2"), &[(0, NAN), (16, NAN), (17, 98.72296873640812), (20, 98.72296873640812), (400, 101.46875499288429), (799, 92.72396865314313)], TOL);
    reference("CLASSIC W r2", &col(Classic, Weekly, "r2"), &[(0, NAN), (6, 102.95558841911777), (8, 102.95558841911777), (400, 105.107412700505), (799, 97.27369337001234)], TOL);
    reference("FIB M s1", &col(Fibonacci, Monthly, "s1"), &[(0, NAN), (17, 100.01426480596304), (19, 100.01426480596304), (400, 102.91968338847353), (799, 94.56470526422234)], TOL);
    // Levels a style does not have stay NaN.
    assert!(col(DeMark, Daily, "r2").iter().all(|v| v.is_nan()));
    assert!(col(Camarilla, Daily, "r5").iter().all(|v| v.is_nan()));
    assert!(col(Woodie, Daily, "s4").iter().all(|v| v.is_nan()));
}

#[test]
fn swings() {
    let bars = market().bars();
    let outs = |x: &SWINGS| vec![x.swing_high(), x.swing_low()];
    bar_case("SWINGS", SWINGS::default(), &bars, outs, |b| {
        let (h, l) = SWINGS::compute_bars(b, 5).unwrap();
        vec![h, l]
    });
    bar_case("SWINGS 2", SWINGS::new_checked(2).unwrap(), &bars, outs, |b| {
        let (h, l) = SWINGS::compute_bars(b, 2).unwrap();
        vec![h, l]
    });
    let (h, l) = SWINGS::compute_bars(&bars, 5).unwrap();
    reference("SWINGS high", &h, &[(0, NAN), (9, NAN), (10, 101.66390934780884), (12, 101.66390934780884), (400, 104.92134342456963), (799, 96.68933730192764)], TOL);
    reference("SWINGS low", &l, &[(0, NAN), (10, NAN), (16, 99.9526349228463), (17, 99.9526349228463), (400, 102.98348490106294), (799, 94.74487754197949)], TOL);
    let (h, l) = SWINGS::compute_bars(&bars, 2).unwrap();
    reference("SWINGS 2 high", &h, &[(0, NAN), (4, NAN), (7, 101.66390934780884), (8, 101.66390934780884), (400, 104.31777610312152), (799, 96.433586020913)], TOL);
    reference("SWINGS 2 low", &l, &[(0, NAN), (4, NAN), (13, 99.9526349228463), (14, 99.9526349228463), (400, 102.98348490106294), (799, 95.323398864985)], TOL);
    assert!(SWINGS::new_checked(0).is_err());
    assert!(SWINGS::new_checked(101).is_err());
    assert!(SWINGS::new_checked(100).is_ok());
}

#[test]
fn ttmscalper() {
    let bars = market().bars();
    let outs = |x: &TTMSCALPER| vec![x.pivot_high(), x.pivot_low()];
    for closes in [false, true] {
        bar_case("TTMSCALPER", TTMSCALPER::new_checked(closes).unwrap(), &bars, outs, |b| {
            let (h, l) = TTMSCALPER::compute_bars(b, closes).unwrap();
            vec![h, l]
        });
    }
    // The JS places each pivot on the middle bar; here it is reported one bar later, on the
    // bar that confirms it. So the reference at JS index i is checked at i + 1.
    let later = |v: &[(usize, f64)]| v.iter().map(|&(i, x)| (i + 1, x)).collect::<Vec<_>>();
    let (h, l) = TTMSCALPER::compute_bars(&bars, false).unwrap();
    reference("TTMSCALPER high", &h, &later(&[(0, NAN), (1, NAN), (5, 101.66390934780884), (9, 101.27482492903962), (797, NAN), (798, 96.0617236032023)]), TOL);
    reference("TTMSCALPER low", &l, &later(&[(0, NAN), (1, NAN), (4, 100.20344068946653), (6, 100.31254860969568), (797, 95.24434071972728), (798, NAN)]), TOL);
    assert!(h[0].is_nan() && h[1].is_nan());
    let (h, _) = TTMSCALPER::compute_bars(&bars, true).unwrap();
    reference("TTMSCALPER closes", &h, &later(&[(0, NAN), (1, NAN), (2, 100.74089893375069), (5, 101.09817478788027), (798, 95.80114283655027)]), TOL);
}

#[test]
fn psar_sr() {
    let bars = market().bars();
    let outs = |x: &PSAR_SR| vec![x.above(), x.below()];
    for (s, i, m) in [(0.02, 0.02, 0.2), (0.01, 0.03, 0.3)] {
        bar_case("PSAR_SR", PSAR_SR::new_checked(s, i, m).unwrap(), &bars, outs, |b| {
            let (a, w) = PSAR_SR::compute_bars(b, s, i, m).unwrap();
            vec![a, w]
        });
    }
    let mut p = PSAR_SR::default();
    p.update_bar(&bars[0]);
    assert_eq!(p.sar().to_bits(), bars[0].high.to_bits(), "first bar closed below its open: short, stop at the high");
    assert!(!p.is_long());
    let (a, b) = PSAR_SR::compute_bars(&bars, 0.02, 0.02, 0.2).unwrap();
    reference("PSAR_SR above", &a, &[(0, 100.12983694160381), (1, NAN), (8, 101.66390934780884), (9, 101.6347501379082), (400, 104.7001221093037), (799, 96.6321154372725)], TOL);
    reference("PSAR_SR below", &b, &[(0, NAN), (1, 99.44352346088115), (3, 99.49664177731093), (4, 99.58123191635708), (400, NAN), (799, NAN)], TOL);
    let (a, b) = PSAR_SR::compute_bars(&bars, 0.01, 0.03, 0.3).unwrap();
    reference("PSAR_SR 2 above", &a, &[(0, 100.12983694160381), (1, NAN), (8, 101.66390934780884), (9, 101.64932974285853), (400, 104.80794023329202), (799, 96.54961223556086)], TOL);
    reference("PSAR_SR 2 below", &b, &[(0, NAN), (1, 99.44352346088115), (3, 99.49664177731093), (4, 99.59533027286477), (400, NAN), (799, NAN)], TOL);
    assert!(PSAR_SR::new_checked(0.0, 0.02, 0.2).is_err());
    assert!(PSAR_SR::new_checked(0.02, 1.5, 0.2).is_err());
    assert!(PSAR_SR::new_checked(0.02, 0.02, f64::NAN).is_err());
    assert!(PSAR_SR::new_checked(0.1, 0.02, 0.05).is_err());
    assert!(PSAR_SR::new_checked(0.1, 0.02, 0.1).is_ok());
}
