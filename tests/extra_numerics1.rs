//! Numeric transforms and distributions ported from mihakralj/pinescript: streaming = batch,
//! reference values from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, N};
use taflow::numerics::extra::*;
use taflow::{Indicator, ValueIndicator};

const NAN: f64 = f64::NAN;
const TOL: f64 = 1e-9;

/// A single-source indicator: streaming equals batch bit for bit; a non-finite input leaves
/// the state unchanged; `reset()` gives the same outputs again; a NaN input in the batch gives
/// NaN there and is skipped.
fn case<T: ValueIndicator + Clone>(name: &str, ind: T, data: &[f64], batch: &[f64], slice: impl Fn(&[f64]) -> Vec<f64>) {
    let first = run(ind.clone(), |x, i| { x.update_raw(data[i]); vec![if x.initialized() { x.value() } else { NAN }] });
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
    let again = run(used, |x, i| { x.update_raw(data[i]); vec![if x.initialized() { x.value() } else { NAN }] });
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

#[test]
fn accel() {
    let c = &market().close;
    let d = ACCEL::compute_slice(c, 14).unwrap();
    let o = ACCEL::compute_slice(c, 7).unwrap();
    case("ACCEL", ACCEL::default(), c, &d, |s| ACCEL::compute_slice(s, 14).unwrap());
    case("ACCEL 7", ACCEL::new_checked(7).unwrap(), c, &o, |s| ACCEL::compute_slice(s, 7).unwrap());
    reference("ACCEL", &d, &[(0, NAN), (1, NAN), (2, 0.005584689240682117), (3, -0.07692632116547893), (30, -0.014773383073432095), (400, -0.007196704980487329), (799, -0.0003543694307302999)], TOL);
    reference("ACCEL 7", &o, &[(0, NAN), (1, NAN), (2, 0.005584689240682117), (3, -0.07692632116547893), (30, 0.033637533946552646), (400, 0.03637529919703239), (799, -0.01789881730261483)], TOL);
    assert!(ACCEL::new_checked(1).is_err());
    assert!(ACCEL::new_checked(0).is_err());
    assert!(ACCEL::new_checked(100_001).is_err());
    assert!(ACCEL::new_checked(2).is_ok());
}

#[test]
fn jerk() {
    let c = &market().close;
    let d = JERK::compute_slice(c, 14).unwrap();
    let o = JERK::compute_slice(c, 7).unwrap();
    case("JERK", JERK::default(), c, &d, |s| JERK::compute_slice(s, 14).unwrap());
    case("JERK 7", JERK::new_checked(7).unwrap(), c, &o, |s| JERK::compute_slice(s, 7).unwrap());
    reference("JERK", &d, &[(0, NAN), (1, NAN), (2, NAN), (3, -0.08251101040616104), (30, -0.0005384822184143057), (400, -0.002305148503411397), (799, 0.00010136737042319359)], TOL);
    reference("JERK 7", &o, &[(0, NAN), (1, NAN), (2, NAN), (3, -0.08251101040616104), (30, 0.01694390605606952), (400, 0.005007557135580121), (799, -0.002840581729941505)], TOL);
    // The JS `jolt` is the same formula.
    let j = JOLT::compute_slice(c, 14).unwrap();
    reference("JOLT", &j, &[(2, NAN), (3, -0.08251101040616104), (400, -0.002305148503411397), (799, 0.00010136737042319359)], TOL);
    assert!(JERK::new_checked(1).is_err());
    assert!(JERK::new_checked(100_001).is_err());
}

#[test]
fn atan2() {
    let m = market();
    let hl2: Vec<f64> = m.high.iter().zip(&m.low).map(|(h, l)| (h + l) * 0.5).collect();
    let range: Vec<f64> = m.high.iter().zip(&m.low).map(|(h, l)| h - l).collect();
    let d = ATAN2::compute_pair(&range, &hl2).unwrap();
    let o = ATAN2::compute_pair(&m.close, &m.volume).unwrap();
    let first = run(ATAN2::default(), |x, i| vec![x.update(range[i], hl2[i])]);
    check("ATAN2", &first[0], &d, 0.0);
    reference("ATAN2", &d, &[(0, 0.006877698083590033), (1, 0.0079743522859367), (2, 0.006137140916303603), (30, 0.011160632785978094), (400, 0.00702651030593067), (799, 0.007423731185528355)], TOL);
    reference("ATAN2 close/volume", &o, &[(0, 0.029045045653741355), (1, 0.09981778065839263), (2, 0.040763196131332446), (30, 0.022740695395608624), (400, 0.027900211808859713), (799, 0.023414330884265498)], TOL);
    // Quadrants and the undefined origin.
    let q = ATAN2::compute_pair(&[1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 2.0], &[1.0, -1.0, -1.0, 1.0, 0.0, -3.0, 0.0]).unwrap();
    let pi = std::f64::consts::PI;
    for (k, e) in [pi / 4.0, 3.0 * pi / 4.0, -3.0 * pi / 4.0, -pi / 4.0, NAN, pi, pi / 2.0].iter().enumerate() {
        assert!(if e.is_nan() { q[k].is_nan() } else { (q[k] - e).abs() < 1e-15 }, "ATAN2 [{k}]: {}", q[k]);
    }
    let mut used = ATAN2::default();
    let last = (0..N).map(|i| used.update(range[i], hl2[i])).last().unwrap();
    assert_eq!(used.update(f64::NAN, 1.0).to_bits(), last.to_bits(), "ATAN2: NaN input changed the value");
    used.reset();
    assert!(!used.has_inputs() && !used.initialized() && used.value().is_nan(), "ATAN2: reset");
    let again = run(used, |x, i| vec![x.update(range[i], hl2[i])]);
    check("ATAN2 after reset", &again[0], &first[0], 0.0);
    assert!(ATAN2::compute_pair(&[1.0, f64::NAN], &[1.0, 1.0]).unwrap()[1].is_nan());
    assert!(ATAN2::compute_pair(&[1.0, 2.0], &[1.0]).is_err());
}

#[test]
fn betadist() {
    let c = &market().close;
    let d = BETADIST::compute_slice(c, 50, 2.0, 2.0).unwrap();
    let o = BETADIST::compute_slice(c, 20, 0.5, 3.0).unwrap();
    case("BETADIST", BETADIST::default(), c, &d, |s| BETADIST::compute_slice(s, 50, 2.0, 2.0).unwrap());
    case("BETADIST 20", BETADIST::new_checked(20, 0.5, 3.0).unwrap(), c, &o, |s| BETADIST::compute_slice(s, 20, 0.5, 3.0).unwrap());
    reference("BETADIST", &d, &[(0, 0.4999999999999998), (1, 1.0), (2, 1.0), (3, 0.9019579702528892), (49, 0.9960575513238643), (50, 0.996368326428048), (400, 0.9057234315603531), (799, 0.382138672812926)], TOL);
    reference("BETADIST 20", &o, &[(0, 0.9501747372196717), (1, 1.0), (2, 1.0), (3, 0.9975409679322415), (19, 0.9999413655764134), (20, 0.9664545413512852), (400, 0.994306902548538), (799, 0.9649382176613552)], TOL);
    assert!(BETADIST::new_checked(1, 2.0, 2.0).is_err());
    assert!(BETADIST::new_checked(50, 0.009, 2.0).is_err());
    assert!(BETADIST::new_checked(50, 2.0, f64::NAN).is_err());
    assert!(BETADIST::new_checked(50, 0.01, 0.01).is_ok());
}

#[test]
fn binomdist() {
    let c = &market().close;
    let d = BINOMDIST::compute_slice(c, 50, 20, 10).unwrap();
    let o = BINOMDIST::compute_slice(c, 20, 30, 25).unwrap();
    case("BINOMDIST", BINOMDIST::default(), c, &d, |s| BINOMDIST::compute_slice(s, 50, 20, 10).unwrap());
    case("BINOMDIST 20", BINOMDIST::new_checked(20, 30, 25).unwrap(), c, &o, |s| BINOMDIST::compute_slice(s, 20, 30, 25).unwrap());
    reference("BINOMDIST", &d, &[(0, 0.5880985260009745), (1, 0.0), (2, 0.0), (3, 0.00201866613857369), (49, 5.840256445998744e-10), (50, 3.908427544376841e-10), (400, 0.001707064753163536), (799, 0.8277203440109306)], TOL);
    reference("BINOMDIST 20", &o, &[(0, 0.9999702619388617), (1, 0.0), (2, 0.0), (3, 0.7167636459447992), (19, 0.025703243729821072), (20, 0.9996890814959719), (400, 0.9100492205376481), (799, 0.999754026740826)], TOL);
    // Threshold at or above the trials: certain.
    assert!(BINOMDIST::compute_slice(c, 20, 5, 9).unwrap().iter().all(|&v| v == 1.0));
    assert!(BINOMDIST::new_checked(1, 20, 10).is_err());
    assert!(BINOMDIST::new_checked(50, 0, 10).is_err());
    assert!(BINOMDIST::new_checked(50, 20, 100_001).is_err());
    assert!(BINOMDIST::new_checked(50, 1, 0).is_ok());
}

#[test]
fn expdist() {
    let c = &market().close;
    let d = EXPDIST::compute_slice(c, 50, 3.0).unwrap();
    let o = EXPDIST::compute_slice(c, 20, 1.5).unwrap();
    case("EXPDIST", EXPDIST::default(), c, &d, |s| EXPDIST::compute_slice(s, 50, 3.0).unwrap());
    case("EXPDIST 20", EXPDIST::new_checked(20, 1.5).unwrap(), c, &o, |s| EXPDIST::compute_slice(s, 20, 1.5).unwrap());
    reference("EXPDIST", &d, &[(0, 0.7768698398515702), (1, 0.950212931632136), (2, 0.950212931632136), (3, 0.9109753601994466), (49, 0.9444177260904065), (50, 0.9446663340025311), (400, 0.912050541745931), (799, 0.7169940467569402)], TOL);
    reference("EXPDIST 20", &o, &[(0, 0.5276334472589853), (1, 0.7768698398515702), (2, 0.7768698398515702), (3, 0.70163002865477), (19, 0.7570134432922732), (20, 0.5660651773362507), (400, 0.6734372111739332), (799, 0.5621175525965085)], TOL);
    assert!(EXPDIST::new_checked(1, 3.0).is_err());
    assert!(EXPDIST::new_checked(5001, 3.0).is_err());
    assert!(EXPDIST::new_checked(5000, 3.0).is_ok());
    assert!(EXPDIST::new_checked(50, 0.0).is_err());
    assert!(EXPDIST::new_checked(50, f64::INFINITY).is_err());
}

#[test]
fn fdist() {
    let c = &market().close;
    let d = FDIST::compute_slice(c, 50, 5.0, 5.0).unwrap();
    let o = FDIST::compute_slice(c, 20, 3.0, 8.0).unwrap();
    case("FDIST", FDIST::default(), c, &d, |s| FDIST::compute_slice(s, 50, 5.0, 5.0).unwrap());
    case("FDIST 20", FDIST::new_checked(20, 3.0, 8.0).unwrap(), c, &o, |s| FDIST::compute_slice(s, 20, 3.0, 8.0).unwrap());
    reference("FDIST", &d, &[(0, 0.2325113191297495), (1, 0.4999999999843144), (2, 0.4999999999843144), (3, 0.4094880327634188), (49, 0.4841343176035075), (50, 0.48479160981762803), (400, 0.4115554550212923), (799, 0.18196624065835568)], TOL);
    reference("FDIST 20", &o, &[(0, 0.3073751330561536), (1, 0.5589009202588278), (2, 0.5589009202588278), (3, 0.4751334736429473), (19, 0.5359645058929045), (20, 0.3417700303051477), (400, 0.4457202992692299), (799, 0.3381717425893362)], TOL);
    assert!(FDIST::new_checked(1, 5.0, 5.0).is_err());
    assert!(FDIST::new_checked(50, 0.09, 5.0).is_err());
    assert!(FDIST::new_checked(50, 5.0, f64::NAN).is_err());
    assert!(FDIST::new_checked(50, 0.1, 0.1).is_ok());
}

#[test]
fn gammadist() {
    let c = &market().close;
    let d = GAMMADIST::compute_slice(c, 50, 2.0, 3.0).unwrap();
    let o = GAMMADIST::compute_slice(c, 20, 0.7, 5.0).unwrap();
    case("GAMMADIST", GAMMADIST::default(), c, &d, |s| GAMMADIST::compute_slice(s, 50, 2.0, 3.0).unwrap());
    case("GAMMADIST 20", GAMMADIST::new_checked(20, 0.7, 5.0).unwrap(), c, &o, |s| GAMMADIST::compute_slice(s, 20, 0.7, 5.0).unwrap());
    reference("GAMMADIST", &d, &[(0, 0.44217459962825145), (1, 0.8008517265285443), (2, 0.8008517265285443), (3, 0.6956388138778394), (49, 0.7837910161143425), (50, 0.7845100226842617), (400, 0.698246027230873), (799, 0.3597592133144905)], TOL);
    reference("GAMMADIST 20", &o, &[(0, 0.9560268914636888), (1, 0.9969537579689746), (2, 0.9969537579689746), (3, 0.9915251134487302), (19, 0.9958914555459707), (20, 0.9676798854855774), (400, 0.9883261824763419), (799, 0.9666037162409674)], TOL);
    assert!(GAMMADIST::new_checked(1, 2.0, 3.0).is_err());
    assert!(GAMMADIST::new_checked(50, 0.0, 3.0).is_err());
    assert!(GAMMADIST::new_checked(50, 2.0, -1.0).is_err());
}

#[test]
fn lognormdist() {
    let c = &market().close;
    let d = LOGNORMDIST::compute_slice(c, 50, 0.0, 1.0).unwrap();
    let o = LOGNORMDIST::compute_slice(c, 20, -0.5, 0.4).unwrap();
    case("LOGNORMDIST", LOGNORMDIST::default(), c, &d, |s| LOGNORMDIST::compute_slice(s, 50, 0.0, 1.0).unwrap());
    case("LOGNORMDIST 20", LOGNORMDIST::new_checked(20, -0.5, 0.4).unwrap(), c, &o, |s| LOGNORMDIST::compute_slice(s, 20, -0.5, 0.4).unwrap());
    reference("LOGNORMDIST", &d, &[(0, 0.24410852216628787), (1, 0.5000000005248086), (2, 0.5000000005248086), (3, 0.4147576508757882), (49, 0.485085557624789), (50, 0.4857035076869818), (400, 0.416711924350199), (799, 0.1933309077108485)], TOL);
    reference("LOGNORMDIST 20", &o, &[(0, 0.3145947521941761), (1, 0.8943501610373439), (2, 0.8943501610373439), (3, 0.7616722080108521), (19, 0.8651421806638913), (20, 0.41492733133687354), (400, 0.6976742468862831), (799, 0.4043301042679358)], TOL);
    assert!(LOGNORMDIST::new_checked(1, 0.0, 1.0).is_err());
    assert!(LOGNORMDIST::new_checked(5001, 0.0, 1.0).is_err());
    assert!(LOGNORMDIST::new_checked(50, f64::NAN, 1.0).is_err());
    assert!(LOGNORMDIST::new_checked(50, 0.0, 0.005).is_err());
}

#[test]
fn exp_log() {
    let m = market();
    let hl2: Vec<f64> = m.high.iter().zip(&m.low).map(|(h, l)| (h + l) * 0.5).collect();
    let e = EXP::compute_slice(&m.close).unwrap();
    let el = EXP::compute_slice(&m.low).unwrap();
    case("EXP", EXP::default(), &m.close, &e, |s| EXP::compute_slice(s).unwrap());
    reference("EXP", &e, &[(0, 2.6141979134215224e+43), (1, 3.8181420916449427e+43), (2, 5.639187162540433e+43), (400, 1.6136071718776408e+45), (799, 3.867893737030581e+41)], TOL);
    reference("EXP low", &el, &[(0, 1.5408966113050117e+43), (1, 2.1208370656059528e+43), (2, 3.138540309473929e+43), (400, 1.2713865131289989e+45), (799, 2.2793836574548395e+41)], TOL);
    let l = LOG::compute_slice(&m.close).unwrap();
    let lh = LOG::compute_slice(&hl2).unwrap();
    case("LOG", LOG::default(), &m.close, &l, |s| LOG::compute_slice(s).unwrap());
    reference("LOG", &l, &[(0, 4.604891310345314), (1, 4.608673272405889), (2, 4.612551863582741), (400, 4.6453020352483145), (799, 4.561831474248897)], TOL);
    reference("LOG hl2", &lh, &[(0, 4.603034709492774), (1, 4.606792301871916), (2, 4.609791482293323), (400, 4.646529033418583), (799, 4.5600127440978655)], TOL);
    // Overflow and non-positive values have no result.
    let edge = EXP::compute_slice(&[1.0, 710.0, 2.0]).unwrap();
    assert!(edge[1].is_nan() && edge[2] == 2.0f64.exp());
    let edge = LOG::compute_slice(&[0.0, -1.0, 1.0]).unwrap();
    assert!(edge[0].is_nan() && edge[1].is_nan() && edge[2] == 0.0);
    let mut x = EXP::default();
    x.update_raw(800.0);
    assert!(!x.initialized() && x.has_inputs());
}

#[test]
fn linear() {
    let c = &market().close;
    let d = LINEAR::compute_slice(c, 200, 2.0, 20.0).unwrap();
    let o = LINEAR::compute_slice(c, 30, -1.5, 0.0).unwrap();
    case("LINEAR", LINEAR::default(), c, &d, |s| LINEAR::compute_slice(s, 200, 2.0, 20.0).unwrap());
    case("LINEAR 30", LINEAR::new_checked(30, -1.5, 0.0).unwrap(), c, &o, |s| LINEAR::compute_slice(s, 30, -1.5, 0.0).unwrap());
    reference("LINEAR", &d, &[(0, 119.97211632394202), (1, 120.54032624743746), (2, 121.12715180173524), (199, 122.08214998280322), (200, 122.31583583541668), (400, 125.25817622218857), (799, 114.85090500008464)], TOL);
    reference("LINEAR 30", &o, &[(0, 99.97211632394202), (1, 99.87741467002613), (2, 99.7752667637893), (29, 101.03665923649226), (30, 101.3788912014947), (400, 103.17471891559414), (799, 95.39875697549428)], TOL);
    assert!(LINEAR::new_checked(0, 2.0, 20.0).is_err());
    assert!(LINEAR::new_checked(200, f64::NAN, 20.0).is_err());
    assert!(LINEAR::new_checked(200, 2.0, f64::INFINITY).is_err());
    assert!(LINEAR::new_checked(1, 0.0, 0.0).is_ok());
}

#[test]
fn fft() {
    let c = &market().close;
    let d = FFT::compute_slice(c, 64, 4, 32).unwrap();
    let o = FFT::compute_slice(c, 128, 6, 40).unwrap();
    case("FFT", FFT::default(), c, &d, |s| FFT::compute_slice(s, 64, 4, 32).unwrap());
    case("FFT 128", FFT::new_checked(128, 6, 40).unwrap(), c, &o, |s| FFT::compute_slice(s, 128, 6, 40).unwrap());
    reference("FFT", &d, &[(0, NAN), (63, NAN), (64, 32.0), (65, 32.0), (400, 23.304110826273657), (799, 13.228786194932244)], TOL);
    reference("FFT 128", &o, &[(0, NAN), (127, NAN), (128, 40.0), (129, 40.0), (400, 40.0), (799, 31.892421654821042)], TOL);
    // A pure 16-bar cycle is found.
    let wave: Vec<f64> = (0..300).map(|i| 100.0 + (2.0 * std::f64::consts::PI * i as f64 / 16.0).sin()).collect();
    assert!((FFT::compute_slice(&wave, 64, 4, 32).unwrap()[299] - 16.0).abs() < 1e-6);
    assert!(FFT::new_checked(48, 4, 16).is_err());
    assert!(FFT::new_checked(32, 4, 17).is_err()); // above window / 2
    assert!(FFT::new_checked(64, 1, 32).is_err());
    assert!(FFT::new_checked(64, 20, 10).is_err());
    assert!(FFT::new_checked(128, 2, 64).is_ok());
}

#[test]
fn ifft() {
    let c = &market().close;
    let d = IFFT::compute_slice(c, 64, 5).unwrap();
    let o = IFFT::compute_slice(c, 32, 3).unwrap();
    case("IFFT", IFFT::default(), c, &d, |s| IFFT::compute_slice(s, 64, 5).unwrap());
    case("IFFT 32", IFFT::new_checked(32, 3).unwrap(), c, &o, |s| IFFT::compute_slice(s, 32, 3).unwrap());
    reference("IFFT", &d, &[(0, 0.0), (1, 0.03940436271139609), (2, 0.17458382181665566), (63, -0.02014240331001592), (64, -0.0008864127132776414), (400, -0.016137503778451745), (799, -0.06570066939787386)], TOL);
    reference("IFFT 32", &o, &[(0, 0.0), (1, 0.19426274091723894), (2, 0.7927749608987634), (31, -0.04443850721058637), (32, -0.0523251149297784), (400, 0.0012800394577748841), (799, 0.006186004942800999)], TOL);
    assert!(IFFT::new_checked(100, 5).is_err());
    assert!(IFFT::new_checked(32, 17).is_err());
    assert!(IFFT::new_checked(128, 33).is_err());
    assert!(IFFT::new_checked(64, 0).is_err());
    assert!(IFFT::new_checked(32, 16).is_ok());
}

#[test]
fn cwt() {
    let c = &market().close;
    let d = CWT::compute_slice(c, 10.0, 6.0).unwrap();
    let o = CWT::compute_slice(c, 4.5, 3.0).unwrap();
    case("CWT", CWT::default(), c, &d, |s| CWT::compute_slice(s, 10.0, 6.0).unwrap());
    case("CWT 4.5", CWT::new_checked(4.5, 3.0).unwrap(), c, &o, |s| CWT::compute_slice(s, 4.5, 3.0).unwrap());
    reference("CWT", &d, &[(0, 0.3511993611921777), (1, 0.7882091886209214), (2, 1.2925240649797445), (60, 0.6592196914615543), (61, 0.601880087154659), (400, 0.7993026025583354), (799, 0.3848613163137193)], TOL);
    reference("CWT 4.5", &o, &[(0, 0.37282223269842574), (1, 1.0461805887588473), (2, 2.1668986064436204), (27, 6.631763200698216), (28, 6.644357068798454), (400, 6.289368256284167), (799, 5.490754082482572)], TOL);
    assert!(CWT::new_checked(0.4, 6.0).is_err());
    assert!(CWT::new_checked(200.5, 6.0).is_err());
    assert!(CWT::new_checked(10.0, 0.5).is_err());
    assert!(CWT::new_checked(10.0, f64::NAN).is_err());
    assert!(CWT::new_checked(0.5, 20.0).is_ok());
}

#[test]
fn dwt() {
    let c = &market().close;
    let d = DWT::compute_slice(c, 4, 0).unwrap();
    let o = DWT::compute_slice(c, 6, 2).unwrap();
    case("DWT", DWT::default(), c, &d, |s| DWT::compute_slice(s, 4, 0).unwrap());
    case("DWT 6/2", DWT::new_checked(6, 2).unwrap(), c, &o, |s| DWT::compute_slice(s, 6, 2).unwrap());
    reference("DWT", &d, &[(0, 99.97211632394202), (1, 100.16151963177384), (2, 100.2590136303101), (15, 100.6922080345436), (16, 100.78743621474256), (400, 103.83171757463401), (799, 95.72740978984136)], TOL);
    reference("DWT 6/2", &o, &[(0, 0.0), (1, 0.0), (2, 0.28689730636807553), (63, -0.11884829466684721), (64, -0.21370092624354697), (400, 0.03920742501145469), (799, 0.13189422561528374)], TOL);
    // The trend plus every detail rebuilds the source.
    let mut sum = DWT::compute_slice(c, 3, 0).unwrap();
    for k in 1..=3 {
        for (s, v) in sum.iter_mut().zip(DWT::compute_slice(c, 3, k).unwrap()) {
            *s += v;
        }
    }
    assert!(sum.iter().zip(c).all(|(a, b)| (a - b).abs() < 1e-9));
    assert!(DWT::new_checked(0, 0).is_err());
    assert!(DWT::new_checked(9, 0).is_err());
    assert!(DWT::new_checked(4, 5).is_err());
    assert!(DWT::new_checked(8, 8).is_ok());
}

#[test]
fn standardize() {
    let c = &market().close;
    let d = STANDARDIZE::compute_slice(c, 20).unwrap();
    let o = STANDARDIZE::compute_slice(c, 7).unwrap();
    case("STANDARDIZE", STANDARDIZE::default(), c, &d, |s| STANDARDIZE::compute_slice(s, 20).unwrap());
    case("STANDARDIZE 7", STANDARDIZE::new_checked(7).unwrap(), c, &o, |s| STANDARDIZE::compute_slice(s, 7).unwrap());
    reference("STANDARDIZE", &d, &[(0, NAN), (1, 0.7071067811975035), (2, 1.004807536695214), (19, 1.3386889158264534), (20, 0.18197719369555945), (400, 0.5056942826364882), (799, 0.3557747556593245)], TOL);
    reference("STANDARDIZE 7", &o, &[(0, NAN), (1, 0.7071067811975035), (2, 1.004807536695214), (6, 0.4368357454744667), (7, -0.08487524395008303), (400, 0.7480576443293027), (799, -0.06257228833498145)], TOL);
    // A flat window sits on its own mean.
    assert_eq!(STANDARDIZE::compute_slice(&[5.0; 4], 3).unwrap()[3], 0.0);
    assert!(STANDARDIZE::new_checked(1).is_err());
    assert!(STANDARDIZE::new_checked(100_001).is_err());
}

#[test]
fn display_and_names() {
    assert_eq!(LINEAR::default().to_string(), "LINEAR(200, 2, 20)");
    assert_eq!(FFT::default().name(), "FFT");
    assert_eq!(DWT::default().to_string(), "DWT(4, 0)");
    assert_eq!(BINOMDIST::default().to_string(), "BINOMDIST(50, 20, 10)");
}
