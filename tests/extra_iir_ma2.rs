//! IIR moving averages ported from mihakralj/pinescript (second group): streaming = batch,
//! reference values from the original JS on the shared test market, and invalid input.

mod common;

use common::{check, market, reference, run, N};
use taflow::average::iir_extra::*;
use taflow::{Bar, BarIndicator, Indicator, ValueIndicator};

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

/// Shared checks for a bar-input indicator: streaming == batch (bit-exact), an invalid bar
/// leaves the state unchanged and gives NaN in batch, and `reset()` gives the same outputs.
fn bar_checks<T: BarIndicator + Clone>(
    name: &str,
    fresh: T,
    batch: &[f64],
    value: impl Fn(&T) -> f64,
    compute: impl Fn(&[Bar]) -> Vec<f64>,
) {
    let bars = market().bars();
    let step = |x: &mut T, i: usize| {
        x.update_bar(&bars[i]);
        vec![if x.initialized() { value(x) } else { f64::NAN }]
    };
    let s = run(fresh.clone(), step);
    check(name, &s[0], batch, 0.0);

    let mut ind = fresh.clone();
    for b in &bars {
        ind.update_bar(b);
    }
    let before = value(&ind);
    let mut bad = bars[0];
    bad.close = f64::NAN;
    ind.update_bar(&bad);
    assert_eq!(value(&ind).to_bits(), before.to_bits(), "{name}: invalid bar changed the value");
    let mut cont = fresh.clone();
    for b in &bars {
        cont.update_bar(b);
    }
    ind.update_bar(&bars[5]);
    cont.update_bar(&bars[5]);
    assert_eq!(value(&ind).to_bits(), value(&cont).to_bits(), "{name}: invalid bar changed the state");

    let mut gap = bars[..20].to_vec();
    gap[3].high = f64::NAN;
    let gappy = compute(&gap);
    let mut clean_bars = bars[..20].to_vec();
    clean_bars.remove(3);
    let clean = compute(&clean_bars);
    assert!(gappy[3].is_nan(), "{name}: batch invalid bar");
    let rest: Vec<f64> = gappy.iter().enumerate().filter(|(i, _)| *i != 3).map(|(_, v)| *v).collect();
    for (i, (g, cl)) in rest.iter().zip(&clean).enumerate() {
        assert_eq!(g.to_bits(), cl.to_bits(), "{name} [{i}]: batch gap changed the state");
    }

    ind.reset();
    assert!(!ind.has_inputs() && !ind.initialized() && value(&ind).is_nan(), "{name}: reset");
    let again = run(ind, step);
    check(&format!("{name} after reset"), &again[0], batch, 0.0);
}

#[test]
fn mama() {
    let c = &market().close;
    let (mama, fama) = MAMA::compute_slice(c, 0.5, 0.05).unwrap();
    let s = run(MAMA::default(), |x, i| {
        x.update_raw(c[i]);
        if x.initialized() { vec![x.value(), x.fama()] } else { vec![f64::NAN, f64::NAN] }
    });
    check("MAMA", &s[0], &mama, 0.0);
    check("MAMA fama", &s[1], &fama, 0.0);
    common_checks("MAMA", MAMA::default(), &mama, |d| MAMA::compute_slice(d, 0.5, 0.05).unwrap().0);
    reference(
        "MAMA(0.5, 0.05)",
        &mama,
        &[
            (0, 99.97211632394202),
            (1, 100.0803467855602),
            (2, 100.26020657065253),
            (9, 100.67740622472704),
            (12, f64::NAN),
            (13, 100.69469475690869),
            (14, f64::NAN),
            (100, 98.9768415607739),
            (400, 103.88745000811882),
            (799, 95.69000837555754),
        ],
        1e-9,
    );
    reference(
        "FAMA(0.5, 0.05)",
        &fama,
        &[(0, 99.97211632394202), (1, 99.99917393934656), (13, 100.69469475690869), (14, f64::NAN), (400, 103.75283821105053), (799, 95.72082571555558)],
        1e-9,
    );
    let (m2, f2) = MAMA::compute_slice(c, 0.3, 0.02).unwrap();
    reference("MAMA(0.3, 0.02)", &m2, &[(0, 99.97211632394202), (3, 100.26850696772621), (13, 100.69469475690869), (14, f64::NAN), (799, 95.71173467135361)], 1e-9);
    reference("FAMA(0.3, 0.02)", &f2, &[(0, 99.97211632394202), (3, 100.04730743621248), (14, f64::NAN), (799, 95.67411693243706)], 1e-9);

    assert!(MAMA::new_checked(0.005, 0.001).is_err());
    assert!(MAMA::new_checked(1.0, 0.05).is_err());
    assert!(MAMA::new_checked(0.5, 0.0005).is_err());
    assert!(MAMA::new_checked(0.5, 0.6).is_err());
    assert!(MAMA::new_checked(0.3, 0.4).is_err());
    assert!(MAMA::new_checked(f64::NAN, 0.05).is_err());
    assert!(MAMA::new_checked(0.5, f64::NAN).is_err());
}

#[test]
fn mavp() {
    let c = &market().close;
    let p10 = vec![10.0; N];
    let batch = MAVP::compute_pair(c, &p10, 2, 30).unwrap();
    let mut ind = MAVP::default();
    let s = run(ind.clone(), |x, i| vec![x.update(c[i], p10[i])]);
    check("MAVP", &s[0], &batch, 0.0);
    reference(
        "MAVP(10; 2, 30)",
        &batch,
        &[(0, 99.97211632394199), (1, 100.180459962557), (5, 100.73852840617977), (100, 99.03677678580729), (400, 103.89765273593068), (799, 95.73769509404481)],
        1e-9,
    );
    let b2 = MAVP::compute_pair(c, &vec![7.0; N], 3, 20).unwrap();
    reference("MAVP(7; 3, 20)", &b2, &[(0, 99.97211632394202), (3, 100.48759801844058), (799, 95.73910853502623)], 1e-9);
    // A period above the maximum is clamped to it.
    let b3 = MAVP::compute_pair(c, &vec![50.0; N], 3, 20).unwrap();
    reference("MAVP(50; 3, 20)", &b3, &[(2, 100.38025701551189), (799, 95.71177465940937)], 1e-9);

    // A varying period: streaming == batch.
    let pv: Vec<f64> = (0..N).map(|i| 2.0 + (i % 37) as f64 * 0.75).collect();
    let bv = MAVP::compute_pair(c, &pv, 2, 30).unwrap();
    let sv = run(MAVP::default(), |x, i| vec![x.update(c[i], pv[i])]);
    check("MAVP varying", &sv[0], &bv, 0.0);

    assert!(MAVP::new_checked(0, 30).is_err());
    assert!(MAVP::new_checked(2, 0).is_err());
    assert!(MAVP::new_checked(5, 4).is_err());
    assert!(MAVP::compute_pair(&[1.0, 2.0], &[3.0], 2, 30).is_err());

    assert!(!ind.initialized());
    ind.update(10.0, 5.0);
    let v = ind.value();
    assert_eq!(ind.update(f64::NAN, 5.0), v);
    assert_eq!(ind.update(11.0, f64::NAN), v);
    let gappy = MAVP::compute_pair(&[100.0, 101.0, f64::NAN, 102.0], &[5.0, f64::NAN, 5.0, 5.0], 2, 30).unwrap();
    let clean = MAVP::compute_pair(&[100.0, 102.0], &[5.0, 5.0], 2, 30).unwrap();
    assert!(gappy[1].is_nan() && gappy[2].is_nan());
    assert_eq!(gappy[3].to_bits(), clean[1].to_bits());
    ind.reset();
    assert!(!ind.has_inputs() && ind.value().is_nan());
    let again = run(ind, |x, i| vec![x.update(c[i], p10[i])]);
    check("MAVP after reset", &again[0], &batch, 0.0);
}

#[test]
fn mcnma() {
    let c = &market().close;
    let batch = MCNMA::compute_slice(c, 14).unwrap();
    common_checks("MCNMA", MCNMA::new_checked(14).unwrap(), &batch, |d| MCNMA::compute_slice(d, 14).unwrap());
    reference(
        "MCNMA(14)",
        &batch,
        &[(0, 99.97211632394202), (1, 100.19040258345788), (5, 101.13916805156487), (100, 99.54306541396403), (400, 104.13539812654697), (799, 95.6343214186374)],
        1e-9,
    );
    let b5 = MCNMA::compute_slice(c, 5).unwrap();
    reference("MCNMA(5)", &b5, &[(0, 99.97211632394202), (3, 100.66145275984503), (799, 95.79374812132376)], 1e-9);
    assert!(MCNMA::new_checked(0).is_err());
}

#[test]
fn nma() {
    let c = &market().close;
    let batch = NMA::compute_slice(c, 40).unwrap();
    common_checks("NMA", NMA::new_checked(40).unwrap(), &batch, |d| NMA::compute_slice(d, 40).unwrap());
    reference(
        "NMA(40)",
        &batch,
        &[
            (0, 99.97211632394202),
            (1, 100.12920525670602),
            (5, 100.65358161771496),
            (39, 100.41758864078841),
            (40, 100.38885374680318),
            (100, 99.0415806911347),
            (400, 103.86972531313361),
            (799, 95.73916635376226),
        ],
        1e-9,
    );
    let b10 = NMA::compute_slice(c, 10).unwrap();
    reference("NMA(10)", &b10, &[(0, 99.97211632394202), (3, 100.3959265873817), (799, 95.74914185602783)], 1e-9);
    assert!(NMA::new_checked(0).is_err());
}

#[test]
fn qema() {
    let c = &market().close;
    let batch = QEMA::compute_slice(c, 20).unwrap();
    common_checks("QEMA", QEMA::new_checked(20).unwrap(), &batch, |d| QEMA::compute_slice(d, 20).unwrap());
    reference(
        "QEMA(20)",
        &batch,
        &[(0, 99.97211632394198), (1, 100.31732695388072), (5, 101.08060741467416), (100, 99.08521512394246), (400, 103.96275775843715), (799, 95.74538876418745)],
        1e-9,
    );
    let b7 = QEMA::compute_slice(c, 7).unwrap();
    reference("QEMA(7)", &b7, &[(0, 99.97211632394205), (3, 100.6629489271492), (799, 95.7254892647015)], 1e-9);
    let b1 = QEMA::compute_slice(c, 1).unwrap();
    reference("QEMA(1)", &b1, &[(0, 99.97211632394205), (3, 100.5919709036692), (799, 95.75869891764036)], 1e-9);
    assert!(QEMA::new_checked(0).is_err());
}

#[test]
fn rema() {
    let c = &market().close;
    let batch = REMA::compute_slice(c, 10, 0.5).unwrap();
    common_checks("REMA", REMA::default(), &batch, |d| REMA::compute_slice(d, 10, 0.5).unwrap());
    reference(
        "REMA(10, 0.5)",
        &batch,
        &[(0, 99.97211632394202), (1, 100.00655328900234), (5, 100.27980561492859), (100, 99.13177116853981), (400, 103.80850616736393), (799, 95.7111998078066)],
        1e-9,
    );
    let b2 = REMA::compute_slice(c, 6, 0.8).unwrap();
    reference("REMA(6, 0.8)", &b2, &[(0, 99.97211632394202), (3, 100.30088067598938), (799, 95.7401557877362)], 1e-9);
    assert!(REMA::new_checked(0, 0.5).is_err());
    assert!(REMA::new_checked(10, -0.1).is_err());
    assert!(REMA::new_checked(10, 1.1).is_err());
    assert!(REMA::new_checked(10, f64::NAN).is_err());
}

#[test]
fn rgma() {
    let c = &market().close;
    let batch = RGMA::compute_slice(c, 10, 3).unwrap();
    common_checks("RGMA", RGMA::default(), &batch, |d| RGMA::compute_slice(d, 10, 3).unwrap());
    reference(
        "RGMA(10, 3)",
        &batch,
        &[(0, 99.97211632394202), (1, 99.98186773847965), (5, 100.20847255771297), (100, 98.83603462284994), (400, 103.80018752026592), (799, 95.76134244485894)],
        1e-9,
    );
    let b2 = RGMA::compute_slice(c, 20, 5).unwrap();
    reference("RGMA(20, 5)", &b2, &[(0, 99.97211632394202), (3, 99.97452412342798), (799, 95.60538790832777)], 1e-9);
    assert!(RGMA::new_checked(0, 3).is_err());
    assert!(RGMA::new_checked(10, 0).is_err());
    assert!(RGMA::new_checked(10, 11).is_err());
}

#[test]
fn trama() {
    let bars = market().bars();
    let batch = TRAMA::compute_bars(&bars, 14).unwrap();
    bar_checks("TRAMA", TRAMA::new_checked(14).unwrap(), &batch, |x| x.value(), |b| TRAMA::compute_bars(b, 14).unwrap());
    reference(
        "TRAMA(14)",
        &batch,
        &[
            (0, 99.97211632394202),
            (1, f64::NAN),
            (2, 100.74089893375069),
            (12, 100.62915570967311),
            (13, 100.62915570967311),
            (14, 100.62915570967311),
            (100, 99.00073577574763),
            (400, 103.75083211137537),
            (799, 95.83532018461051),
        ],
        1e-9,
    );
    let b5 = TRAMA::compute_bars(&bars, 5).unwrap();
    reference(
        "TRAMA(5)",
        &b5,
        &[(0, 99.97211632394202), (1, f64::NAN), (3, f64::NAN), (4, 100.97302772536413), (5, 100.97803360786477), (799, 95.79874591739105)],
        1e-9,
    );
    assert!(TRAMA::new_checked(0).is_err());
}

#[test]
fn vama() {
    let bars = market().bars();
    let batch = VAMA::compute_bars(&bars, 20, 10, 50, 5, 100).unwrap();
    bar_checks("VAMA", VAMA::default(), &batch, |x| x.value(), |b| VAMA::compute_bars(b, 20, 10, 50, 5, 100).unwrap());
    reference(
        "VAMA(20, 10, 50, 5, 100)",
        &batch,
        &[(0, 99.97211632394202), (1, 100.16151963177384), (5, 100.62118526903534), (100, 98.89845370180916), (400, 103.9223019063556), (799, 95.6478705578545)],
        1e-9,
    );
    let b2 = VAMA::compute_bars(&bars, 10, 5, 30, 3, 40).unwrap();
    reference("VAMA(10, 5, 30, 3, 40)", &b2, &[(0, 99.97211632394202), (3, 100.4139772752419), (799, 95.83952667615394)], 1e-9);
    assert!(VAMA::new_checked(0, 10, 50, 5, 100).is_err());
    assert!(VAMA::new_checked(20, 0, 50, 5, 100).is_err());
    assert!(VAMA::new_checked(20, 10, 0, 5, 100).is_err());
    assert!(VAMA::new_checked(20, 10, 50, 0, 100).is_err());
    assert!(VAMA::new_checked(20, 10, 50, 5, 0).is_err());
    assert!(VAMA::new_checked(20, 10, 50, 50, 40).is_err());
}

#[test]
fn yzvama() {
    let bars = market().bars();
    let batch = YZVAMA::compute_bars(&bars, 3, 50, 100, 5, 100).unwrap();
    bar_checks("YZVAMA", YZVAMA::default(), &batch, |x| x.value(), |b| YZVAMA::compute_bars(b, 3, 50, 100, 5, 100).unwrap());
    reference(
        "YZVAMA(3, 50, 100, 5, 100)",
        &batch,
        &[(0, 99.97211632394202), (1, 100.16151963177384), (5, 100.750999058054), (100, 99.70322591301554), (400, 103.3872311448213), (799, 95.91875886782638)],
        1e-9,
    );
    let b2 = YZVAMA::compute_bars(&bars, 5, 10, 30, 3, 40).unwrap();
    reference("YZVAMA(5, 10, 30, 3, 40)", &b2, &[(0, 99.97211632394202), (3, 100.4139772752419), (799, 95.559012522405)], 1e-9);
    assert!(YZVAMA::new_checked(0, 50, 100, 5, 100).is_err());
    assert!(YZVAMA::new_checked(3, 0, 100, 5, 100).is_err());
    assert!(YZVAMA::new_checked(3, 50, 0, 5, 100).is_err());
    assert!(YZVAMA::new_checked(3, 50, 100, 0, 100).is_err());
    assert!(YZVAMA::new_checked(3, 50, 100, 5, 0).is_err());
    assert!(YZVAMA::new_checked(3, 50, 100, 50, 40).is_err());
    // An invalid open is skipped too.
    let mut y = YZVAMA::default();
    y.update_bar(&bars[0]);
    let v = y.value();
    assert_eq!(y.update_ohlc(f64::NAN, 101.0, 99.0, 100.0), v);
}

#[test]
fn zltema() {
    let c = &market().close;
    let batch = ZLTEMA::compute_slice(c, 10).unwrap();
    common_checks("ZLTEMA", ZLTEMA::new_checked(10).unwrap(), &batch, |d| ZLTEMA::compute_slice(d, 10).unwrap());
    reference(
        "ZLTEMA(10)",
        &batch,
        &[(0, 320.35839708862864), (1, 222.1179696612166), (5, 105.48118571500459), (100, 99.78299515734777), (400, 104.2876804531013), (799, 95.55378108074699)],
        1e-9,
    );
    let b3 = ZLTEMA::compute_slice(c, 3).unwrap();
    reference("ZLTEMA(3)", &b3, &[(0, 121.98966034248986), (3, 99.22241416544435), (799, 95.78531996767038)], 1e-9);
    assert!(ZLTEMA::new_checked(0).is_err());
}
