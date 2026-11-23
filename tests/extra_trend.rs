//! Trend dynamics indicators ported from mihakralj/pinescript: streaming = batch, reference
//! values from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, Market};
use taflow::trend::extra::*;
use taflow::{BarIndicator, Indicator, ValueIndicator};

const NAN: f64 = f64::NAN;

/// `(high + low + close) / 3` of every bar (the default price of TTM and HT_TRENDMODE).
fn hlc3(m: &Market) -> Vec<f64> {
    (0..m.close.len()).map(|i| (m.high[i] + m.low[i] + m.close[i]) / 3.0).collect()
}

/// Checks that a non-finite input leaves the state unchanged (the next good input gives the
/// same result with or without it) and that `reset()` empties the indicator. `good` feeds
/// a finite input and `bad` a non-finite one; both return the main output.
fn skip_and_reset<T: Indicator + Clone>(name: &str, mut used: T, good: impl Fn(&mut T) -> f64, bad: impl Fn(&mut T) -> f64) {
    let next = good(&mut used.clone());
    let mut skipped = used.clone();
    let held = bad(&mut skipped);
    assert!(held.is_nan() || held.to_bits() == bad(&mut skipped.clone()).to_bits(), "{name}: bad input changed the value");
    assert_eq!(good(&mut skipped).to_bits(), next.to_bits(), "{name}: bad input changed the state");
    used.reset();
    assert!(!used.has_inputs() && !used.initialized(), "{name}: reset");
}

#[test]
fn amat() {
    let m = market();
    let c = &m.close;
    let (t, s) = AMAT::compute_slice(c, 10, 50).unwrap();
    let step = |x: &mut AMAT, i: usize| {
        x.update_raw(c[i]);
        vec![x.trend(), x.strength()]
    };
    let cols = run(AMAT::default(), step);
    check("AMAT trend", &cols[0], &t, 0.0);
    check("AMAT strength", &cols[1], &s, 0.0);
    reference("AMAT trend", &t, &[(0, 0.0), (1, 1.0), (2, 1.0), (30, 0.0), (100, 0.0), (400, 1.0), (799, 0.0)], 1e-9);
    reference(
        "AMAT strength",
        &s,
        &[(0, 0.0), (1, 0.05402580748233559), (2, 0.1516840256178699), (30, 0.05262341060053063), (100, 0.5653286464299588), (400, 0.26105318033844555), (799, 0.09886684257029)],
        1e-9,
    );
    let (t2, s2) = AMAT::compute_slice(c, 5, 20).unwrap();
    reference("AMAT(5, 20) trend", &t2, &[(0, 0.0), (1, 1.0), (50, 1.0), (400, 1.0), (799, 1.0)], 1e-9);
    reference(
        "AMAT(5, 20) strength",
        &s2,
        &[(0, 0.0), (1, 0.09018466238879148), (50, 0.4505551389321607), (400, 0.15706830375232958), (799, 0.020320153951315343)],
        1e-9,
    );
    assert!(AMAT::new_checked(0, 50).is_err() && AMAT::new_checked(10, 1).is_err());
    let mut used = AMAT::default();
    c.iter().for_each(|&x| {
        used.update_raw(x);
    });
    skip_and_reset("AMAT", used.clone(), |x| x.update_raw(c[0]), |x| x.update_raw(NAN));
    used.reset();
    check("AMAT after reset", &run(used, step)[1], &s, 0.0);
}

#[test]
fn dmx() {
    let m = market();
    let bars = m.bars();
    let b = DMX::compute_bars(&bars, 14).unwrap();
    let step = |x: &mut DMX, i: usize| {
        x.update_bar(&bars[i]);
        vec![x.value()]
    };
    check("DMX", &run(DMX::default(), step)[0], &b, 0.0);
    reference(
        "DMX",
        &b,
        &[(0, 0.0), (1, 0.10541700465621544), (2, 0.7602434413070536), (10, 0.38383495245768945), (100, 0.011188052189278458), (400, 0.3471032107801541), (799, -0.09491984274488559)],
        1e-9,
    );
    let b2 = DMX::compute_bars(&bars, 7).unwrap();
    reference("DMX(7)", &b2, &[(0, 0.0), (1, 0.2899169921875), (5, 1.003444400074336), (400, 0.5194921482604467), (799, -0.23450003689288115)], 1e-9);
    assert!(DMX::new_checked(0).is_err());
    let mut used = DMX::default();
    bars.iter().for_each(|bar| used.update_bar(bar));
    skip_and_reset("DMX", used.clone(), |x| x.update_hl(m.high[0], m.low[0]), |x| x.update_hl(NAN, m.low[0]));
    used.reset();
    check("DMX after reset", &run(used, step)[0], &b, 0.0);
}

#[test]
fn ghla() {
    let m = market();
    let bars = m.bars();
    let (l, t) = GHLA::compute_bars(&bars, 3).unwrap();
    let step = |x: &mut GHLA, i: usize| {
        x.update_bar(&bars[i]);
        vec![if x.initialized() { x.value() } else { NAN }, x.trend()]
    };
    let cols = run(GHLA::default(), step);
    check("GHLA line", &cols[0], &l, 0.0);
    check("GHLA trend", &cols[1], &t, 0.0);
    reference(
        "GHLA",
        &l,
        &[(0, NAN), (1, NAN), (2, 99.78713671121027), (3, 100.07874117853122), (9, 101.14339097540011), (100, 98.82486234861267), (400, 103.65138738243765), (786, 95.57798900560404), (799, 95.30801544393444)],
        1e-9,
    );
    reference("GHLA trend", &t, &[(0, 1.0), (1, 1.0), (2, 1.0), (9, -1.0), (100, 1.0), (786, -1.0), (799, 1.0)], 0.0);
    let (l2, t2) = GHLA::compute_bars(&bars, 10).unwrap();
    reference("GHLA(10)", &l2, &[(8, NAN), (9, 100.15626142999301), (10, 100.22865628862161), (21, 101.53230243430046), (400, 103.41865884262636), (799, 95.42154526351659)], 1e-9);
    reference("GHLA(10) trend", &t2, &[(0, 1.0), (8, 1.0), (21, -1.0), (799, 1.0)], 0.0);
    assert!(GHLA::new_checked(0).is_err() && GHLA::new_checked(101).is_err());
    let mut used = GHLA::default();
    bars.iter().for_each(|bar| used.update_bar(bar));
    let (h0, l0, c0) = (m.high[0], m.low[0], m.close[0]);
    skip_and_reset("GHLA", used.clone(), |x| x.update_hlc(h0, l0, c0), |x| x.update_hlc(h0, l0, NAN));
    used.reset();
    check("GHLA after reset", &run(used, step)[0], &l, 0.0);
}

#[test]
fn ht_trendmode() {
    let m = market();
    let src = hlc3(&m);
    let b = HT_TRENDMODE::compute_slice(&src).unwrap();
    let step = |x: &mut HT_TRENDMODE, i: usize| {
        x.update_raw(src[i]);
        vec![x.value()]
    };
    check("HT_TRENDMODE", &run(HT_TRENDMODE::default(), step)[0], &b, 0.0);
    reference("HT_TRENDMODE", &b, &[(0, 0.0), (1, 0.0), (10, 0.0), (50, 1.0), (100, 0.0), (400, 1.0), (799, 0.0)], 0.0);
    let b2 = HT_TRENDMODE::compute_slice(&m.close).unwrap();
    reference("HT_TRENDMODE close", &b2, &[(0, 0.0), (20, 1.0), (100, 0.0), (400, 1.0), (799, 0.0)], 0.0);
    let mut used = HT_TRENDMODE::default();
    src.iter().for_each(|&x| {
        used.update_raw(x);
    });
    let inst = used.inst_period();
    skip_and_reset("HT_TRENDMODE", used.clone(), |x| x.update_raw(src[0]), |x| x.update_raw(f64::INFINITY));
    let mut skipped = used.clone();
    skipped.update_raw(NAN);
    assert_eq!(skipped.inst_period().to_bits(), inst.to_bits());
    used.reset();
    check("HT_TRENDMODE after reset", &run(used, step)[0], &b, 0.0);
}

#[test]
fn pfe() {
    let c = &market().close;
    let b = PFE::compute_slice(c, 10, 5).unwrap();
    let step = |x: &mut PFE, i: usize| {
        x.update_raw(c[i]);
        vec![if x.initialized() { x.value() } else { NAN }]
    };
    check("PFE", &run(PFE::default(), step)[0], &b, 0.0);
    reference(
        "PFE",
        &b,
        &[(0, NAN), (9, NAN), (10, 96.54992202585544), (11, 173.97687993707186), (100, 57.15954219350532), (400, 61.1849877260695), (799, 24.397704399590566)],
        1e-9,
    );
    let b2 = PFE::compute_slice(c, 20, 3).unwrap();
    reference("PFE(20, 3)", &b2, &[(19, NAN), (20, 96.50529201437791), (21, 128.64071515983736), (400, 94.55994023112609), (799, 96.26461262319191)], 1e-9);
    assert!(PFE::new_checked(1, 5).is_err() && PFE::new_checked(201, 5).is_err());
    assert!(PFE::new_checked(10, 0).is_err() && PFE::new_checked(10, 101).is_err());
    let mut used = PFE::default();
    c.iter().for_each(|&x| {
        used.update_raw(x);
    });
    skip_and_reset("PFE", used.clone(), |x| x.update_raw(c[0]), |x| x.update_raw(NAN));
    used.reset();
    check("PFE after reset", &run(used, step)[0], &b, 0.0);
}

#[test]
fn qstick() {
    let m = market();
    let bars = m.bars();
    for (length, ema, refs) in [
        (
            14,
            false,
            vec![(0, -0.027883676057982143), (1, 0.1754614698028263), (13, 0.06497267704916254), (14, 0.09600771763419706), (100, 0.0354254719477873), (400, -0.015260960709252711), (799, 0.037322972682305125)],
        ),
        (9, true, vec![(0, -0.005576735211596429), (1, 0.0712999349634498), (8, 0.012993571842406066), (400, 0.04656032784058749), (799, 0.004764588948811377)]),
    ] {
        let b = QSTICK::compute_pair(&m.open, &m.close, length, ema).unwrap();
        let step = |x: &mut QSTICK, i: usize| {
            x.update_bar(&bars[i]);
            vec![x.value()]
        };
        let ind = QSTICK::new_checked(length, ema).unwrap();
        check("QSTICK", &run(ind.clone(), step)[0], &b, 0.0);
        reference(&format!("QSTICK({length}, {ema})"), &b, &refs, 1e-9);
        let mut used = ind;
        bars.iter().for_each(|bar| used.update_bar(bar));
        skip_and_reset("QSTICK", used.clone(), |x| x.update(m.open[0], m.close[0]), |x| x.update(m.open[0], NAN));
        used.reset();
        check("QSTICK after reset", &run(used, step)[0], &b, 0.0);
    }
    assert!(QSTICK::new_checked(0, false).is_err());
    assert!(QSTICK::compute_pair(&m.open[1..], &m.close, 14, false).is_err());
}

#[test]
fn ravi() {
    let c = &market().close;
    let b = RAVI::compute_slice(c, 7, 65).unwrap();
    let step = |x: &mut RAVI, i: usize| {
        x.update_raw(c[i]);
        vec![if x.initialized() { x.value() } else { NAN }]
    };
    check("RAVI", &run(RAVI::default(), step)[0], &b, 0.0);
    reference(
        "RAVI",
        &b,
        &[(0, NAN), (63, NAN), (64, 0.20788856372016506), (65, 0.05738723332272713), (100, 0.9812425364557578), (400, 0.48064656379405724), (799, 0.11961081031897551)],
        1e-9,
    );
    let b2 = RAVI::compute_slice(c, 5, 20).unwrap();
    reference("RAVI(5, 20)", &b2, &[(18, NAN), (19, 0.5034405305783904), (20, 0.42338934565563185), (400, 0.09061943939299102), (799, 0.02568688722721107)], 1e-9);
    assert!(RAVI::new_checked(0, 65).is_err() && RAVI::new_checked(7, 1).is_err() && RAVI::new_checked(65, 65).is_err());
    let mut used = RAVI::default();
    c.iter().for_each(|&x| {
        used.update_raw(x);
    });
    skip_and_reset("RAVI", used.clone(), |x| x.update_raw(c[0]), |x| x.update_raw(NAN));
    used.reset();
    check("RAVI after reset", &run(used, step)[0], &b, 0.0);
}

#[test]
fn ttm() {
    let m = market();
    let src = hlc3(&m);
    let (t, u, l, d) = TTM::compute_slice(&src, 6).unwrap();
    let step = |x: &mut TTM, i: usize| {
        x.update_raw(src[i]);
        vec![x.value(), x.upper(), x.lower(), x.trend()]
    };
    let cols = run(TTM::default(), step);
    for (k, (name, batch)) in [("ttm", &t), ("upper", &u), ("lower", &l), ("trend", &d)].into_iter().enumerate() {
        check(&format!("TTM {name}"), &cols[k], batch, 0.0);
    }
    reference("TTM", &t, &[(0, 99.84849224214234), (1, 99.95612392388225), (2, 100.12745014814071), (100, 99.09600079169077), (400, 103.92725302177023), (799, 95.71900437041018)], 1e-9);
    reference("TTM upper", &u, &[(0, 99.84849224214234), (1, 100.06387162719297), (2, 100.29907002799492), (100, 99.2719716001264), (400, 104.02845146568836), (799, 95.7495170763244)], 1e-9);
    reference("TTM lower", &l, &[(0, 99.84849224214234), (1, 99.84837622057152), (2, 99.9558302682865), (100, 98.92002998325513), (400, 103.82605457785209), (799, 95.68849166449596)], 1e-9);
    reference("TTM trend", &d, &[(0, 0.0), (1, 1.0), (2, 1.0), (100, 1.0), (400, 1.0), (799, -1.0)], 0.0);
    let (t2, u2, _, _) = TTM::compute_slice(&m.close, 10).unwrap();
    reference("TTM(10) close", &t2, &[(0, 99.97211632394202), (1, 100.04099025406268), (400, 103.89765273593068), (799, 95.73769509404481)], 1e-9);
    reference("TTM(10) close upper", &u2, &[(0, 99.97211632394202), (1, 100.10991163359648), (400, 103.9414820177838), (799, 95.7423628379667)], 1e-9);
    assert!(TTM::new_checked(0).is_err());
    let mut used = TTM::default();
    src.iter().for_each(|&x| {
        used.update_raw(x);
    });
    skip_and_reset("TTM", used.clone(), |x| x.update_raw(src[0]), |x| x.update_raw(NAN));
    used.reset();
    check("TTM after reset", &run(used, step)[1], &u, 0.0);
}

#[test]
fn vhf() {
    let c = &market().close;
    let b = VHF::compute_slice(c, 28).unwrap();
    let step = |x: &mut VHF, i: usize| {
        x.update_raw(c[i]);
        vec![if x.initialized() { x.value() } else { NAN }]
    };
    check("VHF", &run(VHF::default(), step)[0], &b, 0.0);
    reference(
        "VHF",
        &b,
        &[(0, NAN), (27, NAN), (28, 0.22434116468281545), (29, 0.18712373782955488), (100, 0.3244828846853769), (400, 0.23274828984125961), (799, 0.19611942986168807)],
        1e-9,
    );
    let b2 = VHF::compute_slice(c, 10).unwrap();
    reference("VHF(10)", &b2, &[(9, NAN), (10, 0.49243285443830886), (11, 0.3830622751488663), (400, 0.4403673891524675), (799, 0.31562699644008435)], 1e-9);
    assert!(VHF::new_checked(1).is_err() && VHF::new_checked(0).is_err());
    let mut used = VHF::default();
    c.iter().for_each(|&x| {
        used.update_raw(x);
    });
    skip_and_reset("VHF", used.clone(), |x| x.update_raw(c[0]), |x| x.update_raw(NAN));
    used.reset();
    check("VHF after reset", &run(used, step)[0], &b, 0.0);
}

#[test]
fn adxr_capped() {
    let m = market();
    let bars = m.bars();
    let (r, a, p, n) = ADXR_CAPPED::compute_bars(&bars, 14, 14).unwrap();
    let step = |x: &mut ADXR_CAPPED, i: usize| {
        x.update_bar(&bars[i]);
        vec![x.value(), x.adx(), x.plus_di(), x.minus_di()]
    };
    let cols = run(ADXR_CAPPED::default(), step);
    for (k, (name, batch)) in [("adxr", &r), ("adx", &a), ("+di", &p), ("-di", &n)].into_iter().enumerate() {
        check(&format!("ADXR_CAPPED {name}"), &cols[k], batch, 0.0);
    }
    reference(
        "ADXR_CAPPED",
        &r,
        &[(0, NAN), (1, 50.00000000000003), (2, 50.00000000000001), (14, 28.12891855113717), (15, 77.95765489181606), (100, 20.304535946946192), (400, 18.279015712643897), (799, 14.642934100011246)],
        1e-9,
    );
    reference("ADXR_CAPPED adx", &a, &[(0, NAN), (1, 100.00000000000006), (2, 100.00000000000001), (100, 20.939015338509677), (400, 22.67132221693301), (799, 12.112693496461626)], 1e-9);
    reference("ADXR_CAPPED +di", &p, &[(0, NAN), (1, 4.442830576707116), (2, 6.334058031378455), (100, 17.76531767096912), (400, 25.566680360370235), (799, 10.381798535501147)], 1e-9);
    reference("ADXR_CAPPED -di", &n, &[(0, NAN), (1, 0.0), (2, 0.0), (100, 14.3833181728935), (400, 9.747131909188715), (799, 14.948997315790255)], 1e-9);
    let (r2, a2, _, _) = ADXR_CAPPED::compute_bars(&bars, 10, 5).unwrap();
    reference("ADXR_CAPPED(10, 5)", &r2, &[(0, NAN), (1, 50.00000000000001), (5, 50.00000000000002), (6, 96.21978057404117), (400, 26.49649178312884), (799, 11.974120721298366)], 1e-9);
    reference("ADXR_CAPPED(10, 5) adx", &a2, &[(0, NAN), (1, 100.00000000000001), (400, 31.203542215480603), (799, 13.222076807511375)], 1e-9);
    assert!(ADXR_CAPPED::new_checked(0, 14).is_err() && ADXR_CAPPED::new_checked(14, 0).is_err());
    let mut used = ADXR_CAPPED::default();
    bars.iter().for_each(|bar| used.update_bar(bar));
    let (h0, l0, c0) = (m.high[0], m.low[0], m.close[0]);
    skip_and_reset("ADXR_CAPPED", used.clone(), |x| x.update_hlc(h0, l0, c0), |x| x.update_hlc(NAN, l0, c0));
    used.reset();
    check("ADXR_CAPPED after reset", &run(used, step)[0], &r, 0.0);
}

#[test]
fn aroon_pw() {
    let m = market();
    let bars = m.bars();
    let (u, d, o) = AROON_PW::compute_bars(&bars, 25).unwrap();
    let step = |x: &mut AROON_PW, i: usize| {
        x.update_bar(&bars[i]);
        vec![x.up(), x.down(), x.value()]
    };
    let cols = run(AROON_PW::default(), step);
    for (k, (name, batch)) in [("up", &u), ("down", &d), ("osc", &o)].into_iter().enumerate() {
        check(&format!("AROON_PW {name}"), &cols[k], batch, 0.0);
    }
    reference("AROON_PW up", &u, &[(0, NAN), (23, NAN), (24, 84.0), (25, 80.0), (100, 20.0), (400, 24.0), (799, 68.0)], 1e-9);
    reference("AROON_PW down", &d, &[(0, NAN), (23, NAN), (24, 4.0), (25, 96.0), (100, 72.0), (400, 12.0), (799, 8.0)], 1e-9);
    reference("AROON_PW osc", &o, &[(0, NAN), (23, NAN), (24, 80.0), (25, -16.0), (100, -52.0), (400, 12.0), (799, 60.0)], 1e-9);
    let (u2, _, o2) = AROON_PW::compute_bars(&bars, 10).unwrap();
    reference("AROON_PW(10) up", &u2, &[(8, NAN), (9, 60.0), (10, 50.0), (400, 100.0), (799, 20.0)], 1e-9);
    reference("AROON_PW(10) osc", &o2, &[(8, NAN), (9, 50.0), (10, 40.0), (400, 60.0), (799, -80.0)], 1e-9);
    assert!(AROON_PW::new_checked(0).is_err());
    let mut used = AROON_PW::default();
    bars.iter().for_each(|bar| used.update_bar(bar));
    skip_and_reset("AROON_PW", used.clone(), |x| x.update_hl(m.high[0], m.low[0]), |x| x.update_hl(m.high[0], NAN));
    used.reset();
    check("AROON_PW after reset", &run(used, step)[0], &u, 0.0);
}
