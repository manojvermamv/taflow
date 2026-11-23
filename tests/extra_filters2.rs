//! Digital filters ported from mihakralj/pinescript (group 2): streaming = batch, reference
//! values from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run};
use taflow::filters::extra::*;
use taflow::ValueIndicator;

const NAN: f64 = f64::NAN;

/// Streaming output of `ind` over `data` (NaN while not initialized).
fn stream<T: ValueIndicator>(ind: T, data: &[f64]) -> Vec<f64> {
    run(ind, |x, i| {
        x.update_raw(data[i]);
        vec![if x.initialized() { x.value() } else { NAN }]
    })
    .remove(0)
}

/// Streaming equals batch bit for bit; after `reset()` the indicator is empty and gives the
/// same outputs again; a non-finite input leaves the state unchanged.
fn stream_batch_reset<T: ValueIndicator + Clone>(name: &str, ind: T, data: &[f64], batch: &[f64]) {
    let first = stream(ind.clone(), data);
    check(name, &first, batch, 0.0);
    let mut used = ind.clone();
    for &x in data {
        used.update_raw(x);
    }
    let before = used.value();
    assert_eq!(used.update_raw(f64::NAN).to_bits(), before.to_bits(), "{name}: NaN input changed the value");
    let next_a = used.clone().update_raw(data[0]);
    let mut skipped = used.clone();
    skipped.update_raw(f64::INFINITY);
    assert_eq!(skipped.update_raw(data[0]).to_bits(), next_a.to_bits(), "{name}: non-finite input changed the state");
    used.reset();
    assert!(!used.has_inputs() && !used.initialized() && used.value().is_nan(), "{name}: reset");
    let again = stream(used, data);
    check(&format!("{name} after reset"), &again, &first, 0.0);
}

#[test]
fn lms() {
    let c = &market().close;
    let b = LMS::compute_slice(c, 16, 0.5).unwrap();
    stream_batch_reset("LMS", LMS::default(), c, &b);
    reference(
        "LMS(16, 0.5)",
        &b,
        &[(0, NAN), (15, NAN), (16, 101.26283682630122), (17, 101.64429102985947), (100, 99.3290725616163), (400, 104.08821785025467), (799, 95.7687937635791)],
        1e-9,
    );
    let b2 = LMS::compute_slice(c, 5, 1.2).unwrap();
    reference("LMS(5, 1.2)", &b2, &[(4, NAN), (5, 101.3883336820412), (6, 101.13384202633902), (799, 96.24263280284795)], 1e-9);
    assert!(LMS::new_checked(1, 0.5).is_err() && LMS::new_checked(129, 0.5).is_err());
    assert!(LMS::new_checked(16, 0.0).is_err() && LMS::new_checked(16, 2.0).is_err() && LMS::new_checked(16, NAN).is_err());
}

#[test]
fn rls() {
    let c = &market().close;
    let b = RLS::compute_slice(c, 16, 0.99).unwrap();
    stream_batch_reset("RLS", RLS::default(), c, &b);
    reference(
        "RLS(16, 0.99)",
        &b,
        &[(0, NAN), (1, NAN), (2, 100.73106611841878), (3, 101.13238945907399), (100, 99.22455178126835), (400, 104.04603616744576), (799, 95.79389740137182)],
        1e-9,
    );
    let b2 = RLS::compute_slice(c, 6, 0.95).unwrap();
    reference("RLS(6, 0.95)", &b2, &[(1, NAN), (2, 100.73107393950346), (3, 101.13238946095447), (799, 77.10204602999947)], 1e-9);
    assert!(RLS::new_checked(1, 0.99).is_err() && RLS::new_checked(65, 0.99).is_err());
    assert!(RLS::new_checked(16, 0.0).is_err() && RLS::new_checked(16, 1.01).is_err() && RLS::new_checked(16, NAN).is_err());
    assert!(RLS::new_checked(16, 1.0).is_ok());
}

#[test]
fn loess() {
    let c = &market().close;
    let b = LOESS::compute_slice(c, 7).unwrap();
    stream_batch_reset("LOESS", LOESS::default(), c, &b);
    reference(
        "LOESS(7)",
        &b,
        &[
            (0, 99.97211632394202),
            (1, NAN),
            (2, 99.59330970827841),
            (3, 99.97077854210089),
            (6, 100.75438127536866),
            (100, 99.01691132551245),
            (400, 103.97071816905283),
            (799, 95.65668590331391),
        ],
        1e-9,
    );
    let b2 = LOESS::compute_slice(c, 21).unwrap();
    reference("LOESS(21)", &b2, &[(1, NAN), (2, 96.94166339863017), (3, 97.30163999556456), (799, 95.72655428291428)], 1e-9);
    assert!(LOESS::new_checked(1).is_err() && LOESS::new_checked(8).is_err() && LOESS::new_checked(1001).is_err());
}

#[test]
fn nw() {
    let c = &market().close;
    let b = NW::compute_slice(c, 64, 8.0).unwrap();
    stream_batch_reset("NW", NW::default(), c, &b);
    reference(
        "NW(64, 8)",
        &b,
        &[(0, 99.97211632394202), (1, 100.16225948468198), (2, 100.35862998303574), (5, 100.64564636278854), (100, 98.91087436390688), (400, 103.8468489499286), (799, 95.75004697712687)],
        1e-9,
    );
    let b2 = NW::compute_slice(c, 20, 3.5).unwrap();
    reference("NW(20, 3.5)", &b2, &[(0, 99.97211632394202), (1, 100.16538446885859), (2, 100.37520972744818), (799, 95.72891672777499)], 1e-9);
    assert!(NW::new_checked(0, 8.0).is_err() && NW::new_checked(64, 0.05).is_err() && NW::new_checked(64, NAN).is_err());
}

#[test]
fn sgf() {
    let c = &market().close;
    let b = SGF::compute_slice(c, 21, 2).unwrap();
    stream_batch_reset("SGF", SGF::default(), c, &b);
    reference(
        "SGF(21, 2)",
        &b,
        &[
            (0, 99.972116323942),
            (1, 100.234367057863),
            (2, 100.64544039565511),
            (5, 99.2584145768759),
            (20, 100.8150950429068),
            (100, 98.58580105329953),
            (400, 103.75782190434141),
            (799, 95.78103918595879),
        ],
        1e-9,
    );
    let b2 = SGF::compute_slice(c, 11, 4).unwrap();
    reference("SGF(11, 4)", &b2, &[(0, 99.97211632394203), (1, 100.24720609265684), (2, 100.5900084071696), (799, 95.76764227493379)], 1e-9);
    assert!(SGF::new_checked(20, 2).is_err(), "even window");
    assert!(SGF::new_checked(1, 2).is_err() && SGF::new_checked(1001, 2).is_err());
    assert!(SGF::new_checked(21, 1).is_err() && SGF::new_checked(21, 5).is_err());
    assert!(SGF::new_checked(3, 4).is_err(), "order >= window");
    assert!(SGF::new_checked(9, 3).is_ok());
}

#[test]
fn modf() {
    let c = &market().close;
    let b = MODF::compute_slice(c, 14, 0.8, false, 0.5).unwrap();
    stream_batch_reset("MODF", MODF::default(), c, &b);
    reference(
        "MODF(14, 0.8)",
        &b,
        &[(0, 82.64361616112541), (1, 85.2672296517829), (2, 87.60076891198582), (5, 92.4848907814889), (100, 99.36830649498583), (400, 104.0082568952365), (799, 95.6163266787625)],
        1e-9,
    );
    let b2 = MODF::compute_slice(c, 9, 0.3, true, 0.25).unwrap();
    stream_batch_reset("MODF feedback", MODF::new_checked(9, 0.3, true, 0.25).unwrap(), c, &b2);
    reference("MODF(9, 0.3, fb 0.25)", &b2, &[(0, 10.996932795633622), (1, 17.46680860298609), (2, 22.81848932449647), (799, 95.72867169390634)], 1e-9);
    assert!(MODF::new_checked(1, 0.8, false, 0.5).is_err());
    assert!(MODF::new_checked(14, 1.5, false, 0.5).is_err() && MODF::new_checked(14, -0.1, false, 0.5).is_err());
    assert!(MODF::new_checked(14, 0.8, true, 0.0).is_err() && MODF::new_checked(14, 0.8, true, NAN).is_err());
}

#[test]
fn notch() {
    let c = &market().close;
    let b = NOTCH::compute_slice(c, 14, 0.3).unwrap();
    stream_batch_reset("NOTCH", NOTCH::default(), c, &b);
    reference(
        "NOTCH(14, 0.3)",
        &b,
        &[(0, 99.97211632394203), (1, 100.30609225912195), (2, 100.57933851789731), (5, 100.76268807146326), (100, 99.26104476953019), (400, 103.89088667308829), (799, 95.88167284631645)],
        1e-9,
    );
    let b2 = NOTCH::compute_slice(c, 30, 0.7).unwrap();
    reference("NOTCH(30, 0.7)", &b2, &[(0, 99.97211632394203), (1, 100.30263916236049), (2, 100.56137432527468), (799, 95.81021164219064)], 1e-9);
    assert!(NOTCH::new_checked(1, 0.3).is_err() && NOTCH::new_checked(14, 0.0).is_err() && NOTCH::new_checked(14, 1.0).is_err());
}

#[test]
fn oneeuro() {
    let c = &market().close;
    let b = ONEEURO::compute_slice(c, 1.0, 0.007, 1.0).unwrap();
    stream_batch_reset("ONEEURO", ONEEURO::default(), c, &b);
    reference(
        "ONEEURO(1, 0.007, 1)",
        &b,
        &[(0, 99.97211632394202), (1, 100.29901426159691), (2, 100.68036642043192), (5, 101.07407221278648), (100, 99.47681665389062), (400, 104.08462737045824), (799, 95.75865685094135)],
        1e-9,
    );
    let b2 = ONEEURO::compute_slice(c, 0.05, 2.0, 0.3).unwrap();
    reference("ONEEURO(0.05, 2, 0.3)", &b2, &[(0, 99.97211632394202), (1, 100.2653046787579), (2, 100.65588260657904), (799, 95.73818325506525)], 1e-9);
    assert!(ONEEURO::new_checked(0.0, 0.007, 1.0).is_err());
    assert!(ONEEURO::new_checked(1.0, -0.1, 1.0).is_err());
    assert!(ONEEURO::new_checked(1.0, 0.007, 0.0005).is_err());
    assert!(ONEEURO::new_checked(1.0, f64::INFINITY, 1.0).is_err());
}

#[test]
fn rmed() {
    let c = &market().close;
    let b = RMED::compute_slice(c, 12).unwrap();
    stream_batch_reset("RMED", RMED::new_checked(12).unwrap(), c, &b);
    reference(
        "RMED(12)",
        &b,
        &[(0, 99.97211632394202), (1, 57.718928271084515), (2, 75.57722682750486), (5, 95.80686593442428), (100, 99.03080251501545), (400, 103.94093582940968), (799, 95.78891711846907)],
        1e-9,
    );
    let b2 = RMED::compute_slice(c, 30).unwrap();
    reference("RMED(30)", &b2, &[(0, 99.97211632394202), (1, 80.95582356384217), (2, 84.57302607625135), (799, 95.79107675597957)], 1e-9);
    assert!(RMED::new_checked(0).is_err());
    assert!(RMED::new_checked(1).is_ok() && RMED::new_checked(4).is_ok());
}

#[test]
fn roofing() {
    let c = &market().close;
    let b = ROOFING::compute_slice(c, 48, 10).unwrap();
    stream_batch_reset("ROOFING", ROOFING::default(), c, &b);
    reference(
        "ROOFING(48, 10)",
        &b,
        &[(0, 0.0), (1, 0.08743299279622813), (2, 0.26255394419795614), (5, 0.5568365856332758), (100, 0.7412818004807875), (400, 0.1520330264149891), (799, -0.12344646632104087)],
        1e-9,
    );
    let b2 = ROOFING::compute_slice(c, 80, 6).unwrap();
    reference("ROOFING(80, 6)", &b2, &[(0, 0.0), (1, 0.1875564219963427), (2, 0.49187503265733035), (799, 0.10529167297094222)], 1e-9);
    assert!(ROOFING::new_checked(0, 10).is_err() && ROOFING::new_checked(48, 0).is_err());
}

#[test]
fn sak() {
    use SwissArmyKnifeMode as M;
    let c = &market().close;
    let b = SAK::compute_slice(c, M::Bp, 20, 10, 0.1).unwrap();
    stream_batch_reset("SAK", SAK::default(), c, &b);
    reference(
        "SAK(BP, 20)",
        &b,
        &[(0, 1.5461978832507384), (1, 4.44761273114385), (2, 6.842539673415347), (5, 9.188714154982298), (100, 0.36198787951955436), (400, 0.09286953798816458), (799, -0.12869672984903402)],
        1e-9,
    );
    let sma = SAK::compute_slice(c, M::Sma, 13, 7, 0.3).unwrap();
    stream_batch_reset("SAK SMA", SAK::new_checked(M::Sma, 13, 7, 0.3).unwrap(), c, &sma);
    reference("SAK(SMA, n 7)", &sma, &[(0, 14.281730903420288), (1, 28.617577037649667), (6, 100.64928876230124), (7, 100.75868815273012), (799, 95.77181544716736)], 1e-9);
    let but = SAK::compute_slice(c, M::Butter, 13, 7, 0.3).unwrap();
    reference("SAK(Butter, 13)", &but, &[(0, 6.679213795279134), (1, 26.515663688822492), (2, 50.87684803109754), (799, 95.69983250653127)], 1e-9);
    let bs = SAK::compute_slice(c, M::Bs, 13, 7, 0.3).unwrap();
    reference("SAK(BS, 13, 0.3)", &bs, &[(0, 93.20318151777748), (1, 82.3807828546689), (2, 76.87233336463599), (799, 95.8643932257146)], 1e-9);
    // The remaining modes, each against the original at (13, 7, 0.3).
    let modes: [(M, [(usize, f64); 6]); 5] = [
        (M::Ema, [(0, 39.53686515438318), (1, 63.58754338904396), (2, 78.2809125225344), (50, 101.24604422024143), (400, 104.00529125643803), (799, 95.72715038272364)]),
        (M::Gauss, [(0, 26.716855181116536), (1, 52.628944393056884), (2, 71.53264815715983), (50, 101.19644694779933), (400, 103.98567930951187), (799, 95.71321126997341)]),
        (M::Smooth, [(0, 3.9089992382744057), (1, 11.741809392584289), (2, 15.695680396838794), (50, 15.851531266288244), (400, 16.27012439262933), (799, 14.969147931479835)]),
        (M::Hp, [(0, 80.20368374675043), (1, 48.7887186678921), (2, 29.806670977961524), (50, 0.24994489259316782), (400, 0.1187889196543572), (799, 0.04186809301137777)]),
        (M::TwoPoleHp, [(0, 54.970187001286), (1, -1.6558137369833048), (2, -14.419820597635681), (50, -0.07499014062922543), (400, -0.0020505365174196717), (799, 0.03144710045474301)]),
    ];
    for (mode, expected) in modes {
        let out = SAK::compute_slice(c, mode, 13, 7, 0.3).unwrap();
        stream_batch_reset("SAK mode", SAK::new_checked(mode, 13, 7, 0.3).unwrap(), c, &out);
        reference(&format!("SAK({}, 13)", mode.name()), &out, &expected, 1e-9);
    }
    for name in ["EMA", "SMA", "Gauss", "Butter", "Smooth", "HP", "2PHP", "BP", "BS"] {
        assert_eq!(M::from_name(name).unwrap().name(), name);
    }
    assert!(M::from_name("bp").is_none());
    assert!(SAK::new_checked(M::Bp, 1, 10, 0.1).is_err() && SAK::new_checked(M::Sma, 20, 0, 0.1).is_err());
    assert!(SAK::new_checked(M::Bp, 20, 10, 0.0).is_err() && SAK::new_checked(M::Bp, 20, 10, NAN).is_err());
    assert!(SAK::new_checked(M::Ema, 4, 10, 0.1).is_err(), "cos(w) = 0 gives non-finite coefficients");
    assert!(SAK::new_checked(M::Sma, 4, 10, 0.1).is_ok(), "SMA does not use alpha");
}

#[test]
fn spbf() {
    let c = &market().close;
    let (pb, up, lo) = SPBF::compute_slice(c, 40, 60, 50).unwrap();
    let s = run(SPBF::default(), |x, i| {
        x.update_raw(c[i]);
        vec![x.value(), x.rms_upper(), x.rms_lower()]
    });
    check("SPBF pb", &s[0], &pb, 0.0);
    check("SPBF upper", &s[1], &up, 0.0);
    check("SPBF lower", &s[2], &lo, 0.0);
    stream_batch_reset("SPBF", SPBF::default(), c, &pb);
    reference(
        "SPBF pb",
        &pb,
        &[(0, 0.0), (1, 0.015783608985985076), (2, 0.04452796585593325), (5, 0.11635225681218392), (100, -0.12312189707379118), (400, 0.06212954201689183), (799, 0.010170429431980522)],
        1e-9,
    );
    reference(
        "SPBF upper",
        &up,
        &[(0, 0.0), (1, 0.0022321393891173947), (2, 0.006681110769759211), (5, 0.02343277859706816), (100, 0.1625757734838267), (400, 0.0717340890908135), (799, 0.09473795057357469)],
        1e-9,
    );
    reference("SPBF lower", &lo, &[(1, -0.0022321393891173947), (100, -0.1625757734838267), (799, -0.09473795057357469)], 1e-9);
    let (pb2, up2, _) = SPBF::compute_slice(c, 15, 35, 20).unwrap();
    reference("SPBF(15, 35, 20) pb", &pb2, &[(0, 0.0), (1, 0.07215364107878841), (2, 0.18422954719530168), (799, 0.0030559937874857536)], 1e-9);
    reference("SPBF(15, 35, 20) upper", &up2, &[(1, 0.016134044627629216), (2, 0.04424176419443088), (799, 0.13410896424469787)], 1e-9);
    assert!(SPBF::new_checked(0, 60, 50).is_err() && SPBF::new_checked(40, 0, 50).is_err() && SPBF::new_checked(40, 60, 0).is_err());
}

#[test]
fn usf() {
    let c = &market().close;
    let b = USF::compute_slice(c, 20).unwrap();
    stream_batch_reset("USF", USF::new_checked(20).unwrap(), c, &b);
    reference(
        "USF(20)",
        &b,
        &[(0, 99.97211632394203), (1, 100.04754385075034), (2, 100.25800136742886), (5, 100.89303831298962), (100, 99.22869666669341), (400, 103.99272726636447), (799, 95.7105848352372)],
        1e-9,
    );
    let b2 = USF::compute_slice(c, 7).unwrap();
    reference("USF(7)", &b2, &[(0, 99.972116323942), (1, 100.14876124264643), (2, 100.56234849291302), (799, 95.73718279423102)], 1e-9);
    assert!(USF::new_checked(0).is_err());
}

#[test]
fn voss() {
    let c = &market().close;
    let (v, f) = VOSS::compute_slice(c, 20, 3, 0.25).unwrap();
    let s = run(VOSS::default(), |x, i| {
        x.update_raw(c[i]);
        vec![x.value(), x.filt()]
    });
    check("VOSS voss", &s[0], &v, 0.0);
    check("VOSS filt", &s[1], &f, 0.0);
    stream_batch_reset("VOSS", VOSS::default(), c, &v);
    reference(
        "VOSS voss",
        &v,
        &[(0, 0.0), (5, 0.0), (6, -0.03518518793139125), (7, -0.11092875175751132), (100, 0.29223087148416793), (400, 0.37844374094998556), (799, -0.1619355273448706)],
        1e-9,
    );
    reference(
        "VOSS filt",
        &f,
        &[(0, 0.0), (5, 0.0), (6, -0.005864197988565208), (7, -0.024352323281483762), (100, 0.2730525231425427), (400, 0.17830937350173087), (799, -0.21433457390917926)],
        1e-9,
    );
    let (v2, f2) = VOSS::compute_slice(c, 12, 5, 0.6).unwrap();
    reference("VOSS(12, 5, 0.6) voss", &v2, &[(5, 0.0), (6, -0.19088179690072066), (7, -0.5378547435500991), (799, 0.760996763109869)], 1e-9);
    reference("VOSS(12, 5, 0.6) filt", &f2, &[(6, -0.021209088544524517), (7, -0.08097072671675776), (799, -0.08962650769685379)], 1e-9);
    assert!(VOSS::new_checked(1, 3, 0.25).is_err() && VOSS::new_checked(5001, 3, 0.25).is_err());
    assert!(VOSS::new_checked(20, 0, 0.25).is_err() && VOSS::new_checked(20, 101, 0.25).is_err());
    assert!(VOSS::new_checked(20, 3, 0.0).is_err() && VOSS::new_checked(20, 3, 1.0).is_err() && VOSS::new_checked(20, 3, NAN).is_err());
}

#[test]
fn wavelet() {
    let c = &market().close;
    let b = WAVELET::compute_slice(c, 4, 1.0).unwrap();
    stream_batch_reset("WAVELET", WAVELET::default(), c, &b);
    reference(
        "WAVELET(4, 1)",
        &b,
        &[(0, 99.97211632394202), (1, 100.30959503876451), (2, 100.57315016615908), (5, 100.7249023626485), (100, 98.82495133448542), (400, 103.83171757463401), (799, 95.72740978984136)],
        1e-9,
    );
    let b2 = WAVELET::compute_slice(c, 7, 2.5).unwrap();
    reference("WAVELET(7, 2.5)", &b2, &[(0, 99.97211632394202), (1, 100.3338380415066), (2, 100.67155182097179), (799, 96.46787536552682)], 1e-9);
    // threshold 0 passes the input through.
    let p = WAVELET::compute_slice(c, 3, 0.0).unwrap();
    reference("WAVELET(3, 0)", &p, &[(0, c[0]), (10, c[10]), (799, c[799])], 1e-12);
    assert!(WAVELET::new_checked(0, 1.0).is_err() && WAVELET::new_checked(9, 1.0).is_err());
    assert!(WAVELET::new_checked(4, -0.1).is_err() && WAVELET::new_checked(4, 5.1).is_err() && WAVELET::new_checked(4, NAN).is_err());
}

#[test]
fn wiener() {
    let c = &market().close;
    let b = WIENER::compute_slice(c, 20, 10).unwrap();
    stream_batch_reset("WIENER", WIENER::default(), c, &b);
    reference(
        "WIENER(20, 10)",
        &b,
        &[(0, NAN), (17, NAN), (18, 101.17327810989974), (19, 101.33378623157338), (100, 99.39646975944481), (400, 103.97931428432906), (799, 95.78226666271648)],
        1e-9,
    );
    let b2 = WIENER::compute_slice(c, 7, 30).unwrap();
    reference("WIENER(7, 30)", &b2, &[(57, NAN), (58, 101.18300179043386), (59, 101.41637638237835), (799, 95.74349938449042)], 1e-9);
    assert!(WIENER::new_checked(4, 10).is_err() && WIENER::new_checked(501, 10).is_err());
    assert!(WIENER::new_checked(20, 1).is_err() && WIENER::new_checked(20, 101).is_err());
}
