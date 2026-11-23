//! Cycle indicators ported from mihakralj/pinescript: streaming = batch, reference values
//! from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, Market, N};
use taflow::cycles::extra::*;
use taflow::{BarIndicator, Indicator, ValueIndicator};

const NAN: f64 = f64::NAN;

fn hl2(m: &Market) -> Vec<f64> {
    (0..N).map(|i| (m.high[i] + m.low[i]) / 2.0).collect()
}

fn hlc3(m: &Market) -> Vec<f64> {
    (0..N).map(|i| (m.high[i] + m.low[i] + m.close[i]) / 3.0).collect()
}

/// Streaming outputs of `ind` over `data` (NaN while not initialized), read with `get`.
fn stream<T: ValueIndicator>(ind: T, data: &[f64], get: impl Fn(&T) -> Vec<f64>) -> Vec<Vec<f64>> {
    run(ind, |x, i| {
        x.update_raw(data[i]);
        let v = get(x);
        if x.initialized() { v } else { vec![NAN; v.len()] }
    })
}

/// Streaming equals batch bit for bit for every output; a non-finite input leaves the state
/// unchanged; after `reset()` the indicator is empty and gives the same outputs again.
fn stream_batch_reset<T: ValueIndicator + Clone>(
    name: &str,
    ind: T,
    data: &[f64],
    batch: &[&[f64]],
    get: impl Fn(&T) -> Vec<f64>,
) {
    let first = stream(ind.clone(), data, &get);
    assert_eq!(first.len(), batch.len(), "{name}: output count");
    for (k, (s, b)) in first.iter().zip(batch).enumerate() {
        check(&format!("{name} output {k}"), s, b, 0.0);
    }
    let mut used = ind.clone();
    for &x in data {
        used.update_raw(x);
    }
    let before: Vec<u64> = get(&used).iter().map(|v| v.to_bits()).collect();
    used.update_raw(f64::NAN);
    used.update_raw(f64::INFINITY);
    let after: Vec<u64> = get(&used).iter().map(|v| v.to_bits()).collect();
    assert_eq!(before, after, "{name}: non-finite input changed the state");
    used.reset();
    assert!(!used.has_inputs() && !used.initialized() && used.value().is_nan(), "{name}: reset");
    let again = stream(used, data, &get);
    for (k, (a, f)) in again.iter().zip(&first).enumerate() {
        check(&format!("{name} output {k} after reset"), a, f, 0.0);
    }
    // A non-finite input in a batch gives NaN there and leaves the rest unchanged.
    let mut holed = data.to_vec();
    holed.insert(50, f64::NAN);
    let mut ind2 = ind;
    let holed_out: Vec<f64> = holed
        .iter()
        .map(|&x| {
            if x.is_finite() {
                ind2.update_raw(x);
                ind2.value()
            } else {
                NAN
            }
        })
        .collect();
    assert!(holed_out[50].is_nan(), "{name}: hole");
    assert_eq!(holed_out[51].to_bits(), first[0][50].to_bits(), "{name}: state after hole");
}

#[test]
fn ccor() {
    let c = &market().close;
    let (r, im, a, s) = CCOR::compute_slice(c, 20, 9.0).unwrap();
    stream_batch_reset("CCOR", CCOR::default(), c, &[&r, &im, &a, &s], |x| vec![x.real(), x.imag(), x.angle(), x.state()]);
    // Bar 0 of `real` is left out: the window holds one repeated price, both variances are
    // rounding noise, and the value (about 1e-7) depends on the last bit of cos().
    reference(
        "CCOR(20, 9) real",
        &r,
        &[(1, -30.8563479208607), (2, -38.187232357111824), (5, -22.747049770663708), (100, 78.83748924974718), (400, 60.25950060022732), (799, -44.33786357664954)],
        1e-9,
    );
    reference(
        "CCOR(20, 9) imag",
        &im,
        &[(1, 10.02583519331636), (2, 22.01539176576251), (5, 57.766981338641365), (100, 41.9820918904575), (400, 54.26503909133551), (799, -68.12926606316097)],
        1e-9,
    );
    reference("CCOR(20, 9) angle", &a, &[(0, 0.0), (5, 0.0), (100, 178.4472982999693), (400, 179.31629775088308), (799, 179.31629775088308)], 1e-9);
    reference("CCOR(20, 9) state", &s, &[(0, 1.0), (5, 1.0), (100, 1.0), (799, 1.0)], 0.0);
    let (r2, i2, a2, _) = CCOR::compute_slice(c, 14, 5.0).unwrap();
    reference("CCOR(14, 5) real", &r2, &[(1, -35.33890644925551), (2, -39.02725338027799), (3, -8.896484287940213), (799, -62.16979988493193)], 1e-9);
    reference("CCOR(14, 5) imag", &i2, &[(1, 17.018320402379477), (3, 42.05357748371822), (799, 20.35602801749472)], 1e-9);
    reference("CCOR(14, 5) angle", &a2, &[(3, 0.0), (799, 179.6979990028492)], 1e-9);
    assert!(CCOR::new_checked(1, 9.0).is_err());
    assert!(CCOR::new_checked(20, 0.05).is_err());
    assert!(CCOR::new_checked(20, f64::NAN).is_err());
}

#[test]
fn ccyc() {
    let m = market();
    let d = hl2(&m);
    let (cy, tr) = CCYC::compute_slice(&d, 0.07).unwrap();
    stream_batch_reset("CCYC", CCYC::default(), &d, &[&cy, &tr], |x| vec![x.cycle(), x.trigger()]);
    reference(
        "CCYC(0.07) cycle",
        &cy,
        &[(0, 0.0), (1, 0.18783151065134973), (5, 0.02190149170991873), (6, -0.03688711154163279), (7, -0.1914536188838188), (100, 0.45417069270179383), (799, 0.007602387265389934)],
        1e-9,
    );
    reference(
        "CCYC(0.07) trigger",
        &tr,
        &[(0, 0.0), (1, 0.0), (5, 0.013867502940914989), (6, 0.02190149170991873), (100, 0.3280761922078437), (799, 0.03872196482709997)],
        1e-9,
    );
    let (c2, t2) = CCYC::compute_slice(&d, 0.2).unwrap();
    reference("CCYC(0.2) cycle", &c2, &[(1, 0.18783151065134973), (6, -0.030919131655292774), (7, -0.1538629342402829), (799, -0.16101496315933136)], 1e-9);
    reference("CCYC(0.2) trigger", &t2, &[(1, 0.0), (7, -0.030919131655292774), (799, -0.19081275322309932)], 1e-9);
    assert!(CCYC::new_checked(0.005).is_err());
    assert!(CCYC::new_checked(1.0).is_err());
    assert!(CCYC::new_checked(f64::NAN).is_err());
}

#[test]
fn dsp() {
    let m = market();
    let d = hlc3(&m);
    let b = DSP::compute_slice(&d, 40).unwrap();
    stream_batch_reset("DSP", DSP::default(), &d, &[&b], |x| vec![x.value()]);
    reference(
        "DSP(40)",
        &b,
        &[(0, -2.842170943040401e-14), (1, 0.009417772152175985), (2, 0.02336216814634895), (5, 0.06502038125883303), (100, -0.09167039648232844), (400, 0.06920886323641184), (799, 0.021085620650225678)],
        1e-9,
    );
    let b2 = DSP::compute_slice(&d, 13).unwrap();
    reference("DSP(13)", &b2, &[(1, 0.035877227246643884), (2, 0.08376345922123107), (3, 0.09424941116489549), (799, -0.04665953350280461)], 1e-9);
    assert!(DSP::new_checked(3).is_err() && DSP::new_checked(201).is_err());
}

#[test]
fn ssfdsp() {
    let m = market();
    let d = hlc3(&m);
    let b = SSFDSP::compute_slice(&d, 40).unwrap();
    stream_batch_reset("SSFDSP", SSFDSP::default(), &d, &[&b], |x| vec![x.value()]);
    reference(
        "SSFDSP(40)",
        &b,
        &[(0, 0.0), (1, 0.032803698133221815), (2, 0.12636345499976187), (5, 0.4124102303787964), (100, 0.3143278995230503), (400, 0.1714070611055405), (799, -0.15663177889081226)],
        1e-9,
    );
    let b2 = SSFDSP::compute_slice(&d, 13).unwrap();
    reference("SSFDSP(13)", &b2, &[(1, 0.10993038883535178), (2, 0.25538613591749026), (3, 0.20640629484722695), (799, 0.047297050619121705)], 1e-9);
    assert!(SSFDSP::new_checked(3).is_err() && SSFDSP::new_checked(201).is_err());
}

#[test]
fn eacp() {
    let c = &market().close;
    let (d, p) = EACP::compute_slice(c, 8, 48, 3, true).unwrap();
    stream_batch_reset("EACP", EACP::default(), c, &[&d, &p], |x| vec![x.dominant_cycle(), x.normalized_power()]);
    reference(
        "EACP(8, 48, 3, true) dominant",
        &d,
        &[(0, 140.00000000000003), (1, 388.8888888888891), (2, 648.9981785063758), (5, 1167.290747159411), (100, 46.728793339544), (400, 10.307448882602765), (799, 14.095601144629649)],
        1e-9,
    );
    reference(
        "EACP(8, 48, 3, true) power",
        &p,
        &[(0, 0.0), (1, 0.0), (2, 1.0), (5, 1.0), (100, 0.0000021925571230064387), (400, 0.000472365880807408), (799, 0.031369624945031614)],
        1e-9,
    );
    let (d2, p2) = EACP::compute_slice(c, 10, 30, 0, false).unwrap();
    reference("EACP(10, 30, 0, false) dominant", &d2, &[(1, 277.7777777777779), (2, 463.5701275045541), (3, 634.9953218252688), (799, 19.399635564917325)], 1e-9);
    reference("EACP(10, 30, 0, false) power", &p2, &[(1, 0.0), (2, 0.9999999999999994), (3, 1.0), (799, 0.27379206240953674)], 1e-9);
    assert!(EACP::new_checked(2, 48, 3, true).is_err());
    assert!(EACP::new_checked(8, 8, 3, true).is_err());
    assert!(EACP::new_checked(8, 501, 3, true).is_err());
    assert!(EACP::new_checked(8, 48, 501, true).is_err());
}

#[test]
fn homod() {
    let m = market();
    let d = hlc3(&m);
    let b = HOMOD::compute_slice(&d, 6.0, 50.0).unwrap();
    stream_batch_reset("HOMOD", HOMOD::default(), &d, &[&b], |x| vec![x.value()]);
    reference(
        "HOMOD(6, 50)",
        &b,
        &[(0, 45.454545454545446), (1, 27.218290691344578), (2, 24.75555498350344), (5, 30.921412769135404), (100, 26.703726080051606), (400, 20.085409629088616), (799, 20.595098473101622)],
        1e-9,
    );
    let b2 = HOMOD::compute_slice(&d, 8.0, 30.0).unwrap();
    reference("HOMOD(8, 30)", &b2, &[(1, 27.218290691344578), (2, 22.867783026355866), (3, 21.8478959485455), (799, 20.659191653206403)], 1e-9);
    assert!(HOMOD::new_checked(0.5, 50.0).is_err());
    assert!(HOMOD::new_checked(6.0, 6.2).is_err());
    assert!(HOMOD::new_checked(f64::NAN, 50.0).is_err());
    assert!(HOMOD::new_checked(6.0, f64::INFINITY).is_err());
}

#[test]
fn ht_dcperiod_and_dcphase() {
    let m = market();
    let d = hlc3(&m);
    let c = &m.close;
    let b = HT_DCPERIOD::compute_slice(&d).unwrap();
    stream_batch_reset("HT_DCPERIOD", HT_DCPERIOD::default(), &d, &[&b], |x| vec![x.value()]);
    reference(
        "HT_DCPERIOD hlc3",
        &b,
        &[(0, 15.0), (1, 15.0), (2, 12.030000000000001), (5, 20.926238034830824), (100, 30.709412298600572), (400, 18.45000029543745), (799, 21.308850304446278)],
        1e-9,
    );
    let b2 = HT_DCPERIOD::compute_slice(c).unwrap();
    reference("HT_DCPERIOD close", &b2, &[(1, 26.55), (2, 19.768500000000003), (3, 29.744895000000003), (799, 21.01765529548798)], 1e-9);

    let p = HT_DCPHASE::compute_slice(&d).unwrap();
    stream_batch_reset("HT_DCPHASE", HT_DCPHASE::default(), &d, &[&p], |x| vec![x.value()]);
    reference(
        "HT_DCPHASE hlc3",
        &p,
        &[(0, 1.729620266174526), (1, 1.729620266174526), (2, 1.7865010870559364), (5, 1.5055693539141262), (100, 2.1777718025461823), (400, 3.0149005352666327), (799, -0.35464802482253105)],
        1e-9,
    );
    let p2 = HT_DCPHASE::compute_slice(c).unwrap();
    reference("HT_DCPHASE close", &p2, &[(1, 1.729620266174526), (2, 1.8495073717119577), (3, 1.7255101330473575), (799, -0.30858024897976144)], 1e-9);
    // The phase indicator's period getter follows the same transform as HT_DCPERIOD.
    let mut ph = HT_DCPHASE::default();
    d.iter().for_each(|&x| {
        ph.update_raw(x);
    });
    assert_eq!(ph.smoothed_period().to_bits(), b[N - 1].to_bits());
}

#[test]
fn ht_phasor_and_sine() {
    let m = market();
    let d = hlc3(&m);
    let c = &m.close;
    let (i, q) = HT_PHASOR::compute_slice(&d).unwrap();
    stream_batch_reset("HT_PHASOR", HT_PHASOR::default(), &d, &[&i, &q], |x| vec![x.inphase(), x.quadrature()]);
    reference(
        "HT_PHASOR inphase",
        &i,
        &[(0, -0.032824598893086386), (1, -0.08382656864414542), (2, -0.7317776847105107), (5, 2.082158151531071), (100, -0.5218431195277224), (400, -0.27737116816963364), (799, 0.693753179068951)],
        1e-9,
    );
    reference(
        "HT_PHASOR quadrature",
        &q,
        &[(0, 0.20493216018359145), (1, 0.5233501816420085), (2, 3.3397167747748), (5, 31.876451324964158), (100, 0.7514736417207013), (400, 0.035329969286201066), (799, -0.2569001597085103)],
        1e-9,
    );
    let (i2, q2) = HT_PHASOR::compute_slice(c).unwrap();
    reference("HT_PHASOR close inphase", &i2, &[(1, -0.08393089134386955), (2, -1.7758389100769068), (3, -1.8374010825037694), (799, 0.6853628777978613)], 1e-9);
    reference("HT_PHASOR close quadrature", &q2, &[(1, 0.5240014942834907), (2, 6.205770247030905), (3, 11.781220090385936), (799, -0.21846817923558115)], 1e-9);

    let (s, l) = HT_SINE::compute_slice(&d).unwrap();
    stream_batch_reset("HT_SINE", HT_SINE::default(), &d, &[&s, &l], |x| vec![x.sine(), x.lead_sine()]);
    reference(
        "HT_SINE sine",
        &s,
        &[(0, 0.9874139684752202), (1, 0.9874139684752202), (2, 0.9768257928043083), (5, 0.9978734751167723), (100, 0.8213769177647491), (400, 0.12635346994862554), (799, -0.3472603154224122)],
        1e-9,
    );
    reference(
        "HT_SINE leadsine",
        &l,
        &[(0, 0.5863731850450647), (2, 0.5393738991764264), (5, 0.7516928377224804), (100, 0.17747752255334565), (400, -0.6120941246428326), (799, 0.41755253534913583)],
        1e-9,
    );
    let (s2, l2) = HT_SINE::compute_slice(c).unwrap();
    reference("HT_SINE close sine", &s2, &[(1, 0.9874139684752202), (2, 0.9614108498789081), (3, 0.9880556729303369), (799, -0.30370625288799813)], 1e-9);
    reference("HT_SINE close leadsine", &l2, &[(2, 0.48528327410584277), (3, 0.5896975993363576), (799, 0.4589543486399038)], 1e-9);
}

#[test]
fn lunar_and_solar() {
    let m = market();
    let bars = m.bars();
    let lu = LUNAR::compute_bars(&bars).unwrap();
    let so = SOLAR::compute_bars(&bars).unwrap();
    reference(
        "LUNAR",
        &lu,
        &[(0, 0.036369690515656194), (1, 0.08635838596167422), (2, 0.15500438966197833), (5, 0.4385901973576885), (100, 0.9729602803651207), (400, 0.8923969381951211), (799, 0.13075074303443962)],
        1e-9,
    );
    reference(
        "SOLAR",
        &so,
        &[(0, -0.7910442880201811), (1, -0.8016744463400832), (2, -0.8120615011364438), (5, -0.8417283312310809), (100, -0.4416917682288611), (400, -0.9990498110388891), (799, -0.8490414866552143)],
        1e-9,
    );
    // Timestamps give the same values as bars.
    let times: Vec<i64> = m.time.iter().map(|&t| t as i64).collect();
    check("LUNAR times", &LUNAR::compute_times(&times).unwrap(), &lu, 0.0);
    check("SOLAR times", &SOLAR::compute_times(&times).unwrap(), &so, 0.0);

    // Streaming equals batch; prices are ignored (a bar with NaN prices still gives a value);
    // reset empties the state.
    let mut l = LUNAR::default();
    let mut s = SOLAR::default();
    assert!(!l.initialized() && l.value().is_nan());
    let cols = run((), |_, i| {
        let mut b = m.bar(i);
        if i == 7 {
            b.close = f64::NAN;
        }
        l.update_bar(&b);
        s.update_bar(&b);
        vec![l.value(), s.value()]
    });
    check("LUNAR stream", &cols[0], &lu, 0.0);
    check("SOLAR stream", &cols[1], &so, 0.0);
    l.reset();
    s.reset();
    assert!(!l.has_inputs() && !l.initialized() && l.value().is_nan());
    assert!(!s.has_inputs() && !s.initialized() && s.value().is_nan());
}

#[test]
fn phasor() {
    let c = &market().close;
    let (a, dp, ts) = PHASOR::compute_slice(c, 28).unwrap();
    stream_batch_reset("PHASOR", PHASOR::default(), c, &[&a, &dp, &ts], |x| vec![x.angle(), x.derived_period(), x.trend_state()]);
    reference(
        "PHASOR(28) angle",
        &a,
        &[(0, 90.0), (1, 96.41636386747349), (2, 102.82403288066652), (5, 122.06229435784664), (100, 380.982988208331), (400, 265.25771331577005), (799, 526.586771011741)],
        1e-9,
    );
    reference(
        "PHASOR(28) derived period",
        &dp,
        &[(0, 60.0), (1, 56.10654374278084), (2, 56.182677235478344), (5, 56.192657298164924), (100, 42.89617653415598), (400, 29.885398197305044), (799, 21.603519879279368)],
        1e-9,
    );
    reference("PHASOR(28) trend", &ts, &[(0, 1.0), (1, 0.0), (5, 0.0), (799, 0.0)], 0.0);
    let (a2, d2, _) = PHASOR::compute_slice(c, 15).unwrap();
    reference("PHASOR(15) angle", &a2, &[(1, 101.97697053866541), (2, 113.93685157234246), (3, 125.9289029946674), (799, 267.598301082786)], 1e-9);
    reference("PHASOR(15) derived period", &d2, &[(1, 30.05768435664154), (2, 30.100633859676318), (3, 30.019884615388495), (799, 15.32589051196931)], 1e-9);
    assert!(PHASOR::new_checked(0).is_err());
}

#[test]
fn sine() {
    let c = &market().close;
    let b = SINE::compute_slice(c, 40, 10).unwrap();
    stream_batch_reset("SINE", SINE::default(), c, &[&b], |x| vec![x.value()]);
    reference(
        "SINE(40, 10)",
        &b,
        &[(0, 1.0), (1, 0.9821922156095335), (2, 0.9372183540832617), (5, 0.8595740463723628), (100, 0.5387590483316457), (400, 0.6315365246240563), (799, -0.3126823873951083)],
        1e-9,
    );
    // hp_length 4 is the edge where the high-pass coefficient falls back to 0.
    let b2 = SINE::compute_slice(c, 4, 5).unwrap();
    reference("SINE(4, 5)", &b2, &[(1, 0.9351102655317997), (2, 0.5816863568126174), (3, 0.15228918477130618), (799, 0.9803459679925001)], 1e-9);
    assert!(SINE::new_checked(0, 10).is_err() && SINE::new_checked(40, 0).is_err());
}

#[test]
fn ebsw_norm() {
    let c = &market().close;
    let b = EBSW_NORM::compute_slice(c, 40, 10).unwrap();
    stream_batch_reset("EBSW_NORM", EBSW_NORM::default(), c, &[&b], |x| vec![x.value()]);
    reference(
        "EBSW_NORM(40, 10)",
        &b,
        &[(0, 0.5773502691896257), (1, 0.7297174300782656), (2, 0.88766571058885), (5, 0.9995802486705223), (100, 0.9309154392644968), (400, 0.9616057279229754), (799, -0.8874893189191809)],
        1e-9,
    );
    let b2 = EBSW_NORM::compute_slice(c, 20, 5).unwrap();
    reference("EBSW_NORM(20, 5)", &b2, &[(1, 0.7621256933606574), (2, 0.9518173944673698), (3, 0.9925182670262009), (799, -0.8164819112174448)], 1e-9);
    assert!(EBSW_NORM::new_checked(0, 10).is_err() && EBSW_NORM::new_checked(40, 0).is_err());
}

#[test]
fn cg_centered() {
    let c = &market().close;
    let b = CG_CENTERED::compute_slice(c, 10).unwrap();
    stream_batch_reset("CG_CENTERED", CG_CENTERED::default(), c, &[&b], |x| vec![x.value()]);
    reference(
        "CG_CENTERED(10)",
        &b,
        &[(0, -4.5), (1, -4.000945489388181), (2, -3.502553552625439), (5, -2.0060852647707343), (100, -0.012092254092228139), (400, -0.005580759243799527), (799, 0.004426054034754934)],
        1e-9,
    );
    let b2 = CG_CENTERED::compute_slice(c, 5).unwrap();
    reference("CG_CENTERED(5)", &b2, &[(1, -1.5009454893881808), (2, -1.002553552625439), (3, -0.5028003319288419), (799, -0.00045781796352351023)], 1e-9);
    assert!(CG_CENTERED::new_checked(0).is_err());
}
