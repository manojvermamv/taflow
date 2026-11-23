//! Volume indicators ported from mihakralj/pinescript: streaming = batch, reference values
//! from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, Market, N, T0};
use taflow::channels::extra::VwapSession;
use taflow::volume::extra::*;
use taflow::{Bar, BarIndicator, Indicator, PriceType, ValueIndicator};

const NAN: f64 = f64::NAN;
const TOL: f64 = 1e-9;

/// Streaming (fed by `feed` for bar `i`, reading `outs`) equals `batch` bit for bit for every
/// output; a non-finite input (`bad`) leaves the outputs and the state unchanged; after
/// `reset()` the indicator is empty and gives the same outputs again.
fn case<T: Indicator + Clone>(
    name: &str,
    ind: T,
    feed: impl Fn(&mut T, usize),
    bad: impl Fn(&mut T),
    outs: impl Fn(&T) -> Vec<f64>,
    batch: &[&Vec<f64>],
) {
    let step = |x: &mut T, i: usize| {
        feed(x, i);
        outs(x)
    };
    let first = run(ind.clone(), step);
    assert_eq!(first.len(), batch.len(), "{name}: output count");
    for (k, (s, b)) in first.iter().zip(batch).enumerate() {
        check(&format!("{name} output {k}"), s, b, 0.0);
    }
    let mut used = ind;
    (0..N).for_each(|i| feed(&mut used, i));
    let before = outs(&used);
    let mut skipped = used.clone();
    bad(&mut skipped);
    for (a, b) in before.iter().zip(outs(&skipped)) {
        assert_eq!(a.to_bits(), b.to_bits(), "{name}: a non-finite input changed the outputs");
    }
    let mut clean = used.clone();
    feed(&mut clean, 0);
    feed(&mut skipped, 0);
    for (a, b) in outs(&clean).iter().zip(outs(&skipped)) {
        assert_eq!(a.to_bits(), b.to_bits(), "{name}: a non-finite input changed the state");
    }
    used.reset();
    assert!(!used.has_inputs() && !used.initialized(), "{name}: reset");
    let again = run(used, step);
    for (k, (s, b)) in again.iter().zip(&first).enumerate() {
        check(&format!("{name} output {k} after reset"), s, b, 0.0);
    }
}

fn nan_bar() -> Bar {
    Bar::with_ts(NAN, NAN, NAN, NAN, NAN, T0)
}

fn hlc3(m: &Market) -> Vec<f64> {
    (0..N).map(|i| (m.high[i] + m.low[i] + m.close[i]) / 3.0).collect()
}

#[test]
fn aobv() {
    let m = market();
    let (c, v) = (&m.close, &m.volume);
    let (f, s) = AOBV::compute_pair(c, v).unwrap();
    case("AOBV", AOBV::default(), |x, i| { x.update(c[i], v[i]); }, |x| { x.update(NAN, 1.0); }, |x| vec![x.fast(), x.slow()], &[&f, &s]);
    reference("AOBV fast", &f, &[(0, 0.0), (1, 1002.0), (2, 2648.6666666666665), (3, 1707.7142857142858), (100, -15255.66868014833), (400, 60221.36165919251), (799, -35429.49598796618)], TOL);
    reference("AOBV slow", &s, &[(0, 0.0), (1, 1002.0000000000005), (2, 2332.0000000000014), (3, 1818.8503937007881), (100, -15588.31686416953), (400, 58730.217885535734), (799, -32931.3763361577)], TOL);
    // Source hlc3.
    let (f, s) = AOBV::compute_pair(&hlc3(&m), v).unwrap();
    reference("AOBV hlc3 fast", &f, &[(0, 0.0), (1, 1002.0), (2, 2648.6666666666665), (3, 4530.571428571428), (100, -31074.91715873103), (400, 113117.52812809106), (799, 24572.61514353723)], TOL);
    reference("AOBV hlc3 slow", &s, &[(0, 0.0), (1, 1002.0000000000005), (2, 2332.0000000000014), (3, 3724.8346456692925), (100, -28861.786578191375), (400, 105968.407229952), (799, 27797.17875132374)], TOL);
    assert!(AOBV::compute_pair(c, &v[1..]).is_err());
    let bars = m.bars();
    let mut x = AOBV::default();
    bars.iter().for_each(|b| x.update_bar(b));
    assert_eq!(x.value().to_bits(), f64::to_bits(AOBV::compute_pair(c, v).unwrap().0[N - 1]));
}

#[test]
fn evwma() {
    let m = market();
    let (c, v) = (&m.close, &m.volume);
    let e = EVWMA::compute_pair(c, v, 20).unwrap();
    case("EVWMA", EVWMA::new_checked(20).unwrap(), |x, i| { x.update(c[i], v[i]); }, |x| { x.update(1.0, NAN); }, |x| vec![x.value()], &[&e]);
    reference("EVWMA", &e, &[(0, 99.97211632394202), (1, 100.05754604010114), (2, 100.301706556131), (3, 100.37811633321928), (100, 99.47101438610493), (400, 103.6931465621144), (799, 95.77250623822768)], TOL);
    let e = EVWMA::compute_pair(c, v, 7).unwrap();
    reference("EVWMA(7)", &e, &[(0, 99.97211632394202), (1, 100.05754604010114), (2, 100.301706556131), (3, 100.37811633321928), (100, 99.01468164131379), (400, 103.90986632485358), (799, 95.72783839641346)], TOL);
    // Zero volume holds the value.
    assert_eq!(EVWMA::compute_pair(&[1.0, 2.0, 3.0], &[0.0, 0.0, 0.0], 5).unwrap(), vec![1.0, 1.0, 1.0]);
    assert!(EVWMA::new_checked(0).is_err());
    assert!(EVWMA::compute_pair(c, &v[1..], 20).is_err());
}

#[test]
fn iii() {
    let bars = market().bars();
    let s = III::compute_bars(&bars, 14, false).unwrap();
    case("III", III::default(), |x, i| x.update_bar(&bars[i]), |x| x.update_bar(&nan_bar()), |x| vec![x.value(), x.smoothed(), x.total()], &[&s, &s, &III::compute_bars(&bars, 14, true).unwrap()]);
    reference("III", &s, &[(0, 132.8184602292448), (1, 166.61370231875182), (13, 264.4219792549486), (14, 263.83327445512333), (100, 94.03738433505204), (799, 219.86278479481118)], TOL);
    let t = III::compute_bars(&bars, 5, true).unwrap();
    reference("III(5, cumulative)", &t, &[(0, 1859.4584432094273), (1, 2332.5918324625254), (2, 4557.561133009506), (3, 4385.909931878096), (100, -701.9953865698486), (400, -4009.640572180029), (799, -39662.88740247764)], TOL);
    assert!(III::new_checked(0, false).is_err() && III::new_checked(101, false).is_err() && III::new_checked(100, true).is_ok());
}

#[test]
fn pvd() {
    let m = market();
    let (c, v) = (&m.close, &m.volume);
    let p = PVD::compute_pair(c, v, 14, 14, 3).unwrap();
    case("PVD", PVD::default(), |x, i| { x.update(c[i], v[i]); }, |x| { x.update(NAN, 1.0); }, |x| vec![x.value()], &[&p]);
    reference("PVD", &p, &[(0, 0.0), (1, 35.62973512383291), (13, -2.037531385675083), (14, 19.065650502964505), (15, 13.80171951943356), (100, -87.38039392454986), (799, -79.53557250684908)], TOL);
    let p = PVD::compute_pair(c, v, 5, 9, 6).unwrap();
    reference("PVD(5, 9, 6)", &p, &[(0, 0.0), (1, 35.62973512383291), (5, 21.2929488317472), (9, -10.217001519285036), (100, -84.1039984927407), (799, 17.369571064626353)], TOL);
    assert!(PVD::new_checked(0, 14, 3).is_err() && PVD::new_checked(14, 101, 3).is_err() && PVD::new_checked(14, 14, 21).is_err());
    assert!(PVD::compute_pair(c, &v[1..], 14, 14, 3).is_err());
}

#[test]
fn pvo() {
    let v = market().volume;
    let (p, s, h) = PVO::compute_slice(&v, 12, 26, 9).unwrap();
    case("PVO", PVO::default(), |x, i| { x.update_raw(v[i]); }, |x| { x.update_raw(NAN); }, |x| vec![x.pvo(), x.signal(), x.histogram()], &[&p, &s, &h]);
    reference("PVO", &p, &[(0, 0.0), (1, -2.516382352160918), (2, -1.0611952856174496), (3, -0.4169283357343077), (100, 2.4299025966812504), (400, -0.2819357666498802), (799, 4.48521258552257)], TOL);
    reference("PVO signal", &s, &[(0, 0.0), (1, -1.3979901956449547), (2, -1.2599594948140103), (3, -0.9743798338791516), (100, -0.04890199702709178), (400, -0.9371238956630398), (799, 0.5189424938801153)], TOL);
    reference("PVO histogram", &h, &[(0, 0.0), (1, -1.1183921565159631), (2, 0.19876420919656068), (3, 0.557451498144844), (100, 2.4788045937083423), (400, 0.6551881290131596), (799, 3.9662700916424543)], TOL);
    let (p, s, h) = PVO::compute_slice(&v, 5, 35, 4).unwrap();
    reference("PVO(5, 35, 4)", &p, &[(0, 6.607779001546997e-14), (1, -9.560581709850617), (2, -3.3110811269163967), (3, -0.7672075267510935), (100, 6.26369564714016), (400, 0.8186417449467699), (799, 16.49003287698837)], TOL);
    reference("PVO(5, 35, 4) signal", &s, &[(0, 6.607779001546997e-14), (1, -5.975363568656611), (2, -4.616035792258542), (3, -2.8472728025951928), (100, 8.343977887074873), (400, 0.10464559279823415), (799, 6.703091399264427)], TOL);
    reference("PVO(5, 35, 4) histogram", &h, &[(0, 0.0), (1, -3.585218141194005), (2, 1.3049546653421458), (3, 2.0800652758440994), (100, -2.0802822399347125), (400, 0.7139961521485357), (799, 9.786941477723943)], TOL);
    assert!(PVO::new_checked(0, 26, 9).is_err() && PVO::new_checked(12, 12, 9).is_err() && PVO::new_checked(12, 26, 0).is_err());
}

#[test]
fn pvr() {
    let m = market();
    let (c, v) = (&m.close, &m.volume);
    let p = PVR::compute_pair(c, v).unwrap();
    case("PVR", PVR::default(), |x, i| { x.update(c[i], v[i]); }, |x| { x.update(NAN, 1.0); }, |x| vec![x.value()], &[&p]);
    reference("PVR", &p, &[(0, 0.0), (1, 2.0), (2, 1.0), (3, 4.0), (4, 1.0), (5, 2.0), (100, 2.0), (799, 3.0)], TOL);
    let hl2: Vec<f64> = (0..N).map(|i| (m.high[i] + m.low[i]) / 2.0).collect();
    reference("PVR hl2", &PVR::compute_pair(&hl2, v).unwrap(), &[(0, 0.0), (1, 2.0), (2, 1.0), (3, 2.0), (100, 2.0), (799, 3.0)], TOL);
    assert!(PVR::compute_pair(c, &v[1..]).is_err());
}

#[test]
fn tvi() {
    let m = market();
    let (c, v) = (&m.close, &m.volume);
    let t = TVI::compute_pair(c, v, 0.125).unwrap();
    case("TVI", TVI::default(), |x, i| { x.update(c[i], v[i]); }, |x| { x.update(NAN, 1.0); }, |x| vec![x.value()], &[&t]);
    reference("TVI", &t, &[(0, 3441.0), (1, 4443.0), (2, 6913.0), (3, 4443.0), (100, -263.0), (400, 107619.0), (799, -11617.0)], TOL);
    let t = TVI::compute_pair(&hlc3(&m), v, 0.05).unwrap();
    reference("TVI hlc3 0.05", &t, &[(0, 3441.0), (1, 4443.0), (2, 6913.0), (3, 9383.0), (100, -24291.0), (400, 66413.0), (799, 10247.0)], TOL);
    assert!(TVI::new_checked(0.00005).is_err() && TVI::new_checked(NAN).is_err() && TVI::new_checked(0.0001).is_ok());
}

#[test]
fn twap() {
    let bars = market().bars();
    let t = TWAP::compute_bars(&bars, VwapSession::Day, PriceType::Average).unwrap();
    case("TWAP", TWAP::default(), |x, i| x.update_bar(&bars[i]), |x| x.update_bar(&nan_bar()), |x| vec![x.value()], &[&t]);
    // Daily bars with a daily session: every bar is its own session.
    reference("TWAP", &t, &[(0, 99.88636918160674), (1, 100.16193142715952), (100, 99.46336055234633), (799, 95.68230942007241)], TOL);
    let t = TWAP::compute_bars(&bars, VwapSession::Week, PriceType::Typical).unwrap();
    reference("TWAP 1W hlc3", &t, &[(0, 99.84849224214234), (1, 100.03684768518718), (2, 100.20982035972041), (5, 100.53495999035412), (6, 100.83549492431878), (7, 100.80533552738439), (100, 99.16170339886145), (799, 95.65847454293323)], TOL);
    let t = TWAP::compute_bars(&bars, VwapSession::Month, PriceType::Average).unwrap();
    reference("TWAP 1M", &t, &[(0, 99.88636918160674), (1, 100.02415030438313), (17, 101.48493620418867), (18, 101.40642930226375), (100, 99.05917552816045), (799, 95.61028961636076)], TOL);
    // 7-minute bars, 45-minute sessions counted from the first bar of each day.
    let b7: Vec<Bar> = bars.iter().enumerate().map(|(i, b)| Bar { ts: T0 + i as u64 * 420, ..*b }).collect();
    let t = TWAP::compute_bars(&b7, VwapSession::Minutes(45), PriceType::Average).unwrap();
    let ind = TWAP::new_checked(VwapSession::Minutes(45), PriceType::Average).unwrap();
    case("TWAP 45m", ind, |x, i| x.update_bar(&b7[i]), |x| x.update_bar(&nan_bar()), |x| vec![x.value()], &[&t]);
    reference("TWAP 45m", &t, &[(0, 99.88636918160674), (1, 100.02415030438313), (6, 100.56653129334082), (7, 100.78585952831169), (8, 100.73715482981981), (100, 99.46336055234633), (799, 95.73834346560186)], TOL);
    // Daily sessions on the same 7-minute bars: new UTC days start at bars 16 and 221.
    let t = TWAP::compute_bars(&b7, VwapSession::Day, PriceType::Average).unwrap();
    reference("TWAP 7m/1D", &t, &[(0, 99.88636918160674), (1, 100.02415030438313), (15, 100.65939859953532), (16, 101.33821100852043), (17, 101.41157360635455), (221, 103.17766749318307), (222, 102.9678280649486), (223, 102.90839644398461), (400, 102.97068260131735), (799, 96.75104211951454)], TOL);
    // A skipped first bar of a day still anchors that day's minute buckets: bar 16 starts a
    // UTC day, so the next 45-minute bucket starts at bar 23 (2,940 s later), not bar 24.
    let clean = TWAP::compute_bars(&b7, VwapSession::Minutes(45), PriceType::Average).unwrap();
    let mut gap = b7.clone();
    gap[16].close = f64::NAN;
    let with_gap = TWAP::compute_bars(&gap, VwapSession::Minutes(45), PriceType::Average).unwrap();
    assert!(with_gap[16].is_nan());
    for i in 23..221 {
        assert_eq!(with_gap[i].to_bits(), clean[i].to_bits(), "TWAP after a skipped session start [{i}]");
    }
    assert!(TWAP::new_checked(VwapSession::Minutes(0), PriceType::Close).is_err());
    assert!(TWAP::new_checked(VwapSession::Minutes(1441), PriceType::Close).is_err());
}

#[test]
fn va_wad() {
    let bars = market().bars();
    let a = VA::compute_bars(&bars);
    case("VA", VA::default(), |x, i| x.update_bar(&bars[i]), |x| x.update_bar(&nan_bar()), |x| vec![x.value()], &[&a]);
    reference("VA", &a, &[(0, 638.085698209076), (1, 827.0425747036602), (2, 1512.9611731945624), (3, 1462.4836559661157), (100, -643.7913625095289), (400, 660.2930071060481), (799, -18684.84717531281)], TOL);
    let w = WAD::compute_bars(&bars);
    case("WAD", WAD::default(), |x, i| x.update_bar(&bars[i]), |x| x.update_bar(&nan_bar()), |x| vec![x.value()], &[&w]);
    reference("WAD", &w, &[(0, 0.0), (1, 589.1289940161845), (2, 2036.504812548741), (3, 1259.6736972536376), (100, -7862.07528897072), (400, 24624.81812973833), (799, -53917.66728205493)], TOL);
    assert!(VA::new_checked().is_ok() && WAD::new_checked().is_ok());
}

#[test]
fn vwad() {
    let bars = market().bars();
    let w = VWAD::compute_bars(&bars, 20).unwrap();
    case("VWAD", VWAD::default(), |x, i| x.update_bar(&bars[i]), |x| x.update_bar(&nan_bar()), |x| vec![x.value()], &[&w]);
    reference("VWAD", &w, &[(0, 1859.4584432094273), (1, 1966.1610441618477), (2, 2761.137779638637), (3, 2715.951968406133), (100, 2408.2930219541367), (400, 2377.629840115345), (799, -3.3434561455351286)], TOL);
    let w = VWAD::compute_bars(&bars, 7).unwrap();
    reference("VWAD(7)", &w, &[(0, 1859.4584432094273), (1, 1966.1610441618477), (2, 2761.137779638637), (3, 2715.951968406133), (100, 1335.4653946057563), (400, 1988.3999719536591), (799, -4698.174258962271)], TOL);
    assert!(VWAD::new_checked(0).is_err() && VWAD::new_checked(5001).is_err() && VWAD::new_checked(5000).is_ok());
}

#[test]
fn vf() {
    let m = market();
    let (c, v) = (&m.close, &m.volume);
    let f = VF::compute_pair(c, v, 14).unwrap();
    case("VF", VF::default(), |x, i| { x.update(c[i], v[i]); }, |x| { x.update(1.0, NAN); }, |x| vec![x.value()], &[&f]);
    reference("VF", &f, &[(0, 0.0), (1, 203.33797976515825), (2, 493.62340132533035), (3, 230.07370315278885), (100, 157.64277126481883), (400, 179.11012563693305), (799, 57.94842821944529)], TOL);
    let f = VF::compute_pair(c, v, 5).unwrap();
    reference("VF(5)", &f, &[(0, 0.0), (1, 227.7385373369772), (2, 576.1343012217815), (3, 184.01681723532), (100, 445.3122163438377), (400, 181.96678843772054), (799, 146.32888254306323)], TOL);
    assert!(VF::new_checked(0).is_err() && VF::compute_pair(c, &v[1..], 14).is_err());
}

#[test]
fn kvo_comp() {
    let bars = market().bars();
    let (k, s, h) = KVO_COMP::compute_bars(&bars, 34, 55, 13).unwrap();
    case("KVO_COMP", KVO_COMP::default(), |x, i| x.update_bar(&bars[i]), |x| x.update_bar(&nan_bar()), |x| vec![x.kvo(), x.signal(), x.histogram()], &[&k, &s, &h]);
    reference("KVO_COMP", &k, &[(0, -1.8189894035458565e-12), (1, -7.784178110451194), (2, 3.1074438204832404), (3, -9.475886476739106), (100, 33.22310533230326), (400, 24.591133946926107), (799, -59.91051585267215)], TOL);
    reference("KVO_COMP signal", &s, &[(0, -1.8189894035458573e-12), (1, -4.191480521013023), (2, -1.3753601057900544), (3, -3.889822137677408), (100, -24.634284474654134), (400, -6.012887945028462), (799, -35.312656653253185)], TOL);
    reference("KVO_COMP histogram", &h, &[(0, 8.077935669463161e-28), (1, -3.5926975894381705), (2, 4.482803926273295), (3, -5.586064339061698), (100, 57.8573898069574), (400, 30.604021891954567), (799, -24.597859199418963)], TOL);
    let (k, s, h) = KVO_COMP::compute_bars(&bars, 5, 20, 3).unwrap();
    reference("KVO_COMP(5, 20, 3)", &k, &[(0, 6.821210263296962e-13), (1, -103.97437904672483), (2, 61.70573989061245), (3, -136.42186754463876), (100, 634.5729329878687), (400, 240.50381419041628), (799, -404.167394561988)], TOL);
    reference("KVO_COMP(5, 20, 3) signal", &s, &[(0, 6.821210263296962e-13), (1, -69.31625269781632), (2, 5.553457352714401), (3, -70.16671592587394), (100, 610.7321786735934), (400, 286.9129185811342), (799, -233.17236581191054)], TOL);
    reference("KVO_COMP(5, 20, 3) histogram", &h, &[(0, 0.0), (1, -34.65812634890851), (2, 56.152282537898046), (3, -66.25515161876481), (100, 23.840754314275387), (400, -46.409104390717914), (799, -170.99502875007744)], TOL);
    assert!(KVO_COMP::new_checked(0, 55, 13).is_err() && KVO_COMP::new_checked(34, 0, 13).is_err() && KVO_COMP::new_checked(34, 55, 0).is_err());
}

#[test]
fn vo() {
    let v = market().volume;
    let (o, s) = VO::compute_slice(&v, 5, 10, 10).unwrap();
    case("VO", VO::default(), |x, i| { x.update_raw(v[i]); }, |x| { x.update_raw(NAN); }, |x| vec![x.vo(), x.signal()], &[&o, &s]);
    reference("VO", &o, &[(0, 0.0), (4, 0.0), (5, -5.3092246399019185), (9, 4.84685877556709), (10, 10.485328883326376), (11, 4.782717282717291), (100, 14.703173921051016), (400, 19.883555615733535), (799, 16.480625906316384)], TOL);
    reference("VO signal", &s, &[(0, 0.0), (4, 0.0), (5, -0.8848707733169864), (9, 2.9053706979595195), (10, 3.9539035862921574), (11, 4.432175314563887), (100, 8.536775293162538), (400, 2.152407252597116), (799, -2.3613781483895355)], TOL);
    let (o, s) = VO::compute_slice(&v, 3, 12, 4).unwrap();
    reference("VO(3, 12, 4)", &o, &[(0, 0.0), (1, 0.0), (2, 0.0), (3, -15.563607943443813), (100, 16.33069794230065), (400, -2.157009635504111), (799, 32.15161014534056)], TOL);
    reference("VO(3, 12, 4) signal", &s, &[(0, 0.0), (1, 0.0), (2, 0.0), (3, -3.8909019858609533), (100, 22.242830503767795), (400, 9.917723902175194), (799, 3.7748101977040296)], TOL);
    assert!(VO::new_checked(0, 10, 10).is_err() && VO::new_checked(5, 1, 10).is_err() && VO::new_checked(5, 10, 0).is_err());
}

#[test]
fn vroc_mode() {
    let v = market().volume;
    let r = VROC_MODE::compute_slice(&v, 12, VolumeChangeMode::Point).unwrap();
    case("VROC_MODE", VROC_MODE::default(), |x, i| { x.update_raw(v[i]); }, |x| { x.update_raw(NAN); }, |x| vec![x.value()], &[&r]);
    reference("VROC_MODE", &r, &[(0, NAN), (11, NAN), (12, -457.0), (13, 2312.0), (100, -1525.0), (799, -907.0)], TOL);
    let r = VROC_MODE::compute_slice(&v, 5, VolumeChangeMode::Percent).unwrap();
    reference("VROC_MODE(5, percent)", &r, &[(0, NAN), (4, NAN), (5, -22.667829119442022), (6, 237.125748502994), (100, 19.133893062306672), (799, 79.6572934973638)], TOL);
    // Percent change against an earlier volume of 0 has no value.
    let z = VROC_MODE::compute_slice(&[0.0, 5.0, 0.0, 5.0], 1, VolumeChangeMode::Percent).unwrap();
    assert!(z[0].is_nan() && z[1].is_nan() && z[2] == -100.0 && z[3].is_nan());
    assert!(VROC_MODE::new_checked(0, VolumeChangeMode::Point).is_err());
}
