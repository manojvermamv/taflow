//! Oscillators ported from mihakralj/pinescript (group 2): streaming = batch, reference
//! values from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, N};
use taflow::oscillators::extra::*;
use taflow::{Bar, BarIndicator, PriceType, ValueIndicator};

const NAN: f64 = f64::NAN;
const TOL: f64 = 1e-9;

/// Streaming (bar by bar, reading the getters) equals `batch` bit for bit for every output;
/// after `reset()` the indicator is empty and gives the same outputs again; a bar with
/// non-finite prices and volume leaves the outputs unchanged.
fn bars_case<T: BarIndicator + Clone>(name: &str, ind: T, bars: &[Bar], batch: &[&Vec<f64>], outs: impl Fn(&T) -> Vec<f64>) {
    let first = run(ind.clone(), |x, i| {
        x.update_bar(&bars[i]);
        outs(x)
    });
    assert_eq!(first.len(), batch.len(), "{name}: output count");
    for (k, (s, b)) in first.iter().zip(batch).enumerate() {
        check(&format!("{name} output {k}"), s, b, 0.0);
    }
    let mut used = ind;
    bars.iter().for_each(|b| used.update_bar(b));
    let before = outs(&used);
    let mut bad = bars[N - 1];
    (bad.open, bad.high, bad.low, bad.close, bad.volume) = (NAN, NAN, NAN, NAN, NAN);
    used.update_bar(&bad);
    let after = outs(&used);
    for (a, b) in before.iter().zip(&after) {
        assert_eq!(a.to_bits(), b.to_bits(), "{name}: a non-finite bar changed the state");
    }
    used.reset();
    assert!(!used.has_inputs() && !used.initialized(), "{name}: reset");
    let again = run(used, |x, i| {
        x.update_bar(&bars[i]);
        outs(x)
    });
    for (k, (s, b)) in again.iter().zip(&first).enumerate() {
        check(&format!("{name} output {k} after reset"), s, b, 0.0);
    }
}

/// The same for a single-input indicator fed with `data`.
fn value_case<T: ValueIndicator + Clone>(name: &str, ind: T, data: &[f64], batch: &[&Vec<f64>], outs: impl Fn(&T) -> Vec<f64>) {
    let first = run(ind.clone(), |x, i| {
        x.update_raw(data[i]);
        outs(x)
    });
    assert_eq!(first.len(), batch.len(), "{name}: output count");
    for (k, (s, b)) in first.iter().zip(batch).enumerate() {
        check(&format!("{name} output {k}"), s, b, 0.0);
    }
    let mut used = ind;
    data.iter().for_each(|&x| {
        used.update_raw(x);
    });
    let before = outs(&used);
    assert_eq!(used.update_raw(NAN).to_bits(), used.value().to_bits(), "{name}: NaN input");
    used.update_raw(f64::INFINITY);
    for (a, b) in before.iter().zip(&outs(&used)) {
        assert_eq!(a.to_bits(), b.to_bits(), "{name}: a non-finite input changed the state");
    }
    used.reset();
    assert!(!used.has_inputs() && !used.initialized() && used.value().is_nan(), "{name}: reset");
    let again = run(used, |x, i| {
        x.update_raw(data[i]);
        outs(x)
    });
    for (k, (s, b)) in again.iter().zip(&first).enumerate() {
        check(&format!("{name} output {k} after reset"), s, b, 0.0);
    }
}

/// Close prices with a NaN at index 5: batch gives NaN there and the input is skipped.
fn skips_nan_input(f: impl Fn(&[f64]) -> Vec<f64>) {
    let c = &market().close[..30];
    let mut bad = c.to_vec();
    bad[5] = NAN;
    let clean: Vec<f64> = c[..5].iter().chain(&c[6..]).copied().collect();
    let (out, ok) = (f(&bad), f(&clean));
    assert!(out[5].is_nan());
    for (i, o) in ok.iter().enumerate() {
        let j = if i < 5 { i } else { i + 1 };
        assert_eq!(out[j].to_bits(), o.to_bits(), "skipped input changed the result at {j}");
    }
}

/// Market bars with a NaN in field `field` of bar 5: batch gives NaN there and the bar is
/// skipped.
fn skips_bad_bar(field: fn(&mut Bar) -> &mut f64, f: impl Fn(&[Bar]) -> Vec<f64>) {
    let b = &market().bars()[..30];
    let mut bad = b.to_vec();
    *field(&mut bad[5]) = NAN;
    let clean: Vec<Bar> = b[..5].iter().chain(&b[6..]).copied().collect();
    let (out, ok) = (f(&bad), f(&clean));
    assert!(out[5].is_nan());
    for (i, o) in ok.iter().enumerate() {
        let j = if i < 5 { i } else { i + 1 };
        assert_eq!(out[j].to_bits(), o.to_bits(), "skipped bar changed the result at {j}");
    }
}

#[test]
fn mstoch() {
    let c = &market().close;
    let out = MSTOCH::compute_slice(c, 20, 48, 10).unwrap();
    value_case("MSTOCH", MSTOCH::default(), c, &[&out], |x| vec![x.value()]);
    reference("MSTOCH", &out, &[(0, 0.5), (1, 0.5632987004029524), (2, 0.6999002012721725), (19, 0.6582604917587294), (20, 0.6619421408880939), (100, 1.0), (400, 0.37428122981265316), (799, 0.48141211815546364)], TOL);
    let out = MSTOCH::compute_slice(c, 14, 30, 6).unwrap();
    reference("MSTOCH other", &out, &[(0, 0.49999999999999994), (1, 0.6308498456965059), (2, 0.8538205546887317), (13, 0.25333048219031057), (100, 0.8902032337973164), (799, 0.08190596520894003)], TOL);
    skips_nan_input(|d| MSTOCH::compute_slice(d, 20, 48, 10).unwrap());
    assert!(MSTOCH::new_checked(1, 48, 10).is_err());
    assert!(MSTOCH::new_checked(501, 48, 10).is_err());
    assert!(MSTOCH::new_checked(20, 0, 10).is_err());
    assert!(MSTOCH::new_checked(20, 48, 0).is_err());
}

#[test]
fn pgo() {
    let bars = market().bars();
    let out = PGO::compute_bars(&bars, 14, PriceType::Close).unwrap();
    bars_case("PGO", PGO::default(), &bars, &[&out], |x| vec![x.value()]);
    reference("PGO", &out, &[(0, 0.0), (1, 0.2543650314262342), (2, 0.5527924068633967), (13, 0.36729682727598245), (14, 0.7594835187167988), (100, 0.8211706901832949), (400, 0.4328645932988506), (799, -0.048829412902019045)], TOL);
    let out = PGO::compute_bars(&bars, 10, PriceType::Median).unwrap();
    reference("PGO other", &out, &[(0, 0.0), (1, 0.251957494467553), (9, 0.08495076600485156), (10, -0.22255372256994463), (100, 0.8514617059850801), (799, -0.32883743530600484)], TOL);
    skips_bad_bar(|b| &mut b.high, |b| PGO::compute_bars(b, 14, PriceType::Close).unwrap());
    assert!(PGO::new_checked(0, PriceType::Close).is_err());
    assert!(PGO::new_checked(5001, PriceType::Close).is_err());
}

#[test]
fn psl() {
    let c = &market().close;
    let out = PSL::compute_slice(c, 12).unwrap();
    value_case("PSL", PSL::default(), c, &[&out], |x| vec![x.value()]);
    reference("PSL", &out, &[(0, 0.0), (1, 50.0), (2, 66.66666666666667), (11, 50.0), (12, 58.333333333333336), (100, 58.333333333333336), (400, 58.333333333333336), (799, 41.666666666666664)], TOL);
    let out = PSL::compute_slice(c, 7).unwrap();
    reference("PSL other", &out, &[(0, 0.0), (1, 50.0), (6, 57.142857142857146), (7, 57.142857142857146), (100, 71.42857142857143), (799, 28.571428571428573)], TOL);
    skips_nan_input(|d| PSL::compute_slice(d, 12).unwrap());
    assert!(PSL::new_checked(0).is_err());
}

#[test]
fn qqe() {
    let c = &market().close;
    let (q, t) = QQE::compute_slice(c, 14, 5, 4.236).unwrap();
    value_case("QQE", QQE::default(), c, &[&q, &t], |x| vec![x.qqe(), x.trail()]);
    reference("QQE qqe", &q, &[(0, 99.00990099009903), (1, 99.00990099009903), (2, 99.00990099009903), (13, 60.89342559249081), (14, 64.5617212471945), (100, 48.70825365943706), (400, 54.15353670705342), (799, 50.265065015734685)], TOL);
    reference("QQE trail", &t, &[(0, 99.00990099009903), (1, 99.00990099009903), (2, 99.00990099009903), (13, 73.60283380507796), (14, 73.60283380507796), (100, 40.97804524748864), (400, 54.69366389708988), (799, 54.640182018948934)], TOL);
    let (q, t) = QQE::compute_slice(c, 10, 3, 3.5).unwrap();
    reference("QQE other qqe", &q, &[(0, 99.00990099009901), (1, 99.009900990099), (2, 99.009900990099), (10, 51.09609248424941), (100, 54.617724016798775), (799, 50.43731450934551)], TOL);
    reference("QQE other trail", &t, &[(0, 99.00990099009901), (1, 99.00990099009901), (2, 99.00990099009901), (10, 71.12461113915987), (100, 43.727264080033486), (799, 56.47184092708535)], TOL);
    skips_nan_input(|d| QQE::compute_slice(d, 14, 5, 4.236).unwrap().1);
    assert!(QQE::new_checked(0, 5, 4.236).is_err());
    assert!(QQE::new_checked(14, 0, 4.236).is_err());
    assert!(QQE::new_checked(14, 5, 0.0).is_err());
    assert!(QQE::new_checked(14, 5, NAN).is_err());
}

#[test]
fn reflex() {
    let c = &market().close;
    let out = REFLEX::compute_slice(c, 20).unwrap();
    value_case("REFLEX", REFLEX::default(), c, &[&out], |x| vec![x.value()]);
    reference("REFLEX", &out, &[(0, 0.0), (1, 0.0), (18, 0.0), (19, -5.0), (20, -3.4981709244097057), (100, 0.20286716987524092), (400, -0.7124059953903162), (799, -0.4993502828178934)], TOL);
    let out = REFLEX::compute_slice(c, 12).unwrap();
    reference("REFLEX other", &out, &[(0, 0.0), (10, 0.0), (11, -5.0), (12, -3.267767250910529), (100, 0.1656532435501705), (799, -0.9430756533468146)], TOL);
    skips_nan_input(|d| REFLEX::compute_slice(d, 20).unwrap());
    assert!(REFLEX::new_checked(1).is_err());
}

#[test]
fn reverseema() {
    let c = &market().close;
    let out = REVERSEEMA::compute_slice(c, 20).unwrap();
    value_case("REVERSEEMA", REVERSEEMA::default(), c, &[&out], |x| vec![x.value()]);
    reference("REVERSEEMA", &out, &[(0, 99.97211632386349), (1, 100.17096100283429), (2, 100.36181099386917), (19, 0.36055194110196), (20, 0.29899445752144516), (100, 0.011056308686335115), (400, 0.11424720821871404), (799, 0.011701499897355916)], TOL);
    let out = REVERSEEMA::compute_slice(c, 9).unwrap();
    reference("REVERSEEMA other", &out, &[(0, 99.97211632394205), (1, 100.18256444374533), (8, 0.5088167043628573), (9, 0.23394969968458668), (100, 0.38412742451944837), (799, -0.04637779588081514)], TOL);
    skips_nan_input(|d| REVERSEEMA::compute_slice(d, 20).unwrap());
    assert!(REVERSEEMA::new_checked(0).is_err());
}

#[test]
fn smi() {
    let bars = market().bars();
    let (k, d) = SMI::compute_bars(&bars, 10, 3, 3, PriceType::Close, true).unwrap();
    bars_case("SMI", SMI::default(), &bars, &[&k, &d], |x| vec![x.k(), x.d()]);
    reference("SMI k", &k, &[(0, 54.03831569919663), (1, 57.70904274738391), (2, 70.46383297756465), (9, 13.372232883812583), (10, -4.815953806725118), (100, 42.27330418377062), (400, 28.646455725398226), (799, -29.352188080991887)], TOL);
    reference("SMI d", &d, &[(0, 54.03831569919663), (1, 56.48546706465481), (2, 64.47310472917472), (9, 25.82269865368881), (10, 10.495888629524734), (100, 31.4935122708622), (400, 17.956512484128922), (799, -23.018759439580432)], TOL);
    let (k, d) = SMI::compute_bars(&bars, 14, 5, 4, PriceType::Close, false).unwrap();
    reference("SMI other k", &k, &[(0, 54.03831569919662), (1, 57.987888187959165), (2, 69.86050556055406), (13, 8.47460555706165), (14, 14.648954870926062), (100, 5.535992405233886), (799, 5.887035576154607)], TOL);
    reference("SMI other d", &d, &[(0, 54.03831569919663), (1, 56.50679850467321), (2, 63.319914349510384), (13, 12.885806548427299), (14, 13.59139763576132), (100, -9.604374274853292), (799, 10.928719867402158)], TOL);
    skips_bad_bar(|b| &mut b.low, |b| SMI::compute_bars(b, 10, 3, 3, PriceType::Close, true).unwrap().0);
    assert!(SMI::new_checked(0, 3, 3, PriceType::Close, true).is_err());
    assert!(SMI::new_checked(101, 3, 3, PriceType::Close, true).is_err());
    assert!(SMI::new_checked(10, 21, 3, PriceType::Close, true).is_err());
    assert!(SMI::new_checked(10, 3, 0, PriceType::Close, false).is_err());
}

#[test]
fn squeeze() {
    let bars = market().bars();
    let (m, s) = SQUEEZE::compute_bars(&bars, 20, 2.0, 1.5, PriceType::Close).unwrap();
    bars_case("SQUEEZE", SQUEEZE::default(), &bars, &[&m, &s], |x| vec![x.momentum(), x.squeeze()]);
    reference("SQUEEZE momentum", &m, &[(0, 0.09271806134977112), (1, 0.268853110167143), (2, 0.4990186037815552), (19, 0.5076272029147476), (20, 0.441128810068461), (100, -0.03456211561197353), (400, -0.1547217226353439), (799, 0.3974111704676062)], TOL);
    // The source plots squeeze-on markers at bars 0..=2, 19, 20, 100, 400 and 799, and
    // squeeze-off markers from bar 52.
    reference("SQUEEZE squeeze", &s, &[(0, 1.0), (1, 1.0), (2, 1.0), (19, 1.0), (20, 1.0), (52, 0.0), (56, 0.0), (100, 1.0), (400, 1.0), (799, 1.0)], 0.0);
    let (m, s) = SQUEEZE::compute_bars(&bars, 14, 1.8, 1.2, PriceType::Typical).unwrap();
    reference("SQUEEZE other momentum", &m, &[(0, 0.03090602044993318), (1, 0.2054692720868303), (13, 0.04579836045086344), (14, 0.0757849799205762), (100, 0.45098548924511306), (799, -0.05828872084362047)], TOL);
    reference("SQUEEZE other squeeze", &s, &[(0, 1.0), (13, 1.0), (50, 0.0), (67, 0.0), (100, 1.0), (799, 1.0)], 0.0);
    skips_bad_bar(|b| &mut b.close, |b| SQUEEZE::compute_bars(b, 20, 2.0, 1.5, PriceType::Close).unwrap().0);
    assert!(SQUEEZE::new_checked(0, 2.0, 1.5, PriceType::Close).is_err());
    assert!(SQUEEZE::new_checked(20, 0.0, 1.5, PriceType::Close).is_err());
    assert!(SQUEEZE::new_checked(20, 2.0, NAN, PriceType::Close).is_err());
}

#[test]
fn td_seq() {
    let bars = market().bars();
    let (s, c) = TD_SEQ::compute_bars(&bars, 4).unwrap();
    bars_case("TD_SEQ", TD_SEQ::default(), &bars, &[&s, &c], |x| vec![x.setup(), x.countdown()]);
    reference("TD_SEQ setup", &s, &[(0, 1.0), (1, 2.0), (3, 4.0), (4, 5.0), (5, 6.0), (100, 6.0), (400, 5.0), (799, -6.0)], 0.0);
    reference("TD_SEQ countdown", &c, &[(0, 0.0), (1, 0.0), (3, 0.0), (4, 0.0), (5, 0.0), (100, -2.0), (400, -13.0), (799, -2.0)], 0.0);
    let (s, c) = TD_SEQ::compute_bars(&bars, 2).unwrap();
    reference("TD_SEQ other setup", &s, &[(0, 1.0), (1, 2.0), (2, 3.0), (3, 4.0), (100, 7.0), (799, 2.0)], 0.0);
    reference("TD_SEQ other countdown", &c, &[(0, 0.0), (1, 0.0), (2, 0.0), (3, 0.0), (100, 0.0), (799, -13.0)], 0.0);
    skips_bad_bar(|b| &mut b.close, |b| TD_SEQ::compute_bars(b, 4).unwrap().0);
    assert!(TD_SEQ::new_checked(0).is_err());
}

#[test]
fn trendflex() {
    let c = &market().close;
    let out = TRENDFLEX::compute_slice(c, 20).unwrap();
    value_case("TRENDFLEX", TRENDFLEX::default(), c, &[&out], |x| vec![x.value()]);
    reference("TRENDFLEX", &out, &[(0, 0.0), (1, 5.0), (2, 4.524536281707286), (19, 2.8621144199123267), (20, 2.3986186523034942), (100, 0.16306159717616858), (400, 0.3047032812874235), (799, 0.20294942355675705)], TOL);
    let out = TRENDFLEX::compute_slice(c, 12).unwrap();
    reference("TRENDFLEX other", &out, &[(0, 0.0), (1, 5.0), (2, 4.4873710798025455), (12, -1.246021082623873), (100, 1.069362000880825), (799, -0.2797412845951343)], TOL);
    skips_nan_input(|d| TRENDFLEX::compute_slice(d, 20).unwrap());
    assert!(TRENDFLEX::new_checked(0).is_err());
}

#[test]
fn asi() {
    let bars = market().bars();
    let out = ASI::compute_bars(&bars, 3.0).unwrap();
    bars_case("ASI", ASI::default(), &bars, &[&out], |x| vec![x.value()]);
    reference("ASI", &out, &[(0, 0.0), (1, 6.844967421018551), (2, 13.542860937861386), (10, 7.57700011482697), (100, -6.932204078702073), (400, 90.65189135734437), (799, -39.83614539417707)], TOL);
    let out = ASI::compute_bars(&bars, 1.5).unwrap();
    reference("ASI other", &out, &[(0, 0.0), (1, 13.689934842037102), (2, 27.085721875722772), (100, -13.864408157404146), (799, -79.67229078835415)], TOL);
    skips_bad_bar(|b| &mut b.open, |b| ASI::compute_bars(b, 3.0).unwrap());
    assert!(ASI::new_checked(0.0).is_err());
    assert!(ASI::new_checked(NAN).is_err());
}

#[test]
fn bias() {
    let c = &market().close;
    let out = BIAS::compute_slice(c, 20).unwrap();
    value_case("BIAS", BIAS::default(), c, &[&out], |x| vec![x.value()]);
    reference("BIAS", &out, &[(0, 0.0), (1, 0.0018909787763616017), (2, 0.00384887878266669), (19, 0.005708007933363632), (20, 0.0006845058191956805), (100, 0.005655434623242571), (400, 0.0015736116084107993), (799, 0.001158712255059768)], TOL);
    let out = BIAS::compute_slice(c, 7).unwrap();
    reference("BIAS other", &out, &[(0, 0.0), (1, 0.0018909787763616017), (6, 0.0016753318544923917), (7, -0.00020619656892073462), (100, 0.004614656330567673), (799, -0.00013695604981526672)], TOL);
    skips_nan_input(|d| BIAS::compute_slice(d, 20).unwrap());
    assert!(BIAS::new_checked(0).is_err());
}

#[test]
fn cfb() {
    let bars = market().bars();
    let out = CFB::compute_bars(&bars, 10, 8, 5, 0, PriceType::Weighted).unwrap();
    bars_case("CFB", CFB::default(), &bars, &[&out], |x| vec![x.value()]);
    reference("CFB", &out, &[(0, 1.0), (1, 2.0), (2, 3.0), (3, 4.0), (10, 3.0), (50, 3.0), (100, 3.0), (400, 3.0), (799, 3.0)], 0.0);
    let out = CFB::compute_bars(&bars, 6, 5, 7, 30, PriceType::Close).unwrap();
    reference("CFB other", &out, &[(0, 1.0), (1, 2.0), (2, 3.0), (50, 3.0), (100, 3.0), (447, 5.0), (448, 6.0), (799, 3.0)], 0.0);
    skips_bad_bar(|b| &mut b.close, |b| CFB::compute_bars(b, 10, 8, 5, 0, PriceType::Weighted).unwrap());
    assert!(CFB::new_checked(0, 8, 5, 0, PriceType::Weighted).is_err());
    assert!(CFB::new_checked(11, 8, 5, 0, PriceType::Weighted).is_err());
    assert!(CFB::new_checked(10, 0, 5, 0, PriceType::Weighted).is_err());
    assert!(CFB::new_checked(10, 8, 0, 0, PriceType::Weighted).is_err());
    assert!(CFB::new_checked(10, 8, 5, 101, PriceType::Weighted).is_err());
}

#[test]
fn pmo() {
    let c = &market().close;
    let (p, s) = PMO::compute_slice(c, 35, 20, 10, 10).unwrap();
    value_case("PMO", PMO::default(), c, &[&p, &s], |x| vec![x.pmo(), x.signal()]);
    reference("PMO pmo", &p, &[(0, 0.0), (1, 0.006561251434348719), (2, 0.024620632937980027), (35, 0.6604519783715256), (36, 0.6366353466583415), (100, -1.733914121562269), (400, 0.545801174437521), (799, -0.35230382229790863)], TOL);
    reference("PMO signal", &s, &[(0, 0.0), (1, 0.0011929548062452216), (2, 0.005452532648378822), (35, 0.686116992223984), (36, 0.6771203293938671), (100, -1.4764113411936917), (400, 0.5819682059994026), (799, -0.5110744702377967)], TOL);
    let (p, s) = PMO::compute_slice(c, 10, 8, 5, 4).unwrap();
    reference("PMO other pmo", &p, &[(0, 0.0), (1, 0.028067575580269514), (10, 0.5843138897541966), (11, 0.5467446093104216), (100, -0.2624829082333083), (799, 0.2966933753240854)], TOL);
    reference("PMO other signal", &s, &[(0, 0.0), (1, 0.011227030232107806), (10, 0.5572226782094016), (11, 0.5530314506498096), (100, -0.47791894462052115), (799, 0.35704268888114615)], TOL);
    skips_nan_input(|d| PMO::compute_slice(d, 35, 20, 10, 10).unwrap().1);
    assert!(PMO::new_checked(0, 20, 10, 10).is_err());
    assert!(PMO::new_checked(35, 20, 10, 0).is_err());
}

#[test]
fn rsx() {
    let c = &market().close;
    let out = RSX::compute_slice(c, 14).unwrap();
    value_case("RSX", RSX::default(), c, &[&out], |x| vec![x.value()]);
    reference("RSX", &out, &[(0, NAN), (1, 0.0), (2, 0.0), (14, 91.04204432687764), (100, 63.99853217875379), (400, 54.3723098298673), (799, 47.9878866761064)], TOL);
    let out = RSX::compute_slice(c, 9).unwrap();
    reference("RSX other", &out, &[(0, NAN), (1, 0.0), (2, 0.0), (100, 64.82035174584345), (799, 44.76826915757549)], TOL);
    skips_nan_input(|d| RSX::compute_slice(d, 14).unwrap());
    assert!(RSX::new_checked(0).is_err());
}

#[test]
fn sam() {
    let c = &market().close;
    let out = SAM::compute_slice(c, 0.07, 8).unwrap();
    value_case("SAM", SAM::default(), c, &[&out], |x| vec![x.value()]);
    reference("SAM", &out, &[(0, 17.69919257179093), (1, 35.027198777002965), (2, 28.46726941501486), (6, 28.0105798253064), (10, -1.5283205478357342), (100, -2.2207256702756277), (400, 1.1909380329722867), (799, -0.10567930022275486)], TOL);
    let out = SAM::compute_slice(c, 0.12, 12).unwrap();
    reference("SAM other", &out, &[(0, 9.464016899973544), (1, 21.685287240288268), (2, 23.480459030978306), (100, -2.187595842337509), (799, -0.22867739818987548)], TOL);
    skips_nan_input(|d| SAM::compute_slice(d, 0.07, 8).unwrap());
    assert!(SAM::new_checked(0.0, 8).is_err());
    assert!(SAM::new_checked(1.5, 8).is_err());
    assert!(SAM::new_checked(0.07, 1).is_err());
}

#[test]
fn vel() {
    let c = &market().close;
    let out = VEL::compute_slice(c, 10).unwrap();
    value_case("VEL", VEL::default(), c, &[&out], |x| vec![x.value()]);
    reference("VEL", &out, &[(0, NAN), (1, NAN), (9, NAN), (10, 0.10504745100710407), (11, 0.2698293315174493), (100, 0.6781184474778976), (400, 0.38062596206400906), (799, -0.1524584681145936)], TOL);
    let out = VEL::compute_slice(c, 6).unwrap();
    reference("VEL other", &out, &[(0, NAN), (5, NAN), (6, 0.45944332728404663), (7, 0.5304639288834108), (100, 0.9564754137518383), (799, -0.27234207351761386)], TOL);
    skips_nan_input(|d| VEL::compute_slice(d, 10).unwrap());
    assert!(VEL::new_checked(0).is_err());
}

#[test]
fn bop_comp() {
    let bars = market().bars();
    let out = BOP_COMP::compute_bars(&bars, 14).unwrap();
    bars_case("BOP_COMP", BOP_COMP::default(), &bars, &[&out], |x| vec![x.value()]);
    reference("BOP_COMP", &out, &[(0, -0.04062819227828917), (1, 0.21016796894886014), (2, 0.43641632932522495), (13, 0.11830725917563177), (14, 0.180142767487322), (100, 0.08027722539684032), (400, 0.06477141056932305), (799, 0.024014598763684634)], TOL);
    let out = BOP_COMP::compute_bars(&bars, 5).unwrap();
    reference("BOP_COMP other", &out, &[(0, -0.04062819227828917), (1, 0.39299483420116144), (2, 0.5366968786713091), (100, 0.22013134385406188), (799, 0.04233671071121321)], TOL);
    let raw = BOP_COMP::compute_bars(&bars, 0).unwrap();
    let m = market();
    for i in [0, 1, 100, 799] {
        let expected = (m.close[i] - m.open[i]) / (m.high[i] - m.low[i]);
        assert_eq!(raw[i].to_bits(), expected.to_bits(), "BOP_COMP raw [{i}]");
    }
    skips_bad_bar(|b| &mut b.open, |b| BOP_COMP::compute_bars(b, 14).unwrap());
    assert!(BOP_COMP::new_checked(100_001).is_err());
}

#[test]
fn ppo_comp() {
    let c = &market().close;
    let (p, s, h) = PPO_COMP::compute_slice(c, 12, 26, 9).unwrap();
    value_case("PPO_COMP", PPO_COMP::default(), c, &[&p, &s, &h], |x| vec![x.ppo(), x.signal(), x.histogram()]);
    reference("PPO_COMP ppo", &p, &[(0, 0.0), (1, -5.664463982560293e-14), (2, 0.009871999376251897), (25, -0.06471179727077266), (26, -0.09100049318467787), (100, -0.1760644119411282), (400, 0.10635954328788283), (799, 0.02236250224990782)], TOL);
    reference("PPO_COMP signal", &s, &[(0, 0.0), (1, -5.664463982560293e-14), (2, 0.00555299964911691), (25, 0.0031855951213451486), (26, -0.01777510108593366), (100, -0.32492783124580665), (400, 0.08846395866900757), (799, 0.02076483028364736)], TOL);
    reference("PPO_COMP histogram", &h, &[(0, 0.0), (1, 0.0), (2, 0.004318999727134987), (25, -0.06789739239211781), (26, -0.07322539209874421), (100, 0.14886341930467845), (400, 0.017895584618875263), (799, 0.001597671966260459)], TOL);
    let (p, s, h) = PPO_COMP::compute_slice(c, 5, 13, 4).unwrap();
    reference("PPO_COMP other ppo", &p, &[(0, 0.0), (1, 1.4161159956400744e-14), (2, 0.03231633005161241), (100, 0.2160325284813689), (799, -0.004824008378374541)], TOL);
    reference("PPO_COMP other signal", &s, &[(0, 0.0), (1, 1.4161159956400744e-14), (2, 0.021544220034413), (100, 0.13747555518693808), (799, -0.00829660782185971)], TOL);
    reference("PPO_COMP other histogram", &h, &[(0, 0.0), (1, 0.0), (2, 0.010772110017199413), (100, 0.07855697329443082), (799, 0.0034725994434851686)], TOL);
    skips_nan_input(|d| PPO_COMP::compute_slice(d, 12, 26, 9).unwrap().1);
    assert!(PPO_COMP::new_checked(0, 26, 9).is_err());
    assert!(PPO_COMP::new_checked(12, 26, 0).is_err());
}

#[test]
fn tsi_comp() {
    let c = &market().close;
    let (t, s) = TSI_COMP::compute_slice(c, 25, 13, 13).unwrap();
    value_case("TSI_COMP", TSI_COMP::default(), c, &[&t, &s], |x| vec![x.tsi(), x.signal()]);
    reference("TSI_COMP tsi", &t, &[(0, 100.0), (1, 100.0), (2, 100.0), (24, 8.09809928986033), (25, 6.724249120527224), (100, -10.37740913103535), (400, 6.228223367094912), (799, 1.4518569567453925)], TOL);
    reference("TSI_COMP signal", &s, &[(0, 100.0), (1, 100.0), (2, 100.0), (24, 26.636454773911645), (25, 23.525268062496334), (100, -21.478260035747933), (400, 5.673903732546611), (799, 0.11150670035088728)], TOL);
    let (t, s) = TSI_COMP::compute_slice(c, 15, 7, 5).unwrap();
    reference("TSI_COMP other tsi", &t, &[(0, 100.0), (1, 100.0), (2, 100.0), (100, 8.619903778453466), (799, 1.2850903787605283)], TOL);
    reference("TSI_COMP other signal", &s, &[(0, 100.0), (1, 100.0), (2, 100.0), (100, -0.6545396202010236), (799, 2.832218538589192)], TOL);
    skips_nan_input(|d| TSI_COMP::compute_slice(d, 25, 13, 13).unwrap().1);
    assert!(TSI_COMP::new_checked(0, 13, 13).is_err());
    assert!(TSI_COMP::new_checked(25, 13, 0).is_err());
}
