//! Volatility indicators ported from mihakralj/pinescript: streaming = batch, reference
//! values from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, N};
use taflow::volatility::extra::*;
use taflow::{Bar, BarIndicator, Indicator, ValueIndicator};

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
    (bad.open, bad.high, bad.low, bad.close, bad.volume) = (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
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

/// The same for a single-input indicator.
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

fn hl2() -> Vec<f64> {
    let m = market();
    (0..N).map(|i| (m.high[i] + m.low[i]) / 2.0).collect()
}

/// The first 30 bars with a NaN high at 5, and the same bars without bar 5.
fn bad_bars() -> (Vec<Bar>, Vec<Bar>) {
    let mut b = market().bars()[..30].to_vec();
    b[5].high = f64::NAN;
    let mut without = b.clone();
    without.remove(5);
    (b, without)
}

/// The first 30 closes with a NaN at 5, and the same closes without it.
fn bad_close() -> (Vec<f64>, Vec<f64>) {
    let mut c = market().close[..30].to_vec();
    c[5] = f64::NAN;
    let mut without = c.clone();
    without.remove(5);
    (c, without)
}

#[test]
fn adr() {
    let bars = market().bars();
    let out = ADR::compute_bars(&bars, 14, AdrSmoothing::Sma).unwrap();
    bars_case("ADR", ADR::default(), &bars, &[&out], |x| vec![x.value()]);
    reference("ADR sma", &out, &[(0, 0.6863134807226601), (1, 0.7425301111413631), (2, 0.7005415909745807), (5, 0.8376890998872591), (13, 0.8065137550772304), (14, 0.8133951966716272), (19, 0.7548217427682228), (20, 0.7534719205469003), (30, 0.8393726110272866), (100, 0.9682646106807573), (400, 0.6914678462874022), (799, 0.8470236934170146)], TOL);
    let ema = ADR::compute_bars(&bars, 9, AdrSmoothing::Ema).unwrap();
    bars_case("ADR ema", ADR::new_checked(9, AdrSmoothing::Ema).unwrap(), &bars, &[&ema], |x| vec![x.value()]);
    reference("ADR ema", &ema, &[(0, 0.6863134807226599), (1, 0.7458369717542278), (2, 0.6975832108778676), (5, 0.8720951084657768), (13, 0.7837621375828222), (14, 0.7836135884453395), (19, 0.7403309106428356), (20, 0.777248319300667), (30, 0.851870846968381), (100, 0.9109078595370709), (400, 0.6887594185332304), (799, 0.7927700886986927)], TOL);
    let wma = ADR::compute_bars(&bars, 7, AdrSmoothing::Wma).unwrap();
    bars_case("ADR wma", ADR::new_checked(7, AdrSmoothing::Wma).unwrap(), &bars, &[&wma], |x| vec![x.value()]);
    reference("ADR wma", &wma, &[(0, 0.17157837018066502), (1, 0.34675385983058654), (2, 0.4478571324093146), (5, 0.8679687146136834), (13, 0.7174103022399814), (14, 0.7273029987121282), (19, 0.6938230115272584), (20, 0.7817596833217293), (30, 0.9057993879081049), (100, 0.8949503232910517), (400, 0.6297970126131257), (799, 0.7369955724060127)], TOL);
    let (b, w) = bad_bars();
    skips_bad("ADR", &ADR::compute_bars(&b, 7, AdrSmoothing::Wma).unwrap(), &ADR::compute_bars(&w, 7, AdrSmoothing::Wma).unwrap());
    assert!(ADR::new_checked(0, AdrSmoothing::Sma).is_err());
    assert!(ADR::new_checked(501, AdrSmoothing::Sma).is_err());
    assert!(ADR::new_checked(500, AdrSmoothing::Ema).is_ok());
}

#[test]
fn atrn() {
    let bars = market().bars();
    let out = ATRN::compute_bars(&bars, 14).unwrap();
    bars_case("ATRN", ATRN::default(), &bars, &[&out], |x| vec![x.value()]);
    let mut a = ATRN::default();
    a.update_bar(&bars[0]);
    assert!((a.atr() - (bars[0].high - bars[0].low)).abs() < 1e-12, "ATR starts on the first range");
    reference("ATRN", &out, &[(0, 0.5), (1, 1.0), (2, 0.21298808685331214), (5, 1.0), (13, 0.5565185485721185), (14, 0.5510214676341766), (19, 0.38516366945524255), (20, 0.5003520426184249), (30, 0.7377679258282664), (100, 0.8239389381614248), (400, 0.006885014350112194), (799, 0.3341903357816651)], TOL);
    let other = ATRN::compute_bars(&bars, 3).unwrap();
    reference("ATRN 3", &other, &[(0, 0.5), (1, 1.0), (2, 0.03655907165572617), (5, 1.0), (13, 0.15160212703251844), (14, 0.23126368634834235), (19, 0.07018908675097336), (20, 0.42787001863692004), (30, 0.8096136167416789), (100, 0.46477068689375955), (400, 0.16436365841673006), (799, 0.49383312351284603)], TOL);
    let (b, w) = bad_bars();
    skips_bad("ATRN", &ATRN::compute_bars(&b, 3).unwrap(), &ATRN::compute_bars(&w, 3).unwrap());
    assert!(ATRN::new_checked(0).is_err());
    assert!(ATRN::new_checked(10_001).is_err());
}

#[test]
fn bbw() {
    let c = &market().close;
    let out = BBW::compute_slice(c, 20, 2.0).unwrap();
    value_case("BBW", BBW::default(), c, &out);
    reference("BBW", &out, &[(0, NAN), (1, 0.7576132313155024), (2, 1.2554609099377294), (5, 1.5151054335279182), (13, 1.1866343348045487), (14, 1.341565515057703), (19, 1.676223881700231), (20, 1.4794428613457387), (30, 1.6029591001988295), (100, 1.7585846467428738), (400, 1.2608907772552662), (799, 1.214500144511254)], TOL);
    let h = hl2();
    let other = BBW::compute_slice(&h, 7, 1.5).unwrap();
    value_case("BBW other", BBW::new_checked(7, 1.5).unwrap(), &h, &other);
    reference("BBW hl2", &other, &[(0, NAN), (1, 0.5634945319501972), (2, 0.8302498284892241), (5, 1.2893614728026468), (13, 0.5377832312571057), (14, 0.6325943146897942), (19, 0.6577075936811523), (20, 0.47370426836083646), (30, 0.4314242700347069), (100, 0.9003640912622197), (400, 0.834695317961833), (799, 0.34477177734059145)], TOL);
    let (b, w) = bad_close();
    skips_bad("BBW", &BBW::compute_slice(&b, 7, 1.5).unwrap(), &BBW::compute_slice(&w, 7, 1.5).unwrap());
    assert!(BBW::new_checked(1, 2.0).is_err());
    assert!(BBW::new_checked(20, 0.0005).is_err());
    assert!(BBW::new_checked(20, f64::NAN).is_err());
}

#[test]
fn bbwn() {
    let c = &market().close;
    let out = BBWN::compute_slice(c, 20, 2.0, 252).unwrap();
    value_case("BBWN", BBWN::default(), c, &out);
    reference("BBWN", &out, &[(0, 0.5), (1, 1.0), (2, 1.0), (5, 1.0), (13, 0.7832024811906816), (14, 0.8854601702099847), (19, 1.0), (20, 0.8826045717980745), (30, 0.9562917684795855), (100, 0.7233061131570998), (400, 0.1091465711110019), (799, 0.19711807105285603)], TOL);
    let h = hl2();
    let other = BBWN::compute_slice(&h, 10, 1.5, 50).unwrap();
    value_case("BBWN other", BBWN::new_checked(10, 1.5, 50).unwrap(), &h, &other);
    reference("BBWN hl2", &other, &[(0, 0.5), (1, 1.0), (2, 1.0), (5, 1.0), (13, 0.4895766056619794), (14, 0.5183114993611563), (19, 0.9290860085619458), (20, 0.8599379463064005), (30, 0.36397015939586647), (100, 0.6937971109623943), (400, 0.15189371025286424), (799, 0.13233062492207262)], TOL);
    let (b, w) = bad_close();
    skips_bad("BBWN", &BBWN::compute_slice(&b, 5, 2.0, 8).unwrap(), &BBWN::compute_slice(&w, 5, 2.0, 8).unwrap());
    let mut ind = BBWN::default();
    ind.update_raw(1.0);
    ind.update_raw(2.0);
    assert!(ind.width() > 0.0);
    assert!(BBWN::new_checked(0, 2.0, 252).is_err());
    assert!(BBWN::new_checked(20, 2.0, 0).is_err());
    assert!(BBWN::new_checked(20, 0.0, 252).is_err());
    assert!(BBWN::new_checked(20, f64::INFINITY, 252).is_err());
}

#[test]
fn bbwp() {
    let c = &market().close;
    let out = BBWP::compute_slice(c, 20, 2.0, 252).unwrap();
    value_case("BBWP", BBWP::default(), c, &out);
    reference("BBWP", &out, &[(0, 0.5), (1, 0.5), (2, 0.6666666666666666), (5, 0.8333333333333334), (13, 0.2857142857142857), (14, 0.6666666666666666), (19, 0.95), (20, 0.7142857142857143), (30, 0.7419354838709677), (100, 0.6435643564356436), (400, 0.27380952380952384), (799, 0.10317460317460317)], TOL);
    let h = hl2();
    let other = BBWP::compute_slice(&h, 10, 1.5, 50).unwrap();
    value_case("BBWP other", BBWP::new_checked(10, 1.5, 50).unwrap(), &h, &other);
    reference("BBWP hl2", &other, &[(0, 0.5), (1, 0.5), (2, 0.6666666666666666), (5, 0.8333333333333334), (13, 0.21428571428571427), (14, 0.3333333333333333), (19, 0.85), (20, 0.6190476190476191), (30, 0.03225806451612903), (100, 0.74), (400, 0.52), (799, 0.18)], TOL);
    let (b, w) = bad_close();
    skips_bad("BBWP", &BBWP::compute_slice(&b, 5, 2.0, 8).unwrap(), &BBWP::compute_slice(&w, 5, 2.0, 8).unwrap());
    let mut ind = BBWP::default();
    ind.update_raw(1.0);
    ind.update_raw(2.0);
    assert!(ind.width() > 0.0);
    assert!(BBWP::new_checked(0, 2.0, 252).is_err());
    assert!(BBWP::new_checked(20, 2.0, 0).is_err());
    assert!(BBWP::new_checked(20, 0.0, 252).is_err());
    assert!(BBWP::new_checked(20, f64::INFINITY, 252).is_err());
}

#[test]
fn ccv() {
    let c = &market().close;
    let out = CCV::compute_slice(c, 20, CcvSmoothing::Sma).unwrap();
    value_case("CCV", CCV::default(), c, &out);
    reference("CCV", &out, &[(0, NAN), (1, 0.04245241884135056), (2, 0.0496500085575236), (5, 0.044602136692564534), (13, 0.04002877169943837), (14, 0.042037548403474526), (19, 0.04075077291640403), (20, 0.042742486582955964), (30, 0.04205656170306676), (100, 0.04739160895872738), (400, 0.04276422044113851), (799, 0.03854559072463136)], TOL);
    let ema = CCV::compute_slice(c, 10, CcvSmoothing::Ema).unwrap();
    value_case("CCV ema", CCV::new_checked(10, CcvSmoothing::Ema).unwrap(), c, &ema);
    reference("CCV ema", &ema, &[(0, NAN), (1, 0.02234337833755293), (2, 0.03241962565119525), (5, 0.04012497507046178), (13, 0.03957260368446729), (14, 0.03923296913351777), (19, 0.0390312254910015), (20, 0.039395918049946965), (30, 0.041156541146994206), (100, 0.044694073727198816), (400, 0.0432412569946218), (799, 0.04162526170137568)], TOL);
    let wma = CCV::compute_slice(c, 10, CcvSmoothing::Wma).unwrap();
    value_case("CCV wma", CCV::new_checked(10, CcvSmoothing::Wma).unwrap(), c, &wma);
    reference("CCV wma", &wma, &[(0, NAN), (1, 0.042452418841350564), (2, 0.049650008557523606), (5, 0.044602136692564534), (13, 0.036288386199634634), (14, 0.03687553559690665), (19, 0.03635400266711985), (20, 0.04227910816902008), (30, 0.03986464503874489), (100, 0.053721521950107404), (400, 0.03745749337395797), (799, 0.041415378377396)], TOL);
    let (b, w) = bad_close();
    skips_bad("CCV", &CCV::compute_slice(&b, 10, CcvSmoothing::Ema).unwrap(), &CCV::compute_slice(&w, 10, CcvSmoothing::Ema).unwrap());
    assert!(CCV::new_checked(0, CcvSmoothing::Sma).is_err());
    assert!(CCV::new_checked(501, CcvSmoothing::Sma).is_err());
}

#[test]
fn cv() {
    let c = &market().close;
    let out = CV::compute_slice(c, 20, 0.2, 0.7).unwrap();
    value_case("CV", CV::default(), c, &out);
    reference("CV", &out, &[(0, 0.5019960159204453), (1, 4.452447250703371), (2, 4.983750804863977), (5, 3.833889649215294), (13, 3.8884727583969685), (14, 4.529931657123968), (19, 3.620798061920374), (20, 4.857018726055796), (30, 4.058138521788168), (100, 4.85515944347996), (400, 3.2737963138478423), (799, 3.715703056074445)], TOL);
    let other = CV::compute_slice(c, 30, 0.1, 0.85).unwrap();
    value_case("CV other", CV::new_checked(30, 0.1, 0.85).unwrap(), c, &other);
    reference("CV other", &other, &[(0, 0.5019960159204453), (1, 4.350078457632147), (2, 4.97438466458938), (5, 4.158858967179717), (13, 3.946089585301689), (14, 4.369887617316865), (19, 3.8546357504989763), (20, 4.547706546545354), (30, 4.184969176431506), (100, 4.909799590261121), (400, 3.9137048562445127), (799, 4.062484370133398)], TOL);
    let (b, w) = bad_close();
    skips_bad("CV", &CV::compute_slice(&b, 10, 0.2, 0.7).unwrap(), &CV::compute_slice(&w, 10, 0.2, 0.7).unwrap());
    assert!(CV::new_checked(9, 0.2, 0.7).is_err());
    assert!(CV::new_checked(501, 0.2, 0.7).is_err());
    assert!(CV::new_checked(20, 0.0, 0.7).is_err());
    assert!(CV::new_checked(20, 0.2, 1.0).is_err());
    assert!(CV::new_checked(20, 0.5, 0.5).is_err());
    assert!(CV::new_checked(20, f64::NAN, 0.7).is_err());
}

#[test]
fn etherm() {
    let bars = market().bars();
    let (t, s) = ETHERM::compute_bars(&bars, 22).unwrap();
    bars_case("ETHERM", ETHERM::default(), &bars, &[&t, &s], |x| vec![x.thermometer(), x.signal()]);
    reference("ETHERM therm", &t, &[(0, 0.0), (1, 0.4318796517214025), (2, 0.39194696921931893), (5, 0.3513884310114719), (13, 0.2051525990070786), (14, 0.238837238755508), (19, 0.0), (20, 0.34851242743702926), (30, 0.26707651923055664), (100, 0.6579271180048778), (400, 0.5541655800685561), (799, 0.21991782507613777)], TOL);
    reference("ETHERM signal", &s, &[(0, 0.0), (1, 0.22575527249073324), (2, 0.28626140295833263), (5, 0.323475233765266), (13, 0.24519696943019556), (14, 0.24445417326420268), (19, 0.21877118149913088), (20, 0.2320130985924984), (30, 0.2947785089122852), (100, 0.3946919523555093), (400, 0.30550579688840884), (799, 0.23255090377224252)], TOL);
    let (t, s) = ETHERM::compute_bars(&bars, 5).unwrap();
    reference("ETHERM 5 therm", &t, &[(0, 0.0), (1, 0.4318796517214025), (2, 0.39194696921931893), (5, 0.3513884310114719), (13, 0.2051525990070786), (14, 0.238837238755508), (19, 0.0), (20, 0.34851242743702926), (30, 0.26707651923055664), (100, 0.6579271180048778), (400, 0.5541655800685561), (799, 0.21991782507613777)], TOL);
    reference("ETHERM 5 signal", &s, &[(0, 0.0), (1, 0.2591277910328415), (2, 0.32204213859485714), (5, 0.3562647069902884), (13, 0.24485591407084042), (14, 0.24284509694659343), (19, 0.15837781870066114), (20, 0.22176873058876853), (30, 0.27898524259874047), (100, 0.42220189840417177), (400, 0.3558519056691223), (799, 0.18055498904380538)], TOL);
    let (b, w) = bad_bars();
    skips_bad("ETHERM", &ETHERM::compute_bars(&b, 5).unwrap().1, &ETHERM::compute_bars(&w, 5).unwrap().1);
    assert!(ETHERM::new_checked(0).is_err());
}

#[test]
fn ewma() {
    let c = &market().close;
    let out = EWMA::compute_slice(c, 20, true, 252).unwrap();
    value_case("EWMA", EWMA::default(), c, &out);
    reference("EWMA", &out, &[(0, 0.0), (1, 0.042993235788560076), (2, 0.05029326532779101), (5, 0.04450261391808978), (13, 0.03926319530918713), (14, 0.04216183287262989), (19, 0.04015481077786659), (20, 0.04336876447000826), (30, 0.042609774737700334), (100, 0.046865234545942644), (400, 0.04285919223653808), (799, 0.0431514548725753)], TOL);
    let o = hl2();
    let other = EWMA::compute_slice(&o, 7, false, 52).unwrap();
    value_case("EWMA other", EWMA::new_checked(7, false, 52).unwrap(), &o, &other);
    reference("EWMA other", &other, &[(0, 0.0), (1, 0.002757318979545898), (2, 0.002853065897953763), (5, 0.0025200353465203336), (13, 0.0023137613249229016), (14, 0.0021756257165357652), (19, 0.001924712340888624), (20, 0.0017785988848894533), (30, 0.002362881078965191), (100, 0.0034059281419305714), (400, 0.002707348314694611), (799, 0.001902900085101585)], TOL);
    let (b, w) = bad_close();
    skips_bad("EWMA", &EWMA::compute_slice(&b, 5, true, 252).unwrap(), &EWMA::compute_slice(&w, 5, true, 252).unwrap());
    assert!(EWMA::new_checked(0, true, 252).is_err());
    assert!(EWMA::new_checked(20, true, 0).is_err());
    assert!(EWMA::new_checked(20, true, 100_001).is_err());
}

#[test]
fn rv() {
    let c = &market().close;
    let out = RV::compute_slice(c, 20, true, 252).unwrap();
    value_case("RV", RV::default(), c, &out);
    reference("RV", &out, &[(0, NAN), (1, NAN), (2, NAN), (5, NAN), (13, NAN), (14, NAN), (19, NAN), (20, 0.037670203321592835), (30, 0.03824863735385733), (100, 0.04354381492416629), (400, 0.03696475586854838), (799, 0.031834083495866396)], TOL);
    let o = market().close;
    let other = RV::compute_slice(&o, 5, false, 52).unwrap();
    value_case("RV other", RV::new_checked(5, false, 52).unwrap(), &o, &other);
    reference("RV other", &other, &[(0, NAN), (1, NAN), (2, NAN), (5, 0.002831920874368711), (13, 0.0021286866542125707), (14, 0.002078637814446908), (19, 0.002029318014012572), (20, 0.0025248455972356992), (30, 0.002734424541186153), (100, 0.0033647998099433155), (400, 0.0011439847729170162), (799, 0.0018175409317454402)], TOL);
    let (b, w) = bad_close();
    skips_bad("RV", &RV::compute_slice(&b, 5, true, 252).unwrap(), &RV::compute_slice(&w, 5, true, 252).unwrap());
    assert!(RV::new_checked(0, true, 252).is_err());
    assert!(RV::new_checked(20, true, 0).is_err());
    assert!(RV::new_checked(20, true, 100_001).is_err());
}

#[test]
fn hv() {
    let c = &market().close;
    let out = HVPOP::compute_slice(c, 20, true, 252).unwrap();
    value_case("HVPOP", HVPOP::default(), c, &out);
    reference("HVPOP", &out, &[(0, NAN), (1, 0.0), (2, 0.0007669698332317083), (5, 0.03350542435038635), (13, 0.03994554448485388), (14, 0.04079285970302514), (19, 0.04007286094657242), (20, 0.043108848700037214), (30, 0.04309471538768883), (100, 0.048492713298653005), (400, 0.043794916903632394), (799, 0.03911114813570929)], TOL);
    let o = hl2();
    let other = HVPOP::compute_slice(&o, 7, false, 52).unwrap();
    value_case("HVPOP other", HVPOP::new_checked(7, false, 52).unwrap(), &o, &other);
    reference("HVPOP other", &other, &[(0, NAN), (1, 0.0), (2, 0.00037920597886799705), (5, 0.0007935089613388916), (13, 0.0020347628352828037), (14, 0.0020593812762401977), (19, 0.0013620759972737793), (20, 0.0013802742631933366), (30, 0.0022090935546639277), (100, 0.003189876912406794), (400, 0.0026996460110891496), (799, 0.0010645297337332164)], TOL);
    let (b, w) = bad_close();
    skips_bad("HVPOP", &HVPOP::compute_slice(&b, 5, true, 252).unwrap(), &HVPOP::compute_slice(&w, 5, true, 252).unwrap());
    assert!(HVPOP::new_checked(1, true, 252).is_err());
    assert!(HVPOP::new_checked(20, true, 0).is_err());
    assert!(HVPOP::new_checked(20, true, 100_001).is_err());
}

#[test]
fn gkv() {
    let bars = market().bars();
    let out = GKV::compute_bars(&bars, 20, true, 252).unwrap();
    bars_case("GKV", GKV::default(), &bars, &[&out], |x| vec![x.value()]);
    reference("GKV", &out, &[(0, 0.34504516462450907), (1, 0.24778381220457618), (2, 0.2025421753976064), (5, 0.1598927373910558), (13, 0.11721448195781914), (14, 0.11409540777285705), (19, 0.10262091563155808), (20, 0.10292974987653324), (30, 0.09927695669713126), (100, 0.10186036665561714), (400, 0.07869405945270448), (799, 0.09609002439583862)], TOL);
    let other = GKV::compute_bars(&bars, 5, false, 52).unwrap();
    bars_case("GKV other", GKV::new_checked(5, false, 52).unwrap(), &bars, &[&other], |x| vec![x.value()]);
    reference("GKV other", &other, &[(0, 0.010867901150973724), (1, 0.008190800922385388), (2, 0.006703012303709349), (5, 0.007003470907203849), (13, 0.005421778547153887), (14, 0.005313515540083385), (19, 0.004979748845077126), (20, 0.0053757411706864475), (30, 0.00614875661967848), (100, 0.006516149792351334), (400, 0.004525933244947002), (799, 0.005748358286499401)], TOL);
    let (b, w) = bad_bars();
    skips_bad("GKV", &GKV::compute_bars(&b, 5, true, 252).unwrap(), &GKV::compute_bars(&w, 5, true, 252).unwrap());
    assert!(GKV::new_checked(0, true, 252).is_err());
    assert!(GKV::new_checked(20, true, 0).is_err());
}

#[test]
fn hlv() {
    let bars = market().bars();
    let out = HLV::compute_bars(&bars, 20, true, 252).unwrap();
    bars_case("HLV", HLV::default(), &bars, &[&out], |x| vec![x.value()]);
    reference("HLV", &out, &[(0, 0.29324067408746696), (1, 0.21179404961573328), (2, 0.17415930382326777), (5, 0.13787517211383957), (13, 0.10171433016042823), (14, 0.09945164966981614), (19, 0.08971656673003509), (20, 0.09038480173140816), (30, 0.0872750298292725), (100, 0.08998008983809806), (400, 0.07056194314212588), (799, 0.08473061369803858)], TOL);
    let other = HLV::compute_bars(&bars, 5, false, 52).unwrap();
    bars_case("HLV other", HLV::new_checked(5, false, 52).unwrap(), &bars, &[&other], |x| vec![x.value()]);
    reference("HLV other", &other, &[(0, 0.009236213070528338), (1, 0.007117375903003855), (2, 0.005955131413500321), (5, 0.006123762448699536), (13, 0.0047690631137676225), (14, 0.004745582247422517), (19, 0.004413697479396799), (20, 0.004823628085424107), (30, 0.005404817457681254), (100, 0.005804221224668925), (400, 0.004007504934936509), (799, 0.005043853142528487)], TOL);
    let (b, w) = bad_bars();
    skips_bad("HLV", &HLV::compute_bars(&b, 5, true, 252).unwrap(), &HLV::compute_bars(&w, 5, true, 252).unwrap());
    assert!(HLV::new_checked(0, true, 252).is_err());
    assert!(HLV::new_checked(20, true, 0).is_err());
}

#[test]
fn rsv() {
    let bars = market().bars();
    let out = RSV::compute_bars(&bars, 20, true, 252).unwrap();
    bars_case("RSV", RSV::default(), &bars, &[&out], |x| vec![x.value()]);
    reference("RSV", &out, &[(0, NAN), (1, NAN), (2, NAN), (5, NAN), (13, NAN), (14, NAN), (19, 0.08899394427909862), (20, 0.09075282147185003), (30, 0.09017808721706336), (100, 0.10767168323692362), (400, 0.08078133439565895), (799, 0.09027716773787776)], TOL);
    let other = RSV::compute_bars(&bars, 5, false, 52).unwrap();
    bars_case("RSV other", RSV::new_checked(5, false, 52).unwrap(), &bars, &[&other], |x| vec![x.value()]);
    reference("RSV other", &other, &[(0, NAN), (1, NAN), (2, NAN), (5, 0.006024564313601444), (13, 0.005692085369762246), (14, 0.004843179820753593), (19, 0.0049104171815436285), (20, 0.005639899288797969), (30, 0.006020981902798082), (100, 0.006772274049898821), (400, 0.004721462745828536), (799, 0.005980768961361773)], TOL);
    let (b, w) = bad_bars();
    skips_bad("RSV", &RSV::compute_bars(&b, 5, true, 252).unwrap(), &RSV::compute_bars(&w, 5, true, 252).unwrap());
    assert!(RSV::new_checked(0, true, 252).is_err());
    assert!(RSV::new_checked(20, true, 0).is_err());
}

#[test]
fn jvolty() {
    let c = &market().close;
    let out = JVOLTY::compute_slice(c, 10).unwrap();
    value_case("JVOLTY", JVOLTY::default(), c, &out);
    reference("JVOLTY", &out, &[(0, 1.0), (1, 2.8244711434542107), (2, 2.8244711434542107), (5, 2.8244711434542107), (13, 2.8244711434542107), (14, 2.8244711434542107), (19, 1.9381718863330892), (20, 2.76783880004254), (30, 1.1963634198957176), (100, 1.576433084676775), (400, 1.0), (799, 1.0)], TOL);
    let h = hl2();
    let other = JVOLTY::compute_slice(&h, 30).unwrap();
    value_case("JVOLTY other", JVOLTY::new_checked(30).unwrap(), &h, &other);
    reference("JVOLTY hl2", &other, &[(0, 1.0), (1, 2.0327255619626854), (2, 2.0327255619626854), (5, 2.0327255619626854), (13, 2.0327255619626854), (14, 2.0327255619626854), (19, 2.0327255619626854), (20, 2.0327255619626854), (30, 2.0327255619626854), (100, 2.0327255619626854), (400, 1.3091850017141553), (799, 1.0)], TOL);
    let one = JVOLTY::compute_slice(c, 1).unwrap();
    assert!(one.iter().all(|v| v.is_finite()));
    let (b, w) = bad_close();
    skips_bad("JVOLTY", &JVOLTY::compute_slice(&b, 10).unwrap(), &JVOLTY::compute_slice(&w, 10).unwrap());
    assert!(JVOLTY::new_checked(0).is_err());
}

#[test]
fn jvoltyn() {
    let c = &market().close;
    let out = JVOLTYN::compute_slice(c, 10).unwrap();
    value_case("JVOLTYN", JVOLTYN::default(), c, &out);
    reference("JVOLTYN", &out, &[(0, 0.5), (1, 0.9391581900469228), (2, 0.9391581900469228), (5, 0.9391581900469228), (13, 0.9391581900469228), (14, 0.9391581900469228), (19, 0.803333071058169), (20, 0.9341192735641649), (30, 0.5731084900566922), (100, 0.70363117841283), (400, 0.5), (799, 0.5)], TOL);
    let h = hl2();
    let other = JVOLTYN::compute_slice(&h, 30).unwrap();
    value_case("JVOLTYN other", JVOLTYN::new_checked(30).unwrap(), &h, &other);
    reference("JVOLTYN hl2", &other, &[(0, 0.5), (1, 0.824782021229889), (2, 0.824782021229889), (5, 0.824782021229889), (13, 0.824782021229889), (14, 0.824782021229889), (19, 0.824782021229889), (20, 0.824782021229889), (30, 0.824782021229889), (100, 0.824782021229889), (400, 0.6139099212797479), (799, 0.5)], TOL);
    let one = JVOLTYN::compute_slice(c, 1).unwrap();
    assert!(one.iter().all(|v| v.is_finite()));
    let (b, w) = bad_close();
    skips_bad("JVOLTYN", &JVOLTYN::compute_slice(&b, 10).unwrap(), &JVOLTYN::compute_slice(&w, 10).unwrap());
    assert!(JVOLTYN::new_checked(0).is_err());
}

#[test]
fn vov() {
    let c = &market().close;
    let out = VOV::compute_slice(c, 20, 10).unwrap();
    value_case("VOV", VOV::default(), c, &out);
    reference("VOV", &out, &[(0, 0.0), (1, 0.0947016539144378), (2, 0.12904597091507117), (5, 0.12719209773838444), (13, 0.02510845071255804), (14, 0.024753499138067108), (19, 0.045657965792729266), (20, 0.04478598669524793), (30, 0.018707794989025164), (100, 0.05669499979219882), (400, 0.06266556234243098), (799, 0.016555087280638012)], TOL);
    let h = hl2();
    let other = VOV::compute_slice(&h, 7, 4).unwrap();
    value_case("VOV other", VOV::new_checked(7, 4).unwrap(), &h, &other);
    reference("VOV hl2", &other, &[(0, 0.0), (1, 0.09391575532503285), (2, 0.1153630476320744), (5, 0.05688486140180445), (13, 0.026811888413141232), (14, 0.02646927403528422), (19, 0.06962384938650253), (20, 0.08367778147093594), (30, 0.013573947384737618), (100, 0.028435484427784936), (400, 0.03015257719313576), (799, 0.027568405820790287)], TOL);
    let (b, w) = bad_close();
    skips_bad("VOV", &VOV::compute_slice(&b, 7, 4).unwrap(), &VOV::compute_slice(&w, 7, 4).unwrap());
    assert!(VOV::new_checked(0, 10).is_err());
    assert!(VOV::new_checked(20, 0).is_err());
}

#[test]
fn vr() {
    let bars = market().bars();
    let out = VR::compute_bars(&bars, 14).unwrap();
    bars_case("VR", VR::default(), &bars, &[&out], |x| vec![x.value()]);
    reference("VR", &out, &[(0, 0.0714285714285714), (1, 0.15846809517453053), (2, 0.17844144970077475), (5, 0.5319920855778372), (13, 0.4674425710583587), (14, 0.6928070572557602), (19, 0.41737708903075127), (20, 1.0823798743477564), (30, 1.2290747012358312), (100, 0.940067801635437), (400, 1.0287247366784544), (799, 0.8878427087738678)], TOL);
    let other = VR::compute_bars(&bars, 5).unwrap();
    reference("VR 5", &other, &[(0, 0.19999999999999996), (1, 0.40568393489027693), (2, 0.4358400608782278), (5, 0.9662502270017006), (13, 0.6981562352480917), (14, 0.9985882885153555), (19, 0.5572811788588622), (20, 1.3340358942297579), (30, 1.2623865750565408), (100, 0.9362713314799003), (400, 1.1121471355093113), (799, 0.9147662930892895)], TOL);
    let (b, w) = bad_bars();
    skips_bad("VR", &VR::compute_bars(&b, 5).unwrap(), &VR::compute_bars(&w, 5).unwrap());
    assert!(VR::new_checked(0).is_err());
}

#[test]
fn yzv() {
    let bars = market().bars();
    let out = YZV::compute_bars(&bars, 20).unwrap();
    bars_case("YZV", YZV::default(), &bars, &[&out], |x| vec![x.value()]);
    reference("YZV", &out, &[(0, 0.023341811904686757), (1, 0.01665341116206543), (2, 0.013589311592728238), (5, 0.010407219586286699), (13, 0.00749202770042532), (14, 0.007290340002386684), (19, 0.006478320782198042), (20, 0.006534886841034311), (30, 0.006189789703564964), (100, 0.00622073434751545), (400, 0.004894550519797241), (799, 0.0058255178009451805)], TOL);
    let other = YZV::compute_bars(&bars, 5).unwrap();
    bars_case("YZV other", YZV::new_checked(5).unwrap(), &bars, &[&other], |x| vec![x.value()]);
    reference("YZV 5", &other, &[(0, 0.011800798651607991), (1, 0.008654291684715204), (2, 0.007036493564894038), (5, 0.006855654285436057), (13, 0.005389268910363991), (14, 0.00529735894699602), (19, 0.0048500972517713905), (20, 0.0054173861977373965), (30, 0.006004560350585832), (100, 0.006367728566606862), (400, 0.004580962446845914), (799, 0.005654656757938431)], TOL);
    let (b, w) = bad_bars();
    skips_bad("YZV", &YZV::compute_bars(&b, 5).unwrap(), &YZV::compute_bars(&w, 5).unwrap());
    assert!(YZV::new_checked(0).is_err());
}

#[test]
fn ui() {
    let c = &market().close;
    let out = UIRH::compute_slice(c, 14).unwrap();
    value_case("UIRH", UIRH::default(), c, &out);
    reference("UIRH", &out, &[(0, NAN), (1, NAN), (2, NAN), (5, NAN), (13, 0.3972906298836012), (14, 0.3972906298836012), (19, 0.40569774399349123), (20, 0.423828259848799), (30, 0.8681702030110445), (100, 1.1613921839059587), (400, 0.6185203403682503), (799, 0.3758611836547847)], TOL);
    let h = hl2();
    let other = UIRH::compute_slice(&h, 30).unwrap();
    value_case("UIRH other", UIRH::new_checked(30).unwrap(), &h, &other);
    reference("UIRH hl2", &other, &[(0, NAN), (1, NAN), (2, NAN), (5, NAN), (13, NAN), (14, NAN), (19, NAN), (20, NAN), (30, 0.5927727884061237), (100, 1.9315932802408733), (400, 0.5299257895240184), (799, 1.1948703214045273)], TOL);
    let (b, w) = bad_close();
    skips_bad("UIRH", &UIRH::compute_slice(&b, 5).unwrap(), &UIRH::compute_slice(&w, 5).unwrap());
    assert!(UIRH::new_checked(0).is_err());
}

#[test]
fn display_and_names() {
    assert_eq!(ADR::default().to_string(), "ADR(14, Sma)");
    assert_eq!(BBWN::default().to_string(), "BBWN(20, 2, 252)");
    assert_eq!(CV::default().name(), "CV");
    assert_eq!(YZV::default().to_string(), "YZV(20)");
}
