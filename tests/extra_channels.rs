//! Price channels and bands ported from mihakralj/pinescript: streaming = batch, reference
//! values from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, N, T0};
use taflow::channels::extra::*;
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

/// The same for a single-input indicator fed with the close.
fn value_case<T: ValueIndicator + Clone>(name: &str, ind: T, data: &[f64], batch: &[&Vec<f64>], outs: impl Fn(&T) -> Vec<f64>) {
    let first = run(ind.clone(), |x, i| {
        x.update_raw(data[i]);
        outs(x)
    });
    for (k, (s, b)) in first.iter().zip(batch).enumerate() {
        check(&format!("{name} output {k}"), s, b, 0.0);
    }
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
        outs(x)
    });
    for (k, (s, b)) in again.iter().zip(&first).enumerate() {
        check(&format!("{name} output {k} after reset"), s, b, 0.0);
    }
}

/// Market bars with a NaN high at index 5: batch gives NaN there and the bar is skipped.
fn bad_bars() -> Vec<Bar> {
    let mut b = market().bars()[..30].to_vec();
    b[5].high = f64::NAN;
    b
}

fn skips_bad_bar(out: &[f64], clean: &[f64]) {
    assert!(out[5].is_nan() && out[4].to_bits() == clean[4].to_bits() && out[6].is_finite());
}

#[test]
fn aberr() {
    let c = &market().close;
    let (u, l, m) = ABERR::compute_slice(c, 20, AberrationMaType::Sma, 2.0).unwrap();
    value_case("ABERR", ABERR::default(), c, &[&u, &l, &m], |x| vec![x.upper(), x.lower(), x.middle()]);
    reference("ABERR upper", &u, &[(0, NAN), (1, NAN), (2, NAN), (5, NAN), (18, NAN), (19, 292.4174780799118), (20, 282.4761483156157), (100, 100.19939070088057), (400, 104.63790649814129), (799, 96.30689652254111)], TOL);
    reference("ABERR lower", &l, &[(0, NAN), (18, NAN), (19, -90.75025181790369), (20, -80.71096926132873), (100, 97.7198654755201), (400, 103.22460132064987), (799, 94.98884459316793)], TOL);
    reference("ABERR ma", &m, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.8825895271435), (100, 98.95962808820033), (400, 103.93125390939558), (799, 95.64787055785452)], TOL);

    let (u, _, m) = ABERR::compute_slice(c, 14, AberrationMaType::Hma, 1.5).unwrap();
    reference("ABERR HMA upper", &u, &[(0, NAN), (13, NAN), (15, NAN), (16, 241.45343842385068), (17, 230.9193080694684), (100, 99.664995757371), (799, 96.01026225497628)], TOL);
    reference("ABERR HMA ma", &m, &[(0, NAN), (13, NAN), (15, NAN), (16, 101.04699212720983), (17, 101.27062683682979), (100, 99.22392892968304), (799, 95.67009359316184)], TOL);
    let (u, _, m) = ABERR::compute_slice(c, 14, AberrationMaType::Ema, 1.5).unwrap();
    reference("ABERR EMA ma", &m, &[(12, NAN), (13, 100.61784187210716), (14, 100.71095953860231), (100, 99.03608423600728), (799, 95.72478504320884)], TOL);
    reference("ABERR EMA upper", &u, &[(12, NAN), (13, 240.76412162254215), (14, 230.21079091492405), (100, 99.74058095797608), (799, 96.05565452134697)], TOL);
    let (_, _, m) = ABERR::compute_slice(c, 14, AberrationMaType::Wma, 1.5).unwrap();
    reference("ABERR WMA ma", &m, &[(12, NAN), (13, 100.65014258310588), (14, 100.74326024960104), (799, 95.79060799281316)], TOL);
    let (_, _, m) = ABERR::compute_slice(c, 14, AberrationMaType::Rma, 1.5).unwrap();
    reference("ABERR RMA ma", &m, &[(12, NAN), (13, 100.61784187210716), (14, 100.66772633630099), (799, 95.71716172742705)], TOL);

    for t in [AberrationMaType::Wma, AberrationMaType::Hma] {
        let (u, l, m) = ABERR::compute_slice(c, 9, t, 1.0).unwrap();
        value_case("ABERR other", ABERR::new_checked(9, t, 1.0).unwrap(), c, &[&u, &l, &m], |x| vec![x.upper(), x.lower(), x.middle()]);
    }
    assert!(ABERR::new_checked(0, AberrationMaType::Sma, 2.0).is_err());
    assert!(ABERR::new_checked(20, AberrationMaType::Sma, 0.05).is_err());
    assert!(ABERR::new_checked(20, AberrationMaType::Sma, f64::NAN).is_err());
}

#[test]
fn apchannel() {
    let bars = market().bars();
    let (md, u, l) = APCHANNEL::compute_bars(&bars, 45, 30, 15).unwrap();
    bars_case("APCHANNEL", APCHANNEL::default(), &bars, &[&md, &u, &l], |x| vec![x.median(), x.upper(), x.lower()]);
    reference("APCHANNEL median", &md, &[(0, 99.97211632394202), (1, 99.97211632394202), (15, 99.97211632394202), (30, 102.33438947922018), (45, 101.54247658842668), (46, 101.26067692372473), (400, 103.74865585962127), (799, 95.83536289417137)], TOL);
    reference("APCHANNEL upper", &u, &[(0, 100.12983694160381), (30, 102.49211009688197), (45, 102.66163983655223), (46, 102.37892824708737), (400, 103.70153109698968), (799, 96.46522554487626)], TOL);
    reference("APCHANNEL lower", &l, &[(0, 99.44352346088115), (30, 102.1766688615584), (45, 100.42331334030115), (46, 100.14242560036209), (400, 103.79578062225285), (799, 95.20550024346649)], TOL);
    let (md, u, l) = APCHANNEL::compute_bars(&bars, 10, 3, 7).unwrap();
    reference("APCHANNEL(10,3,7) median", &md, &[(0, 99.97211632394202), (1, 99.97211632394202), (5, 100.64904678549848), (11, 100.96455837599456), (799, 95.70038839310502)], TOL);
    reference("APCHANNEL(10,3,7) upper", &u, &[(1, 100.12983694160381), (5, 101.17763964855936), (11, 101.29613125705033), (799, 96.03834240597192)], TOL);
    reference("APCHANNEL(10,3,7) lower", &l, &[(1, 99.44352346088115), (5, 100.12045392243762), (11, 100.63298549493877), (799, 95.36243438023811)], TOL);
    assert!(APCHANNEL::new_checked(0, 30, 15).is_err() && APCHANNEL::new_checked(45, 0, 15).is_err() && APCHANNEL::new_checked(45, 30, 0).is_err());
    let clean = APCHANNEL::compute_bars(&market().bars()[..30], 4, 3, 2).unwrap().0;
    skips_bad_bar(&APCHANNEL::compute_bars(&bad_bars(), 4, 3, 2).unwrap().0, &clean);
}

#[test]
fn apz() {
    let bars = market().bars();
    let (md, u, l) = APZ::compute_bars(&bars, 20, 2.0, PriceType::Close).unwrap();
    bars_case("APZ", APZ::default(), &bars, &[&md, &u, &l], |x| vec![x.middle(), x.upper(), x.lower()]);
    reference("APZ middle", &md, &[(0, 22.354444795485072), (1, 36.22363969602445), (2, 49.8513457923797), (5, 80.04821404477039), (100, 99.00725833948225), (799, 95.74387489244756)], TOL);
    reference("APZ upper", &u, &[(0, 22.661373514839145), (1, 36.75601342811066), (2, 50.55420290930487), (5, 81.4106158329472), (100, 100.8631165246094), (799, 97.31782293054975)], TOL);
    reference("APZ lower", &l, &[(0, 22.047516076131), (1, 35.691265963938235), (2, 49.14848867545454), (5, 78.68581225659358), (100, 97.1514001543551), (799, 94.16992685434538)], TOL);
    let (md, u, _) = APZ::compute_bars(&bars, 9, 1.5, PriceType::Median).unwrap();
    reference("APZ(9, hl2) middle", &md, &[(0, 33.2622267337475), (1, 53.31973957967671), (2, 69.95950538915098), (799, 95.70221070398499)], TOL);
    reference("APZ(9, hl2) upper", &u, &[(0, 33.60538347410883), (1, 53.913763668589795), (2, 70.69476116162453), (799, 96.80226656658829)], TOL);
    assert!(APZ::new_checked(0, 2.0, PriceType::Close).is_err());
    assert!(APZ::new_checked(5001, 2.0, PriceType::Close).is_err());
    assert!(APZ::new_checked(5000, 2.0, PriceType::Close).is_ok());
    assert!(APZ::new_checked(20, 0.0005, PriceType::Close).is_err());
    let clean = APZ::compute_bars(&market().bars()[..30], 5, 2.0, PriceType::Close).unwrap().0;
    skips_bad_bar(&APZ::compute_bars(&bad_bars(), 5, 2.0, PriceType::Close).unwrap().0, &clean);
}

#[test]
fn decaychannel() {
    let bars = market().bars();
    let (u, l) = DECAYCHANNEL::compute_bars(&bars, 100).unwrap();
    bars_case("DECAYCHANNEL", DECAYCHANNEL::default(), &bars, &[&u, &l], |x| vec![x.upper(), x.lower()]);
    reference("DECAYCHANNEL high", &u, &[(0, 100.12983694160381), (1, 100.56171659332522), (2, 100.77148137162548), (5, 101.66390934780884), (100, 99.96561364414286), (400, 104.58877048468366), (799, 96.52147826252391)], TOL);
    reference("DECAYCHANNEL low", &l, &[(0, 99.44352346088115), (1, 99.44738542296346), (2, 99.45650003306565), (5, 99.53509465286508), (100, 97.76675045770473), (400, 103.08187780524743), (799, 95.22989389349995)], TOL);
    let (u, l) = DECAYCHANNEL::compute_bars(&bars, 15).unwrap();
    reference("DECAYCHANNEL(15) high", &u, &[(0, 100.12983694160381), (1, 100.56171659332522), (2, 100.77148137162548), (30, 101.15035065294441), (799, 95.91281065363606)], TOL);
    reference("DECAYCHANNEL(15) low", &l, &[(0, 99.44352346088115), (1, 99.46877136507094), (2, 99.5262713638254), (30, 99.89985991880626), (799, 95.22989389349995)], TOL);
    assert!(DECAYCHANNEL::new_checked(0).is_err());
    let clean = DECAYCHANNEL::compute_bars(&market().bars()[..30], 10).unwrap().0;
    skips_bad_bar(&DECAYCHANNEL::compute_bars(&bad_bars(), 10).unwrap().0, &clean);
}

#[test]
fn fcb() {
    let bars = market().bars();
    let (u, l) = FCB::compute_bars(&bars, 20).unwrap();
    bars_case("FCB", FCB::default(), &bars, &[&u, &l], |x| vec![x.upper(), x.lower()]);
    reference("FCB upper", &u, &[(0, 100.12983694160381), (1, 100.12983694160381), (3, 100.12983694160381), (5, 100.12983694160381), (19, 101.86965370419003), (20, 101.86965370419003), (400, 104.92134342456963), (799, 96.68933730192764)], TOL);
    reference("FCB lower", &l, &[(0, 99.44352346088115), (3, 99.44352346088115), (20, 99.44352346088115), (400, 102.37841473789607), (799, 94.51786053513294)], TOL);
    let (u, l) = FCB::compute_bars(&bars, 5).unwrap();
    reference("FCB(5) upper", &u, &[(0, 100.12983694160381), (2, 100.12983694160381), (3, 100.12983694160381), (6, 101.66390934780884), (799, 96.68933730192764)], TOL);
    reference("FCB(5) lower", &l, &[(0, 99.44352346088115), (2, 99.44352346088115), (6, 99.44352346088115), (799, 95.24434071972728)], TOL);
    assert!(FCB::new_checked(0).is_err());
    let clean = FCB::compute_bars(&market().bars()[..30], 3).unwrap().0;
    let out = FCB::compute_bars(&bad_bars(), 3).unwrap().0;
    assert!(out[5].is_nan() && out[4] == clean[4] && out[6].is_finite());
}

#[test]
fn jbands() {
    let bars = market().bars();
    let (u, l) = JBANDS::compute_bars(&bars, 10, PriceType::Close).unwrap();
    bars_case("JBANDS", JBANDS::default(), &bars, &[&u, &l], |x| vec![x.upper(), x.lower()]);
    reference("JBANDS upper", &u, &[(0, 100.27428926042978), (1, 100.64892109544917), (2, 100.9161563844699), (10, 102.42693136252976), (11, 102.31098731400455), (100, 102.02502134512105), (799, 98.69023925752698)], TOL);
    reference("JBANDS lower", &l, &[(0, 99.44352346088115), (1, 99.20301864118817), (2, 99.17325269734576), (10, 98.77104584266081), (11, 98.7572801406771), (100, 95.94596164968502), (799, 92.74760656855852)], TOL);
    let (u, l) = JBANDS::compute_bars(&bars, 30, PriceType::Typical).unwrap();
    reference("JBANDS(30, hlc3) upper", &u, &[(0, 100.18420899580815), (1, 100.58095049972542), (2, 100.87505966472513), (799, 101.24118897785695)], TOL);
    reference("JBANDS(30, hlc3) lower", &l, &[(0, 99.44352346088115), (1, 99.13067060269707), (2, 98.98277769681845), (799, 90.17220244883063)], TOL);
    assert!(JBANDS::new_checked(0, PriceType::Close).is_err());
    let one = JBANDS::compute_bars(&bars, 1, PriceType::Close).unwrap();
    assert!(one.0.iter().chain(&one.1).all(|v| v.is_finite()), "period 1 stays finite");
    let clean = JBANDS::compute_bars(&market().bars()[..30], 5, PriceType::Close).unwrap().0;
    skips_bad_bar(&JBANDS::compute_bars(&bad_bars(), 5, PriceType::Close).unwrap().0, &clean);
}

#[test]
fn regchannel() {
    let c = &market().close;
    let (u, m, l) = REGCHANNEL::compute_slice(c, 20, 2.0).unwrap();
    value_case("REGCHANNEL", REGCHANNEL::default(), c, &[&u, &m, &l], |x| vec![x.upper(), x.middle(), x.lower()]);
    reference("REGCHANNEL upper", &u, &[(0, NAN), (18, NAN), (19, 101.91494316575269), (20, 101.84050119092261), (100, 99.63396085293225), (799, 96.43186733475211)], TOL);
    reference("REGCHANNEL mid", &m, &[(0, NAN), (18, NAN), (19, 101.31934543700233), (20, 101.25511582064524), (100, 98.78163183938418), (799, 95.93252515251613)], TOL);
    reference("REGCHANNEL lower", &l, &[(0, NAN), (18, NAN), (19, 100.72374770825196), (20, 100.66973045036788), (100, 97.9293028258361), (799, 95.43318297028016)], TOL);
    let (u, m, l) = REGCHANNEL::compute_slice(c, 7, 1.0).unwrap();
    reference("REGCHANNEL(7, 1) upper", &u, &[(5, NAN), (6, 101.29309679714257), (7, 101.1393883959494), (799, 95.76223407326175)], TOL);
    reference("REGCHANNEL(7, 1) mid", &m, &[(5, NAN), (6, 101.10614726394697), (7, 100.9538159540713), (799, 95.60376485374081)], TOL);
    reference("REGCHANNEL(7, 1) lower", &l, &[(5, NAN), (6, 100.91919773075136), (7, 100.76824351219321), (799, 95.44529563421987)], TOL);
    assert!(REGCHANNEL::new_checked(1, 2.0).is_err() && REGCHANNEL::new_checked(0, 2.0).is_err());
    assert!(REGCHANNEL::new_checked(20, 0.09).is_err() && REGCHANNEL::new_checked(20, f64::INFINITY).is_err());
}

#[test]
fn stbands() {
    let bars = market().bars();
    let (u, l) = STBANDS::compute_bars(&bars, 10, 3.0, PriceType::Close).unwrap();
    bars_case("STBANDS", STBANDS::default(), &bars, &[&u, &l], |x| vec![x.upper(), x.lower()]);
    reference("STBANDS upper", &u, &[(0, 101.84562064341047), (1, 101.84562064341047), (2, 101.84562064341047), (9, 101.84562064341047), (10, 101.84562064341047), (100, 100.84595392672182), (799, 97.27329229773942)], TOL);
    reference("STBANDS lower", &l, &[(0, 97.72773975907451), (1, 97.9347528891211), (2, 98.36157432338123), (9, 98.59630193448166), (10, 98.59630193448166), (100, 97.34369909754639), (799, 94.50447138771668)], TOL);
    let (u, l) = STBANDS::compute_bars(&bars, 5, 1.5, PriceType::Median).unwrap();
    reference("STBANDS(5, 1.5, hl2) upper", &u, &[(0, 100.81615042232647), (1, 100.81615042232647), (2, 100.81615042232647), (799, 96.74906508651065)], TOL);
    reference("STBANDS(5, 1.5, hl2) lower", &l, &[(0, 98.7572099801585), (1, 99.04854805583315), (2, 99.4123867098431), (799, 95.06180883380708)], TOL);
    assert!(STBANDS::new_checked(0, 3.0, PriceType::Close).is_err() && STBANDS::new_checked(10, 0.0, PriceType::Close).is_err());
    let clean = STBANDS::compute_bars(&market().bars()[..30], 5, 3.0, PriceType::Close).unwrap().1;
    skips_bad_bar(&STBANDS::compute_bars(&bad_bars(), 5, 3.0, PriceType::Close).unwrap().1, &clean);
}

#[test]
fn ubands() {
    let c = &market().close;
    let (m, u, l) = UBANDS::compute_slice(c, 20, 1.0).unwrap();
    value_case("UBANDS", UBANDS::default(), c, &[&m, &u, &l], |x| vec![x.middle(), x.upper(), x.lower()]);
    reference("UBANDS middle", &m, &[(0, 99.97211632394202), (1, 100.35092293960565), (2, 100.73195358874705), (3, 101.00959418047267), (19, 101.4516743059042), (20, 101.40786143332468), (100, 99.22869666660779), (799, 95.7105848352372)], TOL);
    reference("UBANDS upper", &u, &[(0, 99.97211632394202), (2, 100.73711818609289), (3, 101.21845371492422), (19, 101.83293783230927), (20, 101.8025367209144), (100, 99.52731741059262), (799, 95.96143527389492)], TOL);
    reference("UBANDS lower", &l, &[(0, 99.97211632394202), (2, 100.72678899140121), (3, 100.80073464602113), (19, 101.07041077949914), (20, 101.01318614573496), (100, 98.93007592262296), (799, 95.45973439657948)], TOL);
    let (m, u, _) = UBANDS::compute_slice(c, 7, 2.5).unwrap();
    reference("UBANDS(7, 2.5) middle", &m, &[(0, 99.97211632394202), (1, 100.35092293960565), (2, 100.73493805446714), (3, 100.87448453853104), (799, 95.73718279423102)], TOL);
    reference("UBANDS(7, 2.5) upper", &u, &[(1, 100.35092293960565), (2, 100.74354184261455), (3, 101.22770518036809), (799, 96.05037950891669)], TOL);
    assert!(UBANDS::new_checked(0, 1.0).is_err() && UBANDS::new_checked(20, 0.005).is_err());
}

#[test]
fn uchannel() {
    let bars = market().bars();
    let (m, u, l) = UCHANNEL::compute_bars(&bars, 20, 20, 1.0, PriceType::Close).unwrap();
    bars_case("UCHANNEL", UCHANNEL::default(), &bars, &[&m, &u, &l], |x| vec![x.middle(), x.upper(), x.lower()]);
    reference("UCHANNEL middle", &m, &[(0, 99.97211632394202), (1, 100.35092293960565), (2, 100.73195358874705), (3, 101.00959418047267), (100, 99.22869666660779), (799, 95.7105848352372)], TOL);
    reference("UCHANNEL upper", &u, &[(0, 100.65842980466468), (1, 101.14966968116572), (2, 101.58447010965654), (3, 101.84320728936756), (100, 100.07555664599863), (799, 96.43559165723183)], TOL);
    reference("UCHANNEL lower", &l, &[(0, 99.28580284321936), (1, 99.55217619804559), (2, 99.87943706783756), (3, 100.1759810715778), (100, 98.38183668721695), (799, 94.98557801324257)], TOL);
    let (m, u, _) = UCHANNEL::compute_bars(&bars, 8, 13, 2.0, PriceType::Typical).unwrap();
    reference("UCHANNEL(8, 13, 2, hlc3) middle", &m, &[(0, 99.84849224214234), (1, 100.22520312823201), (2, 100.58857357427416), (3, 100.84909952360789), (799, 95.61535009909433)], TOL);
    reference("UCHANNEL(8, 13, 2, hlc3) upper", &u, &[(0, 101.22111920358766), (1, 101.82269661135214), (2, 102.16118223629941), (3, 102.17928180032862), (799, 96.82653855797435)], TOL);
    assert!(UCHANNEL::new_checked(0, 20, 1.0, PriceType::Close).is_err());
    assert!(UCHANNEL::new_checked(20, 0, 1.0, PriceType::Close).is_err());
    assert!(UCHANNEL::new_checked(20, 20, 0.0, PriceType::Close).is_err());
    let clean = UCHANNEL::compute_bars(&market().bars()[..30], 5, 5, 1.0, PriceType::Close).unwrap().1;
    skips_bad_bar(&UCHANNEL::compute_bars(&bad_bars(), 5, 5, 1.0, PriceType::Close).unwrap().1, &clean);
}

#[test]
fn accbands_range() {
    let bars = market().bars();
    let (m, u, l) = ACCBANDS_RANGE::compute_bars(&bars, 20, 2.0).unwrap();
    bars_case("ACCBANDS_RANGE", ACCBANDS_RANGE::default(), &bars, &[&m, &u, &l], |x| vec![x.middle(), x.upper(), x.lower()]);
    reference("ACCBANDS_RANGE middle", &m, &[(0, 99.97211632394202), (1, 100.16151963177384), (2, 100.35464606576613), (19, 100.83361313100406), (20, 100.8825895271435), (100, 98.95962808820028), (799, 95.64787055785457)], TOL);
    reference("ACCBANDS_RANGE upper", &u, &[(0, 101.50246390304913), (1, 101.83083698974724), (2, 101.88876148413401), (19, 102.7582218788892), (20, 102.8861164989066), (100, 101.23875392273264), (799, 97.4638448265719)], TOL);
    reference("ACCBANDS_RANGE lower", &l, &[(0, 98.07089649943583), (1, 98.11818643404042), (2, 98.3860535292611), (19, 98.85981212936954), (20, 98.8981400394251), (100, 96.69897662146292), (799, 93.819306933132)], TOL);
    let (m, u, _) = ACCBANDS_RANGE::compute_bars(&bars, 7, 0.5).unwrap();
    reference("ACCBANDS_RANGE(7, 0.5) middle", &m, &[(0, 99.97211632394202), (1, 100.16151963177384), (6, 100.64928876230125), (7, 100.75868815273012), (799, 95.77181544716761)], TOL);
    reference("ACCBANDS_RANGE(7, 0.5) upper", &u, &[(0, 100.47299368196514), (1, 100.7170418230352), (6, 101.41214058037184), (7, 101.52925670792698), (799, 96.52762096616587)], TOL);
    assert!(ACCBANDS_RANGE::new_checked(0, 2.0).is_err() && ACCBANDS_RANGE::new_checked(20, 0.0).is_err());
    let clean = ACCBANDS_RANGE::compute_bars(&market().bars()[..30], 5, 2.0).unwrap().1;
    skips_bad_bar(&ACCBANDS_RANGE::compute_bars(&bad_bars(), 5, 2.0).unwrap().1, &clean);
}

#[test]
fn maenv() {
    let c = &market().close;
    let (m, u, l) = MAENV::compute_slice(c, 20, 1.0, EnvelopeMaType::Ema).unwrap();
    value_case("MAENV", MAENV::default(), c, &[&m, &u, &l], |x| vec![x.middle(), x.upper(), x.lower()]);
    reference("MAENV middle", &m, &[(0, 99.97211632394202), (1, 100.17098979716542), (2, 100.38025701551189), (100, 99.11451005364142), (799, 95.71177465940944)], TOL);
    reference("MAENV upper", &u, &[(0, 100.97183748718143), (1, 101.17269969513707), (2, 101.384059585667), (100, 100.10565515417784), (799, 96.66889240600354)], TOL);
    reference("MAENV lower", &l, &[(0, 98.9723951607026), (1, 99.16927989919377), (2, 99.37645444535677), (100, 98.12336495310501), (799, 94.75465691281535)], TOL);
    let (m, _, _) = MAENV::compute_slice(c, 9, 2.5, EnvelopeMaType::Sma).unwrap();
    reference("MAENV SMA middle", &m, &[(0, 99.97211632394202), (1, 100.16151963177384), (8, 100.66453693138997), (9, 100.69748831694848), (799, 95.81562896114559)], TOL);
    let (m, u, l) = MAENV::compute_slice(c, 9, 2.5, EnvelopeMaType::Wma).unwrap();
    reference("MAENV WMA middle", &m, &[(0, 19.994423264788402), (1, 37.84300526773305), (8, 100.76952189749171), (9, 100.69035027000741), (799, 95.74526202643526)], TOL);
    reference("MAENV WMA upper", &u, &[(0, 20.494283846408113), (1, 38.789080399426375), (8, 103.28875994492901), (9, 103.2076090267576), (799, 98.13889357709614)], TOL);
    value_case("MAENV WMA", MAENV::new_checked(9, 2.5, EnvelopeMaType::Wma).unwrap(), c, &[&m, &u, &l], |x| vec![x.middle(), x.upper(), x.lower()]);
    assert!(MAENV::new_checked(0, 1.0, EnvelopeMaType::Ema).is_err() && MAENV::new_checked(20, 0.0, EnvelopeMaType::Sma).is_err());
}

/// The market with bar times `T0 + i * step` seconds.
fn bars_step(step: u64) -> Vec<Bar> {
    let mut b = market().bars();
    for (i, x) in b.iter_mut().enumerate() {
        x.ts = T0 + i as u64 * step;
    }
    b
}

#[test]
fn vwapbands() {
    let bars = market().bars();
    let (v, u1, l1, u2, l2) = VWAPBANDS::compute_bars(&bars, VwapSession::Day, 1.0, PriceType::Typical).unwrap();
    bars_case("VWAPBANDS", VWAPBANDS::default(), &bars, &[&v, &u1, &l1, &u2, &l2], |x| vec![x.value(), x.upper1(), x.lower1(), x.upper2(), x.lower2()]);
    // Daily bars with a daily session: every bar is its own session, so the bands collapse.
    let r = [(0, 99.84849224214234), (1, 100.22520312823201), (2, 100.55576570878686), (100, 99.53514799232998), (799, 95.64269828124647)];
    for (name, s) in [("vwap", &v), ("upper1", &u1), ("lower1", &l1), ("upper2", &u2), ("lower2", &l2)] {
        reference(&format!("VWAPBANDS {name}"), s, &r, TOL);
    }

    let (v, u1, _, _, l2) = VWAPBANDS::compute_bars(&bars, VwapSession::Week, 1.5, PriceType::Typical).unwrap();
    reference("VWAPBANDS 1W vwap", &v, &[(0, 99.84849224214234), (1, 99.93344932246237), (2, 100.15580162598059), (5, 100.56553843649955), (6, 100.83549492431878), (7, 100.81581372233049), (100, 99.11905583657057), (799, 95.67161304967664)], TOL);
    reference("VWAPBANDS 1W upper1", &u1, &[(0, 99.84849224214234), (1, 100.16960550149224), (2, 100.64154068837517), (5, 101.21507029479027), (6, 100.83549492431878), (7, 100.85823473685974), (100, 99.43170889266274), (799, 95.79926786855455)], TOL);
    reference("VWAPBANDS 1W lower2", &l2, &[(0, 99.84849224214234), (1, 99.4611369644026), (2, 99.18432350119143), (5, 99.26647471991814), (6, 100.83549492431878), (7, 100.73097169327198), (100, 98.49374972438622), (799, 95.41630341192081)], TOL);

    // 7-minute bars, 45-minute sessions counted from the first bar of each day.
    let b7 = bars_step(420);
    let (v, u1, l1, u2, l2) = VWAPBANDS::compute_bars(&b7, VwapSession::Minutes(45), 1.5, PriceType::Typical).unwrap();
    bars_case("VWAPBANDS 45m", VWAPBANDS::new_checked(VwapSession::Minutes(45), 1.5, PriceType::Typical).unwrap(), &b7, &[&v, &u1, &l1, &u2, &l2], |x| vec![x.value(), x.upper1(), x.lower1(), x.upper2(), x.lower2()]);
    reference("VWAPBANDS 45m vwap", &v, &[(0, 99.84849224214234), (1, 99.93344932246237), (2, 100.15580162598059), (6, 100.61184489137456), (7, 100.77517613045), (8, 100.70266409030434), (100, 99.53514799232998), (799, 95.73225716222345)], TOL);
    reference("VWAPBANDS 45m upper1", &u1, &[(0, 99.84849224214234), (1, 100.16960550149224), (2, 100.64154068837517), (6, 101.22243908881983), (7, 100.77517613045), (8, 100.77343820964785), (100, 99.53514799232998), (799, 95.89954134898194)], TOL);

    // 7-minute bars, daily sessions: one session spans many bars; new UTC days start at bars 16 and 221.
    let (v, u1, _, _, l2) = VWAPBANDS::compute_bars(&b7, VwapSession::Day, 1.5, PriceType::Typical).unwrap();
    reference("VWAPBANDS 7m/1D vwap", &v, &[(0, 99.84849224214234), (1, 99.93344932246237), (15, 100.6426905494296), (16, 101.41450868723507), (17, 101.44791727855576), (221, 103.12470673324545), (222, 102.94257619456677), (223, 102.90487604036831), (400, 102.9754480753697), (799, 96.74682335866794)], TOL);
    reference("VWAPBANDS 7m/1D upper1", &u1, &[(0, 99.84849224214234), (1, 100.16960550149224), (15, 101.12761058112775), (16, 101.41450868723507), (17, 101.49803016548361), (221, 103.12470673324545), (222, 103.26062703589793), (223, 103.12091114155058), (400, 104.82112753747671), (799, 98.19688378281779)], TOL);
    reference("VWAPBANDS 7m/1D lower2", &l2, &[(0, 99.84849224214234), (1, 99.4611369644026), (15, 99.67285048603331), (16, 101.41450868723507), (17, 101.34769150470007), (221, 103.12470673324545), (222, 102.30647451190445), (223, 102.47280583800375), (400, 99.28408915115565), (799, 93.84670251036823)], TOL);

    // A skipped first bar of a day (NaN volume) still anchors that day's 45-minute buckets
    // and starts its session: from the next bucket (bar 23) on, nothing differs.
    let clean = VWAPBANDS::compute_bars(&b7, VwapSession::Minutes(45), 1.5, PriceType::Typical).unwrap();
    let mut gap = b7.clone();
    gap[16].volume = f64::NAN;
    let with_gap = VWAPBANDS::compute_bars(&gap, VwapSession::Minutes(45), 1.5, PriceType::Typical).unwrap();
    assert!(with_gap.0[16].is_nan());
    for i in 23..221 {
        assert_eq!(with_gap.0[i].to_bits(), clean.0[i].to_bits(), "VWAPBANDS after a skipped session start [{i}]");
        assert_eq!(with_gap.1[i].to_bits(), clean.1[i].to_bits(), "VWAPBANDS upper1 after a skipped session start [{i}]");
    }

    // Zero volume: the bar does not enter the sums; with no volume yet the VWAP is the price.
    let mut z = market().bars()[..3].to_vec();
    for b in &mut z {
        b.volume = 0.0;
        b.ts = T0;
    }
    let (v, u1, ..) = VWAPBANDS::compute_bars(&z, VwapSession::Never, 1.0, PriceType::Close).unwrap();
    assert_eq!(v[2], z[2].close);
    assert_eq!(u1[2], z[2].close);

    assert!(VWAPBANDS::new_checked(VwapSession::Day, 0.05, PriceType::Typical).is_err());
    assert!(VWAPBANDS::new_checked(VwapSession::Minutes(0), 1.0, PriceType::Typical).is_err());
    assert!(VWAPBANDS::new_checked(VwapSession::Minutes(1441), 1.0, PriceType::Typical).is_err());
    let mut bad = market().bars()[..30].to_vec();
    bad[5].volume = f64::NAN;
    let out = VWAPBANDS::compute_bars(&bad, VwapSession::Week, 1.0, PriceType::Typical).unwrap().0;
    let clean = VWAPBANDS::compute_bars(&market().bars()[..30], VwapSession::Week, 1.0, PriceType::Typical).unwrap().0;
    assert!(out[5].is_nan() && out[4] == clean[4] && out[6].is_finite());
}

#[test]
fn vwapsd() {
    let bars = market().bars();
    let (v, u, l) = VWAPSD::compute_bars(&bars, VwapSession::Day, 2.0, PriceType::Typical).unwrap();
    bars_case("VWAPSD", VWAPSD::default(), &bars, &[&v, &u, &l], |x| vec![x.value(), x.upper(), x.lower()]);
    let r = [(0, 99.84849224214234), (1, 100.22520312823201), (2, 100.55576570878686), (100, 99.53514799232998), (799, 95.64269828124647)];
    for (name, s) in [("vwap", &v), ("upper", &u), ("lower", &l)] {
        reference(&format!("VWAPSD {name}"), s, &r, TOL);
    }

    let (v, u, _) = VWAPSD::compute_bars(&bars, VwapSession::Month, 2.5, PriceType::Close).unwrap();
    reference("VWAPSD 1M vwap", &v, &[(0, 99.97211632394202), (1, 100.05754604010114), (2, 100.301706556131), (16, 100.74086583481095), (17, 101.45679047647815), (18, 101.41654117555359), (100, 99.08612832346957), (799, 95.6230223619444)], TOL);
    reference("VWAPSD 1M upper", &u, &[(0, 99.97211632394202), (1, 100.45332932399447), (2, 101.17970694523436), (16, 101.73887966367712), (17, 101.45679047647815), (18, 101.63012205801293), (100, 100.38978486377276), (799, 96.37268302096872)], TOL);

    // 7-minute bars, 45-minute sessions counted from midnight UTC.
    let b7 = bars_step(420);
    let (v, u, l) = VWAPSD::compute_bars(&b7, VwapSession::Minutes(45), 2.5, PriceType::Close).unwrap();
    bars_case("VWAPSD 45m", VWAPSD::new_checked(VwapSession::Minutes(45), 2.5, PriceType::Close).unwrap(), &b7, &[&v, &u, &l], |x| vec![x.value(), x.upper(), x.lower()]);
    reference("VWAPSD 45m vwap", &v, &[(0, 99.97211632394202), (1, 100.05754604010114), (2, 100.301706556131), (6, 100.88443753507119), (7, 100.86780908874654), (8, 100.8318937373431), (100, 99.36326957381443), (799, 95.74009944335363)], TOL);
    reference("VWAPSD 45m upper", &u, &[(0, 99.97211632394202), (1, 100.45332932399447), (2, 101.17970694523436), (6, 101.31626864451349), (7, 101.29067496273407), (8, 101.24553090089294), (100, 99.69853467099256), (799, 96.09636957332103)], TOL);

    // 7-minute bars, daily sessions crossing UTC midnight (bars 16 and 221 start new days).
    let (v, u, _) = VWAPSD::compute_bars(&b7, VwapSession::Day, 2.5, PriceType::Close).unwrap();
    reference("VWAPSD 7m/1D vwap", &v, &[(0, 99.97211632394202), (1, 100.05754604010114), (15, 100.6646921720465), (16, 101.49576720712534), (17, 101.47627884180174), (221, 102.9447668843828), (222, 102.76919646118643), (223, 102.86599363304427), (400, 102.96737894790365), (799, 96.74350215028808)], TOL);
    reference("VWAPSD 7m/1D upper", &u, &[(0, 99.97211632394202), (1, 100.45332932399447), (15, 101.50187431216148), (16, 101.49576720712534), (17, 101.52499975515272), (221, 102.9447668843828), (222, 103.28018820385647), (223, 103.26536212109224), (400, 106.06861723189549), (799, 99.16142564973667)], TOL);

    assert!(VWAPSD::new_checked(VwapSession::Day, 0.05, PriceType::Typical).is_err());
    assert!(VWAPSD::new_checked(VwapSession::Day, 5.5, PriceType::Typical).is_err());
    assert!(VWAPSD::new_checked(VwapSession::Day, 5.0, PriceType::Typical).is_ok());
    assert!(VWAPSD::new_checked(VwapSession::Minutes(0), 2.0, PriceType::Typical).is_err());
}
