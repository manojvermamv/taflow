//! Oscillators ported from mihakralj/pinescript (group 1): streaming = batch, reference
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
fn bbi() {
    let c = &market().close;
    let bbi = BBI::compute_slice(c, 3, 6, 12, 24).unwrap();
    value_case("BBI", BBI::default(), c, &[&bbi], |x| vec![x.value()]);
    reference("BBI", &bbi, &[(0, 99.97211632394202), (1, 100.16151963177384), (2, 100.35464606576613), (4, 100.58649865418177), (13, 100.6430767191707), (14, 100.7555255724923), (19, 101.12171473044324), (20, 101.07111986465043), (100, 99.0742070737962), (400, 103.91222572662441), (799, 95.69984899634969)], TOL);
    let bbi = BBI::compute_slice(c, 2, 5, 10, 30).unwrap();
    reference("BBI other", &bbi, &[(0, 99.97211632394202), (2, 100.40246228349415), (13, 100.65510173563482), (14, 100.81358222156919), (20, 101.10914944912449), (100, 99.15671985821868), (400, 103.89968985291094), (799, 95.7266523031328)], TOL);
    skips_nan_input(|d| BBI::compute_slice(d, 3, 6, 12, 24).unwrap());
    assert!(BBI::new_checked(0, 6, 12, 24).is_err());
    assert!(BBI::new_checked(3, 6, 12, 5001).is_err());
}

#[test]
fn bbs() {
    let bars = market().bars();
    let (bu, bm, bl, ku, km, kl, sq) = BBS::compute_bars(&bars, 20, 2.0, 20, 1.5, PriceType::Close).unwrap();
    bars_case("BBS", BBS::default(), &bars, &[&bu, &bm, &bl, &ku, &km, &kl, &sq], |x| {
        vec![x.bb_upper(), x.bb_middle(), x.bb_lower(), x.kc_upper(), x.kc_middle(), x.kc_lower(), x.squeeze()]
    });
    reference("BBS bbUpper", &bu, &[(0, 99.97211632394202), (1, 100.5403262474316), (2, 100.982376520735), (14, 101.33518346288358), (20, 101.62231095782619), (100, 99.83892041160473), (400, 104.56169929810964), (799, 96.2551206302298)], TOL);
    reference("BBS bbMiddle", &bm, &[(0, 99.97211632394202), (1, 100.16151963177384), (19, 100.83361313100406), (20, 100.88258952714348), (100, 98.95962808820019), (799, 95.64787055785435)], TOL);
    reference("BBS bbLower", &bl, &[(0, 99.97211632394202), (1, 99.78271301611609), (14, 99.99361794782587), (100, 98.08033576479565), (799, 95.0406204854789)], TOL);
    reference("BBS kcUpper", &ku, &[(0, 250.16687173634773), (1, 172.13304151164513), (2, 146.23825479095447), (20, 104.23741465336651), (100, 100.32148926859738), (400, 104.97670080972564), (799, 96.84030442110506)], TOL);
    reference("BBS kcMiddle", &km, &[(0, 99.97211632394202), (13, 100.61784187210716), (100, 98.95962808820019), (799, 95.64787055785435)], TOL);
    reference("BBS kcLower", &kl, &[(0, -50.22263908846368), (1, 28.189997751902553), (4, 75.14447214431237), (20, 97.52776440092045), (100, 97.597766907803), (799, 94.45543669460363)], TOL);
    reference("BBS squeeze", &sq, &[(0, 1.0), (1, 1.0), (20, 1.0), (100, 1.0), (799, 1.0)], TOL);
    let (bu, _, _, ku, km, kl, _) = BBS::compute_bars(&bars, 14, 1.5, 10, 2.0, PriceType::Median).unwrap();
    reference("BBS other bbUpper", &bu, &[(0, 99.78668020124249), (1, 100.25625897786894), (13, 101.0793538675212), (14, 101.05264714537023), (100, 99.32902737807409), (799, 96.1272293912828)], TOL);
    reference("BBS other kcUpper", &ku, &[(0, 300.04635408445006), (1, 190.9699863750533), (13, 105.07911618821355), (100, 100.58365138347101), (799, 97.40638282195205)], TOL);
    reference("BBS other kcMiddle", &km, &[(13, 100.72697943638718), (14, 100.74332381079428), (799, 95.845886853343)], TOL);
    reference("BBS other kcLower", &kl, &[(0, -100.47299368196508), (2, 45.225799331867556), (400, 102.42787698645516), (799, 94.28539088473396)], TOL);
    skips_bad_bar(|b| &mut b.low, |b| BBS::compute_bars(b, 20, 2.0, 20, 1.5, PriceType::Close).unwrap().3);
    assert!(BBS::new_checked(0, 2.0, 20, 1.5, PriceType::Close).is_err());
    assert!(BBS::new_checked(20, 0.05, 20, 1.5, PriceType::Close).is_err());
    assert!(BBS::new_checked(20, 2.0, 20, NAN, PriceType::Close).is_err());
}

#[test]
fn brar() {
    let bars = market().bars();
    let (br, ar) = BRAR::compute_bars(&bars, 26).unwrap();
    bars_case("BRAR", BRAR::default(), &bars, &[&br, &ar], |x| vec![x.br(), x.ar()]);
    // The test market opens each bar at the previous close, so BR and AR coincide on it.
    reference("BRAR br", &br, &[(0, 23.33197043839495), (1, 93.96755327004311), (2, 118.54836834085447), (14, 123.10402502740361), (20, 125.9974598140885), (100, 92.50803022181857), (400, 120.51630274475697), (799, 99.64451266208816)], TOL);
    reference("BRAR ar", &ar, &[(0, 23.33197043839495), (13, 121.77246819796845), (100, 92.50803022181857), (799, 99.64451266208816)], TOL);
    let (br, ar) = BRAR::compute_bars(&bars, 10).unwrap();
    reference("BRAR other br", &br, &[(0, 23.33197043839495), (13, 132.02265161138348), (19, 179.76100932455208), (20, 157.7805516394304), (400, 84.5900003163613), (799, 108.74022344118815)], TOL);
    reference("BRAR other ar", &ar, &[(14, 124.14711634602102), (100, 118.34072199306883), (799, 108.74022344118815)], TOL);
    // A different open: the bar body moves AR only.
    let mut shifted = bars.clone();
    shifted.iter_mut().for_each(|b| b.open = (b.high + b.low) / 2.0);
    let (br2, ar2) = BRAR::compute_bars(&shifted, 26).unwrap();
    assert!(br2[100] != ar2[100]);
    skips_bad_bar(|b| &mut b.open, |b| BRAR::compute_bars(b, 26).unwrap().0);
    assert!(BRAR::new_checked(0).is_err());
    assert!(BRAR::new_checked(5001).is_err());
}

#[test]
fn cfo() {
    let c = &market().close;
    let cfo = CFO::compute_slice(c, 14).unwrap();
    value_case("CFO", CFO::default(), c, &[&cfo], |x| vec![x.value()]);
    reference("CFO", &cfo, &[(0, NAN), (1, NAN), (2, NAN), (4, NAN), (12, NAN), (13, 0.1931168489723471), (14, 0.5074634439777004), (19, -0.017569587917717233), (20, -0.46263380293399914), (100, 0.33833856843889487), (400, 0.13122483175660282), (799, -0.018456208455098783)], TOL);
    let cfo = CFO::compute_slice(c, 5).unwrap();
    reference("CFO other", &cfo, &[(0, NAN), (3, NAN), (4, -0.0013209401696483573), (13, 0.053531795698718555), (19, 9.141326153283268e-05), (100, 0.07202544198915684), (799, 0.04433940539811133)], TOL);
    // A zero price has no percentage.
    let mut z = c[..20].to_vec();
    z[15] = 0.0;
    let out = CFO::compute_slice(&z, 5).unwrap();
    assert!(out[15].is_nan() && out[16].is_finite());
    skips_nan_input(|d| CFO::compute_slice(d, 5).unwrap());
    assert!(CFO::new_checked(1).is_err());
    assert!(CFO::new_checked(5001).is_err());
}

#[test]
fn cti() {
    let c = &market().close;
    let cti = CTI::compute_slice(c, 20).unwrap();
    value_case("CTI", CTI::default(), c, &[&cti], |x| vec![x.value()]);
    reference("CTI", &cti, &[(0, NAN), (1, 1.0), (2, 0.9999648215556638), (4, 0.9250966407055976), (13, 0.20257681738642916), (14, 0.38094916135259005), (19, 0.7035535783874894), (20, 0.611351448604355), (100, -0.2457422234883706), (400, -0.40710337703530713), (799, 0.5690531585761944)], TOL);
    let cti = CTI::compute_slice(c, 7).unwrap();
    reference("CTI other", &cti, &[(0, NAN), (1, 1.0), (13, 0.2218508302708554), (14, 0.7383221137159469), (20, -0.2943370780397935), (100, 0.7746554813882081), (799, -0.5772783669136263)], TOL);
    assert_eq!(CTI::compute_slice(&[5.0; 10], 4).unwrap()[9], 0.0);
    skips_nan_input(|d| CTI::compute_slice(d, 7).unwrap());
    assert!(CTI::new_checked(1).is_err());
}

#[test]
fn deco() {
    let c = &market().close;
    let deco = DECO::compute_slice(c, 30, 60).unwrap();
    value_case("DECO", DECO::default(), c, &[&deco], |x| vec![x.value()]);
    reference("DECO", &deco, &[(0, 0.0), (1, 0.0), (2, 0.0007057204550318785), (4, -0.08673908614866532), (13, -1.081817088043555), (14, -1.0871095671685191), (20, -1.14204965495673), (100, 0.14867174491711688), (400, 0.0012771545146781915), (799, 0.11906557449316327)], TOL);
    let deco = DECO::compute_slice(c, 10, 40).unwrap();
    reference("DECO other", &deco, &[(0, 0.0), (2, 0.0025910444607989856), (4, -0.2743167317549303), (14, -0.9289081922056446), (100, 0.6082419543990487), (400, 0.13969156827711568), (799, -0.05874824067269985)], TOL);
    skips_nan_input(|d| DECO::compute_slice(d, 10, 40).unwrap());
    assert!(DECO::new_checked(0, 60).is_err());
    assert!(DECO::new_checked(30, 1).is_err());
    assert!(DECO::new_checked(60, 60).is_err());
    assert!(DECO::new_checked(61, 60).is_err());
}

#[test]
fn dem() {
    let bars = market().bars();
    let dem = DEM::compute_bars(&bars, 14).unwrap();
    bars_case("DEM", DEM::default(), &bars, &[&dem], |x| vec![x.value()]);
    reference("DEM", &dem, &[(0, 0.5), (1, 1.0), (2, 1.0), (4, 0.9188465392629172), (13, 0.6799294509285962), (14, 0.701563604172151), (20, 0.579877336123598), (100, 0.5637344356469965), (400, 0.7035631432961476), (799, 0.5448688354832367)], TOL);
    let dem = DEM::compute_bars(&bars, 6).unwrap();
    reference("DEM other", &dem, &[(0, 0.5), (4, 0.9188465392629172), (13, 0.5031088267891176), (19, 0.7079894575340092), (100, 0.7966147871520952), (799, 0.32264499758345144)], TOL);
    skips_bad_bar(|b| &mut b.high, |b| DEM::compute_bars(b, 6).unwrap());
    assert!(DEM::new_checked(0).is_err());
    assert!(DEM::new_checked(5001).is_err());
}

#[test]
fn dosc() {
    let c = &market().close;
    let dosc = DOSC::compute_slice(c, 14, 5, 3, 9).unwrap();
    value_case("DOSC", DOSC::default(), c, &[&dosc], |x| vec![x.value()]);
    reference("DOSC", &dosc, &[(0, 0.0), (1, 0.0), (2, 0.0), (4, -12.222222222222229), (13, 17.947385561046104), (14, 26.148589795327027), (19, 11.646296700250033), (20, 5.136248165429038), (100, 8.366229180303371), (400, 2.096987750737121), (799, -1.9622071043790896)], TOL);
    let dosc = DOSC::compute_slice(c, 7, 3, 2, 5).unwrap();
    reference("DOSC other", &dosc, &[(0, 0.0), (4, -15.555555555555543), (13, 10.175851547208032), (20, -1.4978160766894106), (100, 5.916957764575301), (799, -0.7054461805003811)], TOL);
    skips_nan_input(|d| DOSC::compute_slice(d, 7, 3, 2, 5).unwrap());
    assert!(DOSC::new_checked(0, 5, 3, 9).is_err());
    assert!(DOSC::new_checked(14, 5, 3, 0).is_err());
}

#[test]
fn dymoi() {
    let c = &market().close;
    let dymoi = DYMOI::compute_slice(c, 14, 5, 10, 3, 30).unwrap();
    value_case("DYMOI", DYMOI::default(), c, &[&dymoi], |x| vec![x.value()]);
    reference("DYMOI", &dymoi, &[(0, 50.0), (1, 100.0), (2, 100.0), (4, 88.06706156811292), (13, 70.58416926778683), (14, 76.95809523916155), (19, 70.84711824682095), (20, 62.34787212591894), (100, 50.28423768295805), (400, 56.82177988204884), (799, 51.10425203548604)], TOL);
    let dymoi = DYMOI::compute_slice(c, 10, 3, 8, 4, 20).unwrap();
    reference("DYMOI other", &dymoi, &[(0, 50.0), (4, 91.50178525664774), (13, 65.20960315059796), (20, 53.85493744703224), (100, 54.16652743332898), (400, 59.410185147315204), (799, 55.499876975613276)], TOL);
    skips_nan_input(|d| DYMOI::compute_slice(d, 10, 3, 8, 4, 20).unwrap());
    assert!(DYMOI::new_checked(1, 5, 10, 3, 30).is_err());
    assert!(DYMOI::new_checked(14, 5, 5, 3, 30).is_err());
    assert!(DYMOI::new_checked(14, 5, 10, 3, 2).is_err());
    assert!(DYMOI::new_checked(14, 5, 10, 1, 30).is_err());
}

#[test]
fn er() {
    let c = &market().close;
    let er = ER::compute_slice(c, 10).unwrap();
    value_case("ER", ER::default(), c, &[&er], |x| vec![x.value()]);
    reference("ER", &er, &[(0, 0.0), (1, 0.0), (2, 0.0), (4, 0.0), (9, 0.0), (13, 0.1607003834642626), (14, 0.17141074509767687), (19, 0.5495209056715666), (20, 0.2598972541198717), (100, 0.23891533878925625), (400, 0.01113604569413944), (799, 0.050428930942205526)], TOL);
    let er = ER::compute_slice(c, 5).unwrap();
    reference("ER other", &er, &[(0, 0.0), (4, 0.0), (13, 0.19783837068211826), (14, 1.0), (19, 0.0904261411150863), (400, 0.7206422743699216), (799, 0.2451164508008459)], TOL);
    skips_nan_input(|d| ER::compute_slice(d, 5).unwrap());
    assert!(ER::new_checked(0).is_err());
    assert!(ER::new_checked(501).is_err());
}

#[test]
fn fisher04() {
    let bars = market().bars();
    let (f, s) = FISHER04::compute_bars(&bars, 10).unwrap();
    bars_case("FISHER04", FISHER04::default(), &bars, &[&f, &s], |x| vec![x.fisher(), x.signal()]);
    reference("FISHER04 fisher", &f, &[(0, 0.0), (1, 0.0), (8, 0.0), (13, -0.09746706019131737), (14, 0.14973404910715038), (19, 1.2049420518544274), (20, 1.2999406015188837), (100, 0.9858357632788979), (400, 0.7144614086523443), (799, -0.7524639918198601)], TOL);
    reference("FISHER04 signal", &s, &[(0, 0.0), (13, -0.2702917589818602), (14, -0.09746706019131737), (100, 0.6721628739449897), (799, -0.4608736086534752)], TOL);
    let (f, s) = FISHER04::compute_bars(&bars, 5).unwrap();
    reference("FISHER04 other fisher", &f, &[(0, 0.0), (2, 0.0), (4, 0.2746530721670274), (13, -0.01649962495619961), (20, 0.6825639726791422), (100, 0.7697855679502525), (799, -0.885286898902053)], TOL);
    reference("FISHER04 other signal", &s, &[(4, 0.0), (19, 1.2242227616404526), (400, 0.6079277848004014), (799, -0.8701968394692645)], TOL);
    skips_bad_bar(|b| &mut b.low, |b| FISHER04::compute_bars(b, 5).unwrap().0);
    assert!(FISHER04::new_checked(0).is_err());
}

#[test]
fn fisher_ema() {
    let m = market();
    let hl2: Vec<f64> = m.bars().iter().map(|b| (b.high + b.low) / 2.0).collect();
    let (f, s) = FISHER_EMA::compute_slice(&hl2, 10).unwrap();
    value_case("FISHER_EMA", FISHER_EMA::default(), &hl2, &[&f, &s], |x| vec![x.value(), x.signal()]);
    reference("FISHER_EMA fisher", &f, &[(0, 0.0), (1, 0.0), (8, 0.0), (13, -0.01603990996155705), (14, 0.21680070693065479), (19, 1.0613051412519476), (20, 1.1942861102010123), (100, 0.8547597131292418), (400, 0.6456641381840228), (799, -0.6679167258917724)], TOL);
    reference("FISHER_EMA signal", &s, &[(0, 0.0), (13, -0.10495722851014617), (14, 0.001222890185318154), (100, 0.3929132477066696), (799, -0.22816098740128504)], TOL);
    let (f, s) = FISHER_EMA::compute_slice(&m.close, 6).unwrap();
    reference("FISHER_EMA other fisher", &f, &[(0, 0.0), (4, 0.0), (13, 0.287063186895586), (20, 0.03844977252584641), (100, 0.9599932242245546), (799, -0.19696930982750877)], TOL);
    reference("FISHER_EMA other signal", &s, &[(13, -0.07272809029229994), (400, 0.5348044252692421), (799, -0.2406253376167839)], TOL);
    skips_nan_input(|d| FISHER_EMA::compute_slice(d, 6).unwrap().0);
    assert!(FISHER_EMA::new_checked(0).is_err());
    assert!(FISHER_EMA::new_checked(501).is_err());
}

#[test]
fn imi() {
    let bars = market().bars();
    let imi = IMI::compute_bars(&bars, 14).unwrap();
    bars_case("IMI", IMI::default(), &bars, &[&imi], |x| vec![x.value()]);
    reference("IMI", &imi, &[(0, 0.0), (1, 93.14375665572348), (2, 96.49995530717746), (4, 86.67232845753514), (13, 65.56374040703984), (14, 70.35937480310045), (20, 52.169471653068555), (100, 56.09981670600822), (400, 46.76170850739821), (799, 57.743799495100156)], TOL);
    let imi = IMI::compute_bars(&bars, 6).unwrap();
    reference("IMI other", &imi, &[(0, 0.0), (1, 93.14375665572348), (13, 57.73328051121577), (20, 37.72800122941017), (400, 92.04049180580081), (799, 33.96388242198245)], TOL);
    skips_bad_bar(|b| &mut b.close, |b| IMI::compute_bars(b, 6).unwrap());
    assert!(IMI::new_checked(0).is_err());
}

#[test]
fn inertia() {
    let c = &market().close;
    let out = INERTIA::compute_slice(c, 20).unwrap();
    value_case("INERTIA", INERTIA::default(), c, &[&out], |x| vec![x.value()]);
    reference("INERTIA", &out, &[(0, 0.0), (1, 0.0), (2, 0.0018615630802543137), (4, -0.0013337932837629296), (13, 0.19487347358484897), (14, 0.4448173618195028), (19, 0.08982675770329251), (20, -0.303471573914905), (100, 0.7376559558092168), (400, 0.37496932316362575), (799, -0.17382623487577575)], TOL);
    let out = INERTIA::compute_slice(c, 9).unwrap();
    reference("INERTIA other", &out, &[(0, 0.0), (2, 0.0018615630802543137), (13, 0.3788478039897143), (19, -0.14806905811397542), (100, 0.035777402090602095), (799, 0.1541707606256182)], TOL);
    skips_nan_input(|d| INERTIA::compute_slice(d, 9).unwrap());
    assert!(INERTIA::new_checked(0).is_err());
}

#[test]
fn kdj() {
    let bars = market().bars();
    let (k, d, j) = KDJ::compute_bars(&bars, 9, 3).unwrap();
    bars_case("KDJ", KDJ::default(), &bars, &[&k, &d, &j], |x| vec![x.k(), x.d(), x.j()]);
    reference("KDJ k", &k, &[(0, 77.01915784959937), (1, 79.49689860712476), (2, 88.11801470528069), (4, 81.37652768316384), (13, 44.26438141237686), (20, 60.54978006166512), (100, 71.4802749017053), (400, 65.80555800990987), (799, 35.94135738456434)], TOL);
    reference("KDJ d", &d, &[(0, 25.67305261653312), (1, 36.76818724898817), (14, 50.02769504105567), (100, 61.48936355813407), (799, 41.33265275295011)], TOL);
    reference("KDJ j", &j, &[(0, 179.71136831573187), (2, 166.90534598005334), (13, 44.090323795014115), (100, 91.46209758884777), (799, 25.158766647792802)], TOL);
    let (k, d, j) = KDJ::compute_bars(&bars, 14, 5).unwrap();
    reference("KDJ other k", &k, &[(0, 77.01915784959937), (4, 81.92242471872909), (20, 66.34111497184493), (799, 52.00020655618468)], TOL);
    reference("KDJ other d", &d, &[(0, 15.403831569919875), (13, 52.976927286793256), (400, 49.719165727733916), (799, 54.51218041198909)], TOL);
    reference("KDJ other j", &j, &[(0, 200.24981040895835), (19, 85.03263463401149), (100, 87.34085243843482), (799, 46.97625884457585)], TOL);
    skips_bad_bar(|b| &mut b.close, |b| KDJ::compute_bars(b, 9, 3).unwrap().0);
    assert!(KDJ::new_checked(0, 3).is_err());
    assert!(KDJ::new_checked(501, 3).is_err());
    assert!(KDJ::new_checked(9, 0).is_err());
    assert!(KDJ::new_checked(9, 51).is_err());
}

#[test]
fn kri() {
    let c = &market().close;
    let kri = KRI::compute_slice(c, 14).unwrap();
    value_case("KRI", KRI::default(), c, &[&kri], |x| vec![x.value()]);
    reference("KRI", &kri, &[(0, 0.0), (1, 0.18909787763616018), (2, 0.38488787826666904), (4, 0.4449011261883538), (13, 0.28998396422771683), (14, 0.5981052094952158), (20, 0.01727673706130088), (100, 0.7469748006450903), (400, 0.2969067926275915), (799, -0.04073885878313178)], TOL);
    let kri = KRI::compute_slice(c, 7).unwrap();
    reference("KRI other", &kri, &[(0, 0.0), (4, 0.4449011261883538), (13, 0.3213381857788242), (20, -0.3261911630928589), (100, 0.4614656330567673), (799, -0.013695604981526673)], TOL);
    skips_nan_input(|d| KRI::compute_slice(d, 7).unwrap());
    assert!(KRI::new_checked(0).is_err());
    assert!(KRI::new_checked(5001).is_err());
}

#[test]
fn lrsi() {
    let c = &market().close;
    let lrsi = LRSI::compute_slice(c, 0.5).unwrap();
    value_case("LRSI", LRSI::default(), c, &[&lrsi], |x| vec![x.value()]);
    reference("LRSI", &lrsi, &[(0, 0.7142857142857143), (1, 0.714981299076269), (2, 0.8003197088665269), (4, 1.0), (20, 0.804016952400972), (100, 1.0), (799, 0.10776375746079335)], TOL);
    let lrsi = LRSI::compute_slice(c, 0.7).unwrap();
    reference("LRSI other", &lrsi, &[(0, 0.680365296803653), (1, 0.737832602424949), (4, 0.7827511869244455), (13, 1.0), (100, 0.37840221780931643), (400, 0.4629155764084628), (799, 0.9070799521057609)], TOL);
    skips_nan_input(|d| LRSI::compute_slice(d, 0.7).unwrap());
    assert!(LRSI::new_checked(-0.1).is_err());
    assert!(LRSI::new_checked(1.1).is_err());
    assert!(LRSI::new_checked(NAN).is_err());
    assert!(LRSI::new_checked(0.0).is_ok() && LRSI::new_checked(1.0).is_ok());
}

#[test]
fn marketfi() {
    let bars = market().bars();
    let mfi = MARKETFI::compute_bars(&bars);
    bars_case("MARKETFI", MARKETFI::default(), &bars, &[&mfi], |x| vec![x.value()]);
    reference("MARKETFI", &mfi, &[(0, 0.00019945175260757341), (1, 0.0007971524366866929), (2, 0.0002496212755631643), (13, 0.000165174715372878), (20, 0.00024394682871783382), (100, 0.0003134536745138353), (400, 0.00019633599259448519), (799, 0.00017354075302009292)], TOL);
    let mut zero = bars[0];
    zero.volume = 0.0;
    assert_eq!(MARKETFI::compute_bars(&[zero])[0], 0.0);
    assert!(MARKETFI::new_checked().is_ok());
    skips_bad_bar(|b| &mut b.volume, MARKETFI::compute_bars);
}

#[test]
fn stc_comp() {
    let c = &market().close;
    let stc = STC_COMP::compute_slice(c, 12, 26, 50, StcSmoothing::Sigmoid).unwrap();
    value_case("STC_COMP", STC_COMP::default(), c, &[&stc], |x| vec![x.value()]);
    reference("STC_COMP", &stc, &[(0, 0.6692850924284856), (1, 0.6692850924284856), (13, 99.33071490757152), (20, 98.91775331237999), (100, 99.33071490757152), (400, 58.771005849331864), (799, 99.24654024652239)], TOL);
    let stc = STC_COMP::compute_slice(c, 10, 23, 40, StcSmoothing::Ema).unwrap();
    reference("STC_COMP ema", &stc, &[(0, 0.0), (4, 0.0), (13, 88.88894464229935), (14, 96.29631642946387), (19, 99.98475850699847), (100, 99.95427529539207), (400, 63.73095016124634), (799, 68.36409125007847)], TOL);
    let stc = STC_COMP::compute_slice(c, 12, 26, 50, StcSmoothing::None).unwrap();
    reference("STC_COMP none", &stc, &[(0, 0.0), (13, 100.0), (20, 95.1524958353458), (400, 53.545068851248), (799, 98.80686735094955)], TOL);
    let stc = STC_COMP::compute_slice(c, 12, 26, 50, StcSmoothing::Digital).unwrap();
    reference("STC_COMP digital", &stc, &[(0, 0.0), (13, 100.0), (400, 0.0), (799, 100.0)], TOL);
    for s in [StcSmoothing::None, StcSmoothing::Ema, StcSmoothing::Digital] {
        let out = STC_COMP::compute_slice(c, 10, 23, 40, s).unwrap();
        value_case("STC_COMP other", STC_COMP::new_checked(10, 23, 40, s).unwrap(), c, &[&out], |x| vec![x.value()]);
    }
    skips_nan_input(|d| STC_COMP::compute_slice(d, 10, 23, 40, StcSmoothing::Sigmoid).unwrap());
    assert!(STC_COMP::new_checked(1, 26, 50, StcSmoothing::Sigmoid).is_err());
    assert!(STC_COMP::new_checked(12, 1, 50, StcSmoothing::Sigmoid).is_err());
    assert!(STC_COMP::new_checked(12, 26, 0, StcSmoothing::Sigmoid).is_err());
}

#[test]
fn crsi_comp() {
    let c = &market().close;
    let crsi = CRSI_COMP::compute_slice(c, 3, 2, 100).unwrap();
    value_case("CRSI_COMP", CRSI_COMP::default(), c, &[&crsi], |x| vec![x.value()]);
    reference("CRSI_COMP", &crsi, &[(0, 50.0), (1, 100.0), (2, 100.0), (4, 66.10905360028548), (13, 83.94890280738068), (14, 95.77325442713595), (19, 65.93115950786616), (20, 22.66357231419356), (100, 78.14279723665345), (400, 69.52285792250296), (799, 51.08714778105971)], TOL);
    let crsi = CRSI_COMP::compute_slice(c, 4, 3, 50).unwrap();
    reference("CRSI_COMP other", &crsi, &[(0, 50.0), (4, 65.00073250896035), (13, 78.43618908206095), (20, 26.110321018501754), (100, 74.62766504065713), (400, 64.45979492079347), (799, 49.655688895061694)], TOL);
    skips_nan_input(|d| CRSI_COMP::compute_slice(d, 4, 3, 50).unwrap());
    assert!(CRSI_COMP::new_checked(0, 2, 100).is_err());
    assert!(CRSI_COMP::new_checked(501, 2, 100).is_err());
    assert!(CRSI_COMP::new_checked(3, 2, 1001).is_err());
}
