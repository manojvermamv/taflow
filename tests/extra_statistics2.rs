//! Statistics indicators ported from mihakralj/pinescript (group 2): streaming = batch,
//! reference values from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, N};
use taflow::statistics::extra::*;
use taflow::{Indicator, MovingAverage, ValueIndicator};

const NAN: f64 = f64::NAN;
const TOL: f64 = 1e-9;

/// Streaming equals `batch` bit for bit; non-finite inputs leave the value unchanged; after
/// `reset()` the indicator is empty and gives the same outputs again.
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

/// The same for a two-series indicator, through `update(a, b)`.
fn pair_case<T: Indicator + Clone>(name: &str, ind: T, a: &[f64], b: &[f64], batch: &[f64], update: impl Fn(&mut T, f64, f64) -> f64) {
    let first = run(ind.clone(), |x, i| vec![update(x, a[i], b[i])]);
    check(name, &first[0], batch, 0.0);
    let mut used = ind;
    let mut before = NAN;
    for i in 0..N {
        before = update(&mut used, a[i], b[i]);
    }
    assert_eq!(update(&mut used, f64::NAN, 1.0).to_bits(), before.to_bits(), "{name}: NaN input changed the value");
    assert_eq!(update(&mut used, 1.0, f64::INFINITY).to_bits(), before.to_bits(), "{name}: inf input changed the value");
    used.reset();
    assert!(!used.has_inputs() && !used.initialized(), "{name}: reset");
    let again = run(used, |x, i| vec![update(x, a[i], b[i])]);
    check(&format!("{name} after reset"), &again[0], &first[0], 0.0);
}

/// Batch over the first 60 values with input 5 set to NaN gives NaN at 5 and otherwise
/// equals batch over the same values with input 5 removed.
fn skips_bad(name: &str, data: &[f64], batch: impl Fn(&[f64]) -> Vec<f64>) {
    let mut with = data[..60].to_vec();
    with[5] = f64::NAN;
    let mut without = data[..60].to_vec();
    without.remove(5);
    let mut kept = batch(&with);
    assert!(kept[5].is_nan(), "{name}: bad input must give NaN");
    kept.remove(5);
    for (i, (a, b)) in kept.iter().zip(&batch(&without)).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{name} [{i}]: skipped input changed the state");
    }
}

/// Single-input checks: streaming = batch, skip of bad input.
fn single<T: ValueIndicator + Clone>(name: &str, ind: T, data: &[f64], batch: impl Fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
    let out = batch(data);
    value_case(name, ind, data, &out);
    skips_bad(name, data, batch);
    out
}

#[test]
fn meandev() {
    let m = market();
    let out = single("MEANDEV", MEANDEV::default(), &m.close, |d| MEANDEV::compute_slice(d, 14).unwrap());
    reference("MEANDEV", &out, &[(0, 0.0), (1, 0.18940330783181736), (2, 0.2575019119897159), (3, 0.25245764346806254), (5, 0.3161818799630301), (11, 0.25171928412055894), (13, 0.23740863239955498), (19, 0.35350779298900037), (20, 0.34781112742287845), (30, 0.32088497597669124), (100, 0.3119120448788765), (400, 0.22174442767140132), (799, 0.18525252186443453)], TOL);
    let other = single("MEANDEV 5", MEANDEV::new_checked(5).unwrap(), &m.high, |d| MEANDEV::compute_slice(d, 5).unwrap());
    reference("MEANDEV 5", &other, &[(0, 0.0), (1, 0.21593982586070126), (2, 0.2385609070540132), (3, 0.24660131619416603), (5, 0.38436531418102504), (11, 0.2059931056902485), (13, 0.21972817780889783), (19, 0.09147886619644793), (20, 0.09286036203828019), (30, 0.10242422788072361), (100, 0.2649855248712413), (400, 0.1777368227677613), (799, 0.13946058751989482)], TOL);
    assert!(MEANDEV::new_checked(0).is_err());
}

#[test]
fn percentile() {
    let m = market();
    let out = single("PERCENTILE", PERCENTILE::default(), &m.close, |d| PERCENTILE::compute_slice(d, 14, 25.0).unwrap());
    // The same reference also holds for the quantile indicator at level 0.25.
    reference("PERCENTILE", &out, &[(0, 99.97211632394202), (1, 100.06681797785792), (2, 100.16151963177384), (3, 100.25622128568975), (5, 100.41118493062154), (11, 100.33869049570599), (13, 100.40306937486766), (19, 100.64634152961906), (20, 100.64634152961906), (30, 100.34851225238378), (100, 98.59906682651962), (400, 103.6090021053026), (799, 95.67123305191946)], TOL);
    let other = single("PERCENTILE 30/70", PERCENTILE::new_checked(30, 70.0).unwrap(), &m.high, |d| PERCENTILE::compute_slice(d, 30, 70.0).unwrap());
    reference("PERCENTILE 30/70", &other, &[(0, 100.12983694160381), (1, 100.43215269780879), (2, 100.64562250464532), (3, 100.78498097727096), (5, 101.16860357568979), (11, 101.22598963816783), (13, 101.14719918180232), (19, 101.48593070437828), (20, 101.61473299356246), (30, 101.37310697979233), (100, 100.02673634717348), (400, 104.35543732842946), (799, 96.2677571980978)], TOL);
    // The quantile indicator at level 0.9 over 9 values.
    let q = PERCENTILE::compute_slice(&m.close, 9, 90.0).unwrap();
    reference("QUANTILE 9/0.9", &q, &[(0, 99.97211632394202), (1, 100.31304227803929), (2, 100.66290373492168), (3, 100.69622052472626), (5, 101.0356012566222), (11, 100.99805713786736), (13, 100.94732894052667), (19, 101.46458582260759), (20, 101.46458582260759), (30, 100.68110543540259), (100, 99.30225614495504), (400, 104.04567581268113), (799, 96.09229930895978)], TOL);
    let lo = PERCENTILE::compute_slice(&[3.0, 1.0, 2.0], 3, 0.0).unwrap();
    let hi = PERCENTILE::compute_slice(&[3.0, 1.0, 2.0], 3, 100.0).unwrap();
    assert_eq!((lo[2], hi[2]), (1.0, 3.0));
    assert!(PERCENTILE::new_checked(0, 25.0).is_err());
    assert!(PERCENTILE::new_checked(14, -0.1).is_err());
    assert!(PERCENTILE::new_checked(14, 100.1).is_err());
    assert!(PERCENTILE::new_checked(14, NAN).is_err());
}

#[test]
fn polyfit() {
    let m = market();
    let out = single("POLYFIT", POLYFIT::default(), &m.close, |d| POLYFIT::compute_slice(d, 20, 2).unwrap());
    reference("POLYFIT", &out, &[(0, NAN), (1, NAN), (2, NAN), (3, 100.61947457380464), (5, 101.06840193098317), (11, 100.21462418131146), (13, 100.49882175160057), (19, 101.45341674726183), (20, 101.4056173416206), (30, 100.15250596239548), (100, 99.46634920001877), (400, 104.11591184734137), (799, 95.66457156637453)], TOL);
    let other = single("POLYFIT 30/3", POLYFIT::new_checked(30, 3).unwrap(), &m.close, |d| POLYFIT::compute_slice(d, 30, 3).unwrap());
    reference("POLYFIT 30/3", &other, &[(0, NAN), (1, NAN), (2, NAN), (3, NAN), (5, 101.12038167930832), (11, 100.42762553420155), (13, 100.90053406296356), (19, 101.67839459146349), (20, 101.41267485834244), (30, 100.20321316532912), (100, 99.51835896087114), (400, 104.0188446223095), (799, 95.48169317442452)], TOL);
    // Degree 1 is the end point of a straight-line fit: exact on a line.
    let line: Vec<f64> = (0..10).map(|i| 2.0 + 0.5 * i as f64).collect();
    let fit = POLYFIT::compute_slice(&line, 5, 1).unwrap();
    assert!((fit[9] - line[9]).abs() < 1e-12);
    assert!(POLYFIT::new_checked(1, 1).is_err());
    assert!(POLYFIT::new_checked(1001, 2).is_err());
    assert!(POLYFIT::new_checked(20, 0).is_err());
    assert!(POLYFIT::new_checked(20, 7).is_err());
    assert!(POLYFIT::new_checked(3, 2).is_err()); // needs degree + 2 <= period
    assert!(POLYFIT::new_checked(4, 2).is_ok());
}

#[test]
fn skew() {
    let m = market();
    let out = single("SKEW", SKEW::default(), &m.close, |d| SKEW::compute_slice(d, 20).unwrap());
    reference("SKEW", &out, &[(0, 0.0), (1, 1.4142135623730945), (2, 1.401510119078345), (3, 1.388568138693083), (5, 1.2695716781942403), (11, 0.8308907303856472), (13, 0.8775411807421201), (19, 1.286898173403839), (20, 1.2842265305945744), (30, 0.47772837173072047), (100, -1.2491811586851067), (400, 1.4811830029185808), (799, 0.5996684581888142)], TOL);
    let other = single("SKEW 10", SKEW::new_checked(10).unwrap(), &m.high, |d| SKEW::compute_slice(d, 10).unwrap());
    reference("SKEW 10", &other, &[(0, 0.0), (1, std::f64::consts::SQRT_2), (2, 1.2575550519268888), (3, 1.1911406967876328), (5, 1.4015564467079284), (11, 1.0319698168770215), (13, 1.1262590256465608), (19, 0.8609674078618987), (20, 0.9754252793149966), (30, -1.369470315787934), (100, -0.4829798696841857), (400, -0.6763139642362629), (799, 0.9745759955445384)], TOL);
    assert_eq!(SKEW::compute_slice(&[5.0; 6], 3).unwrap(), vec![0.0; 6]);
    assert!(SKEW::new_checked(2).is_err());
}

#[test]
fn spearman() {
    let m = market();
    let out = SPEARMAN::compute_pair(&m.close, &m.open, 20).unwrap();
    pair_case("SPEARMAN", SPEARMAN::default(), &m.close, &m.open, &out, |x, a, b| x.update(a, b));
    reference("SPEARMAN", &out, &[(0, NAN), (1, NAN), (2, NAN), (3, NAN), (5, NAN), (11, NAN), (13, NAN), (19, 0.8165413533834587), (20, 0.7714285714285715), (30, 0.6646616541353384), (100, 0.7879699248120301), (400, 0.518796992481203), (799, 0.6781954887218045)], TOL);
    let other = SPEARMAN::compute_pair(&m.high, &m.low, 10).unwrap();
    pair_case("SPEARMAN 10", SPEARMAN::new_checked(10).unwrap(), &m.high, &m.low, &other, |x, a, b| x.update(a, b));
    reference("SPEARMAN 10", &other, &[(0, NAN), (1, NAN), (2, NAN), (3, NAN), (5, NAN), (11, 0.5272727272727272), (13, 0.3575757575757576), (19, 0.8545454545454545), (20, 0.696969696969697), (30, 0.696969696969697), (100, 0.7818181818181819), (400, 0.5636363636363636), (799, 0.5393939393939394)], TOL);
    // Ties share the mean rank; a monotonic transform does not change rho; a flat series gives 0.
    let a = [1.0, 2.0, 2.0, 3.0];
    let b = [10.0, 20.0, 20.0, 30.0];
    assert_eq!(SPEARMAN::compute_pair(&a, &b, 4).unwrap()[3], 1.0);
    assert_eq!(SPEARMAN::compute_pair(&a, &[1.0; 4], 4).unwrap()[3], 0.0);
    assert!(SPEARMAN::new_checked(1).is_err());
    assert!(SPEARMAN::new_checked(61).is_err());
    assert!(SPEARMAN::compute_pair(&m.close, &m.open[1..], 20).is_err());
}

#[test]
fn stderr() {
    let m = market();
    let out = single("STDERR", STDERR::default(), &m.close, |d| STDERR::compute_slice(d, 14).unwrap());
    reference("STDERR", &out, &[(0, NAN), (1, NAN), (2, 0.004559879670568784), (3, 0.20585796255945304), (5, 0.14963838510972644), (11, 0.33619149748384863), (13, 0.31378426102688495), (19, 0.27473895450943764), (20, 0.28704552259375987), (30, 0.26480530953331616), (100, 0.32522124637060257), (400, 0.2479497189563776), (799, 0.25275234546913716)], TOL);
    let other = single("STDERR 30", STDERR::new_checked(30).unwrap(), &m.close, |d| STDERR::compute_slice(d, 30).unwrap());
    reference("STDERR 30", &other, &[(0, NAN), (1, NAN), (2, 0.004559879670568784), (3, 0.20585796255945304), (5, 0.14963838510972644), (11, 0.33619149748384863), (13, 0.31378426102688495), (19, 0.3139075653457145), (20, 0.3177194698199225), (30, 0.3750948301210578), (100, 0.4375370664750043), (400, 0.3983418254264325), (799, 0.3817724063317106)], TOL);
    let line: Vec<f64> = (0..10).map(|i| 1.0 + 3.0 * i as f64).collect();
    assert!(STDERR::compute_slice(&line, 5).unwrap()[9].abs() < 1e-9);
    assert!(STDERR::new_checked(2).is_err());
    assert!(STDERR::new_checked(1001).is_err());
}

#[test]
fn sum() {
    let m = market();
    let out = single("SUM", SUM::default(), &m.close, |d| SUM::compute_slice(d, 14).unwrap());
    reference("SUM", &out, &[(0, 99.97211632394202), (1, 200.32303926354768), (2, 301.06393819729834), (3, 401.6559091009676), (5, 603.7271116142119), (11, 1207.1110130211387), (13, 1408.6497862095), (19, 1412.9451510058698), (20, 1413.0788855307035), (30, 1409.8247553543156), (100, 1382.9398171902108), (400, 1453.0131240552516), (799, 1341.1681614503084)], TOL);
    let other = single("SUM 5", SUM::new_checked(5).unwrap(), &m.volume, |d| SUM::compute_slice(d, 5).unwrap());
    reference("SUM 5", &other, &[(0, 3441.0), (1, 4443.0), (2, 6913.0), (3, 9383.0), (5, 12874.0), (11, 16782.0), (13, 17580.0), (19, 14793.0), (20, 18062.0), (30, 16318.0), (100, 18684.0), (400, 17708.0), (799, 17270.0)], TOL);
    // Past the 10,000-update rebuild the total still equals the plain window sum.
    let long: Vec<f64> = (0..25_000).map(|i| ((i * 7919) % 1000) as f64 * 0.1 + 0.01).collect();
    let s = SUM::compute_slice(&long, 50).unwrap();
    for i in [9_999, 10_000, 10_001, 24_999] {
        let exact: f64 = long[i - 49..=i].iter().sum();
        assert!((s[i] - exact).abs() < 1e-9, "SUM [{i}]: {} vs {exact}", s[i]);
    }
    assert!(SUM::new_checked(0).is_err());
}

#[test]
fn theil() {
    let m = market();
    let out = single("THEIL", THEIL::default(), &m.close, |d| THEIL::compute_slice(d, 14).unwrap());
    // The values are near 1e-6, so a tighter absolute tolerance is used.
    reference("THEIL", &out, &[(0, 0.0), (1, 0.0000017879014318005707), (2, 0.000004890738598993614), (3, 0.000004189364571222532), (5, 0.000007089113035829014), (11, 0.000004692287351969338), (13, 0.000004348444337216451), (19, 0.000007940973958834444), (20, 0.00000789833568893354), (30, 0.000007502714160404429), (100, 0.0000078166456708507), (400, 0.0000029728196357106597), (799, 0.000002993509517246902)], 1e-15);
    let other = single("THEIL 30", THEIL::new_checked(30).unwrap(), &m.volume, |d| THEIL::compute_slice(d, 30).unwrap());
    reference("THEIL 30", &other, &[(0, 0.0), (1, 0.15933693280234648), (2, 0.10368368343362518), (3, 0.07685204470813385), (5, 0.07391701022978252), (11, 0.05788432339362052), (13, 0.0496413817248356), (19, 0.08066880955270934), (20, 0.07893134353353368), (30, 0.09812968341938995), (100, 0.061723545423640246), (400, 0.059968001052370434), (799, 0.08464677457896642)], TOL);
    // Non-positive values take a slot but are left out; a window of them has no value.
    let t = THEIL::compute_slice(&[2.0, -1.0, 2.0, 0.0, 0.0], 2).unwrap();
    assert_eq!(t[..4], [0.0, 0.0, 0.0, 0.0]);
    assert!(t[4].is_nan());
    assert!(THEIL::new_checked(0).is_err());
}

#[test]
fn trim() {
    let m = market();
    let out = single("TRIM", TRIM::default(), &m.close, |d| TRIM::compute_slice(d, 20, 10).unwrap());
    reference("TRIM", &out, &[(0, 0.0), (1, 0.0), (2, 6.248257270246376), (3, 12.52018995397173), (5, 25.103494318810476), (11, 62.81498815674341), (13, 75.411161481016), (19, 100.84243186366047), (20, 100.88303505633067), (30, 100.76523622570355), (100, 98.97699213324675), (400, 103.94397864606202), (799, 95.63946712587065)], TOL);
    let other = single("TRIM 15/25", TRIM::new_checked(15, 25).unwrap(), &m.close, |d| TRIM::compute_slice(d, 15, 25).unwrap());
    reference("TRIM 15/25", &other, &[(0, 0.0), (1, 0.0), (2, 0.0), (3, 11.108012924882447), (5, 33.43500112969077), (11, 100.46910008733309), (13, 100.60313012218413), (19, 100.95015725297911), (20, 100.93387608174022), (30, 100.66416336992938), (100, 98.8175002719848), (400, 103.8386680755496), (799, 95.78383684130915)], TOL);
    // Trim 0 is the simple moving average once the window is full.
    let sma = TRIM::compute_slice(&[1.0, 2.0, 3.0, 4.0, 10.0], 3, 0).unwrap();
    assert!((sma[4] - 17.0 / 3.0).abs() < 1e-12);
    let mut t = TRIM::default();
    t.update_raw(1.0);
    assert_eq!((t.period(), MovingAverage::count(&t)), (20, 1));
    assert!(TRIM::new_checked(2, 10).is_err());
    assert!(TRIM::new_checked(20, 50).is_err());
}

#[test]
fn wins() {
    let m = market();
    let out = single("WINS", WINS::default(), &m.close, |d| WINS::compute_slice(d, 20, 10).unwrap());
    reference("WINS", &out, &[(0, NAN), (1, NAN), (2, NAN), (3, NAN), (5, NAN), (11, NAN), (13, NAN), (19, 100.84506202679964), (20, 100.8824375584957), (30, 100.78643748753086), (100, 98.96014894157187), (400, 103.94300919110538), (799, 95.642059948427)], TOL);
    let other = single("WINS 15/20", WINS::new_checked(15, 20).unwrap(), &m.close, |d| WINS::compute_slice(d, 15, 20).unwrap());
    reference("WINS 15/20", &other, &[(0, NAN), (1, NAN), (2, NAN), (3, NAN), (5, NAN), (11, NAN), (13, NAN), (19, 100.9591703678862), (20, 100.94940166514289), (30, 100.71246212725345), (100, 98.83329543607296), (400, 103.8278485718476), (799, 95.78142347890238)], TOL);
    // One value pulled in at each tail of 5: [1, 2, 3, 4, 100] -> [2, 2, 3, 4, 4].
    let w = WINS::compute_slice(&[100.0, 1.0, 3.0, 2.0, 4.0], 5, 20).unwrap();
    assert!(w[3].is_nan() && (w[4] - 3.0).abs() < 1e-12);
    assert!(WINS::new_checked(2, 10).is_err());
    assert!(WINS::new_checked(20, 50).is_err());
}

#[test]
fn ztest() {
    let m = market();
    let out = single("ZTEST", ZTEST::default(), &m.close, |d| ZTEST::compute_slice(d, 30, 0.0).unwrap());
    reference("ZTEST", &out, &[(0, NAN), (1, 528.8266650668477), (2, 452.17784286218057), (3, 598.5082035104361), (5, 594.0070050815182), (11, 1082.8249508863191), (13, 1222.896649644523), (19, 1048.8420659042374), (20, 1100.6478146748377), (30, 1477.991901950687), (100, 853.2282858537753), (400, 1292.5598371562346), (799, 1373.532506120269)], TOL);
    let other = single("ZTEST 10/100", ZTEST::new_checked(10, 100.0).unwrap(), &m.close, |d| ZTEST::compute_slice(d, 10, 100.0).unwrap());
    reference("ZTEST 10/100", &other, &[(0, NAN), (1, 0.8527814726434136), (2, 1.5979638141775423), (3, 2.4674731747755176), (5, 3.6671044996524027), (11, 8.168705826354971), (13, 8.157382288381866), (19, 7.821458068379961), (20, 10.42016760237012), (30, 9.858600164895805), (100, -7.845069195421593), (400, 41.724746231251395), (799, -57.54258627318851)], TOL);
    // A flat window has no standard error.
    assert!(ZTEST::compute_slice(&[1.0; 5], 5, 0.0).unwrap().iter().all(|v| v.is_nan()));
    assert!(ZTEST::new_checked(1, 0.0).is_err());
    assert!(ZTEST::new_checked(5001, 0.0).is_err());
    assert!(ZTEST::new_checked(30, NAN).is_err());
    assert!(ZTEST::new_checked(30, f64::INFINITY).is_err());
}
