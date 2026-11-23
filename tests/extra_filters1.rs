//! Digital filters ported from mihakralj/pinescript (group 1): streaming = batch, reference
//! values from the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, N};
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
    used.reset();
    assert!(!used.has_inputs() && !used.initialized() && used.value().is_nan(), "{name}: reset");
    let again = stream(used, data);
    check(&format!("{name} after reset"), &again, &first, 0.0);
}

#[test]
fn butter() {
    let c = &market().close;
    let b = BUTTER::compute_slice(c, 20).unwrap();
    stream_batch_reset("BUTTER", BUTTER::new_checked(20).unwrap(), c, &b);
    reference(
        "BUTTER(20)",
        &b,
        &[(0, 99.97211632394202), (1, 100.35092293960565), (2, 100.59409546389908), (5, 100.91750066285175), (100, 98.76606921150793), (400, 103.77099242647228), (799, 95.83539588826427)],
        1e-9,
    );
    let b7 = BUTTER::compute_slice(c, 7).unwrap();
    reference("BUTTER(7)", &b7, &[(1, 100.35092293960565), (2, 100.46135973244324), (3, 100.56338605712044), (799, 95.61952401071787)], 1e-9);
    assert!(BUTTER::new_checked(1).is_err() && BUTTER::new_checked(0).is_err());
    let out = BUTTER::compute_slice(&[1.0, f64::NAN, 2.0], 5).unwrap();
    assert!(out[1].is_nan() && out[0].is_finite() && out[2].is_finite());
}

#[test]
fn cheby1() {
    let c = &market().close;
    let b = CHEBY1::compute_slice(c, 20, 1.0).unwrap();
    stream_batch_reset("CHEBY1", CHEBY1::default(), c, &b);
    reference(
        "CHEBY1(20, 1)",
        &b,
        &[(0, 99.97211632394202), (1, 100.35092293960565), (2, 100.58704167960055), (5, 100.89887592156006), (100, 99.067494400274), (400, 103.90707246183854), (799, 95.70419929459072)],
        1e-9,
    );
    let b2 = CHEBY1::compute_slice(c, 12, 0.5).unwrap();
    reference("CHEBY1(12, 0.5)", &b2, &[(1, 100.35092293960565), (2, 100.49829500789917), (3, 100.60853268576534), (799, 95.5916012020416)], 1e-9);
    assert!(CHEBY1::new_checked(1, 1.0).is_err());
    assert!(CHEBY1::new_checked(20, 0.0).is_err());
    assert!(CHEBY1::new_checked(20, f64::NAN).is_err());
}

#[test]
fn cheby2() {
    let c = &market().close;
    let b = CHEBY2::compute_slice(c, 10, 5.0).unwrap();
    stream_batch_reset("CHEBY2", CHEBY2::default(), c, &b);
    reference(
        "CHEBY2(10, 5)",
        &b,
        &[(0, 99.97211632394202), (1, 100.35092293960565), (2, 100.51155440816001), (5, 100.9421748033403), (100, 99.25269167236232), (400, 104.07640746514448), (799, 95.60518390688739)],
        1e-9,
    );
    let b2 = CHEBY2::compute_slice(c, 25, 20.0).unwrap();
    reference("CHEBY2(25, 20)", &b2, &[(1, 100.35092293960565), (2, 100.46842819755834), (3, 99.93623350945992), (799, 95.5534979933286)], 1e-9);
    assert!(CHEBY2::new_checked(1, 5.0).is_err());
    assert!(CHEBY2::new_checked(10, 0.05).is_err());
    assert!(CHEBY2::new_checked(10, f64::INFINITY).is_err());
    assert!(CHEBY2::new_checked(10, 5000.0).is_err(), "non-finite coefficients");
}

#[test]
fn elliptic() {
    let c = &market().close;
    let b = ELLIPTIC::compute_slice(c, 20).unwrap();
    stream_batch_reset("ELLIPTIC", ELLIPTIC::new_checked(20).unwrap(), c, &b);
    reference(
        "ELLIPTIC(20)",
        &b,
        &[(0, 99.97211632394202), (1, 100.35092293960565), (2, 100.66493551741894), (5, 101.16174048649094), (100, 98.75089726240978), (400, 103.58860226578287), (799, 96.04588209663423)],
        1e-9,
    );
    let b8 = ELLIPTIC::compute_slice(c, 8).unwrap();
    reference("ELLIPTIC(8)", &b8, &[(1, 100.35092293960565), (2, 100.5937510708903), (3, 100.67810139029464), (799, 95.54772485137684)], 1e-9);
    assert!(ELLIPTIC::new_checked(1).is_err());
}

#[test]
fn bessel() {
    let c = &market().close;
    let b = BESSEL::compute_slice(c, 20).unwrap();
    stream_batch_reset("BESSEL", BESSEL::new_checked(20).unwrap(), c, &b);
    reference(
        "BESSEL(20)",
        &b,
        &[(0, 99.97211632394202), (1, 100.35092293960565), (2, 100.66053126118024), (5, 101.17694331929714), (100, 98.88941993173093), (400, 103.76597653653982), (799, 95.85964943975927)],
        1e-9,
    );
    let b7 = BESSEL::compute_slice(c, 7).unwrap();
    reference("BESSEL(7)", &b7, &[(0, 99.97211632394202), (2, 100.70024279080174), (3, 100.78848509455685), (799, 95.69960235928424)], 1e-9);
    assert!(BESSEL::new_checked(1).is_err());
}

#[test]
fn butter3() {
    let c = &market().close;
    let b = BUTTER3::compute_slice(c, 20).unwrap();
    stream_batch_reset("BUTTER3", BUTTER3::new_checked(20).unwrap(), c, &b);
    reference(
        "BUTTER3(20)",
        &b,
        &[(0, 99.97211632394202), (3, 100.59197090366924), (4, 100.17716729488693), (5, 99.69060694490582), (100, 98.57252568248896), (400, 103.70351490138393), (799, 95.91237325084683)],
        1e-9,
    );
    let b9 = BUTTER3::compute_slice(c, 9).unwrap();
    reference("BUTTER3(9)", &b9, &[(3, 100.59197090366924), (4, 100.3846351493411), (5, 100.32309646307175), (799, 95.69091706671405)], 1e-9);
    assert!(BUTTER3::new_checked(1).is_err());
}

#[test]
fn ssf2() {
    let c = &market().close;
    let b = SSF2::compute_slice(c, 20).unwrap();
    stream_batch_reset("SSF2", SSF2::new_checked(20).unwrap(), c, &b);
    reference(
        "SSF2(20)",
        &b,
        &[(0, 99.97211632394203), (1, 100.00205580449546), (2, 100.0796508513924), (5, 100.43285303499788), (100, 98.87359705995576), (400, 103.8231475387561), (799, 95.80807706574384)],
        1e-9,
    );
    let b5 = SSF2::compute_slice(c, 5).unwrap();
    reference("SSF2(5)", &b5, &[(0, 99.972116323942), (1, 100.21854139590768), (2, 100.600025791582), (799, 95.75738285565829)], 1e-9);
    assert!(SSF2::new_checked(0).is_err());
}

#[test]
fn ssf3() {
    let c = &market().close;
    let b = SSF3::compute_slice(c, 20).unwrap();
    stream_batch_reset("SSF3", SSF3::new_checked(20).unwrap(), c, &b);
    reference(
        "SSF3(20)",
        &b,
        &[(0, 99.97211632394202), (1, 99.9806951832344), (2, 100.00991724668371), (3, 100.05941712769344), (5, 100.23330554001619), (100, 98.66929665785031), (400, 103.71485763643592), (799, 95.90177238573816)],
        1e-9,
    );
    let b5 = SSF3::compute_slice(c, 5).unwrap();
    reference("SSF3(5)", &b5, &[(0, 99.97211632394202), (1, 100.18607252676058), (2, 100.57315842634141), (3, 100.699809379324), (799, 95.76103164693299)], 1e-9);
    let b1 = SSF3::compute_slice(c, 1).unwrap();
    reference("SSF3(1)", &b1, &[(0, 99.97211632394202), (2, 100.71794054593325), (3, 100.59997539195189), (799, 95.7606609967603)], 1e-9);
    assert!(SSF3::new_checked(0).is_err());
}

#[test]
fn hpf() {
    let c = &market().close;
    let b = HPF::compute_slice(c, 40).unwrap();
    stream_batch_reset("HPF", HPF::new_checked(40).unwrap(), c, &b);
    reference(
        "HPF(40)",
        &b,
        &[(0, 99.97211632394202), (1, 100.02537509575585), (2, 100.17521167622026), (5, 100.66355006573936), (100, 98.89956517647683), (400, 103.94702980858217), (799, 95.77156936757613)],
        1e-9,
    );
    let b12 = HPF::compute_slice(c, 12).unwrap();
    reference("HPF(12)", &b12, &[(0, 99.97211632394202), (1, 100.11530201695567), (2, 100.4618798795164), (799, 95.69360656597101)], 1e-9);
    assert!(HPF::new_checked(0).is_err());
}

#[test]
fn bpf() {
    let c = &market().close;
    let b = BPF::compute_slice(c, 10, 20).unwrap();
    stream_batch_reset("BPF", BPF::default(), c, &b);
    reference(
        "BPF(10, 20)",
        &b,
        &[(0, 99.97211632394202), (1, 100.3316921630469), (2, 100.68801860978562), (5, 101.03007434388317), (100, 99.45345440800233), (400, 104.04396365602157), (799, 95.7903963818336)],
        1e-9,
    );
    let b2 = BPF::compute_slice(c, 15, 5).unwrap();
    reference("BPF(15, 5)", &b2, &[(0, 99.97211632394202), (1, 100.16761152565564), (2, 100.37966558048335), (799, 95.60734618707909)], 1e-9);
    assert!(BPF::new_checked(0, 20).is_err() && BPF::new_checked(10, 0).is_err());
}

#[test]
fn agc() {
    let c = &market().close;
    let (a, f) = AGC::compute_slice(c, 0.991, 48, 10).unwrap();
    let s = run(AGC::default(), |x, i| {
        x.update_raw(c[i]);
        vec![x.value(), x.filter()]
    });
    check("AGC", &s[0], &a, 0.0);
    check("AGC filter", &s[1], &f, 0.0);
    stream_batch_reset("AGC", AGC::default(), c, &a);
    reference("AGC", &a, &[(0, 0.0), (1, 1.0), (2, 1.0), (5, 1.0), (100, 1.0), (400, 0.2843207221278241), (799, -0.19664091588686636)], 1e-9);
    reference(
        "AGC filter",
        &f,
        &[(0, 0.0), (1, 0.08743299279622813), (2, 0.26255394419795614), (5, 0.5568365856332758), (100, 0.7412818004807875), (400, 0.1520330264149891), (799, -0.12344646632104087)],
        1e-9,
    );
    let (a2, f2) = AGC::compute_slice(c, 0.98, 30, 6).unwrap();
    reference("AGC(0.98, 30, 6)", &a2, &[(0, 0.0), (2, 1.0), (50, 0.8607956058926479), (799, -0.24653433918440873)], 1e-9);
    reference("AGC(0.98, 30, 6) filter", &f2, &[(0, 0.0), (2, 0.4170724014669468), (50, 0.34442973770801777), (799, -0.10932462112737341)], 1e-9);
    assert!(AGC::new_checked(0.5, 48, 10).is_err());
    assert!(AGC::new_checked(1.0, 48, 10).is_err());
    assert!(AGC::new_checked(f64::NAN, 48, 10).is_err());
    assert!(AGC::new_checked(0.991, 0, 10).is_err() && AGC::new_checked(0.991, 48, 0).is_err());
    let (o, g) = AGC::compute_slice(&[1.0, f64::NAN, 2.0], 0.991, 48, 10).unwrap();
    assert!(o[1].is_nan() && g[1].is_nan() && o[2].is_finite() && g[2].is_finite());
}

#[test]
fn alaguerre() {
    let c = &market().close;
    let b = ALAGUERRE::compute_slice(c, 20, 5).unwrap();
    stream_batch_reset("ALAGUERRE", ALAGUERRE::default(), c, &b);
    reference(
        "ALAGUERRE(20, 5)",
        &b,
        &[(0, 99.97211632394202), (1, 100.00097073411952), (2, 100.17423242603194), (5, 100.73523316729082), (100, 98.64381670110124), (400, 103.69530659858255), (799, 95.85085339309073)],
        1e-9,
    );
    let b2 = ALAGUERRE::compute_slice(c, 10, 4).unwrap();
    reference("ALAGUERRE(10, 4)", &b2, &[(0, 99.97211632394202), (1, 100.00097073411952), (3, 100.33444198490987), (799, 95.94140458557003)], 1e-9);
    assert!(ALAGUERRE::new_checked(0, 5).is_err() && ALAGUERRE::new_checked(20, 0).is_err());
    assert!(ALAGUERRE::new_checked(201, 5).is_err() && ALAGUERRE::new_checked(20, 51).is_err());
    assert!(ALAGUERRE::new_checked(200, 50).is_ok());
}

#[test]
fn baxterking() {
    let c = &market().close;
    let b = BAXTERKING::compute_slice(c, 6, 32, 12).unwrap();
    stream_batch_reset("BAXTERKING", BAXTERKING::default(), c, &b);
    reference(
        "BAXTERKING(6, 32, 12)",
        &b,
        &[(0, NAN), (23, NAN), (24, -0.12921108596790765), (25, 0.09663267683751986), (100, -0.2777657246850538), (400, -0.033471038806221376), (799, 0.06507930388772287)],
        1e-9,
    );
    let b2 = BAXTERKING::compute_slice(c, 8, 40, 6).unwrap();
    reference("BAXTERKING(8, 40, 6)", &b2, &[(11, NAN), (12, 0.29028414800050584), (300, -0.24716745141727614), (799, 0.11145696683403372)], 1e-9);
    assert!(BAXTERKING::new_checked(1, 32, 12).is_err());
    assert!(BAXTERKING::new_checked(6, 6, 12).is_err());
    assert!(BAXTERKING::new_checked(6, 32, 0).is_err());
}

#[test]
fn cfitz() {
    let c = &market().close;
    let b = CFITZ::compute_slice(c, 6, 32, 500).unwrap();
    stream_batch_reset("CFITZ", CFITZ::default(), c, &b);
    reference(
        "CFITZ(6, 32, 500)",
        &b,
        &[(0, 0.0), (1, 0.05129672920445053), (2, 0.18500591537961952), (5, 0.3211907851583433), (100, 0.2313738754389414), (499, 0.34952126376768294), (500, 0.2757025277358614), (799, -0.020774588605708688)],
        1e-9,
    );
    let b2 = CFITZ::compute_slice(c, 4, 20, 50).unwrap();
    reference(
        "CFITZ(4, 20, 50)",
        &b2,
        &[(1, 0.07576132313272695), (2, 0.23707379530168282), (49, 0.20880475286218192), (50, 0.17288554760129138), (51, 0.15593033738940276), (799, 0.024387385636630343)],
        1e-9,
    );
    assert!(CFITZ::new_checked(1, 32, 500).is_err());
    assert!(CFITZ::new_checked(6, 5, 500).is_err());
    assert!(CFITZ::new_checked(6, 32, 9).is_err() && CFITZ::new_checked(6, 32, 5001).is_err());
}

#[test]
fn gauss() {
    let c = &market().close;
    let b = GAUSS::compute_slice(c, 1.0).unwrap();
    stream_batch_reset("GAUSS", GAUSS::default(), c, &b);
    reference(
        "GAUSS(1)",
        &b,
        &[(0, 99.97211632394202), (1, 100.00085190438628), (2, 100.05154300979491), (6, 100.73282009122526), (7, 100.88637470383478), (100, 99.02721382700952), (400, 103.9838836615326), (799, 95.6279148753507)],
        1e-9,
    );
    let b2 = GAUSS::compute_slice(c, 2.5).unwrap();
    reference("GAUSS(2.5)", &b2, &[(0, 99.97211632394202), (1, 100.05980066731476), (10, 100.6070780871395), (799, 95.90692998654809)], 1e-9);
    assert!(GAUSS::new_checked(0.05).is_err() && GAUSS::new_checked(10.5).is_err() && GAUSS::new_checked(f64::NAN).is_err());
}

#[test]
fn bilateral() {
    let c = &market().close;
    let b = BILATERAL::compute_slice(c, 20, 0.5, 1.0).unwrap();
    stream_batch_reset("BILATERAL", BILATERAL::default(), c, &b);
    reference(
        "BILATERAL(20, 0.5, 1)",
        &b,
        &[(0, NAN), (18, NAN), (19, 101.22688751562984), (20, 100.99012416308179), (100, 99.21278053422161), (400, 103.99004153862782), (799, 95.76039596779411)],
        1e-9,
    );
    let b2 = BILATERAL::compute_slice(c, 10, 0.3, 2.0).unwrap();
    reference("BILATERAL(10, 0.3, 2)", &b2, &[(8, NAN), (9, 100.61618419175632), (10, 100.49289722646513), (799, 95.7185203810363)], 1e-9);
    assert!(BILATERAL::new_checked(1, 0.5, 1.0).is_err());
    assert!(BILATERAL::new_checked(20, 0.0, 1.0).is_err() && BILATERAL::new_checked(20, 0.5, 0.0).is_err());
}

#[test]
fn edcf() {
    let m = market();
    // The reference feeds the median price (high + low) / 2.
    let hl2: Vec<f64> = (0..N).map(|i| (m.high[i] + m.low[i]) / 2.0).collect();
    let b = EDCF::compute_slice(&hl2, 15).unwrap();
    stream_batch_reset("EDCF", EDCF::new_checked(15).unwrap(), &hl2, &b);
    reference(
        "EDCF(15)",
        &b,
        &[(0, 99.78668020124249), (27, 100.54476514571903), (28, 100.91824880066191), (29, 100.89498039447176), (100, 98.63044797346411), (400, 103.79938150757866), (799, 95.91387522542101)],
        1e-9,
    );
    let b6 = EDCF::compute_slice(&hl2, 6).unwrap();
    reference("EDCF(6)", &b6, &[(9, 100.66830799834926), (10, 100.93515948942117), (11, 100.57604073452515), (799, 95.70245740410249)], 1e-9);
    assert!(EDCF::new_checked(1).is_err() && EDCF::new_checked(51).is_err());
}

#[test]
fn hp() {
    let c = &market().close;
    let (t, cy) = HP::compute_slice(c, 677.0).unwrap();
    let s = run(HP::default(), |x, i| {
        x.update_raw(c[i]);
        vec![x.value(), x.cycle()]
    });
    check("HP trend", &s[0], &t, 0.0);
    check("HP cycle", &s[1], &cy, 0.0);
    stream_batch_reset("HP", HP::default(), c, &t);
    reference(
        "HP trend",
        &t,
        &[(0, 99.97211632394202), (1, 100.0261944269225), (2, 100.15140400071138), (5, 100.5801561013707), (100, 99.03213184887524), (400, 103.9094215461776), (799, 95.73921758896725)],
        1e-9,
    );
    reference(
        "HP cycle",
        &cy,
        &[(0, 0.0), (1, 0.3247285126831514), (2, 0.5894949330393047), (5, 0.5180186865095635), (100, 0.48715594631825354), (400, 0.18537979084649692), (799, 0.01948132867308061)],
        1e-9,
    );
    let (t2, c2) = HP::compute_slice(c, 50.0).unwrap();
    reference("HP(50) trend", &t2, &[(0, 99.97211632394202), (1, 100.13915580529971), (2, 100.45119258433395), (799, 95.70052402489088)], 1e-9);
    reference("HP(50) cycle", &c2, &[(0, 0.0), (1, 0.21176713430594418), (2, 0.2897063494167327), (799, 0.05817489274944876)], 1e-9);
    assert!(HP::new_checked(0.05).is_err() && HP::new_checked(f64::NAN).is_err());
}
