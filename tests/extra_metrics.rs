//! Error metrics ported from mihakralj/pinescript: streaming = batch, reference values from
//! the original JS on the shared test market, invalid input and reset.

mod common;

use common::{check, market, reference, run, N};
use taflow::metrics::extra::*;
use taflow::{Indicator, ValueIndicator};

const NAN: f64 = f64::NAN;
const TOL: f64 = 1e-9;

/// A single-source metric: streaming equals batch bit for bit (metric and EMA); a
/// non-finite input leaves the state unchanged; `reset()` gives the same outputs again; a NaN
/// input in the batch gives NaN there and is skipped.
fn ema_case<T: ValueIndicator + Clone>(name: &str, ind: T, data: &[f64], batch: &(Vec<f64>, Vec<f64>), ema: impl Fn(&T) -> f64, slice: impl Fn(&[f64]) -> (Vec<f64>, Vec<f64>)) {
    let first = run(ind.clone(), |x, i| vec![x.update_raw(data[i]), ema(x)]);
    check(&format!("{name} metric"), &first[0], &batch.0, 0.0);
    check(&format!("{name} ema"), &first[1], &batch.1, 0.0);
    let mut used = ind;
    data.iter().for_each(|&x| {
        used.update_raw(x);
    });
    let before = (used.value(), ema(&used));
    assert_eq!(used.update_raw(f64::NAN).to_bits(), before.0.to_bits(), "{name}: NaN input changed the value");
    assert_eq!(used.update_raw(f64::INFINITY).to_bits(), before.0.to_bits(), "{name}: inf input changed the value");
    assert_eq!(ema(&used).to_bits(), before.1.to_bits(), "{name}: bad input changed the EMA");
    used.reset();
    assert!(!used.has_inputs() && !used.initialized() && used.value().is_nan() && ema(&used).is_nan(), "{name}: reset");
    let again = run(used, |x, i| vec![x.update_raw(data[i]), ema(x)]);
    check(&format!("{name} after reset"), &again[0], &first[0], 0.0);
    check(&format!("{name} ema after reset"), &again[1], &first[1], 0.0);
    let mut bad = data[..40].to_vec();
    bad[5] = f64::NAN;
    let mut without = bad.clone();
    without.remove(5);
    let (with_bad, ema_bad) = slice(&bad);
    let (clean, ema_clean) = slice(&without);
    assert!(with_bad[5].is_nan() && ema_bad[5].is_nan(), "{name}: bad input must give NaN");
    for (k, (a, b)) in [(with_bad, clean), (ema_bad, ema_clean)].into_iter().enumerate() {
        let mut kept = a;
        kept.remove(5);
        for (i, (x, y)) in kept.iter().zip(&b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{name} output {k} [{i}]: skipped input changed the state");
        }
    }
}

/// A two-series metric: the same checks, with `update(actual, predicted)`.
fn pair_case<T: Indicator + Clone>(name: &str, ind: T, actual: &[f64], predicted: &[f64], batch: &[f64], update: impl Fn(&mut T, f64, f64) -> f64, pair: impl Fn(&[f64], &[f64]) -> Vec<f64>) {
    let first = run(ind.clone(), |x, i| vec![update(x, actual[i], predicted[i])]);
    check(name, &first[0], batch, 0.0);
    let mut used = ind;
    let mut last = f64::NAN;
    for i in 0..N {
        last = update(&mut used, actual[i], predicted[i]);
    }
    assert_eq!(update(&mut used, f64::NAN, 1.0).to_bits(), last.to_bits(), "{name}: NaN actual changed the value");
    assert_eq!(update(&mut used, 1.0, f64::INFINITY).to_bits(), last.to_bits(), "{name}: inf predicted changed the value");
    used.reset();
    assert!(!used.has_inputs() && !used.initialized(), "{name}: reset");
    let again = run(used, |x, i| vec![update(x, actual[i], predicted[i])]);
    check(&format!("{name} after reset"), &again[0], &first[0], 0.0);
    let (mut a, mut p) = (actual[..40].to_vec(), predicted[..40].to_vec());
    p[5] = f64::NAN;
    let with_bad = pair(&a, &p);
    a.remove(5);
    p.remove(5);
    let clean = pair(&a, &p);
    assert!(with_bad[5].is_nan(), "{name}: bad input must give NaN");
    let mut kept = with_bad;
    kept.remove(5);
    for (i, (x, y)) in kept.iter().zip(&clean).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{name} [{i}]: skipped input changed the state");
    }
    assert!(pair(&actual[..10], &predicted[..9]).is_empty(), "{name}: mismatched lengths");
}

#[test]
fn mae() {
    let c = &market().close;
    let d = EMAMAE::compute_slice(c, 100).unwrap();
    let o = EMAMAE::compute_slice(c, 20).unwrap();
    ema_case("EMAMAE", EMAMAE::default(), c, &d, |x| x.ema(), |s| EMAMAE::compute_slice(s, 100).unwrap());
    ema_case("EMAMAE 20", EMAMAE::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| EMAMAE::compute_slice(s, 20).unwrap());
    reference("EMAMAE", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, 1.0372103064398175), (100, 0.8939821513413548), (150, 0.4164749118976445), (400, 0.6588762454429182), (799, 0.7713755142022487)], TOL);
    reference("EMAMAE 20", &o.0, &[(0, NAN), (18, NAN), (19, 0.5755590637014905), (20, 0.34117456039359695), (30, 0.2493214187545488), (400, 0.33858435144192145), (799, 0.23543034990717757)], TOL);
    reference("EMAMAE ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("EMAMAE ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(EMAMAE::new_checked(0).is_err());
    assert!(EMAMAE::new_checked(100001).is_err());
    assert!(EMAMAE::new_checked(100000).is_ok());
}

#[test]
fn rmse() {
    let c = &market().close;
    let d = EMARMSE::compute_slice(c, 100).unwrap();
    let o = EMARMSE::compute_slice(c, 20).unwrap();
    ema_case("EMARMSE", EMARMSE::default(), c, &d, |x| x.ema(), |s| EMARMSE::compute_slice(s, 100).unwrap());
    ema_case("EMARMSE 20", EMARMSE::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| EMARMSE::compute_slice(s, 20).unwrap());
    reference("EMARMSE", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, 1.0372103064398175), (100, 0.9053830080854325), (150, 0.5010169499903591), (400, 0.8454225442659546), (799, 0.8946170500311025)], TOL);
    reference("EMARMSE 20", &o.0, &[(0, NAN), (18, NAN), (19, 0.5755590637014905), (20, 0.41392774254772063), (30, 0.29579986321424223), (400, 0.4251894137515716), (799, 0.2720746272319455)], TOL);
    reference("EMARMSE ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("EMARMSE ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(EMARMSE::new_checked(0).is_err());
    assert!(EMARMSE::new_checked(100001).is_err());
    assert!(EMARMSE::new_checked(100000).is_ok());
}

#[test]
fn mapd() {
    let c = &market().close;
    let d = MAPD::compute_slice(c, 100).unwrap();
    let o = MAPD::compute_slice(c, 20).unwrap();
    ema_case("MAPD", MAPD::default(), c, &d, |x| x.ema(), |s| MAPD::compute_slice(s, 100).unwrap());
    ema_case("MAPD 20", MAPD::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| MAPD::compute_slice(s, 20).unwrap());
    reference("MAPD", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, 1.0342605071595976), (100, 0.8914963069043177), (150, 0.4159074050949284), (400, 0.6399375455357691), (799, 0.7964480696171337)], TOL);
    reference("MAPD 20", &o.0, &[(0, NAN), (18, NAN), (19, 0.5708007933363632), (20, 0.3383480943686902), (30, 0.24749579285574186), (400, 0.3266560236040884), (799, 0.2462476405998853)], TOL);
    reference("MAPD ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("MAPD ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(MAPD::new_checked(0).is_err());
    assert!(MAPD::new_checked(100001).is_err());
    assert!(MAPD::new_checked(100000).is_ok());
}

#[test]
fn mape() {
    let c = &market().close;
    let d = MAPE::compute_slice(c, 100).unwrap();
    let o = MAPE::compute_slice(c, 20).unwrap();
    ema_case("MAPE", MAPE::default(), c, &d, |x| x.ema(), |s| MAPE::compute_slice(s, 100).unwrap());
    ema_case("MAPE 20", MAPE::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| MAPE::compute_slice(s, 20).unwrap());
    reference("MAPE", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, 1.0450692456397201), (100, 0.8997248202557141), (150, 0.41779456676445353), (400, 0.6342044140085782), (799, 0.800804013239894)], TOL);
    reference("MAPE 20", &o.0, &[(0, NAN), (18, NAN), (19, 0.567561149790689), (20, 0.3366722627338822), (30, 0.2477983275687746), (400, 0.3252812318030945), (799, 0.24599762773017395)], TOL);
    reference("MAPE ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("MAPE ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(MAPE::new_checked(0).is_err());
    assert!(MAPE::new_checked(100001).is_err());
    assert!(MAPE::new_checked(100000).is_ok());
}

#[test]
fn me() {
    let c = &market().close;
    let d = ME::compute_slice(c, 100).unwrap();
    let o = ME::compute_slice(c, 20).unwrap();
    ema_case("ME", ME::default(), c, &d, |x| x.ema(), |s| ME::compute_slice(s, 100).unwrap());
    ema_case("ME 20", ME::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| ME::compute_slice(s, 20).unwrap());
    reference("ME", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, -1.0372103064398175), (100, -0.8939821513413548), (150, -0.27942550611901085), (400, 0.4789281101607936), (799, -0.4633456100937693)], TOL);
    reference("ME 20", &o.0, &[(0, NAN), (18, NAN), (19, 0.5755590637014905), (20, 0.34117456039359695), (30, -0.13104847578481701), (400, 0.22634833356307169), (799, 0.02937826857023822)], TOL);
    reference("ME ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("ME ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(ME::new_checked(0).is_err());
    assert!(ME::new_checked(5001).is_err());
    assert!(ME::new_checked(5000).is_ok());
}

#[test]
fn mpe() {
    let c = &market().close;
    let d = MPE::compute_slice(c, 100).unwrap();
    let o = MPE::compute_slice(c, 20).unwrap();
    ema_case("MPE", MPE::default(), c, &d, |x| x.ema(), |s| MPE::compute_slice(s, 100).unwrap());
    ema_case("MPE 20", MPE::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| MPE::compute_slice(s, 20).unwrap());
    reference("MPE", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, -1.0450692456397201), (100, -0.8997248202557141), (150, -0.2815231165517051), (400, 0.4586330499707049), (799, -0.4882226452239057)], TOL);
    reference("MPE 20", &o.0, &[(0, NAN), (18, NAN), (19, 0.567561149790689), (20, 0.3366722627338822), (30, -0.13105786559224886), (400, 0.21676630958155485), (799, 0.029853555317053117)], TOL);
    reference("MPE ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("MPE ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(MPE::new_checked(0).is_err());
    assert!(MPE::new_checked(100001).is_err());
    assert!(MPE::new_checked(100000).is_ok());
}

#[test]
fn mse() {
    let c = &market().close;
    let d = MSE::compute_slice(c, 100).unwrap();
    let o = MSE::compute_slice(c, 20).unwrap();
    ema_case("MSE", MSE::default(), c, &d, |x| x.ema(), |s| MSE::compute_slice(s, 100).unwrap());
    ema_case("MSE 20", MSE::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| MSE::compute_slice(s, 20).unwrap());
    reference("MSE", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, 1.0758052197849801), (100, 0.8197183913298263), (150, 0.251017984177642), (400, 0.71473927835312), (799, 0.8003396662063521)], TOL);
    reference("MSE 20", &o.0, &[(0, NAN), (18, NAN), (19, 0.33126823580893633), (20, 0.17133617605065207), (30, 0.0874975590775644), (400, 0.18078603756640516), (799, 0.07402460278340207)], TOL);
    reference("MSE ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("MSE ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(MSE::new_checked(0).is_err());
    assert!(MSE::new_checked(100001).is_err());
    assert!(MSE::new_checked(100000).is_ok());
}

#[test]
fn msle() {
    let c = &market().close;
    let d = MSLE::compute_slice(c, 100).unwrap();
    let o = MSLE::compute_slice(c, 20).unwrap();
    ema_case("MSLE", MSLE::default(), c, &d, |x| x.ema(), |s| MSLE::compute_slice(s, 100).unwrap());
    ema_case("MSLE 20", MSLE::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| MSLE::compute_slice(s, 20).unwrap());
    reference("MSLE", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, 0.00010595173593815883), (100, 0.00008066012760902975), (150, 0.00002467141771309655), (400, 0.00006544614113625494), (799, 0.00008392537017214097)], TOL);
    reference("MSLE 20", &o.0, &[(0, NAN), (18, NAN), (19, 0.00003176498367642698), (20, 0.000016431651054845407), (30, 0.000008454969345156785), (400, 0.00001642889360043543), (799, 0.000007916259228307448)], TOL);
    reference("MSLE ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("MSLE ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(MSLE::new_checked(0).is_err());
    assert!(MSLE::new_checked(4001).is_err());
    assert!(MSLE::new_checked(4000).is_ok());
}

#[test]
fn rmsle() {
    let c = &market().close;
    let d = RMSLE::compute_slice(c, 100).unwrap();
    let o = RMSLE::compute_slice(c, 20).unwrap();
    ema_case("RMSLE", RMSLE::default(), c, &d, |x| x.ema(), |s| RMSLE::compute_slice(s, 100).unwrap());
    ema_case("RMSLE 20", RMSLE::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| RMSLE::compute_slice(s, 20).unwrap());
    reference("RMSLE", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, 0.010293285964071863), (100, 0.008981098352040787), (150, 0.004967033089591466), (400, 0.008089878932113567), (799, 0.009161079094306574)], TOL);
    reference("RMSLE 20", &o.0, &[(0, NAN), (18, NAN), (19, 0.0056360432642437175), (20, 0.00405359729806075), (30, 0.002907742998470942), (400, 0.004053257159425667), (799, 0.002813584764727633)], TOL);
    reference("RMSLE ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("RMSLE ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(RMSLE::new_checked(0).is_err());
    assert!(RMSLE::new_checked(100001).is_err());
    assert!(RMSLE::new_checked(100000).is_ok());
}

#[test]
fn smape() {
    let c = &market().close;
    let d = SMAPE::compute_slice(c, 100).unwrap();
    let o = SMAPE::compute_slice(c, 20).unwrap();
    ema_case("SMAPE", SMAPE::default(), c, &d, |x| x.ema(), |s| SMAPE::compute_slice(s, 100).unwrap());
    ema_case("SMAPE 20", SMAPE::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| SMAPE::compute_slice(s, 20).unwrap());
    reference("SMAPE", &d.0, &[(0, 0.0), (1, 0.0), (98, 0.0), (99, 0.010396367834943911), (100, 0.017911824218888185), (150, 0.21676021516730182), (400, 0.6370489303782013), (799, 0.7985996821563306)], TOL);
    reference("SMAPE 20", &o.0, &[(0, 0.0), (18, 0.0), (19, 0.028458818087110472), (20, 0.033750785882050854), (30, 0.14858771201520538), (400, 0.32596594311455424), (799, 0.24612185918927615)], TOL);
    reference("SMAPE ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("SMAPE ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(SMAPE::new_checked(0).is_err());
    assert!(SMAPE::new_checked(100001).is_err());
    assert!(SMAPE::new_checked(100000).is_ok());
}

#[test]
fn rae() {
    let c = &market().close;
    let d = RAE::compute_slice(c, 100).unwrap();
    let o = RAE::compute_slice(c, 20).unwrap();
    ema_case("RAE", RAE::default(), c, &d, |x| x.ema(), |s| RAE::compute_slice(s, 100).unwrap());
    ema_case("RAE 20", RAE::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| RAE::compute_slice(s, 20).unwrap());
    reference("RAE", &d.0, &[(0, 1.0), (1, NAN), (98, NAN), (99, 0.016592576623403698), (100, 0.0282584281243285), (150, 0.330946633052271), (400, 0.9840316925755658), (799, 0.8465783750826645)], TOL);
    reference("RAE 20", &o.0, &[(0, 1.0), (18, NAN), (19, 0.08887544720928925), (20, 0.104253851786042), (30, 0.4028317854336833), (400, 0.958276688812258), (799, 0.7144797398662316)], TOL);
    reference("RAE ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("RAE ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(RAE::new_checked(0).is_err());
    assert!(RAE::new_checked(100001).is_err());
    assert!(RAE::new_checked(100000).is_ok());
}

#[test]
fn rse() {
    let c = &market().close;
    let d = RSE::compute_slice(c, 100).unwrap();
    let o = RSE::compute_slice(c, 20).unwrap();
    ema_case("RSE", RSE::default(), c, &d, |x| x.ema(), |s| RSE::compute_slice(s, 100).unwrap());
    ema_case("RSE 20", RSE::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| RSE::compute_slice(s, 20).unwrap());
    reference("RSE", &d.0, &[(0, 1.0), (1, NAN), (98, NAN), (99, 0.01623703558412795), (100, 0.024529256063089557), (150, 0.18938902792449314), (400, 0.8755820236309895), (799, 0.7656684999340956)], TOL);
    reference("RSE 20", &o.0, &[(0, 1.0), (18, NAN), (19, 0.10590671809469962), (20, 0.10938586322341987), (30, 0.2859463324198085), (400, 0.8210017358976528), (799, 0.5324872132895853)], TOL);
    reference("RSE ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("RSE ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(RSE::new_checked(0).is_err());
    assert!(RSE::new_checked(100001).is_err());
    assert!(RSE::new_checked(100000).is_ok());
}

#[test]
fn rsquared() {
    let c = &market().close;
    let d = RSQUARED::compute_slice(c, 100).unwrap();
    let o = RSQUARED::compute_slice(c, 20).unwrap();
    ema_case("RSQUARED", RSQUARED::default(), c, &d, |x| x.ema(), |s| RSQUARED::compute_slice(s, 100).unwrap());
    ema_case("RSQUARED 20", RSQUARED::new_checked(20).unwrap(), c, &o, |x| x.ema(), |s| RSQUARED::compute_slice(s, 20).unwrap());
    reference("RSQUARED", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, 0.9837629644158721), (100, 0.9754707439369105), (150, 0.8106109720755068), (400, 0.12441797636901053), (799, 0.23433150006590442)], TOL);
    reference("RSQUARED 20", &o.0, &[(0, NAN), (18, NAN), (19, 0.8940932819053004), (20, 0.8906141367765801), (30, 0.7140536675801915), (400, 0.1789982641023472), (799, 0.46751278671041474)], TOL);
    reference("RSQUARED ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("RSQUARED ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(RSQUARED::new_checked(0).is_err());
    assert!(RSQUARED::new_checked(100001).is_err());
    assert!(RSQUARED::new_checked(100000).is_ok());
}

#[test]
fn huber() {
    let c = &market().close;
    let d = HUBER::compute_slice(c, 100, 1.345).unwrap();
    let o = HUBER::compute_slice(c, 20, 0.5).unwrap();
    ema_case("HUBER", HUBER::default(), c, &d, |x| x.ema(), |s| HUBER::compute_slice(s, 100, 1.345).unwrap());
    ema_case("HUBER 20", HUBER::new_checked(20, 0.5).unwrap(), c, &o, |x| x.ema(), |s| HUBER::compute_slice(s, 20, 0.5).unwrap());
    reference("HUBER", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, 0.5379026098924901), (100, 0.40985919566491313), (150, 0.125508992088821), (400, 0.3465950939195624), (799, 0.39637917991589433)], TOL);
    reference("HUBER 20", &o.0, &[(0, NAN), (18, NAN), (19, 0.16277953185074523), (20, 0.08424079499846457), (30, 0.04351089736763863), (400, 0.08157267885874), (799, 0.03699767133045529)], TOL);
    reference("HUBER ema", &d.1, &[(0, NAN), (1, NAN), (98, NAN), (99, 100.28520853883524), (100, 100.27004179143638), (150, 100.01262437698166), (400, 103.39724552585635), (799, 96.14976001457129)], TOL);
    reference("HUBER ema 20", &o.1, &[(0, NAN), (18, NAN), (19, 100.83361313100406), (20, 100.84485418964465), (30, 100.60749304962309), (400, 103.81629410101436), (799, 95.71177465940939)], TOL);
    assert!(HUBER::new_checked(0, 1.0).is_err());
    assert!(HUBER::new_checked(10, 0.09).is_err());
    assert!(HUBER::new_checked(10, f64::NAN).is_err());
    assert!(HUBER::new_checked(10, 0.1).is_ok());
}

/// The source's `mase` scales the error by a factor that is fixed on the first bar, where no
/// history exists, so it is always 1: its output equals `mae`, which the reference shows.
#[test]
fn mase_equals_mae() {
    let c = &market().close;
    let d = EMAMAE::compute_slice(c, 100).unwrap();
    reference("mase via EMAMAE", &d.0, &[(0, NAN), (1, NAN), (98, NAN), (99, 1.0372103064398175), (100, 0.8939821513413548), (150, 0.4164749118976445), (400, 0.6588762454429182), (799, 0.7713755142022487)], TOL);
}

#[test]
fn logcosh() {
    let m = market();
    let (c, o) = (&m.close, &m.open);
    let d = LOGCOSH::compute_pair(c, o, 14).unwrap();
    let a = LOGCOSH::compute_pair(c, o, 9).unwrap();
    pair_case("LOGCOSH", LOGCOSH::default(), c, o, &d, |x, a, p| x.update(a, p), |a, p| LOGCOSH::compute_pair(a, p, 14).unwrap_or_default());
    pair_case("LOGCOSH 9", LOGCOSH::new_checked(9).unwrap(), c, o, &a, |x, a, p| x.update(a, p), |a, p| LOGCOSH::compute_pair(a, p, 9).unwrap_or_default());
    reference("LOGCOSH", &d, &[(0, NAN), (12, NAN), (13, 0.03151613804054196), (14, 0.037237117418563837), (100, 0.05088223346674958), (799, 0.037686530271082715)], TOL);
    reference("LOGCOSH 9", &a, &[(0, NAN), (7, NAN), (8, 0.030800902856190922), (9, 0.040693071449093565), (100, 0.05464036451795384), (799, 0.02832657539753534)], TOL);
    assert!(LOGCOSH::new_checked(0).is_err());
    assert!(LOGCOSH::compute_pair(&c[..5], &o[..4], 3).is_err());
}

#[test]
fn maape() {
    let m = market();
    let (c, o) = (&m.close, &m.open);
    let d = MAAPE::compute_pair(c, o, 14).unwrap();
    let a = MAAPE::compute_pair(c, o, 9).unwrap();
    pair_case("MAAPE", MAAPE::default(), c, o, &d, |x, a, p| x.update(a, p), |a, p| MAAPE::compute_pair(a, p, 14).unwrap_or_default());
    pair_case("MAAPE 9", MAAPE::new_checked(9).unwrap(), c, o, &a, |x, a, p| x.update(a, p), |a, p| MAAPE::compute_pair(a, p, 9).unwrap_or_default());
    reference("MAAPE", &d, &[(0, NAN), (12, NAN), (13, 0.002073818462434167), (14, 0.002340554857711803), (100, 0.0029382763555465367), (799, 0.0025148147356559595)], TOL);
    reference("MAAPE 9", &a, &[(0, NAN), (7, NAN), (8, 0.0020431529931270414), (9, 0.002487792987384021), (100, 0.0031516589344268114), (799, 0.002147587203308798)], TOL);
    assert!(MAAPE::new_checked(0).is_err());
    assert!(MAAPE::compute_pair(&c[..5], &o[..4], 3).is_err());
}

#[test]
fn mdae() {
    let m = market();
    let (c, o) = (&m.close, &m.open);
    let d = MDAE::compute_pair(c, o, 14).unwrap();
    let a = MDAE::compute_pair(c, o, 9).unwrap();
    pair_case("MDAE", MDAE::default(), c, o, &d, |x, a, p| x.update(a, p), |a, p| MDAE::compute_pair(a, p, 14).unwrap_or_default());
    pair_case("MDAE 9", MDAE::new_checked(9).unwrap(), c, o, &a, |x, a, p| x.update(a, p), |a, p| MDAE::compute_pair(a, p, 9).unwrap_or_default());
    reference("MDAE", &d, &[(0, NAN), (12, NAN), (13, 0.14892803008144995), (14, 0.25751551664664873), (100, 0.27128956279807426), (799, 0.2017680214942601)], TOL);
    reference("MDAE 9", &a, &[(0, NAN), (7, NAN), (8, 0.14892803008144995), (9, 0.28026506598352796), (100, 0.3095301196420053), (799, 0.2017680214942601)], TOL);
    assert!(MDAE::new_checked(0).is_err());
    assert!(MDAE::compute_pair(&c[..5], &o[..4], 3).is_err());
}

#[test]
fn mdape() {
    let m = market();
    let (c, o) = (&m.close, &m.open);
    let d = MDAPE::compute_pair(c, o, 14).unwrap();
    let a = MDAPE::compute_pair(c, o, 9).unwrap();
    pair_case("MDAPE", MDAPE::default(), c, o, &d, |x, a, p| x.update(a, p), |a, p| MDAPE::compute_pair(a, p, 14).unwrap_or_default());
    pair_case("MDAPE 9", MDAPE::new_checked(9).unwrap(), c, o, &a, |x, a, p| x.update(a, p), |a, p| MDAPE::compute_pair(a, p, 9).unwrap_or_default());
    reference("MDAPE", &d, &[(0, NAN), (12, NAN), (13, 0.14805160764179598), (14, 0.2560827116453398), (100, 0.2725999841923877), (799, 0.2106795758631306)], TOL);
    reference("MDAPE 9", &a, &[(0, NAN), (7, NAN), (8, 0.14805160764179598), (9, 0.2779913477244579), (100, 0.31187542837611804), (799, 0.2106795758631306)], TOL);
    assert!(MDAPE::new_checked(0).is_err());
    assert!(MDAPE::compute_pair(&c[..5], &o[..4], 3).is_err());
}

#[test]
fn mrae() {
    let m = market();
    let (c, o) = (&m.close, &m.open);
    let d = MRAE::compute_pair(c, o, 14).unwrap();
    let a = MRAE::compute_pair(c, o, 9).unwrap();
    pair_case("MRAE", MRAE::default(), c, o, &d, |x, a, p| x.update(a, p), |a, p| MRAE::compute_pair(a, p, 14).unwrap_or_default());
    pair_case("MRAE 9", MRAE::new_checked(9).unwrap(), c, o, &a, |x, a, p| x.update(a, p), |a, p| MRAE::compute_pair(a, p, 9).unwrap_or_default());
    reference("MRAE", &d, &[(0, NAN), (12, NAN), (13, 0.0020738258392073556), (14, 0.002340563772951048), (100, 0.0029382908425196106), (799, 0.002514825466428988)], TOL);
    reference("MRAE 9", &a, &[(0, NAN), (7, NAN), (8, 0.0020431601321273273), (9, 0.002487803030780637), (100, 0.0031516739551623882), (799, 0.002147594432199659)], TOL);
    assert!(MRAE::new_checked(0).is_err());
    assert!(MRAE::compute_pair(&c[..5], &o[..4], 3).is_err());
}

#[test]
fn theilu() {
    let m = market();
    let (c, o) = (&m.close, &m.open);
    let d = THEILU::compute_pair(c, o, 14).unwrap();
    let a = THEILU::compute_pair(c, o, 9).unwrap();
    pair_case("THEILU", THEILU::default(), c, o, &d, |x, a, p| x.update(a, p), |a, p| THEILU::compute_pair(a, p, 14).unwrap_or_default());
    pair_case("THEILU 9", THEILU::new_checked(9).unwrap(), c, o, &a, |x, a, p| x.update(a, p), |a, p| THEILU::compute_pair(a, p, 9).unwrap_or_default());
    reference("THEILU", &d, &[(0, NAN), (12, NAN), (13, 0.001783501311581382), (14, 0.0019379695594745438), (100, 0.002315259479330469), (799, 0.0020506170591965706)], TOL);
    reference("THEILU 9", &a, &[(0, NAN), (7, NAN), (8, 0.001762139134985909), (9, 0.0020266157487428323), (100, 0.0023966350513226903), (799, 0.0017732648474763338)], TOL);
    assert!(THEILU::new_checked(0).is_err());
    assert!(THEILU::compute_pair(&c[..5], &o[..4], 3).is_err());
}

#[test]
fn wmape() {
    let m = market();
    let (c, o) = (&m.close, &m.open);
    let d = WMAPE::compute_pair(c, o, 14).unwrap();
    let a = WMAPE::compute_pair(c, o, 9).unwrap();
    pair_case("WMAPE", WMAPE::default(), c, o, &d, |x, a, p| x.update(a, p), |a, p| WMAPE::compute_pair(a, p, 14).unwrap_or_default());
    pair_case("WMAPE 9", WMAPE::new_checked(9).unwrap(), c, o, &a, |x, a, p| x.update(a, p), |a, p| WMAPE::compute_pair(a, p, 9).unwrap_or_default());
    reference("WMAPE", &d, &[(0, NAN), (12, NAN), (13, 0.20744921181963696), (14, 0.23411137511386385), (100, 0.29396364165483657), (799, 0.2515573044430375)], TOL);
    reference("WMAPE 9", &a, &[(0, NAN), (7, NAN), (8, 0.2044275035832703), (9, 0.24864467886011274), (100, 0.31548615651014217), (799, 0.21477851305336804)], TOL);
    assert!(WMAPE::new_checked(0).is_err());
    assert!(WMAPE::compute_pair(&c[..5], &o[..4], 3).is_err());
}

#[test]
fn pseudohuber() {
    let m = market();
    let (c, o) = (&m.close, &m.open);
    let d = PSEUDOHUBER::compute_pair(c, o, 14, 1.0).unwrap();
    let a = PSEUDOHUBER::compute_pair(c, o, 9, 0.5).unwrap();
    pair_case("PSEUDOHUBER", PSEUDOHUBER::default(), c, o, &d, |x, a, p| x.update(a, p), |a, p| PSEUDOHUBER::compute_pair(a, p, 14, 1.0).unwrap_or_default());
    pair_case("PSEUDOHUBER 9", PSEUDOHUBER::new_checked(9, 0.5).unwrap(), c, o, &a, |x, a, p| x.update(a, p), |a, p| PSEUDOHUBER::compute_pair(a, p, 9, 0.5).unwrap_or_default());
    reference("PSEUDOHUBER", &d, &[(0, NAN), (12, NAN), (13, 0.03121364468215158), (14, 0.036864748605860594), (100, 0.050261892570845124), (799, 0.03728908192196242)], TOL);
    reference("PSEUDOHUBER 9", &a, &[(0, NAN), (7, NAN), (8, 0.02828340002928868), (9, 0.03707142169600019), (100, 0.04934679433983988), (799, 0.026178094854454697)], TOL);
    assert!(PSEUDOHUBER::new_checked(0, 1.0).is_err());
    assert!(PSEUDOHUBER::new_checked(14, 0.0009).is_err());
    assert!(PSEUDOHUBER::new_checked(14, f64::NAN).is_err());
    assert!(PSEUDOHUBER::compute_pair(&c[..5], &o[..4], 3, 1.0).is_err());
}

#[test]
fn quantileloss() {
    let m = market();
    let (c, o) = (&m.close, &m.open);
    let d = QUANTILELOSS::compute_pair(c, o, 14, 0.5).unwrap();
    let a = QUANTILELOSS::compute_pair(c, o, 9, 0.8).unwrap();
    pair_case("QUANTILELOSS", QUANTILELOSS::default(), c, o, &d, |x, a, p| x.update(a, p), |a, p| QUANTILELOSS::compute_pair(a, p, 14, 0.5).unwrap_or_default());
    pair_case("QUANTILELOSS 9", QUANTILELOSS::new_checked(9, 0.8).unwrap(), c, o, &a, |x, a, p| x.update(a, p), |a, p| QUANTILELOSS::compute_pair(a, p, 9, 0.8).unwrap_or_default());
    reference("QUANTILELOSS", &d, &[(0, NAN), (12, NAN), (13, 0.10436545995680747), (14, 0.11789128910232602), (100, 0.1451907231609673), (799, 0.12049308839259407)], TOL);
    reference("QUANTILELOSS 9", &a, &[(0, NAN), (7, NAN), (8, 0.12615629956981325), (9, 0.13507488889048855), (100, 0.19772373374841581), (799, 0.09303211845810797)], TOL);
    assert!(QUANTILELOSS::new_checked(0, 0.5).is_err());
    assert!(QUANTILELOSS::new_checked(14, 0.0).is_err());
    assert!(QUANTILELOSS::new_checked(14, 1.0).is_err());
    assert!(QUANTILELOSS::compute_pair(&c[..5], &o[..4], 3, 0.5).is_err());
}

#[test]
fn tukeybiweight() {
    let m = market();
    let (c, o) = (&m.close, &m.open);
    let d = TUKEYBIWEIGHT::compute_pair(c, o, 14, 4.685).unwrap();
    let a = TUKEYBIWEIGHT::compute_pair(c, o, 9, 1.0).unwrap();
    pair_case("TUKEYBIWEIGHT", TUKEYBIWEIGHT::default(), c, o, &d, |x, a, p| x.update(a, p), |a, p| TUKEYBIWEIGHT::compute_pair(a, p, 14, 4.685).unwrap_or_default());
    pair_case("TUKEYBIWEIGHT 9", TUKEYBIWEIGHT::new_checked(9, 1.0).unwrap(), c, o, &a, |x, a, p| x.update(a, p), |a, p| TUKEYBIWEIGHT::compute_pair(a, p, 9, 1.0).unwrap_or_default());
    reference("TUKEYBIWEIGHT", &d, &[(0, NAN), (12, NAN), (13, 0.03199373615530205), (14, 0.03782621840774863), (100, 0.051885207375270505), (799, 0.03832223096549502)], TOL);
    reference("TUKEYBIWEIGHT 9", &a, &[(0, NAN), (7, NAN), (8, 0.027640977812091537), (9, 0.03606301637768641), (100, 0.04764363813084597), (799, 0.025609067084189262)], TOL);
    assert!(TUKEYBIWEIGHT::new_checked(0, 4.685).is_err());
    assert!(TUKEYBIWEIGHT::new_checked(14, 0.05).is_err());
    assert!(TUKEYBIWEIGHT::new_checked(14, f64::INFINITY).is_err());
    assert!(TUKEYBIWEIGHT::compute_pair(&c[..5], &o[..4], 3, 4.685).is_err());
}

#[test]
fn wrmse() {
    let m = market();
    let (c, o, v) = (&m.close, &m.open, &m.volume);
    let d = WRMSE::compute_pair(c, o, 14).unwrap();
    let a = WRMSE::compute_weighted(c, o, v, 9).unwrap();
    pair_case("WRMSE", WRMSE::default(), c, o, &d, |x, a, p| x.update(a, p), |a, p| WRMSE::compute_pair(a, p, 14).unwrap_or_default());
    let ones = vec![1.0; N];
    assert_eq!(WRMSE::compute_weighted(c, o, &ones, 14).unwrap().iter().map(|x| x.to_bits()).collect::<Vec<_>>(), d.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "unit weights equal update()");
    let streamed = run(WRMSE::new_checked(9).unwrap(), |x, i| vec![x.update_weighted(c[i], o[i], v[i])]);
    check("WRMSE weighted", &streamed[0], &a, 0.0);
    let mut used = WRMSE::new_checked(9).unwrap();
    (0..N).for_each(|i| {
        used.update_weighted(c[i], o[i], v[i]);
    });
    let before = used.value();
    assert_eq!(used.update_weighted(1.0, 1.0, f64::NAN).to_bits(), before.to_bits(), "NaN weight changed the value");
    reference("WRMSE", &d, &[(0, NAN), (12, NAN), (13, 0.25370281133636674), (14, 0.2758963697864537), (100, 0.3233813989352669), (799, 0.27776128409202444)], TOL);
    reference("WRMSE volume 9", &a, &[(0, NAN), (7, NAN), (8, 0.24568823715878615), (9, 0.2927011302772091), (100, 0.3340361185926525), (799, 0.23956499042059548)], TOL);
    assert!(WRMSE::new_checked(0).is_err());
    assert!(WRMSE::compute_weighted(c, o, &v[..N - 1], 9).is_err());
    // A negative weight counts as 0.
    let neg = WRMSE::compute_weighted(&[1.0, 2.0], &[0.0, 0.0], &[1.0, -5.0], 2).unwrap();
    assert!((neg[1] - 1.0).abs() < 1e-15);
}
