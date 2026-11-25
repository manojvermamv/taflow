"""Checks the streaming classes added for indicators that used to have only a batch function.

For every class: feeding a series value by value gives the same numbers as its `py_*` batch
function (NaN while the class is not initialized), `reset()` gives the same numbers again, and a
bad parameter raises ValueError. Classes without a batch twin are checked for repeatability,
warm-up and bad parameters only. Run it from outside the crate folder, after installing the package.
"""
import inspect
import math

import numpy as np

import taflow as ti

NAN = float("nan")

# Series: p = prices, v = volumes, r = rounded prices (many repeated values).
# (class, batch function or None, number of outputs (0 = one plain value), series)
ROWS = [
    ("ABERR", "py_aberr", 3, "p"),
    ("MAENV", "py_maenv", 3, "p"),
    ("REGCHANNEL", "py_regchannel", 3, "p"),
    ("UBANDS", "py_ubands", 3, "p"),
    ("CCOR", "py_ccor", 4, "p"),
    ("CCYC", "py_ccyc", 2, "p"),
    ("CG_CENTERED", "py_cg_centered", 0, "p"),
    ("DSP", "py_dsp", 0, "p"),
    ("EACP", "py_eacp", 2, "p"),
    ("EBSW_NORM", "py_ebsw_norm", 0, "p"),
    ("HOMOD", "py_homod", 0, "p"),
    ("HT_DCPERIOD", "py_ht_dcperiod", 0, "p"),
    ("HT_DCPHASE", "py_ht_dcphase", 0, "p"),
    ("HT_PHASOR", "py_ht_phasor", 2, "p"),
    ("HT_SINE", "py_ht_sine", 2, "p"),
    ("PHASOR", "py_phasor", 3, "p"),
    ("SINE", "py_sine", 0, "p"),
    ("SSFDSP", "py_ssfdsp", 0, "p"),
    ("AGC", "py_agc", 2, "p"),
    ("ALAGUERRE", "py_alaguerre", 0, "p"),
    ("BAXTERKING", "py_baxterking", 0, "p"),
    ("BESSEL", "py_bessel", 0, "p"),
    ("BILATERAL", "py_bilateral", 0, "p"),
    ("BPF", "py_bpf", 0, "p"),
    ("BUTTER", "py_butter", 0, "p"),
    ("BUTTER3", "py_butter3", 0, "p"),
    ("CFITZ", "py_cfitz", 0, "p"),
    ("CHEBY1", "py_cheby1", 0, "p"),
    ("CHEBY2", "py_cheby2", 0, "p"),
    ("EDCF", "py_edcf", 0, "p"),
    ("ELLIPTIC", "py_elliptic", 0, "p"),
    ("GAUSS", "py_gauss", 0, "p"),
    ("HP", "py_hp", 2, "p"),
    ("HPF", "py_hpf", 0, "p"),
    ("SSF2", "py_ssf2", 0, "p"),
    ("SSF3", "py_ssf3", 0, "p"),
    ("LMS", "py_lms", 0, "p"),
    ("LOESS", "py_loess", 0, "p"),
    ("MODF", "py_modf", 0, "p"),
    ("NOTCH", "py_notch", 0, "p"),
    ("NW", "py_nw", 0, "p"),
    ("ONEEURO", "py_oneeuro", 0, "p"),
    ("RLS", "py_rls", 0, "p"),
    ("RMED", "py_rmed", 0, "p"),
    ("ROOFING", "py_roofing", 0, "p"),
    ("SAK", "py_sak", 0, "p"),
    ("SGF", "py_sgf", 0, "p"),
    ("SPBF", "py_spbf", 3, "p"),
    ("USF", "py_usf", 0, "p"),
    ("VOSS", "py_voss", 2, "p"),
    ("WAVELET", "py_wavelet", 0, "p"),
    ("WIENER", "py_wiener", 0, "p"),
    ("AFIRMA", "py_afirma", 0, "p"),
    ("CRMA", "py_crma", 0, "p"),
    ("DWMA", "py_dwma", 0, "p"),
    ("HENDX", "py_hend_exact", 0, "p"),
    ("HMAR", "py_hma_rounded", 0, "p"),
    ("ILRS", "py_ilrs", 0, "p"),
    ("NLMA", "py_nlma", 0, "p"),
    ("NYQMA", "py_nyqma", 0, "p"),
    ("PARZENW", "py_parzen_window", 0, "p"),
    ("PMA", "py_pma", 2, "p"),
    ("QRMA", "py_qrma", 0, "p"),
    ("RAIN", "py_rain", 0, "p"),
    ("SGMA", "py_sgma", 0, "p"),
    ("AHRENS", "py_ahrens", 0, "p"),
    ("CORAL", "py_coral", 0, "p"),
    ("DECYCLER2", "py_decycler2", 0, "p"),
    ("DSMA", "py_dsma", 0, "p"),
    ("GDEMA", "py_gdema", 0, "p"),
    ("HEMA", "py_hema", 0, "p"),
    ("HOLT", "py_holt", 0, "p"),
    ("HTIT", "py_htit", 0, "p"),
    ("HWMA", "py_hwma", 0, "p"),
    ("JMA", "py_jma", 0, "p"),
    ("LEMA", "py_lema", 0, "p"),
    ("VIDYA_SD", "py_vidya_sd", 0, "p"),
    ("ZLDEMA", "py_zldema", 0, "p"),
    ("MAMA", "py_mama", 2, "p"),
    ("MCNMA", "py_mcnma", 0, "p"),
    ("NMA", "py_nma", 0, "p"),
    ("QEMA", "py_qema", 0, "p"),
    ("REMA", "py_rema", 0, "p"),
    ("RGMA", "py_rgma", 0, "p"),
    ("ZLTEMA", "py_zltema", 0, "p"),
    ("EMAMAE", "py_emamae", 2, "p"),
    ("EMARMSE", "py_emarmse", 2, "p"),
    ("HUBER", "py_huber", 2, "p"),
    ("MAPD", "py_mapd", 2, "p"),
    ("MAPE", "py_mape", 2, "p"),
    ("ME", "py_me", 2, "p"),
    ("MPE", "py_mpe", 2, "p"),
    ("MSE", "py_mse", 2, "p"),
    ("MSLE", "py_msle", 2, "p"),
    ("RAE", "py_rae", 2, "p"),
    ("RMSLE", "py_rmsle", 2, "p"),
    ("RSE", "py_rse", 2, "p"),
    ("RSQUARED", "py_rsquared", 2, "p"),
    ("SMAPE", "py_smape", 2, "p"),
    ("ACCEL", "py_accel", 0, "p"),
    ("BETADIST", "py_betadist", 0, "p"),
    ("BINOMDIST", "py_binomdist", 0, "p"),
    ("CWT", "py_cwt", 0, "p"),
    ("DWT", "py_dwt", 0, "p"),
    ("EXP", "py_exp", 0, "p"),
    ("EXPDIST", "py_expdist", 0, "p"),
    ("FDIST", "py_fdist", 0, "p"),
    ("FFT", "py_fft", 0, "p"),
    ("GAMMADIST", "py_gammadist", 0, "p"),
    ("IFFT", "py_ifft", 0, "p"),
    ("JERK", "py_jerk", 0, "p"),
    ("LINEAR", "py_linear", 0, "p"),
    ("LOG", "py_log", 0, "p"),
    ("LOGNORMDIST", "py_lognormdist", 0, "p"),
    ("STANDARDIZE", "py_standardize", 0, "p"),
    ("NORMDIST", "py_normdist", 0, "p"),
    ("POISSONDIST", "py_poissondist", 0, "p"),
    ("RELU", "py_relu", 2, "p"),
    ("SIGMOID", "py_sigmoid", 0, "p"),
    ("SQRT", "py_sqrt", 0, "p"),
    ("TANH", "py_tanh", 0, "p"),
    ("TDIST", "py_tdist", 0, "p"),
    ("WEIBULLDIST", "py_weibulldist", 0, "p"),
    ("BBI", "py_bbi", 0, "p"),
    ("CFO", "py_cfo", 0, "p"),
    ("CRSI_COMP", "py_crsi_comp", 0, "p"),
    ("CTI", "py_cti", 0, "p"),
    ("DECO", "py_deco", 0, "p"),
    ("DOSC", "py_dosc", 0, "p"),
    ("DYMOI", "py_dymoi", 0, "p"),
    ("ER", "py_er", 0, "p"),
    ("FISHER_EMA", "py_fisher_ema", 2, "p"),
    ("INERTIA", "py_inertia", 0, "p"),
    ("KRI", "py_kri", 0, "p"),
    ("LRSI", "py_lrsi", 0, "p"),
    ("STC_COMP", "py_stc_comp", 0, "p"),
    ("BIAS", "py_bias", 0, "p"),
    ("MSTOCH", "py_mstoch", 0, "p"),
    ("PMO", "py_pmo", 2, "p"),
    ("PPO_COMP", "py_ppo_comp", 3, "p"),
    ("PSL", "py_psl", 0, "p"),
    ("QQE", "py_qqe", 2, "p"),
    ("REFLEX", "py_reflex", 0, "p"),
    ("REVERSEEMA", "py_reverseema", 0, "p"),
    ("RSX", "py_rsx", 0, "p"),
    ("SAM", "py_sam", 0, "p"),
    ("TRENDFLEX", "py_trendflex", 0, "p"),
    ("TSI_COMP", "py_tsi_comp", 2, "p"),
    ("VEL", "py_vel", 0, "p"),
    ("CMA", "py_cma", 0, "p"),
    ("ENTROPY", "py_entropy", 0, "p"),
    ("GEOMEAN", "py_geomean", 0, "p"),
    ("HARMEAN", "py_harmean", 0, "p"),
    ("HURST", "py_hurst", 0, "p"),
    ("IQR", "py_iqr", 0, "p"),
    ("JB", "py_jb", 0, "p"),
    ("KURTOSIS", "py_kurtosis", 0, "p"),
    ("MODE_EXACT", "py_mode_exact", 0, "r"),
    ("MEANDEV", "py_meandev", 0, "p"),
    ("PERCENTILE", "py_percentile", 0, "p"),
    ("POLYFIT", "py_polyfit", 0, "p"),
    ("SKEW", "py_skew", 0, "p"),
    ("STDERR", "py_stderr", 0, "p"),
    ("SUM", "py_sum", 0, "p"),
    ("THEIL", "py_theil", 0, "p"),
    ("TRIM", "py_trim", 0, "p"),
    ("WINS", "py_wins", 0, "p"),
    ("ZTEST", "py_ztest", 0, "p"),
    ("AMAT", "py_amat", 2, "p"),
    ("HT_TRENDMODE", "py_ht_trendmode", 0, "p"),
    ("PFE", "py_pfe", 0, "p"),
    ("RAVI", "py_ravi", 0, "p"),
    ("TTM", "py_ttm", 4, "p"),
    ("VHF", "py_vhf", 0, "p"),
    ("BBW", "py_bbw", 0, "p"),
    ("BBWN", "py_bbwn", 0, "p"),
    ("BBWP", "py_bbwp", 0, "p"),
    ("EWMA", "py_ewma", 0, "p"),
    ("HVPOP", "py_hvpop", 0, "p"),
    ("JVOLTY", "py_jvolty", 0, "p"),
    ("JVOLTYN", "py_jvoltyn", 0, "p"),
    ("UIRH", "py_uirh", 0, "p"),
    ("VOV", "py_vov", 0, "p"),
    ("APO", "py_apo", 0, "p"),
    ("CMO", "py_cmo", 0, "p"),
    ("PPO", "py_ppo", 3, "p"),
    ("VIDYA", "py_vidya", 0, "p"),
    ("CCV", "py_ccv", 0, "p"),
    ("CV", "py_cv", 0, "p"),
    ("RV", "py_rv", 0, "p"),
    ("PVO", "py_pvo", 3, "v"),
    ("VO", "py_vo", 2, "v"),
    ("VROC_MODE", "py_vroc_mode", 0, "v"),
    ("VOLOSC", "py_volosc", 0, "v"),
    ("VROC", "py_vroc", 0, "v"),
    ("RVOL", "py_rvol", 0, "v"),
    ("RMA", None, 0, "p"),
    ("T3", None, 0, "p"),
    ("Decycler", None, 0, "p"),
    ("ZScore", None, 0, "p"),
    ("CG", None, 0, "p"),
    ("EBSW", None, 0, "p"),
    ("Butterworth", None, 0, "p"),
    ("Laguerre", None, 0, "p"),
    ("Kalman", None, 0, "p"),
    ("Change", None, 0, "p"),
    ("PercentRank", None, 0, "p"),
    ("MinMax", None, 0, "p"),
    ("Coppock", None, 0, "p"),
    ("FisherTransform", None, 0, "p"),
    ("HV", None, 0, "p"),
    ("UI", None, 0, "p"),
    ("BWMA", None, 0, "p"),
    ("BLMA", None, 0, "p"),
    ("FWMA", None, 0, "p"),
    ("HAMMA", None, 0, "p"),
    ("HANMA", None, 0, "p"),
    ("HEND", None, 0, "p"),
    ("KAISER", None, 0, "p"),
    ("LANCZOS", None, 0, "p"),
    ("LSMA", None, 0, "p"),
    ("PARZEN", None, 0, "p"),
    ("PWMA", None, 0, "p"),
    ("SINEMA", None, 0, "p"),
    ("SP15", None, 0, "p"),
    ("SWMA", None, 0, "p"),
    ("TUKEY", None, 0, "p"),
]

# Classes whose first outputs exist before `initialized` is true (the batch function shows them).
RAW = {"PPO"}

# Parameters for the classes that have no batch twin (they have no defaults).
NOTWIN_ARGS = {
    "RMA": dict(period=14), "T3": dict(period=10, volume_factor=0.7), "Decycler": dict(period=20),
    "ZScore": dict(period=20), "CG": dict(period=10), "EBSW": dict(period=20),
    "Butterworth": dict(period=20), "Laguerre": dict(gamma=0.5), "Kalman": dict(q=0.01, r=0.1),
    "Change": dict(period=5), "PercentRank": dict(period=20), "MinMax": dict(period=20),
    "Coppock": dict(wma_period=10, fast_roc=11, slow_roc=14), "FisherTransform": dict(period=10),
    "HV": dict(period=20, annual_days=252.0), "UI": dict(period=14), "BWMA": dict(period=9, order=2),
    "BLMA": dict(period=9), "FWMA": dict(period=9), "HAMMA": dict(period=9), "HANMA": dict(period=9),
    "HEND": dict(period=9), "KAISER": dict(period=9, beta=5.0), "LANCZOS": dict(period=9),
    "LSMA": dict(period=9), "PARZEN": dict(period=9), "PWMA": dict(period=9), "SINEMA": dict(period=9),
    "SP15": dict(), "SWMA": dict(period=9), "TUKEY": dict(period=9, alpha=0.5),
}

# Extra runs with non-default parameters: (class, batch function, number of outputs, series, kwargs).
EXTRA = [
    ("ER", "py_er", 0, "p", dict(period=7, undefined_value=1.5, partial_window=True)),
    ("ER", "py_er", 0, "p", dict(period=7, partial_window=True)),
    ("RVOL", "py_rvol", 0, "v", dict(period=8, include_current=False)),
    ("CCV", "py_ccv", 0, "p", dict(length=12, method="EMA")),
    ("ABERR", "py_aberr", 3, "p", dict(period=12, ma_type="EMA", multiplier=1.5)),
    ("MAENV", "py_maenv", 3, "p", dict(period=12, percentage=2.0, ma_type="WMA")),
    ("VROC_MODE", "py_vroc_mode", 0, "v", dict(period=6, mode="Percent")),
    ("SAK", "py_sak", 0, "p", dict(filter_type="HP", period=15, n=5, delta=0.2)),
    ("STC_COMP", "py_stc_comp", 0, "p", dict(cycle_length=8, fast_length=12, slow_length=26, smoothing="ema")),
    ("ZLDEMA", "py_zldema", 0, "p", dict(period=5)),
    ("JMA", "py_jma", 0, "p", dict(period=7, phase=20.0, power=0.5)),
    ("HUBER", "py_huber", 2, "p", dict(period=30, delta=0.5)),
]

# Bad option values that must raise ValueError.
BAD_OPTIONS = [
    ("ABERR", dict(ma_type="nope")), ("MAENV", dict(ma_type="nope")), ("CCV", dict(method="nope")),
    ("VROC_MODE", dict(mode="nope")), ("SAK", dict(filter_type="nope")), ("STC_COMP", dict(smoothing="nope")),
    ("ER", dict(undefined_value=NAN)), ("RVOL", dict(period=0)),
]


def make_series():
    rng = np.random.default_rng(12345)
    n = 700
    price = 100.0 + np.cumsum(rng.normal(0.0, 1.0, n)) + 8.0 * np.sin(np.arange(n) / 9.0)
    price = np.abs(price) + 1.0
    volume = np.abs(1000.0 + 300.0 * rng.normal(size=n)) + 10.0
    return {
        "p": [float(x) for x in price],
        "v": [float(x) for x in volume],
        "r": [float(round(x / 4.0)) for x in price],  # many repeated values, for the mode
    }


SER = make_series()


def same(a, b):
    return len(a) == len(b) and all(
        (math.isnan(x) and math.isnan(y)) or abs(x - y) <= 1e-9 * max(1.0, abs(x), abs(y)) for x, y in zip(a, b)
    )


def stream(obj, xs, nout, raw=False):
    """One list per output, NaN where the object is not initialized (unless raw)."""
    cols = [[] for _ in range(max(nout, 1))]
    for x in xs:
        r = obj.update(x)
        vals = r if nout else (r,)
        ok = obj.initialized or raw
        for c, v in zip(cols, vals):
            c.append(v if ok else NAN)
    return cols


def check(cls_name, fn_name, nout, ser, kwargs, tag):
    obj = getattr(ti, cls_name)(**kwargs)
    xs = SER[ser]
    raw = cls_name in RAW
    first = stream(obj, xs, nout, raw)
    assert any(not math.isnan(v) for c in first for v in c), f"{tag}: no finite output"
    if fn_name:
        res = getattr(ti, fn_name)(np.array(xs), **kwargs)
        res = res if nout else (res,)
        assert len(res) == len(first), f"{tag}: {len(res)} batch outputs, {len(first)} streaming"
        for i, (b, s) in enumerate(zip(res, first)):
            assert same(list(b), s), f"{tag}: output {i} differs from {fn_name}"
    assert obj.initialized, f"{tag}: not initialized at the end"
    last = obj.value
    obj.reset()
    assert not obj.initialized, f"{tag}: reset did not clear the state"
    second = stream(obj, xs, nout, raw)
    assert all(same(a, b) for a, b in zip(first, second)), f"{tag}: different numbers after reset"
    assert same([last], [obj.value]), f"{tag}: value differs after replay"


def period_param(cls_name):
    """The first period-like parameter of the class constructor (it must be rejected at 0)."""
    try:
        sig = inspect.signature(getattr(ti, cls_name))
    except (TypeError, ValueError):
        return None
    for name in sig.parameters:
        if name in ("period", "length") or name.endswith("_period") or name.endswith("_length"):
            return name
    return None


FAILS = []


def run(*args):
    try:
        check(*args)
    except (AssertionError, TypeError, ValueError) as e:
        FAILS.append(f"{args[-1]}: {type(e).__name__}: {e}")


def main():
    n = 0
    for cls_name, fn_name, nout, ser in ROWS:
        kwargs = NOTWIN_ARGS.get(cls_name, {}) if fn_name is None else {}
        run(cls_name, fn_name, nout, ser, kwargs, cls_name)
        n += 1
        bad = period_param(cls_name)
        if bad:
            try:
                getattr(ti, cls_name)(**{**kwargs, bad: 0})
            except ValueError:
                pass
            else:
                FAILS.append(f"{cls_name}: {bad}=0 was accepted")
    for cls_name, fn_name, nout, ser, kwargs in EXTRA:
        run(cls_name, fn_name, nout, ser, kwargs, f"{cls_name}{kwargs}")
        n += 1
    for cls_name, kwargs in BAD_OPTIONS:
        try:
            getattr(ti, cls_name)(**kwargs)
        except ValueError:
            pass
        else:
            FAILS.append(f"{cls_name}{kwargs} was accepted")
    # LinReg gives six outputs; four of them have a batch function.
    xs = SER["p"]
    lr = ti.LinReg()
    cols = stream(lr, xs, 6)
    for idx, fn in ((1, "py_linreg_slope"), (2, "py_linreg_intercept"), (3, "py_linreg_angle"), (5, "py_tsf")):
        assert same(list(getattr(ti, fn)(np.array(xs))), cols[idx]), f"LinReg output {idx} differs from {fn}"
    assert same([lr.slope, lr.intercept, lr.angle, lr.tsf], [cols[1][-1], cols[2][-1], cols[3][-1], cols[5][-1]])
    lr.reset()
    assert not lr.initialized
    n += 1
    assert not FAILS, "\n" + "\n".join(FAILS)
    print(f"streams_test: {n} runs")
    print("streams_test: OK")


main()
