//! `catalog()` and parameter sweeps for Python.
//!
//! * `py_sweep(name, data, periods)` runs one single-period indicator over many periods and
//!   returns a 2-D array, in parallel when the crate is built with the `parallel` feature.
//! * `catalog()` lists every indicator function and class of the module, built by
//!   introspection when called, so it can never go stale.
#![allow(clippy::useless_conversion)] // pyo3 macro false positive

use numpy::{PyArray2, PyArrayLike1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyType};

use super::{as_f64, gil_free, ArrayIn};
use crate::core::traits::ValueIndicator;
use crate::core::types::IndicatorResult;
use crate::sweep::sweep_periods;
use crate::{
    Batch, ChandeMomentumOscillator, DoubleExponentialMovingAverage, HullMovingAverage,
    RateOfChange, RunningMovingAverage, TripleExponentialMovingAverage, WeightedMovingAverage,
    ZScore, ZeroLagExponentialMovingAverage, BLMA, ER, FWMA, HAMMA, HANMA, HEND, LANCZOS, LSMA,
    PARZEN, PWMA, SINEMA, SWMA,
};

type SweepFn = fn(&[f64], usize) -> IndicatorResult<Vec<f64>>;

/// Runs a streaming indicator over `data`: NaN until it is initialized, then its value.
fn run_stream<I: ValueIndicator>(mut ind: I, data: &[f64]) -> Vec<f64> {
    data.iter()
        .map(|&v| {
            let x = ind.update_raw(v);
            if ind.initialized() { x } else { f64::NAN }
        })
        .collect()
}

/// Names accepted by `py_sweep`, with the function each one runs for a single period.
/// Each entry gives the same numbers as the matching single-period batch call.
const SWEEPS: &[(&str, SweepFn)] = &[
    ("sma", |d, p| Batch::sma(d, p)),
    ("ema", |d, p| Batch::ema(d, p)),
    ("wma", WeightedMovingAverage::compute_slice),
    ("rma", RunningMovingAverage::compute_slice),
    ("hma", HullMovingAverage::compute_slice),
    ("dema", |d, p| Ok(run_stream(DoubleExponentialMovingAverage::new_checked(p)?, d))),
    ("tema", |d, p| Ok(run_stream(TripleExponentialMovingAverage::new_checked(p)?, d))),
    ("zlema", |d, p| Ok(run_stream(ZeroLagExponentialMovingAverage::new_checked(p)?, d))),
    ("rsi", |d, p| Batch::rsi(d, p)),
    ("roc", RateOfChange::compute_slice),
    ("cmo", ChandeMomentumOscillator::compute_slice),
    ("er", ER::compute_slice),
    ("zscore", ZScore::compute_slice),
    // trix_slice gives all NaN for a bad period; period 0 is rejected before this runs.
    ("trix", |d, p| Ok(crate::oscillators::advanced::trix_slice(d, p))),
    ("blma", BLMA::compute_slice),
    ("hamma", HAMMA::compute_slice),
    ("hanma", HANMA::compute_slice),
    ("hend", HEND::compute_slice),
    ("fwma", FWMA::compute_slice),
    ("lanczos", LANCZOS::compute_slice),
    ("pwma", PWMA::compute_slice),
    ("parzen", PARZEN::compute_slice),
    ("sinema", SINEMA::compute_slice),
    ("swma", SWMA::compute_slice),
    ("lsma", LSMA::compute_slice),
];

fn sweep_names() -> String {
    SWEEPS.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ")
}

/// Runs one single-input, single-output indicator over many periods and returns a 2-D array.
///
/// Row `i` equals the single call of that indicator with the i-th period, bit for bit (NaN
/// positions included). When taflow is built with the `parallel` feature (the default for
/// the published wheels) the periods run on all CPU cores; the numbers are the same either
/// way. Inputs of 20,000 values or more are computed with the GIL released.
///
/// Supported names: sma, ema, wma, rma, hma, dema, tema, zlema, rsi, roc, cmo, er, zscore,
/// trix, and the window averages blma, hamma, hanma, hend, fwma, lanczos, pwma, parzen,
/// sinema, swma, lsma. Each runs with its default options and only the period varies.
///
/// Args:
///     name (str): Indicator name, one of the names above (lower case).
///     data (array-like): Input values (for example close prices).
///     periods (array-like of int): Periods to run, each >= 1. May be empty.
///
/// Returns:
///     numpy.ndarray: Shape (len(periods), len(data)), float64. Row i belongs to the i-th period.
///
/// Raises:
///     ValueError: If `name` is not supported (the message lists the supported names), or a
///         period is below 1, or the indicator rejects a period.
#[pyfunction]
#[pyo3(signature = (name, data, periods))]
pub fn py_sweep<'py>(
    py: Python<'py>,
    name: &str,
    data: ArrayIn<'py>,
    periods: PyArrayLike1<'py, i64, numpy::AllowTypeChange>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let f = SWEEPS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, f)| *f)
        .ok_or_else(|| {
            PyValueError::new_err(format!("unknown sweep name '{name}'; supported: {}", sweep_names()))
        })?;
    let mut ps = Vec::with_capacity(periods.len()?);
    for (i, &p) in periods.as_array().iter().enumerate() {
        if p < 1 {
            return Err(PyValueError::new_err(format!("periods[{i}] = {p}: period must be >= 1")));
        }
        ps.push(p as usize);
    }
    let slice = &*as_f64(&data);
    let n = slice.len();
    let rows = gil_free(py, &[slice], |inp| sweep_periods(inp[0], &ps, f))?;
    let mut flat = Vec::with_capacity(rows.len() * n);
    for r in &rows {
        flat.extend_from_slice(r);
    }
    let arr = numpy::PyArray1::from_vec(py, flat);
    arr.reshape([rows.len(), n])
}

/// Returns the text of the "Returns:" section of a docstring, or "".
fn returns_section(doc: &str) -> String {
    let lines: Vec<&str> = doc.lines().collect();
    let indent = |l: &str| l.len() - l.trim_start().len();
    let Some(start) = lines.iter().position(|l| l.trim() == "Returns:") else {
        return String::new();
    };
    let base = indent(lines[start]);
    let mut parts: Vec<&str> = Vec::new();
    for l in &lines[start + 1..] {
        if l.trim().is_empty() {
            continue;
        }
        if indent(l) <= base {
            break;
        }
        parts.push(l.trim());
    }
    parts.join(" ")
}

fn entry<'py>(
    py: Python<'py>,
    inspect: &Bound<'py, PyModule>,
    name: &str,
    kind: &str,
    obj: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", name)?;
    d.set_item("kind", kind)?;

    let sig = inspect.call_method1("signature", (obj,)).ok();
    let text: String = match obj.getattr("__text_signature__") {
        Ok(t) if !t.is_none() => t.extract()?,
        _ => match &sig {
            Some(s) => s.str()?.extract()?,
            None => String::new(),
        },
    };
    d.set_item("signature", text)?;

    let inputs = PyList::empty(py);
    let params = PyDict::new(py);
    if let Some(sig) = sig {
        let empty = inspect.getattr("Parameter")?.getattr("empty")?;
        for item in sig.getattr("parameters")?.call_method0("items")?.try_iter()? {
            let (pname, p): (String, Bound<'py, PyAny>) = item?.extract()?;
            let default = p.getattr("default")?;
            if default.is(&empty) {
                inputs.append(pname)?;
            } else {
                params.set_item(pname, default)?;
            }
        }
    }
    d.set_item("inputs", inputs)?;
    d.set_item("params", params)?;

    let doc = match obj.getattr("__doc__") {
        Ok(t) if !t.is_none() => inspect.call_method1("cleandoc", (t,))?.extract::<String>()?,
        _ => String::new(),
    };
    let summary = doc.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("");
    d.set_item("summary", summary)?;
    d.set_item("returns", returns_section(&doc))?;
    Ok(d)
}

/// Lists every public indicator function (`py_*`) and class of this module as dicts.
///
/// Built by introspection each time it is called, so it always matches the installed
/// module. It is meant for AI agents and tool registries that need to discover the
/// indicators and how to call them without reading the documentation.
///
/// Each dict has the keys:
///     name (str): Function or class name, for example "py_rsi" or "RSI".
///     kind (str): "function" or "class".
///     signature (str): Text signature, for example "(data, period=14)".
///     inputs (list of str): Parameters without a default (the data inputs for functions,
///         for example data, high, low, close, volume, time).
///     params (dict): Parameter name -> default value, for parameters with a default.
///     summary (str): First line of the docstring.
///     returns (str): Text of the docstring's "Returns:" section, or "".
///
/// Returns:
///     list of dict: One dict per function and class, sorted by name.
#[pyfunction]
#[pyo3(pass_module)]
pub fn catalog<'py>(module: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyList>> {
    let py = module.py();
    let inspect = py.import("inspect")?;
    let out = PyList::empty(py);
    for n in module.dir()?.iter() {
        let name: String = n.extract()?;
        if name.starts_with('_') {
            continue;
        }
        let obj = module.getattr(name.as_str())?;
        let kind = if obj.is_instance_of::<PyType>() {
            "class"
        } else if name.starts_with("py_") && obj.is_callable() {
            "function"
        } else {
            continue;
        };
        out.append(entry(py, &inspect, &name, kind, &obj)?)?;
    }
    Ok(out)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(catalog, m)?)?;
    Ok(())
}
