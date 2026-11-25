//! Streaming Python classes for indicators that only had batch functions.
//!
//! Every class wraps one Rust type that implements `ValueIndicator`. The `stream_class!`
//! macro writes the wrapper: constructor (with the same parameter names and defaults as the
//! matching `py_*` function), `update`, the output getters, `value`, `initialized` and
//! `reset`. The classes are grouped by area, in the same way as the batch functions.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// A Python `ValueError` for a text option that is not one of `allowed`.
pub(crate) fn bad_choice(name: &str, got: &str, allowed: &str) -> PyErr {
    PyValueError::new_err(format!("unknown {name} {got:?}; expected {allowed}"))
}

/// Maps any name to `f64`; used to write the type of a tuple of outputs.
macro_rules! f64_of {
    ($_name:ident) => {
        f64
    };
}

/// Writes a streaming Python class around a `ValueIndicator` type.
///
/// `single` classes return `update_raw` from `update`. `multi [a, b, ..] get [b, ..]`
/// classes return the tuple of the listed methods of the wrapped type, in that order, and get
/// one read-only attribute for each name in `get`.
macro_rules! stream_class {
    (@ret) => { f64 };
    (@ret $($o:ident)+) => { ($(f64_of!($o),)+) };
    (@tuple $s:ident $v:ident) => { $v };
    (@tuple $s:ident $v:ident $($o:ident)+) => {{
        let _ = $v;
        ($($s.inner.$o(),)+)
    }};
    (
        $(#[$meta:meta])*
        $py:ident, $name:tt, $ty:ty;
        ($($arg:ident: $aty:ty $(= $def:tt)?),*) => $ctor:expr;
        single;
    ) => {
        stream_class!(@build [$(#[$meta])*] $py, $name, $ty; ($($arg: $aty $(= $def)?),*) => $ctor; [] []);
    };
    (
        $(#[$meta:meta])*
        $py:ident, $name:tt, $ty:ty;
        ($($arg:ident: $aty:ty $(= $def:tt)?),*) => $ctor:expr;
        multi [$($o:ident),+] get [$($g:ident),*];
    ) => {
        stream_class!(@build [$(#[$meta])*] $py, $name, $ty; ($($arg: $aty $(= $def)?),*) => $ctor;
            [$($o)+] [$($g)*]);
    };
    (@build [$(#[$meta:meta])*] $py:ident, $name:tt, $ty:ty;
        ($($arg:ident: $aty:ty $(= $def:tt)?),*) => $ctor:expr;
        [$($o:ident)*] [$($g:ident)*]) => {
        $(#[$meta])*
        #[pyclass(module = "taflow", name = $name)]
        pub struct $py {
            inner: $ty,
        }

        #[pymethods]
        impl $py {
            #[new]
            #[pyo3(signature = ($($arg $(= $def)?),*))]
            fn new($($arg: $aty),*) -> PyResult<Self> {
                Ok(Self { inner: $ctor? })
            }

            /// Adds one value and returns the current output (NaN during warm-up).
            fn update(&mut self, x: f64) -> stream_class!(@ret $($o)*) {
                let v = ValueIndicator::update_raw(&mut self.inner, x);
                stream_class!(@tuple self v $($o)*)
            }

            /// The main output (NaN until the warm-up is over).
            #[getter]
            fn value(&self) -> f64 {
                ValueIndicator::value(&self.inner)
            }

            $(
                #[getter]
                fn $g(&self) -> f64 {
                    self.inner.$g()
                }
            )*

            /// True once the indicator has enough input to give a value.
            #[getter]
            fn initialized(&self) -> bool {
                Indicator::initialized(&self.inner)
            }

            /// Clears all state, as if the object was new.
            fn reset(&mut self) {
                Indicator::reset(&mut self.inner);
            }
        }
    };
}

mod basic;
mod channels;
mod cycles;
mod filters1;
mod filters2;
mod fir_ma;
mod iir_ma;
mod iir_ma2;
mod metrics;
mod notwin;
mod numerics1;
mod numerics2;
mod oscillators1;
mod oscillators2;
mod statistics1;
mod statistics2;
mod trend;
mod volatility;
mod volume;

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    basic::register(m)?;
    channels::register(m)?;
    cycles::register(m)?;
    filters1::register(m)?;
    filters2::register(m)?;
    fir_ma::register(m)?;
    iir_ma::register(m)?;
    iir_ma2::register(m)?;
    metrics::register(m)?;
    notwin::register(m)?;
    numerics1::register(m)?;
    numerics2::register(m)?;
    oscillators1::register(m)?;
    oscillators2::register(m)?;
    statistics1::register(m)?;
    statistics2::register(m)?;
    trend::register(m)?;
    volatility::register(m)?;
    volume::register(m)?;
    Ok(())
}
