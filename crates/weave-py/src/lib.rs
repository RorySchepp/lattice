//! `lattice_weave._core`: the Rust core of Lattice Weave for Python, as the
//! one function `call` ([`lattice_weave::api`]). `lattice_weave.core` puts
//! Python functions on top of it.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The core function `name` with a JSON list of arguments; answers in JSON.
/// Releases the GIL. ValueError: what went wrong.
#[pyfunction]
fn call(py: Python<'_>, name: &str, args: &str) -> PyResult<String> {
    py.detach(|| lattice_weave::api::call_text(name, args))
        .map_err(PyValueError::new_err)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(call, m)?)
}
