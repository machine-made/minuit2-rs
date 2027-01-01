// SPDX-License-Identifier: LGPL-2.1-or-later
//! Python bindings for fits, parameter views, uncertainty estimates, and objective grids.
//!
//! In Python, create `Minuit` from a callable, then call `migrad()` and inspect `valid`.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{
    PyIndexError, PyKeyError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::collections::{HashMap, HashSet};

use crate::application::default_max_fcn;
use crate::{FCN, FunctionMinimum, MnContours, MnHesse, MnMigrad, MnMinos, MnSimplex};

// Aliases for the numpy array handles returned by the scan/profile/contour
// methods (keeps their signatures readable and clippy::type_complexity quiet).
type Arr1f<'py> = Bound<'py, PyArray1<f64>>;
type Arr1b<'py> = Bound<'py, PyArray1<bool>>;
type Arr2f<'py> = Bound<'py, PyArray2<f64>>;

mod callbacks;
use callbacks::{Callback, PythonFCN};

// ============================================================================
// Minuit Class
// ============================================================================

#[expect(
    clippy::struct_excessive_bools,
    reason = "the public signature stays as it is"
)]
struct StoredMError {
    name: String,
    lower: f64,
    upper: f64,
    is_valid: bool,
    lower_valid: bool,
    upper_valid: bool,
    at_lower_limit: bool,
    at_upper_limit: bool,
    at_lower_max_fcn: bool,
    at_upper_max_fcn: bool,
    lower_new_min: bool,
    upper_new_min: bool,
    nfcn: usize,
    min: f64,
}

/// Fit value, objective distance, call count, and validity flags exposed to Python.
#[pyclass(frozen)]
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the public signature stays as it is"
)]
struct FMin {
    fval: f64,
    #[pyo3(get)]
    ngrad: usize,
    #[pyo3(get)]
    ng2: usize,
    #[pyo3(get)]
    nhessian: usize,
    #[pyo3(get)]
    ndof: f64,
    edm: f64,
    nfcn: usize,
    errordef: f64,
    is_valid: bool,
    has_valid_parameters: bool,
    has_covariance: bool,
    has_made_posdef_covar: bool,
    is_above_max_edm: bool,
    has_reached_call_limit: bool,
}

#[pymethods]
impl FMin {
    /// Chi-square per degree of freedom for binned objectives.
    #[getter]
    fn reduced_chi2(&self) -> f64 {
        if self.ndof.is_finite() && self.ndof > 0.0 && self.errordef.to_bits() == 1.0_f64.to_bits()
        {
            self.fval / self.ndof
        } else {
            f64::NAN
        }
    }

    /// Return the objective value of the last minimum.
    #[getter]
    fn fval(&self) -> f64 {
        self.fval
    }

    /// Return the estimated distance to the minimum in objective units.
    #[getter]
    fn edm(&self) -> f64 {
        self.edm
    }

    /// Return the number of objective evaluations.
    #[getter]
    fn nfcn(&self) -> usize {
        self.nfcn
    }

    /// Return the objective change defining an uncertainty interval.
    #[getter]
    fn errordef(&self) -> f64 {
        self.errordef
    }

    /// Return the validity flag.
    #[getter]
    fn is_valid(&self) -> bool {
        self.is_valid
    }

    /// Return the parameter validity flag.
    #[getter]
    fn has_valid_parameters(&self) -> bool {
        self.has_valid_parameters
    }

    /// Return the covariance availability flag.
    #[getter]
    fn has_covariance(&self) -> bool {
        self.has_covariance
    }

    /// Return the positive definite correction flag.
    #[getter]
    fn has_made_posdef_covar(&self) -> bool {
        self.has_made_posdef_covar
    }

    /// Return the flag indicating an excessive estimated distance to the minimum.
    #[getter]
    fn is_above_max_edm(&self) -> bool {
        self.is_above_max_edm
    }

    /// Return the call limit flag.
    #[getter]
    fn has_reached_call_limit(&self) -> bool {
        self.has_reached_call_limit
    }
}

impl FMin {
    /// Read the counts and the degrees of freedom once, when the result is ready.
    ///
    /// The free parameters are those of the result, because a flag can change before Hesse.
    #[expect(
        clippy::cast_precision_loss,
        reason = "the number of Python parameters fits in 53 bits"
    )]
    fn from_minimum(m: &FunctionMinimum, fit: &Minuit, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            ngrad: fit.get_ngrad(),
            ng2: fit.get_ng2(),
            nhessian: fit.get_nhessian(),
            ndof: data_count(fit.fcn.bind(py))? - m.n_variable_params() as f64,
            fval: m.fval(),
            edm: m.edm(),
            nfcn: m.nfcn(),
            errordef: m.up(),
            is_valid: m.is_valid(),
            has_valid_parameters: m.has_valid_parameters(),
            has_covariance: m.user_state().covariance().is_some(),
            has_made_posdef_covar: m.has_made_pos_def_covar(),
            is_above_max_edm: m.is_above_max_edm(),
            has_reached_call_limit: m.reached_call_limit(),
        })
    }
}

/// Asymmetric parameter errors and crossing validity flags exposed to Python.
#[pyclass(frozen)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the public signature stays as it is"
)]
struct MError {
    name: String,
    lower: f64,
    upper: f64,
    is_valid: bool,
    lower_valid: bool,
    upper_valid: bool,
    at_lower_limit: bool,
    at_upper_limit: bool,
    at_lower_max_fcn: bool,
    at_upper_max_fcn: bool,
    lower_new_min: bool,
    upper_new_min: bool,
    nfcn: usize,
    min: f64,
}

#[pymethods]
impl MError {
    /// Return the parameter name.
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// Return the negative asymmetric error.
    #[getter]
    fn lower(&self) -> f64 {
        self.lower
    }

    /// Return the positive asymmetric error.
    #[getter]
    fn upper(&self) -> f64 {
        self.upper
    }

    /// Return the validity flag.
    #[getter]
    fn is_valid(&self) -> bool {
        self.is_valid
    }

    /// Return the lower crossing validity flag.
    #[getter]
    fn lower_valid(&self) -> bool {
        self.lower_valid
    }

    /// Return the upper crossing validity flag.
    #[getter]
    fn upper_valid(&self) -> bool {
        self.upper_valid
    }

    /// Return the lower bound crossing flag.
    #[getter]
    fn at_lower_limit(&self) -> bool {
        self.at_lower_limit
    }

    /// Return the upper bound crossing flag.
    #[getter]
    fn at_upper_limit(&self) -> bool {
        self.at_upper_limit
    }

    /// Return the lower crossing call limit flag.
    #[getter]
    fn at_lower_max_fcn(&self) -> bool {
        self.at_lower_max_fcn
    }

    /// Return the upper crossing call limit flag.
    #[getter]
    fn at_upper_max_fcn(&self) -> bool {
        self.at_upper_max_fcn
    }

    /// Return the flag indicating a new minimum in the lower search.
    #[getter]
    fn lower_new_min(&self) -> bool {
        self.lower_new_min
    }

    /// Return the flag indicating a new minimum in the upper search.
    #[getter]
    fn upper_new_min(&self) -> bool {
        self.upper_new_min
    }

    /// Return the number of objective evaluations.
    #[getter]
    fn nfcn(&self) -> usize {
        self.nfcn
    }

    /// Return the parameter value at the original minimum.
    #[getter]
    fn min(&self) -> f64 {
        self.min
    }
}

impl MError {
    fn from_stored(s: &StoredMError) -> Self {
        Self {
            name: s.name.clone(),
            lower: s.lower,
            upper: s.upper,
            is_valid: s.is_valid,
            lower_valid: s.lower_valid,
            upper_valid: s.upper_valid,
            at_lower_limit: s.at_lower_limit,
            at_upper_limit: s.at_upper_limit,
            at_lower_max_fcn: s.at_lower_max_fcn,
            at_upper_max_fcn: s.at_upper_max_fcn,
            lower_new_min: s.lower_new_min,
            upper_new_min: s.upper_new_min,
            nfcn: s.nfcn,
            min: s.min,
        }
    }
}

/// Snapshot of one external parameter and its bounds.
#[pyclass(frozen)]
struct Param {
    number: usize,
    name: String,
    value: f64,
    error: f64,
    is_fixed: bool,
    lower_limit: Option<f64>,
    upper_limit: Option<f64>,
    has_limits: bool,
}

#[pymethods]
impl Param {
    /// Return the external parameter index.
    #[getter]
    fn number(&self) -> usize {
        self.number
    }

    /// Return the parameter name.
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// Return the external parameter value.
    #[getter]
    fn value(&self) -> f64 {
        self.value
    }

    /// Return the external parameter error.
    #[getter]
    fn error(&self) -> f64 {
        self.error
    }

    /// Return the fixed parameter flag.
    #[getter]
    fn is_fixed(&self) -> bool {
        self.is_fixed
    }

    /// Return the lower external bound when set.
    #[getter]
    fn lower_limit(&self) -> Option<f64> {
        self.lower_limit
    }

    /// Return the upper external bound when set.
    #[getter]
    fn upper_limit(&self) -> Option<f64> {
        self.upper_limit
    }

    /// Return the flag indicating that at least one bound is set.
    #[getter]
    fn has_limits(&self) -> bool {
        self.has_limits
    }
}

// ============================================================================
// Parameter views (iminuit-style indexable, mutable, persisting accessors)
// ============================================================================

/// Map a non-finite limit (±inf) or `None` to `None` (= unbounded that side).
fn finite_or_none(v: Option<f64>) -> Option<f64> {
    match v {
        Some(x) if x.is_finite() => Some(x),
        _ => None,
    }
}

/// Resolve an int (incl. negative) or str key to a parameter name.
fn resolve_param_name(names: &[String], key: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(i) = key.extract::<isize>() {
        let position = if i < 0 {
            names.len().checked_sub(i.unsigned_abs())
        } else {
            Some(i.unsigned_abs())
        };
        position
            .and_then(|position| names.get(position))
            .cloned()
            .ok_or_else(|| PyIndexError::new_err("parameter index out of range"))
    } else if let Ok(s) = key.extract::<String>() {
        if names.iter().any(|x| x == &s) {
            Ok(s)
        } else {
            Err(PyKeyError::new_err(s))
        }
    } else {
        Err(PyTypeError::new_err("parameter key must be int or str"))
    }
}

fn list_iter(list: Bound<'_, PyList>) -> PyResult<Py<PyAny>> {
    Ok(list.into_any().try_iter()?.into_any().unbind())
}

fn view_array<'py>(
    py: Python<'py>,
    values: Vec<f64>,
    dtype: Option<&Bound<'py, PyAny>>,
    copy: Option<bool>,
) -> PyResult<Bound<'py, PyAny>> {
    if copy == Some(false) {
        return Err(PyValueError::new_err("a parameter view needs a copy"));
    }
    let array = values.into_pyarray(py);
    if let Some(dtype) = dtype {
        array.call_method1("astype", (dtype,))
    } else {
        Ok(array.into_any())
    }
}

/// Mutable parameter values accessed by name or index in Python.
#[pyclass]
struct ValueView {
    owner: Py<Minuit>,
}

#[pymethods]
#[expect(
    clippy::needless_pass_by_value,
    reason = "the public signature stays as it is"
)]
impl ValueView {
    /// Return values in external order for `NumPy`.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let fit = self.owner.borrow(py);
        let values = fit
            .names
            .iter()
            .filter_map(|name| fit.values.get(name).copied())
            .collect();
        view_array(py, values, dtype, copy)
    }

    /// Read a parameter entry by name or index.
    fn __getitem__(&self, py: Python<'_>, key: Bound<'_, PyAny>) -> PyResult<f64> {
        let m = self.owner.borrow(py);
        let name = resolve_param_name(&m.names, &key)?;
        Ok(*m.values.get(&name).unwrap_or(&0.0))
    }
    /// Write a parameter entry by name or index.
    fn __setitem__(&self, py: Python<'_>, key: Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let mut m = self.owner.borrow_mut(py);
        let name = resolve_param_name(&m.names, &key)?;
        m.values.insert(name, value);
        Ok(())
    }
    /// Return the number of parameter entries.
    fn __len__(&self, py: Python<'_>) -> usize {
        self.owner.borrow(py).names.len()
    }
    /// Iterate over parameter entries in external order.
    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let m = self.owner.borrow(py);
        let vals: Vec<f64> = m
            .names
            .iter()
            .map(|n| *m.values.get(n).unwrap_or(&0.0))
            .collect();
        list_iter(PyList::new(py, vals)?)
    }
    /// Copy the parameter entries into a Python dictionary.
    fn to_dict(&self, py: Python<'_>) -> HashMap<String, f64> {
        let m = self.owner.borrow(py);
        m.names
            .iter()
            .map(|n| (n.clone(), *m.values.get(n).unwrap_or(&0.0)))
            .collect()
    }
    /// Return a string representation of the parameter entries.
    fn __repr__(&self, py: Python<'_>) -> String {
        format!("<ValueView {:?}>", self.to_dict(py))
    }
}

/// Mutable parameter errors accessed by name or index in Python.
#[pyclass]
struct ErrorView {
    owner: Py<Minuit>,
}

#[pymethods]
#[expect(
    clippy::needless_pass_by_value,
    reason = "the public signature stays as it is"
)]
impl ErrorView {
    /// Return errors in external order for `NumPy`.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let fit = self.owner.borrow(py);
        let values = fit
            .names
            .iter()
            .filter_map(|name| fit.errors.get(name).copied())
            .collect();
        view_array(py, values, dtype, copy)
    }

    /// Read a parameter entry by name or index.
    fn __getitem__(&self, py: Python<'_>, key: Bound<'_, PyAny>) -> PyResult<f64> {
        let m = self.owner.borrow(py);
        let name = resolve_param_name(&m.names, &key)?;
        Ok(*m.errors.get(&name).unwrap_or(&0.1))
    }
    /// Write a parameter entry by name or index.
    fn __setitem__(&self, py: Python<'_>, key: Bound<'_, PyAny>, value: f64) -> PyResult<()> {
        let mut m = self.owner.borrow_mut(py);
        let name = resolve_param_name(&m.names, &key)?;
        m.errors.insert(name, value);
        Ok(())
    }
    /// Return the number of parameter entries.
    fn __len__(&self, py: Python<'_>) -> usize {
        self.owner.borrow(py).names.len()
    }
    /// Iterate over parameter entries in external order.
    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let m = self.owner.borrow(py);
        let vals: Vec<f64> = m
            .names
            .iter()
            .map(|n| *m.errors.get(n).unwrap_or(&0.1))
            .collect();
        list_iter(PyList::new(py, vals)?)
    }
    /// Copy the parameter entries into a Python dictionary.
    fn to_dict(&self, py: Python<'_>) -> HashMap<String, f64> {
        let m = self.owner.borrow(py);
        m.names
            .iter()
            .map(|n| (n.clone(), *m.errors.get(n).unwrap_or(&0.1)))
            .collect()
    }
    /// Return a string representation of the parameter entries.
    fn __repr__(&self, py: Python<'_>) -> String {
        format!("<ErrorView {:?}>", self.to_dict(py))
    }
}

/// Mutable fixed parameter flags accessed by name or index in Python.
#[pyclass]
struct FixedView {
    owner: Py<Minuit>,
}

#[pymethods]
#[expect(
    clippy::needless_pass_by_value,
    reason = "the public signature stays as it is"
)]
impl FixedView {
    /// Read a parameter entry by name or index.
    fn __getitem__(&self, py: Python<'_>, key: Bound<'_, PyAny>) -> PyResult<bool> {
        let m = self.owner.borrow(py);
        let name = resolve_param_name(&m.names, &key)?;
        Ok(m.fixed.contains(&name))
    }
    /// Write a parameter entry by name or index.
    fn __setitem__(&self, py: Python<'_>, key: Bound<'_, PyAny>, value: bool) -> PyResult<()> {
        let mut m = self.owner.borrow_mut(py);
        let name = resolve_param_name(&m.names, &key)?;
        if value {
            m.fixed.insert(name);
        } else {
            m.fixed.remove(&name);
        }
        Ok(())
    }
    /// Return the number of parameter entries.
    fn __len__(&self, py: Python<'_>) -> usize {
        self.owner.borrow(py).names.len()
    }
    /// Iterate over parameter entries in external order.
    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let m = self.owner.borrow(py);
        let vals: Vec<bool> = m.names.iter().map(|n| m.fixed.contains(n)).collect();
        list_iter(PyList::new(py, vals)?)
    }
    /// Copy the parameter entries into a Python dictionary.
    fn to_dict(&self, py: Python<'_>) -> HashMap<String, bool> {
        let m = self.owner.borrow(py);
        m.names
            .iter()
            .map(|n| (n.clone(), m.fixed.contains(n)))
            .collect()
    }
    /// Return a string representation of the parameter entries.
    fn __repr__(&self, py: Python<'_>) -> String {
        format!("<FixedView {:?}>", self.to_dict(py))
    }
}

/// Mutable external parameter bounds accessed by name or index in Python.
#[pyclass]
struct LimitView {
    owner: Py<Minuit>,
}

impl LimitView {
    fn pair(m: &Minuit, name: &str) -> (f64, f64) {
        match m.limits.get(name) {
            Some((lo, hi)) => (lo.unwrap_or(f64::NEG_INFINITY), hi.unwrap_or(f64::INFINITY)),
            None => (f64::NEG_INFINITY, f64::INFINITY),
        }
    }
}

#[pymethods]
#[expect(
    clippy::needless_pass_by_value,
    reason = "the public signature stays as it is"
)]
impl LimitView {
    /// Read a parameter entry by name or index.
    fn __getitem__(&self, py: Python<'_>, key: Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
        let m = self.owner.borrow(py);
        let name = resolve_param_name(&m.names, &key)?;
        Ok(Self::pair(&m, &name))
    }
    /// Write a parameter entry by name or index.
    fn __setitem__(
        &self,
        py: Python<'_>,
        key: Bound<'_, PyAny>,
        value: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let (lo, hi) = if value.is_none() {
            (None, None)
        } else {
            let (l, u): (Option<f64>, Option<f64>) = value.extract()?;
            (finite_or_none(l), finite_or_none(u))
        };
        let mut m = self.owner.borrow_mut(py);
        let name = resolve_param_name(&m.names, &key)?;
        if lo.is_none() && hi.is_none() {
            m.limits.remove(&name);
        } else {
            m.limits.insert(name, (lo, hi));
        }
        Ok(())
    }
    /// Return the number of parameter entries.
    fn __len__(&self, py: Python<'_>) -> usize {
        self.owner.borrow(py).names.len()
    }
    /// Iterate over parameter entries in external order.
    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let m = self.owner.borrow(py);
        let vals: Vec<(f64, f64)> = m.names.iter().map(|n| Self::pair(&m, n)).collect();
        list_iter(PyList::new(py, vals)?)
    }
    /// Copy the parameter entries into a Python dictionary.
    fn to_dict(&self, py: Python<'_>) -> HashMap<String, (f64, f64)> {
        let m = self.owner.borrow(py);
        m.names
            .iter()
            .map(|n| (n.clone(), Self::pair(&m, n)))
            .collect()
    }
    /// Return a string representation of the parameter entries.
    fn __repr__(&self, py: Python<'_>) -> String {
        format!("<LimitView {:?}>", self.to_dict(py))
    }
}

/// Read the data count of the objective. It is NaN if the objective has none.
fn data_count(fcn: &Bound<'_, PyAny>) -> PyResult<f64> {
    fcn.getattr_opt("ndata")?
        .filter(|value| !value.is_none())
        .map_or(Ok(f64::NAN), |value| value.extract())
}

/// Python interface for configuring fits, running minimizers, and estimating uncertainties.
#[pyclass(name = "Minuit")]
struct Minuit {
    fcn: Py<PyAny>,
    grad: Callback,
    g2: Callback,
    hessian: Callback,
    names: Vec<String>,
    values: HashMap<String, f64>,
    errors: HashMap<String, f64>,
    limits: HashMap<String, (Option<f64>, Option<f64>)>,
    fixed: HashSet<String>,
    last_minimum: Option<FunctionMinimum>,
    strategy: u32,
    tolerance: f64,
    max_calls: Option<usize>,
    errordef: f64,
    merrors: HashMap<String, StoredMError>,
    init_values: HashMap<String, f64>,
    init_errors: HashMap<String, f64>,
    init_fixed: HashSet<String>,
    init_limits: HashMap<String, (Option<f64>, Option<f64>)>,
    /// Statistics of the last result, as they were when it was stored.
    fmin: Option<FMin>,
}

#[pymethods]
impl Minuit {
    /// Objective error definition for a chi-square function.
    #[classattr]
    const LEAST_SQUARES: f64 = 1.0;
    /// Objective error definition for a negative log likelihood.
    #[classattr]
    const LIKELIHOOD: f64 = 0.5;

    /// Create a fit from a Python callable and initial parameter values.
    ///
    /// Optional grad, g2 and hessian keywords accept callbacks, True to require
    /// the matching method, None to detect it, or False to disable it. Declared
    /// parameter names take precedence. Second derivatives require a gradient.
    #[new]
    #[pyo3(signature = (fcn, *args, name=None, **kwds))]
    fn new(
        py: Python<'_>,
        fcn: Py<PyAny>,
        args: Vec<f64>,
        name: Option<Vec<String>>,
        kwds: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let resolved = py
            .import("minuit2._callbacks")?
            .getattr("resolve")?
            .call1((&fcn, name, kwds))?;
        let names = resolved.get_item(0)?.extract::<Vec<String>>()?;
        let values_by_name = resolved.get_item(1)?;
        let kwds = values_by_name.cast::<PyDict>()?;
        let grad = Callback::new(resolved.get_item(2)?.extract()?);
        let g2 = Callback::new(resolved.get_item(3)?.extract()?);
        let hessian = Callback::new(resolved.get_item(4)?.extract()?);
        // Refuse an unusable data count here. A fit reads the current one again.
        data_count(fcn.bind(py))?;
        let mut values = HashMap::new();
        let mut errors = HashMap::new();
        let fixed = HashSet::new();
        let limits = HashMap::new();

        for name in &names {
            values.insert(name.clone(), 0.0);
            errors.insert(name.clone(), 0.1);
        }

        if args.len() > names.len() {
            return Err(PyValueError::new_err("too many positional arguments"));
        }
        for (name, val) in names.iter().zip(args) {
            values.insert(name.clone(), val);
        }

        for (name, value) in kwds.iter() {
            let name_str = name.extract::<String>()?;
            if !values.contains_key(&name_str) {
                return Err(PyValueError::new_err(format!(
                    "unknown parameter: {name_str}"
                )));
            }
            let val = value.extract::<f64>()?;
            values.insert(name_str, val);
        }

        let init_values = values.clone();
        let init_errors = errors.clone();
        let init_fixed = fixed.clone();
        let init_limits = limits.clone();

        Ok(Minuit {
            fcn,
            grad,
            g2,
            hessian,
            names,
            values,
            errors,
            limits,
            fixed,
            last_minimum: None,
            strategy: 1,
            tolerance: 0.1,
            max_calls: None,
            errordef: 1.0,
            merrors: HashMap::new(),
            init_values,
            init_errors,
            init_fixed,
            init_limits,
            fmin: None,
        })
    }

    /// Return the objective change defining an uncertainty interval.
    #[getter]
    fn get_errordef(&self) -> f64 {
        self.errordef
    }

    /// Set the objective change defining an uncertainty interval.
    #[setter]
    fn set_errordef(&mut self, v: f64) {
        self.errordef = v;
    }

    /// Return the derivative refinement strategy level.
    #[getter]
    fn get_strategy(&self) -> u32 {
        self.strategy
    }

    /// Set the derivative refinement strategy level.
    #[setter]
    fn set_strategy(&mut self, v: u32) -> PyResult<()> {
        if v > 2 {
            return Err(PyValueError::new_err("strategy must be 0, 1, or 2"));
        }
        self.strategy = v;
        Ok(())
    }

    /// Return the minimization tolerance relative to the objective error definition.
    #[getter]
    fn get_tol(&self) -> f64 {
        self.tolerance
    }

    /// Set the minimization tolerance relative to the objective error definition.
    #[setter]
    fn set_tol(&mut self, v: f64) {
        self.tolerance = v;
    }

    /// Return the mutable view of external parameter values.
    #[getter]
    fn get_values(slf: Bound<'_, Self>) -> ValueView {
        ValueView {
            owner: slf.unbind(),
        }
    }

    /// Set the external parameter values.
    #[setter]
    fn set_values(&mut self, values: HashMap<String, f64>) {
        for (k, v) in values {
            if self.values.contains_key(&k) {
                self.values.insert(k, v);
            }
        }
    }

    /// Return the mutable view of external parameter errors.
    #[getter]
    fn get_errors(slf: Bound<'_, Self>) -> ErrorView {
        ErrorView {
            owner: slf.unbind(),
        }
    }

    /// Set the external parameter errors.
    #[setter]
    fn set_errors(&mut self, errors: HashMap<String, f64>) {
        for (k, v) in errors {
            if self.errors.contains_key(&k) {
                self.errors.insert(k, v);
            }
        }
    }

    /// Return the mutable view of external parameter bounds.
    #[getter]
    fn get_limits(slf: Bound<'_, Self>) -> LimitView {
        LimitView {
            owner: slf.unbind(),
        }
    }

    /// Set the external parameter bounds.
    #[setter]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the public signature stays as it is"
    )]
    fn set_limits(&mut self, limits: Bound<'_, PyDict>) -> PyResult<()> {
        for (key, value) in limits.iter() {
            let name = key.extract::<String>()?;
            if !self.names.contains(&name) {
                continue;
            }
            if value.is_none() {
                self.limits.remove(&name);
            } else if let Ok(tuple) = value.cast::<PyTuple>()
                && tuple.len() == 2
            {
                let l = finite_or_none(tuple.get_item(0)?.extract::<Option<f64>>()?);
                let u = finite_or_none(tuple.get_item(1)?.extract::<Option<f64>>()?);
                if l.is_none() && u.is_none() {
                    self.limits.remove(&name);
                } else {
                    self.limits.insert(name, (l, u));
                }
            }
        }
        Ok(())
    }

    /// Return the mutable view of fixed parameter flags.
    #[getter]
    fn get_fixed(slf: Bound<'_, Self>) -> FixedView {
        FixedView {
            owner: slf.unbind(),
        }
    }

    /// Set the fixed parameter flags.
    #[setter]
    fn set_fixed(&mut self, fixed: Vec<String>) {
        self.fixed.clear();
        for name in fixed {
            if self.names.contains(&name) {
                self.fixed.insert(name);
            }
        }
    }

    /// Return the objective value of the last minimum.
    #[getter]
    fn get_fval(&self) -> Option<f64> {
        self.fmin.as_ref().map(|m| m.fval)
    }

    /// Return the validity flag of the last minimum.
    #[getter]
    fn get_valid(&self) -> Option<bool> {
        self.fmin.as_ref().map(|m| m.is_valid)
    }

    /// Return the external covariance matrix when available.
    #[getter]
    fn get_covariance(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if let Some(min) = &self.last_minimum
            && let Some(cov) = min.user_state().covariance()
        {
            let n = cov.nrow();
            let trafo = min.seed().trafo();
            let mut matrix = Vec::with_capacity(n);
            let mut names = Vec::with_capacity(n);
            for r in 0..n {
                let ext = trafo.ext_of_int(r);
                names.push(trafo.parameter(ext).name());
                matrix.push((0..n).map(|c| cov.get(r, c)).collect::<Vec<_>>());
            }
            let class = py.import("minuit2._callbacks")?.getattr("Covariance")?;
            return Ok(Some(class.call1((matrix, names))?.unbind()));
        }
        Ok(None)
    }

    /// Return the dimensionless global correlation coefficients when available.
    #[getter]
    fn get_global_cc(&self) -> Option<Vec<f64>> {
        self.last_minimum
            .as_ref()
            .and_then(|m| m.user_state().global_cc())
            .map(<[f64]>::to_vec)
    }

    /// Return the last minimum statistics and validity flags.
    #[getter]
    fn get_fmin(&self) -> Option<FMin> {
        self.fmin.clone()
    }

    /// Return the parameter snapshots in external order.
    #[getter]
    fn get_params(&self) -> Vec<Param> {
        self.names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let value = *self.values.get(name).unwrap_or(&0.0);
                let error = *self.errors.get(name).unwrap_or(&0.1);
                let is_fixed = self.fixed.contains(name);
                let (lower_limit, upper_limit) =
                    self.limits.get(name).copied().unwrap_or((None, None));
                let has_limits = lower_limit.is_some() || upper_limit.is_some();
                Param {
                    number: i,
                    name: name.clone(),
                    value,
                    error,
                    is_fixed,
                    lower_limit,
                    upper_limit,
                    has_limits,
                }
            })
            .collect()
    }

    /// Return the stored asymmetric errors by parameter name.
    #[getter]
    fn get_merrors(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let dict = PyDict::new(py);
        for (k, v) in &self.merrors {
            dict.set_item(k, Py::new(py, MError::from_stored(v))?)?;
        }
        Ok(dict.into())
    }

    /// Return the number of objective evaluations.
    #[getter]
    fn get_nfcn(&self) -> usize {
        self.fmin.as_ref().map_or(0, |m| m.nfcn)
    }

    /// Return the number of analytical gradient evaluations since reset.
    #[getter]
    fn get_ngrad(&self) -> usize {
        self.grad.count()
    }

    /// Return the number of diagonal curvature evaluations since reset.
    #[getter]
    fn get_ng2(&self) -> usize {
        self.g2.count()
    }

    /// Return the number of full Hessian evaluations since reset.
    #[getter]
    fn get_nhessian(&self) -> usize {
        self.hessian.count()
    }

    /// Return the current number of data points less the number of free parameters.
    #[getter]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the number of Python parameters fits in 53 bits"
    )]
    fn get_ndof(&self, py: Python<'_>) -> PyResult<f64> {
        Ok(data_count(self.fcn.bind(py))? - self.get_nfit() as f64)
    }

    /// Return the number of parameters.
    #[getter]
    fn get_npar(&self) -> usize {
        self.names.len()
    }

    /// Return the number of parameters that are not fixed.
    #[getter]
    fn get_nfit(&self) -> usize {
        self.names
            .iter()
            .filter(|n| !self.fixed.contains(*n))
            .count()
    }

    /// Return the parameter names in external order.
    #[getter]
    fn get_parameters(&self) -> Vec<String> {
        self.names.clone()
    }

    /// Return the flag indicating a valid minimum without a positive definite correction.
    #[getter]
    fn get_accurate(&self) -> Option<bool> {
        self.last_minimum
            .as_ref()
            .map(|m| m.is_valid() && !m.has_made_pos_def_covar())
    }

    /// Restore initial values, errors, bounds, and fixed flags; clear stored results.
    fn reset(mut slf: PyRefMut<'_, Self>) -> Py<Minuit> {
        let state = &mut *slf;
        state.grad.reset();
        state.g2.reset();
        state.hessian.reset();
        state.values.clone_from(&state.init_values);
        state.errors.clone_from(&state.init_errors);
        state.fixed.clone_from(&state.init_fixed);
        state.limits.clone_from(&state.init_limits);
        slf.last_minimum = None;
        slf.fmin = None;
        slf.merrors.clear();
        slf.into()
    }

    /// Set parameter values and fix those parameters.
    #[pyo3(signature = (key, value))]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the public signature stays as it is"
    )]
    fn fixto(
        mut slf: PyRefMut<'_, Self>,
        key: Bound<'_, PyAny>,
        value: f64,
    ) -> PyResult<Py<Minuit>> {
        let name: String = if let Ok(idx) = key.extract::<usize>() {
            slf.names
                .get(idx)
                .ok_or_else(|| {
                    PyValueError::new_err(format!("parameter index {idx} out of range"))
                })?
                .clone()
        } else {
            let s = key.extract::<String>()?;
            if !slf.names.contains(&s) {
                return Err(PyValueError::new_err(format!("unknown parameter: {s}")));
            }
            s
        };
        slf.values.insert(name.clone(), value);
        slf.fixed.insert(name);
        Ok(slf.into())
    }

    /// Run a single Migrad pass and store values, errors, and minimum flags.
    #[pyo3(signature = (*, iterate=1, use_simplex=false))]
    fn migrad(
        mut slf: PyRefMut<'_, Self>,
        py: Python<'_>,
        iterate: usize,
        use_simplex: bool,
    ) -> PyResult<Py<Minuit>> {
        if iterate != 1 || use_simplex {
            return Err(PyNotImplementedError::new_err(
                "only iterate=1, use_simplex=False is supported",
            ));
        }
        let fcn = PythonFCN::new(&slf, py);
        let result = fcn.minimize(&slf.build_migrad());
        fcn.finish()?;
        let fmin = FMin::from_minimum(&result, &slf, py)?;
        slf.merrors.clear();
        slf.store_result(result, fmin);
        Ok(slf.into())
    }

    /// Run Nelder–Mead and store values, errors, and minimum flags.
    fn simplex(mut slf: PyRefMut<'_, Self>, py: Python<'_>) -> PyResult<Py<Minuit>> {
        {
            let fcn = PythonFCN::new(&slf, py);
            let result = slf.build_simplex().minimize(&fcn);
            fcn.finish()?;
            let fmin = FMin::from_minimum(&result, &slf, py)?;
            slf.merrors.clear();
            slf.store_result(result, fmin);
        }
        Ok(slf.into())
    }

    /// Estimate the covariance at the last minimum.
    ///
    /// With both an analytical gradient and Hessian, use the current point if
    /// there is no minimum, or if a value, limit, fixed flag or errordef has
    /// changed since the last result. This also clears the Minos errors.
    fn hesse(mut slf: PyRefMut<'_, Self>, py: Python<'_>) -> PyResult<Py<Minuit>> {
        {
            let fcn = PythonFCN::new(&slf, py);
            let analytical = fcn.has_gradient() && fcn.has_hessian();
            let stored = slf
                .last_minimum
                .as_ref()
                .filter(|min| !analytical || slf.describes_current_point(min));
            let current;
            let min = if let Some(min) = stored {
                min
            } else if analytical {
                current = fcn.at_current_point();
                &current
            } else {
                return Err(PyRuntimeError::new_err("Run migrad/simplex first"));
            };
            let moved = stored.is_none();
            let mut hesse = MnHesse::new().with_strategy(slf.strategy);
            if let Some(max) = slf.max_calls {
                hesse = hesse.with_max_calls(max);
            }
            let result = hesse.calculate(&fcn, min);
            fcn.finish()?;
            let fmin = FMin::from_minimum(&result, &slf, py)?;
            // Note: unlike migrad/simplex, hesse refines the covariance without
            // invalidating existing Minos errors, so merrors is preserved here
            // (matches iminuit behavior). At another point they no longer apply.
            if moved {
                slf.merrors.clear();
            }
            slf.store_result(result, fmin);
        }
        Ok(slf.into())
    }

    /// Compute asymmetric errors for selected parameters, or all free parameters if none are named.
    /// Fixed and unknown parameter names are skipped.
    ///
    /// # Errors
    /// Raises `RuntimeError` if no Migrad or Simplex minimum is stored.
    #[pyo3(signature = (*parameters))]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the public signature stays as it is"
    )]
    fn minos(
        mut slf: PyRefMut<'_, Self>,
        py: Python<'_>,
        parameters: Vec<String>,
    ) -> PyResult<Py<Minuit>> {
        let Some(min) = slf.last_minimum.clone() else {
            return Err(PyRuntimeError::new_err("Run migrad/simplex first"));
        };

        {
            let selected: Vec<(usize, String)> = if parameters.is_empty() {
                slf.names
                    .iter()
                    .enumerate()
                    .filter(|(_, name)| !slf.fixed.contains(*name))
                    .map(|(i, name)| (i, name.clone()))
                    .collect()
            } else {
                parameters
                    .iter()
                    .filter_map(|name| {
                        if slf.fixed.contains(name) {
                            None
                        } else {
                            slf.names
                                .iter()
                                .position(|n| n == name)
                                .map(|idx| (idx, name.clone()))
                        }
                    })
                    .collect()
            };
            let fcn = PythonFCN::new(&slf, py);
            let minos = MnMinos::new(&fcn, &min);
            let mut results = Vec::with_capacity(selected.len());
            for (i, name) in selected {
                let err = minos.minos_error(i);
                results.push(StoredMError {
                    name,
                    // lower_error() is already negative (matches iminuit's
                    // signed-lower convention); store it as-is.
                    lower: err.lower_error(),
                    upper: err.upper_error(),
                    is_valid: err.is_valid(),
                    lower_valid: err.lower_valid(),
                    upper_valid: err.upper_valid(),
                    at_lower_limit: err.at_lower_limit(),
                    at_upper_limit: err.at_upper_limit(),
                    at_lower_max_fcn: err.at_lower_max_fcn(),
                    at_upper_max_fcn: err.at_upper_max_fcn(),
                    lower_new_min: err.lower_new_min(),
                    upper_new_min: err.upper_new_min(),
                    nfcn: err.nfcn(),
                    min: err.min(),
                });
            }
            fcn.finish()?;
            for err in results {
                slf.merrors.insert(err.name.clone(), err);
            }
        }
        Ok(slf.into())
    }

    /// Evaluate a parameter grid with other parameter values held fixed.
    #[pyo3(signature = (vname, *, size=100, bound=2.0, subtract_min=false))]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the public signature stays as it is"
    )]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the count is far below 2^53, so the conversion is exact"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "each position comes from the parameter names or the grid that sized the array"
    )]
    fn profile<'py>(
        &self,
        py: Python<'py>,
        vname: String,
        size: usize,
        bound: f64,
        subtract_min: bool,
    ) -> PyResult<(Arr1f<'py>, Arr1f<'py>)> {
        let _min = self
            .last_minimum
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Run migrad/simplex first"))?;
        let idx = self
            .names
            .iter()
            .position(|n| *n == vname)
            .ok_or_else(|| PyValueError::new_err(format!("Parameter '{vname}' not found")))?;
        let v = *self.values.get(&vname).unwrap_or(&0.0);
        let e = self
            .errors
            .get(&vname)
            .copied()
            .unwrap_or(0.1)
            .abs()
            .max(1e-10);
        let low = v - bound * e;
        let high = v + bound * e;
        let fcn = PythonFCN::new(self, py);
        // Build the grid directly (others held at their fitted values) so the
        // result has exactly `size` points. MnParameterScan returns at least
        // three points, so it cannot honor a smaller `size`.
        let mut pars: Vec<f64> = self
            .names
            .iter()
            .map(|n| *self.values.get(n).unwrap_or(&0.0))
            .collect();
        let mut xs = Vec::with_capacity(size);
        let mut fs = Vec::with_capacity(size);
        for i in 0..size {
            let x = if size > 1 {
                low + i as f64 * (high - low) / size.saturating_sub(1) as f64
            } else {
                v
            };
            pars[idx] = x;
            xs.push(x);
            fs.push(fcn.value(&pars));
        }
        fcn.finish()?;
        if subtract_min {
            let fmin_val = fs.iter().copied().fold(f64::INFINITY, f64::min);
            for f in &mut fs {
                *f -= fmin_val;
            }
        }
        Ok((PyArray1::from_vec(py, xs), PyArray1::from_vec(py, fs)))
    }

    /// Evaluate a parameter grid while minimizing over the other free parameters.
    #[pyo3(signature = (vname, *, size=30, bound=2.0, subtract_min=false))]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the public signature stays as it is"
    )]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the count is far below 2^53, so the conversion is exact"
    )]
    fn mnprofile<'py>(
        &self,
        py: Python<'py>,
        vname: String,
        size: usize,
        bound: f64,
        subtract_min: bool,
    ) -> PyResult<(Arr1f<'py>, Arr1f<'py>, Arr1b<'py>)> {
        let _min = self
            .last_minimum
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Run migrad/simplex first"))?;
        self.names
            .iter()
            .position(|n| *n == vname)
            .ok_or_else(|| PyValueError::new_err(format!("Parameter '{vname}' not found")))?;
        let v = *self.values.get(&vname).unwrap_or(&0.0);
        let e = self
            .errors
            .get(&vname)
            .copied()
            .unwrap_or(0.1)
            .abs()
            .max(1e-10);
        let low = v - bound * e;
        let high = v + bound * e;
        let step = if size > 1 {
            (high - low) / size.saturating_sub(1) as f64
        } else {
            0.0
        };
        let mut xs = Vec::with_capacity(size);
        let mut fs = Vec::with_capacity(size);
        let mut oks = Vec::with_capacity(size);
        for i in 0..size {
            let xi = if size > 1 { low + i as f64 * step } else { v };
            xs.push(xi);
            let fcn = PythonFCN::new(self, py);
            let result = fcn.minimize(&self.build_migrad_with_const(&vname, xi));
            fcn.finish()?;
            fs.push(result.fval());
            oks.push(result.is_valid());
        }
        if subtract_min {
            let fmin_val = fs.iter().copied().fold(f64::INFINITY, f64::min);
            for f in &mut fs {
                *f -= fmin_val;
            }
        }
        Ok((
            PyArray1::from_vec(py, xs),
            PyArray1::from_vec(py, fs),
            PyArray1::from_vec(py, oks),
        ))
    }

    /// Trace a contour for two parameters using profile minimization.
    ///
    /// The result is a closed array with ``max(size, 4) + 1`` rows. It can have more rows if ``size``
    /// is below 8 and parameter limits cut the contour, and fewer rows if the search finds no further
    /// point. If a parameter limit cuts a narrow contour that bends by more than its own width, some
    /// rows can be in the wrong order, as in ROOT.
    #[pyo3(signature = (x, y, *, cl=None, size=100))]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the public signature stays as it is"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "each position comes from the parameter names or the grid that sized the array"
    )]
    fn mncontour<'py>(
        &self,
        py: Python<'py>,
        x: String,
        y: String,
        cl: Option<f64>,
        size: usize,
    ) -> PyResult<Arr2f<'py>> {
        if cl.is_some() {
            return Err(PyNotImplementedError::new_err(
                "cl scaling not yet implemented; mncontour uses the errordef-defined level",
            ));
        }
        let min = self
            .last_minimum
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Run migrad/simplex first"))?;
        let idx_x = self
            .names
            .iter()
            .position(|n| *n == x)
            .ok_or_else(|| PyValueError::new_err(format!("Parameter '{x}' not found")))?;
        let idx_y = self
            .names
            .iter()
            .position(|n| *n == y)
            .ok_or_else(|| PyValueError::new_err(format!("Parameter '{y}' not found")))?;
        let fcn = PythonFCN::new(self, py);
        let contours = MnContours::new(&fcn, min).with_strategy(self.strategy);
        let mut pts = contours.points(idx_x, idx_y, size);
        fcn.finish()?;
        if let Some(first) = pts.first().copied() {
            pts.push(first);
        }
        let nrows = pts.len();
        let mut arr = Array2::<f64>::zeros((nrows, 2));
        for (i, (px, py_val)) in pts.iter().enumerate() {
            arr[[i, 0]] = *px;
            arr[[i, 1]] = *py_val;
        }
        Ok(arr.into_pyarray(py))
    }

    /// Evaluate the objective on a grid of two parameters with other values held fixed.
    #[pyo3(signature = (x, y, *, size=50, bound=2.0, subtract_min=false))]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the public signature stays as it is"
    )]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the count is far below 2^53, so the conversion is exact"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "each position comes from the parameter names or the grid that sized the array"
    )]
    fn contour<'py>(
        &self,
        py: Python<'py>,
        x: String,
        y: String,
        size: usize,
        bound: f64,
        subtract_min: bool,
    ) -> PyResult<(Arr1f<'py>, Arr1f<'py>, Arr2f<'py>)> {
        let min = self
            .last_minimum
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Run migrad/simplex first"))?;
        let idx_x = self
            .names
            .iter()
            .position(|n| *n == x)
            .ok_or_else(|| PyValueError::new_err(format!("Parameter '{x}' not found")))?;
        let idx_y = self
            .names
            .iter()
            .position(|n| *n == y)
            .ok_or_else(|| PyValueError::new_err(format!("Parameter '{y}' not found")))?;
        let vx = *self.values.get(&x).unwrap_or(&0.0);
        let ex = self.errors.get(&x).copied().unwrap_or(0.1).abs().max(1e-10);
        let vy = *self.values.get(&y).unwrap_or(&0.0);
        let ey = self.errors.get(&y).copied().unwrap_or(0.1).abs().max(1e-10);
        let x_low = vx - bound * ex;
        let x_high = vx + bound * ex;
        let y_low = vy - bound * ey;
        let y_high = vy + bound * ey;
        let xg: Vec<f64> = (0..size)
            .map(|i| {
                if size > 1 {
                    x_low + i as f64 * (x_high - x_low) / size.saturating_sub(1) as f64
                } else {
                    vx
                }
            })
            .collect();
        let yg: Vec<f64> = (0..size)
            .map(|j| {
                if size > 1 {
                    y_low + j as f64 * (y_high - y_low) / size.saturating_sub(1) as f64
                } else {
                    vy
                }
            })
            .collect();
        let fmin_val = if subtract_min { min.fval() } else { 0.0 };
        let fcn = PythonFCN::new(self, py);
        let mut fval2d = Array2::<f64>::zeros((size, size));
        let mut pars: Vec<f64> = self
            .names
            .iter()
            .map(|n| *self.values.get(n).unwrap_or(&0.0))
            .collect();
        for (i, xi) in xg.iter().enumerate() {
            for (j, yj) in yg.iter().enumerate() {
                pars[idx_x] = *xi;
                pars[idx_y] = *yj;
                fval2d[[i, j]] = fcn.value(&pars) - fmin_val;
            }
        }
        fcn.finish()?;
        Ok((
            PyArray1::from_vec(py, xg),
            PyArray1::from_vec(py, yg),
            fval2d.into_pyarray(py),
        ))
    }

    /// Search a parameter grid and store the best point as the current result.
    #[pyo3(signature = (ncall=None))]
    #[expect(
        clippy::too_many_lines,
        reason = "keeps the scan grid search and result flags together"
    )]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "keeps the scan grid size rounded down as in the Python API"
    )]
    #[expect(
        clippy::cast_sign_loss,
        reason = "the root of a nonnegative call budget is nonnegative"
    )]
    #[expect(
        clippy::cast_precision_loss,
        reason = "keeps the call budget conversion and grid spacing of the Python API"
    )]
    #[expect(
        clippy::float_cmp,
        reason = "exact equality detects collapsed bounds and keeps both signed zeros"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "each position comes from the parameter names or the grid that sized the array"
    )]
    fn scan(
        mut slf: PyRefMut<'_, Self>,
        py: Python<'_>,
        ncall: Option<usize>,
    ) -> PyResult<Py<Minuit>> {
        #[expect(
            clippy::indexing_slicing,
            reason = "each position comes from the parameter names or the grid that sized the array"
        )]
        fn run(
            ipar: usize,
            grids: &[Vec<f64>],
            point: &mut [f64],
            best: &mut Vec<f64>,
            best_f: &mut f64,
            nfcn: &mut usize,
            fcn: &PythonFCN,
        ) {
            if ipar == grids.len() {
                let f = fcn.value(point);
                *nfcn = nfcn.saturating_add(1);
                if f < *best_f {
                    *best_f = f;
                    best.clone_from_slice(point);
                }
            } else {
                for &x in &grids[ipar] {
                    point[ipar] = x;
                    run(
                        ipar.saturating_add(1),
                        grids,
                        point,
                        best,
                        best_f,
                        nfcn,
                        fcn,
                    );
                }
            }
        }

        let nfit = slf.names.iter().filter(|n| !slf.fixed.contains(*n)).count();
        let ncall = ncall
            .or(slf.max_calls)
            // iminuit's _migrad_maxcall heuristic: 200 + 100*nfit + 5*nfit^2
            .unwrap_or_else(|| default_max_fcn(nfit));
        let nstep = if nfit == 0 {
            1
        } else {
            ((ncall as f64).powf(1.0 / nfit as f64) as usize).max(1)
        };
        let fcn = PythonFCN::new(&slf, py);
        let mut grids = Vec::with_capacity(slf.names.len());
        for name in &slf.names {
            let v = *slf.values.get(name).unwrap_or(&0.0);
            if slf.fixed.contains(name) {
                grids.push(vec![v]);
                continue;
            }
            let e = slf.errors.get(name).copied().unwrap_or(0.1).abs();
            let (lo, hi) = slf.limits.get(name).copied().unwrap_or((None, None));
            let low = lo.unwrap_or(v - e);
            let high = hi.unwrap_or(v + e);
            let grid = if low == high || nstep == 1 {
                vec![low]
            } else {
                // iminuit uses nstep = int(ncall ** (1 / nfit)) and evaluates
                // np.linspace(low, high, nstep), including both boundaries.
                (0..nstep)
                    .map(|i| low + i as f64 * (high - low) / nstep.saturating_sub(1) as f64)
                    .collect()
            };
            grids.push(grid);
        }
        let mut point = vec![0.0; slf.names.len()];
        let mut best = point.clone();
        let mut best_f = f64::INFINITY;
        let mut nfcn = 0usize;
        run(
            0,
            &grids,
            &mut point,
            &mut best,
            &mut best_f,
            &mut nfcn,
            &fcn,
        );
        let mut edm = 0.0;
        for (i, name) in slf.names.iter().enumerate() {
            if slf.fixed.contains(name) {
                continue;
            }
            let step = slf.errors.get(name).copied().unwrap_or(0.1).abs().max(1.0) * 1e-4;
            let mut lo = best.clone();
            let mut hi = best.clone();
            lo[i] -= step;
            hi[i] += step;
            if let Some((lower, upper)) = slf.limits.get(name).copied() {
                if let Some(lower) = lower {
                    lo[i] = lo[i].max(lower);
                }
                if let Some(upper) = upper {
                    hi[i] = hi[i].min(upper);
                }
            }
            if hi[i] == lo[i] {
                continue;
            }
            let flo = fcn.value(&lo);
            let fhi = fcn.value(&hi);
            nfcn = nfcn.saturating_add(2);
            let grad = (fhi - flo) / (hi[i] - lo[i]);
            let hess = (fhi - 2.0 * best_f + flo) / (0.5 * (hi[i] - lo[i])).powi(2);
            if hess.is_finite() && hess > 0.0 {
                edm += 0.5 * grad * grad / hess;
            } else {
                edm = f64::INFINITY;
                break;
            }
        }
        fcn.finish()?;
        let ndof = slf.get_ndof(py)?;
        let state = &mut *slf;
        for (name, value) in state.names.iter().zip(best) {
            state.values.insert(name.clone(), value);
        }
        let edm_goal = slf.tolerance * slf.errordef * 0.002;
        let is_valid = edm <= edm_goal;
        slf.last_minimum = None;
        slf.fmin = Some(FMin {
            ngrad: slf.get_ngrad(),
            ng2: slf.get_ng2(),
            nhessian: slf.get_nhessian(),
            ndof,
            fval: best_f,
            edm,
            nfcn,
            errordef: slf.errordef,
            is_valid,
            has_valid_parameters: true,
            has_covariance: false,
            has_made_posdef_covar: false,
            is_above_max_edm: !is_valid,
            has_reached_call_limit: false,
        });
        slf.merrors.clear();
        Ok(slf.into())
    }
}

impl Minuit {
    fn build_migrad(&self) -> MnMigrad {
        let mut m = MnMigrad::new()
            .with_strategy(self.strategy)
            .tolerance(self.tolerance);
        if let Some(max) = self.max_calls {
            m = m.max_fcn(max);
        }
        for name in &self.names {
            let val = *self.values.get(name).unwrap_or(&0.0);
            let err = *self.errors.get(name).unwrap_or(&0.1);
            if self.fixed.contains(name) {
                m = m.add_const(name, val);
            } else {
                m = match self.limits.get(name) {
                    Some((Some(l), Some(u))) => m.add_limited(name, val, err, *l, *u),
                    Some((Some(l), None)) => m.add_lower_limited(name, val, err, *l),
                    Some((None, Some(u))) => m.add_upper_limited(name, val, err, *u),
                    _ => m.add(name, val, err),
                };
            }
        }
        m
    }

    fn build_simplex(&self) -> MnSimplex {
        let mut m = MnSimplex::new()
            .with_strategy(self.strategy)
            .tolerance(self.tolerance);
        if let Some(max) = self.max_calls {
            m = m.max_fcn(max);
        }
        for name in &self.names {
            let val = *self.values.get(name).unwrap_or(&0.0);
            let err = *self.errors.get(name).unwrap_or(&0.1);
            if self.fixed.contains(name) {
                m = m.add_const(name, val);
            } else {
                m = match self.limits.get(name) {
                    Some((Some(l), Some(u))) => m.add_limited(name, val, err, *l, *u),
                    Some((Some(l), None)) => m.add_lower_limited(name, val, err, *l),
                    Some((None, Some(u))) => m.add_upper_limited(name, val, err, *u),
                    _ => m.add(name, val, err),
                };
            }
        }
        m
    }

    fn build_migrad_with_const(&self, fixed_name: &str, fixed_val: f64) -> MnMigrad {
        let mut m = MnMigrad::new()
            .with_strategy(self.strategy)
            .tolerance(self.tolerance);
        if let Some(max) = self.max_calls {
            m = m.max_fcn(max);
        }
        for name in &self.names {
            if name == fixed_name {
                m = m.add_const(name, fixed_val);
            } else {
                let val = *self.values.get(name).unwrap_or(&0.0);
                let err = *self.errors.get(name).unwrap_or(&0.1);
                if self.fixed.contains(name) {
                    m = m.add_const(name, val);
                } else {
                    m = match self.limits.get(name) {
                        Some((Some(l), Some(u))) => m.add_limited(name, val, err, *l, *u),
                        Some((Some(l), None)) => m.add_lower_limited(name, val, err, *l),
                        Some((None, Some(u))) => m.add_upper_limited(name, val, err, *u),
                        _ => m.add(name, val, err),
                    };
                }
            }
        }
        m
    }

    /// Say whether the values, limits, fixed flags and errordef are still those of the result.
    fn describes_current_point(&self, min: &FunctionMinimum) -> bool {
        let trafo = min.user_state().params().trafo();
        min.up().to_bits() == self.errordef.to_bits()
            && self.names.iter().enumerate().all(|(i, name)| {
                let p = trafo.parameter(i);
                let fixed = self.fixed.contains(name);
                let same_value = self
                    .values
                    .get(name)
                    .is_some_and(|value| value.to_bits() == p.value().to_bits());
                // A fit drops the limits of a fixed parameter.
                let same_limits = fixed
                    || self.limits.get(name).copied().unwrap_or((None, None))
                        == (
                            p.has_lower_limit().then(|| p.lower_limit()),
                            p.has_upper_limit().then(|| p.upper_limit()),
                        );
                same_value && same_limits && fixed == p.is_fixed()
            })
    }

    fn store_result(&mut self, result: FunctionMinimum, fmin: FMin) {
        self.update_state_from_result(&result);
        self.last_minimum = Some(result);
        self.fmin = Some(fmin);
    }

    fn update_state_from_result(&mut self, result: &FunctionMinimum) {
        let user_state = result.user_state();
        let params = user_state.params();
        for i in 0..params.len() {
            let p = params.trafo().parameter(i);
            if let Some(name) = self.names.get(i) {
                self.values.insert(name.clone(), p.value());
                self.errors.insert(name.clone(), p.error());
            }
        }
    }
}

// ============================================================================
// PyModule: _minuit2
// ============================================================================

#[pymodule]
#[expect(
    clippy::used_underscore_items,
    reason = "the exported Python module name stays as it is"
)]
fn _minuit2(m: &Bound<'_, pyo3::types::PyModule>) -> PyResult<()> {
    m.add_class::<Minuit>()?;
    m.add_class::<FMin>()?;
    m.add_class::<Param>()?;
    m.add_class::<MError>()?;
    m.add_class::<ValueView>()?;
    m.add_class::<ErrorView>()?;
    m.add_class::<FixedView>()?;
    m.add_class::<LimitView>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
