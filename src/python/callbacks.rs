// SPDX-License-Identifier: LGPL-2.1-or-later
//! Convert Python's external derivatives to the Rust FCN contracts.

use std::cell::OnceCell;
use std::sync::atomic::{AtomicUsize, Ordering};

use nalgebra::DVector;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use super::Minuit;
use crate::gradient::AnalyticalGradientCalculator;
use crate::minimum::error::MinimumError;
use crate::minimum::parameters::MinimumParameters;
use crate::minimum::seed::MinimumSeed;
use crate::minimum::state::MinimumState;
use crate::user_covariance::packed_len;
use crate::{FCN, FCNGradient, FunctionMinimum, MnMigrad};

pub(super) struct Callback {
    function: Option<Py<PyAny>>,
    calls: AtomicUsize,
}

impl Callback {
    pub(super) fn new(function: Option<Py<PyAny>>) -> Self {
        Self {
            function,
            calls: AtomicUsize::new(0),
        }
    }

    pub(super) fn count(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }

    pub(super) fn reset(&mut self) {
        *self.calls.get_mut() = 0;
    }
}

pub(super) struct PythonFCN<'a, 'py> {
    fit: &'a Minuit,
    py: Python<'py>,
    // FCN has no error return. Stop calling Python after the first exception,
    // then re-raise it before storing a result.
    error: OnceCell<PyErr>,
}

impl<'a, 'py> PythonFCN<'a, 'py> {
    pub(super) fn new(fit: &'a Minuit, py: Python<'py>) -> Self {
        Self {
            fit,
            py,
            error: OnceCell::new(),
        }
    }

    pub(super) fn finish(self) -> PyResult<()> {
        self.error.into_inner().map_or(Ok(()), Err)
    }

    fn invoke<T>(&self, call: impl FnOnce() -> PyResult<T>) -> Option<T> {
        if self.error.get().is_some() {
            return None;
        }
        match call() {
            Ok(value) => Some(value),
            Err(error) => {
                let _ = self.error.set(error);
                None
            }
        }
    }

    fn derivative(
        &self,
        callback: &Callback,
        par: &[f64],
        read: impl FnOnce(&Bound<'py, PyAny>) -> PyResult<Vec<f64>>,
    ) -> Vec<f64> {
        let Some(function) = &callback.function else {
            return Vec::new();
        };
        self.invoke(|| {
            let args = PyTuple::new(self.py, par)?;
            callback.calls.fetch_add(1, Ordering::Relaxed);
            read(&function.bind(self.py).call1(args)?)
        })
        .unwrap_or_default()
    }

    fn vector(&self, callback: &Callback, name: &str, par: &[f64]) -> Vec<f64> {
        self.derivative(callback, par, |result| {
            let values: Vec<f64> = result.extract()?;
            if values.len() != par.len() {
                return Err(PyValueError::new_err(format!(
                    "{name} must return one entry for each of the {} parameters",
                    par.len()
                )));
            }
            Ok(values)
        })
    }

    pub(super) fn minimize(&self, migrad: &MnMigrad) -> FunctionMinimum {
        if self.has_gradient() {
            migrad.minimize_grad(self)
        } else {
            migrad.minimize(self)
        }
    }

    /// For Hesse before Migrad, evaluate exactly the requested point.
    /// A Migrad seed can move the point to escape negative curvature.
    pub(super) fn at_current_point(&self) -> FunctionMinimum {
        let builder = self.fit.build_migrad();
        let trafo = builder.transformation();
        let point = trafo.initial_internal_values();
        let fval = self.value(&trafo.transform(&point));
        let params = MinimumParameters::new(DVector::from_vec(point), fval);
        let gradient = AnalyticalGradientCalculator::compute(self, trafo, &params);
        let error = MinimumError::from_diagonal(trafo.variable_parameters());
        let state = MinimumState::new(params, error, gradient, 0.0, 1);
        let seed = MinimumSeed::new(state, trafo.clone());
        FunctionMinimum::new(seed, Vec::new(), self.error_def())
    }
}

impl FCN for PythonFCN<'_, '_> {
    fn error_def(&self) -> f64 {
        self.fit.errordef
    }

    fn value(&self, par: &[f64]) -> f64 {
        self.invoke(|| {
            let args = PyTuple::new(self.py, par)?;
            self.fit.fcn.bind(self.py).call1(args)?.extract()
        })
        .unwrap_or(f64::INFINITY)
    }

    fn has_gradient(&self) -> bool {
        self.fit.grad.function.is_some()
    }

    fn has_g2(&self) -> bool {
        self.fit.g2.function.is_some()
    }

    fn has_hessian(&self) -> bool {
        self.fit.hessian.function.is_some()
    }

    fn g2(&self, par: &[f64]) -> Vec<f64> {
        self.vector(&self.fit.g2, "g2", par)
    }

    fn hessian(&self, par: &[f64]) -> Vec<f64> {
        self.derivative(&self.fit.hessian, par, |matrix| {
            let n = par.len();
            let shape_error =
                || PyValueError::new_err(format!("hessian must return a {n} by {n} matrix"));
            if matrix.len()? != n {
                return Err(shape_error());
            }
            let mut packed = Vec::with_capacity(packed_len(n));
            for i in 0..n {
                let row = matrix.get_item(i)?;
                if row.len()? != n {
                    return Err(shape_error());
                }
                for j in 0..=i {
                    packed.push(row.get_item(j)?.extract::<f64>()?);
                }
            }
            Ok(packed)
        })
    }
}

impl FCNGradient for PythonFCN<'_, '_> {
    fn gradient(&self, par: &[f64]) -> Vec<f64> {
        self.vector(&self.fit.grad, "grad", par)
    }
}
