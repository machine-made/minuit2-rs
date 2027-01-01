// SPDX-License-Identifier: LGPL-2.1-or-later
//! Public Migrad (variable-metric) minimizer API.
//!
//! `MnMigrad` is the user-facing entry point for quasi-Newton minimization
//! using the Davidon-Fletcher-Powell (DFP) update of the inverse Hessian.
//! Uses a builder pattern to configure parameters, then call `minimize()`.

pub mod builder;
mod limits;
pub mod minimizer;
pub mod seed;

use nalgebra::DMatrix;

use crate::application::{DEFAULT_TOLERANCE, default_max_fcn};
use crate::fcn::{FCN, FCNGradient};
use crate::minimum::FunctionMinimum;
use crate::mn_fcn::MnFcn;
use crate::strategy::MnStrategy;
use crate::user_parameters::MnUserParameters;

/// Builder for configuring and running Migrad minimization.
/// # Examples
///
/// ```
/// use minuit2::MnMigrad;
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let minimum = MnMigrad::new().add("x", 0.0, 0.1).tolerance(1e-8).minimize(&f);
/// assert!((minimum.params()[0] - 1.0).abs() < 1e-3);
/// ```
#[derive(Debug)]
pub struct MnMigrad {
    params: MnUserParameters,
    strategy: MnStrategy,
    max_fcn: Option<usize>,
    tolerance: f64,
    inverse_hessian: Option<DMatrix<f64>>,
}

impl MnMigrad {
    #[cfg(feature = "python")]
    pub(crate) fn transformation(&self) -> &crate::user_transformation::MnUserTransformation {
        self.params.trafo()
    }

    /// Create a new Migrad minimizer with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self {
            params: MnUserParameters::new(),
            strategy: MnStrategy::default(),
            max_fcn: None,
            tolerance: DEFAULT_TOLERANCE,
            inverse_hessian: None,
        }
    }

    /// Set the optimization strategy level.
    #[must_use]
    pub fn with_strategy(mut self, level: u32) -> Self {
        self.strategy = MnStrategy::new(level);
        self
    }

    /// Add a free parameter.
    #[must_use]
    pub fn add(mut self, name: impl Into<String>, value: f64, error: f64) -> Self {
        self.params.add(name, value, error);
        self
    }

    /// Add a parameter with both bounds.
    #[must_use]
    pub fn add_limited(
        mut self,
        name: impl Into<String>,
        value: f64,
        error: f64,
        lower: f64,
        upper: f64,
    ) -> Self {
        self.params.add_limited(name, value, error, lower, upper);
        self
    }

    /// Add a parameter with lower bound only.
    #[must_use]
    pub fn add_lower_limited(
        mut self,
        name: impl Into<String>,
        value: f64,
        error: f64,
        lower: f64,
    ) -> Self {
        self.params.add_lower_limited(name, value, error, lower);
        self
    }

    /// Add a parameter with upper bound only.
    #[must_use]
    pub fn add_upper_limited(
        mut self,
        name: impl Into<String>,
        value: f64,
        error: f64,
        upper: f64,
    ) -> Self {
        self.params.add_upper_limited(name, value, error, upper);
        self
    }

    /// Add a constant parameter.
    #[must_use]
    pub fn add_const(mut self, name: impl Into<String>, value: f64) -> Self {
        self.params.add_const(name, value);
        self
    }

    /// Fix parameter by index.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn fix(mut self, ext: usize) -> Self {
        self.params.fix(ext);
        self
    }

    /// Set maximum number of function calls. Default = 200 + 100*n + 5*n^2.
    ///
    /// A fit that ends at a parameter limit is checked if the function seems to fall towards the
    /// inside, or if the user's gradient is close to zero there. Each check takes up to 8 calls
    /// for each such parameter. If it finds a lower point, the fit goes on from there with more
    /// calls, and can be checked again. If the calls run out first, the fit reports its call limit
    /// and is not valid, because the parameter limit could be wrong.
    ///
    /// The limit is checked between the steps of a fit, and a step that has begun is completed. A
    /// new start is one step, so the total can end above the limit. The result reports every call.
    #[must_use]
    pub fn max_fcn(mut self, max: usize) -> Self {
        self.max_fcn = Some(max);
        self
    }

    /// Set tolerance (relative to `error_def`). Default = 0.1.
    #[must_use]
    pub fn tolerance(mut self, tol: f64) -> Self {
        self.tolerance = tol;
        self
    }

    /// Start [`Self::minimize`] from a known inverse Hessian of the free parameters,
    /// in internal coordinates.
    #[must_use]
    pub(crate) fn inverse_hessian(mut self, matrix: Option<DMatrix<f64>>) -> Self {
        self.inverse_hessian = matrix;
        self
    }

    /// Run the minimization with numerical gradients (default).
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).tolerance(1e-8).minimize(&f);
    /// assert!((minimum.params()[0] - 1.0).abs() < 1e-3);
    /// ```
    pub fn minimize(&self, fcn: &dyn FCN) -> FunctionMinimum {
        let n = self.params.variable_parameters();
        let max_fcn = self.max_fcn.unwrap_or_else(|| default_max_fcn(n));
        let trafo = self.params.trafo();

        let mn_fcn = MnFcn::new(fcn, trafo);
        minimizer::VariableMetricMinimizer::minimize_from(
            &mn_fcn,
            trafo,
            &self.strategy,
            max_fcn,
            self.tolerance,
            self.inverse_hessian.as_ref(),
        )
    }

    /// Run the minimization with user-provided analytical gradients.
    ///
    /// Uses externally supplied derivatives from `FCNGradient`. An input
    /// declaring internal derivatives returns an invalid minimum without
    /// evaluating the objective or its derivatives. The result retains the
    /// starting values and reports `NaN` for the unevaluated objective.
    /// Use [`Self::minimize`] to fit using numerical gradients.
    /// # Examples
    ///
    /// ```
    /// use minuit2::{FCN, FCNGradient};
    /// struct Square;
    /// impl FCN for Square {
    ///     fn value(&self, p: &[f64]) -> f64 { p[0] * p[0] }
    /// }
    /// impl FCNGradient for Square {
    ///     fn gradient(&self, p: &[f64]) -> Vec<f64> { vec![2.0 * p[0]] }
    /// }
    /// let minimum = minuit2::MnMigrad::new().add("x", 3.0, 0.1).minimize_grad(&Square);
    /// assert!(minimum.params()[0].abs() < 1e-3);
    /// ```
    pub fn minimize_grad(&self, fcn: &dyn FCNGradient) -> FunctionMinimum {
        let n = self.params.variable_parameters();
        let max_fcn = self.max_fcn.unwrap_or_else(|| default_max_fcn(n));

        minimizer::VariableMetricMinimizer::minimize_with_gradient(
            fcn,
            self.params.trafo(),
            &self.strategy,
            max_fcn,
            self.tolerance,
        )
    }
}

impl Default for MnMigrad {
    fn default() -> Self {
        Self::new()
    }
}
