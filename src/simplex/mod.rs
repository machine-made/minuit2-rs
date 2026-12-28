// SPDX-License-Identifier: LGPL-2.1-or-later
//! Public Simplex minimizer API.
//!
//! `MnSimplex` is the user-facing entry point for Nelder-Mead minimization.
//! Uses a builder pattern to configure parameters, then call `minimize()`.

pub mod builder;
pub mod minimizer;
pub mod parameters;
pub mod seed;

use crate::application::{DEFAULT_TOLERANCE, default_max_fcn};
use crate::fcn::FCN;
use crate::minimum::FunctionMinimum;
use crate::mn_fcn::MnFcn;
use crate::strategy::MnStrategy;
use crate::user_parameters::MnUserParameters;

/// Builder for configuring and running Simplex minimization.
///
/// Errors come from the scaled final internal step, transformed to external coordinates.
/// The result has no covariance; use Hesse when a covariance estimate is needed.
/// # Examples
///
/// ```
/// use minuit2::MnSimplex;
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let minimum = MnSimplex::new().add("x", 0.0, 0.1).tolerance(1e-8).minimize(&f);
/// assert!((minimum.params()[0] - 1.0).abs() < 1e-3);
/// ```
#[derive(Debug)]
pub struct MnSimplex {
    params: MnUserParameters,
    strategy: MnStrategy,
    max_fcn: Option<usize>,
    tolerance: f64,
}

impl MnSimplex {
    /// Create a new Simplex minimizer with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self {
            params: MnUserParameters::new(),
            strategy: MnStrategy::default(),
            max_fcn: None,
            tolerance: DEFAULT_TOLERANCE,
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

    /// Run the minimization.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnSimplex;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnSimplex::new().add("x", 0.0, 0.1).tolerance(1e-8).minimize(&f);
    /// assert!((minimum.params()[0] - 1.0).abs() < 1e-3);
    /// ```
    pub fn minimize(&self, fcn: &dyn FCN) -> FunctionMinimum {
        let n = self.params.variable_parameters();
        let max_fcn = self.max_fcn.unwrap_or_else(|| default_max_fcn(n));
        let trafo = self.params.trafo().clone();

        let mn_fcn = MnFcn::new(fcn, &trafo);
        minimizer::SimplexMinimizer::minimize(
            &mn_fcn,
            &trafo,
            &self.strategy,
            max_fcn,
            self.tolerance,
        )
    }
}

impl Default for MnSimplex {
    fn default() -> Self {
        Self::new()
    }
}
