// SPDX-License-Identifier: LGPL-2.1-or-later
//! Combined minimizer: Migrad, with Simplex as a fallback.
//!
//! `MnMinimize` runs Migrad first. If that fit is not valid, it does two more steps:
//! 1. Simplex, which needs no derivatives, from the same start.
//! 2. Migrad with strategy 2 from the minimum of Simplex.
//!
//! One call limit holds for all steps. Configure the parameters, then call `minimize()`.

use crate::application::{DEFAULT_TOLERANCE, default_max_fcn};
use crate::fcn::FCN;
use crate::migrad::minimizer::VariableMetricMinimizer;
use crate::minimum::FunctionMinimum;
use crate::minimum::seed::MinimumSeed;
use crate::minos::search::TOLERANCE;
use crate::mn_fcn::MnFcn;
use crate::simplex::minimizer::SimplexMinimizer;
use crate::strategy::MnStrategy;
use crate::user_parameters::MnUserParameters;

/// Builder for the combined minimization: Migrad, with Simplex as a fallback.
///
/// # Examples
///
/// ```
/// use minuit2::MnMinimize;
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let minimum = MnMinimize::new().add("x", 0.0, 0.1).tolerance(1e-8).minimize(&f);
/// assert!((minimum.params()[0] - 1.0).abs() < 1e-3);
/// ```
#[derive(Debug)]
pub struct MnMinimize {
    params: MnUserParameters,
    strategy: MnStrategy,
    max_fcn: Option<usize>,
    tolerance: f64,
}

impl MnMinimize {
    /// Create a new Minimize minimizer with default strategy.
    #[must_use]
    pub fn new() -> Self {
        Self {
            params: MnUserParameters::new(),
            strategy: MnStrategy::default(),
            max_fcn: None,
            tolerance: DEFAULT_TOLERANCE,
        }
    }

    /// Set strategy level (0=low, 1=medium, 2=high).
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

    /// Set the maximum number of function calls of all steps together. Default = 200 + 100*n + 5*n^2.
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

    /// Run the combined minimization.
    ///
    /// 1. Run Migrad with the chosen strategy, and return its result if it is valid.
    /// 2. Otherwise run Simplex from the point where Migrad started, and return its result if it
    ///    is not valid.
    /// 3. Otherwise run Migrad with strategy 2 from the minimum of Simplex. Return its result if it
    ///    is valid, and that of Simplex if not.
    ///
    /// All steps share one call count and the limit of [`max_fcn`](Self::max_fcn), as in ROOT.
    /// Each step checks the limit between its iterations, so the total can end above it. If the
    /// start alone uses all calls, no other step runs. If the first Migrad uses them later, Simplex
    /// still makes its first round. The result reports the calls of all steps.
    ///
    /// A first Migrad that converged can still be invalid, because an error is not a finite number.
    /// The combined result then replaces it only if it is valid and not clearly higher.
    ///
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMinimize;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMinimize::new().add("x", 0.0, 0.1).tolerance(1e-8).minimize(&f);
    /// assert!((minimum.params()[0] - 1.0).abs() < 1e-3);
    /// ```
    pub fn minimize(&self, fcn: &dyn FCN) -> FunctionMinimum {
        let n = self.params.variable_parameters();
        let max_fcn = self.max_fcn.unwrap_or_else(|| default_max_fcn(n));
        let trafo = self.params.trafo().clone();
        let mn_fcn = MnFcn::new(fcn, &trafo);

        // Attempt 1: Migrad with user-selected strategy.
        let min = VariableMetricMinimizer::minimize(
            &mn_fcn,
            &trafo,
            &self.strategy,
            max_fcn,
            self.tolerance,
        );

        // ROOT tries nothing else if the seed used all calls (ModularFunctionMinimizer.cxx:81).
        if min.is_valid() || min.seed().nfcn() >= max_fcn {
            return min;
        }
        let fallback = self.simplex_then_migrad(&mn_fcn, min.seed(), max_fcn);
        // ROOT returns such a minimum at once, as a valid one, even if an error is not a number.
        let is_higher = fallback.fval() > min.fval() + TOLERANCE * min.up();
        if min.has_converged() && (is_higher || !fallback.is_valid()) {
            return min.with_nfcn(fallback.nfcn());
        }
        fallback
    }

    /// Run Simplex, then Migrad from its minimum. The result is that of Simplex if one of them fails.
    ///
    /// All steps share one call count and one limit, as in ROOT's `CombinedMinimumBuilder`. The
    /// result reports every call. ROOT leaves out those after the step that it returns.
    fn simplex_then_migrad(
        &self,
        fcn: &MnFcn,
        seed: &MinimumSeed,
        max_fcn: usize,
    ) -> FunctionMinimum {
        let simplex_min =
            SimplexMinimizer::minimize_from(fcn, seed.clone(), max_fcn, self.tolerance)
                .with_nfcn(fcn.num_of_calls());
        if !simplex_min.is_valid() {
            return simplex_min;
        }

        let trafo = simplex_min.user_state().params().trafo().clone();
        let fcn = MnFcn::with_num_calls(fcn.fcn(), &trafo, fcn.num_of_calls());
        let min2 = VariableMetricMinimizer::minimize(
            &fcn,
            &trafo,
            // Use the more robust strategy level.
            &MnStrategy::new(2),
            max_fcn,
            self.tolerance,
        );
        let best = if min2.is_valid() { min2 } else { simplex_min };
        best.with_nfcn(fcn.num_of_calls())
    }
}

impl Default for MnMinimize {
    fn default() -> Self {
        Self::new()
    }
}
