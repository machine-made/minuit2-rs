// SPDX-License-Identifier: LGPL-2.1-or-later
//! Hessian error analysis after minimization.
//!
//! Uses a supplied Hessian when the saved gradient is analytical and the function reports both a gradient and a Hessian.
//! Otherwise, computes finite differences. Check the result flags before using errors or covariance.

mod analytical;
pub mod calculator;
pub mod gradient;

use crate::application::default_max_fcn;
use crate::fcn::FCN;
use crate::global_cc::from_packed_covariance;
use crate::minimum::FunctionMinimum;
use crate::mn_fcn::MnFcn;
use crate::strategy::MnStrategy;
use crate::user_covariance::MnUserCovariance;
use crate::user_parameter_state::MnUserParameterState;

/// Builder for running Hesse error analysis.
/// # Examples
///
/// ```
/// use minuit2::MnMigrad;
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
/// let result = minuit2::MnHesse::new().calculate(&f, &minimum);
/// assert!(result.user_state().has_covariance());
/// assert!((result.user_state().errors()[0] - 1.0).abs() < 1e-3);
/// ```
#[derive(Debug)]
pub struct MnHesse {
    strategy: MnStrategy,
    max_calls: Option<usize>,
}

impl MnHesse {
    /// Create a new Hesse error calculator with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self {
            strategy: MnStrategy::default(),
            max_calls: None,
        }
    }

    /// Set strategy level (0=low, 1=medium, 2=high).
    #[must_use]
    pub fn with_strategy(mut self, level: u32) -> Self {
        self.strategy = MnStrategy::new(level);
        self
    }

    /// Set maximum number of function calls.
    #[must_use]
    pub fn with_max_calls(mut self, max: usize) -> Self {
        self.max_calls = Some(max);
        self
    }

    /// Return the maximum number of Hessian refinement cycles.
    #[must_use]
    pub fn ncycles(&self) -> u32 {
        self.strategy.hessian_ncycles()
    }

    /// Return the dimensionless Hessian step convergence tolerance.
    #[must_use]
    pub fn tolerstp(&self) -> f64 {
        self.strategy.hessian_step_tolerance()
    }

    /// Return the dimensionless Hessian curvature convergence tolerance.
    #[must_use]
    pub fn toler_g2(&self) -> f64 {
        self.strategy.hessian_g2_tolerance()
    }

    /// Run Hesse on a minimization result.
    ///
    /// Returns a new `FunctionMinimum` with updated covariance and validity flags. A result that
    /// [`MnLeastSquares`](crate::MnLeastSquares) rejected stays rejected, see
    /// [`FunctionMinimum::is_unproven`].
    ///
    /// The call limit includes calls already made by the minimum. The default is
    /// `200 + 100n + 5n²`, where `n` is the number of variable parameters.
    /// Use [`Self::with_max_calls`] to raise it if the minimum used most of that budget.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let result = minuit2::MnHesse::new().calculate(&f, &minimum);
    /// assert!(result.user_state().has_covariance());
    /// assert!((result.user_state().errors()[0] - 1.0).abs() < 1e-3);
    /// ```
    pub fn calculate(&self, fcn: &dyn FCN, minimum: &FunctionMinimum) -> FunctionMinimum {
        let result = self.with_new_errors(fcn, minimum);
        if minimum.is_unproven() {
            result.with_failed_test()
        } else {
            result
        }
    }

    fn with_new_errors(&self, fcn: &dyn FCN, minimum: &FunctionMinimum) -> FunctionMinimum {
        let trafo = minimum.seed().trafo();
        let n = trafo.variable_parameters();
        let maxcalls = self.max_calls.unwrap_or_else(|| default_max_fcn(n));

        let mn_fcn = MnFcn::with_num_calls(fcn, trafo, minimum.nfcn());
        let state = minimum.state();

        let result = calculator::calculate(&mn_fcn, state, trafo, &self.strategy, maxcalls);

        // Build new FunctionMinimum with the Hesse state
        let mut states = Vec::with_capacity(minimum.states().len().saturating_add(1));
        states.extend_from_slice(minimum.states());
        states.push(result.state);

        if states
            .last()
            .is_some_and(|state| state.error().has_reached_call_limit())
        {
            return FunctionMinimum::with_call_limit(minimum.seed().clone(), states, minimum.up());
        }

        // Migrad rejected the function before any evaluation, so there is no EDM to report.
        if !state.is_valid() {
            return FunctionMinimum::new(minimum.seed().clone(), states, minimum.up());
        }

        let Some(hesse_state) = states.last().filter(|state| state.error().is_valid()) else {
            return FunctionMinimum::above_max_edm(minimum.seed().clone(), states, minimum.up());
        };

        // Build the Hesse-specific state once. Constructing a normal minimum
        // first would transform and invert the same covariance a second time.
        let user_state = build_user_state_with_covariance(
            minimum,
            hesse_state.error().matrix(),
            minimum.up(),
            trafo,
            hesse_state.nfcn(),
        );
        FunctionMinimum::with_user_state(minimum.seed().clone(), states, minimum.up(), user_state)
    }

    /// Compute errors and covariance without modifying the `FunctionMinimum`.
    ///
    /// Returns an `MnUserParameterState` with updated errors and covariance.
    ///
    /// The call limit includes calls already made by the minimum. The default is
    /// `200 + 100n + 5n²`, where `n` is the number of variable parameters.
    /// Use [`Self::with_max_calls`] to raise it if the minimum used most of that budget.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let state = minuit2::MnHesse::new().calculate_errors(&f, &minimum);
    /// assert!(state.has_covariance());
    /// assert!((state.errors()[0] - 1.0).abs() < 1e-3);
    /// ```
    pub fn calculate_errors(
        &self,
        fcn: &dyn FCN,
        minimum: &FunctionMinimum,
    ) -> MnUserParameterState {
        let trafo = minimum.seed().trafo();
        let n = trafo.variable_parameters();
        let maxcalls = self.max_calls.unwrap_or_else(|| default_max_fcn(n));

        let mn_fcn = MnFcn::with_num_calls(fcn, trafo, minimum.nfcn());
        let state = minimum.state();

        let result = calculator::calculate(&mn_fcn, state, trafo, &self.strategy, maxcalls);

        if !result.state.error().is_valid() {
            let mut user_state = minimum.user_state().clone();
            user_state.set_nfcn(result.state.nfcn());
            return user_state;
        }

        build_user_state_with_covariance(
            minimum,
            result.state.error().matrix(),
            minimum.up(),
            trafo,
            result.state.nfcn(),
        )
    }
}

impl Default for MnHesse {
    fn default() -> Self {
        Self::new()
    }
}

/// Build an `MnUserParameterState` with covariance from the internal error matrix.
fn build_user_state_with_covariance(
    minimum: &FunctionMinimum,
    internal_cov: &nalgebra::DMatrix<f64>,
    up: f64,
    trafo: &crate::user_transformation::MnUserTransformation,
    nfcn: usize,
) -> MnUserParameterState {
    let previous = minimum.user_state();
    let mut user_state = MnUserParameterState::new(previous.params().clone());
    user_state.set_fval(previous.fval());
    user_state.set_edm(previous.edm());
    user_state.set_nfcn(nfcn);
    let n = trafo.variable_parameters();

    // Transform internal covariance to external covariance.
    // ROOT Minuit2 convention for user covariance is:
    //   V_user = 2 * up * V_int transformed to external coordinates.
    // where V_int is the internal inverse Hessian.
    let internal_params = minimum.state().parameters().vec();
    let mut ext_cov = MnUserCovariance::new(n);

    for i in 0..n {
        let ext_i = trafo.ext_of_int(i);
        let dxdi_i = trafo.dint2ext(ext_i, internal_params[i]);

        for j in i..n {
            let ext_j = trafo.ext_of_int(j);
            let dxdi_j = trafo.dint2ext(ext_j, internal_params[j]);

            let val = (2.0 * up) * dxdi_i * internal_cov[(i, j)] * dxdi_j;
            ext_cov.set(i, j, val);
        }
    }

    // ROOT maps the internal error through the limit transform, as Migrad does.
    // The covariance uses only its slope, which vanishes at a limit.
    for i in 0..n {
        let ext_i = trafo.ext_of_int(i);
        let internal_error = (2.0 * up * internal_cov[(i, i)]).sqrt();
        let err = trafo.int2ext_error(ext_i, internal_params[i], internal_error);
        user_state.set_error(ext_i, err);
    }

    let (gcc, _) = from_packed_covariance(&ext_cov);
    user_state.set_covariance(ext_cov);
    user_state.set_global_cc(gcc);
    // The errors are new, so an old error that is not finite no longer counts.
    let is_valid = minimum.state().is_valid() && !minimum.is_unproven();
    user_state.set_valid(is_valid && user_state.has_finite_errors());

    user_state
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values of ROOT's `MnStrategy`.
    #[test]
    fn settings_follow_the_strategy() {
        let settings = |level| {
            let hesse = MnHesse::new().with_strategy(level);
            (hesse.ncycles(), hesse.tolerstp(), hesse.toler_g2())
        };
        // Zero tolerance: constants, not results.
        assert_eq!(settings(0), (3, 0.5, 0.1));
        assert_eq!(settings(1), (5, 0.3, 0.05));
        assert_eq!(settings(2), (7, 0.1, 0.02));
    }
}
