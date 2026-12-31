// SPDX-License-Identifier: LGPL-2.1-or-later
//! Top-level minimization result.
//!
//! Contains the full iteration history, final state, user transformation, and
//! validity flags.

pub mod error;
pub mod gradient;
pub mod parameters;
pub mod seed;
pub mod state;

use error::ErrorMatrixStatus;
use seed::MinimumSeed;
use state::MinimumState;

use crate::global_cc::global_correlation_coefficients;
use crate::user_parameter_state::MnUserParameterState;
use crate::user_parameters::MnUserParameters;

/// Result of a minimization.
/// # Examples
///
/// ```
/// use minuit2::MnMigrad;
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
/// assert!(minimum.is_valid());
/// assert!((minimum.params()[0] - 1.0).abs() < 1e-3);
/// ```
#[derive(Debug, Clone)]
pub struct FunctionMinimum {
    seed: MinimumSeed,
    states: Vec<MinimumState>,
    up: f64,
    is_above_max_edm: bool,
    reached_call_limit: bool,
    is_unproven: bool,
    user_state: MnUserParameterState,
}

impl FunctionMinimum {
    /// Build a result from a seed, iteration states, and objective error definition.
    #[must_use]
    pub fn new(seed: MinimumSeed, states: Vec<MinimumState>, up: f64) -> Self {
        // Build user state from the final internal state
        let user_state = Self::build_user_state(&seed, states.last().unwrap_or(seed.state()), up);

        Self {
            seed,
            states,
            up,
            is_above_max_edm: false,
            reached_call_limit: false,
            is_unproven: false,
            user_state,
        }
    }

    /// Create a result that hit the call limit.
    #[must_use]
    pub fn with_call_limit(seed: MinimumSeed, states: Vec<MinimumState>, up: f64) -> Self {
        let user_state = Self::build_user_state(&seed, states.last().unwrap_or(seed.state()), up);
        Self {
            seed,
            states,
            up,
            is_above_max_edm: false,
            reached_call_limit: true,
            is_unproven: false,
            user_state,
        }
    }

    /// Create a result above max EDM.
    #[must_use]
    pub fn above_max_edm(seed: MinimumSeed, states: Vec<MinimumState>, up: f64) -> Self {
        let user_state = Self::build_user_state(&seed, states.last().unwrap_or(seed.state()), up);
        Self {
            seed,
            states,
            up,
            is_above_max_edm: true,
            reached_call_limit: false,
            is_unproven: false,
            user_state,
        }
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "the state, its matrix and the transformation have the same dimensions"
    )]
    fn build_user_state(seed: &MinimumSeed, last: &MinimumState, up: f64) -> MnUserParameterState {
        let trafo = seed.trafo();
        let internal = last.parameters().vec().as_slice();
        let valid = last.is_valid();
        let cov_is_valid = valid && last.error().is_valid();
        let ext_cov_opt = if cov_is_valid {
            let mut cov = trafo.int2ext_covariance(internal, last.error().matrix());
            for v in cov.data_mut().iter_mut() {
                *v *= 2.0 * up;
            }
            Some(cov)
        } else {
            None
        };

        // Build MnUserParameters with updated values
        let mut uparams = MnUserParameters::new();
        for (i, p) in trafo.parameters().iter().enumerate() {
            if p.is_const() {
                uparams.add_const(p.name(), p.value());
                continue;
            }

            if p.is_fixed() {
                Self::add_parameter_from_state(&mut uparams, p, p.value(), p.error());
                uparams.fix(i);
                continue;
            }

            // Without an error matrix the error is the step, as in ROOT
            // MnUserParameterState(MinimumState, ...): Parameters().Dirin() mapped by Int2extError.
            let no_matrix = last.error().status() == ErrorMatrixStatus::NotAvailable;
            let index = trafo.int_of_ext(i);
            let value = match index {
                Some(int) if valid => trafo.int2ext(i, internal[int]),
                _ => p.value(),
            };
            let err = match index {
                Some(int) if cov_is_valid => {
                    let sigma = (2.0 * up * last.error().matrix()[(int, int)]).sqrt();
                    trafo.int2ext_error(i, internal[int], sigma)
                }
                Some(int) if valid && no_matrix => {
                    trafo.int2ext_error(i, internal[int], last.parameters().step()[int])
                }
                _ => p.error(),
            };
            Self::add_parameter_from_state(&mut uparams, p, value, err);
        }

        let mut state = MnUserParameterState::new(uparams);
        state.set_fval(last.fval());
        state.set_edm(last.edm());
        state.set_nfcn(last.nfcn());

        if let Some(ext_cov) = ext_cov_opt {
            let (gcc, _) = global_correlation_coefficients(&ext_cov.to_matrix());
            state.set_covariance(ext_cov);
            state.set_global_cc(gcc);
        }
        state.set_valid(valid && state.has_finite_errors());
        state
    }

    fn add_parameter_from_state(
        params: &mut MnUserParameters,
        p: &crate::parameter::MinuitParameter,
        value: f64,
        error: f64,
    ) {
        if p.has_limits() {
            params.add_limited(p.name(), value, error, p.lower_limit(), p.upper_limit());
        } else if p.has_lower_limit() {
            params.add_lower_limited(p.name(), value, error, p.lower_limit());
        } else if p.has_upper_limit() {
            params.add_upper_limited(p.name(), value, error, p.upper_limit());
        } else {
            params.add(p.name(), value, error);
        }
    }

    // --- Accessors ---

    /// Get the initial seed.
    #[must_use]
    pub fn seed(&self) -> &MinimumSeed {
        &self.seed
    }

    /// Return the saved iteration states, excluding the seed.
    ///
    /// If no step found a better point but calls were made after the seed, the last state repeats
    /// the point of the seed with the full call count.
    #[must_use]
    pub fn states(&self) -> &[MinimumState] {
        &self.states
    }

    /// Get the final state.
    #[must_use]
    pub fn state(&self) -> &MinimumState {
        self.states.last().unwrap_or_else(|| self.seed.state())
    }

    /// Get the user-facing state (external space).
    #[must_use]
    pub fn user_state(&self) -> &MnUserParameterState {
        &self.user_state
    }

    /// Function value at the minimum.
    #[must_use]
    pub fn fval(&self) -> f64 {
        self.state().fval()
    }

    /// Estimated distance to minimum.
    #[must_use]
    pub fn edm(&self) -> f64 {
        self.state().edm()
    }

    /// Total function calls.
    #[must_use]
    pub fn nfcn(&self) -> usize {
        self.state().nfcn()
    }

    /// Error definition (Up value): 1.0 for chi-square, 0.5 for likelihood.
    #[must_use]
    pub fn up(&self) -> f64 {
        self.up
    }

    /// Whether the minimization converged properly, with finite errors, covariance and EDM.
    ///
    /// ROOT also accepts a fit with an error that is not a number.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.has_converged() && self.edm().is_finite() && self.user_state.has_finite_errors()
    }

    /// Whether the minimization converged, as ROOT's `IsValid`.
    ///
    /// This is enough for a refit of MINOS or of a contour, which uses only the function value.
    pub(crate) fn has_converged(&self) -> bool {
        let state = self.state();
        // A result without a matrix, as from Simplex, can still be valid (ROOT MinimumState.h:67-75).
        let matrix_is_usable =
            state.error().is_valid() || state.error().status() == ErrorMatrixStatus::NotAvailable;
        state.is_valid()
            && matrix_is_usable
            && !self.is_above_max_edm()
            && !self.reached_call_limit
            && !self.is_unproven
    }

    /// Return whether the final parameters are marked valid.
    #[must_use]
    pub fn has_valid_parameters(&self) -> bool {
        self.state().parameters().is_valid()
    }

    /// Return whether the final inverse Hessian was forced positive definite.
    #[must_use]
    pub fn has_made_pos_def_covar(&self) -> bool {
        self.state().error().is_made_pos_def()
    }

    /// Check if the result is above the maximum EDM threshold.
    ///
    /// An EDM that is not a number counts as above, as in ROOT.
    #[must_use]
    pub fn is_above_max_edm(&self) -> bool {
        self.is_above_max_edm || self.edm().is_nan()
    }

    /// Check if the function call limit was reached.
    #[must_use]
    pub fn reached_call_limit(&self) -> bool {
        self.reached_call_limit
    }

    /// Whether `MnLeastSquares` could not show that the result is a minimum. Then it is not valid.
    ///
    /// `MnHesse` does not change this: it gives errors, but it does not look for a lower point.
    #[must_use]
    pub fn is_unproven(&self) -> bool {
        self.is_unproven
    }

    /// Parameter values in external (user) space.
    #[must_use]
    pub fn params(&self) -> Vec<f64> {
        let state = self.state();
        let trafo = self.seed.trafo();
        if state.is_valid() {
            trafo.transform(state.parameters().vec().as_slice())
        } else {
            trafo.params()
        }
    }

    /// Number of variable parameters.
    #[must_use]
    pub fn n_variable_params(&self) -> usize {
        self.seed.n_variable_params()
    }

    /// Set the objective error definition and rebuild external errors and covariance.
    pub fn set_error_def(&mut self, up: f64) {
        self.up = up;
        let mut rebuilt = Self::build_user_state(&self.seed, self.state(), up);
        rebuilt.set_valid(rebuilt.is_valid() && !self.is_unproven);
        self.user_state = rebuilt;
    }

    /// Mark a result whose last test ran out of calls.
    #[must_use]
    pub(crate) fn at_call_limit(mut self) -> Self {
        self.reached_call_limit = true;
        self
    }

    /// Mark a result that a later test could not show to be a minimum.
    #[must_use]
    pub(crate) fn with_failed_test(mut self) -> Self {
        self.is_unproven = true;
        self.user_state.set_valid(false);
        self
    }

    /// Report the calls of a whole search that went on after this minimum.
    #[must_use]
    pub(crate) fn with_nfcn(mut self, nfcn: usize) -> Self {
        if self.states.is_empty() {
            self.states.push(self.seed.state().clone());
        }
        if let Some(last) = self.states.last_mut() {
            last.set_nfcn(nfcn);
        }
        self.user_state.set_nfcn(nfcn);
        self
    }

    /// Replace the user state (used by Hesse to inject covariance info).
    pub fn set_user_state(&mut self, state: MnUserParameterState) {
        self.user_state = state;
    }
}

#[cfg(test)]
mod tests {
    use crate::fcn::FCN;
    use crate::migrad::MnMigrad;

    /// Negative log-likelihood of one measurement with a standard deviation of 3.
    struct Likelihood;

    impl FCN for Likelihood {
        fn value(&self, p: &[f64]) -> f64 {
            (p[0] - 1.0).powi(2) / 18.0
        }

        fn error_def(&self) -> f64 {
            0.5
        }
    }

    #[test]
    fn parameter_errors_scale_with_the_error_definition() {
        let minimum = MnMigrad::new().add("x", 0.0, 1.0).minimize(&Likelihood);
        assert!(minimum.is_valid());
        let error = minimum.user_state().parameter(0).error();
        // The numerical second derivative of a parabola is good to about 1e-6.
        assert!((error - 3.0).abs() < 1e-3, "error = {error}");
    }

    /// The value of a parameter with one error unit of 1 has the variance 2 up / f'' = 9.
    #[test]
    fn the_covariance_scales_with_the_error_definition() {
        let minimum = MnMigrad::new().add("x", 0.0, 1.0).minimize(&Likelihood);
        let variance = minimum.user_state().covariance().unwrap().get(0, 0);
        assert!((variance - 9.0).abs() < 1e-2, "variance = {variance}");
        assert!(minimum.has_valid_parameters());
    }

    #[test]
    fn set_user_state_replaces_the_state() {
        let mut minimum = MnMigrad::new().add("x", 0.0, 1.0).minimize(&Likelihood);
        let mut state = minimum.user_state().clone();
        state.set_fval(42.0);
        minimum.set_user_state(state);
        assert_eq!(minimum.user_state().fval(), 42.0);
    }
}
