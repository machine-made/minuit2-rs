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
            user_state,
        }
    }

    fn build_user_state(seed: &MinimumSeed, last: &MinimumState, up: f64) -> MnUserParameterState {
        let trafo = seed.trafo();
        let internal = last.parameters().vec().as_slice();
        let valid = last.is_valid();
        let external = if valid {
            trafo.transform(internal)
        } else {
            trafo.params()
        };
        let cov_is_valid = valid && last.error().is_valid();
        let mut ext_cov_opt = if cov_is_valid {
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

            let err = if cov_is_valid {
                Self::transformed_error(trafo, i, internal, last, up)
            } else if !valid {
                p.error()
            } else if let (ErrorMatrixStatus::NotAvailable, Some(int_i)) =
                (last.error().status(), trafo.int_of_ext(i))
            {
                // MnUserParameterState(MinimumState, ...): without an error matrix the
                // error is Parameters().Dirin(), mapped by Int2extError.
                Self::step_error(trafo, i, int_i, internal, last)
            } else {
                p.error()
            };
            Self::add_parameter_from_state(&mut uparams, p, external[i], err);
        }

        let mut state = MnUserParameterState::new(uparams);
        state.set_fval(last.fval());
        state.set_edm(last.edm());
        state.set_nfcn(last.nfcn());
        state.set_valid(valid);

        if let Some(ext_cov) = ext_cov_opt.take() {
            state.set_covariance(ext_cov.clone());
            let n = ext_cov.nrow();
            let mut cov_mat = nalgebra::DMatrix::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    cov_mat[(i, j)] = ext_cov.get(i, j);
                }
            }
            let (gcc, _) = global_correlation_coefficients(&cov_mat);
            state.set_global_cc(gcc);
        }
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

    fn transformed_error(
        trafo: &crate::user_transformation::MnUserTransformation,
        i: usize,
        internal: &[f64],
        last: &MinimumState,
        up: f64,
    ) -> f64 {
        let int_i = trafo
            .int_of_ext(i)
            .expect("variable parameter must map to internal index");
        let sigma_int = (2.0 * up * last.error().matrix()[(int_i, int_i)]).sqrt();
        trafo.int2ext_error(i, internal[int_i], sigma_int)
    }

    fn step_error(
        trafo: &crate::user_transformation::MnUserTransformation,
        i: usize,
        int_i: usize,
        internal: &[f64],
        last: &MinimumState,
    ) -> f64 {
        trafo.int2ext_error(i, internal[int_i], last.parameters().step()[int_i])
    }

    // --- Accessors ---

    /// Get the initial seed.
    #[must_use]
    pub fn seed(&self) -> &MinimumSeed {
        &self.seed
    }

    /// Return the saved iteration states, excluding the seed.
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

    /// Whether the minimization converged properly.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.state().is_valid() && !self.is_above_max_edm && !self.reached_call_limit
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
    #[must_use]
    pub fn is_above_max_edm(&self) -> bool {
        self.is_above_max_edm
    }

    /// Check if the function call limit was reached.
    #[must_use]
    pub fn reached_call_limit(&self) -> bool {
        self.reached_call_limit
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
        let rebuilt = Self::build_user_state(&self.seed, self.state(), up);
        self.user_state = rebuilt;
    }

    /// Replace the user state (used by Hesse to inject covariance info).
    pub fn set_user_state(&mut self, state: MnUserParameterState) {
        self.user_state = state;
    }
}
