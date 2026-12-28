// SPDX-License-Identifier: LGPL-2.1-or-later
//! `MnCross`: result of a single crossing-point search.
//!
//! Contains the crossing multiplier, user parameter state, number of function
//! calls, and status flags.

use crate::user_parameter_state::MnUserParameterState;

/// Result of searching for one crossing point (upper or lower).
/// # Examples
///
/// ```
/// use minuit2::minos::MnCross;
/// let crossing = MnCross::call_limit_reached(25);
/// assert!(crossing.at_max_fcn());
/// assert!(!crossing.is_valid());
/// assert_eq!(crossing.nfcn(), 25);
/// ```
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the public signature stays as it is"
)]
pub struct MnCross {
    /// Crossing parameter multiplier.
    value: f64,
    /// Parameter state of the last refit.
    state: MnUserParameterState,
    /// Number of function calls used.
    nfcn: usize,
    /// Whether the crossing was found successfully.
    valid: bool,
    /// Whether the crossing is at a parameter limit.
    is_at_limit: bool,
    /// Whether the function call limit was reached.
    is_at_max_fcn: bool,
    /// Whether a new minimum was found during the search.
    new_minimum: bool,
}

impl MnCross {
    /// Successful crossing result.
    #[must_use]
    pub fn valid(value: f64, state: MnUserParameterState, nfcn: usize) -> Self {
        Self {
            value,
            state,
            nfcn,
            valid: true,
            is_at_limit: false,
            is_at_max_fcn: false,
            new_minimum: false,
        }
    }

    /// Crossing at a parameter limit.
    #[must_use]
    pub fn limit_reached(nfcn: usize) -> Self {
        Self {
            value: 0.0,
            state: MnUserParameterState::new(crate::user_parameters::MnUserParameters::new()),
            nfcn,
            valid: false,
            is_at_limit: true,
            is_at_max_fcn: false,
            new_minimum: false,
        }
    }

    pub(super) fn bounded_endpoint(value: f64, state: MnUserParameterState, nfcn: usize) -> Self {
        Self {
            is_at_limit: true,
            ..Self::valid(value, state, nfcn)
        }
    }

    pub(super) fn call_limit_with_state(state: MnUserParameterState, nfcn: usize) -> Self {
        Self {
            state,
            ..Self::call_limit_reached(nfcn)
        }
    }

    /// Call limit reached.
    #[must_use]
    pub fn call_limit_reached(nfcn: usize) -> Self {
        Self {
            value: 0.0,
            state: MnUserParameterState::new(crate::user_parameters::MnUserParameters::new()),
            nfcn,
            valid: false,
            is_at_limit: false,
            is_at_max_fcn: true,
            new_minimum: false,
        }
    }

    /// A new minimum was found (original minimum is no longer valid).
    #[must_use]
    pub fn new_minimum_found(state: MnUserParameterState, nfcn: usize) -> Self {
        Self {
            value: 0.0,
            state,
            nfcn,
            valid: false,
            is_at_limit: false,
            is_at_max_fcn: false,
            new_minimum: true,
        }
    }

    /// Invalid result (generic failure).
    #[must_use]
    pub fn invalid(nfcn: usize) -> Self {
        Self {
            value: 0.0,
            state: MnUserParameterState::new(crate::user_parameters::MnUserParameters::new()),
            nfcn,
            valid: false,
            is_at_limit: false,
            is_at_max_fcn: false,
            new_minimum: false,
        }
    }

    /// Get the crossing value (multiplier).
    #[must_use]
    pub fn value(&self) -> f64 {
        self.value
    }

    /// Return the external parameter state of the last refit, close to the crossing.
    ///
    /// As in ROOT, the search can place the crossing between two refits.
    #[must_use]
    pub fn state(&self) -> &MnUserParameterState {
        &self.state
    }

    /// Return the number of objective evaluations.
    #[must_use]
    pub fn nfcn(&self) -> usize {
        self.nfcn
    }

    /// Check if the crossing was found successfully.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    /// Check if the crossing is at a parameter limit.
    #[must_use]
    pub fn at_limit(&self) -> bool {
        self.is_at_limit
    }

    /// Return whether the crossing search reached its call limit.
    #[must_use]
    pub fn at_max_fcn(&self) -> bool {
        self.is_at_max_fcn
    }

    /// Check if a new minimum was found during the search.
    #[must_use]
    pub fn new_minimum(&self) -> bool {
        self.new_minimum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::user_parameters::MnUserParameters;

    #[test]
    fn a_call_limit_can_keep_the_state_of_the_last_refit() {
        let mut parameters = MnUserParameters::new();
        parameters.add("x", 2.5, 0.1);
        let state = MnUserParameterState::new(parameters);
        let cross = MnCross::call_limit_with_state(state.clone(), 9);
        assert!(cross.at_max_fcn() && !cross.is_valid());
        assert_eq!(cross.nfcn(), 9);
        // Zero tolerance: a copy of the value.
        assert_eq!(cross.state().parameter(0).value(), 2.5);
        let new_minimum = MnCross::new_minimum_found(state, 9);
        assert!(new_minimum.new_minimum() && !new_minimum.at_max_fcn());
        assert_eq!(new_minimum.nfcn(), 9);
    }
}
