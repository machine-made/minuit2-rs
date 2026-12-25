// SPDX-License-Identifier: LGPL-2.1-or-later
//! `VariableMetricMinimizer`: composes seed generator + builder.
//!
//! Orchestrates the Migrad minimization by generating the seed, then running
//! the `VariableMetricBuilder` loop.

use nalgebra::DMatrix;

use super::builder::{BuilderStatus, VariableMetricBuilder};
use super::limits::leave_wrong_limits;
use super::seed::MigradSeedGenerator;
use crate::fcn::FCNGradient;
use crate::minimum::FunctionMinimum;
use crate::minimum::seed::MinimumSeed;
use crate::minimum::state::MinimumState;
use crate::mn_fcn::MnFcn;
use crate::precision::MnMachinePrecision;
use crate::strategy::MnStrategy;
use crate::user_transformation::MnUserTransformation;

/// Compose Migrad seed generation and variable metric iterations.
/// # Examples
///
/// ```
/// use minuit2::{MinuitParameter, MnStrategy, MnUserTransformation};
/// use minuit2::mn_fcn::MnFcn;
/// let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 0.0, 0.1)]);
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let fcn = MnFcn::new(&f, &trafo);
/// let strategy = MnStrategy::default();
/// let minimum = minuit2::migrad::minimizer::VariableMetricMinimizer::minimize(&fcn, &trafo, &strategy, 1000, 0.1);
/// assert!((minimum.params()[0] - 1.0).abs() < 1e-3);
/// ```
#[derive(Debug)]
pub struct VariableMetricMinimizer;

impl VariableMetricMinimizer {
    /// Minimize using numerical gradients (central differences).
    pub fn minimize(
        fcn: &MnFcn,
        trafo: &MnUserTransformation,
        strategy: &MnStrategy,
        maxfcn: usize,
        tolerance: f64,
    ) -> FunctionMinimum {
        Self::minimize_from(fcn, trafo, strategy, maxfcn, tolerance, None)
    }

    /// Minimize with numerical gradients, starting from a known inverse Hessian if there is one.
    pub(crate) fn minimize_from(
        fcn: &MnFcn,
        trafo: &MnUserTransformation,
        strategy: &MnStrategy,
        maxfcn: usize,
        tolerance: f64,
        known: Option<&DMatrix<f64>>,
    ) -> FunctionMinimum {
        let up = fcn.error_def();

        // Generate seed: FCN eval + numerical gradient + V₀
        let seed = MigradSeedGenerator::generate_from(fcn, trafo, strategy, known);

        // ROOT checks the budget after the whole seed, before iterating
        // (ModularFunctionMinimizer.cxx:79-85).
        if fcn.num_of_calls() >= maxfcn {
            return FunctionMinimum::with_call_limit(seed, Vec::new(), up);
        }

        if !seed.is_valid() {
            return FunctionMinimum::new(seed, Vec::new(), up);
        }

        let edmval = edm_goal(tolerance, up, seed.precision());

        // Run variable-metric iteration
        let (states, stop) = VariableMetricBuilder::run(fcn, &seed, strategy, maxfcn, edmval);
        let restart = |start: &MnUserTransformation| {
            let seed = MigradSeedGenerator::generate(fcn, start, strategy);
            let mut states = vec![seed.state().clone()];
            if fcn.num_of_calls() >= maxfcn {
                return (states, BuilderStatus::CallLimit);
            }
            let (more, stop) = VariableMetricBuilder::run(fcn, &seed, strategy, maxfcn, edmval);
            states.extend(more);
            (states, stop)
        };
        let (states, stop) =
            leave_wrong_limits(fcn, &seed, states, stop, maxfcn, edmval, false, restart);

        with_status(seed, states, up, stop)
    }

    /// Minimize using analytical gradients provided by the user.
    pub fn minimize_with_gradient(
        fcn: &dyn FCNGradient,
        trafo: &MnUserTransformation,
        strategy: &MnStrategy,
        maxfcn: usize,
        tolerance: f64,
    ) -> FunctionMinimum {
        let up = fcn.error_def();

        // Generate seed: FCN eval + analytical gradient + V₀
        let seed = MigradSeedGenerator::generate_with_gradient(fcn, trafo, strategy);

        if !seed.is_valid() {
            return FunctionMinimum::new(seed, Vec::new(), up);
        }

        if seed.nfcn() >= maxfcn {
            return FunctionMinimum::with_call_limit(seed, Vec::new(), up);
        }

        let edmval = edm_goal(tolerance, up, seed.precision());

        // Continue the seed's count through iteration and Hesse verification.
        let mn_fcn = MnFcn::with_num_calls(fcn, trafo, seed.nfcn());

        // Run variable-metric iteration with analytical gradient calculator
        let (states, stop) =
            VariableMetricBuilder::run_with_gradient(&mn_fcn, fcn, &seed, strategy, maxfcn, edmval);
        let restart = |start: &MnUserTransformation| {
            let own = MigradSeedGenerator::generate_with_gradient(fcn, start, strategy);
            // That seed counts only its own calls.
            mn_fcn.add_calls(own.nfcn());
            let mut state = own.state().clone();
            state.set_nfcn(mn_fcn.num_of_calls());
            let mut states = vec![state.clone()];
            if mn_fcn.num_of_calls() >= maxfcn {
                return (states, BuilderStatus::CallLimit);
            }
            let seed = MinimumSeed::new(state, start.clone());
            let (more, stop) = VariableMetricBuilder::run_with_gradient(
                &mn_fcn, fcn, &seed, strategy, maxfcn, edmval,
            );
            states.extend(more);
            (states, stop)
        };
        let (states, stop) =
            leave_wrong_limits(&mn_fcn, &seed, states, stop, maxfcn, edmval, true, restart);

        with_status(seed, states, up, stop)
    }
}

/// EDM at which the search stops. ROOT never lets the tolerance times `up` fall
/// below `eps2` (ModularFunctionMinimizer.cxx:73-76). The factor 0.002 is the one
/// of the original Fortran Minuit.
fn edm_goal(tolerance: f64, up: f64, precision: &MnMachinePrecision) -> f64 {
    (tolerance * up).max(precision.eps2()) * 0.002
}

/// Build the result that belongs to the way the search ended.
fn with_status(
    seed: MinimumSeed,
    states: Vec<MinimumState>,
    up: f64,
    stop: BuilderStatus,
) -> FunctionMinimum {
    match stop {
        BuilderStatus::Finished => FunctionMinimum::new(seed, states, up),
        BuilderStatus::CallLimit => FunctionMinimum::with_call_limit(seed, states, up),
        BuilderStatus::AboveMaxEdm => FunctionMinimum::above_max_edm(seed, states, up),
    }
}
