// SPDX-License-Identifier: LGPL-2.1-or-later
//! Variable-metric (Migrad) iteration loop with DFP update.
//!
//! Main quasi-Newton iteration: compute step, line search, update gradient,
//! and apply the DFP rank-2 inverse Hessian update.

use nalgebra::DMatrix;

#[cfg(feature = "trace")]
use std::io::Write;

use crate::fcn::FCNGradient;
use crate::gradient::{AnalyticalGradientCalculator, Numerical2PGradientCalculator};
use crate::hesse::calculator as hesse_calculator;
use crate::linesearch::mn_linesearch;
use crate::minimum::error::MinimumError;
use crate::minimum::gradient::FunctionGradient;
use crate::minimum::parameters::MinimumParameters;
use crate::minimum::seed::MinimumSeed;
use crate::minimum::state::MinimumState;
use crate::mn_fcn::MnFcn;
use crate::posdef::force_pos_def;
use crate::precision::MnMachinePrecision;
use crate::strategy::MnStrategy;

/// Run variable metric iterations from a prepared Migrad seed.
/// # Examples
///
/// ```
/// use minuit2::{MinuitParameter, MnStrategy, MnUserTransformation};
/// use minuit2::mn_fcn::MnFcn;
/// let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 0.0, 0.1)]);
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let fcn = MnFcn::new(&f, &trafo);
/// let strategy = MnStrategy::default();
/// let seed = minuit2::migrad::seed::MigradSeedGenerator::generate(&fcn, &trafo, &strategy);
/// let states = minuit2::migrad::builder::VariableMetricBuilder::minimum(&fcn, &seed, &strategy, 1000, 1e-5);
/// assert!(!states.is_empty());
/// assert!((states.last().unwrap().parameters().vec()[0] - 1.0).abs() < 1e-3);
/// ```
#[derive(Debug)]
pub struct VariableMetricBuilder;

/// How a search ended, as ROOT's `FunctionMinimum::Status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BuilderStatus {
    /// The search ended without a reason to reject the result.
    Finished,
    /// The search used up its function calls.
    CallLimit,
    /// The estimated distance to the minimum is still too large.
    AboveMaxEdm,
}

/// Replace the matrix of a state by a positive definite one (ROOT MnPosDef.cxx:22-27).
fn with_pos_def_error(state: &MinimumState, prec: &MnMachinePrecision) -> MinimumState {
    let error = state.error();
    let (matrix, made_pos_def) = force_pos_def(error.matrix().clone(), prec);
    let mut fixed = MinimumError::new(matrix, if made_pos_def { 1.0 } else { error.dcovar() });
    fixed.set_made_pos_def(made_pos_def);
    MinimumState::new(
        state.parameters().clone(),
        fixed,
        state.gradient().clone(),
        state.edm(),
        state.nfcn(),
    )
}

#[cfg(feature = "trace")]
fn trace_iteration(
    iter: usize,
    nfcn: usize,
    fval: f64,
    edm: f64,
    lambda: f64,
    grad_norm: f64,
    dcovar: f64,
) {
    let Ok(path) = std::env::var("MINUIT2_RS_TRACE_JSONL") else {
        return;
    };
    if path.is_empty() {
        return;
    }
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    else {
        return;
    };
    let _ = writeln!(
        file,
        "{{\"runner\":\"minuit2-rs\",\"iter\":{iter},\"nfcn\":{nfcn},\"fval\":{fval:.17},\"edm\":{edm:.17},\"lambda\":{lambda:.17},\"grad_norm\":{grad_norm:.17},\"dcovar\":{dcovar:.17}}}",
    );
}

#[cfg(not(feature = "trace"))]
#[inline]
fn trace_iteration(
    _iter: usize,
    _nfcn: usize,
    _fval: f64,
    _edm: f64,
    _lambda: f64,
    _grad_norm: f64,
    _dcovar: f64,
) {
}

impl VariableMetricBuilder {
    /// Top-level Migrad minimization: run iterations, and continue from Hesse if needed.
    ///
    /// Returns the iteration history as a `Vec<MinimumState>`.
    pub fn minimum(
        fcn: &MnFcn,
        seed: &MinimumSeed,
        strategy: &MnStrategy,
        maxfcn: usize,
        edmval: f64,
    ) -> Vec<MinimumState> {
        Self::run(fcn, seed, strategy, maxfcn, edmval).0
    }

    /// Top-level Migrad minimization with external analytical gradients.
    ///
    /// An internal gradient provider returns an empty iteration history.
    pub fn minimum_with_gradient(
        fcn: &MnFcn,
        gradient_fcn: &dyn FCNGradient,
        seed: &MinimumSeed,
        strategy: &MnStrategy,
        maxfcn: usize,
        edmval: f64,
    ) -> Vec<MinimumState> {
        Self::run_with_gradient(fcn, gradient_fcn, seed, strategy, maxfcn, edmval).0
    }

    /// Run the search with numerical gradients, and tell how it ended.
    pub(crate) fn run(
        fcn: &MnFcn,
        seed: &MinimumSeed,
        strategy: &MnStrategy,
        maxfcn: usize,
        edmval: f64,
    ) -> (Vec<MinimumState>, BuilderStatus) {
        let grad_calc = Numerical2PGradientCalculator::new(*strategy);
        let next_grad = |p: &MinimumParameters, prev: &FunctionGradient| {
            grad_calc.compute_with_previous(fcn, p, seed.trafo(), prev)
        };
        Self::run_passes(fcn, seed, strategy, maxfcn, edmval, next_grad)
    }

    /// Run the search with external analytical gradients, and tell how it ended.
    pub(crate) fn run_with_gradient(
        fcn: &MnFcn,
        gradient_fcn: &dyn FCNGradient,
        seed: &MinimumSeed,
        strategy: &MnStrategy,
        maxfcn: usize,
        edmval: f64,
    ) -> (Vec<MinimumState>, BuilderStatus) {
        if !AnalyticalGradientCalculator::supports_derivative_space(gradient_fcn) {
            return (Vec::new(), BuilderStatus::Finished);
        }
        let next_grad = |p: &MinimumParameters, _prev: &FunctionGradient| {
            AnalyticalGradientCalculator::compute(gradient_fcn, seed.trafo(), p)
        };
        Self::run_passes(fcn, seed, strategy, maxfcn, edmval, next_grad)
    }

    /// Run variable-metric passes, and continue from the Hesse state while
    /// ROOT's check says that more work is needed (VariableMetricBuilder.cxx:49-203).
    ///
    /// `next_grad(new_params, prev_grad)` computes the gradient at `new_params`;
    /// the numerical strategy uses `prev_grad` for step-size warm-starting while
    /// the analytical strategy ignores it.
    #[expect(
        clippy::cast_precision_loss,
        reason = "keeps the call budget rounding of the ROOT reference"
    )]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "keeps the operation order of the ROOT reference"
    )]
    #[expect(clippy::cast_sign_loss, reason = "the call budget is nonnegative")]
    fn run_passes(
        fcn: &MnFcn,
        seed: &MinimumSeed,
        strategy: &MnStrategy,
        maxfcn: usize,
        edmval: f64,
        mut next_grad: impl FnMut(&MinimumParameters, &FunctionGradient) -> FunctionGradient,
    ) -> (Vec<MinimumState>, BuilderStatus) {
        // ROOT returns the seed when no parameter is free, or when its matrix is
        // not positive definite.
        if seed.n_variable_params() == 0 || !seed.is_valid() || seed.edm() < 0.0 {
            return (Vec::new(), BuilderStatus::Finished);
        }

        // Emit the seed once, before any continuation passes.
        trace_iteration(
            0,
            seed.nfcn(),
            seed.fval(),
            seed.edm(),
            0.0,
            seed.gradient().grad().norm(),
            seed.error().dcovar(),
        );
        let mut trace_iter = 1;
        let mut states: Vec<MinimumState> = Vec::new();
        let mut pass_limit = maxfcn;
        let mut first_pass = true;

        // ROOT verifies a nominally converged result with MnHesse for strategy
        // >= 2, and for strategy 1 when the updated covariance is still
        // uncertain (`Dcovar() > 0.05`). If Hesse raises the EDM above the
        // tolerance and above the machine-accuracy floor, the search continues
        // from the Hesse state with a 30% larger call budget. Hahn1's first
        // pass stops in a local basin without this continuation.
        loop {
            let start = states.last().unwrap_or_else(|| seed.state());
            let (new_states, stop) = Self::iterate(
                fcn,
                start,
                seed.precision(),
                pass_limit,
                edmval,
                &mut next_grad,
                &mut trace_iter,
            );
            if states.is_empty() {
                states = new_states;
            } else {
                states.extend(new_states);
            }
            let last = states.last().unwrap_or_else(|| seed.state());

            // A continuation that does not converge ends the search.
            if stop == BuilderStatus::CallLimit
                || (!first_pass && stop == BuilderStatus::AboveMaxEdm)
                || last.edm().is_nan()
                || !last.gradient().is_valid()
            {
                return (states, stop);
            }

            let mut edm = last.edm();
            let mut iterate_again = false;
            let mut call_limit_in_hesse = false;
            if strategy.strategy() >= 2
                || (strategy.strategy() == 1 && last.error().dcovar() > 0.05)
            {
                let mut hesse_strategy = *strategy;
                hesse_strategy.set_hessian_force_pos_def(1);
                let hesse =
                    hesse_calculator::calculate(fcn, last, seed.trafo(), &hesse_strategy, maxfcn)
                        .state;
                if hesse.is_valid() && hesse.error().is_valid() {
                    edm = hesse.edm();
                    let machine_limit = (seed.precision().eps2() * hesse.fval()).abs();
                    iterate_again = edm > edmval && edm >= machine_limit;
                } else {
                    call_limit_in_hesse = hesse.error().has_reached_call_limit();
                }
                states.push(hesse);
            }

            if iterate_again {
                if first_pass {
                    pass_limit = (maxfcn as f64 * 1.3) as usize;
                }
                first_pass = false;
                continue;
            }

            let stop = if edm > 10.0 * edmval || edm.is_nan() {
                BuilderStatus::AboveMaxEdm
            } else if call_limit_in_hesse {
                BuilderStatus::CallLimit
            } else {
                BuilderStatus::Finished
            };
            return (states, stop);
        }
    }

    /// Core quasi-Newton iteration: Newton step → pos-def fallback → line search
    /// → gradient update (via `next_grad`) → DFP update → EDM check.
    #[expect(
        clippy::too_many_lines,
        reason = "keeps the iteration and stopping branches together in reference order"
    )]
    fn iterate(
        fcn: &MnFcn,
        start: &MinimumState,
        prec: &MnMachinePrecision,
        maxfcn: usize,
        edmval: f64,
        next_grad: &mut impl FnMut(&MinimumParameters, &FunctionGradient) -> FunctionGradient,
        trace_iter: &mut usize,
    ) -> (Vec<MinimumState>, BuilderStatus) {
        let mut edm = start.edm() * (1.0 + 3.0 * start.error().dcovar());
        let mut states = Vec::new();

        loop {
            let mut s0 = states.last().unwrap_or(start);
            // 1. A zero gradient gives no direction to search in.
            let g = s0.gradient().grad();
            if g.dot(g) <= 0.0 {
                break;
            }

            // 2. Newton step: step = -V * grad. Its slope must be negative.
            //    If not, make V positive definite, and stop if that is not enough.
            let mut step = -(s0.error().matrix() * g);
            let mut gdel = step.dot(g);
            let repaired_direction;
            if gdel > 0.0 {
                repaired_direction = with_pos_def_error(s0, prec);
                s0 = &repaired_direction;
                let g = s0.gradient().grad();
                step = -(s0.error().matrix() * g);
                gdel = step.dot(g);
                if gdel > 0.0 {
                    states.push(repaired_direction);
                    return (states, BuilderStatus::Finished);
                }
            }

            // 3. Line search: parabolic interpolation along the step
            let ls_result = mn_linesearch(fcn, s0.parameters(), &step, gdel, prec);
            let lambda = ls_result.x;
            let f_new = ls_result.y;

            // 4. No-improvement guard: stop at a machine-precision plateau, and
            //    keep the point of the last gradient and matrix.
            if (f_new - s0.fval()).abs() <= s0.fval().abs() * prec.eps() {
                trace_iteration(
                    *trace_iter,
                    fcn.num_of_calls(),
                    f_new,
                    s0.edm(),
                    lambda,
                    s0.gradient().grad().norm(),
                    s0.error().dcovar(),
                );
                *trace_iter = trace_iter.saturating_add(1);
                states.push(MinimumState::new(
                    s0.parameters().clone(),
                    s0.error().clone(),
                    s0.gradient().clone(),
                    s0.edm(),
                    fcn.num_of_calls(),
                ));
                break;
            }

            // 5. Advance parameters, and compute the gradient there.
            //    ROOT stores no step here: the error of a fit without a valid
            //    matrix is not the length of the last line search.
            step *= lambda;
            let new_params =
                MinimumParameters::with_step(s0.parameters().vec() + &step, step, f_new);
            let new_gradient = next_grad(&new_params, s0.gradient());

            // 6. Estimate EDM with the covariance before its update, as ROOT does
            //    (VariableMetricBuilder.cxx:291-312). Only the convergence check
            //    corrects it by `(1 + 3 * e.Dcovar())`.
            let new_g = new_gradient.grad();
            if !new_gradient.is_valid() {
                // A user gradient without every free parameter gives no estimate.
                // It stays in the state, so that Hesse rejects the point.
                states.push(MinimumState::new(
                    s0.parameters().clone(),
                    s0.error().clone(),
                    new_gradient,
                    f64::NAN,
                    fcn.num_of_calls(),
                ));
                return (states, BuilderStatus::AboveMaxEdm);
            }
            edm = 0.5 * new_g.dot(&(s0.error().matrix() * new_g));
            if edm.is_nan() {
                // ROOT returns the last good point here, and marks it as valid
                // although the function has no usable derivative beyond it.
                states.push(MinimumState::new(
                    s0.parameters().clone(),
                    s0.error().clone(),
                    s0.gradient().clone(),
                    f64::NAN,
                    fcn.num_of_calls(),
                ));
                return (states, BuilderStatus::AboveMaxEdm);
            }
            let repaired_distance;
            if edm < 0.0 {
                repaired_distance = with_pos_def_error(s0, prec);
                s0 = &repaired_distance;
                edm = 0.5 * new_g.dot(&(s0.error().matrix() * new_g));
                if edm < 0.0 {
                    states.push(repaired_distance);
                    return (states, BuilderStatus::Finished);
                }
            }

            // 7. DFP rank-2 update of the inverse Hessian approximation
            let new_error = Self::updated_error(
                s0.error(),
                &new_params,
                s0.parameters(),
                &new_gradient,
                s0.gradient(),
            );
            let new_dcovar = new_error.dcovar();

            trace_iteration(
                *trace_iter,
                fcn.num_of_calls(),
                new_params.fval(),
                edm,
                lambda,
                new_gradient.grad().norm(),
                new_dcovar,
            );
            *trace_iter = trace_iter.saturating_add(1);
            states.push(MinimumState::new(
                new_params,
                new_error,
                new_gradient,
                edm,
                fcn.num_of_calls(),
            ));

            edm *= 1.0 + 3.0 * new_dcovar;
            if edm <= edmval || fcn.num_of_calls() >= maxfcn {
                break;
            }
        }

        let last = states.last().unwrap_or(start);
        let stop = if fcn.num_of_calls() >= maxfcn {
            BuilderStatus::CallLimit
        } else if edm > edmval && edm >= 10.0 * edmval && edm >= (prec.eps2() * last.fval()).abs() {
            BuilderStatus::AboveMaxEdm
        } else {
            BuilderStatus::Finished
        };
        (states, stop)
    }

    /// Rank-2 DFP update of the inverse Hessian approximation.
    ///
    /// Returns `(V_new, dcovar)` where `dcovar` measures how much the matrix changed.
    #[must_use]
    pub fn update(
        error: &MinimumError,
        p_new: &MinimumParameters,
        p_old: &MinimumParameters,
        g_new: &FunctionGradient,
        g_old: &FunctionGradient,
    ) -> (DMatrix<f64>, f64) {
        let updated = Self::updated_error(error, p_new, p_old, g_new, g_old);
        (updated.matrix().clone(), updated.dcovar())
    }

    /// Return the number of rows in the internal inverse Hessian.
    #[must_use]
    pub fn nrow(error: &MinimumError) -> usize {
        error.matrix().nrows()
    }

    /// Return whether any diagonal second derivative is nonpositive, including zero.
    #[must_use]
    pub fn has_negative_g2(gradient: &FunctionGradient) -> bool {
        gradient.g2().iter().any(|g2| *g2 <= 0.0)
    }

    /// Append an iteration state to the stored history.
    pub fn add_result(states: &mut Vec<MinimumState>, state: MinimumState) {
        states.push(state);
    }

    #[expect(
        clippy::manual_midpoint,
        reason = "keeps the operation order of the ROOT reference"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "the dot products require dx and vg to match both dimensions of v"
    )]
    fn updated_error(
        error: &MinimumError,
        p_new: &MinimumParameters,
        p_old: &MinimumParameters,
        g_new: &FunctionGradient,
        g_old: &FunctionGradient,
    ) -> MinimumError {
        let v = error.matrix();

        let dx = p_new.vec() - p_old.vec();
        let dg = g_new.grad() - g_old.grad();

        // delgam = dx · dg  (curvature along the step)
        let delgam = dx.dot(&dg);

        // vg = V * dg;  gvg = dg^T * V * dg
        let vg = v * &dg;
        let gvg = dg.dot(&vg);

        // ROOT Minuit2's DavidonErrorUpdator only skips the update for
        // `delgam == 0` or `gvg <= 0`; for `delgam < 0` it warns but still
        // applies the Davidon formula (ROOT v6-36-08,
        // math/minuit2/src/DavidonErrorUpdator.cxx:42-78).  Preserving that
        // negative-curvature update is important for difficult trajectories
        // such as Hahn1, where dropping it changes the quasi-Newton path.
        if delgam == 0.0 || gvg <= 0.0 {
            return error.clone();
        }

        // Apply the outer products in one column-major pass. Only the result
        // needs matrix storage. The two sums visit the upper triangle in order.
        let correction = (delgam > gvg).then(|| dx.zip_map(&vg, |x, y| x / delgam - y / gvg));
        let mut v_new = v.clone();
        let mut sum_upd = 0.0;
        let mut sum_new = 0.0;
        for (col, mut column) in v_new.column_iter_mut().enumerate() {
            for (row, element) in column.iter_mut().enumerate() {
                let mut change = dx[row] * dx[col] / delgam - vg[row] * vg[col] / gvg;
                if let Some(flnu) = &correction {
                    // Scale the row first. Mirroring the other triangle can
                    // change the rounding of this product.
                    change += (flnu[row] * gvg) * flnu[col];
                }
                *element += change;
                if row <= col {
                    sum_upd += change.abs();
                    sum_new += element.abs();
                }
            }
        }
        let dcovar = if sum_new > 0.0 {
            0.5 * (error.dcovar() + sum_upd / sum_new)
        } else {
            error.dcovar()
        };

        MinimumError::new(v_new, dcovar)
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::DVector;

    use super::*;
    use crate::parameter::MinuitParameter;
    use crate::user_transformation::MnUserTransformation;

    fn vector(values: [f64; 2]) -> DVector<f64> {
        DVector::from_row_slice(&values)
    }

    fn gradient(grad: [f64; 2], g2: [f64; 2]) -> FunctionGradient {
        FunctionGradient::new(vector(grad), vector(g2), vector([1e-3; 2]))
    }

    fn free() -> MnUserTransformation {
        MnUserTransformation::new(vec![
            MinuitParameter::new(0, "x", 0.0, 0.1),
            MinuitParameter::new(1, "y", 0.0, 0.1),
        ])
    }

    /// A start at the origin, where the function is 1.
    fn state(
        grad: [f64; 2],
        variances: [f64; 2],
        dcovar: f64,
        edm: f64,
        nfcn: usize,
    ) -> MinimumState {
        MinimumState::new(
            MinimumParameters::new(vector([0.0; 2]), 1.0),
            MinimumError::new(DMatrix::from_diagonal(&vector(variances)), dcovar),
            gradient(grad, [2.0; 2]),
            edm,
            nfcn,
        )
    }

    /// A start without a slope ends the search. Its EDM then counts with the uncertainty of
    /// the covariance: `edm * (1 + 3 * dcovar)`, against 10 times the goal.
    #[test]
    fn an_uncertain_covariance_enlarges_the_distance_of_the_start() {
        let trafo = free();
        let flat = |_: &[f64]| 1.0;
        let fcn = MnFcn::new(&flat, &trafo);
        let end = |edm| {
            let start = state([0.0; 2], [1.0; 2], 0.5, edm, 1);
            let (states, stop) = VariableMetricBuilder::iterate(
                &fcn,
                &start,
                trafo.precision(),
                100,
                1.0,
                &mut |_, _| gradient([0.0; 2], [2.0; 2]),
                &mut 1,
            );
            assert!(states.is_empty());
            stop
        };
        // 4 * 2.5 is just large enough. 3.5 * 2.5 is above the goal, but by less than 10 times.
        assert_eq!(end(4.0), BuilderStatus::AboveMaxEdm);
        assert_eq!(end(3.5), BuilderStatus::Finished);
    }

    /// The new slope can point where the matrix has a negative variance. The matrix is then made
    /// positive definite, and the distance to the minimum is estimated again.
    #[test]
    fn a_negative_distance_makes_the_matrix_positive_definite() {
        let trafo = free();
        let falls = |p: &[f64]| (p[0] + 1.0).powi(2) + p[1];
        let fcn = MnFcn::new(&falls, &trafo);
        let start = state([2.0, 0.0], [0.5, -1.0], 0.0, 1.0, 1);
        let (states, _) = VariableMetricBuilder::iterate(
            &fcn,
            &start,
            trafo.precision(),
            // The first step uses all calls.
            1,
            1e-4,
            &mut |_, _| gradient([0.0, 1.0], [2.0; 2]),
            &mut 1,
        );
        let [end] = &states[..] else {
            panic!("one step, not {}", states.len());
        };
        assert!(end.edm() > 0.0, "{}", end.edm());
        assert!(end.error().matrix().clone().cholesky().is_some());
    }

    /// A slope that is not a number ends the fit. Hesse must not repair the last point.
    #[test]
    fn a_distance_that_is_not_a_number_ends_the_search_without_hesse() {
        let trafo = free();
        let bowl = |p: &[f64]| (p[0] + 1.0).powi(2) + p[1] * p[1];
        let fcn = MnFcn::new(&bowl, &trafo);
        let start = state([2.0, 0.0], [0.5; 2], 0.0, 1.0, 1);
        let seed = MinimumSeed::new(start, trafo.clone());
        let (states, stop) = VariableMetricBuilder::run_passes(
            &fcn,
            &seed,
            &MnStrategy::new(2),
            1000,
            1e-4,
            |_, _| gradient([f64::NAN; 2], [2.0; 2]),
        );
        assert_eq!(stop, BuilderStatus::AboveMaxEdm);
        assert_eq!(states.len(), 1);
    }

    #[test]
    fn small_helpers_tell_what_they_name() {
        let error = MinimumError::new(DMatrix::identity(3, 3), 0.0);
        assert_eq!(VariableMetricBuilder::nrow(&error), 3);
        let is_negative = |g2| VariableMetricBuilder::has_negative_g2(&gradient([0.0; 2], g2));
        assert!(!is_negative([1.0, 2.0]));
        assert!(is_negative([1.0, 0.0]));
        assert!(is_negative([-1.0, 2.0]));
        let mut states = Vec::new();
        VariableMetricBuilder::add_result(&mut states, state([0.0; 2], [1.0; 2], 0.0, 0.0, 7));
        assert_eq!(states.last().map(MinimumState::nfcn), Some(7));
    }
}
