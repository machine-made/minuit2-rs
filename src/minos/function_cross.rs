// SPDX-License-Identifier: LGPL-2.1-or-later
//! `MnFunctionCross`: crossing-point finder.
//!
//! Finds the point where the function value equals `fmin + Up`.
//! Migrad runs with the scanned parameter fixed.
//! A first fit inside the crossing tolerance is the returned crossing.

use nalgebra::DMatrix;

use crate::covariance_squeeze::squeeze_error;
use crate::fcn::FCN;
use crate::migrad::MnMigrad;
use crate::minimum::FunctionMinimum;
use crate::minimum::error::MinimumError;
use crate::parameter::MinuitParameter;
use crate::strategy::MnStrategy;
use crate::user_parameter_state::MnUserParameterState;

use super::cross::MnCross;
use super::search::{CrossingSearch, SearchError, TOLERANCE, Trial};

/// Find where F(par) = Fmin + Up along one parameter direction.
///
/// # Parameters
/// - `fcn`: the user function
/// - `minimum`: the current minimum
/// - `par`: external parameter index being scanned
/// - `pmid`: midpoint parameter value (starting point for scan)
/// - `pdir`: scan direction magnitude
/// - `tlr`: Migrad tolerance. The crossing tolerance is 0.01.
/// - `maxcalls`: maximum function calls
/// - `strategy`: minimization strategy
#[expect(
    clippy::too_many_arguments,
    reason = "the public signature stays as it is"
)]
pub fn find_crossing(
    fcn: &dyn FCN,
    minimum: &FunctionMinimum,
    par: usize,
    pmid: f64,
    pdir: f64,
    tlr: f64,
    maxcalls: usize,
    strategy: &MnStrategy,
) -> MnCross {
    if !pdir.is_finite() || pdir.abs() <= 0.0 {
        return MnCross::invalid(0);
    }
    let up = minimum.up();
    let fmin = minimum.fval();

    // Use lower strategy for internal Migrad calls
    let mgr_strategy = MnStrategy::new(strategy.strategy().saturating_sub(1));
    // ROOT uses the caller tolerance only for Migrad.
    // The crossing tolerance is fixed.
    let mgr_tlr = 0.5 * tlr;
    let tlf = TOLERANCE * up;

    let p = minimum.user_state().parameter(par);
    let line = CrossingLine::new(p, pmid, pdir);
    let mut nfcn_total = 0;
    let mut last = None;
    // Each refit starts from the result of the last one.
    let mut start = RefitStart::new(minimum).with_values(correlated_start(minimum, par, pdir));
    let refit = |a| {
        let remaining = maxcalls.saturating_sub(nfcn_total);
        if remaining == 0 {
            return Err(Box::new(MnCross::call_limit_reached(nfcn_total)));
        }
        let (step, value, at_limit) = line.position(a);
        if !value.is_finite() {
            return Err(Box::new(MnCross::invalid(nfcn_total)));
        }

        let (minimum, calls) = refit(
            fcn,
            minimum,
            &start,
            &[(par, value)],
            &mgr_strategy,
            mgr_tlr,
            remaining,
        );
        nfcn_total = nfcn_total.saturating_add(calls);
        let score = minimum.fval();
        if minimum.reached_call_limit() {
            return Err(Box::new(MnCross::call_limit_with_state(
                minimum.user_state().clone(),
                nfcn_total,
            )));
        }
        if !minimum.has_converged() || !score.is_finite() {
            return Err(Box::new(MnCross::invalid(nfcn_total)));
        }
        if is_new_minimum(score, fmin, tlf) {
            return Err(Box::new(MnCross::new_minimum_found(
                minimum.user_state().clone(),
                nfcn_total,
            )));
        }
        if at_limit && score <= fmin + up {
            return Err(Box::new(MnCross::bounded_endpoint(
                step,
                minimum.user_state().clone(),
                nfcn_total,
            )));
        }
        start = RefitStart::new(&minimum);
        last = Some(minimum.user_state().clone());
        Ok(Trial {
            step,
            excess: (score - fmin) - up,
        })
    };

    let minimum_step = Some((p.value() - pmid) / pdir).filter(|step| step.is_finite());
    let result = CrossingSearch::new(refit, up, minimum_step).run();
    match (result, last) {
        (Ok(step), Some(state)) => MnCross::valid(line.position(step).0, state, nfcn_total),
        (Err(SearchError::Refit(crossing)), _) => *crossing,
        (Err(SearchError::NotFound), _) | (Ok(_), None) => MnCross::invalid(nfcn_total),
    }
}

/// Start values for the refits: every free parameter moves along with the scanned one.
///
/// ROOT moves them to the edge of the error ellipse in internal coordinates.
fn correlated_start(minimum: &FunctionMinimum, par: usize, direction: f64) -> Vec<f64> {
    let trafo = minimum.seed().trafo();
    let state = minimum.state();
    let mut values = external_values(minimum.user_state());
    let Some(scanned) = trafo.int_of_ext(par).filter(|_| state.error().is_valid()) else {
        return values;
    };
    let covariance = state.error().matrix();
    // The sign follows ROOT on purpose: an upper limit can reverse the internal coordinate,
    // and the hidden parameters then start on the opposite side. The refits recover.
    let shift = direction.signum() * (2.0 * minimum.up() / covariance[(scanned, scanned)]).sqrt();
    for (int, &fitted) in state.parameters().vec().iter().enumerate() {
        let ext = trafo.ext_of_int(int);
        let moved = trafo.int2ext(ext, fitted + shift * covariance[(int, scanned)]);
        if int != scanned
            && moved.is_finite()
            && let Some(value) = values.get_mut(ext)
        {
            *value = moved;
        }
    }
    values
}

pub(crate) fn external_values(state: &MnUserParameterState) -> Vec<f64> {
    (0..state.len())
        .map(|i| state.parameter(i).value())
        .collect()
}

/// Where a refit starts: values, errors, limits and the inverse Hessian of a fit.
///
/// ROOT keeps one Migrad object for all refits of a search. Each refit then
/// starts from the values, the errors and the covariance of the one before.
#[derive(Debug, Clone)]
pub(crate) struct RefitStart {
    state: MnUserParameterState,
    values: Vec<f64>,
    error: Option<MinimumError>,
}

impl RefitStart {
    /// Start from the result of `fit`.
    pub(crate) fn new(fit: &FunctionMinimum) -> Self {
        let state = fit.user_state().clone();
        let error = fit.state().error();
        Self {
            values: external_values(&state),
            state,
            error: error.is_valid().then(|| error.clone()),
        }
    }

    /// External values of all parameters.
    pub(crate) fn values(&self) -> &[f64] {
        &self.values
    }

    /// Start from other parameter values.
    pub(crate) fn with_values(mut self, values: Vec<f64>) -> Self {
        self.values = values;
        self
    }

    /// Start without a covariance, so that Migrad measures the curvature at the start.
    pub(crate) fn without_covariance(mut self) -> Self {
        self.error = None;
        self
    }

    /// Return whether `fit` moved a parameter by more than its error at the fitted minimum.
    ///
    /// Parameters in `held` do not count.
    fn is_far_from(
        &self,
        fit: &FunctionMinimum,
        fitted: &FunctionMinimum,
        held: &[(usize, f64)],
    ) -> bool {
        let errors = fitted.user_state().errors();
        let ends = external_values(fit.user_state());
        self.values
            .iter()
            .zip(&ends)
            .zip(&errors)
            .enumerate()
            .filter(|(i, _)| held.iter().all(|(index, _)| index != i))
            .any(|(_, ((start, end), error))| (end - start).abs() > *error)
    }

    /// Inverse Hessian of the parameters that stay free when those in `held` are fixed.
    ///
    /// The internal value of a limited parameter comes from its external value again, between
    /// -90 and 90 degrees. If the fit ended outside of that range, the covariances of this
    /// parameter have the wrong sign in the new start. ROOT does the same. It changes the path
    /// of the refit, not the function that it minimizes.
    fn inverse_hessian(&self, held: &[(usize, f64)]) -> Option<DMatrix<f64>> {
        let mut free: Vec<usize> = (0..self.state.len())
            .filter(|&i| {
                let p = self.state.parameter(i);
                !p.is_fixed() && !p.is_const()
            })
            .collect();
        let mut error = self.error.clone()?;
        for (index, _) in held {
            if let Some(row) = free.iter().position(|i| i == index)
                && row < error.matrix().nrows()
            {
                error = squeeze_error(&error, row);
                free.remove(row);
            }
        }
        (!free.is_empty()).then(|| error.matrix().clone())
    }
}

/// Refit from `start` with each parameter in `held` fixed, and return the number of calls.
///
/// ROOT makes one fit from the covariance in `start`. On a curved valley its first step can
/// land on the other side of the valley, in a higher local minimum. A long way from start to
/// end is the sign of that. This function then fits again without the covariance, and returns
/// the second fit if it is clearly lower. It does the same if the first fit is invalid.
pub(crate) fn refit(
    fcn: &dyn FCN,
    fitted: &FunctionMinimum,
    start: &RefitStart,
    held: &[(usize, f64)],
    strategy: &MnStrategy,
    tolerance: f64,
    maxcalls: usize,
) -> (FunctionMinimum, usize) {
    let fit = run_migrad_fixed(fcn, start, held, strategy, tolerance, maxcalls);
    let calls = fit.nfcn();
    let remaining = maxcalls.saturating_sub(calls);
    let is_settled = fit.has_converged() && !start.is_far_from(&fit, fitted, held);
    if is_settled || fit.reached_call_limit() || remaining == 0 || start.error.is_none() {
        return (fit, calls);
    }
    let start = start.clone().without_covariance();
    let again = run_migrad_fixed(fcn, &start, held, strategy, tolerance, remaining);
    let calls = calls.saturating_add(again.nfcn());
    let is_lower = again.fval() < fit.fval() - TOLERANCE * fitted.up();
    let is_better = if fit.has_converged() {
        again.has_converged() && is_lower
    } else {
        // Without a valid fit, the caller must learn that the calls ran out.
        again.has_converged() || again.reached_call_limit()
    };
    if is_better {
        (again, calls)
    } else {
        (fit, calls)
    }
}

/// Run Migrad from `start` with each parameter in `held` fixed at its given value.
fn run_migrad_fixed(
    fcn: &dyn FCN,
    start: &RefitStart,
    held: &[(usize, f64)],
    strategy: &MnStrategy,
    tolerance: f64,
    maxcalls: usize,
) -> FunctionMinimum {
    let mut builder = MnMigrad::new()
        .with_strategy(strategy.strategy())
        .tolerance(tolerance)
        .max_fcn(maxcalls)
        .inverse_hessian(start.inverse_hessian(held));
    for (i, &value) in start.values.iter().enumerate() {
        let p = start.state.parameter(i);
        let held = held.iter().find(|(index, _)| *index == i);
        builder = add_parameter_to_builder(builder, p, held.map_or(value, |&(_, value)| value));
        if held.is_some() || (p.is_fixed() && !p.is_const()) {
            builder = builder.fix(i);
        }
    }
    builder.minimize(fcn)
}

/// Maps trial multipliers to feasible external values.
struct CrossingLine {
    midpoint: f64,
    direction: f64,
    inward: Option<(f64, f64)>,
    outward: Option<(f64, f64)>,
}

impl CrossingLine {
    fn new(p: &MinuitParameter, midpoint: f64, direction: f64) -> Self {
        let lower = p.has_lower_limit().then(|| p.lower_limit());
        let upper = p.has_upper_limit().then(|| p.upper_limit());
        let (inward, outward) = if direction < 0.0 {
            (upper, lower)
        } else {
            (lower, upper)
        };
        let limit = |value| ((value - midpoint) / direction, value);
        Self {
            midpoint,
            direction,
            inward: inward.map(limit),
            outward: outward.map(limit),
        }
    }

    fn position(&self, step: f64) -> (f64, f64, bool) {
        let value = self.midpoint + step * self.direction;
        // Check the external value too, since mapping back from the
        // multiplier can round past the bound.
        let beyond = |limit| {
            if self.direction > 0.0 {
                value >= limit
            } else {
                value <= limit
            }
        };
        if let Some((a, limit)) = self
            .outward
            .filter(|&(a, limit)| step >= a || beyond(limit))
        {
            return (a, limit, true);
        }
        if let Some((a, limit)) = self
            .inward
            .filter(|&(a, limit)| step <= a || !beyond(limit))
        {
            return (a, limit, false);
        }
        (step, value, false)
    }
}

fn is_new_minimum(fval: f64, fmin: f64, fmin_delta: f64) -> bool {
    fval < fmin - fmin_delta
}

fn add_parameter_to_builder(mut builder: MnMigrad, p: &MinuitParameter, val: f64) -> MnMigrad {
    let err = p.error();
    if p.has_limits() {
        builder = builder.add_limited(p.name(), val, err, p.lower_limit(), p.upper_limit());
    } else if p.has_lower_limit() {
        builder = builder.add_lower_limited(p.name(), val, err, p.lower_limit());
    } else if p.has_upper_limit() {
        builder = builder.add_upper_limited(p.name(), val, err, p.upper_limit());
    } else if p.is_const() {
        builder = builder.add_const(p.name(), val);
    } else {
        builder = builder.add(p.name(), val, err.max(1e-10));
    }
    builder
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On `x^2 + xy + y^2` the best `y` for a given `x` is `-x / 2`, and the objective rises
    /// by one at `x = sqrt(4 / 3)`.
    #[test]
    fn hidden_parameters_start_at_the_edge_of_the_error_ellipse() {
        let f = |p: &[f64]| p[0] * p[0] + p[0] * p[1] + p[1] * p[1];
        let minimum = MnMigrad::new()
            .add("x", 1.0, 0.1)
            .add("y", -1.0, 0.1)
            .minimize(&f);
        assert!(minimum.is_valid());
        let fitted = minimum.params();
        let edge = (4.0_f64 / 3.0).sqrt();
        for direction in [1.0, -1.0] {
            let start = correlated_start(&minimum, 0, direction);
            // Zero tolerance: the value is copied.
            assert_eq!(start[0], fitted[0], "the caller sets the scanned value");
            let shift = start[1] - fitted[1];
            // Migrad builds its covariance from updates, so it is not exact.
            assert!(
                (shift + 0.5 * direction * edge).abs() < 0.02,
                "direction {direction}: y moves by {shift}"
            );
        }
    }

    /// A step that has no length finds nothing, and makes no call.
    #[test]
    fn a_direction_without_a_length_has_no_crossing() {
        let f = |p: &[f64]| p[0] * p[0];
        let minimum = MnMigrad::new().add("x", 1.0, 0.1).minimize(&f);
        for direction in [0.0, f64::NAN, f64::INFINITY] {
            let strategy = MnStrategy::default();
            let cross = find_crossing(&f, &minimum, 0, 0.0, direction, 0.1, 1000, &strategy);
            assert!(!cross.is_valid(), "{direction}");
            assert_eq!(cross.nfcn(), 0, "{direction}");
        }
    }

    /// The way out stops at the limit in front, and the way back at the limit behind.
    #[test]
    fn a_line_ends_at_the_limits() {
        let p = MinuitParameter::with_limits(0, "x", 2.0, 0.1, 0.0, 8.0);
        for (direction, ahead, behind) in [(2.0, 8.0, 0.0), (-2.0, 0.0, 8.0)] {
            let line = CrossingLine::new(&p, 2.0, direction);
            let steps = |value: f64| (value - 2.0) / direction;
            // Zero tolerance: small integers.
            assert_eq!(line.position(0.5), (0.5, 2.0 + 0.5 * direction, false));
            for beyond in [0.0, 1.0] {
                let out = line.position(steps(ahead) + beyond);
                assert_eq!(out, (steps(ahead), ahead, true));
                let back = line.position(steps(behind) - beyond);
                assert_eq!(back, (steps(behind), behind, false));
            }
        }
    }

    /// A refit that ran out of calls, or that has none left, is not made again.
    #[test]
    fn a_refit_without_calls_is_not_repeated() {
        let f = |p: &[f64]| p[0] * p[0] + 100.0 * (p[1] - p[0] * p[0]).powi(2);
        let minimum = MnMigrad::new()
            .add("x", 1.0, 0.1)
            .add("y", 1.0, 0.1)
            .minimize(&f);
        assert!(minimum.is_valid());
        let start = RefitStart::new(&minimum);
        let strategy = MnStrategy::new(0);
        let at = |calls| refit(&f, &minimum, &start, &[(0, 3.0)], &strategy, 0.05, calls);
        // With enough calls the start is far from the end, so there are two fits.
        let (fit, calls) = at(1000);
        assert!(calls > fit.nfcn(), "{calls} calls");
        let (fit, calls) = at(2);
        assert!(fit.reached_call_limit());
        assert_eq!(calls, fit.nfcn());
    }
}
