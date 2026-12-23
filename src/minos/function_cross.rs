//! `MnFunctionCross`: crossing-point finder.
//!
//! Finds the point where the function value equals `fmin + Up`.
//! Migrad runs with the scanned parameter fixed.
//! A first fit inside the crossing tolerance is the returned crossing.

use crate::fcn::FCN;
use crate::migrad::MnMigrad;
use crate::minimum::FunctionMinimum;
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
    if !pdir.is_finite() || pdir == 0.0 {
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
    let mut values = correlated_start(minimum, par, pdir);
    let refit = |a| {
        let remaining = maxcalls.saturating_sub(nfcn_total);
        if remaining == 0 {
            return Err(Box::new(MnCross::call_limit_reached(nfcn_total)));
        }
        let (step, value, at_limit) = line.position(a);
        if !value.is_finite() {
            return Err(Box::new(MnCross::invalid(nfcn_total)));
        }

        let minimum = run_migrad_fixed(
            fcn,
            minimum,
            &values,
            &[(par, value)],
            &mgr_strategy,
            mgr_tlr,
            remaining,
        );
        nfcn_total = nfcn_total.saturating_add(minimum.nfcn());
        let score = minimum.fval();
        if minimum.reached_call_limit() {
            return Err(Box::new(MnCross::call_limit_with_state(
                minimum.user_state().clone(),
                nfcn_total,
            )));
        }
        if !minimum.is_valid() || !score.is_finite() {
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
        values = external_values(minimum.user_state());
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
    let fit = state.parameters().vec();
    let edge = (2.0 * minimum.up() / covariance[(scanned, scanned)]).sqrt();
    // An upper limit can reverse the internal coordinate. ROOT ignores this and then
    // starts the hidden parameters on the wrong side.
    let slope = trafo.dint2ext(par, fit[scanned]);
    let shift = if slope.is_sign_positive() == direction.is_sign_positive() {
        edge
    } else {
        -edge
    };
    for (int, &fitted) in fit.iter().enumerate() {
        let ext = trafo.ext_of_int(int);
        let moved = trafo.int2ext(ext, fitted + shift * covariance[(int, scanned)]);
        if int != scanned && moved.is_finite() {
            if let Some(value) = values.get_mut(ext) {
                *value = moved;
            }
        }
    }
    values
}

pub(crate) fn external_values(state: &MnUserParameterState) -> Vec<f64> {
    (0..state.len())
        .map(|i| state.parameter(i).value())
        .collect()
}

/// Run Migrad from `values` with each parameter in `held` fixed at its given value.
///
/// Errors, limits and fixed parameters come from `minimum`.
pub(crate) fn run_migrad_fixed(
    fcn: &dyn FCN,
    minimum: &FunctionMinimum,
    values: &[f64],
    held: &[(usize, f64)],
    strategy: &MnStrategy,
    tolerance: f64,
    maxcalls: usize,
) -> FunctionMinimum {
    let user_state = minimum.user_state();
    let mut builder = MnMigrad::new()
        .with_strategy(strategy.strategy())
        .tolerance(tolerance)
        .max_fcn(maxcalls);
    for (i, &value) in values.iter().enumerate() {
        let p = user_state.parameter(i);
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
            assert_eq!(start[0], fitted[0], "the caller sets the scanned value");
            let shift = start[1] - fitted[1];
            // Migrad builds its covariance from updates, so it is not exact.
            assert!(
                (shift + 0.5 * direction * edge).abs() < 0.02,
                "direction {direction}: y moves by {shift}"
            );
        }
    }

    /// Correlation 0.8 between two parameters with errors of 2 at this error definition.
    struct Correlated;

    impl FCN for Correlated {
        fn value(&self, p: &[f64]) -> f64 {
            (p[0] * p[0] - 1.6 * p[0] * p[1] + p[1] * p[1]) / 0.36
        }

        fn error_def(&self) -> f64 {
            4.0
        }
    }

    /// An upper limit reverses the internal coordinate of `x`: it falls where `x` rises.
    /// The hidden parameter must still move to the side to which the scan pulls it.
    #[test]
    fn hidden_parameters_start_on_the_right_side_with_an_upper_limit() {
        let minimum = MnMigrad::new()
            .add_upper_limited("x", 0.3, 0.1, 10.0)
            .add("y", 0.2, 0.1)
            .minimize(&Correlated);
        assert!(minimum.is_valid());
        let fitted = minimum.params();
        for direction in [1.0, -1.0] {
            let shift = correlated_start(&minimum, 0, direction)[1] - fitted[1];
            // Migrad builds its covariance from updates, so it is not exact.
            assert!(
                (shift - 1.6 * direction).abs() < 0.04,
                "direction {direction}: y moves by {shift}"
            );
        }
    }
}
