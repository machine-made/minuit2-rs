// SPDX-License-Identifier: LGPL-2.1-or-later
//! Search again from a limit at which the function falls towards the inside.
//!
//! The internal coordinate of a limited parameter has a zero derivative at each limit, so the
//! gradient is zero there also when the limit is a maximum along that parameter. ROOT stops at
//! such a point and calls it valid. This search goes on from a lower point inside the limits.

use super::builder::BuilderStatus;
use crate::fcn::FCNGradient;
use crate::minimum::seed::MinimumSeed;
use crate::minimum::state::MinimumState;
use crate::mn_fcn::MnFcn;
use crate::user_transformation::MnUserTransformation;

/// Largest distance from a limit, as a share of the range, that counts as "at the limit".
const AT_LIMIT: f64 = 0.01;

/// Distances from the limit at which the function is tried, as shares of the range.
const PROBES: [f64; 8] = [0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4];

/// What the search for a lower point inside the limits found.
enum Look {
    /// A start inside the limits that is lower than the state.
    Lower(MnUserTransformation),
    /// No limit has a lower point inside.
    Nothing,
    /// The calls ran out while a limit could still be wrong.
    CallLimit,
}

/// Go on from each limit with a lower point inside, and tell how the search ended.
///
/// If the user supplies the gradient, `user` holds it, and its sign shows the wrong limit;
/// otherwise the second derivative does. A fit at a right limit costs no call of the function,
/// except eight calls where the user's gradient is close to zero.
/// `restart` runs a new search from the given parameters, and returns its states with the seed.
/// A new search that does not end at least as low is dropped, and the fit is not valid: a lower
/// point is known, but no minimum there.
/// No try and no new search starts once `maxfcn` calls are used. The fit then ends at its call
/// limit, because the limit of the parameter could still be wrong.
#[expect(
    clippy::too_many_arguments,
    reason = "takes the result of a search and all that is needed to run the next one"
)]
pub(super) fn leave_wrong_limits(
    fcn: &MnFcn,
    seed: &MinimumSeed,
    mut states: Vec<MinimumState>,
    mut stop: BuilderStatus,
    maxfcn: usize,
    edmval: f64,
    user: Option<&dyn FCNGradient>,
    mut restart: impl FnMut(&MnUserTransformation) -> (Vec<MinimumState>, BuilderStatus),
) -> (Vec<MinimumState>, BuilderStatus) {
    // Each search starts lower than the last one ended. The number of searches is
    // limited too, because a function without a minimum has no lowest point.
    let mut searches = seed.n_variable_params().saturating_mul(2);
    while stop == BuilderStatus::Finished {
        let state = states.last().unwrap_or_else(|| seed.state());
        let end = match lower_point(fcn, seed.trafo(), state, maxfcn, edmval, user) {
            Look::Nothing => BuilderStatus::Finished,
            Look::CallLimit => BuilderStatus::CallLimit,
            Look::Lower(_) if fcn.num_of_calls() >= maxfcn => BuilderStatus::CallLimit,
            Look::Lower(_) if searches == 0 => BuilderStatus::AboveMaxEdm,
            Look::Lower(start) => {
                searches = searches.saturating_sub(1);
                let (more, end) = restart(&start);
                // The seed can move other parameters away from their limits, and a gradient of
                // the user can fail there. The state from before then stays the result.
                let kept = state.fval();
                if more.last().is_some_and(|found| found.fval() <= kept) {
                    states.extend(more);
                    stop = end;
                    continue;
                }
                if end == BuilderStatus::CallLimit {
                    BuilderStatus::CallLimit
                } else {
                    BuilderStatus::AboveMaxEdm
                }
            }
        };
        // The result reports the calls of its last state, so that one counts the tries too.
        if fcn.num_of_calls() > state.nfcn() {
            let mut state = state.clone();
            state.set_nfcn(fcn.num_of_calls());
            states.push(state);
        }
        return (states, end);
    }
    (states, stop)
}

/// Find a point inside the limits that is lower than the state by more than the EDM goal.
fn lower_point(
    fcn: &MnFcn,
    trafo: &MnUserTransformation,
    state: &MinimumState,
    maxfcn: usize,
    edmval: f64,
    user: Option<&dyn FCNGradient>,
) -> Look {
    let internal = state.parameters().vec();
    let external = trafo.transform(internal.as_slice());
    let mut slopes = None;
    for (i, (&u, &curvature)) in internal.iter().zip(state.gradient().g2()).enumerate() {
        let ext = trafo.ext_of_int(i);
        let Some((limit, inside)) = near_limit(trafo, ext, u) else {
            continue;
        };
        let falls = if let Some(user) = user {
            // The state has the slope per internal unit, which is zero right on a limit.
            let slopes = slopes.get_or_insert_with(|| user.gradient(&external));
            // A function that rises by more than the EDM goal has its limit confirmed. A flatter
            // slope tells nothing, because the function can still fall further inside.
            let rise = slopes.get(ext).map_or(f64::NAN, |slope| slope * inside);
            rise <= edmval || rise.is_nan()
        } else {
            curvature < 0.0
        };
        if !falls {
            continue;
        }
        for share in PROBES {
            if fcn.num_of_calls() >= maxfcn {
                return Look::CallLimit;
            }
            let mut point = external.clone();
            let value = limit + share * inside;
            if let Some(entry) = point.get_mut(ext) {
                *entry = value;
            }
            if fcn.call_with_transformed_params(&point) < state.fval() - edmval {
                let mut start = trafo.clone();
                for (index, value) in point.into_iter().enumerate() {
                    start.set_value(index, value);
                }
                return Look::Lower(start);
            }
        }
    }
    Look::Nothing
}

/// Return the limit next to the parameter, and the way to the other side of the range.
///
/// A parameter with one limit has no range. The transformation then has the unit scale.
fn near_limit(trafo: &MnUserTransformation, ext: usize, internal: f64) -> Option<(f64, f64)> {
    let parameter = trafo.parameter(ext);
    let value = trafo.int2ext(ext, internal);
    let (lower, upper) = (parameter.lower_limit(), parameter.upper_limit());
    let range = if parameter.has_lower_limit() && parameter.has_upper_limit() {
        upper - lower
    } else {
        1.0
    };
    if parameter.has_lower_limit() && value - lower <= AT_LIMIT * range {
        Some((lower, range))
    } else if parameter.has_upper_limit() && upper - value <= AT_LIMIT * range {
        Some((upper, -range))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::{DMatrix, DVector};

    use super::*;
    use crate::minimum::error::MinimumError;
    use crate::minimum::gradient::FunctionGradient;
    use crate::minimum::parameters::MinimumParameters;
    use crate::parameter::MinuitParameter;

    /// A seed at the lower limit, with the given second derivative.
    fn seed(trafo: &MnUserTransformation, value: f64, g2: f64) -> MinimumSeed {
        let one = |x| DVector::from_element(1, x);
        let state = MinimumState::new(
            MinimumParameters::new(one(-std::f64::consts::FRAC_PI_2), value),
            MinimumError::new(DMatrix::identity(1, 1), 0.0),
            FunctionGradient::new(one(0.0), one(g2), one(0.1)),
            0.0,
            0,
        );
        MinimumSeed::new(state, trafo.clone())
    }

    fn limited() -> MnUserTransformation {
        let mut trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 0.5, 0.1)]);
        trafo.set_limits(0, 0.0, 1.0);
        trafo
    }

    /// Run with a search that always comes back to the limit. Return the number of searches,
    /// the calls that the last state reports, and how the search ended.
    fn searches(value: f64, g2: f64, maxfcn: usize) -> (usize, usize, BuilderStatus) {
        let trafo = limited();
        let falls = |p: &[f64]| -p[0];
        let fcn = MnFcn::new(&falls, &trafo);
        let mut count = 0_usize;
        let (states, stop) = leave_wrong_limits(
            &fcn,
            &seed(&trafo, value, g2),
            Vec::new(),
            BuilderStatus::Finished,
            maxfcn,
            1e-4,
            None,
            |_| {
                count += 1;
                let mut state = seed(&trafo, value, g2).state().clone();
                state.set_nfcn(fcn.num_of_calls());
                (vec![state], BuilderStatus::Finished)
            },
        );
        let reported = states.last().map_or(0, MinimumState::nfcn);
        assert_eq!(reported, fcn.num_of_calls());
        (count, reported, stop)
    }

    #[test]
    fn a_fit_that_comes_back_to_the_wrong_limit_is_not_valid() {
        let end = searches(0.0, -1.0, 100);
        assert_eq!(end, (2, 3, BuilderStatus::AboveMaxEdm));
        // The third try is the last call, and no search is left either.
        assert_eq!(searches(0.0, -1.0, 3), (2, 3, BuilderStatus::CallLimit));
    }

    #[test]
    fn a_limit_without_a_lower_point_ends_the_search() {
        let end = searches(-1.0, -1.0, 100);
        assert_eq!(end, (0, 8, BuilderStatus::Finished));
        // The last try may use the last call.
        assert_eq!(searches(-1.0, -1.0, 8), end);
    }

    #[test]
    fn a_right_limit_is_not_tried() {
        let end = (0, 0, BuilderStatus::Finished);
        assert_eq!(searches(0.0, 1.0, 100), end);
        assert_eq!(searches(0.0, 1.0, 0), end);
    }

    #[test]
    fn no_try_and_no_search_starts_after_the_last_call() {
        // The tries end at the limit, before they are complete.
        assert_eq!(searches(-1.0, -1.0, 0), (0, 0, BuilderStatus::CallLimit));
        assert_eq!(searches(-1.0, -1.0, 3), (0, 3, BuilderStatus::CallLimit));
        // The last call finds a lower point, and none is left for the search from there.
        assert_eq!(searches(0.0, -1.0, 1), (0, 1, BuilderStatus::CallLimit));
        assert_eq!(searches(0.0, -1.0, 2), (1, 2, BuilderStatus::CallLimit));
    }

    /// A new search cannot replace the result by a higher point, or by one without a value.
    #[test]
    fn a_search_that_ends_higher_is_dropped() {
        let trafo = limited();
        let falls = |p: &[f64]| -p[0];
        for value in [0.5, f64::NAN] {
            for (end, expected) in [
                (BuilderStatus::Finished, BuilderStatus::AboveMaxEdm),
                (BuilderStatus::AboveMaxEdm, BuilderStatus::AboveMaxEdm),
                (BuilderStatus::CallLimit, BuilderStatus::CallLimit),
            ] {
                let fcn = MnFcn::new(&falls, &trafo);
                let (states, stop) = leave_wrong_limits(
                    &fcn,
                    &seed(&trafo, 0.0, -1.0),
                    Vec::new(),
                    BuilderStatus::Finished,
                    100,
                    1e-4,
                    None,
                    |_| {
                        fcn.add_calls(5);
                        (vec![seed(&trafo, value, 1.0).state().clone()], end)
                    },
                );
                assert_eq!(stop, expected);
                let last: Vec<_> = states.iter().map(|s| (s.fval(), s.nfcn())).collect();
                // One try and the five calls of the search. The value is a copy, so it is exact.
                assert_eq!(last, [(0.0, 6)]);
            }
        }
    }

    #[test]
    fn only_a_point_next_to_a_limit_counts() {
        let trafo = limited();
        let near = |x| near_limit(&trafo, 0, trafo.ext2int(0, x));
        assert_eq!(near(0.005), Some((0.0, 1.0)));
        assert_eq!(near(0.995), Some((1.0, -1.0)));
        assert_eq!(near(0.02), None);
        assert_eq!(near(0.98), None);
    }

    /// The tries stand at fixed shares of the range, seen from the limit.
    #[test]
    fn the_tries_are_shares_of_the_range() {
        let mut trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 2.0, 0.1)]);
        trafo.set_limits(0, 1.0, 5.0);
        let points = std::cell::RefCell::new(Vec::new());
        let flat = |p: &[f64]| {
            points.borrow_mut().push(p[0]);
            0.0
        };
        let fcn = MnFcn::new(&flat, &trafo);
        let state = seed(&trafo, 0.0, -1.0).state().clone();
        let found = lower_point(&fcn, &trafo, &state, 100, 1e-4, None);
        assert!(matches!(found, Look::Nothing));
        // Zero tolerance: the same numbers in the same order.
        assert_eq!(points.take(), PROBES.map(|share| 1.0 + share * 4.0));
    }
}
