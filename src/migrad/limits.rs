// SPDX-License-Identifier: LGPL-2.1-or-later
//! Search again from a limit at which the function falls towards the inside.
//!
//! The internal coordinate of a limited parameter has a zero derivative at each limit, so the
//! gradient is zero there also when the limit is a maximum along that parameter. ROOT stops at
//! such a point and calls it valid. This search goes on from a lower point inside the limits.

use super::builder::BuilderStatus;
use crate::minimum::seed::MinimumSeed;
use crate::minimum::state::MinimumState;
use crate::mn_fcn::MnFcn;
use crate::user_transformation::MnUserTransformation;

/// Largest distance from a limit, as a share of the range, that counts as "at the limit".
const AT_LIMIT: f64 = 0.01;

/// Distances from the limit at which the function is tried, as shares of the range.
const PROBES: [f64; 8] = [0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4];

/// Go on from each limit with a lower point inside, and tell how the search ended.
///
/// `exact` says that the gradient comes from the user. Its sign then shows the wrong limit;
/// otherwise the second derivative does. A fit at a right limit costs no call.
/// `restart` runs a new search from the given parameters, and returns its states with the seed.
pub(super) fn leave_wrong_limits(
    fcn: &MnFcn,
    seed: &MinimumSeed,
    mut states: Vec<MinimumState>,
    mut stop: BuilderStatus,
    edmval: f64,
    exact: bool,
    mut restart: impl FnMut(&MnUserTransformation) -> (Vec<MinimumState>, BuilderStatus),
) -> (Vec<MinimumState>, BuilderStatus) {
    // Each search starts lower than the last one ended. The number of searches is
    // limited too, because a function without a minimum has no lowest point.
    let mut searches = seed.n_variable_params().saturating_mul(2);
    while stop == BuilderStatus::Finished {
        let state = states.last().unwrap_or_else(|| seed.state());
        let Some(lower) = lower_point(fcn, seed.trafo(), state, edmval, exact) else {
            if fcn.num_of_calls() > state.nfcn() {
                let mut state = state.clone();
                state.set_nfcn(fcn.num_of_calls());
                states.push(state);
            }
            break;
        };
        if searches == 0 {
            return (states, BuilderStatus::AboveMaxEdm);
        }
        searches = searches.saturating_sub(1);
        let (more, end) = restart(&lower);
        states.extend(more);
        stop = end;
    }
    (states, stop)
}

/// Find a point inside the limits that is lower than the state by more than the EDM goal.
fn lower_point(
    fcn: &MnFcn,
    trafo: &MnUserTransformation,
    state: &MinimumState,
    edmval: f64,
    exact: bool,
) -> Option<MnUserTransformation> {
    let internal = state.parameters().vec();
    let gradient = state.gradient();
    let external = trafo.transform(internal.as_slice());
    let derivatives = gradient.grad().iter().zip(gradient.g2());
    for (i, (&u, (&slope, &curvature))) in internal.iter().zip(derivatives).enumerate() {
        let ext = trafo.ext_of_int(i);
        let Some((limit, inside)) = near_limit(trafo, ext, u) else {
            continue;
        };
        let falls = if exact {
            // The slope is per internal unit. A convex function gains at most this much.
            // Right on a limit it can be 0 / 0, which tells nothing.
            let gain = -slope / trafo.dint2ext(ext, u) * inside;
            gain > edmval || gain.is_nan()
        } else {
            curvature < 0.0
        };
        if !falls {
            continue;
        }
        for share in PROBES {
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
                return Some(start);
            }
        }
    }
    None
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

    /// Run with a search that always comes back to the limit, and count the searches.
    fn searches(value: f64, g2: f64) -> (usize, usize, BuilderStatus) {
        let trafo = limited();
        let falls = |p: &[f64]| -p[0];
        let fcn = MnFcn::new(&falls, &trafo);
        let mut count = 0_usize;
        let (_, stop) = leave_wrong_limits(
            &fcn,
            &seed(&trafo, value, g2),
            Vec::new(),
            BuilderStatus::Finished,
            1e-4,
            false,
            |_| {
                count += 1;
                (
                    vec![seed(&trafo, value, g2).state().clone()],
                    BuilderStatus::Finished,
                )
            },
        );
        (count, fcn.num_of_calls(), stop)
    }

    #[test]
    fn a_fit_that_comes_back_to_the_wrong_limit_is_not_valid() {
        assert_eq!(searches(0.0, -1.0), (2, 3, BuilderStatus::AboveMaxEdm));
    }

    #[test]
    fn a_limit_without_a_lower_point_ends_the_search() {
        assert_eq!(searches(-1.0, -1.0), (0, 8, BuilderStatus::Finished));
    }

    #[test]
    fn a_right_limit_is_not_tried() {
        assert_eq!(searches(0.0, 1.0), (0, 0, BuilderStatus::Finished));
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
}
