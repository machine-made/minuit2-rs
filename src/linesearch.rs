// SPDX-License-Identifier: LGPL-2.1-or-later
//! Parabolic line search along a step direction.
//!
//! Performs one-dimensional parabolic interpolation to choose a step length
//! along a search direction. Returns the best `(lambda, f(lambda))` pair found.

use crate::minimum::parameters::MinimumParameters;
use crate::mn_fcn::MnFcn;
use crate::parabola::{MnParabolaPoint, from_3_points};
use crate::precision::MnMachinePrecision;
use nalgebra::DVector;

/// Perform a parabolic line search along `step` from `params`.
///
/// `gdel` is the directional derivative: step · gradient (should be negative
/// for a descent direction). Returns `MnParabolaPoint { x: λ_opt, y: f_opt }`.
#[expect(
    clippy::too_many_lines,
    reason = "keeps the line search branches together in reference order"
)]
#[expect(
    clippy::manual_midpoint,
    reason = "keeps the operation order of the ROOT reference"
)]
pub fn mn_linesearch(
    fcn: &MnFcn,
    params: &MinimumParameters,
    step: &DVector<f64>,
    gdel: f64,
    prec: &MnMachinePrecision,
) -> MnParabolaPoint {
    const LOWER_STEP_LIMIT: f64 = -100.0;
    const NEAR_EXISTING_POINT_TOLERANCE: f64 = 0.05;
    const INITIAL_STEP_LIMIT: f64 = 5.0;
    const BEST_STEP_EXPANSION: f64 = 2.0;
    // Longest forward step of the open search, as in MnLineSearch.cxx:62.
    const OVERALL_STEP_LIMIT: f64 = 1000.0;
    const MAX_PARABOLA_REFINEMENTS: usize = 12;

    let start_value = params.fval();
    let start = params.vec();
    let mut scratch = start.clone();

    // Smallest step that still changes a parameter. MnLineSearch.cxx:74-85.
    let mut slamin = 0.0;
    for (x_i, step_i) in start.iter().zip(step.iter()) {
        // exact zero only: no finite ratio
        if *step_i == 0.0 {
            continue;
        }
        let ratio = (x_i / step_i).abs();
        if slamin == 0.0 || ratio < slamin {
            slamin = ratio;
        }
    }
    if slamin.abs() < prec.eps() {
        slamin = prec.eps();
    }
    slamin *= prec.eps2();

    let toler = NEAR_EXISTING_POINT_TOLERANCE;
    let mut toler8 = toler;
    let mut slamax = INITIAL_STEP_LIMIT;
    let mut overall = OVERALL_STEP_LIMIT;
    let mut undral = LOWER_STEP_LIMIT;

    // ROOT starts at 1; shortening, failed halvings and refinements share 12.
    let mut niter = 1usize;
    let unit_value = evaluate_step(fcn, start, step, 1.0, &mut scratch);
    niter = niter.saturating_add(1);

    let mut best_lambda = 0.0;
    let mut best_value = start_value;
    if unit_value < start_value {
        best_lambda = 1.0;
        best_value = unit_value;
    }

    // Shorten the trial while it does not lower the function
    // (MnLineSearch.cxx:107-210). A full Newton step can raise the value.
    // The next trials must get shorter until one step improves it.
    let mut flast = unit_value;
    let mut slam = 1.0;
    let mut previous_lambda = 1.0;
    let mut previous_value = unit_value;
    let second_value = loop {
        let denom = 2.0 * (flast - start_value - gdel * slam) / (slam * slam);
        // exact zero only: no finite ratio
        if denom == 0.0 {
            slam = 1.0;
        } else {
            slam = -gdel / denom;
        }
        if slam < 0.0 {
            slam = slamax;
        }
        if slam > slamax {
            slam = slamax;
        }
        if slam < toler8 {
            slam = toler8;
        }
        if slam < slamin {
            return MnParabolaPoint::new(best_lambda, best_value);
        }
        if (slam - 1.0).abs() < toler8 && previous_value < start_value {
            return MnParabolaPoint::new(best_lambda, best_value);
        }
        if (slam - 1.0).abs() < toler8 {
            slam = 1.0 + toler8;
        }

        let value = evaluate_step(fcn, start, step, slam, &mut scratch);
        niter = niter.saturating_add(1);
        if value < best_value {
            best_value = value;
            best_lambda = slam;
        }
        let no_improvement = (start_value - best_value).abs() < best_value.abs() * prec.eps();
        if no_improvement && niter < MAX_PARABOLA_REFINEMENTS {
            flast = value;
            toler8 = toler * slam;
            overall = slam - toler8;
            slamax = overall;
            previous_lambda = slam;
            previous_value = flast;
            continue;
        }
        if niter >= MAX_PARABOLA_REFINEMENTS {
            return MnParabolaPoint::new(best_lambda, best_value);
        }
        break value;
    };

    // ROOT keeps the points in the order in which they came, and never sorts them.
    let mut p0 = MnParabolaPoint::new(0.0, start_value);
    let mut p1 = MnParabolaPoint::new(previous_lambda, previous_value);
    let mut p2 = MnParabolaPoint::new(slam, second_value);

    while niter < MAX_PARABOLA_REFINEMENTS {
        slamax = slamax.max(BEST_STEP_EXPANSION * best_lambda.abs());
        let parabola = from_3_points(p0, p1, p2);
        if parabola.a() < prec.eps2() {
            // A parabola without a minimum gives no vertex to test. Step from
            // the best point along the slope, so a search that starts on a
            // limit leaves it.
            let slope = 2.0 * parabola.a() * best_lambda + parabola.b();
            slam = if slope < 0.0 {
                best_lambda + slamax
            } else {
                best_lambda - slamax
            };
        } else {
            slam = parabola.min();
            // Keep the vertex inside the window around the best step.
            if slam > best_lambda + slamax {
                slam = best_lambda + slamax;
            }
            if slam < best_lambda - slamax {
                slam = best_lambda - slamax;
            }
        }
        if slam > 0.0 {
            if slam > overall {
                slam = overall;
            }
        } else if slam < undral {
            slam = undral;
        }

        // Halve a trial that is worse than the three stored points.
        let trial_value = loop {
            let min_spacing = toler8.max((toler8 * slam).abs());
            if (p0.x - slam).abs() < min_spacing
                || (p1.x - slam).abs() < min_spacing
                || (p2.x - slam).abs() < min_spacing
            {
                return MnParabolaPoint::new(best_lambda, best_value);
            }
            let value = evaluate_step(fcn, start, step, slam, &mut scratch);
            if !(value > p0.y && value > p1.y && value > p2.y) {
                break value;
            }
            if slam > best_lambda {
                overall = overall.min(slam - toler8);
            }
            if slam < best_lambda {
                undral = undral.max(slam + toler8);
            }
            slam = 0.5 * (slam + best_lambda);
            niter = niter.saturating_add(1);
            if niter >= MAX_PARABOLA_REFINEMENTS {
                return MnParabolaPoint::new(best_lambda, best_value);
            }
        };

        // The new point replaces the worst one. Equal values, and a value that
        // is not a number, leave the last point to go.
        let trial = MnParabolaPoint::new(slam, trial_value);
        if p0.y > p1.y && p0.y > p2.y {
            p0 = trial;
        } else if p1.y > p0.y && p1.y > p2.y {
            p1 = trial;
        } else {
            p2 = trial;
        }

        if trial_value < best_value {
            best_value = trial_value;
            best_lambda = slam;
        } else {
            // The minimum lies between the best point and this trial.
            if slam > best_lambda {
                overall = overall.min(slam - toler8);
            }
            if slam < best_lambda {
                undral = undral.max(slam + toler8);
            }
        }
        niter = niter.saturating_add(1);
    }

    MnParabolaPoint::new(best_lambda, best_value)
}

fn evaluate_step(
    fcn: &MnFcn,
    start: &DVector<f64>,
    direction: &DVector<f64>,
    lambda: f64,
    scratch: &mut DVector<f64>,
) -> f64 {
    scratch.copy_from(start);
    scratch.axpy(lambda, direction, 1.0);
    fcn.call(scratch.as_slice())
}

/// Evaluate an internal parameter point and increment the objective call count.
pub fn do_eval(fcn: &MnFcn, x: &[f64]) -> f64 {
    fcn.call(x)
}

/// Compatibility wrapper for callers using cubic-search terminology.
pub fn cubic_search(
    fcn: &MnFcn,
    params: &MinimumParameters,
    step: &DVector<f64>,
    gdel: f64,
    prec: &MnMachinePrecision,
) -> MnParabolaPoint {
    mn_linesearch(fcn, params, step, gdel, prec)
}

/// Compatibility wrapper for callers using Brent-search terminology.
pub fn brent_search(
    fcn: &MnFcn,
    params: &MinimumParameters,
    step: &DVector<f64>,
    gdel: f64,
    prec: &MnMachinePrecision,
) -> MnParabolaPoint {
    mn_linesearch(fcn, params, step, gdel, prec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fcn::FCN;
    use crate::parameter::MinuitParameter;
    use crate::user_transformation::MnUserTransformation;

    struct Quadratic;
    impl FCN for Quadratic {
        fn value(&self, p: &[f64]) -> f64 {
            p[0] * p[0]
        }
    }

    #[test]
    fn linesearch_quadratic() {
        let params = vec![MinuitParameter::new(0, "x", 2.0, 0.1)];
        let trafo = MnUserTransformation::new(params);
        let fcn = MnFcn::new(&Quadratic, &trafo);

        // Start at x=2, step direction = -1 (downhill)
        let start = MinimumParameters::new(DVector::from_vec(vec![2.0]), 4.0);
        let step = DVector::from_vec(vec![-1.0]);
        let gdel = step.dot(&DVector::from_vec(vec![4.0])); // grad = 2x = 4 at x=2
        let prec = MnMachinePrecision::new();

        let result = mn_linesearch(&fcn, &start, &step, gdel, &prec);

        // Optimal step for f(2-λ) = (2-λ)² is λ=2, giving f=0
        assert!(
            (result.x - 2.0).abs() < 0.1,
            "line search should find lambda near 2, got {}",
            result.x
        );
        assert!(result.y < 4.0, "line search should improve: f={}", result.y);
        assert!(
            result.y < 0.1,
            "line search should find near-minimum: f={}",
            result.y
        );
    }

    #[test]
    fn linesearch_non_descent_direction_does_not_make_result_worse() {
        let params = vec![MinuitParameter::new(0, "x", 1.0, 0.1)];
        let trafo = MnUserTransformation::new(params);
        let fcn = MnFcn::new(&Quadratic, &trafo);

        let start = MinimumParameters::new(DVector::from_vec(vec![1.0]), 1.0);
        let step = DVector::from_vec(vec![1.0]);
        let gdel = 2.0;
        let prec = MnMachinePrecision::new();

        let result = mn_linesearch(&fcn, &start, &step, gdel, &prec);

        assert!(result.x.is_finite());
        assert!(
            result.y <= 1.0,
            "non-descent search should keep the best known value, got {}",
            result.y
        );
    }

    #[test]
    fn linesearch_clamps_large_interpolated_step() {
        let params = vec![MinuitParameter::new(0, "x", 10.0, 0.1)];
        let trafo = MnUserTransformation::new(params);
        let fcn = MnFcn::new(&Quadratic, &trafo);

        let start = MinimumParameters::new(DVector::from_vec(vec![10.0]), 100.0);
        let step = DVector::from_vec(vec![-1.0]);
        let gdel = -20.0;
        let prec = MnMachinePrecision::new();

        let result = mn_linesearch(&fcn, &start, &step, gdel, &prec);

        assert!(result.x.is_finite());
        assert!(
            result.x.abs() <= 20.0,
            "line search ran away to {}",
            result.x
        );
        assert!(result.y < 100.0);
    }

    struct Constant;
    impl FCN for Constant {
        fn value(&self, _p: &[f64]) -> f64 {
            7.0
        }
    }

    #[test]
    fn linesearch_degenerate_parabola_is_finite_and_no_worse() {
        let params = vec![MinuitParameter::new(0, "x", 0.0, 0.1)];
        let trafo = MnUserTransformation::new(params);
        let fcn = MnFcn::new(&Constant, &trafo);

        let start = MinimumParameters::new(DVector::from_vec(vec![0.0]), 7.0);
        let step = DVector::from_vec(vec![1.0]);
        let prec = MnMachinePrecision::new();

        let result = mn_linesearch(&fcn, &start, &step, 0.0, &prec);

        assert!(result.x.is_finite());
        assert!(result.y.is_finite());
        assert_eq!(result.y, 7.0);
    }

    /// f(t) = (t - 10000)^2 along the step. The minimum lies at 10000, far
    /// beyond the step limit of 1000 (MnLineSearch.cxx:239-245).
    struct FarQuadratic;
    impl FCN for FarQuadratic {
        fn value(&self, p: &[f64]) -> f64 {
            (p[0] - 10000.0).powi(2)
        }
    }

    #[test]
    fn linesearch_vertex_cap_stays_within_overall_step_limit() {
        let params = vec![MinuitParameter::new(0, "x", 0.0, 0.1)];
        let trafo = MnUserTransformation::new(params);
        let fcn = MnFcn::new(&FarQuadratic, &trafo);

        let start = MinimumParameters::new(DVector::from_vec(vec![0.0]), 1.0e8);
        let step = DVector::from_vec(vec![1.0]);
        // gdel = step . grad = 1 * 2 * (0 - 10000)
        let gdel = -20000.0;
        let prec = MnMachinePrecision::new();

        let result = mn_linesearch(&fcn, &start, &step, gdel, &prec);

        assert!(
            result.x <= 1000.0,
            "accepted step {} is above the overall limit 1000",
            result.x
        );
        assert!(result.y < 1.0e8, "line search should improve: {}", result.y);
    }
}
