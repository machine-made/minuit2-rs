// SPDX-License-Identifier: LGPL-2.1-or-later
//! Migrad seed.
//!
//! Evaluates the function and the gradient, then sets the covariance
//! diagonal to 1/g2. Strategy 2 replaces that covariance with the
//! inverse Hessian.

use nalgebra::{DMatrix, DVector};

use crate::application::default_max_fcn;
use crate::fcn::FCNGradient;
use crate::gradient::{
    AnalyticalGradientCalculator, InitialGradientCalculator, Numerical2PGradientCalculator,
};
use crate::hesse::calculator as hesse_calculator;
use crate::linesearch::mn_linesearch;
use crate::minimum::error::MinimumError;
use crate::minimum::gradient::FunctionGradient;
use crate::minimum::parameters::MinimumParameters;
use crate::minimum::seed::MinimumSeed;
use crate::minimum::state::MinimumState;
use crate::mn_fcn::MnFcn;
use crate::strategy::MnStrategy;
use crate::user_transformation::MnUserTransformation;

/// Create a starting state with numerical or analytical derivatives for Migrad.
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
/// assert!(seed.is_valid());
/// assert_eq!(seed.gradient().grad().len(), 1);
/// ```
#[derive(Debug)]
pub struct MigradSeedGenerator;

impl MigradSeedGenerator {
    /// Generate seed using numerical gradients (central differences).
    pub fn generate(
        fcn: &MnFcn,
        trafo: &MnUserTransformation,
        strategy: &MnStrategy,
    ) -> MinimumSeed {
        Self::generate_from(fcn, trafo, strategy, None)
    }

    /// Generate a seed with numerical gradients, from a known inverse Hessian if there is one.
    ///
    /// The matrix covers the free parameters in internal coordinates. As in ROOT
    /// (MnSeedGenerator.cxx:78-128), it replaces the diagonal estimate, and no
    /// repair and no Hesse run follow.
    pub(crate) fn generate_from(
        fcn: &MnFcn,
        trafo: &MnUserTransformation,
        strategy: &MnStrategy,
        known: Option<&DMatrix<f64>>,
    ) -> MinimumSeed {
        let eps = trafo.precision().eps();

        // 1. Get initial internal parameter values
        let int_values = trafo.initial_internal_values();

        // 2. Evaluate FCN at starting point
        let fval = fcn.call(&int_values);
        let params = MinimumParameters::new(DVector::from_vec(int_values), fval);

        // 3. Compute heuristic gradient (no FCN calls — just from step sizes)
        let heuristic_calc = InitialGradientCalculator::new(*strategy);
        let heuristic_grad = heuristic_calc.compute(fcn, &params, trafo);

        // 4. Compute numerical gradient (2-point central differences)
        let numerical_calc = Numerical2PGradientCalculator::new(*strategy);
        let gradient = numerical_calc.compute(fcn, &params, trafo, &heuristic_grad);

        let n = gradient.grad().len();
        if let Some(known) = known.filter(|matrix| matrix.shape() == (n, n)) {
            let mut matrix = known.clone();
            #[expect(clippy::indexing_slicing, reason = "the matrix has a row for every g2")]
            for (i, &g2) in gradient.g2().iter().enumerate() {
                if matrix[(i, i)] <= eps {
                    matrix[(i, i)] = if g2 > eps { 1.0 / g2 } else { 1.0 };
                }
            }
            let mut error = MinimumError::new(matrix, 0.0);
            let grad = gradient.grad();
            let edm = 0.5 * grad.dot(&(error.matrix() * grad));
            if edm < 0.0 {
                error.set_invert_failed(true);
            }
            let state = MinimumState::new(params, error, gradient, edm, fcn.num_of_calls());
            return MinimumSeed::new(state, trafo.clone());
        }

        // ROOT NegativeG2LineSearch is a seed-only repair: when a diagonal
        // second derivative is non-positive, line-search along that coordinate
        // and recompute all gradients before building the initial covariance.
        let had_negative_g2 = has_negative_g2(&gradient);
        let (params, gradient) = if had_negative_g2 {
            escape_negative_curvature(fcn, params, gradient, trafo, strategy)
        } else {
            (params, gradient)
        };

        // 5. Build V₀. ROOT's ordinary MnSeedGenerator site uses positive
        // fallback for non-positive G2; the post-NegativeG2LineSearch rebuild
        // keeps signed 1/G2 when |G2| is significant.
        let (error, edm) = build_seed_error_and_edm(&gradient, eps, had_negative_g2);

        let state = MinimumState::new(params, error, gradient, edm, fcn.num_of_calls());
        // Strategy 2 replaces the diagonal seed with the inverse Hessian.
        let state = hesse_seed(fcn, state, trafo, strategy);

        MinimumSeed::new(state, trafo.clone())
    }

    /// Generate a seed using external analytical gradients from the user.
    ///
    /// Internal derivatives produce an invalid seed without evaluating the function.
    /// With g2 or a Hessian, a gradient that does not cover every free parameter also
    /// produces an invalid seed. Without them the seed is numerical, as in ROOT, and Migrad
    /// reads the gradient from its first iteration.
    pub fn generate_with_gradient(
        fcn: &dyn FCNGradient,
        trafo: &MnUserTransformation,
        strategy: &MnStrategy,
    ) -> MinimumSeed {
        if !AnalyticalGradientCalculator::supports_derivative_space(fcn) {
            return unusable_derivatives(trafo, 0);
        }

        // ROOT (MnSeedGenerator, CallWithAnalyticalGradientCalculator): a function
        // with neither g2 nor a Hessian gets the numerical seed, with the
        // function evaluation and the central-difference probes counted.
        if !AnalyticalGradientCalculator::can_compute_g2(fcn) {
            let mn_fcn = MnFcn::new(fcn, trafo);
            return Self::generate(&mn_fcn, trafo, strategy);
        }

        let eps = trafo.precision().eps();

        // 1. Get initial internal parameter values
        let int_values = trafo.initial_internal_values();

        // 2. Evaluate FCN at starting point (needed for EDM calculation)
        let fval = fcn.value(&trafo.transform(&int_values));
        let params = MinimumParameters::new(DVector::from_vec(int_values), fval);

        // The calculator stores a user g2 only when no Hessian exists.
        // The seed stores the Hessian diagonal when a Hessian exists.
        // The covariance diagonal is 1/g2.
        let gradient = AnalyticalGradientCalculator::compute(fcn, trafo, &params);
        if !gradient.is_valid() {
            return unusable_derivatives(trafo, 1);
        }
        let gradient = hessian_diagonal_g2(fcn, trafo, &params, gradient);

        // A user g2 or a Hessian diagonal can be non-positive.
        // The seed then runs the negative-curvature escape.
        let had_negative_g2 = has_negative_g2(&gradient);
        let (params, gradient, nfcn) = if had_negative_g2 {
            escape_negative_curvature_analytical(fcn, params, gradient, trafo)
        } else {
            (params, gradient, 1)
        };
        // The escape computes new gradients, and one of them can be incomplete.
        if !gradient.is_valid() {
            return unusable_derivatives(trafo, nfcn);
        }

        // 4. Build V₀ using the same ordinary-vs-post-NG2LS split as the
        // numerical seed path.
        let (error, edm) = build_seed_error_and_edm(&gradient, eps, had_negative_g2);

        // The analytical seed counts the initial evaluation. A negative-curvature
        // escape adds its own evaluations to `nfcn`.
        let state = MinimumState::new(params, error, gradient, edm, nfcn);
        // Strategy 2 replaces the diagonal seed with the inverse Hessian.
        let state = if strategy.strategy() == 2 {
            let mn_fcn = MnFcn::with_num_calls(fcn, trafo, state.nfcn());
            hesse_seed(&mn_fcn, state, trafo, strategy)
        } else {
            state
        };

        MinimumSeed::new(state, trafo.clone())
    }

    /// Generate the starting state using the supplied analytical gradient calculator.
    pub fn call_with_analytical_gradient_calculator(
        fcn: &dyn FCNGradient,
        trafo: &MnUserTransformation,
        strategy: &MnStrategy,
    ) -> MinimumSeed {
        Self::generate_with_gradient(fcn, trafo, strategy)
    }
}

/// Store the Hessian diagonal when the function has a Hessian.
///
/// The calculator leaves g2 unset in that case.
/// The seed transforms that diagonal into internal curvature.
/// A user g2 stays only when the function has no Hessian.
/// A missing or short Hessian leaves the gradient unchanged.
fn hessian_diagonal_g2(
    fcn: &dyn FCNGradient,
    trafo: &MnUserTransformation,
    params: &MinimumParameters,
    gradient: FunctionGradient,
) -> FunctionGradient {
    if !fcn.has_hessian() {
        return gradient;
    }
    let external = trafo.transform(params.vec().as_slice());
    let Some(ext_g2) = AnalyticalGradientCalculator::hessian_diagonal(fcn, &external) else {
        return gradient;
    };
    store_external_diagonal(trafo, params, gradient, &ext_g2)
}

/// Transform and store an external curvature diagonal.
///
/// A short diagonal leaves the gradient unchanged.
#[expect(
    clippy::indexing_slicing,
    reason = "every index is a free parameter, and the vectors cover all of them"
)]
fn store_external_diagonal(
    trafo: &MnUserTransformation,
    params: &MinimumParameters,
    mut gradient: FunctionGradient,
    ext_g2: &[f64],
) -> FunctionGradient {
    let n = gradient.grad().len();
    let mut g2 = gradient.g2().clone();
    for i in 0..n {
        let ext_idx = trafo.ext_of_int(i);
        let Some(external_g2) = ext_g2.get(ext_idx) else {
            return gradient;
        };
        let internal = params.vec()[i];
        let dxdi = trafo.dint2ext(ext_idx, internal);
        let jacobian_term = dxdi * dxdi * external_g2;
        g2[i] = gradient
            .external_gradient()
            .map_or(jacobian_term, |external| {
                trafo.internal_curvature(ext_idx, internal, jacobian_term, external[ext_idx])
            });
    }
    gradient.set_g2(g2);
    gradient
}

/// An invalid seed, for derivatives that the fit cannot use, after `nfcn` objective calls.
fn unusable_derivatives(trafo: &MnUserTransformation, nfcn: usize) -> MinimumSeed {
    let n = trafo.variable_parameters();
    let state = MinimumState::new(
        MinimumParameters::unevaluated(DVector::from_vec(trafo.initial_internal_values())),
        MinimumError::not_available(n),
        FunctionGradient::invalid_analytical(n),
        f64::INFINITY,
        nfcn,
    );
    MinimumSeed::new(state, trafo.clone())
}

fn has_negative_g2(gradient: &FunctionGradient) -> bool {
    gradient.g2().iter().any(|&g2| g2 <= 0.0)
}

/// Replace a strategy-2 seed with the Hesse covariance.
///
/// Other strategies keep the diagonal seed. Hesse uses the call budget
/// `200 + 100 n + 5 n^2` when the caller passes no limit.
fn hesse_seed(
    fcn: &MnFcn,
    state: MinimumState,
    trafo: &MnUserTransformation,
    strategy: &MnStrategy,
) -> MinimumState {
    if strategy.strategy() != 2 {
        return state;
    }
    let n = state.parameters().vec().len();
    let maxcalls = default_max_fcn(n);
    hesse_calculator::calculate(fcn, &state, trafo, strategy, maxcalls).state
}

fn build_seed_error_and_edm(
    gradient: &FunctionGradient,
    eps: f64,
    signed_negative_g2_rebuild: bool,
) -> (MinimumError, f64) {
    let variances = gradient.g2().map(|g2i| {
        let usable = if signed_negative_g2_rebuild {
            g2i.abs() > eps
        } else {
            g2i > eps
        };
        if usable { 1.0 / g2i } else { 1.0 }
    });
    let v0 = DMatrix::from_diagonal(&variances);

    let mut error = MinimumError::new(v0, 1.0);
    let edm = {
        let g = gradient.grad();
        let e = error.matrix();
        0.5 * g.dot(&(e * g))
    };

    if signed_negative_g2_rebuild && edm < 0.0 {
        error.set_invert_failed(true);
    }

    (error, edm)
}

fn is_at_zero_jacobian_limit(
    trafo: &MnUserTransformation,
    params: &MinimumParameters,
    int_idx: usize,
) -> bool {
    let ext_idx = trafo.ext_of_int(int_idx);
    let parameter = trafo.parameter(ext_idx);
    (parameter.has_lower_limit() || parameter.has_upper_limit())
        && trafo.dint2ext(ext_idx, params.vec()[int_idx]).abs() < trafo.precision().eps2()
}

fn escape_negative_curvature(
    fcn: &MnFcn,
    params: MinimumParameters,
    gradient: FunctionGradient,
    trafo: &MnUserTransformation,
    strategy: &MnStrategy,
) -> (MinimumParameters, FunctionGradient) {
    let mut recompute_gradient = |params: &MinimumParameters, previous: &FunctionGradient| {
        Numerical2PGradientCalculator::new(*strategy).compute(fcn, params, trafo, previous)
    };
    escape_negative_curvature_with(fcn, params, gradient, trafo, true, &mut recompute_gradient)
}

fn escape_negative_curvature_analytical(
    fcn: &dyn FCNGradient,
    params: MinimumParameters,
    gradient: FunctionGradient,
    trafo: &MnUserTransformation,
) -> (MinimumParameters, FunctionGradient, usize) {
    let mn_fcn = MnFcn::new(fcn, trafo);
    // After a step the escape prefers a finite user g2.
    // The Hessian diagonal is used when that g2 is absent.
    let mut recompute_gradient = |params: &MinimumParameters, _previous: &FunctionGradient| {
        let grad = AnalyticalGradientCalculator::compute(fcn, trafo, params);
        let external = trafo.transform(params.vec().as_slice());
        let Some(ext_g2) =
            AnalyticalGradientCalculator::external_second_derivative(fcn, trafo, &external)
        else {
            return grad;
        };
        store_external_diagonal(trafo, params, grad, &ext_g2)
    };
    let (params, gradient) = escape_negative_curvature_with(
        &mn_fcn,
        params,
        gradient,
        trafo,
        false,
        &mut recompute_gradient,
    );
    (params, gradient, mn_fcn.num_of_calls().saturating_add(1))
}

#[expect(
    clippy::indexing_slicing,
    reason = "every index is a free parameter, and the vectors cover all of them"
)]
fn escape_negative_curvature_with(
    fcn: &MnFcn,
    mut params: MinimumParameters,
    mut gradient: FunctionGradient,
    trafo: &MnUserTransformation,
    has_gstep: bool,
    recompute_gradient: &mut impl FnMut(&MinimumParameters, &FunctionGradient) -> FunctionGradient,
) -> (MinimumParameters, FunctionGradient) {
    let n = gradient.g2().len();

    // Mirrors ROOT NegativeG2LineSearch.cxx:62-123 (v6-36-08): repair one
    // offending coordinate per pass, then recompute the full gradient before
    // scanning again. Rust permits one extra pass to preserve the established
    // start-at-limit escape regression at zero-Jacobian transform singularities.
    let passes = n.saturating_add(1).saturating_mul(2);
    'pass: for _ in 0..passes {
        for i in 0..n {
            if gradient.g2()[i] <= 0.0 {
                let mut step = DVector::zeros(n);
                let gstep = if has_gstep { gradient.gstep()[i] } else { 1.0 };
                let zero_grad = gradient.grad()[i].abs() < trafo.precision().eps();
                let zero_g2 = gradient.g2()[i].abs() < trafo.precision().eps();
                let zero_gstep = gstep.abs() < trafo.precision().eps();
                if zero_grad && zero_g2 && zero_gstep {
                    continue;
                }

                let at_limit = is_at_zero_jacobian_limit(trafo, &params, i);
                // ROOT NegativeG2LineSearch.cxx:80-83 uses the signed gradient
                // step for negative curvature, including a zero gradient at a limit.
                step[i] = if zero_grad && zero_g2 && at_limit {
                    // Waived branch: ROOT skips the exact zero-gradient,
                    // zero-Jacobian limit singularity and therefore defines no
                    // direction there. Keep Rust's documented start-at-limit
                    // escape direction; use a finite internal probe so the seed
                    // has enough curvature information not to converge at the
                    // transform singularity.
                    gstep.abs().max(1.0)
                } else if zero_grad && zero_g2 {
                    // Same ROOT-skipped branch away from a detected transform
                    // singularity: preserve the established positive probe.
                    gstep
                } else if gradient.grad()[i] < 0.0 {
                    gstep
                } else {
                    -gstep
                };

                let gdel = step[i] * gradient.grad()[i];
                let ls = mn_linesearch(fcn, &params, &step, gdel, trafo.precision());

                let actual_step = ls.x * &step;
                params =
                    MinimumParameters::with_step(params.vec() + &actual_step, actual_step, ls.y);
                gradient = recompute_gradient(&params, &gradient);
                if !gradient.is_valid() {
                    return (params, gradient);
                }

                continue 'pass;
            }
        }

        // No coordinate needs a repair.
        break;
    }

    (params, gradient)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fcn::FCN;
    use crate::parameter::MinuitParameter;

    /// f(x, y) = (x^2 - 1)^2 + 4 y^2 with a user Hessian and no g2.
    /// The Hessian diagonal is 12 x^2 - 4 and 8. It is negative at x = 0.1.
    struct DoubleWell;

    impl FCN for DoubleWell {
        fn value(&self, p: &[f64]) -> f64 {
            (p[0] * p[0] - 1.0).powi(2) + 4.0 * p[1] * p[1]
        }

        fn has_hessian(&self) -> bool {
            true
        }

        /// Lower triangle, row by row: h00, h10, h11.
        fn hessian(&self, p: &[f64]) -> Vec<f64> {
            vec![12.0 * p[0] * p[0] - 4.0, 0.0, 8.0]
        }
    }

    impl FCNGradient for DoubleWell {
        fn gradient(&self, p: &[f64]) -> Vec<f64> {
            vec![4.0 * p[0] * (p[0] * p[0] - 1.0), 8.0 * p[1]]
        }
    }

    /// A positive transformed Hessian diagonal sets the seed g2.
    #[test]
    fn seed_g2_includes_the_bound_curvature() {
        let (lo, up, x0) = (0.5, 3.0, 1.5);
        let trafo = MnUserTransformation::new(vec![
            MinuitParameter::with_limits(0, "x", x0, 0.1, lo, up),
            MinuitParameter::new(1, "y", 0.5, 0.1),
        ]);

        let seed =
            MigradSeedGenerator::generate_with_gradient(&DoubleWell, &trafo, &MnStrategy::new(1));

        let g2 = seed.state().gradient().g2();
        // For the sine map, J² = (x - lo) * (up - x) and d²x/du² = midpoint - x.
        let jacobian_term = (x0 - lo) * (up - x0) * (12.0 * x0 * x0 - 4.0);
        let gradient_term = (f64::midpoint(lo, up) - x0) * 4.0 * x0 * (x0 * x0 - 1.0);
        let expected_x = jacobian_term + gradient_term;
        assert!(
            (g2[0] - expected_x).abs() < 1e-10,
            "g2[0] = {}, expected {}",
            g2[0],
            expected_x
        );
        // y is unbounded, so dxdi is exactly 1 and g2[1] is exactly 8. The bound
        // 1e-12 is about 560 ulp of 8 (ulp 1.8e-15).
        assert!((g2[1] - 8.0).abs() < 1e-12, "g2[1] = {}", g2[1]);
    }

    /// A non-positive Hessian diagonal at the start sends the seed through the
    /// negative-curvature escape. The recomputed gradient keeps the Hessian g2.
    #[test]
    fn seed_escape_keeps_hessian_g2() {
        let trafo = MnUserTransformation::new(vec![
            MinuitParameter::new(0, "x", 0.1, 0.1),
            MinuitParameter::new(1, "y", 0.5, 0.1),
        ]);

        let seed =
            MigradSeedGenerator::generate_with_gradient(&DoubleWell, &trafo, &MnStrategy::new(1));

        let x_end = seed.state().parameters().vec()[0];
        assert!(
            (x_end - 0.1).abs() > 0.5,
            "the escape did not move x from 0.1: x = {x_end}"
        );
        let g2 = seed.state().gradient().g2();
        let expected_x = 12.0 * x_end * x_end - 4.0;
        // Both sides evaluate the same expression of x_end, so they agree to a few
        // ulp of 7.7 (ulp 8.9e-16). The bound 1e-10 is far above that.
        assert!(
            (g2[0] - expected_x).abs() < 1e-10,
            "g2[0] = {}, Hessian diagonal {} (the heuristic is 2/0.1^2 = 200)",
            g2[0],
            expected_x
        );
        // y is unbounded, so dxdi is exactly 1 and g2[1] is exactly 8. The bound
        // 1e-12 is about 560 ulp of 8 (ulp 1.8e-15).
        assert!((g2[1] - 8.0).abs() < 1e-12, "g2[1] = {}", g2[1]);
    }

    /// ROOT inverts a curvature only if it is larger than the precision, not equal to it.
    #[test]
    fn seed_variances_are_inverse_curvatures_above_the_precision() {
        let eps = MnUserTransformation::new(Vec::new()).precision().eps();
        let g2 = DVector::from_vec(vec![4.0, eps, 0.5 * eps, -4.0]);
        let zero = DVector::zeros(4);
        let gradient = FunctionGradient::new(zero.clone(), g2, zero);
        let variances = |signed| {
            let (error, _) = build_seed_error_and_edm(&gradient, eps, signed);
            error.matrix().diagonal().as_slice().to_vec()
        };
        // Zero tolerance: the inverse of a power of two is exact.
        assert_eq!(variances(false), [0.25, 1.0, 1.0, 1.0]);
        assert_eq!(variances(true), [0.25, 1.0, 1.0, -0.25]);
    }

    #[test]
    fn a_curvature_of_zero_counts_as_negative() {
        let of = |g2: [f64; 2]| {
            let zero = DVector::zeros(2);
            has_negative_g2(&FunctionGradient::new(
                zero.clone(),
                DVector::from_row_slice(&g2),
                zero,
            ))
        };
        assert!(!of([1.0, 2.0]));
        assert!(of([1.0, 0.0]));
        assert!(of([-1.0, 2.0]));
    }

    /// The transformation of a limited parameter has no slope right at a limit.
    #[test]
    fn only_a_limited_parameter_at_its_limit_has_no_slope() {
        use std::f64::consts::FRAC_PI_2;
        let trafo = MnUserTransformation::new(vec![
            MinuitParameter::new(0, "free", 0.0, 0.1),
            MinuitParameter::with_limits(1, "both", 0.5, 0.1, 0.0, 1.0),
            MinuitParameter::with_lower_limit(2, "lower", 0.5, 0.1, 0.0),
            MinuitParameter::with_upper_limit(3, "upper", 0.5, 0.1, 1.0),
        ]);
        let at = |internal: [f64; 4]| {
            let params = MinimumParameters::new(DVector::from_row_slice(&internal), 0.0);
            [0, 1, 2, 3].map(|i| is_at_zero_jacobian_limit(&trafo, &params, i))
        };
        assert_eq!(at([0.0, FRAC_PI_2, 0.0, 0.0]), [false, true, true, true]);
        assert_eq!(at([0.0, 0.5, 0.5, 0.5]), [false; 4]);
    }

    /// Where the function has neither slope nor curvature, the first step is the gradient step,
    /// and a whole unit at a limit. Return the first trial point. The points after it come from the
    /// line search, which has its own test against ROOT.
    fn first_trial_on_a_plateau(limited: bool, grad: f64, g2: f64, gstep: f64) -> Option<f64> {
        let parameter = if limited {
            MinuitParameter::with_lower_limit(0, "x", 0.0, 0.1, 0.0)
        } else {
            MinuitParameter::new(0, "x", 0.0, 0.1)
        };
        let trafo = MnUserTransformation::new(vec![parameter]);
        let points = std::cell::RefCell::new(Vec::new());
        let bowl = |p: &[f64]| {
            points.borrow_mut().push(p[0]);
            (p[0] - 8.0).powi(2)
        };
        let fcn = MnFcn::new(&bowl, &trafo);
        let one = |x| DVector::from_element(1, x);
        let _ = escape_negative_curvature_with(
            &fcn,
            MinimumParameters::new(one(0.0), 64.0),
            FunctionGradient::new(one(grad), one(g2), one(gstep)),
            &trafo,
            true,
            &mut |_, _| FunctionGradient::new(one(0.0), one(1.0), one(0.1)),
        );
        points.take().first().copied()
    }

    /// Each pass repairs one coordinate. It ends after two passes per coordinate and two more, one
    /// of them more than in ROOT, also if the curvature stays negative.
    #[test]
    fn repairs_of_a_negative_curvature_come_to_an_end() {
        for n in 1..=3 {
            let trafo = MnUserTransformation::new(
                (0..n)
                    .map(|i| MinuitParameter::new(i, format!("x{i}"), 0.0, 0.1))
                    .collect(),
            );
            let all = |x| DVector::from_element(n, x);
            let repairs = |curvature_after: f64| {
                let mut count = 0;
                let _ = escape_negative_curvature_with(
                    &MnFcn::new(&|p: &[f64]| p.iter().sum(), &trafo),
                    MinimumParameters::new(all(0.0), 0.0),
                    FunctionGradient::new(all(1.0), all(-1.0), all(0.1)),
                    &trafo,
                    true,
                    &mut |_, _| {
                        count += 1;
                        FunctionGradient::new(all(1.0), all(curvature_after), all(0.1))
                    },
                );
                count
            };
            assert_eq!(repairs(-1.0), 2 * n + 2);
            assert_eq!(repairs(1.0), 1);
        }
    }

    #[test]
    fn a_plateau_is_left_by_the_gradient_step() {
        let first = first_trial_on_a_plateau;
        // No slope, no curvature and no step: nothing to try.
        assert_eq!(first(false, 0.0, 0.0, 0.0), None);
        // Zero tolerance: the first trial is the start at zero plus the step.
        assert_eq!(first(false, 0.0, 0.0, 0.25), Some(0.25));
        assert_eq!(first(false, -1.0, 0.0, 0.25), Some(0.25));
        assert_eq!(first(false, 1.0, 0.0, 0.25), Some(-0.25));
        // ROOT takes the step backwards if only the slope is zero.
        assert_eq!(first(false, 0.0, -1.0, 0.25), Some(-0.25));
        // At the lower limit an internal step of 1 is sqrt(2) - 1. Zero tolerance: the same operations.
        let at_the_limit = std::f64::consts::SQRT_2 - 1.0;
        assert_eq!(first(true, 0.0, 0.0, 0.25), Some(at_the_limit));
    }
}
