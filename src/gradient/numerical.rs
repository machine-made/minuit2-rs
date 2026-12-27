// SPDX-License-Identifier: LGPL-2.1-or-later
//! Two-point numerical gradient calculator.
//!
//! Computes the gradient using central differences:
//! `g_i = (f(x+h) - f(x-h)) / 2h`, with adaptive step
//! sizing refined over multiple cycles. Also computes g2 (second derivative
//! estimate) and gstep (optimal step size).
//!
//! Mirrors ROOT v6-36-08 `Numerical2PGradientCalculator.cxx` lines 54-151:
//! start from the supplied heuristic/previous gradient, include ROOT's
//! `epspri = eps2 + abs(grd * eps2)` curvature floor, use `8*eps*eps` as the
//! very-small step floor, and test step convergence before spending FCN calls.
//! The roundoff floor is applied after the step-growth cap, as in ROOT.

use crate::minimum::gradient::FunctionGradient;
use crate::minimum::parameters::MinimumParameters;
use crate::mn_fcn::MnFcn;
use crate::strategy::MnStrategy;
use crate::user_transformation::MnUserTransformation;

/// Estimate internal derivatives with adaptive two point central differences.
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
/// use minuit2::gradient::Numerical2PGradientCalculator;
/// let g = Numerical2PGradientCalculator::new(strategy)
///     .compute(&fcn, seed.parameters(), &trafo, seed.gradient());
/// assert!((g.grad()[0] + 2.0).abs() < 1e-3);
/// ```
#[derive(Debug)]
pub struct Numerical2PGradientCalculator {
    strategy: MnStrategy,
}

impl Numerical2PGradientCalculator {
    /// Create a central difference calculator using the supplied refinement strategy.
    #[must_use]
    pub fn new(strategy: MnStrategy) -> Self {
        Self { strategy }
    }

    /// Compute gradient from scratch (no previous gradient available).
    /// Uses the heuristic gradient's gstep as initial step sizes.
    ///
    /// # Panics
    /// Panics if parameter or derivative vectors are shorter than the variable parameter count.
    #[expect(
        clippy::indexing_slicing,
        reason = "the documentation states the lengths that prevent a panic"
    )]
    pub fn compute(
        &self,
        fcn: &MnFcn,
        params: &MinimumParameters,
        trafo: &MnUserTransformation,
        initial_gradient: &FunctionGradient,
    ) -> FunctionGradient {
        let n = trafo.variable_parameters();
        let eps = trafo.precision().eps();
        let eps2 = trafo.precision().eps2();
        let fcnmin = params.fval();
        let dfmin = 8.0 * eps2 * (fcnmin.abs() + fcn.up());
        let vrysml = 8.0 * eps * eps;

        let x = params.vec();
        let ncycles = self.strategy.grad_ncycles();
        let step_tol = self.strategy.grad_step_tol();
        let grad_tol = self.strategy.grad_tol();

        let mut grad = initial_gradient.grad().clone();
        let mut g2 = initial_gradient.g2().clone();
        let mut gstep = initial_gradient.gstep().clone();
        let mut xp = x.clone();
        let mut xm = x.clone();

        for i in 0..n {
            let ext_idx = trafo.ext_of_int(i);
            let xi = x[i];
            let p = trafo.parameter(ext_idx);
            let has_limits = p.has_limits() || p.has_lower_limit() || p.has_upper_limit();

            // Initial step from heuristic gradient
            let mut gstepi = initial_gradient.gstep()[i].max(vrysml);
            let mut g2i = initial_gradient.g2()[i];

            // Ncycles of refinement
            // ROOT keeps this curvature floor fixed across the parameter's cycles.
            let epspri = eps2 + (grad[i] * eps2).abs();
            let mut stepb4 = 0.0;
            for _cycle in 0..ncycles {
                // Optimal step: balance truncation vs roundoff error
                let optstp = (dfmin / (g2i.abs() + epspri)).sqrt();
                let mut step = optstp.max(0.1 * gstepi.abs());

                // Bounded parameter: cap step at 0.5
                if has_limits {
                    step = step.min(0.5);
                }

                let stpmax = 10.0 * gstepi.abs();
                let stpmin = vrysml.max(8.0 * eps2 * xi.abs());
                step = step.min(stpmax).max(stpmin);

                if ((step - stepb4) / step).abs() < step_tol {
                    break;
                }

                gstepi = step;
                stepb4 = step;

                // Central differences: f(x+h) - f(x-h)
                xp[i] = xi + step;
                xm[i] = xi - step;

                let fp = fcn.call(xp.as_slice());
                let fm = fcn.call(xm.as_slice());
                xp[i] = xi;
                xm[i] = xi;

                let grdb4 = grad[i];
                let grdi = 0.5 * (fp - fm) / step;
                let g2i_new = (fp + fm - 2.0 * fcnmin) / step / step;

                grad[i] = grdi;
                g2[i] = g2i_new;
                gstep[i] = gstepi;
                g2i = g2i_new;

                // Check convergence: gradient stabilization
                let grad_change = (grdi - grdb4).abs() / (grdi.abs() + dfmin / step);
                if grad_change < grad_tol {
                    break;
                }
            }
        }

        FunctionGradient::new(grad, g2, gstep)
    }

    /// Compute gradient using previous gradient's step sizes as starting point.
    /// More efficient than `compute()` since step sizes are already tuned.
    ///
    /// # Panics
    /// Panics if parameter or derivative vectors are shorter than the variable parameter count.
    #[expect(
        clippy::indexing_slicing,
        reason = "the documentation states the lengths that prevent a panic"
    )]
    pub fn compute_with_previous(
        &self,
        fcn: &MnFcn,
        params: &MinimumParameters,
        trafo: &MnUserTransformation,
        previous: &FunctionGradient,
    ) -> FunctionGradient {
        let n = trafo.variable_parameters();
        let eps = trafo.precision().eps();
        let eps2 = trafo.precision().eps2();
        let fcnmin = params.fval();
        let dfmin = 8.0 * eps2 * (fcnmin.abs() + fcn.up());
        let vrysml = 8.0 * eps * eps;

        let x = params.vec();
        let ncycles = self.strategy.grad_ncycles();
        let step_tol = self.strategy.grad_step_tol();
        let grad_tol = self.strategy.grad_tol();

        let mut grad = previous.grad().clone();
        let mut g2 = previous.g2().clone();
        let mut gstep = previous.gstep().clone();
        let mut xp = x.clone();
        let mut xm = x.clone();

        for i in 0..n {
            let ext_idx = trafo.ext_of_int(i);
            let xi = x[i];
            let p = trafo.parameter(ext_idx);
            let has_limits = p.has_limits() || p.has_lower_limit() || p.has_upper_limit();

            // Start from previous step sizes
            let mut gstepi = previous.gstep()[i].max(vrysml);
            let mut g2i = previous.g2()[i];

            // ROOT keeps this curvature floor fixed across the parameter's cycles.
            let epspri = eps2 + (grad[i] * eps2).abs();
            let mut stepb4 = 0.0;
            for _cycle in 0..ncycles {
                let optstp = (dfmin / (g2i.abs() + epspri)).sqrt();
                let mut step = optstp.max(0.1 * gstepi.abs());

                if has_limits {
                    step = step.min(0.5);
                }

                let stpmax = 10.0 * gstepi.abs();
                let stpmin = vrysml.max(8.0 * eps2 * xi.abs());
                step = step.min(stpmax).max(stpmin);

                if ((step - stepb4) / step).abs() < step_tol {
                    break;
                }

                gstepi = step;
                stepb4 = step;

                xp[i] = xi + step;
                xm[i] = xi - step;

                let fp = fcn.call(xp.as_slice());
                let fm = fcn.call(xm.as_slice());
                xp[i] = xi;
                xm[i] = xi;

                let grdb4 = grad[i];
                let grdi = 0.5 * (fp - fm) / step;
                let g2i_new = (fp + fm - 2.0 * fcnmin) / step / step;

                grad[i] = grdi;
                g2[i] = g2i_new;
                gstep[i] = gstepi;
                g2i = g2i_new;

                let grad_change = (grdi - grdb4).abs() / (grdi.abs() + dfmin / step);
                if grad_change < grad_tol {
                    break;
                }
            }
        }

        FunctionGradient::new(grad, g2, gstep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fcn::FCN;
    use crate::parameter::MinuitParameter;
    use crate::user_transformation::MnUserTransformation;
    use nalgebra::DVector;

    struct Quadratic;
    impl FCN for Quadratic {
        fn value(&self, p: &[f64]) -> f64 {
            // f(x,y) = x² + 4y²
            p[0] * p[0] + 4.0 * p[1] * p[1]
        }
    }

    #[test]
    fn numerical_gradient_keeps_roundoff_floor_when_growth_cap_is_smaller() {
        let x = 2e-6;
        let f = |p: &[f64]| (p[0] / x).powi(2);
        let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", x, 1e-14)]);
        let fcn = MnFcn::new(&f, &trafo);
        let params = MinimumParameters::new(DVector::from_element(1, x), 1.0);
        let gradient = FunctionGradient::new(
            DVector::from_element(1, 2.0 / x),
            DVector::from_element(1, 2.0 / (x * x)),
            DVector::from_element(1, 1e-14),
        );
        let step_floor = 8.0 * trafo.precision().eps2() * x;
        let mut strategy = MnStrategy::default();
        strategy.set_gradient_ncycles(1);
        let calc = Numerical2PGradientCalculator::new(strategy);

        for result in [
            calc.compute(&fcn, &params, &trafo, &gradient),
            calc.compute_with_previous(&fcn, &params, &trafo, &gradient),
        ] {
            assert_eq!(result.gstep()[0], step_floor);
            assert!((result.grad()[0] * x / 2.0 - 1.0).abs() < 1e-8);
        }
    }

    #[test]
    fn numerical_gradient_quadratic() {
        let params = vec![
            MinuitParameter::new(0, "x", 3.0, 0.1),
            MinuitParameter::new(1, "y", 2.0, 0.1),
        ];
        let trafo = MnUserTransformation::new(params);
        let fcn = MnFcn::new(&Quadratic, &trafo);
        let strategy = MnStrategy::default();

        // Evaluate at (3, 2) → f = 9 + 16 = 25
        let x = DVector::from_vec(vec![3.0, 2.0]);
        let min_params = MinimumParameters::new(x, 25.0);

        // Heuristic initial gradient (just for step sizes)
        let ig = crate::gradient::InitialGradientCalculator::new(strategy);
        let init_grad = ig.compute(&fcn, &min_params, &trafo);

        let calc = Numerical2PGradientCalculator::new(strategy);
        let grad = calc.compute(&fcn, &min_params, &trafo, &init_grad);

        // df/dx = 2x = 6, df/dy = 8y = 16
        assert!(
            (grad.grad()[0] - 6.0).abs() < 0.01,
            "dfdx should be ~6.0, got {}",
            grad.grad()[0]
        );
        assert!(
            (grad.grad()[1] - 16.0).abs() < 0.1,
            "dfdy should be ~16.0, got {}",
            grad.grad()[1]
        );
    }
}
