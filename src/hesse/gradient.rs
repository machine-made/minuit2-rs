// SPDX-License-Identifier: LGPL-2.1-or-later
//! Hessian-based gradient refinement.
//!
//! Start from the diagonal sweep's gradient, curvature and steps.
//! Follow ROOT's HessianGradientCalculator.cxx:68-132 for probe sizes and convergence.

use crate::minimum::gradient::FunctionGradient;
use crate::minimum::parameters::MinimumParameters;
use crate::mn_fcn::MnFcn;
use crate::strategy::MnStrategy;
use crate::user_transformation::MnUserTransformation;

/// Refine internal first derivatives using the Hessian sweep curvature and steps.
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
/// use minuit2::hesse::gradient::HessianGradientCalculator;
/// let g = HessianGradientCalculator::compute(&fcn, seed.parameters(), &trafo, &strategy, seed.gradient());
/// assert!((g.grad()[0] + 2.0).abs() < 1e-3);
/// ```
#[derive(Debug)]
pub struct HessianGradientCalculator;

impl HessianGradientCalculator {
    /// Return the maximum number of gradient refinement cycles from the strategy.
    #[must_use]
    pub fn ncycle(strategy: &MnStrategy) -> u32 {
        strategy.hessian_gradient_ncycles()
    }

    /// Refine first derivatives while keeping the diagonal sweep's curvature estimates.
    ///
    /// # Panics
    /// Panics if derivative vectors or the coordinate mapping do not cover the internal parameters.
    pub fn compute(
        fcn: &MnFcn,
        params: &MinimumParameters,
        trafo: &MnUserTransformation,
        strategy: &MnStrategy,
        gradient: &FunctionGradient,
    ) -> FunctionGradient {
        Self::delta_gradient(fcn, params, trafo, strategy, gradient, |_, _| {})
    }

    // ROOT's DeltaGradient also returns an uncertainty per coordinate.
    // Hesse uses only the refined gradient. A callback lets its normal path
    // discard these diagnostics without allocating a second output vector.
    #[expect(
        clippy::indexing_slicing,
        reason = "compute documents that the derivative vectors cover the internal parameters"
    )]
    fn delta_gradient(
        fcn: &MnFcn,
        params: &MinimumParameters,
        trafo: &MnUserTransformation,
        strategy: &MnStrategy,
        gradient: &FunctionGradient,
        mut uncertainty: impl FnMut(usize, f64),
    ) -> FunctionGradient {
        let precision = trafo.precision();
        let eps2 = precision.eps2();
        let dfmin = 4.0 * eps2 * (params.fval().abs() + fcn.up());
        let mut x = params.vec().clone();
        let mut grad = gradient.grad().clone();
        let mut gstep = gradient.gstep().clone();
        let g2 = gradient.g2();

        for i in 0..x.len() {
            let xi = x[i];
            let minimum_step = 4.0 * eps2 * (xi + eps2);
            let epspri = eps2 + (grad[i] * eps2).abs();
            let optstp = (dfmin / (g2[i].abs() + epspri)).sqrt();
            let mut d = (0.2 * gstep[i].abs()).min(optstp).max(minimum_step);
            let mut previous_change = 10000.0;
            let mut delta = 0.0;

            for cycle in 0..Self::ncycle(strategy) {
                x[i] = xi + d;
                let fp = fcn.call(x.as_slice());
                x[i] = xi - d;
                let fm = fcn.call(x.as_slice());
                x[i] = xi;

                let old = grad[i];
                let new = (fp - fm) / (2.0 * d);
                let roundoff = precision.eps() * (fp.abs() + fm.abs()) / d;
                // Use the last probe even if it is rejected below.
                let difference = (old - new).abs();
                delta = if roundoff < difference {
                    difference
                } else {
                    roundoff
                };
                // ROOT stops on an exactly zero gradient; classify() avoids a float comparison
                // and keeps both signed zeros, with no epsilon.
                if matches!(new.classify(), std::num::FpCategory::Zero) {
                    break;
                }
                let change = ((old - new) / new).abs();
                if change > previous_change && cycle > 1 {
                    break;
                }
                previous_change = change;
                grad[i] = new;
                gstep[i] = d;

                if change < 0.05 || difference < roundoff || d < minimum_step {
                    break;
                }
                d *= 0.2;
            }
            uncertainty(i, delta);
        }

        FunctionGradient::new(grad, g2.clone(), gstep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MinuitParameter;
    use nalgebra::DVector;

    #[test]
    fn uncertainty_includes_the_last_probe() {
        let trafo = MnUserTransformation::new(
            ["x", "y", "z"]
                .into_iter()
                .enumerate()
                .map(|(i, name)| MinuitParameter::new(i, name, 0.0, 0.1))
                .collect(),
        );
        let f = |p: &[f64]| 1.0 + p[0] + p[0] * p[0] + p[1] * p[1] + p[2];
        let fcn = MnFcn::new(&f, &trafo);
        let point = MinimumParameters::new(DVector::zeros(3), 1.0);
        // Dyadic inputs give exact probes at +/- 2^-16. Exercise the
        // roundoff floor, a rejected zero slope and an accepted change.
        let h = 1.0 / 65536.0;
        let grad = FunctionGradient::new(
            DVector::from_vec(vec![1.0, 0.375, 1.03125]),
            DVector::from_element(3, 2.0),
            DVector::from_element(3, 5.0 * h),
        );
        let mut delta = [f64::NAN; 3];
        let refined = HessianGradientCalculator::delta_gradient(
            &fcn,
            &point,
            &trafo,
            &MnStrategy::new(1),
            &grad,
            |i, d| delta[i] = d,
        );
        assert_eq!(fcn.num_of_calls(), 6);
        assert_eq!(refined.grad().as_slice(), &[1.0, 0.375, 1.0]);
        assert_eq!(refined.gstep().as_slice(), &[h, 5.0 * h, h]);
        let floor = trafo.precision().eps() * (2.0 + 2.0 * h * h) / h;
        assert_eq!(
            delta.map(f64::to_bits),
            [floor, 0.375, 0.03125].map(f64::to_bits)
        );
    }
}
