// SPDX-License-Identifier: LGPL-2.1-or-later
//! Simplex seed generator.
//!
//! Creates the initial `MinimumSeed` for the Simplex minimizer by evaluating
//! the FCN at the starting point and computing an initial gradient estimate.

use nalgebra::DVector;

use crate::gradient::InitialGradientCalculator;
use crate::minimum::error::MinimumError;
use crate::minimum::parameters::MinimumParameters;
use crate::minimum::seed::MinimumSeed;
use crate::minimum::state::MinimumState;
use crate::mn_fcn::MnFcn;
use crate::strategy::MnStrategy;
use crate::user_transformation::MnUserTransformation;

/// Create the initial internal state for Nelder–Mead.
/// # Examples
///
/// ```
/// use minuit2::{MinuitParameter, MnStrategy, MnUserTransformation};
/// use minuit2::mn_fcn::MnFcn;
/// let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 0.0, 0.1)]);
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let fcn = MnFcn::new(&f, &trafo);
/// let strategy = MnStrategy::default();
/// let seed = minuit2::simplex::seed::SimplexSeedGenerator::generate(&fcn, &trafo, &strategy);
/// assert!(seed.is_valid());
/// assert_eq!(fcn.num_of_calls(), 1);
/// ```
#[derive(Debug)]
pub struct SimplexSeedGenerator;

impl SimplexSeedGenerator {
    /// Evaluate the starting point and estimate initial derivatives from parameter errors.
    pub fn generate(
        fcn: &MnFcn,
        trafo: &MnUserTransformation,
        strategy: &MnStrategy,
    ) -> MinimumSeed {
        // Get initial internal parameter values
        let int_values = trafo.initial_internal_values();
        let int_vec = DVector::from_vec(int_values.clone());

        // Evaluate FCN at starting point (MnFcn handles int→ext transform)
        let fval = fcn.call(&int_values);

        // Build initial parameters
        let params = MinimumParameters::new(int_vec, fval);

        // Compute initial gradient (heuristic, no FCN calls)
        let grad_calc = InitialGradientCalculator::new(*strategy);
        let gradient = grad_calc.compute(fcn, &params, trafo);

        // Build diagonal covariance from 1/g2
        let eps2 = trafo.precision().eps2();
        let variances = gradient
            .g2()
            .map(|g2i| if g2i.abs() > eps2 { 1.0 / g2i } else { 1.0 });
        let diag = nalgebra::DMatrix::from_diagonal(&variances);

        let error = MinimumError::new(diag, 1.0);

        // EDM = gradient^T * error_matrix * gradient
        let edm = {
            let g = gradient.grad();
            let e = error.matrix();
            let tmp = e * g;
            g.dot(&tmp)
        };

        let state = MinimumState::new(params, error, gradient, edm, fcn.num_of_calls());

        MinimumSeed::new(state, trafo.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fcn::FCN;
    use crate::parameter::MinuitParameter;

    struct HalfUp;

    impl FCN for HalfUp {
        fn value(&self, p: &[f64]) -> f64 {
            p.iter().map(|x| x * x).sum()
        }

        fn error_def(&self) -> f64 {
            0.5
        }
    }

    /// With `up = 0.5` the curvature estimate is `1 / step^2`, exact for a power of two.
    #[test]
    fn variances_are_inverse_curvatures_above_the_precision_floor() {
        let trafo = MnUserTransformation::new(vec![
            MinuitParameter::new(0, "above", 0.0, 0.125),
            MinuitParameter::new(1, "equal", 0.0, 4096.0),
            MinuitParameter::new(2, "below", 0.0, 8192.0),
        ]);
        let fcn = MnFcn::new(&HalfUp, &trafo);
        let seed = SimplexSeedGenerator::generate(&fcn, &trafo, &MnStrategy::new(1));
        let state = seed.state();
        // The second parameter is exactly at the floor, which counts as no curvature.
        // Zero tolerance: a value on the other side of the floor takes the other branch.
        assert_eq!(state.gradient().g2()[1], trafo.precision().eps2());
        let variances = state.error().matrix().diagonal();
        // Zero tolerance: the inverse of a power of two is exact.
        assert_eq!(variances.as_slice(), [0.015_625, 1.0, 1.0]);
    }
}
