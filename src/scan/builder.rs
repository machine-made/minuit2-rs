// SPDX-License-Identifier: LGPL-2.1-or-later
//! Brute-force `SCAn` minimum builder.
//!
//! Port of ROOT Minuit2 v6-36-08 `math/minuit2/src/ScanBuilder.cxx`.

use nalgebra::DVector;

use crate::minimum::error::MinimumError;
use crate::minimum::gradient::FunctionGradient;
use crate::minimum::parameters::MinimumParameters;
use crate::minimum::seed::MinimumSeed;
use crate::minimum::state::MinimumState;
use crate::mn_fcn::MnFcn;

/// Scan variable coordinates from a prepared starting state.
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
/// let states = minuit2::scan::builder::ScanBuilder::minimum(&fcn, &seed);
/// assert!(!states.is_empty());
/// assert!(states.last().unwrap().fval() < seed.fval());
/// ```
#[derive(Debug)]
pub struct ScanBuilder;

impl ScanBuilder {
    /// Scan each variable parameter once and keep the best point found.
    #[expect(
        clippy::indexing_slicing,
        reason = "every index is a free parameter, and the vectors cover all of them"
    )]
    pub fn minimum(fcn: &MnFcn, seed: &MinimumSeed) -> Vec<MinimumState> {
        let n = seed.n_variable_params();
        let mut x = seed.parameters().vec().as_slice().to_vec();
        let mut external = seed.trafo().transform(&x);
        let mut amin = seed.fval();
        let mut dirin = vec![0.0; n];

        for i in 0..n {
            let ext = seed.trafo().ext_of_int(i);
            if let Some((best_ext, best_fval)) = Self::scan_parameter(fcn, seed, ext, &mut external)
                && best_fval < amin
            {
                amin = best_fval;
                external[ext] = best_ext;
                x[i] = seed.trafo().ext2int(ext, best_ext);
            }
            dirin[i] = (2.0 * fcn.up() * seed.error().matrix()[(i, i)]).sqrt();
        }

        let params =
            MinimumParameters::with_step(DVector::from_vec(x), DVector::from_vec(dirin), amin);
        // There is no error matrix, so the reported errors are the steps, as in ROOT.
        let gradient =
            FunctionGradient::new(DVector::zeros(n), DVector::zeros(n), DVector::zeros(n));
        vec![MinimumState::new(
            params,
            MinimumError::not_available(n),
            gradient,
            0.0,
            fcn.num_of_calls(),
        )]
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the count is far below 2^53, so the conversion is exact"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "every index is a free parameter, and the vectors cover all of them"
    )]
    fn scan_parameter(
        fcn: &MnFcn,
        seed: &MinimumSeed,
        ext: usize,
        external: &mut [f64],
    ) -> Option<(f64, f64)> {
        let p = seed.trafo().parameter(ext);
        let val = p.value();
        // ROOT reads the step back from the error matrix of the seed, which loses it if the
        // error definition is tiny. The scan then covers a far smaller range than asked for.
        let err = p.error();
        let mut low = val - 2.0 * err;
        let mut high = val + 2.0 * err;
        if p.has_lower_limit() {
            low = low.max(p.lower_limit());
        }
        if p.has_upper_limit() {
            high = high.min(p.upper_limit());
        }

        let maxsteps = 41usize;
        let step = (high - low) / (maxsteps - 1) as f64;
        let original = external[ext];
        let mut best = None;
        for k in 0..maxsteps {
            let trial = low + k as f64 * step;
            external[ext] = trial;
            let internal: Vec<f64> = (0..seed.n_variable_params())
                .map(|i| {
                    let e = seed.trafo().ext_of_int(i);
                    seed.trafo().ext2int(e, external[e])
                })
                .collect();
            let fval = fcn.call(&internal);
            if best.is_none_or(|(_, best_fval)| fval < best_fval) {
                best = Some((trial, fval));
            }
        }
        external[ext] = original;
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::parameter::MinuitParameter;
    use crate::simplex::seed::SimplexSeedGenerator;
    use crate::strategy::MnStrategy;
    use crate::user_transformation::MnUserTransformation;

    /// The value of `x` at the end of a scan from `start`, with an error of 1.
    fn end_of_scan(function: &dyn crate::fcn::FCN, start: f64) -> f64 {
        let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", start, 1.0)]);
        let fcn = MnFcn::new(function, &trafo);
        let seed = SimplexSeedGenerator::generate(&fcn, &trafo, &MnStrategy::new(1));
        ScanBuilder::minimum(&fcn, &seed)
            .last()
            .unwrap()
            .parameters()
            .vec()[0]
    }

    #[test]
    fn a_scan_moves_only_to_a_lower_point() {
        // Zero tolerance: the start and the steps of a tenth of the error end on these numbers.
        assert_eq!(end_of_scan(&|_: &[f64]| 7.0, 0.5), 0.5);
        assert_eq!(end_of_scan(&|p: &[f64]| (p[0] - 1.0).powi(2), 0.0), 1.0);
    }

    /// Both ends of the range are lowest. The first one stays, as in ROOT. Zero tolerance: it is the
    /// start minus twice the error.
    #[test]
    fn the_first_of_two_equal_points_wins() {
        assert_eq!(end_of_scan(&|p: &[f64]| -p[0] * p[0], 0.0), -2.0);
    }
}
