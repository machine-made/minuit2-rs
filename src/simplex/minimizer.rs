// SPDX-License-Identifier: LGPL-2.1-or-later
//! `SimplexMinimizer`: composes seed generator + builder.
//!
//! Internal minimizer component used by the public `MnSimplex` API.

use super::builder::SimplexBuilder;
use super::seed::SimplexSeedGenerator;
use crate::minimum::FunctionMinimum;
use crate::minimum::seed::MinimumSeed;
use crate::mn_fcn::MnFcn;
use crate::strategy::MnStrategy;
use crate::user_transformation::MnUserTransformation;

/// Compose seed generation and Nelder–Mead iterations.
/// # Examples
///
/// ```
/// use minuit2::{MinuitParameter, MnStrategy, MnUserTransformation};
/// use minuit2::mn_fcn::MnFcn;
/// let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 0.0, 0.1)]);
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let fcn = MnFcn::new(&f, &trafo);
/// let strategy = MnStrategy::default();
/// let minimum = minuit2::simplex::minimizer::SimplexMinimizer::minimize(&fcn, &trafo, &strategy, 1000, 1e-8);
/// assert!((minimum.params()[0] - 1.0).abs() < 1e-3);
/// ```
#[derive(Debug)]
pub struct SimplexMinimizer;

impl SimplexMinimizer {
    /// Generate a seed and run Nelder–Mead with the objective error definition scaling the tolerance.
    pub fn minimize(
        fcn: &MnFcn,
        trafo: &MnUserTransformation,
        strategy: &MnStrategy,
        maxfcn: usize,
        tolerance: f64,
    ) -> FunctionMinimum {
        // Generate seed (initial point + gradient)
        let seed = SimplexSeedGenerator::generate(fcn, trafo, strategy);
        // ROOT checks the budget before iterating (ModularFunctionMinimizer.cxx:78-85).
        if seed.is_valid() && fcn.num_of_calls() >= maxfcn {
            return FunctionMinimum::with_call_limit(seed, Vec::new(), fcn.error_def());
        }
        Self::minimize_from(fcn, seed, maxfcn, tolerance)
    }

    /// Run Nelder–Mead from a seed. The calls that `fcn` made before count against the limit.
    pub(crate) fn minimize_from(
        fcn: &MnFcn,
        seed: MinimumSeed,
        maxfcn: usize,
        tolerance: f64,
    ) -> FunctionMinimum {
        let up = fcn.error_def();

        if !seed.is_valid() {
            return FunctionMinimum::new(seed, Vec::new(), up);
        }

        // The builder EDM target is tolerance scaled by Up.
        // (`0.001` scaling is specific to Migrad's internal criterion, not Simplex.)
        // ROOT never lets it fall below `eps2` (ModularFunctionMinimizer.cxx:73-76).
        let minedm = (tolerance * up).max(seed.precision().eps2());

        // Run Nelder-Mead iteration
        let states = SimplexBuilder::minimum(fcn, &seed, maxfcn, minedm);

        // Check if we hit call limit
        let nfcn = fcn.num_of_calls();
        if nfcn > maxfcn {
            FunctionMinimum::with_call_limit(seed, states, up)
        } else if let Some(last) = states.last() {
            if last.edm() > minedm {
                FunctionMinimum::above_max_edm(seed, states, up)
            } else {
                FunctionMinimum::new(seed, states, up)
            }
        } else {
            FunctionMinimum::new(seed, states, up)
        }
    }
}
