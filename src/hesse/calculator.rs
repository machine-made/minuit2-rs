// SPDX-License-Identifier: LGPL-2.1-or-later
//! Core Hesse algorithm: use a supplied Hessian or compute finite differences.
//!
//! Steps:
//! 1. Diagonal elements via 5-point refinement
//! 2. Gradient refinement using Hessian info (if strategy > 0)
//! 3. Off-diagonal elements via cross-derivatives
//! 4. Make positive-definite
//! 5. Invert Hessian → covariance

use nalgebra::{DMatrix, DVector};

use crate::gradient::{InitialGradientCalculator, Numerical2PGradientCalculator};
use crate::minimum::error::MinimumError;
use crate::minimum::gradient::FunctionGradient;
use crate::minimum::state::MinimumState;
use crate::mn_fcn::MnFcn;
use crate::posdef::{force_pos_def, has_no_minimum_along_an_axis};
use crate::strategy::MnStrategy;
use crate::user_transformation::MnUserTransformation;

use super::analytical::invert;
use super::gradient::HessianGradientCalculator;

/// Result of a Hesse calculation.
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
/// let result = minuit2::hesse::calculator::calculate(&fcn, seed.state(), &trafo, &strategy, 1000);
/// assert!(!result.hesse_failed);
/// assert!(!result.invert_failed);
/// assert!(result.state.error().is_valid());
/// ```
#[derive(Debug)]
pub struct HesseResult {
    /// Updated internal minimization state.
    pub state: MinimumState,
    /// Whether Hessian construction failed.
    pub hesse_failed: bool,
    /// Whether Hessian inversion failed.
    pub invert_failed: bool,
    /// Whether the Hessian required a positive definite correction.
    pub made_pos_def: bool,
}

/// Keep the diagonal estimate when the running call budget is exhausted.
fn call_limit_result(
    state: &MinimumState,
    g2: &DVector<f64>,
    eps2: f64,
    nfcn: usize,
) -> HesseResult {
    // ROOT MnHesse.cxx:296-307 returns the old gradient and EDM, with a
    // diagonal covariance and a call-limit error status.
    let diagonal = g2.map(|curvature| {
        let inverse = if curvature < eps2 {
            1.0
        } else {
            1.0 / curvature
        };
        if inverse < eps2 { 1.0 } else { inverse }
    });
    let mut error = MinimumError::new(DMatrix::from_diagonal(&diagonal), 1.0);
    error.set_reached_call_limit(true);
    HesseResult {
        state: MinimumState::new(
            state.parameters().clone(),
            error,
            state.gradient().clone(),
            state.edm(),
            nfcn,
        ),
        hesse_failed: false,
        invert_failed: false,
        made_pos_def: false,
    }
}

/// Run the full Hesse algorithm.
///
/// Use the supplied Hessian when the saved gradient is analytical and the function supports both derivatives.
/// Otherwise, compute finite differences. Invert the Hessian and return an updated state.
///
/// The supplied-Hessian path returns the first derivatives of the input state with zero step sizes.
/// A manually constructed analytical gradient at a singular parameter limit needs an
/// external derivative to transform a supplied Hessian. If it is unavailable, Hesse
/// reports construction failure.
/// ROOT also drops the saved steps there (MnHesse.cxx:128).
/// Before numerical Hesse, analytical gradients receive numerical curvature and steps, following MnHesse.cxx:202-210.
#[expect(
    clippy::many_single_char_names,
    reason = "the names follow the matrix notation of the reference"
)]
#[expect(
    clippy::too_many_lines,
    reason = "keeps the Hessian passes together in reference order"
)]
#[expect(
    clippy::indexing_slicing,
    reason = "every index is below `n`, the dimension of each vector and matrix here"
)]
pub fn calculate(
    fcn: &MnFcn,
    state: &MinimumState,
    trafo: &MnUserTransformation,
    strategy: &MnStrategy,
    maxcalls: usize,
) -> HesseResult {
    // A user gradient without every free parameter leaves nothing to estimate the EDM from.
    if !state.is_valid() || !state.gradient().is_valid() {
        return super::analytical::hesse_failed(state);
    }

    // ROOT MnHesse.cxx:87-95 selects the analytical path before any function call.
    if state.gradient().is_analytical() && fcn.fcn().has_gradient() && fcn.fcn().has_hessian() {
        return super::analytical::calculate(fcn.fcn(), state, trafo);
    }

    let n = trafo.variable_parameters();
    let eps2 = trafo.precision().eps2();
    let up = fcn.up();
    let x = state.parameters().vec().clone();
    // ROOT MnHesse.cxx:184 evaluates the center before the diagonal probes.
    let amin = fcn.call(x.as_slice());
    let ncycles = strategy.hess_ncycles();
    let hess_step_tol = strategy.hess_step_tol();
    let hess_g2_tol = strategy.hess_g2_tol();

    // Starting gradient info
    let g = state.gradient();
    let mut g2 = g.g2().clone();
    let mut gstep = g.gstep().clone();
    let mut grad = g.grad().clone();

    // ROOT MnHesse.cxx:202-210 recomputes numerical steps for an analytical gradient.
    if g.is_analytical() {
        let initial =
            InitialGradientCalculator::new(*strategy).compute(fcn, state.parameters(), trafo);
        let numerical = Numerical2PGradientCalculator::new(*strategy).compute(
            fcn,
            state.parameters(),
            trafo,
            &initial,
        );
        g2 = numerical.g2().clone();
        gstep = numerical.gstep().clone();
    }

    // --- Step 1: Diagonal Hessian elements ---
    let mut hessian_g2 = DVector::zeros(n);
    let mut hessian_gstep = DVector::zeros(n);
    let mut yy = DVector::zeros(n);

    for i in 0..n {
        let ext_idx = trafo.ext_of_int(i);
        let xi = x[i];
        let p = trafo.parameter(ext_idx);
        let has_limits = p.has_limits() || p.has_lower_limit() || p.has_upper_limit();

        let dmin = 8.0 * eps2 * (xi.abs() + eps2);
        let aimsag = eps2.sqrt() * (amin.abs() + up);
        let mut d = gstep[i].abs().max(dmin);
        let mut g2i = g2[i];

        for _cycle in 0..ncycles as usize {
            let mut fp = 0.0;
            let mut fm = 0.0;
            let mut sag = 0.0;
            let mut found_sag = false;
            for _ in 0..5 {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[i] = xi + d;
                xm[i] = xi - d;

                fp = fcn.call(xp.as_slice());
                fm = fcn.call(xm.as_slice());
                sag = 0.5 * (fp + fm - 2.0 * amin);
                if sag != 0.0 {
                    found_sag = true;
                    break;
                }

                if has_limits && d > 0.5 {
                    break;
                }
                d *= 10.0;
                if has_limits && d > 0.5 {
                    d = 0.51;
                }
            }

            if !found_sag {
                // ROOT v6-36-08 math/minuit2/src/MnHesse.cxx:242-267:
                // after all sag retries still yield zero curvature for a
                // parameter, MnHesse immediately returns a MnHesseFailed
                // diagonal state instead of continuing to off-diagonal terms.
                let mut diag = DMatrix::zeros(n, n);
                for j in 0..n {
                    let tmp = if g2[j] < eps2 { 1.0 } else { 1.0 / g2[j] };
                    diag[(j, j)] = if tmp < eps2 { 1.0 } else { tmp };
                }
                let mut error = MinimumError::new(diag, 1.0);
                error.set_hesse_failed(true);
                let failed_state = MinimumState::new(
                    state.parameters().clone(),
                    error,
                    state.gradient().clone(),
                    state.edm(),
                    fcn.num_of_calls(),
                );
                return HesseResult {
                    state: failed_state,
                    hesse_failed: true,
                    invert_failed: false,
                    made_pos_def: false,
                };
            }

            let dlast = d;
            let g2bfr = g2i;
            g2i = 2.0 * sag / (d * d);
            grad[i] = 0.5 * (fp - fm) / d;
            gstep[i] = d;
            yy[i] = fp;

            d = (2.0 * aimsag / g2i.abs()).sqrt();
            if has_limits {
                d = d.min(0.5);
            }
            d = d.max(dmin);

            let d_change = ((d - dlast) / d).abs();
            let g2_change = ((g2i - g2bfr) / g2i).abs();
            if d_change < hess_step_tol || g2_change < hess_g2_tol {
                break;
            }
            d = d.min(10.0 * dlast).max(0.1 * dlast);
        }

        hessian_g2[i] = g2i;
        hessian_gstep[i] = gstep[i];
        g2[i] = g2i;
        // ROOT MnHesse.cxx:296 checks only after each parameter's diagonal cycles.
        if fcn.num_of_calls() > maxcalls {
            return call_limit_result(state, &g2, eps2, fcn.num_of_calls());
        }
    }

    // --- Step 2: Refine gradient using Hessian info (strategy > 0) ---
    if strategy.strategy() > 0 {
        let diagonal_gradient = FunctionGradient::new(grad, g2, gstep);
        let refined_grad = HessianGradientCalculator::compute(
            fcn,
            state.parameters(),
            trafo,
            strategy,
            &diagonal_gradient,
        );
        grad = refined_grad.grad().clone();
        g2 = refined_grad.g2().clone();
        gstep = refined_grad.gstep().clone();
    }

    // --- Step 3: Off-diagonal Hessian elements ---
    let mut hessian = DMatrix::zeros(n, n);

    // Fill diagonal
    for i in 0..n {
        hessian[(i, i)] = hessian_g2[i];
    }

    // Off-diagonal: H(i,j) = (f(x+di*ei+dj*ej) + f0 - f(x+di*ei) - f(x+dj*ej)) / (di*dj)
    for i in 0..n {
        for j in i.saturating_add(1)..n {
            let di = hessian_gstep[i];
            let dj = hessian_gstep[j];

            let mut xpp = x.clone();
            xpp[i] += di;
            xpp[j] += dj;
            let fpp = fcn.call(xpp.as_slice());

            let cross = (fpp + amin - yy[i] - yy[j]) / (di * dj);
            hessian[(i, j)] = cross;
            hessian[(j, i)] = cross;
        }
    }

    // --- Step 4: Make positive-definite ---
    let shifted = has_no_minimum_along_an_axis(&hessian);
    let (hessian_pd, made_pos_def) = force_pos_def(hessian, trafo.precision());

    // --- Step 5: Invert Hessian → covariance ---
    let (error, invert_failed) = if let Some(cov) = invert(hessian_pd.clone()) {
        // ROOT gives a matrix that was made positive definite the change estimate 1
        // (MinimumError.h, MnHesse.cxx:403-407).
        let mut err = MinimumError::new(cov, if made_pos_def { 1.0 } else { 0.0 });
        err.set_made_pos_def(made_pos_def || shifted);
        (err, false)
    } else {
        // Inversion failed — return diagonal of 1/H_ii
        let mut diag = DMatrix::zeros(n, n);
        for i in 0..n {
            // An entry that is not a number also gives 1.
            if hessian_pd[(i, i)] > eps2 {
                diag[(i, i)] = 1.0 / hessian_pd[(i, i)];
            } else {
                diag[(i, i)] = 1.0;
            }
        }
        let mut err = MinimumError::new(diag, 1.0);
        err.set_invert_failed(true);
        (err, true)
    };

    // --- Step 6: EDM = 0.5 * g^T * V * g ---
    let gradient = FunctionGradient::new(grad.clone(), g2, gstep);
    let edm = {
        let g = gradient.grad();
        let e = error.matrix();
        0.5 * g.dot(&(e * g))
    };

    let new_state = MinimumState::new(
        state.parameters().clone(),
        error,
        gradient,
        edm,
        fcn.num_of_calls(),
    );

    HesseResult {
        state: new_state,
        hesse_failed: false,
        invert_failed,
        made_pos_def: made_pos_def || shifted,
    }
}
