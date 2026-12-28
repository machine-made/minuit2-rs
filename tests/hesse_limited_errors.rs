// SPDX-License-Identifier: LGPL-2.1-or-later
//! HESSE errors of parameters with limits, against iminuit 2.33.0.

use minuit2::{MnHesse, MnMigrad};

/// The second derivatives are numerical: without limits the errors differ from 1 by up to
/// 4e-5 here. An error that ignores the curved transform is off by more than 10 percent.
const TOLERANCE: f64 = 1e-3;

/// Correlated quadratic. Both errors are 1 without limits.
fn objective(p: &[f64]) -> f64 {
    let (x, y) = (p[0] - 0.2, p[1] - 3.0);
    (x * x - 1.2 * x * y + y * y) / 0.64
}

/// Fit with these limits on x, compare both errors and check the covariance.
fn check(fit: MnMigrad, expected: [f64; 2]) {
    let minimum = fit.tolerance(1e-4).minimize(&objective);
    let minimum = MnHesse::new().calculate(&objective, &minimum);
    assert!(minimum.is_valid());
    let state = minimum.user_state();
    let covariance = state.covariance().expect("HESSE sets a covariance");
    for (i, expected) in expected.into_iter().enumerate() {
        let error = state.parameter(i).error();
        assert!(
            (error / expected - 1.0).abs() < TOLERANCE,
            "parameter {i}: error {error}, iminuit {expected}"
        );
        // The covariance keeps the linear transform, as in ROOT.
        assert!(
            (covariance.get(i, i) - 1.0).abs() < TOLERANCE,
            "parameter {i}"
        );
    }
}

#[test]
fn lower_limit() {
    let fit = MnMigrad::new()
        .add_lower_limited("x", 0.25, 0.1, 0.0)
        .add("y", 2.9, 0.1);
    check(fit, [0.893_849, 1.000_038]);
}

#[test]
fn upper_limit() {
    let fit = MnMigrad::new()
        .add_upper_limited("x", 0.25, 0.1, 0.5)
        .add("y", 2.9, 0.1);
    check(fit, [0.677_675, 1.000_005]);
}

#[test]
fn two_limits() {
    let fit = MnMigrad::new()
        .add_limited("x", 0.25, 0.1, -0.3, 0.9)
        .add("y", 2.9, 0.1);
    check(fit, [0.837_779, 1.000_004]);
}

#[test]
fn limits_on_both_parameters() {
    let fit = MnMigrad::new()
        .add_lower_limited("x", 0.25, 0.1, 0.0)
        .add_upper_limited("y", 2.9, 0.1, 3.1);
    check(fit, [0.894_226, 1.506_890]);
}

#[test]
fn fit_that_ends_at_the_limit() {
    // Three expected background counts, no signal: the slope of the transform is zero.
    let poisson = |p: &[f64]| 2.0 * (p[0] - 3.0 * (p[0] / 4.0).ln_1p());
    let minimum = MnMigrad::new()
        .add_lower_limited("signal", 0.25, 0.1, 0.0)
        .minimize(&poisson);
    let minimum = MnHesse::new().calculate(&poisson, &minimum);
    let error = minimum.user_state().parameter(0).error();
    assert!((error / 1.236_068 - 1.0).abs() < TOLERANCE, "error {error}");
}
