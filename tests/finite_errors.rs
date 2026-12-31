// SPDX-License-Identifier: LGPL-2.1-or-later
//! A result with an error that is not a finite number is never valid.
use std::cell::Cell;

use minuit2::{FCN, FunctionMinimum, MnContours, MnHesse, MnMigrad, MnMinimize, MnMinos};

fn has_finite_errors(minimum: &FunctionMinimum) -> bool {
    let errors = minimum.user_state().errors();
    errors.iter().all(|error| error.is_finite())
}

/// The function has no lower bound. Migrad runs away, and HESSE then starts from a bad point.
///
/// In 0.7.1 HESSE returned a valid result here, and both errors were NaN.
#[test]
fn hesse_after_a_runaway_fit_is_not_valid_without_errors() {
    let saddle = |p: &[f64]| -0.5e14 * p[0] * p[0] + p[1] * p[1];
    for strategy in 0..=2 {
        let fit = MnMigrad::new()
            .with_strategy(strategy)
            .max_fcn(200)
            .add("x", 0.0, 1e-9)
            .add("y", 0.0, 1e-9)
            .minimize(&saddle);
        assert!(!fit.is_valid(), "strategy {strategy}");
        let result = MnHesse::new().calculate(&saddle, &fit);
        assert!(!result.is_valid() || has_finite_errors(&result));
    }
}

/// The second derivative of `x` is -1e16, so the shift of the diagonal rounds to zero.
///
/// The Hessian then has entries that are not numbers. HESSE reports a failed inversion, and the
/// errors are the steps of the user.
#[test]
fn hesse_reports_a_failed_inversion_instead_of_errors_that_are_not_numbers() {
    let saddle = |p: &[f64]| -0.5e16 * p[0] * p[0] + p[1] * p[1];
    let fit = MnMigrad::new()
        .max_fcn(200)
        .add("x", 0.0, 1e-9)
        .add("y", 0.0, 1e-9)
        .minimize(&saddle);
    let result = MnHesse::new().calculate(&saddle, &fit);
    assert!(result.state().error().invert_failed());
    assert!(!result.is_valid());
    // Exact: the errors are the steps from above.
    assert_eq!(result.user_state().errors(), [1e-9, 1e-9]);
    let state = MnHesse::new().calculate_errors(&saddle, &fit);
    assert_eq!(state.errors(), [1e-9, 1e-9]);
}

/// The second derivative of `x` is so small that its inverse overflows. HESSE then estimates the
/// covariance from the diagonal: 1 / H for `y`, and 1 for `x`.
#[test]
fn hesse_estimates_the_diagonal_after_an_overflow() {
    let bowl = |p: &[f64]| p[0] * p[0] + p[1] * p[1];
    let trough = |p: &[f64]| 1e-310 * p[0] * p[0] + p[1] * p[1];
    let fit = MnMigrad::new()
        .add("x", 0.0, 0.1)
        .add("y", 0.0, 0.1)
        .minimize(&bowl);
    let result = MnHesse::new().calculate(&trough, &fit);
    let error = result.state().error();
    assert!(error.invert_failed() && !result.is_valid());
    assert!((error.matrix()[(0, 0)] - 1.0).abs() < 1e-12);
    // The second derivative of `y` is 2, from finite steps.
    assert!((error.matrix()[(1, 1)] - 0.5).abs() < 1e-6);
}

/// A peak with 15 measurements. At strategy 0 the covariance update of Migrad ends with a negative
/// variance of `width`, far from the best fit. ROOT 6.36.08 reports a valid fit with an error of NaN.
#[test]
fn migrad_with_a_negative_variance_is_not_valid() {
    let peak = |p: &[f64]| -> f64 {
        (0..15_i32)
            .map(|i| {
                let x = 0.3 * f64::from(i) - 2.0;
                let t = (x - 0.5) / 1.2;
                let y = 2.0 * (-0.5 * t * t).exp() + 0.02 * f64::from((i * 5) % 7 - 3);
                let u = (x - p[1]) / p[2];
                ((y - p[0] * (-0.5 * u * u).exp()) / 0.1).powi(2)
            })
            .sum()
    };
    let fit = MnMigrad::new()
        .with_strategy(0)
        .tolerance(1.0)
        .max_fcn(30)
        .add("height", -3.355_465_074_869_498_7, 0.01)
        .add("mean", -4.087_193_214_014_437, 0.01)
        .add("width", 0.330_888_569_073_747_3, 0.1)
        .fix(0)
        .minimize(&peak);
    // Exact: ROOT takes 18 calls too, so this is the same path.
    assert_eq!(fit.nfcn(), 18);
    assert!(fit.user_state().errors()[2].is_nan());
    assert!(!fit.is_valid() && !fit.user_state().is_valid());

    // MINOS and contours need a valid fit.
    assert!(!MnMinos::new(&peak, &fit).minos(1).is_valid());
    let contour = MnContours::new(&peak, &fit).contour(1, 2, 8);
    assert_eq!(contour.points, []);
}

/// The matrix is finite, but twice this error definition is not.
#[test]
fn an_overflow_from_the_error_definition_is_not_valid() {
    let parabola = |p: &[f64]| p[0] * p[0];
    let mut fit = MnMigrad::new().add("x", 1.0, 0.1).minimize(&parabola);
    assert!(fit.is_valid());
    fit.set_error_def(1e308);
    assert!(!fit.is_valid());
    assert!(!MnHesse::new().calculate_errors(&parabola, &fit).is_valid());
}

/// `slope * (|x| + y^2)`. It counts its calls.
struct Ridge {
    slope: f64,
    error_def: f64,
    calls: Cell<usize>,
}

impl Ridge {
    fn new(slope: f64, error_def: f64) -> Self {
        let calls = Cell::new(0);
        Self {
            slope,
            error_def,
            calls,
        }
    }
}

impl FCN for Ridge {
    fn error_def(&self) -> f64 {
        self.error_def
    }

    fn value(&self, p: &[f64]) -> f64 {
        self.calls.set(self.calls.get() + 1);
        self.slope * (p[0].abs() + p[1] * p[1])
    }
}

/// Migrad reaches the minimum at zero, but the error of `x` is not a number.
///
/// Simplex and the second Migrad then end higher without a valid result, end higher with a valid
/// one, or end at the minimum without a valid result. ROOT returns the first minimum in each case
/// and calls it valid.
#[test]
fn minimize_keeps_a_converged_minimum_if_the_fallback_is_not_better() {
    for (slope, x, x_step, y_step, max_fcn) in [
        (1.0, 0.3125, 1.5, 0.5, 60),
        (1.0, 2.0625, 1.5, 0.75, 420),
        (10.0, 0.5, 0.5, 0.5, 60),
    ] {
        let ridge = Ridge::new(slope, 1.0);
        let migrad = MnMigrad::new()
            .with_strategy(0)
            .max_fcn(max_fcn)
            .add("x", x, x_step)
            .add("y", 0.0, y_step)
            .minimize(&ridge);
        assert!(migrad.user_state().errors()[0].is_nan());
        // The three fits end 6.3e-7, 4.2e-7 and 2.8e-16 above zero.
        assert!(migrad.fval() < 1e-6);

        ridge.calls.set(0);
        let combined = MnMinimize::new()
            .with_strategy(0)
            .max_fcn(max_fcn)
            .add("x", x, x_step)
            .add("y", 0.0, y_step)
            .minimize(&ridge);
        assert!(!combined.is_valid());
        // Exact: this is the result of the first Migrad. The count includes the fallback.
        assert_eq!(combined.params(), migrad.params());
        assert!(combined.nfcn() > migrad.nfcn());
        assert_eq!(combined.nfcn(), ridge.calls.get());
    }
}

/// Migrad follows an exact path to the minimum at zero, but the error of `x` is not a number.
/// The fallback of `MnMinimize` then gives a valid result.
#[test]
fn minimize_finds_a_valid_minimum_of_a_cone() {
    for (slope, x, x_step, y_step) in [
        (0.5, 1.3, 0.5, 0.75),
        (1.0, 0.5, 1.0, 1.0),
        (0.1, 3.0, 2.0, 0.5),
    ] {
        let cone = |p: &[f64]| slope * (p[0].abs() + p[1].abs());
        let migrad = MnMigrad::new()
            .with_strategy(0)
            .add("x", x, x_step)
            .add("y", 0.0, y_step)
            .minimize(&cone);
        assert!(migrad.user_state().errors()[0].is_nan());
        // The path is exact here, up to the last digits.
        assert!(migrad.fval() < 1e-15);

        let combined = MnMinimize::new()
            .with_strategy(0)
            .add("x", x, x_step)
            .add("y", 0.0, y_step)
            .minimize(&cone);
        assert!(combined.is_valid() && has_finite_errors(&combined));
        assert!(combined.fval() < 1e-15);
        assert!(combined.nfcn() > migrad.nfcn());
    }
}

/// A valid fallback wins if it is at most one percent of the error definition higher, here 1.
///
/// The first Migrad ends near zero with an error of NaN. The second one ends 0.0025 higher.
#[test]
fn minimize_prefers_a_valid_fallback_that_is_as_low() {
    let ridge = Ridge::new(1.0, 100.0);
    let migrad = MnMigrad::new()
        .with_strategy(0)
        .add("x", 0.21875, 1.5)
        .add("y", 0.0, 0.5)
        .minimize(&ridge);
    assert!(migrad.user_state().errors()[0].is_nan());

    let combined = MnMinimize::new()
        .with_strategy(0)
        .add("x", 0.21875, 1.5)
        .add("y", 0.0, 0.5)
        .minimize(&ridge);
    assert!(combined.is_valid() && has_finite_errors(&combined));
    let higher = combined.fval() - migrad.fval();
    assert!(higher > 5e-4 && higher < 1.0, "{higher}");
}

/// HESSE replaces an error that is not a number. The fit and its user state are then valid.
#[test]
fn hesse_repairs_a_fit_with_an_error_that_is_not_a_number() {
    let slope = 0.5;
    let cone = |p: &[f64]| slope * (p[0].abs() + p[1].abs());
    let fit = MnMigrad::new()
        .with_strategy(0)
        .add("x", 1.3, 0.5)
        .add("y", 0.0, 0.75)
        .minimize(&cone);
    assert!(fit.user_state().errors()[0].is_nan());
    assert!(!fit.is_valid() && !fit.user_state().is_valid());

    // The same minimum with a second derivative of 2, so each error is 1.
    let bowl = |p: &[f64]| p[0] * p[0] + p[1] * p[1];
    let result = MnHesse::new().calculate(&bowl, &fit);
    assert!(result.is_valid() && result.user_state().is_valid());
    let state = MnHesse::new().calculate_errors(&bowl, &fit);
    assert!(state.is_valid());
    for error in state.errors() {
        // Finite steps give the second derivative to about 1e-7.
        assert!((error - 1.0).abs() < 1e-6, "{error}");
    }
}

/// The error of a parameter that takes no part in the fit does not count.
#[test]
fn a_fixed_or_constant_parameter_needs_no_error() {
    let sum = |p: &[f64]| (p[0] - p[1]).powi(2) + p[2] * p[2];
    let fit = MnMigrad::new()
        .add("x", 1.0, 0.1)
        .add("fixed", 2.0, f64::NAN)
        .add_const("constant", 0.0)
        .fix(1)
        .minimize(&sum);
    assert!(fit.user_state().errors()[1].is_nan());
    assert!(fit.is_valid());
}
