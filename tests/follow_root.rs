// SPDX-License-Identifier: LGPL-2.1-or-later
//! Fits where earlier releases ended in another place than ROOT, or gave another status.
//!
//! Every expected value comes from ROOT Minuit2 6.36.08 on Linux x86-64.

use minuit2::{MnContours, MnMigrad, MnMinos, MnScanMinimizer, MnSimplex};

fn quadratic(p: &[f64]) -> f64 {
    let (a, b, c) = (p[0] - 1.0, p[1] + 2.0, p[2] - 0.5);
    3.0 * a * a + 2.0 * b * b + c * c + a * b + 0.5 * b * c
}

fn rosenbrock(p: &[f64]) -> f64 {
    let (a, b) = (p[1] - p[0] * p[0], 1.0 - p[0]);
    100.0 * a * a + b * b
}

fn powell(p: &[f64]) -> f64 {
    (p[0] + 10.0 * p[1]).powi(2)
        + 5.0 * (p[2] - p[3]).powi(2)
        + (p[1] - 2.0 * p[2]).powi(4)
        + 10.0 * (p[0] - p[3]).powi(4)
}

fn beale(p: &[f64]) -> f64 {
    let (x, y) = (p[0], p[1]);
    (1.5 - x + x * y).powi(2) + (2.25 - x + x * y * y).powi(2) + (2.625 - x + x * y * y * y).powi(2)
}

/// Twelve data points on a hyperbolic decay with an offset.
fn decay(p: &[f64]) -> f64 {
    (0..12_i32)
        .map(|i| {
            let t = 0.5 * f64::from(i);
            let data = 2.0 / (1.0 + 0.7 * t) + 0.3 + 0.05 * f64::from((i * 7) % 5 - 2);
            let residual = (data - (p[0] / (1.0 + p[1] * t) + p[2])) / 0.05;
            residual * residual
        })
        .sum()
}

/// Not smooth at its minimum, so every step of the line search shows in the result.
fn kinked(p: &[f64]) -> f64 {
    let (a, b) = (p[0] - 1.0, p[1] - 1.0);
    a.abs() + b * b + 0.5 * (a + b).abs()
}

#[track_caller]
fn assert_close(actual: f64, expected: f64, relative: f64) {
    assert!(
        (actual - expected).abs() <= relative * expected.abs(),
        "{actual:e} is not {expected:e}"
    );
}

#[test]
fn a_zero_tolerance_stops_at_the_accuracy_of_the_machine() {
    for (strategy, calls) in [(0, 205), (1, 221), (2, 219)] {
        let fit = MnMigrad::new()
            .add("x", -1.2, 0.1)
            .add("y", 1.0, 0.1)
            .with_strategy(strategy)
            .tolerance(0.0)
            .minimize(&rosenbrock);
        assert!(fit.is_valid(), "strategy {strategy}");
        assert_eq!(fit.nfcn(), calls, "strategy {strategy}");
    }

    let fit = MnSimplex::new()
        .add("x", -1.2, 0.1)
        .add("y", 1.0, 0.1)
        .tolerance(0.0)
        .minimize(&rosenbrock);
    assert!(fit.is_valid());
    assert_eq!(fit.nfcn(), 150);
    assert_close(fit.fval(), 2.991_831_587_282_467e-9, 1e-9);
}

#[test]
fn a_fit_at_the_call_limit_keeps_its_errors_and_says_why_it_stopped() {
    let fit = MnMigrad::new()
        .add("x", -1.2, 0.1)
        .add("y", 1.0, 0.1)
        .with_strategy(1)
        .max_fcn(40)
        .minimize(&rosenbrock);
    assert!(!fit.is_valid());
    assert!(fit.reached_call_limit());
    assert!(!fit.is_above_max_edm());
    assert_eq!(fit.nfcn(), 54);
    let errors = fit.user_state().errors();
    assert_close(errors[0], 0.340_211_250_694_275_1, 1e-6);
    assert_close(errors[1], 0.485_354_046_685_973_65, 1e-6);
}

#[test]
fn a_simplex_fit_that_ends_on_its_last_call_is_valid() {
    let fit = MnSimplex::new()
        .add_limited("x", 3.0, 0.1, 2.0, 5.0)
        .add("y", 2.0, 0.1)
        .max_fcn(40)
        .minimize(&HalfUp);
    assert_eq!(fit.nfcn(), 40);
    assert!(fit.is_valid());
    assert!(!fit.reached_call_limit());
    assert_close(fit.fval(), 1.440_232_940_644_323_5, 1e-12);
}

/// `kinked` with an error definition of 0.5.
struct HalfUp;

impl minuit2::FCN for HalfUp {
    fn value(&self, p: &[f64]) -> f64 {
        kinked(p)
    }

    fn error_def(&self) -> f64 {
        0.5
    }
}

#[test]
fn the_line_search_takes_the_steps_of_root() {
    let fit = MnMigrad::new()
        .add_upper_limited("x", 3.0, 0.1, 5.0)
        .add("y", 2.0, 0.1)
        .with_strategy(0)
        .minimize(&HalfUp);
    assert!(fit.is_valid());
    assert_eq!(fit.nfcn(), 160);
    assert_close(fit.fval(), 5.083_947_014_043_729e-6, 1e-4);
}

#[test]
fn a_start_close_to_one_limit_takes_small_first_steps() {
    let fit = MnMigrad::new()
        .add_upper_limited("x", 3.6, 1.0, 3.7)
        .add("y", -2.7, 0.1)
        .minimize(&beale);
    assert!(fit.is_valid());
    assert_eq!(fit.nfcn(), 134);
    assert_close(fit.fval(), 2.662_672_720_479_744_3e-7, 1e-2);
}

#[test]
fn minos_refits_start_from_the_last_covariance() {
    let fit = MnMigrad::new()
        .add("height", 1.0, 0.1)
        .add("rate", 1.0, 0.1)
        .add("offset", 0.0, 0.1)
        .with_strategy(0)
        .minimize(&decay);
    assert!(fit.is_valid());
    let error = MnMinos::new(&decay, &fit).with_strategy(0).minos_error(0);
    assert!(error.is_valid());
    assert_eq!(error.nfcn(), 70);
    assert_close(error.lower_error(), -0.084_045_382_154_611_09, 1e-6);
    assert_close(error.upper_error(), 0.090_619_166_746_677_67, 1e-6);
}

#[test]
fn contour_ends_of_a_flat_valley_are_found() {
    let fit = MnMigrad::new()
        .add("a", 3.0, 0.1)
        .add("b", -1.0, 0.1)
        .add("c", 0.0, 0.1)
        .add("d", 1.0, 0.1)
        .tolerance(1e-6)
        .minimize(&powell);
    assert!(fit.is_valid());
    let contour = MnContours::new(&powell, &fit).contour(0, 1, 10);
    assert_eq!(contour.points.len(), 10);
    // The point with the lowest `a`.
    let left = contour.points.iter().fold(
        (0.0, 0.0),
        |left: (f64, f64), &p| if p.0 < left.0 { p } else { left },
    );
    assert_close(left.0, -1.020_745_375_853_047_4, 1e-3);
    assert_close(left.1, 0.094_766_343_765_768_56, 1e-3);
}

#[test]
fn a_scan_reports_the_steps_as_errors() {
    let scan = MnScanMinimizer::new()
        .add("x", 0.0, 0.1)
        .add("y", 0.0, 0.1)
        .add("z", 0.0, 0.1)
        .minimize(&quadratic);
    assert!(scan.is_valid());
    assert_eq!(scan.nfcn(), 124);
    assert_close(scan.fval(), 6.7575, 1e-12);
    assert!(!scan.user_state().has_covariance());
    for error in scan.user_state().errors() {
        assert_close(error, 0.1, 1e-12);
    }
}

#[test]
fn a_fit_without_free_parameters_is_one_call() {
    let fit = MnMigrad::new()
        .add("x", 0.5, 0.1)
        .fix(0)
        .minimize(&|p: &[f64]| p[0] * p[0]);
    assert!(fit.is_valid());
    assert_eq!(fit.nfcn(), 1);
    assert_close(fit.fval(), 0.25, 0.0);
}

#[test]
fn an_edm_that_is_not_a_number_is_never_valid() {
    let fit = MnMigrad::new()
        .add("x", 0.0, 0.1)
        .minimize(&|p: &[f64]| if p[0] == 0.0 { 1.0 } else { f64::NAN });
    assert!(!fit.is_valid());
}
