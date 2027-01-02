// SPDX-License-Identifier: LGPL-2.1-or-later
//! Regressions for MINOS intervals near physical parameter limits.

use std::cell::Cell;

use minuit2::{MnHesse, MnMigrad, MnMinos};

#[test]
fn minos_reports_a_profile_that_ends_at_either_limit() {
    for direction in [-1.0, 1.0] {
        let outside = Cell::new(false);
        let f = |p: &[f64]| {
            outside.set(outside.get() || direction * p[0] < 0.0);
            (p[0] - direction * 0.2).powi(2) + (p[1] - 3.0 * p[0]).powi(2)
        };
        let migrad = if direction > 0.0 {
            MnMigrad::new().add_lower_limited("x", 0.2, 0.1, 0.0)
        } else {
            MnMigrad::new().add_upper_limited("x", -0.2, 0.1, 0.0)
        };
        let minimum = migrad.add("nuisance", direction * 0.6, 0.1).minimize(&f);
        let minimum = MnHesse::new().calculate(&f, &minimum);
        assert!(minimum.is_valid());
        outside.set(false);
        let error = MnMinos::new(&f, &minimum).minos(0);

        assert!(!outside.get(), "MINOS evaluated outside the limit");
        assert!(error.is_valid());
        if direction > 0.0 {
            assert!(error.at_lower_limit());
            assert!(!error.at_upper_limit());
            // 1e-6 allows roundoff when the lower endpoint lands on the bound.
            assert!((error.lower_error() + 0.2).abs() < 1e-6);
            // 0.01 allows the crossing search's approximate upper endpoint.
            assert!((error.upper_error() - 1.0).abs() < 0.01);
            // 0.01 allows the nuisance refit to settle near zero at the crossing.
            assert!(error.lower().state().parameter(1).value().abs() < 0.01);
        } else {
            assert!(!error.at_lower_limit());
            assert!(error.at_upper_limit());
            // 0.01 allows the crossing search's approximate lower endpoint.
            assert!((error.lower_error() + 1.0).abs() < 0.01);
            // 1e-6 allows roundoff when the upper endpoint lands on the bound.
            assert!((error.upper_error() - 0.2).abs() < 1e-6);
            // 0.01 allows the nuisance refit to settle near zero at the crossing.
            assert!(error.upper().state().parameter(1).value().abs() < 0.01);
        }
    }
}

#[test]
fn minos_handles_a_poisson_minimum_at_zero_signal() {
    let f = |p: &[f64]| 2.0 * (p[0] - 3.0 * (p[0] / 4.0).ln_1p());
    // 1e-6 keeps the fitted minimum precise for the profile interval.
    let minimum = MnMigrad::new()
        .add_lower_limited("signal", 0.25, 0.1, 0.0)
        .tolerance(1e-6)
        .minimize(&f);
    let minimum = MnHesse::new().calculate(&f, &minimum);
    let error = MnMinos::new(&f, &minimum).minos(0);

    assert!(error.is_valid());
    assert!(error.at_lower_limit());
    assert!(!error.at_upper_limit());
    // 1e-10 allows roundoff when the lower endpoint lands at zero.
    assert!((error.min() + error.lower_error()).abs() < 1e-10);
    let endpoint = error.min() + error.upper_error();
    // 1e-4 allows the crossing search's approximate unit level.
    assert!((f(&[endpoint]) - minimum.fval() - 1.0).abs() < 1e-4);
}

#[test]
fn minos_marks_an_exhausted_call_budget_at_a_bound() {
    let f = |p: &[f64]| (p[0] - 0.2).powi(2) + (p[1] - 3.0 * p[0]).powi(2);
    let minimum = MnMigrad::new()
        .add_lower_limited("x", 0.2, 0.1, 0.0)
        .add("nuisance", 0.6, 0.1)
        .minimize(&f);
    let crossing = MnMinos::new(&f, &minimum).with_max_calls(1).lower(0);
    assert!(crossing.at_max_fcn());
    assert!(!crossing.is_valid());
}

#[test]
fn minos_handles_a_saturating_profile() {
    let f = |p: &[f64]| 0.5 * (1.0 - (-(p[0] - 0.2).powi(2)).exp()) + (p[1] - p[0]).powi(2);
    let minimum = MnMigrad::new()
        .add_lower_limited("x", 0.2, 0.1, -1.0)
        .add("nuisance", 0.2, 0.1)
        .minimize(&f);
    let minimum = MnHesse::new().calculate(&f, &minimum);
    let error = MnMinos::new(&f, &minimum).minos(0);

    assert!(error.lower_valid());
    assert!(error.at_lower_limit());
    // 1e-6 allows roundoff when the profile ends at the lower bound.
    assert!((error.lower_error() + 1.2).abs() < 1e-6);
    assert!(!error.upper_valid());
    assert!(!error.at_upper_limit());
}

#[test]
fn minos_keeps_the_unlimited_side_valid_with_small_call_budgets() {
    let calls = Cell::new(0);
    let f = |p: &[f64]| {
        calls.set(calls.get() + 1);
        (p[0] - 0.2).powi(2) + (p[1] - 3.0 * p[0]).powi(2)
    };
    let minimum = MnMigrad::new()
        .add_lower_limited("x", 0.2, 0.1, 0.0)
        .add("nuisance", 0.6, 0.1)
        .minimize(&f);
    let minimum = MnHesse::new().calculate(&f, &minimum);

    for budget in [30, 100] {
        calls.set(0);
        let error = MnMinos::new(&f, &minimum).with_max_calls(budget).minos(0);
        assert!(
            error.upper_valid(),
            "upper side failed with budget {budget}"
        );
        // 0.01 allows the crossing search's approximate upper endpoint.
        assert!((error.upper_error() - 1.0).abs() < 0.01);
        assert_eq!(error.nfcn(), calls.get());
        assert!(
            error.lower_valid(),
            "lower side failed with budget {budget}"
        );
        assert!(error.at_lower_limit());
    }
}

#[test]
fn minos_distinguishes_a_nearby_limit_from_a_crossing() {
    for bound in [0.05, -0.01] {
        let smallest_trial = Cell::new(f64::INFINITY);
        let f = |p: &[f64]| {
            smallest_trial.set(smallest_trial.get().min(p[0]));
            (p[0] - 1.0).powi(2) + (p[1] - p[0]).powi(2)
        };
        let minimum = MnMigrad::new()
            .add_lower_limited("x", 1.0, 0.1, bound)
            .add("nuisance", 1.0, 0.1)
            .minimize(&f);
        let minimum = MnHesse::new().calculate(&f, &minimum);
        smallest_trial.set(f64::INFINITY);
        let error = MnMinos::new(&f, &minimum).minos(0);
        let crossing = MnMinos::new(&f, &minimum).find_cross_value(-1, 0, 0, 0.1);

        assert!(smallest_trial.get() >= bound);
        assert!(error.lower_valid());
        assert_eq!(error.at_lower_limit(), bound > 0.0);
        // 1e-3 allows profile convergence near a crossing or clipped bound.
        assert!((error.min() + error.lower_error() - bound.max(0.0)).abs() < 1e-3);
        assert!(crossing.is_valid());
        assert_eq!(crossing.at_limit(), bound > 0.0);
        if bound > 0.0 {
            assert_eq!(
                crossing.state().parameter(0).value().to_bits(),
                bound.to_bits()
            );
        }
    }
}

#[test]
fn minos_finds_a_crossing_inside_a_limit_when_the_bound_step_overshoots() {
    let f = |p: &[f64]| (p[0] - 0.2).powi(2);
    let minimum = MnMigrad::new()
        .add_lower_limited("x", 0.2, 0.1, -0.9)
        .minimize(&f);
    let minimum = MnHesse::new().calculate(&f, &minimum);
    let lower = minuit2::minos::function_cross::find_crossing(
        &f,
        &minimum,
        0,
        -0.95,
        -1.15,
        0.1,
        100,
        &minuit2::MnStrategy::default(),
    );

    assert!(lower.is_valid());
    assert!(!lower.at_limit());
    // 1e-3 allows the crossing search's approximate endpoint inside the bound.
    assert!((-0.95 - 1.15 * lower.value() + 0.8).abs() < 1e-3);
}

#[test]
fn minos_brackets_a_steep_profile_inside_the_limits() {
    // At the minimum both initial trials on the left overshoot the unit level.
    let f = |p: &[f64]| {
        assert!((-2.0..=0.25).contains(&p[0]));
        (2.0 * (-0.5 * p[0]).exp_m1()).powi(2) + p[1].powi(2)
    };
    let minimum = MnMigrad::new()
        .add_limited("x", 0.0, 1.0, -2.0, 0.25)
        .add("y", 0.0, 1.0)
        .minimize(&f);
    assert!(minimum.is_valid());
    let error = MnMinos::new(&f, &minimum).minos(0);
    assert!(error.is_valid());
    assert!(!error.at_lower_limit());
    assert!(error.at_upper_limit());
    // 0.001 allows numerical crossing convergence around the analytic root.
    assert!((error.min() + error.lower_error() + 2.0 * 1.5_f64.ln()).abs() < 0.001);
    // 1e-10 allows roundoff when the upper endpoint lands on the bound.
    assert!((error.min() + error.upper_error() - 0.25).abs() < 1e-10);
}
