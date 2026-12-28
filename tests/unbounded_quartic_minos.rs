// SPDX-License-Identifier: LGPL-2.1-or-later
//! Regression for an unbounded MINOS search that starts beyond the target level.

use std::cell::{Cell, RefCell};

use minuit2::{MnHesse, MnMigrad, MnMinos};

#[test]
fn minos_recovers_crossings_inside_the_initial_steps() {
    let calls = Cell::new(0);
    let f = |p: &[f64]| {
        calls.set(calls.get() + 1);
        let delta = p[0] - 0.4;
        delta.powi(2) + 100.0 * delta.powi(4)
    };
    // 1e-6 keeps the fitted minimum precise relative to the narrow crossing.
    let minimum = MnMigrad::new()
        .add("x", 0.4, 0.1)
        .tolerance(1e-6)
        .minimize(&f);
    let minimum = MnHesse::new().calculate(&f, &minimum);
    assert!(minimum.is_valid());
    let half_width = ((401.0_f64.sqrt() - 1.0) / 200.0).sqrt();
    assert!(0.5 * minimum.user_state().parameter(0).error() > half_width);

    calls.set(0);
    let error = MnMinos::new(&f, &minimum).minos(0);

    assert!(error.lower_valid(), "lower crossing failed: {error:?}");
    assert!(error.upper_valid(), "upper crossing failed: {error:?}");
    // 1e-4 allows the crossing search's approximate level convergence.
    assert!((error.lower_error() + half_width).abs() < 1e-4);
    // 1e-4 allows the crossing search's approximate level convergence.
    assert!((error.upper_error() - half_width).abs() < 1e-4);
    assert_eq!(error.nfcn(), calls.get());
}

#[test]
fn minos_reports_call_limit_while_bracketing_a_steep_unbounded_profile() {
    let trials = RefCell::new(Vec::new());
    let f = |p: &[f64]| {
        trials.borrow_mut().push(p[0]);
        p[0].powi(2) + 100.0 * p[0].powi(4)
    };
    let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    let minimum = MnHesse::new().calculate(&f, &minimum);
    assert!(minimum.is_valid());
    trials.borrow_mut().clear();

    let crossing = MnMinos::new(&f, &minimum).with_max_calls(3).lower(0);

    assert!(crossing.at_max_fcn());
    assert!(!crossing.is_valid());
    assert_eq!(crossing.nfcn(), 3);
    assert_eq!(crossing.nfcn(), trials.borrow().len());
    let sampled = trials.borrow();
    // Two initial overshoots lead to one back-off refit before the budget runs out.
    let height = |x: f64| x.powi(2) + 100.0 * x.powi(4);
    assert!(height(sampled[0]) > minimum.fval() + minimum.up());
    assert!(height(sampled[1]) > minimum.fval() + minimum.up());
    assert!(sampled[0] < sampled[1] && sampled[1] < sampled[2]);
}

#[test]
fn minos_does_not_report_a_false_crossing_after_clipping_the_initial_step() {
    let mut false_crossings = Vec::new();
    for direction in [-1.0, 1.0] {
        for with_nuisance in [false, true] {
            let profile = |x: f64| x.powi(2) + 100.0 * x.powi(4);
            let f = |p: &[f64]| {
                let x = p[0];
                if with_nuisance {
                    profile(x) + (p[1] - 3.0 * x).powi(2)
                } else {
                    profile(x)
                }
            };
            // 1e-6 keeps the starting minimum precise for the clipped step.
            let migrad = MnMigrad::new().tolerance(1e-6);
            let migrad = if direction < 0.0 {
                migrad.add_lower_limited("x", 0.0, 0.1, -0.85)
            } else {
                migrad.add_upper_limited("x", 0.0, 0.1, 0.85)
            };
            let migrad = if with_nuisance {
                migrad.add("nuisance", 0.0, 0.1)
            } else {
                migrad
            };
            let minimum = migrad.minimize(&f);
            let minimum = MnHesse::new().calculate(&f, &minimum);
            assert!(minimum.is_valid());
            assert!(minimum.user_state().parameter(0).error() > 0.85);

            let error = MnMinos::new(&f, &minimum).with_max_calls(300).minos(0);
            let (valid, displacement) = if direction < 0.0 {
                (error.lower_valid(), error.lower_error())
            } else {
                (error.upper_valid(), error.upper_error())
            };
            if valid {
                let increment = profile(error.min() + displacement) - minimum.fval();
                // 0.01 matches the crossing search's allowed level error.
                if !increment.is_finite() || (increment - 1.0).abs() >= 0.01 {
                    false_crossings.push((direction, with_nuisance, displacement, increment));
                }
            }
        }
    }
    assert!(
        false_crossings.is_empty(),
        "false crossings (direction, nuisance, error, increment): {false_crossings:?}",
    );
}
