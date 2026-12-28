// SPDX-License-Identifier: LGPL-2.1-or-later
//! Tests combined Migrad and Simplex minimization.
use std::cell::Cell;

use minuit2::{MnMigrad, MnMinimize};

#[test]
fn minimize_converges_on_quadratic() {
    let quadratic = |p: &[f64]| p[0] * p[0] + 2.0 * p[1] * p[1];

    let result = MnMinimize::new()
        .add("x", 4.0, 1.0)
        .add("y", -3.0, 1.0)
        .tolerance(0.1)
        .minimize(&quadratic);

    assert!(result.is_valid(), "MnMinimize should converge");
    let params = result.params();
    assert!(
        params[0].abs() < 1e-3,
        "x should be near 0, got {}",
        params[0]
    );
    assert!(
        params[1].abs() < 1e-3,
        "y should be near 0, got {}",
        params[1]
    );

    let migrad = MnMigrad::new()
        .add("x", 4.0, 1.0)
        .add("y", -3.0, 1.0)
        .tolerance(0.1)
        .minimize(&quadratic);
    assert!(migrad.is_valid());

    // Hybrid should be in the same quality regime as pure Migrad on smooth bowls.
    assert!(
        result.fval() < migrad.fval() + 1e-8,
        "MnMinimize fval={} should be comparable to MnMigrad fval={}",
        result.fval(),
        migrad.fval()
    );
}

#[test]
fn minimize_respects_fixed_and_limited_parameters() {
    let constrained = |p: &[f64]| (p[0] - 3.0).powi(2) + (p[1] + 2.0).powi(2);

    let result = MnMinimize::new()
        .add_limited("x", 0.5, 0.5, 0.0, 2.0)
        .add("y", -3.0, 0.5)
        .fix(1) // keep y fixed
        .max_fcn(600)
        .tolerance(0.5)
        .minimize(&constrained);

    assert!(result.is_valid());
    let params = result.params();

    // x optimum is 3 but constrained to [0, 2], so it should end at upper bound.
    assert!(
        (params[0] - 2.0).abs() < 1e-3,
        "x should be at upper bound, got {}",
        params[0]
    );
    // y is fixed to the initial value.
    assert!(
        (params[1] + 3.0).abs() < 1e-12,
        "y should stay fixed at -3, got {}",
        params[1]
    );
}

/// All steps share the call limit. A first Migrad that did not converge never replaces the result
/// of the fallback. Both are as in ROOT 6.36.08, which gives the values here.
#[test]
fn minimize_returns_simplex_if_no_step_converges() {
    let calls = Cell::new(0);
    let rosenbrock = |p: &[f64]| {
        calls.set(calls.get() + 1);
        (1.0 - p[0]).powi(2) + 100.0 * (p[1] - p[0] * p[0]).powi(2)
    };
    let migrad = MnMigrad::new()
        .add("x", -1.2, 0.1)
        .add("y", 1.0, 0.1)
        .max_fcn(40)
        .minimize(&rosenbrock);

    calls.set(0);
    let combined = MnMinimize::new()
        .add("x", -1.2, 0.1)
        .add("y", 1.0, 0.1)
        .max_fcn(40)
        .minimize(&rosenbrock);
    assert!(combined.reached_call_limit() && migrad.reached_call_limit());
    // ROOT's values, written with six decimals.
    assert!((combined.params()[0] + 1.196).abs() < 1e-6);
    assert!((combined.params()[1] - 1.009_805).abs() < 1e-6);
    assert!(migrad.fval() < combined.fval() - 1.0);
    // Migrad uses the limit up, and Simplex then stops after one round.
    assert_eq!((combined.nfcn(), calls.get()), (60, 60));
}

/// If the seed uses all calls, nothing else runs, as in ROOT.
#[test]
fn minimize_stops_if_the_seed_uses_all_calls() {
    let rosenbrock = |p: &[f64]| (1.0 - p[0]).powi(2) + 100.0 * (p[1] - p[0] * p[0]).powi(2);
    let combined = MnMinimize::new()
        .add("x", -1.2, 0.1)
        .add("y", 1.0, 0.1)
        .max_fcn(5)
        .minimize(&rosenbrock);
    assert!(combined.reached_call_limit());
    assert_eq!((combined.nfcn(), combined.params()), (9, vec![-1.2, 1.0]));
}

/// The second Migrad fails here, so the result is that of Simplex. The count includes both.
/// ROOT leaves out the calls of the second Migrad.
#[test]
fn minimize_reports_the_calls_of_every_step() {
    let calls = Cell::new(0);
    let cone = |p: &[f64]| {
        calls.set(calls.get() + 1);
        p[0].abs() + p[1].abs()
    };
    let combined = MnMinimize::new()
        .with_strategy(0)
        .add("x", -1.2, 0.1)
        .add("y", 1.0, 0.1)
        .max_fcn(100)
        .minimize(&cone);
    assert!(combined.is_valid());
    assert!(calls.get() > 100);
    assert_eq!(combined.nfcn(), calls.get());
    assert_eq!(combined.user_state().nfcn(), calls.get());
}

/// Each kind of parameter keeps its limits. The function falls towards 9 in each of them.
#[test]
fn each_kind_of_parameter_is_kept() {
    let minimum = MnMinimize::new()
        .add_lower_limited("low", 11.0, 1.0, 10.0)
        .add_upper_limited("up", 7.0, 1.0, 8.0)
        .add_const("constant", 5.0)
        .add("free", 8.0, 1.0)
        .minimize(&|p: &[f64]| p.iter().map(|x| (x - 9.0).powi(2)).sum::<f64>());
    let state = minimum.user_state();
    assert_eq!(state.len(), 4);
    let [low, up, constant, free] = [0, 1, 2, 3].map(|i| state.parameter(i));
    assert!(low.has_lower_limit() && !low.has_upper_limit());
    assert!(up.has_upper_limit() && !up.has_lower_limit());
    assert!(constant.is_const());
    assert!(!free.has_lower_limit() && !free.has_upper_limit());
    let names = [low, up, constant, free].map(|p| (p.name(), p.number()));
    assert_eq!(names, [("low", 0), ("up", 1), ("constant", 2), ("free", 3)]);
    assert_eq!(
        (low.lower_limit(), up.upper_limit(), constant.value()),
        (10.0, 8.0, 5.0)
    );
    // The error at the minimum is 1, so a tenth of a percent of it is well above the tolerance.
    assert!((free.value() - 9.0).abs() < 1e-3, "{}", free.value());
    // The function falls by 2 per unit beyond the limits, so these two end at them.
    assert!((10.0..10.001).contains(&low.value()), "{}", low.value());
    assert!((7.999..=8.0).contains(&up.value()), "{}", up.value());
}
