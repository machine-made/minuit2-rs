// SPDX-License-Identifier: LGPL-2.1-or-later
//! Settings and small readers of the public types: each keeps what it is given.

use minuit2::fcn::FCN;
use minuit2::scan::MnParameterScan;
use minuit2::{
    MinuitParameter, MnContours, MnMigrad, MnMinimize, MnMinos, MnScan, MnSimplex, MnUserParameters,
};

fn bowl(p: &[f64]) -> f64 {
    (p[0] - 1.0).powi(2) + (p[1] - 2.0).powi(2)
}

/// Each new parameter keeps those from before.
#[test]
fn minimize_keeps_earlier_parameters() {
    let start = || MnMinimize::new().add("x", 0.0, 0.1);
    for minimize in [
        start().add_lower_limited("y", 0.0, 0.1, -5.0),
        start().add_upper_limited("y", 0.0, 0.1, 5.0),
        start().add_const("y", 0.0),
    ] {
        let minimum = minimize.minimize(&bowl);
        let state = minimum.user_state();
        assert_eq!(state.len(), 2);
        assert_eq!(state.parameter(0).name(), "x");
        assert_eq!(state.parameter(1).name(), "y");
        // The default tolerance stops within an EDM of 1e-4, which is a distance of 0.01.
        assert!((minimum.params()[0] - 1.0).abs() < 0.01);
    }
}

#[test]
fn simplex_keeps_earlier_parameters() {
    let start = || MnSimplex::new().add("x", 0.0, 0.1);
    let minimum = start().add_const("y", 0.5).minimize(&bowl);
    assert_eq!(minimum.user_state().len(), 2);
    assert_eq!(minimum.user_state().parameter(1).value(), 0.5);
    let one = |p: &[f64]| (p[0] - 1.0).powi(2);
    let minimum = start().with_strategy(2).minimize(&one);
    assert_eq!(minimum.user_state().len(), 1);
}

/// A function without derivatives offers none.
#[test]
fn a_plain_function_has_no_derivatives() {
    let f = |p: &[f64]| p[0];
    let f: &dyn FCN = &f;
    assert!(!f.has_gradient() && !f.has_g2() && !f.has_hessian());
    let none: [f64; 0] = [];
    assert_eq!(f.g2(&[1.0]), none);
    assert_eq!(f.hessian(&[1.0]), none);
    let with_previous = f.gradient_with_prev_result(&[1.0], None, None, None);
    assert_eq!(with_previous, none);
}

#[test]
fn a_parameter_knows_its_number() {
    assert_eq!(MinuitParameter::new(3, "x", 0.0, 0.1).number(), 3);
}

/// Without a range, a scan covers two errors on both sides.
#[test]
fn a_scan_without_a_range_covers_two_errors() {
    let mut params = MnUserParameters::new();
    params.add("x", 5.0, 0.5);
    let f = |p: &[f64]| (p[0] - 4.5).powi(2);
    let mut scan = MnParameterScan::new(&f, params, 0.25);
    assert_eq!(scan.fval(), 0.25);
    // Zero tolerance: halves are exact.
    let points = scan.scan(0, 4, 0.0, 0.0);
    let expected = [4.0, 4.5, 5.0, 5.5, 6.0].map(|x| (x, f(&[x])));
    assert_eq!(points, expected);
    assert_eq!(scan.fval(), 0.0);
    assert_eq!(scan.params().value("x"), Some(4.5));
}

#[test]
fn debug_texts_name_the_type_and_its_fields() {
    let minimum = MnMigrad::new()
        .add("x", 0.0, 0.1)
        .add("y", 0.0, 0.1)
        .minimize(&bowl);
    let mut params = MnUserParameters::new();
    params.add("x", 5.0, 0.5);
    for (text, name, field) in [
        (
            format!("{:?}", MnContours::new(&bowl, &minimum)),
            "MnContours",
            "strategy",
        ),
        (
            format!("{:?}", MnMinos::new(&bowl, &minimum)),
            "MnMinos",
            "minimum",
        ),
        (
            format!("{:?}", MnScan::new(&bowl, &minimum)),
            "MnScan",
            "minimum",
        ),
        (
            format!("{:?}", MnParameterScan::new(&bowl, params, 0.25)),
            "MnParameterScan",
            "fval: 0.25",
        ),
    ] {
        assert!(text.starts_with(name) && text.contains(field), "{text}");
    }
}
