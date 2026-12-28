// SPDX-License-Identifier: LGPL-2.1-or-later
//! Regression: a free parameter started EXACTLY on a bound must still escape
//! toward an interior minimum (matches ROOT/iminuit). Before the negative-g2
//! seed escape, the symmetric bound transform gave a zero internal gradient,
//! so migrad reported convergence (EDM=0) without moving off the bound.

use minuit2::MnMigrad;

fn quad(p: &[f64]) -> f64 {
    (p[0] - 1.0).powi(2) // interior minimum at a = 1.0
}

#[test]
fn lower_limited_started_at_lower_bound_escapes() {
    let r = MnMigrad::new()
        .add_lower_limited("a", 0.0, 0.1, 0.0) // start == lower bound
        .minimize(&quad);
    // 1e-2 separates an interior fit from a fit stuck on the bound.
    assert!(
        (r.params()[0] - 1.0).abs() < 1e-2,
        "started at lower bound, should reach 1.0, got {}",
        r.params()[0]
    );
}

#[test]
fn upper_limited_started_at_upper_bound_escapes() {
    let r = MnMigrad::new()
        .add_upper_limited("a", 5.0, 0.1, 5.0) // start == upper bound
        .minimize(&quad);
    // 1e-2 separates an interior fit from a fit stuck on the bound.
    assert!(
        (r.params()[0] - 1.0).abs() < 1e-2,
        "started at upper bound, should reach 1.0, got {}",
        r.params()[0]
    );
}

#[test]
fn doubly_limited_started_at_lower_bound_escapes() {
    let r = MnMigrad::new()
        .add_limited("a", 0.0, 0.1, 0.0, 5.0) // start == lower bound of [0,5]
        .minimize(&quad);
    // 1e-2 separates an interior fit from a fit stuck on the bound.
    assert!(
        (r.params()[0] - 1.0).abs() < 1e-2,
        "started at lower bound of [0,5], should reach 1.0, got {}",
        r.params()[0]
    );
}

#[test]
fn doubly_limited_started_at_upper_bound_escapes() {
    let r = MnMigrad::new()
        .add_limited("a", 5.0, 0.1, -5.0, 5.0) // start == upper bound of [-5,5]
        .minimize(&quad);
    // 1e-2 separates the measured 1.1e-5 deviation from a fit stuck at 5.0.
    assert!(
        (r.params()[0] - 1.0).abs() < 1e-2,
        "started at upper bound of [-5,5], should reach 1.0, got {}",
        r.params()[0]
    );
}

#[test]
fn doubly_limited_near_bound_samples_the_user_start() {
    use std::cell::Cell;

    for start in [0.5, 999.5] {
        let first = Cell::new(None);
        let objective = |p: &[f64]| {
            if first.get().is_none() {
                first.set(Some(p[0]));
            }
            (p[0] - start).powi(2)
        };
        let result = MnMigrad::new()
            .add_limited("x", start, 0.015, 0.0, 1000.0)
            .minimize(&objective);
        let sample = first.get().expect("Migrad evaluates the objective");
        // 1e-10 allows roundoff in the bound transform of the first sample.
        assert!(
            (sample - start).abs() < 1e-10,
            "first objective sample {sample} should equal start {start} up to roundoff"
        );
        assert!(result.is_valid());
    }
}

#[test]
fn one_sided_picounit_starts_reach_the_interior_minimum() {
    use std::cell::Cell;

    const UNIT: f64 = 1e-12;
    for sign in [1.0, -1.0] {
        let start = sign * 0.75 * UNIT;
        let first = Cell::new(None);
        let objective = |x: &[f64]| {
            if first.get().is_none() {
                first.set(Some(x[0]));
            }
            (sign * x[0] / UNIT - 3.2).powi(2)
        };
        // 1e-4 keeps Migrad's stopping threshold small for the picounit fit.
        let migrad = MnMigrad::new().with_strategy(1).tolerance(1e-4);
        let migrad = if sign > 0.0 {
            migrad.add_lower_limited("x", start, 0.5 * UNIT, 0.0)
        } else {
            migrad.add_upper_limited("x", start, 0.5 * UNIT, 0.0)
        };
        let result = migrad.minimize(&objective);
        let first = first.get().expect("Migrad evaluates the objective");
        // 1e-6 allows roundoff after scaling the first sample by UNIT.
        assert!(
            (first / UNIT - sign * 0.75).abs() < 1e-6,
            "first point {first}"
        );
        assert!(result.is_valid(), "{result}");
        // 1e-6 accepts the small residual left by Migrad at the interior minimum.
        assert!(objective(&result.params()) < 1e-6, "{result}");
    }
}

#[test]
fn one_sided_transforms_roundtrip_small_distances_to_nonzero_limits() {
    use minuit2::MnMachinePrecision;
    use minuit2::transform::{ParameterTransform, SqrtLowTransform, SqrtUpTransform};

    let cases: [(&dyn ParameterTransform, f64, f64, f64); 2] = [
        (&SqrtLowTransform, 1.0, f64::INFINITY, 1000.0),
        (&SqrtUpTransform, -1.0, -1000.0, f64::NEG_INFINITY),
    ];
    let precision = MnMachinePrecision::new();
    let switch_distance = 1.0 / 33_554_432.0;
    for (transform, sign, upper, lower) in cases {
        let mut previous = 0.0;
        for distance in [1e-12, switch_distance - 1e-12, switch_distance + 1e-12] {
            let x = sign * (1000.0 + distance);
            let internal = transform.ext2int(x, upper, lower, &precision);
            assert!(internal > previous);
            assert_eq!(transform.int2ext(internal, upper, lower), x);
            previous = internal;
        }
    }
}

#[test]
fn one_sided_forward_transforms_do_not_backtrack_at_the_switch() {
    use minuit2::transform::{ParameterTransform, SqrtLowTransform, SqrtUpTransform};

    let edge = 1.0_f64 / 4096.0;
    for side in [-1.0, 1.0] {
        let before = side * edge;
        let after = side * edge.next_up();
        let low = |internal| SqrtLowTransform.int2ext(internal, f64::INFINITY, -1e-12);
        let up = |internal| SqrtUpTransform.int2ext(internal, 1e-12, f64::NEG_INFINITY);
        assert!(low(after) >= low(before));
        assert!(up(after) <= up(before));
    }
}

#[test]
fn one_sided_transforms_roundtrip_picounit_distances_within_two_ulps() {
    use minuit2::MnMachinePrecision;
    use minuit2::transform::{ParameterTransform, SqrtLowTransform, SqrtUpTransform};

    let precision = MnMachinePrecision::new();
    let distance = 1e-12_f64;
    let ulp = distance.next_up() - distance;
    for bound in [0.0, distance] {
        let cases: [(&dyn ParameterTransform, f64, f64, f64); 2] = [
            (&SqrtLowTransform, 1.0, f64::INFINITY, bound),
            (&SqrtUpTransform, -1.0, -bound, f64::NEG_INFINITY),
        ];
        for (transform, sign, upper, lower) in cases {
            let point = sign * (bound + distance);
            let internal = transform.ext2int(point, upper, lower, &precision);
            let restored = transform.int2ext(internal, upper, lower);
            let restored_distance = sign * restored - bound;
            // Two ULPs allow roundoff in the forward and inverse transforms.
            assert!(
                (restored_distance - distance).abs() <= 2.0 * ulp,
                "bound {bound}: round-trip distance {restored_distance:.17e}, expected {distance:.17e}"
            );
        }
    }
}
