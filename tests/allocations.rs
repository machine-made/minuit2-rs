// SPDX-License-Identifier: LGPL-2.1-or-later
//! Measure heap traffic on the calling thread, outside the timing benchmarks.
#![forbid(unsafe_code)]

use std::hint::black_box;

use allocation_counter::measure;
use minuit2::mn_fcn::MnFcn;
use minuit2::{MinuitParameter, MnHesse, MnMigrad, MnUserTransformation};

fn check_calls(trafo: &MnUserTransformation) {
    let sum = |p: &[f64]| p.iter().sum::<f64>();
    let fcn = MnFcn::new(&sum, trafo);
    let input = vec![0.25; trafo.variable_parameters()];
    let expected = sum(&trafo.transform(&input));
    let allocations = measure(|| {
        for _ in 0..100 {
            assert_eq!(fcn.call(black_box(&input)).to_bits(), expected.to_bits());
        }
    });
    assert_eq!(fcn.num_of_calls(), 100);
    assert_eq!(allocations.count_total, 0);
}

#[test]
fn repeated_evaluations_do_not_allocate_after_setup() {
    check_calls(&MnUserTransformation::new(vec![
        MinuitParameter::new(0, "x", 0.0, 0.1),
        MinuitParameter::new(1, "y", 0.0, 0.1),
    ]));
    let mut mixed = MnUserTransformation::new(vec![
        MinuitParameter::with_limits(0, "x", 0.0, 0.1, -2.0, 2.0),
        MinuitParameter::constant(1, "y", 3.0),
        MinuitParameter::with_lower_limit(2, "z", 1.0, 0.1, 0.0),
        MinuitParameter::with_upper_limit(3, "w", 1.0, 0.1, 5.0),
    ]);
    check_calls(&mixed);
    // A change through parameter_mut can invalidate the cached index.
    mixed.parameter_mut(0).fix();
    check_calls(&mixed);
    let many = (0..100)
        .map(|i| MinuitParameter::with_upper_limit(i, format!("p{i}"), 1.0, 0.1, 5.0))
        .collect();
    check_calls(&MnUserTransformation::new(many));
}

#[test]
fn rosenbrock_migrad_allocation_budget() {
    let rosenbrock = |p: &[f64]| (1.0 - p[0]).powi(2) + 100.0 * (p[1] - p[0] * p[0]).powi(2);
    let allocations = measure(|| {
        let minimum = MnMigrad::new()
            .add("x", 0.0, 0.1)
            .add("y", 0.0, 0.1)
            .minimize(&rosenbrock);
        assert!(minimum.is_valid());
    });
    // Keep at least half of the 667 allocations in the original benchmark
    // out of the full fit, including construction and the final Hesse pass.
    assert!(allocations.count_total <= 333, "{allocations:?}");
}

#[test]
fn migrad_then_hesse_allocation_budget() {
    let sum = |p: &[f64]| p.iter().map(|x| x * x).sum::<f64>();
    let allocations = measure(|| {
        let minimum = MnMigrad::new()
            .add("x", 1.0, 0.1)
            .add("y", 2.0, 0.1)
            .minimize(&sum);
        let result = MnHesse::new().calculate(&sum, &minimum);
        assert!(result.is_valid());
    });
    // 266 before reuse, 162 when the user covariance was still built
    // twice, 137 with a single construction. Allow 13 extra allocations.
    assert!(allocations.count_total <= 150, "{allocations:?}");
}

#[test]
fn adding_parameters_grows_the_index_with_the_vectors() {
    let mut params: Vec<_> = (0..1024)
        .map(|i| MinuitParameter::new(i, format!("p{i}"), 1.0, 0.1))
        .collect();
    let mut trafo = MnUserTransformation::new(Vec::new());
    // Names belong to the caller. Count the parameter vector and the two
    // index vectors while adding a mix of free and fixed parameters.
    let allocations = measure(|| {
        for param in params.drain(..) {
            let ext = trafo.add(param);
            if ext.is_multiple_of(2) {
                trafo.fix(ext);
            }
        }
    });
    assert_eq!(trafo.variable_parameters(), 512);
    // Three doubling vectors grow at most 11 times each to reach 1024.
    // Allow another doubling series for allocator and toolchain variation.
    assert!(allocations.count_total <= 44, "{allocations:?}");
}
