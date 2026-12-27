// SPDX-License-Identifier: LGPL-2.1-or-later
//! Bad requests and bad objectives give errors or invalid fits, not panics.

use std::cell::Cell;

use minuit2::{
    FCN, FCNGradient, FunctionMinimum, MinuitParameter, MnContours, MnHesse, MnMigrad, MnMinos,
    MnScan, MnUserTransformation, ParameterError,
};

fn bowl(p: &[f64]) -> f64 {
    p[0] * p[0] + p[1] * p[1] + (p[2] - 1.0).powi(2)
}

/// A fit of `x` and `y` with a fixed `z`.
fn fit() -> FunctionMinimum {
    MnMigrad::new()
        .add("x", 0.5, 0.1)
        .add("y", 0.5, 0.1)
        .add("z", 1.0, 0.1)
        .fix(2)
        .minimize(&bowl)
}

#[test]
fn minos_names_an_unknown_and_a_fixed_parameter() {
    let minimum = fit();
    let minos = MnMinos::new(&bowl, &minimum);
    assert!(minos.try_minos_error(1).is_ok_and(|e| e.is_valid()));
    assert_eq!(
        minos.try_minos_error(2).err(),
        Some(ParameterError::Fixed { index: 2 })
    );
    assert_eq!(
        minos.try_minos_error(usize::MAX).err(),
        Some(ParameterError::Unknown {
            index: usize::MAX,
            count: 3
        })
    );
}

#[test]
fn a_constant_is_reported_like_a_fixed_parameter() {
    let minimum = MnMigrad::new()
        .add("x", 0.5, 0.1)
        .add("y", 0.5, 0.1)
        .add_const("z", 1.0)
        .minimize(&bowl);
    let error = MnMinos::new(&bowl, &minimum).try_minos_error(2).err();
    assert_eq!(error, Some(ParameterError::Fixed { index: 2 }));
    let text = ParameterError::Fixed { index: 2 }.to_string();
    assert!(
        text.contains("add a constant as a variable in a new fit"),
        "{text}"
    );
}

#[test]
fn contour_checks_both_axes() {
    let minimum = fit();
    let contours = MnContours::new(&bowl, &minimum);
    let error = |x, y| contours.try_contour(x, y, 8).err();
    assert_eq!(error(0, 1), None);
    assert_eq!(error(0, 0), Some(ParameterError::Repeated { index: 0 }));
    assert_eq!(error(0, 2), Some(ParameterError::Fixed { index: 2 }));
    let unknown = ParameterError::Unknown { index: 3, count: 3 };
    assert_eq!(error(3, 0), Some(unknown));
    assert_eq!(error(0, 3), Some(unknown));
}

#[test]
fn scan_accepts_a_fixed_parameter_only_if_it_exists() {
    let minimum = fit();
    let scan = MnScan::new(&bowl, &minimum);
    assert!(scan.try_scan(2, 10, 0.0, 2.0).is_ok());
    assert_eq!(
        scan.try_scan(3, 10, 0.0, 2.0),
        Err(ParameterError::Unknown { index: 3, count: 3 })
    );
}

#[test]
fn messages_say_what_to_do() {
    let text = ParameterError::Unknown { index: 4, count: 2 }.to_string();
    assert!(text.contains("use an index below 2"), "{text}");
    let text = ParameterError::Unknown { index: 0, count: 0 }.to_string();
    assert!(text.contains("add one and fit again"), "{text}");
    let text = ParameterError::Fixed { index: 2 }.to_string();
    assert!(text.contains("release it and fit again"), "{text}");
    let text = ParameterError::Repeated { index: 0 }.to_string();
    assert!(text.contains("two different parameters"), "{text}");
}

/// An objective whose gradient has the given number of entries.
struct ShortGradient(usize);

impl FCN for ShortGradient {
    fn value(&self, p: &[f64]) -> f64 {
        bowl(p)
    }
}

impl FCNGradient for ShortGradient {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        let mut gradient = vec![2.0 * p[0], 2.0 * p[1], 2.0 * (p[2] - 1.0)];
        gradient.truncate(self.0);
        gradient
    }
}

#[test]
fn a_gradient_without_every_free_parameter_gives_an_invalid_fit() {
    let fit = |entries| {
        MnMigrad::new()
            .add("x", 0.5, 0.1)
            .add("y", 0.5, 0.1)
            .add("z", 1.0, 0.1)
            .fix(2)
            .minimize_grad(&ShortGradient(entries))
    };
    for entries in [0, 1] {
        assert!(!fit(entries).is_valid(), "{entries} entries");
    }
    // The fixed parameter needs no derivative.
    for entries in [2, 3] {
        assert!(fit(entries).is_valid(), "{entries} entries");
    }
}

/// `x^2`, or the double well `(x^2 - 1)^2`. The gradient is empty after `complete` calls.
struct GradientStops {
    double_well: bool,
    hessian: bool,
    complete: usize,
    gradients: Cell<usize>,
    values: Cell<usize>,
}

impl GradientStops {
    fn after(complete: usize, double_well: bool, hessian: bool) -> Self {
        Self {
            double_well,
            hessian,
            complete,
            gradients: Cell::new(0),
            values: Cell::new(0),
        }
    }

    fn curvature(&self, x: f64) -> Vec<f64> {
        vec![if self.double_well {
            12.0 * x * x - 4.0
        } else {
            2.0
        }]
    }
}

impl FCN for GradientStops {
    fn value(&self, p: &[f64]) -> f64 {
        self.values.set(self.values.get() + 1);
        if self.double_well {
            (p[0] * p[0] - 1.0).powi(2)
        } else {
            p[0] * p[0]
        }
    }

    fn has_g2(&self) -> bool {
        true
    }

    fn g2(&self, p: &[f64]) -> Vec<f64> {
        self.curvature(p[0])
    }

    fn has_hessian(&self) -> bool {
        self.hessian
    }

    fn hessian(&self, p: &[f64]) -> Vec<f64> {
        self.curvature(p[0])
    }
}

impl FCNGradient for GradientStops {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        let call = self.gradients.get();
        self.gradients.set(call + 1);
        if call >= self.complete {
            Vec::new()
        } else if self.double_well {
            vec![4.0 * p[0] * (p[0] * p[0] - 1.0)]
        } else {
            vec![2.0 * p[0]]
        }
    }
}

#[test]
fn a_gradient_that_becomes_incomplete_gives_an_invalid_fit() {
    for hessian in [false, true] {
        for strategy in 0..3 {
            // The first call is for the seed, the second for the first iteration.
            // The double well starts at a negative curvature and leaves it in the seed.
            for (double_well, start) in [(false, 0.5), (true, 0.1)] {
                let case = format!("well {double_well}, Hessian {hessian}, strategy {strategy}");
                let fcn = GradientStops::after(1, double_well, hessian);
                let minimum = MnMigrad::new()
                    .with_strategy(strategy)
                    .add("x", start, 0.1)
                    .minimize_grad(&fcn);
                assert!(!minimum.is_valid(), "{case}");
                assert_eq!(minimum.nfcn(), fcn.values.get(), "{case}");
                // A covariance does not make the fit valid.
                assert!(
                    !MnHesse::new().calculate(&fcn, &minimum).is_valid(),
                    "{case}"
                );

                let complete = GradientStops::after(usize::MAX, double_well, hessian);
                let minimum = MnMigrad::new()
                    .with_strategy(strategy)
                    .add("x", start, 0.1)
                    .minimize_grad(&complete);
                assert!(minimum.is_valid(), "{case}");
            }
        }
    }
}

#[test]
fn a_rejected_first_gradient_counts_the_objective_call() {
    let fcn = GradientStops::after(0, false, true);
    let minimum = MnMigrad::new().add("x", 0.5, 0.1).minimize_grad(&fcn);
    assert!(!minimum.is_valid());
    assert_eq!((fcn.values.get(), minimum.nfcn()), (1, 1));
}

#[test]
fn a_parameter_fixed_after_construction_keeps_its_value() {
    // Zero tolerance: without limits the values are copied.
    let mut trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 1.0, 0.1)]);
    assert_eq!(trafo.transform(&[2.0]), [2.0]);
    trafo.parameter_mut(0).fix();
    assert_eq!(trafo.transform(&[2.0]), [1.0]);
}

#[test]
fn a_parameter_released_after_construction_takes_its_new_value() {
    // Zero tolerance: without limits the values are copied.
    let mut fixed = MinuitParameter::new(0, "x", 1.0, 0.1);
    fixed.fix();
    let mut trafo = MnUserTransformation::new(vec![fixed, MinuitParameter::new(1, "y", 3.0, 0.1)]);
    assert_eq!(trafo.transform(&[4.0]), [1.0, 4.0]);

    trafo.parameter_mut(0).release();
    assert_eq!(trafo.transform(&[2.0, 4.0]), [2.0, 4.0]);
    assert_eq!(trafo.variable_parameters(), 2);
    assert_eq!(
        (trafo.int_of_ext(0), trafo.int_of_ext(1)),
        (Some(0), Some(1))
    );
    assert_eq!((trafo.ext_of_int(0), trafo.ext_of_int(1)), (0, 1));
    assert_eq!(trafo.initial_internal_values(), [1.0, 3.0]);

    trafo.parameter_mut(0).fix();
    assert_eq!(trafo.transform(&[4.0]), [1.0, 4.0]);
    assert_eq!((trafo.int_of_ext(0), trafo.ext_of_int(0)), (None, 1));
    trafo.add(MinuitParameter::new(2, "z", 5.0, 0.1));
    assert_eq!(trafo.transform(&[4.0, 6.0]), [1.0, 4.0, 6.0]);
}
