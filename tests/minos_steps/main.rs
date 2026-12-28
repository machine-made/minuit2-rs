// SPDX-License-Identifier: LGPL-2.1-or-later
//! MINOS looks for the crossing with the same steps as `MnFunctionCross` of ROOT Minuit2 v6-36-08.
//!
//! `root.cpp` calls ROOT and writes `cases.txt`. The only parameter is fixed at each step, so one
//! step is one call. The function values are made up, so that the search also meets profiles that
//! fall and profiles that never reach the level. `root.cpp` names the cases that it leaves out.

use std::cell::{Cell, RefCell};

use minuit2::MnMinos;
use minuit2::fcn::FCN;
use minuit2::minimum::FunctionMinimum;
use minuit2::minimum::error::MinimumError;
use minuit2::minimum::gradient::FunctionGradient;
use minuit2::minimum::parameters::MinimumParameters;
use minuit2::minimum::seed::MinimumSeed;
use minuit2::minimum::state::MinimumState;
use minuit2::parameter::MinuitParameter;
use minuit2::user_transformation::MnUserTransformation;
use nalgebra::{DMatrix, DVector};

/// Returns the next value of a list, whatever the point is.
struct Values {
    list: Vec<f64>,
    next: Cell<usize>,
    points: RefCell<Vec<f64>>,
}

impl FCN for Values {
    fn value(&self, par: &[f64]) -> f64 {
        let call = self.next.replace(self.next.get() + 1);
        self.points.borrow_mut().extend(par);
        // More calls than ROOT made show in the list of points.
        self.list.get(call).copied().unwrap_or(0.0)
    }
}

fn numbers(field: &str) -> Vec<f64> {
    let fields = field.split_whitespace();
    fields.map(|n| n.parse().unwrap()).collect()
}

/// The minimum of `x^2`: 0 at 0, with an error of 1.
fn minimum() -> FunctionMinimum {
    let state = MinimumState::new(
        MinimumParameters::new(DVector::zeros(1), 0.0),
        MinimumError::new(DMatrix::from_element(1, 1, 0.5), 0.0),
        FunctionGradient::new(
            DVector::zeros(1),
            DVector::from_element(1, 2.0),
            DVector::from_element(1, 1e-3),
        ),
        0.0,
        1,
    );
    let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 0.0, 1.0)]);
    FunctionMinimum::new(MinimumSeed::new(state, trafo), Vec::new(), 1.0)
}

#[test]
fn every_step_is_that_of_root() {
    let lines = include_str!("cases.txt").lines();
    let lines: Vec<_> = lines.filter(|line| !line.starts_with('#')).collect();
    assert_eq!(lines.len(), 400);
    let minimum = minimum();
    for line in lines {
        check(&minimum, line);
    }
}

fn check(minimum: &FunctionMinimum, line: &str) {
    let fields: Vec<_> = line.split(';').map(numbers).collect();
    let [call, list, points, result] = &fields[..] else {
        panic!("not a case: {line}");
    };
    let values = Values {
        list: list.clone(),
        next: Cell::new(0),
        points: RefCell::default(),
    };
    let direction = if call[0] < 0.0 { -1 } else { 1 };
    let minos = MnMinos::new(&values, minimum);
    let cross = minos.find_cross_value(direction, 0, 1000, 0.1);
    assert_eq!(cross.is_valid(), result[0] > 0.0, "{line}");
    assert_eq!(cross.nfcn(), points.len(), "{line}");
    let mut found = values.points.take();
    let mut expected = points.clone();
    if cross.is_valid() {
        found.push(cross.value());
        expected.push(result[1]);
    }
    assert_eq!(found.len(), expected.len(), "{line}");
    // The values are given, so only the rounding of the steps can differ. The closest points of a
    // search are 1e-4 apart, and a slope through them loses 4 of the 16 digits.
    for (f, e) in found.iter().zip(&expected) {
        assert!(
            (f - e).abs() <= 1e-12 * e.abs().max(1.0),
            "{f} is not {e} in {line}"
        );
    }
}
