// SPDX-License-Identifier: LGPL-2.1-or-later
//! The line search takes the same steps as `MnLineSearch` of ROOT Minuit2 v6-36-08.
//!
//! `root.cpp` calls ROOT and writes `cases.txt`. Most function values there are made up, so that
//! the search meets equal values, values that are not numbers, and searches that find nothing.

use std::cell::{Cell, RefCell};

use minuit2::fcn::FCN;
use minuit2::linesearch::mn_linesearch;
use minuit2::minimum::parameters::MinimumParameters;
use minuit2::mn_fcn::MnFcn;
use minuit2::parameter::MinuitParameter;
use minuit2::precision::MnMachinePrecision;
use minuit2::user_transformation::MnUserTransformation;
use nalgebra::DVector;

/// Returns the next value of a list, whatever the point is.
struct Values {
    list: Vec<f64>,
    next: Cell<usize>,
    points: RefCell<Vec<f64>>,
}

impl FCN for Values {
    fn value(&self, par: &[f64]) -> f64 {
        let call = self.next.replace(self.next.get() + 1);
        self.points.borrow_mut().push(par[0]);
        // More calls than ROOT made show in the list of points.
        self.list.get(call).copied().unwrap_or(0.0)
    }
}

#[test]
fn every_step_is_that_of_root() {
    let lines = include_str!("cases.txt").lines();
    let lines: Vec<_> = lines.filter(|line| !line.starts_with('#')).collect();
    assert_eq!(lines.len(), 400);
    for line in lines {
        let fields = line.split(';').map(|field| {
            let numbers = field.split_whitespace();
            numbers.map(|n| n.parse().unwrap()).collect::<Vec<f64>>()
        });
        let [start, list, points, best] = fields.collect::<Vec<_>>().try_into().unwrap();
        let [x, step, slope, value] = start.try_into().unwrap();
        let objective = Values {
            list,
            next: Cell::new(0),
            points: RefCell::default(),
        };
        let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", x, 0.1)]);
        let found = mn_linesearch(
            &MnFcn::new(&objective, &trafo),
            &MinimumParameters::new(DVector::from_element(1, x), value),
            &DVector::from_element(1, step),
            slope,
            &MnMachinePrecision::new(),
        );
        // As text, all digits count and two values that are not numbers are equal.
        let text = |numbers: &[f64]| format!("{numbers:?}");
        assert_eq!(text(&objective.points.borrow()), text(&points), "{line}");
        assert_eq!(text(&[found.x, found.y]), text(&best), "{line}");
    }
}
