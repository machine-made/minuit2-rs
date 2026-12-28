// SPDX-License-Identifier: LGPL-2.1-or-later
//! The derivative calculators and Hesse take the same steps as those of ROOT Minuit2 v6-36-08.
//!
//! `root.cpp` calls ROOT and writes `cases.txt`. Most function values there are made up, so that the
//! calculators meet equal values, no curvature, wrong first steps and call limits.

use std::cell::{Cell, RefCell};

use minuit2::fcn::FCN;
use minuit2::gradient::{InitialGradientCalculator, Numerical2PGradientCalculator};
use minuit2::hesse::calculator;
use minuit2::hesse::gradient::HessianGradientCalculator;
use minuit2::minimum::error::MinimumError;
use minuit2::minimum::gradient::FunctionGradient;
use minuit2::minimum::parameters::MinimumParameters;
use minuit2::minimum::state::MinimumState;
use minuit2::mn_fcn::MnFcn;
use minuit2::strategy::MnStrategy;
use minuit2::user_parameters::MnUserParameters;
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
        self.points.borrow_mut().extend(par);
        // More calls than ROOT made show in the list of points.
        self.list.get(call).copied().unwrap_or(0.0)
    }
}

fn numbers(field: &str) -> Vec<f64> {
    let fields = field.split_whitespace();
    fields.map(|n| n.parse().unwrap()).collect()
}

/// ROOT uses `long double` for limits and inverts the matrix in another way, so the last digits can
/// differ. The smallest difference of two values here is about 1e-4 of them, and it is squared. That
/// makes a few roundings of 2e-16 at most 1e-11.
#[track_caller]
fn assert_same(found: &[f64], expected: &[f64], what: &str, line: &str) {
    assert_eq!(found.len(), expected.len(), "{what} of {line}");
    for (f, e) in found.iter().zip(expected) {
        assert!(
            (f - e).abs() <= 1e-11 * e.abs().max(1e-3),
            "{what}: {f} is not {e} in {line}"
        );
    }
}

#[test]
fn every_step_is_that_of_root() {
    let lines = include_str!("cases.txt").lines();
    let lines: Vec<_> = lines.filter(|line| !line.starts_with('#')).collect();
    assert_eq!(lines.len(), 600);
    for line in lines {
        check(line);
    }
}

fn check(line: &str) {
    let fields: Vec<_> = line.split(';').collect();
    let [call, parameters, start, list, points, found, rest @ ..] = &fields[..] else {
        panic!("not a case: {line}");
    };
    let (name, settings) = call.split_once(' ').unwrap();
    let settings: Vec<&str> = settings.split(' ').collect();
    let strategy = MnStrategy::new(settings[0].parse().unwrap());
    let limit = settings[1].parse().unwrap();
    let value = settings[2].parse().unwrap();

    let mut params = MnUserParameters::new();
    let mut x = Vec::new();
    for (i, parameter) in numbers(parameters).chunks(4).enumerate() {
        let &[internal, error, lower, upper] = parameter else {
            panic!("not a parameter: {line}");
        };
        x.push(internal);
        params.add(format!("p{i}"), 0.0, error);
        match (lower.is_finite(), upper.is_finite()) {
            (true, true) => params.set_limits(i, lower, upper),
            (true, false) => params.set_lower_limit(i, lower),
            (false, true) => params.set_upper_limit(i, upper),
            (false, false) => {}
        }
    }
    let n = x.len();
    let trafo = params.trafo();
    let start = numbers(start);
    let part = |i: usize| DVector::from_row_slice(&start[i * n..(i + 1) * n]);
    let start = FunctionGradient::new(part(0), part(1), part(2));
    let at = MinimumParameters::new(DVector::from_vec(x), value);
    let values = Values {
        list: numbers(list),
        next: Cell::new(0),
        points: RefCell::default(),
    };
    let fcn = MnFcn::new(&values, trafo);

    let mut hesse = None;
    let gradient = match name {
        "initial" => InitialGradientCalculator::new(strategy).compute(&fcn, &at, trafo),
        "numerical" => {
            let calculator = Numerical2PGradientCalculator::new(strategy);
            let gradient = calculator.compute(&fcn, &at, trafo, &start);
            // The second method differs only in where the start comes from.
            values.next.set(0);
            let points = values.points.take();
            let again = calculator.compute_with_previous(&fcn, &at, trafo, &start);
            assert_eq!(format!("{again:?}"), format!("{gradient:?}"), "{line}");
            assert_eq!(*values.points.borrow(), points, "{line}");
            gradient
        }
        "hessian" => HessianGradientCalculator::compute(&fcn, &at, trafo, &strategy, &start),
        "hesse" => {
            let before = MinimumState::new(at, MinimumError::from_diagonal(n), start, 0.5, 0);
            let result = calculator::calculate(&fcn, &before, trafo, &strategy, limit);
            let gradient = result.state.gradient().clone();
            hesse = Some(result);
            gradient
        }
        _ => panic!("not a calculator: {line}"),
    };

    assert_same(&values.points.borrow(), &numbers(points), "points", line);
    let parts = [gradient.grad(), gradient.g2(), gradient.gstep()];
    let parts: Vec<f64> = parts.iter().flat_map(|part| part.iter().copied()).collect();
    assert_same(&parts, &numbers(found), "derivatives", line);
    let Some(result) = hesse else { return };

    let (status, rest) = rest[0].trim_start().split_once(' ').unwrap();
    let error = result.state.error();
    let found = if result.hesse_failed {
        "failed"
    } else if error.has_reached_call_limit() {
        "limit"
    } else if result.invert_failed {
        "singular"
    } else if result.made_pos_def {
        "changed"
    } else {
        "accurate"
    };
    let expected = numbers(rest);
    if expected.iter().any(|value| value.is_nan()) {
        // ROOT returns a covariance that is not a number.
        assert_eq!([found, status], ["singular", "changed"], "{line}");
        return;
    }
    if status == "accurate" && gradient.g2().iter().any(|&g2| g2 <= 0.0) {
        // ROOT calls the covariance accurate, although there is no minimum along a parameter.
        assert_eq!(found, "changed", "{line}");
    } else {
        assert_eq!(found, status, "{line}");
    }
    let mut distance_and_covariance = vec![result.state.edm()];
    distance_and_covariance.extend(error.matrix().iter());
    assert_same(&distance_and_covariance, &expected, "covariance", line);
}
