// SPDX-License-Identifier: LGPL-2.1-or-later
//! Simplex takes the same steps as that of ROOT Minuit2 v6-36-08.
//!
//! `root.cpp` calls ROOT and writes `cases.txt`. The function values there are made up or rounded,
//! so that the search meets equal values, functions without a minimum, and call limits.

use std::cell::{Cell, RefCell};

use minuit2::MnSimplex;
use minuit2::fcn::FCN;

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

/// The values are given, so only the rounding of the steps can differ. In a search of 60 calls it
/// stays far below 1e-11.
#[track_caller]
fn assert_same(found: &[f64], expected: &[f64], what: &str, line: &str) {
    assert_eq!(found.len(), expected.len(), "{what} of {line}");
    for (f, e) in found.iter().zip(expected) {
        assert!(
            (f - e).abs() <= 1e-11 * e.abs().max(1.0),
            "{what}: {f} is not {e} in {line}"
        );
    }
}

#[test]
fn every_step_is_that_of_root() {
    let lines = include_str!("cases.txt").lines();
    let lines: Vec<_> = lines.filter(|line| !line.starts_with('#')).collect();
    assert_eq!(lines.len(), 300);
    for line in lines {
        check(line);
    }
}

fn check(line: &str) {
    let fields: Vec<_> = line.split(';').collect();
    let [call, start, list, points, best] = fields[..] else {
        panic!("not a case: {line}");
    };
    let (limit, tolerance) = call.split_once(' ').unwrap();
    let fit = MnSimplex::new()
        .max_fcn(limit.parse().unwrap())
        .tolerance(tolerance.parse().unwrap());
    let start = numbers(start);
    let fit = start
        .chunks(2)
        .enumerate()
        .fold(fit, |fit, (i, p)| fit.add(format!("p{i}"), p[0], p[1]));
    let values = Values {
        list: numbers(list),
        next: Cell::new(0),
        points: RefCell::default(),
    };
    let found = fit.minimize(&values);
    assert_same(&values.points.borrow(), &numbers(points), "points", line);
    let mut result = vec![
        f64::from(u8::from(found.is_valid())),
        f64::from(u32::try_from(found.nfcn()).unwrap()),
        found.fval(),
    ];
    result.extend(found.params());
    assert_same(&result, &numbers(best), "result", line);
}
