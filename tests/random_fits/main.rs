// SPDX-License-Identifier: LGPL-2.1-or-later
//! Random fits against ROOT 6.36.08: values, errors, MINOS errors, contours and call counts.
//!
//! `cases.json` holds the fits and ROOT's results. `scripts/refresh_random_fits.py` writes the
//! results. A result that differs from ROOT's on purpose is in `ours`, and `why` gives the reason.
//!
//! The 200 fits come from 200,000 random ones. The choice covers the rules of the minimizers, the
//! line search, MINOS and the contours: breaking a rule changes the result of at least one fit,
//! and of four if the random fits had as many. All 200 are stable: noise of 4e-16 in the objective
//! changes no call count, and no number by more than a tenth of its tolerance.

mod run;

use serde_json::{Map, Value};

/// Each tolerance is at least ten times the change that noise of 4e-16 in the objective causes, in
/// ROOT and here. Another compiler or processor can add noise of that size.
mod tolerance {
    /// Objective, in units of the error definition.
    pub(super) const FVAL: f64 = 1e-8;
    /// EDM, in units of the error definition.
    pub(super) const EDM: f64 = 1e-7;
    /// Parameter values, MINOS errors and contour points, in units of the parameter's error.
    pub(super) const VALUE: f64 = 1e-6;
    /// Relative. Second derivatives come from small differences of the objective, so errors
    /// have fewer digits than values.
    pub(super) const ERROR: f64 = 1e-4;
    /// Relative change of the covariance in the last iteration.
    pub(super) const CHANGE: f64 = 1e-5;
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .or_else(|| value.as_str()?.parse().ok())
        .unwrap_or_else(|| panic!("not a number: {value}"))
}

/// Distance in units of `scale`. Two results that are not finite must be the same.
fn is_close(got: &Value, expected: &Value, scale: f64, tolerance: f64) -> bool {
    let (got, expected) = (number(got), number(expected));
    if got.is_finite() && expected.is_finite() {
        (got - expected).abs() <= tolerance * scale
    } else {
        got.to_bits() == expected.to_bits() || (got.is_nan() && expected.is_nan())
    }
}

/// Differences of one case, each as the name of the result with both values.
struct Check {
    /// Error definition of the fit.
    up: f64,
    /// Errors of the fit: the unit for values, MINOS errors and contour points.
    units: Vec<f64>,
    differences: Vec<String>,
}

impl Check {
    fn that(&mut self, holds: bool, name: &str, got: &Value, expected: &Value) {
        if !holds {
            self.differences
                .push(format!("{name}: {got}, expected {expected}"));
        }
    }

    fn same(&mut self, name: &str, got: &Value, expected: &Value) {
        self.that(got == expected, name, got, expected);
    }

    fn near(&mut self, name: &str, got: &Value, expected: &Value, scale: f64, tolerance: f64) {
        let holds = is_close(got, expected, scale, tolerance);
        self.that(holds, name, got, expected);
    }

    /// Compare two lists, with a scale for each place. Lists of different lengths differ.
    fn all_near(
        &mut self,
        name: &str,
        got: &Value,
        expected: &Value,
        scales: &[f64],
        tolerance: f64,
    ) {
        let (a, b) = (got.as_array().unwrap(), expected.as_array().unwrap());
        let close = |((a, b), &scale)| is_close(a, b, scale, tolerance);
        let holds = a.len() == b.len() && a.iter().zip(b).zip(scales).all(close);
        self.that(holds, name, got, expected);
    }

    fn fit(&mut self, part: &str, got: &Value, expected: &Value) {
        for key in ["valid", "call_limit", "above_edm", "forced", "calls"] {
            self.same(&format!("{part} {key}"), &got[key], &expected[key]);
        }
        let name = |key| format!("{part} {key}");
        for (key, tolerance) in [("fval", tolerance::FVAL), ("edm", tolerance::EDM)] {
            self.near(&name(key), &got[key], &expected[key], self.up, tolerance);
        }
        if got["change"].is_null() || expected["change"].is_null() {
            self.same(&name("change"), &got["change"], &expected["change"]);
        } else {
            // A change below 0.001 counts as none.
            let scale = number(&expected["change"]).abs().max(1e-3);
            let (got, expected) = (&got["change"], &expected["change"]);
            self.near(&name("change"), got, expected, scale, tolerance::CHANGE);
        }
        let units = units(expected);
        for (key, tolerance) in [("values", tolerance::VALUE), ("errors", tolerance::ERROR)] {
            self.all_near(&name(key), &got[key], &expected[key], &units, tolerance);
        }
    }

    fn minos(&mut self, parameter: usize, got: &Value, expected: &Value) {
        let name = |key| format!("MINOS {key} of parameter {parameter}");
        for key in ["valid", "at_limit", "calls"] {
            self.same(&name(key), &got[key], &expected[key]);
        }
        let units = [self.units[parameter]; 2];
        let (got, expected) = (&got["errors"], &expected["errors"]);
        self.all_near(&name("errors"), got, expected, &units, tolerance::VALUE);
    }

    fn contour(&mut self, pair: [usize; 2], got: &Value, expected: &Value) {
        self.same("contour calls", &got["calls"], &expected["calls"]);
        let units = pair.map(|parameter| self.units[parameter]);
        let (got, expected) = (&got["points"], &expected["points"]);
        let (a, b) = (got.as_array().unwrap(), expected.as_array().unwrap());
        self.that(a.len() == b.len(), "contour points", got, expected);
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            let name = format!("contour point {i}");
            self.all_near(&name, a, b, &units, tolerance::VALUE);
        }
    }
}

/// Errors of a fit as units of length. An error of zero has no size, so 1 takes its place.
fn units(fit: &Value) -> Vec<f64> {
    let errors = fit["errors"].as_array().unwrap().iter().map(number);
    errors
        .map(|error| {
            if error.is_finite() && error != 0.0 {
                error.abs()
            } else {
                1.0
            }
        })
        .collect()
}

/// ROOT's results, with ours in place of the parts that differ on purpose.
fn expected(case: &Value) -> Map<String, Value> {
    let mut parts = case["root"].as_object().unwrap().clone();
    for (part, result) in case["ours"].as_object().into_iter().flatten() {
        assert!(case["why"][part].is_string(), "{part} has no reason");
        parts.insert(part.clone(), result.clone());
    }
    parts
}

fn differences(case: &Value, got: &Value) -> Vec<String> {
    let expected = expected(case);
    let mut check = Check {
        up: number(&case["up"]),
        units: units(&expected["fit"]),
        differences: Vec::new(),
    };
    let keys = |parts: &Map<String, Value>| parts.keys().cloned().collect::<Value>();
    let names = keys(got.as_object().unwrap());
    check.same("results", &names, &keys(&expected));
    for (part, expected) in &expected {
        let got = &got[part];
        match part.as_str() {
            _ if got.is_null() => {}
            "minos" => {
                let sides = got.as_array().unwrap().iter();
                for ((parameter, got), expected) in run::list(&case["minos"])
                    .into_iter()
                    .zip(sides)
                    .zip(expected.as_array().unwrap())
                {
                    check.minos(parameter, got, expected);
                }
            }
            "contour" => {
                let pair = run::list(&case["contour"]);
                check.contour([pair[0], pair[1]], got, expected);
            }
            _ => check.fit(part, got, expected),
        }
    }
    check.differences
}

#[test]
fn random_fits_match_root() {
    let cases: Value = serde_json::from_str(include_str!("cases.json")).unwrap();
    let cases = cases["cases"].as_array().unwrap();
    let results: Vec<Value> = cases.iter().map(run::run).collect();
    // For scripts/refresh_random_fits.py.
    if let Ok(path) = std::env::var("RANDOM_FITS_RESULTS") {
        std::fs::write(path, Value::from(results.clone()).to_string()).unwrap();
    }

    let mut report = Vec::new();
    for (case, got) in cases.iter().zip(&results) {
        let differences = differences(case, got);
        if !differences.is_empty() {
            report.push(format!(
                "fit {}:\n  {}",
                case["id"],
                differences.join("\n  ")
            ));
        }
    }
    assert!(
        report.is_empty(),
        "{} of {} fits differ\n{}",
        report.len(),
        cases.len(),
        report.join("\n")
    );
}
