// SPDX-License-Identifier: LGPL-2.1-or-later
//! Random fits against ROOT 6.36.08: values, errors, MINOS errors, contours and call counts.
//!
//! `cases.json` holds the fits and ROOT's results. `scripts/refresh_random_fits.py` writes the
//! results. A result that differs from ROOT's on purpose is in `ours`, and `why` gives the reason.
//!
//! The 200 fits come from 200,000 random ones. The choice covers the rules of the minimizers, the
//! line search, MINOS and the contours: breaking a rule changes the result of at least one fit,
//! and of four if the random fits had as many. Noise of 4e-16 in the objective
//! changes a call count, or a number by more than a tenth of its tolerance, in 3 of 1,000 runs.
//!
//! Fits 200 and 201 are chosen by hand. They have three parameters and a Hessian from the user.

mod profile;
mod run;

use serde_json::{Map, Value};

/// Each tolerance is about ten times the change that noise of 4e-16 in the objective causes, in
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

/// Different noise that each fit gets.
const NOISE_SEEDS: u64 = 10;
/// Part of each tolerance that noise can use up.
const NOISE_SHARE: f64 = 0.1;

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
    /// Part of each tolerance that a difference can take.
    share: f64,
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
        let holds = is_close(got, expected, scale, self.share * tolerance);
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
        let close = |((a, b), &scale)| is_close(a, b, scale, self.share * tolerance);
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

/// ROOT's results, with ours in place of the parts or fields that differ on purpose. The name of a
/// field follows the name of its part, as in `fit.forced`.
fn expected(case: &Value) -> Map<String, Value> {
    let mut parts = case["root"].as_object().unwrap().clone();
    for (part, result) in case["ours"].as_object().into_iter().flatten() {
        assert!(case["why"][part].is_string(), "{part} has no reason");
        match part.split_once('.') {
            Some((part, field)) => parts[part][field] = result.clone(),
            None => parts[part] = result.clone(),
        }
    }
    parts
}

fn differences(
    case: &Value,
    got: &Value,
    expected: &Map<String, Value>,
    share: f64,
) -> Vec<String> {
    let mut check = Check {
        up: number(&case["up"]),
        units: units(&expected["fit"]),
        share,
        differences: Vec::new(),
    };
    let keys = |parts: &Map<String, Value>| parts.keys().cloned().collect::<Value>();
    let names = keys(got.as_object().unwrap());
    check.same("results", &names, &keys(expected));
    for (part, expected) in expected {
        let got = &got[part];
        match part.as_str() {
            _ if got.is_null() || expected.is_null() => check.same(part, got, expected),
            "minos" => {
                let parameters = run::list(&case["minos"]);
                let (got, expected) = (got.as_array().unwrap(), expected.as_array().unwrap());
                let counts = [got.len(), expected.len()];
                assert_eq!(counts, [parameters.len(); 2], "fit {}", case["id"]);
                for ((parameter, got), expected) in parameters.into_iter().zip(got).zip(expected) {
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

fn cases() -> Vec<Value> {
    let mut cases: Value = serde_json::from_str(include_str!("cases.json")).unwrap();
    serde_json::from_value(cases["cases"].take()).unwrap()
}

/// One line for each difference, below the name of the run. Runs without a difference are left out.
fn report(differences: impl IntoIterator<Item = (String, Vec<String>)>) -> Vec<String> {
    differences
        .into_iter()
        .filter(|(_, differences)| !differences.is_empty())
        .map(|(name, differences)| format!("{name}:\n  {}", differences.join("\n  ")))
        .collect()
}

#[test]
fn random_fits_match_root() {
    let cases = cases();
    let results: Vec<Value> = cases.iter().map(|case| run::run(case, None)).collect();
    // For scripts/refresh_random_fits.py.
    if let Ok(path) = std::env::var("RANDOM_FITS_RESULTS") {
        std::fs::write(path, Value::from(results.clone()).to_string()).unwrap();
    }
    let report = report(cases.iter().zip(&results).map(|(case, got)| {
        let name = format!("fit {}", case["id"]);
        (name, differences(case, got, &expected(case), 1.0))
    }));
    assert!(
        report.is_empty(),
        "{} of {} fits differ\n{}",
        report.len(),
        cases.len(),
        report.join("\n")
    );
}

/// The results that differ from ROOT's come from this package, so this checks them without it.
///
/// Each MINOS error must end where the lowest value with that parameter held is on the level, and
/// each contour point must be on the level too. Each MINOS error that ROOT finds must be there, and
/// each contour: at least its four ends, and at most one point fewer than asked for.
#[test]
fn results_that_differ_from_root_are_on_the_level() {
    /// MINOS stops within this distance from the level, in units of the error definition.
    const MINOS: f64 = 0.01;
    /// `MnContours` accepts a point within this distance.
    const CONTOUR: f64 = 0.02;
    /// A fit stops at a much smaller EDM than this.
    const FIT: f64 = 1e-6;

    let (mut checked, mut wrong, mut lost) = ([0; 3], Vec::new(), Vec::new());
    for case in cases() {
        let results = expected(&case);
        let fit = &results["fit"];
        let mut check = |kind: usize, name: String, held: &[(usize, f64)], limit: f64| {
            for &(parameter, value) in held {
                if !profile::is_allowed(&case, parameter, value) {
                    wrong.push(format!("fit {} {name}: outside the limits", case["id"]));
                }
            }
            let level = if held.is_empty() { 0.0 } else { 1.0 };
            if let Some(lowest) = profile::lowest(&case, held) {
                checked[kind] += 1;
                let above = (lowest - number(&fit["fval"])) / number(&case["up"]);
                // A value that is not a number is wrong too, and compares as false.
                if !above.is_finite() || (above - level).abs() > limit {
                    wrong.push(format!("fit {} {name}: {above}", case["id"]));
                }
            }
        };
        if !case["ours"]["fit"].is_null() && fit["valid"] == true {
            check(2, "fit".to_owned(), &[], FIT);
        }
        if !case["ours"]["minos"].is_null() {
            let errors = results["minos"].as_array().unwrap();
            let parameters = run::list(&case["minos"]);
            for (place, (parameter, result)) in parameters.into_iter().zip(errors).enumerate() {
                for side in 0..2 {
                    let is_valid = result["valid"][side] == true;
                    if !is_valid && case["root"]["minos"][place]["valid"][side] == true {
                        lost.push(format!("fit {} MINOS {parameter} {side}", case["id"]));
                    }
                    if is_valid && result["at_limit"][side] == false {
                        let best = number(&fit["values"][parameter]);
                        let end = best + number(&result["errors"][side]);
                        let name = format!("MINOS {parameter} {side}");
                        check(0, name, &[(parameter, end)], MINOS);
                    }
                }
            }
        }
        if !case["ours"]["contour"].is_null() {
            let pair = run::list(&case["contour"]);
            let points = results["contour"]["points"].as_array().unwrap();
            // ROOT can give two ends that are the same point, and we give it once.
            let in_root = case["root"]["contour"]["points"].as_array();
            let least = (run::list(&case["contour"])[2] - 1).max(4);
            if points.len() < least.min(in_root.map_or(0, Vec::len)) {
                lost.push(format!("fit {} contour", case["id"]));
            }
            for point in points {
                let held = [0, 1].map(|i| (pair[i], number(&point[i])));
                check(1, format!("contour {point}"), &held, CONTOUR);
            }
        }
    }
    assert!(lost.is_empty(), "{}", lost.join("\n"));
    // The formulas cover most of these results. This fails if a change loses them.
    assert!(
        checked[0] >= 34 && checked[1] >= 200 && checked[2] >= 1,
        "{checked:?}"
    );
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Point order, start and repeated points of each contour, checked without this package.
///
/// A valley is mapped to the plane where its contour is a circle. A few points on a thin curved
/// contour give a polygon that crosses itself, and there they do not.
#[test]
fn contour_points_are_in_order_and_there_once() {
    /// The refits of the ends are this accurate, in widths of the contour.
    const SAME: f64 = 1e-3;
    /// A limit cuts the contour of fit 129 into two parts, so one line cannot follow it. The valley
    /// of fit 192 rises 24 times the error of `y`: the search between the left and the lowest end
    /// finds a point on the other side of the valley, in ROOT too.
    const OUT_OF_ORDER: [u64; 2] = [129, 192];

    let (mut checked, mut wrong) = (0, Vec::new());
    for case in cases() {
        let results = expected(&case);
        let points: Vec<[f64; 2]> = results
            .get("contour")
            .and_then(|contour| contour["points"].as_array())
            .into_iter()
            .flatten()
            .map(|point| [0, 1].map(|i| number(&point[i])))
            .collect();
        if points.is_empty() {
            continue;
        }
        checked += 1;
        let id = case["id"].as_u64().unwrap();
        let scaled = in_widths(&points);
        let highest = scaled.iter().map(|p| p[0]).fold(f64::MIN, f64::max);
        if highest - scaled[0][0] > SAME {
            wrong.push(format!("fit {id}: does not start at the highest x"));
        }
        for (i, a) in scaled.iter().enumerate() {
            for b in &scaled[i + 1..] {
                if (a[0] - b[0]).hypot(a[1] - b[1]) <= SAME {
                    wrong.push(format!("fit {id}: {a:?} twice"));
                }
            }
        }
        let plane: Vec<[f64; 2]> = if case["model"] == "valley" {
            let c = [0, 1, 2].map(|i| number(&case["constants"][i]));
            let circle = |&[x, y]: &[f64; 2]| [x - c[1], c[2].sqrt() * (y - c[0] * x * x)];
            points.iter().map(circle).collect()
        } else {
            points
        };
        if is_counterclockwise(&in_widths(&plane)) == OUT_OF_ORDER.contains(&id) {
            wrong.push(format!("fit {id}: order of the points"));
        }
    }
    assert!(checked >= 43, "{checked}");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Points in units of the width and height of their contour.
fn in_widths(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let width = [0, 1].map(|i| {
        let values = points.iter().map(|p| p[i]);
        values.clone().fold(f64::MIN, f64::max) - values.fold(f64::MAX, f64::min)
    });
    let scale = |p: &[f64; 2]| [p[0] / width[0], p[1] / width[1]];
    points.iter().map(scale).collect()
}

/// Whether the polygon goes around once, counterclockwise, and no two sides cross.
fn is_counterclockwise(points: &[[f64; 2]]) -> bool {
    // Twice the area of a triangle, positive if its corners are counterclockwise.
    let turn = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let next = points.iter().cycle().skip(1);
    let sides: Vec<_> = points.iter().copied().zip(next.copied()).collect();
    let area: f64 = sides.iter().map(|&(a, b)| turn([0.0; 2], a, b)).sum();
    let crosses = sides.iter().enumerate().any(|(i, &(a, b))| {
        sides[i + 1..].iter().any(|&(c, d)| {
            turn(a, b, c) * turn(a, b, d) < 0.0 && turn(c, d, a) * turn(c, d, b) < 0.0
        })
    });
    area > 0.0 && !crosses
}

/// Another compiler or processor can round differently. The noise stands for that.
///
/// A search that ends close to one of its limits can take one more step with noise. With 1,000
/// seeds, 663 of 202,000 runs differ, and 17 of the 202 fits have such a run.
#[test]
fn noise_in_the_last_digits_rarely_changes_a_result() {
    let cases = cases();
    let runs = cases.iter().flat_map(|case| {
        let clean = run::run(case, None);
        (0..NOISE_SEEDS).map(move |seed| {
            let got = run::run(case, Some(seed));
            let name = format!("fit {} with noise {seed}", case["id"]);
            let clean = clean.as_object().unwrap();
            (name, differences(case, &got, clean, NOISE_SHARE))
        })
    });
    let report = report(runs);
    // One percent of the 2,020 runs.
    assert!(
        report.len() <= 20,
        "{} runs differ\n{}",
        report.len(),
        report.join("\n")
    );
}
