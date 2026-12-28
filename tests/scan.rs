// SPDX-License-Identifier: LGPL-2.1-or-later
//! Tests serial and parallel parameter scans and automatic scan ranges.
use minuit2::scan::MnParameterScan;
use minuit2::{MnMigrad, MnScan, MnUserParameters};

/// 1D scan of a quadratic: should produce parabolic profile.
#[test]
#[expect(
    clippy::assert_is_empty,
    reason = "keeps the existing scan assertion unchanged"
)]
fn scan_quadratic_profile() {
    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&|p: &[f64]| p[0] * p[0] + p[1] * p[1]);

    assert!(result.is_valid());

    let scan = MnScan::new(&|p: &[f64]| p[0] * p[0] + p[1] * p[1], &result);
    let points = scan.scan(0, 20, -2.0, 2.0);

    assert!(!points.is_empty());
    assert!(points.len() >= 20);

    // Minimum should be near x=0
    let min_point = points
        .iter()
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();
    assert!(
        min_point.0.abs() < 0.3,
        "minimum x should be near 0, got {}",
        min_point.0
    );
}

/// Auto-range scan: default is ±2*error.
#[test]
#[expect(
    clippy::assert_is_empty,
    reason = "keeps the existing scan assertion unchanged"
)]
fn scan_auto_range() {
    let result = MnMigrad::new()
        .add("x", 0.0, 1.0)
        .minimize(&|p: &[f64]| p[0] * p[0]);

    assert!(result.is_valid());

    let scan = MnScan::new(&|p: &[f64]| p[0] * p[0], &result);
    // low == high == 0.0 triggers auto-range
    let points = scan.scan(0, 10, 0.0, 0.0);

    assert!(!points.is_empty());
    // Check range covers roughly ±2*error
    let x_min = points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let x_max = points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    assert!(x_min < -0.5, "auto-range should go below 0, got {x_min}");
    assert!(x_max > 0.5, "auto-range should go above 0, got {x_max}");
}

/// Scan finds better minimum.
#[test]
fn scan_minimum_tracking() {
    use minuit2::scan::MnParameterScan;
    use minuit2::user_parameters::MnUserParameters;

    // Start far from minimum.
    let mut params = MnUserParameters::new();
    params.add("x", 10.0, 1.0);

    let fcn = |p: &[f64]| (p[0] - 3.0).powi(2);
    let initial_fval = fcn(&[10.0]);

    let mut scanner = MnParameterScan::new(&fcn, params, initial_fval);
    let _points = scanner.scan(0, 50, 0.0, 6.0);

    // Scanner should have found a better point near x=3.
    assert!(
        scanner.fval() < initial_fval,
        "scanner should find better fval"
    );
    assert!(
        (scanner
            .params()
            .value("x")
            .expect("parameter x should exist")
            - 3.0)
            .abs()
            < 0.5,
        "tracked minimum should move from 10 to near 3"
    );
}

/// A scan has at least two steps, and bounded scan ranges are clamped to limits.
#[test]
fn scan_range_and_step_clamping() {
    let result = MnMigrad::new()
        .add_limited("x", 3.0, 1.0, 0.0, 2.0)
        .add("y", -1.0, 1.0)
        .minimize(&|p: &[f64]| (p[0] - 1.0).powi(2) + p[1] * p[1]);

    assert!(result.is_valid());

    let scan = MnScan::new(&|p: &[f64]| (p[0] - 1.0).powi(2) + p[1] * p[1], &result);

    // nsteps is clamped below range to 2.
    let points = scan.scan(0, 0, -10.0, 10.0);
    assert_eq!(points.len(), 3);

    let x_min = points.iter().map(|v| v.0).fold(f64::INFINITY, f64::min);
    let x_max = points.iter().map(|v| v.0).fold(f64::NEG_INFINITY, f64::max);
    assert!((x_min - 0.0).abs() < 1e-12);
    assert!((x_max - 2.0).abs() < 1e-12);
}

/// The range of a very small parameter is used as it is given.
#[test]
fn scan_of_a_very_small_parameter_keeps_its_range() {
    let fcn = |p: &[f64]| ((p[0] - 3e-20) / 1e-21).powi(2);
    let result = MnMigrad::new().add("x", 2e-20, 1e-21).minimize(&fcn);
    let points = MnScan::new(&fcn, &result).scan(0, 4, 1e-20, 5e-20);
    let x: Vec<f64> = points.iter().map(|point| point.0).collect();
    assert_eq!(x[0], 1e-20);
    assert!((x[4] / 5e-20 - 1.0).abs() < 1e-14);
}

/// `scan()` and `scan_serial()` should be equivalent.
#[test]
fn scan_default_matches_serial() {
    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&|p: &[f64]| p[0] * p[0] + p[1] * p[1]);

    assert!(result.is_valid());

    let scan = MnScan::new(&|p: &[f64]| p[0] * p[0] + p[1] * p[1], &result);
    let points_default = scan.scan(0, 25, -2.5, 2.5);
    let points_serial = scan.scan_serial(0, 25, -2.5, 2.5);

    assert_eq!(points_default.len(), points_serial.len());
    for (a, b) in points_default.iter().zip(points_serial.iter()) {
        assert!((a.0 - b.0).abs() < 1e-12);
        assert!((a.1 - b.1).abs() < 1e-12);
    }
}

/// Parallel scan should match serial results.
#[cfg(feature = "parallel")]
#[test]
fn scan_parallel_matches_serial() {
    let result = MnMigrad::new()
        .add("x", 1.5, 0.5)
        .add("y", -0.5, 0.5)
        .minimize(&|p: &[f64]| {
            // Slightly non-trivial shape to exercise full scan path.
            (p[0] - 0.2).powi(2) + 2.0 * (p[1] + 0.4).powi(2) + 0.1 * p[0] * p[1]
        });

    assert!(result.is_valid());

    let fcn = |p: &[f64]| (p[0] - 0.2).powi(2) + 2.0 * (p[1] + 0.4).powi(2) + 0.1 * p[0] * p[1];
    let scan = MnScan::new(&fcn, &result);
    let serial = scan.scan_serial(0, 40, -2.0, 2.0);
    let parallel = scan.scan_parallel(0, 40, -2.0, 2.0);

    assert_eq!(serial.len(), parallel.len());
    for (a, b) in serial.iter().zip(parallel.iter()) {
        assert!((a.0 - b.0).abs() < 1e-12);
        assert!((a.1 - b.1).abs() < 1e-12);
    }
}

/// A long scan has every point that was asked for, with the values of ROOT. It ended at 102 points.
/// `tools/root_evidence/long_scan.cpp` writes the ROOT results.
#[test]
fn long_scan_matches_root_and_is_not_cut() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("reports/verification/raw/trace/long_scan.root.json");
    let text = std::fs::read_to_string(path).expect("the ROOT results should exist");
    let root: serde_json::Value = serde_json::from_str(&text).expect("they should be JSON");

    let calls = std::cell::Cell::new(0_u64);
    let fcn = |p: &[f64]| {
        calls.set(calls.get() + 1);
        let (x, y) = (p[0] - 1.0, p[1] + 2.0);
        x * x + 4.0 * y * y + 0.3 * p[0] * p[1]
    };
    let mut start = minuit2::MnUserParameters::new();
    start.add("x", 0.4, 0.1);
    start.add("y", -1.0, 0.1);
    let mut scan = minuit2::scan::MnParameterScan::new(&fcn, start, 0.0);
    // ROOT counts points, and this argument counts steps.
    let points = scan.scan(0, 1000, -3.0, 5.0);

    // ROOT evaluates the start point first and returns it in front of the grid.
    assert_eq!(points.len(), 1001);
    assert_eq!(root["returned"], 1002);
    assert_eq!(root["calls"], 1002);
    assert_eq!(calls.get(), 1001);
    let expected = root["every_25th"].as_array().expect("a list of points");
    assert_eq!(expected.len(), 41);
    for (point, root_point) in points.iter().step_by(25).zip(expected) {
        // The operations are the same, so the values are too.
        for (value, index) in [(point.0, 0), (point.1, 1)] {
            let text = root_point[index].as_str().expect("a number as text");
            assert_eq!(value, text.parse::<f64>().expect("a number"));
        }
    }
}

/// With equal bounds the range is the value plus and minus twice the error, inside the limits.
#[test]
fn equal_bounds_select_two_errors_around_the_value() {
    let ends = |params: MnUserParameters, low, high| {
        let mut scan = MnParameterScan::new(&|p: &[f64]| p[0], params, 0.0);
        let points = scan.scan(0, 4, low, high);
        (points[0].0, points[4].0)
    };
    let mut params = MnUserParameters::new();
    params.add("x", 3.0, 0.5);
    assert_eq!(ends(params.clone(), 0.0, 0.0), (2.0, 4.0));
    // These bounds add up to zero, but they are not equal.
    assert_eq!(ends(params, -1.0, 1.0), (-1.0, 1.0));
    let mut params = MnUserParameters::new();
    params.add_limited("x", 3.0, 0.5, 2.5, 10.0);
    assert_eq!(ends(params, 7.0, 7.0), (2.5, 4.0));
}

/// The scan keeps the best point, and an equal value does not move the parameter.
#[test]
fn a_scan_keeps_the_best_point() {
    let parabola = |p: &[f64]| (p[0] - 1.0).powi(2) + 2.0;
    let mut params = MnUserParameters::new();
    params.add("x", 3.0, 0.5);
    let mut scan = MnParameterScan::new(&parabola, params, 6.0);
    scan.scan(0, 8, 1.5, 3.5);
    assert_eq!((scan.fval(), scan.params().value("x")), (2.25, Some(1.5)));
    scan.scan(0, 2, 0.5, 0.75);
    assert_eq!(
        (scan.fval(), scan.params().value("x")),
        (2.0625, Some(0.75))
    );
    // The value at 1.25 is the same as at 0.75.
    scan.scan(0, 2, 1.25, 1.5);
    assert_eq!(
        (scan.fval(), scan.params().value("x")),
        (2.0625, Some(0.75))
    );
}

#[test]
fn debug_names_the_scan_and_its_state() {
    let parabola = |p: &[f64]| p[0] * p[0];
    let mut params = MnUserParameters::new();
    params.add("height", 3.0, 0.5);
    let text = format!("{:?}", MnParameterScan::new(&parabola, params, 6.5));
    assert!(
        text.contains("height") && text.contains("fval: 6.5"),
        "{text}"
    );
    let minimum = MnMigrad::new().add("height", 3.0, 0.5).minimize(&parabola);
    let text = format!("{:?}", MnScan::new(&parabola, &minimum));
    assert!(
        text.contains("minimum") && text.contains("height"),
        "{text}"
    );
}
