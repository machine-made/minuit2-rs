// SPDX-License-Identifier: LGPL-2.1-or-later
//! Tests contour points and MINOS errors for quadratic objectives.
use minuit2::MnMinos;
use minuit2::{MnContours, MnHesse, MnMigrad};

/// 2D quadratic: contour points should form approximate ellipse.
#[test]
fn contour_quadratic_ellipse() {
    let calls = std::cell::Cell::new(0);
    let quadratic = |p: &[f64]| {
        calls.set(calls.get() + 1);
        2.0 * p[0] * p[0] + 8.0 * p[1] * p[1]
    };

    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&quadratic);

    assert!(result.is_valid());

    let hesse_result = MnHesse::new().calculate(&quadratic, &result);

    let contours = MnContours::new(&quadratic, &hesse_result);
    calls.set(0);
    let contour = contours.contour(0, 1, 8);
    let contour_calls = calls.get();
    let points = &contour.points;

    // Should have at least 4 points (the cardinal MINOS points)
    assert!(
        points.len() >= 4,
        "contour should have >= 4 points, got {}",
        points.len()
    );

    // All points should be at approximately the same function value: fmin + up
    let up = hesse_result.up();
    let fmin = hesse_result.fval();
    let target = fmin + up;

    assert_eq!(contour.xpar(), 0);
    assert_eq!(contour.ypar(), 1);
    assert_eq!(contour.nfcn(), contour_calls);
    assert!(contour.x_min().is_finite(), "x minimum should be finite");
    assert!(contour.y_min().is_finite(), "y minimum should be finite");

    for (x, y) in points {
        let f = quadratic(&[*x, *y]);
        // Contour points should be approximately at F = fmin + up
        // Allow generous tolerance since contour fitting is approximate
        assert!(
            (f - target).abs() < 0.5 * up,
            "contour point ({x}, {y}) has f={f}, expected ~{target}"
        );
    }
}

/// The contour and its points take the same calls, with one MINOS run for each axis.
///
/// For this circle with four points, ROOT 6.36.08 takes the same calls: 40 for a fit that starts at
/// the minimum, and 128 for a fit that starts next to it. MINOS takes half of them. A contour with
/// more points often takes more calls than in ROOT.
#[test]
fn contour_computes_the_minos_errors_once() {
    let calls = std::cell::Cell::new(0);
    let circle = |p: &[f64]| {
        calls.set(calls.get() + 1);
        p[0] * p[0] + p[1] * p[1]
    };
    for (start, expected) in [(0.0, 40), (0.1, 128)] {
        let fit = MnMigrad::new()
            .add("x", start, 0.1)
            .add("y", start, 0.1)
            .minimize(&circle);
        let contours = MnContours::new(&circle, &fit);

        calls.set(0);
        let contour = contours.contour(0, 1, 4);
        assert_eq!(calls.get(), expected);
        let minos = contour.x_minos.nfcn() + contour.y_minos.nfcn();
        assert_eq!(minos, expected / 2);

        calls.set(0);
        assert_eq!(contours.points(0, 1, 4), contour.points);
        assert_eq!(calls.get(), expected);
    }
}

/// Correlated 2D quadratic: contour should be tilted ellipse.
#[test]
fn contour_correlated() {
    // f(x,y) = x^2 + y^2 + x*y
    let correlated = |p: &[f64]| p[0] * p[0] + p[1] * p[1] + p[0] * p[1];

    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&correlated);

    assert!(result.is_valid());

    let hesse_result = MnHesse::new().calculate(&correlated, &result);

    let contours = MnContours::new(&correlated, &hesse_result);
    let points = contours.points(0, 1, 8);

    assert!(
        points.len() >= 4,
        "contour should have >= 4 points, got {}",
        points.len()
    );

    // Points should not all lie on axis-aligned ellipse (correlation tilts it)
    // Check that at least one point has both x and y non-zero
    let off_axis = points.iter().any(|(x, y)| x.abs() > 0.01 && y.abs() > 0.01);
    assert!(off_axis, "correlated contour should have off-axis points");
}

#[test]
fn contours_points_respect_minimum_cardinal_count() {
    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1]);

    assert!(result.is_valid());

    let hesse_result =
        MnHesse::new().calculate(&|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1], &result);
    let contours = MnContours::new(
        &|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1],
        &hesse_result,
    );

    let points = contours.points(0, 1, 2);
    assert_eq!(points.len(), 4);

    let x_min = hesse_result.user_state().parameter(0).value();
    let y_min = hesse_result.user_state().parameter(1).value();

    let minos = MnMinos::new(
        &|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1],
        &hesse_result,
    );
    let x_minos = minos.minos_error(0);
    let y_minos = minos.minos_error(1);

    assert!((points[0].0 - (x_min + x_minos.upper_error())).abs() < 1e-8);
    assert!((points[2].0 - (x_min + x_minos.lower_error())).abs() < 1e-8);
    assert!((points[1].1 - (y_min + y_minos.upper_error())).abs() < 1e-8);
    assert!((points[3].1 - (y_min + y_minos.lower_error())).abs() < 1e-8);
}

#[test]
fn contour_contains_same_points_as_points_call() {
    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1]);

    assert!(result.is_valid());

    let hesse_result =
        MnHesse::new().calculate(&|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1], &result);
    let contours = MnContours::new(
        &|p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1],
        &hesse_result,
    );

    let points = contours.points(0, 1, 12);
    let contour = contours.contour(0, 1, 12);
    assert_eq!(points, contour.points);
}

#[test]
fn contour_rejects_valid_minos_endpoints_below_the_level() {
    let f = |p: &[f64]| 0.5 * (1.0 - (-(p[0] - 0.2).powi(2)).exp()) + p[1].powi(2);
    let minimum = MnMigrad::new()
        .add_limited("x", 0.2, 0.1, -1.0, 1.0)
        .add("y", 0.0, 0.1)
        .minimize(&f);
    assert!(minimum.is_valid());

    let contours = MnContours::new(&f, &minimum);
    let contour = contours.contour(0, 1, 4);
    assert!(contour.x_minos.is_valid() && contour.y_minos.is_valid());
    assert!(contour.x_minos.at_lower_limit() && contour.x_minos.at_upper_limit());
    for x in [-1.0, 1.0] {
        assert!(f(&[x, 0.0]) < minimum.fval() + minimum.up());
    }
    // An end at the refitted `y` is below the level, so it is not a point. Each limit gives two.
    let expected = [
        (1.0, -0.873_868_532_459),
        (1.0, 0.873_868_532_459),
        (0.2, 1.0),
        (-1.0, 0.786_424_744_868),
        (-1.0, -0.786_424_744_868),
        (0.2, -1.0),
    ];
    assert_points(&contour.points, &expected);

    let expected = [
        (1.0, -0.873_868_532_459),
        (1.0, 0.873_868_532_459),
        (0.2, 1.0),
        (-0.404_808_560_860, 0.920_229_889_181),
        (-1.0, 0.786_424_744_868),
        (-1.0, -0.786_424_744_868),
        (-0.404_808_560_860, -0.920_229_889_181),
        (0.2, -1.0),
    ];
    assert_points(&contours.points(0, 1, 8), &expected);
}

#[test]
fn contour_follows_a_limit_that_cuts_it() {
    let f = |p: &[f64]| p[0].powi(2) + p[1].powi(2);
    // The unit circle crosses each axis at ±1. Wide limits leave all four crossings intact.
    for (lo, hi) in [(-0.5, 2.0), (-2.0, 0.5), (-0.5, 0.5), (-2.0, 2.0)] {
        let minimum = MnMigrad::new()
            .add_limited("x", 0.0, 0.1, lo, hi)
            .add("y", 0.0, 0.1)
            .minimize(&f);
        assert!(minimum.is_valid());
        let x = MnMinos::new(&f, &minimum).minos(0);
        assert!(x.is_valid());
        assert_eq!(x.at_lower_limit(), lo > -1.0);
        assert_eq!(x.at_upper_limit(), hi < 1.0);

        let contours = MnContours::new(&f, &minimum);
        let points = contours.points(0, 1, 8);
        let swapped: Vec<_> = contours.points(1, 0, 8);
        for points in [&points, &swapped] {
            assert_eq!(points.len(), 8);
            for &(x, y) in points {
                // The search interpolates with a parabola, which is exact here. The largest
                // error is 2.2e-16. The rest is room for another math library.
                assert!((x.hypot(y) - 1.0).abs() < 1e-8, "({x}, {y})");
            }
        }
        let half = 0.866_025_403_784;
        for limit in [lo, hi].into_iter().filter(|limit| limit.abs() < 1.0) {
            // A point on the limit has exactly its value, and the next point of the contour is
            // 0.24 away. The tolerance only separates the two.
            let mut ends: Vec<f64> = points
                .iter()
                .filter(|point| (point.0 - limit).abs() < 1e-12)
                .map(|point| point.1)
                .collect();
            ends.sort_by(f64::total_cmp);
            assert_points(&[(ends[0], ends[1])], &[(-half, half)]);
            assert_eq!(ends.len(), 2);
        }
    }
}

/// A contour that only touches a limit has one point there, and a contour that crosses it has two.
#[test]
fn contour_that_touches_a_limit_has_one_point_on_it() {
    let f = |p: &[f64]| p[0].powi(2) + (100.0 * p[1]).powi(2);
    for (limit, points) in [(-1.0, 4), (-0.97, 5)] {
        let minimum = MnMigrad::new()
            .add_lower_limited("x", 0.0, 0.1, limit)
            .add("y", 0.0, 0.001)
            .minimize(&f);
        let contour = MnContours::new(&f, &minimum).contour(0, 1, 4);
        assert!(contour.x_minos.at_lower_limit());
        assert_eq!(contour.points.len(), points, "{contour:?}");
    }
}

/// Two limits that meet inside the contour leave a gap at their corner. The other gaps get the
/// points. ROOT returns points on both limits there with a value of 0.35 and 0.28 instead of 1.
#[test]
fn contour_around_a_corner_of_two_limits_has_all_points_on_the_level() {
    let f = |p: &[f64]| p[0] * p[0] + 1.5 * p[0] * p[1] + p[1] * p[1];
    let minimum = MnMigrad::new()
        .add_lower_limited("x", 0.5, 0.1, -0.9)
        .add_upper_limited("y", 0.5, 0.1, 0.8)
        .minimize(&f);
    for npoints in [4, 8, 12, 40] {
        let points = MnContours::new(&f, &minimum).points(0, 1, npoints);
        assert_eq!(points.len(), npoints);
        for &(x, y) in &points {
            // The contour search accepts a point within 2 percent of the level.
            assert!((f(&[x, y]) - 1.0).abs() < 0.02, "({x}, {y})");
            assert!(x >= -0.9 && y <= 0.8, "({x}, {y})");
        }
    }
}

/// The search along a limit starts at the distance that ROOT uses. Another start gives the same
/// points with another number of calls.
#[test]
fn search_along_a_limit_starts_at_the_distance_of_root() {
    let f = |p: &[f64]| p[0].powi(2) + p[0] * p[1] + p[1].powi(2);
    let mut minimum = MnMigrad::new()
        .add_limited("x", 0.1, 0.1, -0.5, 1.0)
        .add("y", 0.1, 0.1)
        .minimize(&f);
    minimum.set_error_def(4.0);
    assert_eq!(MnContours::new(&f, &minimum).contour(0, 1, 8).nfcn(), 121);
}

/// A lower value at a contour point means that the fit is not the minimum.
///
/// The function has a hole at exactly one of the points. Only the last refit of the search for
/// that point finds it, after other trials that are on the level. In the second fit, a limit cuts
/// the contour at two points. A hole at one of them must not leave a contour with the other.
#[test]
fn contour_is_empty_if_the_last_refit_finds_a_lower_value() {
    let ellipse = |p: &[f64]| p[0] * p[0] + 1.5 * p[0] * p[1] + p[1] * p[1];
    let free = MnMigrad::new()
        .add("x", 0.5, 0.1)
        .add("y", 0.5, 0.1)
        .minimize(&ellipse);
    let limited = MnMigrad::new()
        .add_lower_limited("x", 0.5, 0.1, -0.9)
        .add("y", 0.5, 0.1)
        .minimize(&ellipse);
    for (fit, requested) in [(&free, 12), (&limited, 5), (&limited, 12)] {
        let points = MnContours::new(&ellipse, fit).points(0, 1, requested);
        assert_eq!(points.len(), requested);
        for hole in points {
            let with_hole = |p: &[f64]| {
                if (p[0], p[1]) == hole {
                    -1.0
                } else {
                    ellipse(p)
                }
            };
            let points = MnContours::new(&with_hole, fit).points(0, 1, requested);
            assert_eq!(points, [], "hole at {hole:?}");
        }
    }
}

/// Compare with the points of ROOT Minuit2 6.36.08, which lists them from the lowest `x`.
///
/// The expected values have 12 decimals. Both programs take the same steps on these functions, and
/// the largest difference is 3e-13. The tolerance of 1e-8 leaves room for another math library.
#[track_caller]
fn assert_points(points: &[(f64, f64)], expected: &[(f64, f64)]) {
    assert_eq!(points.len(), expected.len(), "{points:?}");
    for (point, expected) in points.iter().zip(expected) {
        assert!(
            (point.0 - expected.0).abs() < 1e-8 && (point.1 - expected.1).abs() < 1e-8,
            "{point:?} is not {expected:?}"
        );
    }
}
