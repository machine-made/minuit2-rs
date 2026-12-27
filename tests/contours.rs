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

/// If the best fit is at a limit, the ends of the contour along that limit are also ends of the
/// other parameter. Each of them is one point.
#[test]
#[expect(clippy::float_cmp, reason = "points at a limit hold its exact value")]
fn contour_of_a_fit_at_a_limit_has_each_point_once() {
    let f = |p: &[f64]| p[0] * p[0] + p[1] * p[1];
    let one = MnMigrad::new()
        .add_lower_limited("x", 1.0, 0.1, 0.5)
        .add("y", 1.0, 0.1)
        .minimize(&f);
    let two = MnMigrad::new()
        .add_lower_limited("x", 1.0, 0.1, 0.5)
        .add_lower_limited("y", 1.0, 0.1, 0.5)
        .minimize(&f);
    for (minimum, npoints) in [(&one, 4), (&one, 12), (&two, 4), (&two, 12)] {
        let points = MnContours::new(&f, minimum).points(0, 1, npoints);
        assert_eq!(points.len(), npoints);
        for (index, a) in points.iter().enumerate() {
            for b in points.iter().skip(index + 1) {
                // The contours are about 1 wide, so 0.01 is far below the smallest real distance.
                assert!((a.0 - b.0).hypot(a.1 - b.1) > 0.01, "{points:?}");
            }
        }
        // The result starts at the highest x. Both contours are symmetric in y or in x and y.
        // `highest` is one of these numbers, so the comparison is exact.
        let highest = points.iter().map(|p| p.0).fold(f64::MIN, f64::max);
        assert_eq!(points[0].0, highest, "{points:?}");
        // The points at the limit have its exact value.
        assert!(points.iter().any(|p| p.0 == 0.5), "{points:?}");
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
    assert_eq!(MnContours::new(&f, &minimum).contour(0, 1, 6).nfcn(), 121);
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

#[test]
fn contour_points_are_profiled_over_other_parameters() {
    // The third parameter follows the first at the optimum, so the
    // profiled level at (x, y) is 5 + x^2 + y^2. Points computed with the
    // third parameter held at its minimum value instead would satisfy
    // 2*x^2 + y^2 = 1. That old level deviates from x^2 + y^2 = 1 by at
    // most 0.5 (at the cardinal points on the x axis). The
    // measured worst deviation is 6.7e-16, because each crossing on a
    // quadratic is exact up to rounding. The tolerance 1e-6 leaves room for
    // the rounding of other machines and is far below 0.5.
    let f = |p: &[f64]| 5.0 + p[0] * p[0] + p[1] * p[1] + (p[2] - p[0]).powi(2);
    let result = MnMigrad::new()
        .add("x", 2.0, 0.1)
        .add("y", -1.0, 0.1)
        .add("z", 0.5, 0.1)
        .minimize(&f);
    assert!(result.is_valid());
    let hesse_result = MnHesse::new().calculate(&f, &result);
    let points = MnContours::new(&f, &hesse_result).points(0, 1, 8);
    assert_eq!(points.len(), 8);
    for (x, y) in &points {
        let profile_delta = x * x + y * y;
        assert!(
            matches!(
                (profile_delta - 1.0).abs().partial_cmp(&1e-6),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            ),
            "point ({x}, {y}) has profiled delta {profile_delta}, expected about 1"
        );
    }
}

#[test]
fn contour_points_at_level_when_minimum_value_is_not_zero() {
    // Regression: the ray scaling used sqrt((fmin + up) / delta) instead of
    // sqrt(up / delta). With a minimum value of 10 that placed every added
    // point far outside the level. Tests with fmin near zero cannot see it.
    // The measured worst deviation is 1.8e-15, one rounding step at a value
    // near 11, because each crossing on a quadratic is exact up to rounding.
    // The tolerance of 1e-6 of the level leaves room for the rounding of
    // other machines.
    let offset_quadratic = |p: &[f64]| 10.0 + 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1];

    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&offset_quadratic);
    assert!(result.is_valid());
    let hesse_result = MnHesse::new().calculate(&offset_quadratic, &result);
    let points = MnContours::new(&offset_quadratic, &hesse_result).points(0, 1, 8);
    assert_eq!(points.len(), 8);
    let target = hesse_result.fval() + hesse_result.up();
    for (x, y) in &points {
        let f = offset_quadratic(&[*x, *y]);
        assert!(
            matches!(
                (f - target).abs().partial_cmp(&(1e-6 * hesse_result.up())),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            ),
            "point ({x}, {y}) has f={f}, expected {target}"
        );
    }
}

#[test]
fn contour_points_on_quartic_profile_level() {
    // The profile is delta(u) = u + 10 u^2 in u = x^2 + y^2 (up = 1).
    // Regression: an earlier square-root step along each ray oscillated on
    // this quartic rise, and its worst deviation from the level was 0.63.
    // The crossing search now stops within its own tolerance, and the
    // measured worst deviation is 1.5e-4. This check allows 0.01, above that
    // and far below 0.63.
    let quartic = |p: &[f64]| {
        let u = p[0] * p[0] + p[1] * p[1];
        u + 10.0 * u * u
    };
    let result = MnMigrad::new()
        .add("x", 0.3, 0.1)
        .add("y", -0.2, 0.1)
        .minimize(&quartic);
    assert!(result.is_valid());
    let hesse_result = MnHesse::new().calculate(&quartic, &result);
    let points = MnContours::new(&quartic, &hesse_result).points(0, 1, 8);
    assert_eq!(points.len(), 8);
    for (x, y) in &points {
        let u = x * x + y * y;
        let delta = u + 10.0 * u * u;
        assert!(
            matches!(
                (delta - 1.0).abs().partial_cmp(&0.01),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            ),
            "point ({x}, {y}) has profiled delta {delta}, expected within 0.01 of 1"
        );
    }
}

#[test]
fn contour_calls_within_root_budget_for_eight_points() {
    let quadratic = |p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1];
    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&quadratic);
    assert!(result.is_valid());
    let hesse_result = MnHesse::new().calculate(&quadratic, &result);
    let contour = MnContours::new(&quadratic, &hesse_result).contour(0, 1, 8);
    let budget = 100 * (8 + 5) * (2 + 1);
    assert_eq!(contour.points.len(), 8);
    assert!(contour.nfcn() > 0);
    assert!(
        contour.nfcn() <= budget,
        "{} objective calls exceed the budget of ROOT, {}",
        contour.nfcn(),
        budget
    );
}
