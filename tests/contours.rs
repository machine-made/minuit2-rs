//! Tests contour points and MINOS errors for quadratic objectives.
use minuit2::MnMinos;
use minuit2::{MnContours, MnHesse, MnMigrad};

/// 2D quadratic: contour points should form approximate ellipse.
#[test]
fn contour_quadratic_ellipse() {
    let quadratic = |p: &[f64]| 2.0 * p[0] * p[0] + 8.0 * p[1] * p[1];

    let result = MnMigrad::new()
        .add("x", 5.0, 1.0)
        .add("y", -3.0, 1.0)
        .minimize(&quadratic);

    assert!(result.is_valid());

    let hesse_result = MnHesse::new().calculate(&quadratic, &result);

    let contours = MnContours::new(&quadratic, &hesse_result);
    let contour = contours.contour(0, 1, 8);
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
    assert!(contour.nfcn() > 0);
    assert!(contour.nfcn() <= 100 * (8 + 5) * (2 + 1));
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
fn contour_points_at_level_when_minimum_value_is_not_zero() {
    // Regression: the ray scaling used sqrt((fmin + up) / delta) instead of
    // sqrt(up / delta). With a minimum value of 10 that placed every added
    // point far outside the level. Tests with fmin near zero cannot see it.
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
                (f - target).abs().partial_cmp(&(0.5 * hesse_result.up())),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            ),
            "point ({x}, {y}) has f={f}, expected {target}"
        );
    }
}

#[test]
fn contour_points_are_profiled_over_other_parameters() {
    // The third parameter follows the first at the optimum, so the
    // profiled level at (x, y) is 5 + x^2 + y^2. Points computed with the
    // third parameter held at its minimum value instead would satisfy
    // 2*x^2 + y^2 = 1. That old level deviates from x^2 + y^2 = 1 by at
    // most 0.5 (at the cardinal points on the x axis). The tolerance
    // 0.01 is fiftyfold below that worst case. The measured worst
    // deviation of the fixed points is 4.0e-4, so the tolerance also
    // leaves a wide margin above the fixed behaviour.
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
                (profile_delta - 1.0).abs().partial_cmp(&0.01),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            ),
            "point ({x}, {y}) has profiled delta {profile_delta}, expected about 1"
        );
    }
}

#[test]
fn contour_points_on_quartic_profile_level() {
    // Ray profile delta(u) = u + 10 u^2 in u = x^2 + y^2 (up = 1). The
    // fixed square-root ray iteration oscillates on a quartic rise and
    // measured a worst deviation of 0.63 from the level on this
    // objective. The bracketed ray solve accepts added points within
    // 0.001 of the level (measured within 1.2e-4 here); the worst
    // point overall is a MINOS cardinal point at 4.5e-3. This check
    // allows 0.01, above both and far below the old 0.63.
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
fn contour_profile_migrad_count_within_root_budget_for_eight_points() {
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
        "profile MIGRAD count {} exceeds ROOT budget {}",
        contour.nfcn(),
        budget
    );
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

    let contour = MnContours::new(&f, &minimum).contour(0, 1, 4);
    assert!(contour.x_minos.is_valid() && contour.y_minos.is_valid());
    assert!(contour.x_minos.at_lower_limit() && contour.x_minos.at_upper_limit());
    for x in [-1.0, 1.0] {
        assert!(f(&[x, 0.0]) < minimum.fval() + minimum.up());
    }
    assert!(contour.points.is_empty(), "{:?}", contour.points);
}

#[test]
fn contour_requires_both_crossings_on_each_axis() {
    let f = |p: &[f64]| p[0].powi(2) + p[1].powi(2);
    // The unit circle crosses each axis at ±1. Wide limits leave all four crossings intact.
    for (lo, hi) in [(-0.5, 2.0), (-2.0, 0.5), (-2.0, 2.0)] {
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
        let expected = if lo > -1.0 || hi < 1.0 { 0 } else { 8 };
        assert_eq!(contours.points(0, 1, 8).len(), expected);
        assert_eq!(contours.points(1, 0, 8).len(), expected);
    }
}
