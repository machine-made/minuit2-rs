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
