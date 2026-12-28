// SPDX-License-Identifier: LGPL-2.1-or-later
//! Contour tracing stops if refinement disproves the fitted minimum.

use minuit2::{MnContours, MnHesse, MnMigrad};

#[test]
fn contour_is_empty_when_a_midpoint_is_below_the_fit() {
    let objective = |p: &[f64]| {
        let distance_squared = (p[0] - 0.5).powi(2) + (p[1] - 0.5).powi(2);
        p[0].powi(2) + p[1].powi(2) - (-100.0 * distance_squared).exp()
    };
    let minimum = MnMigrad::new()
        .add("x", 0.0, 0.2)
        .add("y", 0.0, 0.2)
        .minimize(&objective);
    let minimum = MnHesse::new().calculate(&objective, &minimum);
    assert!(minimum.is_valid());
    // Allow numerical fit error near zero, well below the 0.5 objective drop.
    assert!(minimum.fval().abs() < 1e-8);
    assert!(objective(&[0.5, 0.5]) < minimum.fval());

    let contour = MnContours::new(&objective, &minimum);
    assert_eq!(contour.points(0, 1, 4).len(), 4);
    let points = contour.points(0, 1, 8);
    assert!(points.is_empty(), "unexpected contour points: {points:?}");
}
