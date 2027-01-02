// SPDX-License-Identifier: LGPL-2.1-or-later
//! Contour levels are invariant under additive changes to the objective.

use minuit2::{MnContours, MnMigrad};

fn check_contour_level(offset: f64) {
    let objective = |p: &[f64]| offset + p[0].powi(2) + 2.0 * p[1].powi(2);
    let minimum = MnMigrad::new()
        .add("x", 0.0, 0.25)
        .add("y", 0.0, 0.25)
        .minimize(&objective);
    assert!(minimum.is_valid());
    let points = MnContours::new(&objective, &minimum).points(0, 1, 24);

    assert_eq!(points.len(), 24, "offset {offset}");
    for (x, y) in points {
        let increment = objective(&[x, y]) - minimum.fval();
        // 0.01 allows the contour search's approximate level convergence.
        assert!(
            (increment - 1.0).abs() < 0.01,
            "offset {offset}: ({x}, {y}) has objective increment {increment}",
        );
    }
}

#[test]
fn contour_level_at_zero_offset() {
    check_contour_level(0.0);
}

#[test]
fn contour_level_at_positive_offset() {
    check_contour_level(4.0);
}

#[test]
fn contour_level_at_negative_offset() {
    check_contour_level(-4.0);
}
