//! MINOS along a curved valley, against iminuit 2.33.0.

use std::cell::Cell;

use minuit2::{MnHesse, MnMigrad, MnMinos};

#[test]
fn rosenbrock_errors_match_iminuit() {
    // Steepness, then lower and upper errors of x and y.
    let cases = [
        (1.0, [(-0.996_720, 1.003_326), (-1.626_974, 3.137_544)]),
        (20.0, [(-0.991_803, 1.008_362), (-1.077_087, 3.025_370)]),
        (100.0, [(-0.997_412, 1.002_608), (-1.028_399, 3.006_467)]),
        (1000.0, [(-0.991_771, 1.008_356), (-0.989_835, 3.018_093)]),
    ];
    for (steepness, expected) in cases {
        let objective = |p: &[f64]| (1.0 - p[0]).powi(2) + steepness * (p[1] - p[0] * p[0]).powi(2);
        let minimum = MnMigrad::new()
            .add("x", 0.5, 0.1)
            .add("y", 0.5, 0.1)
            .minimize(&objective);
        let minimum = MnHesse::new().calculate(&objective, &minimum);
        let minos = MnMinos::new(&objective, &minimum);
        for (parameter, (lower, upper)) in expected.into_iter().enumerate() {
            let error = minos.minos(parameter);
            let label = format!("steepness {steepness}, parameter {parameter}: {error:?}");
            assert!(error.is_valid(), "{label}");
            // The references have six decimals. The rest allows for small
            // differences between the refits of the two programs.
            assert!((error.lower_error() - lower).abs() < 1e-4, "{label}");
            assert!((error.upper_error() - upper).abs() < 1e-4, "{label}");
        }
    }
}

#[test]
fn first_refit_starts_on_the_axis_of_the_error_ellipse() {
    // At the edge of x the refitted y is 0.8 away from its fitted value.
    let first = Cell::new(None);
    let objective = |p: &[f64]| {
        if first.get().is_none() {
            first.set(Some((p[0], p[1])));
        }
        let (x, y) = (p[0] - 1.0, p[1] - 2.0);
        (x * x - 1.6 * x * y + y * y) / 0.36
    };
    let minimum = MnMigrad::new()
        .add("x", 0.5, 0.1)
        .add("y", 0.5, 0.1)
        .minimize(&objective);
    let minimum = MnHesse::new().calculate(&objective, &minimum);
    let minos = MnMinos::new(&objective, &minimum);
    for direction in [1.0, -1.0] {
        first.set(None);
        let crossing = if direction > 0.0 {
            minos.upper(0)
        } else {
            minos.lower(0)
        };
        assert!(crossing.is_valid());
        let (x, y) = first.get().expect("MINOS calls the objective");
        // The start uses the covariance of HESSE, from numerical derivatives.
        assert!((x - (1.0 + direction)).abs() < 1e-3, "x starts at {x}");
        assert!(
            (y - (2.0 + 0.8 * direction)).abs() < 1e-3,
            "y starts at {y}"
        );
    }
}
