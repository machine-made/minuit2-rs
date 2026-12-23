//! MINOS and contours along a curved valley, against iminuit 2.33.0 and exact errors.

use std::cell::Cell;

use minuit2::{FCN, MnContours, MnHesse, MnMigrad, MnMinos};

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

/// A parabolic valley, `steepness (y - bend x^2)^2 + (centre - x)^2`, with exact errors.
struct Valley {
    up: f64,
    bend: f64,
    centre: f64,
    steepness: f64,
}

impl FCN for Valley {
    fn error_def(&self) -> f64 {
        self.up
    }

    fn value(&self, p: &[f64]) -> f64 {
        self.steepness * (p[1] - self.bend * p[0] * p[0]).powi(2) + (self.centre - p[0]).powi(2)
    }
}

impl Valley {
    /// Exact lowest and highest `y` of the contour.
    ///
    /// At each `x` inside `centre +- sqrt(up)`, the contour is at `bend x^2 +- half_width`.
    fn y_ends(&self) -> (f64, f64) {
        let steps = 200_000;
        (0..=steps)
            .map(|i| f64::from(i) / f64::from(steps) * 2.0 - 1.0)
            .fold((f64::MAX, f64::MIN), |(lower, upper): (f64, f64), t| {
                let x = self.centre + t * self.up.sqrt();
                let half_width = (self.up * (1.0 - t * t) / self.steepness).sqrt();
                let middle = self.bend * x * x;
                (
                    lower.min(middle - half_width),
                    upper.max(middle + half_width),
                )
            })
    }
}

/// ROOT 6.36.08 reports valid upper errors of 0.196431 and -0.229289 for `y` here.
///
/// Its first refit crosses to the other side of the valley, where `x` has the wrong sign.
#[test]
fn errors_and_contours_stay_on_the_right_side_of_the_valley() {
    let cases = [
        (
            Valley {
                up: 1.0,
                bend: 1.043_016_127_155_706_8,
                centre: 0.425_936_241_907_263_2,
                steepness: 10.370_546_903_864_26,
            },
            [
                (0.304_201_885_303_790_05, 0.1),
                (0.238_457_776_969_668_52, 0.01),
            ],
        ),
        (
            Valley {
                up: 4.0,
                bend: 0.585_508_183_229_783_9,
                centre: -1.106_390_380_048_696_5,
                steepness: 63.180_369_324_134_475,
            },
            [
                (-0.901_212_391_266_894_6, 0.01),
                (0.527_572_002_864_728_9, 0.5),
            ],
        ),
    ];
    for (valley, [x, y]) in cases {
        let minimum = MnMigrad::new()
            .add("x", x.0, x.1)
            .add("y", y.0, y.1)
            .minimize(&valley);
        assert!(minimum.is_valid());
        let width = valley.up.sqrt();
        let exact = [
            (valley.centre - width, valley.centre + width),
            valley.y_ends(),
        ];
        let contour = MnContours::new(&valley, &minimum).contour(0, 1, 12);
        for (parameter, (lower, upper)) in exact.into_iter().enumerate() {
            let error = MnMinos::new(&valley, &minimum).minos(parameter);
            let label = format!("up {}, parameter {parameter}: {error:?}", valley.up);
            assert!(error.is_valid(), "{label}");
            // The search ends within 1 percent of the level, and in practice much closer.
            let tolerance = 1e-3 * (upper - lower);
            let (low, high) = (
                error.min() + error.lower_error(),
                error.min() + error.upper_error(),
            );
            assert!((low - lower).abs() < tolerance, "{label}");
            assert!((high - upper).abs() < tolerance, "{label}");
        }
        assert!(contour.points.len() >= 4);
        for &(x, y) in &contour.points {
            let level = (valley.value(&[x, y]) - minimum.fval()) / valley.up;
            // The search accepts a point within 2 percent of the level.
            assert!((level - 1.0).abs() <= 0.02, "({x}, {y}) is at {level}");
        }
    }
}
