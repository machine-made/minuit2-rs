// SPDX-License-Identifier: LGPL-2.1-or-later
//! Contours of correlated and curved objectives: level, area and enclosure.

use std::cell::Cell;
use std::f64::consts::PI;

use minuit2::{MnContours, MnHesse, MnMigrad};

type Point = (f64, f64);

/// Largest distance of a point from the requested level, with `up` at 1.
///
/// The crossing search accepts a point within 1 percent of `up`, as in ROOT.
const LEVEL_TOLERANCE: f64 = 0.01;

/// Signed area of the polygon through the points, positive counterclockwise.
fn area(points: &[Point]) -> f64 {
    let next = points.iter().cycle().skip(1);
    points
        .iter()
        .zip(next)
        .map(|(p, q)| 0.5 * (p.0 * q.1 - p.1 * q.0))
        .sum()
}

/// Whether the polygon through the points holds `centre` (ray crossing count).
fn encloses(points: &[Point], centre: Point) -> bool {
    let next = points.iter().cycle().skip(1);
    points
        .iter()
        .zip(next)
        .filter(|(p, q)| {
            (p.1 > centre.1) != (q.1 > centre.1)
                && centre.0 < (q.0 - p.0) * (centre.1 - p.1) / (q.1 - p.1) + p.0
        })
        .count()
        % 2
        == 1
}

/// Area of the polygon with `n` corners at equal angles, over that of its ellipse.
fn polygon_share(n: u32) -> f64 {
    let angle = 2.0 * PI / f64::from(n);
    angle.sin() / angle
}

#[test]
fn correlated_ellipses_have_the_right_level_area_and_centre() {
    for rho in [0.0, 0.9, 0.98, -0.99, 0.999] {
        let objective = move |p: &[f64]| {
            let (x, y) = (p[0] - 1.0, p[1] - 2.0);
            (x * x - 2.0 * rho * x * y + y * y) / (1.0 - rho * rho)
        };
        let minimum = MnMigrad::new()
            .add("x", 0.5, 0.1)
            .add("y", 1.5, 0.1)
            .minimize(&objective);
        let minimum = MnHesse::new().calculate(&objective, &minimum);
        assert!(minimum.is_valid(), "rho {rho}");
        let exact = PI * (1.0 - rho * rho).sqrt();

        for n in [8, 12, 20, 80] {
            let points = MnContours::new(&objective, &minimum).points(0, 1, n as usize);
            assert_eq!(points.len(), n as usize, "rho {rho}");
            for &(x, y) in &points {
                let rise = objective(&[x, y]) - minimum.fval();
                assert!(
                    (rise - 1.0).abs() < LEVEL_TOLERANCE,
                    "rho {rho}, {n} points: ({x}, {y}) rises by {rise}"
                );
            }
            assert!(encloses(&points, (1.0, 2.0)), "rho {rho}, {n} points");
            // No inscribed polygon beats equal angles. The excess is the level
            // tolerance: the area grows in proportion to the level. The deficit
            // is for 12 points, where some gaps are bisected and others are not.
            let share = area(&points) / exact;
            assert!(
                share < polygon_share(n) + 0.01 && share > polygon_share(n) - 0.15,
                "rho {rho}, {n} points: area share {share}"
            );
        }
    }
}

#[test]
fn hidden_parameters_are_refitted_at_each_point() {
    // The profile over z is x^2 + y^2 + xy up to a shift, while the slice at
    // the fitted z is narrower.
    let objective = |p: &[f64]| {
        let (x, y, z) = (p[0] - 1.0, p[1] - 2.0, p[2] - 3.0);
        x * x + y * y + x * y + 5.0 * (z - 2.0 * x + y).powi(2)
    };
    let minimum = MnMigrad::new()
        .add("x", 0.5, 0.1)
        .add("y", 0.5, 0.1)
        .add("z", 0.0, 0.1)
        .minimize(&objective);
    let minimum = MnHesse::new().calculate(&objective, &minimum);
    assert!(minimum.is_valid());

    let points = MnContours::new(&objective, &minimum).points(0, 1, 24);
    assert_eq!(points.len(), 24);
    for (x, y) in points {
        let (x, y) = (x - 1.0, y - 2.0);
        let rise = x * x + y * y + x * y;
        assert!(
            (rise - 1.0).abs() < LEVEL_TOLERANCE,
            "({x}, {y}) rises by {rise}"
        );
    }
}

/// Regression from Christoph Deil's minuit-checks (checks/profiles).
/// At fixed x and y the best z is x - 2y, so the profile is exactly x² + y².
#[test]
fn dense_contour_refines_chord_midpoints() {
    let objective = |p: &[f64]| {
        let (x, y, z) = (p[0], p[1], p[2]);
        x * x + y * y + (z - x + 2.0 * y).powi(2)
    };
    let minimum = MnMigrad::new()
        .add("x", 0.0, 0.1)
        .add("y", 0.0, 0.1)
        .add("z", 0.0, 0.1)
        .minimize(&objective);
    assert!(minimum.is_valid());

    let points = MnContours::new(&objective, &minimum).points(0, 1, 64);
    assert_eq!(points.len(), 64);
    for (i, &(x, y)) in points.iter().enumerate() {
        assert!(x.is_finite() && y.is_finite());
        assert!(!points[..i].contains(&(x, y)));
        // A 32-gon's chord midpoints miss by sin²(π/32) ≈ 0.0096, just inside
        // the 1% crossing tolerance. The correction is exact on a circle. The
        // largest miss measured here is 3.3e-16, and 0.001 separates the two.
        let error = (x * x + y * y - 1.0).abs();
        assert!(error <= 0.001, "point {i}: ({x}, {y}) misses by {error}");
    }
}

/// Distance modulus in a flat universe with constant dark energy, up to a constant.
fn distance_modulus(z: f64, omega_m: f64, w: f64) -> f64 {
    let inverse_rate = |z: f64| {
        let matter = omega_m * (1.0 + z).powi(3);
        let dark_energy = (1.0 - omega_m) * (1.0 + z).powf(3.0 * (1.0 + w));
        (matter + dark_energy).sqrt().recip()
    };
    // Simpson rule with 16 intervals.
    let sum: f64 = (0..=16_u32)
        .map(|k| {
            let weight = match k {
                0 | 16 => 1.0,
                k if k % 2 == 1 => 4.0,
                _ => 2.0,
            };
            weight * inverse_rate(z * f64::from(k) / 16.0)
        })
        .sum();
    5.0 * ((1.0 + z) * sum * z / 48.0).log10()
}

/// iminuit 2.33.0 polygon areas for the curved case: number of points, area.
const REFERENCE_AREAS: [(usize, f64); 4] = [
    (8, 0.011_579_933_066),
    (16, 0.013_348_339_215),
    (40, 0.013_905_109_772),
    (80, 0.014_027_262_867),
];

#[test]
fn curved_contour_visits_both_sides_and_matches_iminuit() {
    // Noise-free distances at 40 redshifts: a curved valley in (omega_m, w).
    let objective = |p: &[f64]| {
        (0..40_u32)
            .map(|i| {
                let z = 0.02 + 0.03 * f64::from(i);
                let model = distance_modulus(z, p[0], p[1]) + p[2];
                ((model - distance_modulus(z, 0.3, -1.0)) / 0.05).powi(2)
            })
            .sum()
    };
    let minimum = MnMigrad::new()
        .add_limited("omega_m", 0.25, 0.05, 0.0, 1.0)
        .add("w", -0.9, 0.1)
        .add("offset", 0.01, 0.02)
        .minimize(&objective);
    let minimum = MnHesse::new().calculate(&objective, &minimum);
    assert!(minimum.is_valid());

    // Polygon areas of `Minuit.mncontour` in iminuit 2.33.0 at the same level.
    // Both searches accept 1 percent in the level, so the areas agree to 1 percent.
    for (n, reference) in REFERENCE_AREAS {
        let points = MnContours::new(&objective, &minimum).points(0, 1, n);
        assert_eq!(points.len(), n);
        assert!(encloses(&points, (0.3, -1.0)), "{n} points: {points:?}");
        let ratio = area(&points) / reference;
        assert!((ratio - 1.0).abs() < 0.01, "{n} points: area ratio {ratio}");
    }
}

#[test]
fn trials_stay_inside_limits_that_touch_the_contour() {
    // The extremes are at 1 and -1. Search lines start inside the ellipse and
    // would step past limits this close.
    let limit = 1.001;
    let objective = |p: &[f64]| {
        assert!(p[0].abs() <= limit && p[1].abs() <= limit, "{p:?}");
        (p[0] * p[0] - 1.6 * p[0] * p[1] + p[1] * p[1]) / 0.36
    };
    let minimum = MnMigrad::new()
        .add_limited("x", 0.2, 0.1, -limit, limit)
        .add_limited("y", 0.1, 0.1, -limit, limit)
        .minimize(&objective);
    let minimum = MnHesse::new().calculate(&objective, &minimum);
    assert!(minimum.is_valid());

    let points = MnContours::new(&objective, &minimum).points(0, 1, 40);
    assert_eq!(points.len(), 40);
    for (x, y) in points {
        let rise = objective(&[x, y]) - minimum.fval();
        assert!(
            (rise - 1.0).abs() < LEVEL_TOLERANCE,
            "({x}, {y}) rises by {rise}"
        );
    }
}

/// The objective is `NaN` outside its limits. Rounding must not put a trial there.
#[test]
fn trials_stay_inside_limits_close_to_the_contour() {
    let (rho, centre) = (0.98, 0.137);
    for k in 1..=60 {
        let upper = centre + 1.0 + 0.0007 * f64::from(k);
        let lower = centre - 1.0 - 0.0011 * f64::from(k);
        let outside = Cell::new(0);
        let objective = |p: &[f64]| {
            if p.iter().any(|v| !(lower..=upper).contains(v)) {
                outside.set(outside.get() + 1);
                return f64::NAN;
            }
            let (x, y) = (p[0] - centre, p[1] - centre);
            (x * x - 2.0 * rho * x * y + y * y) / (1.0 - rho * rho)
        };
        let minimum = MnMigrad::new()
            .add_limited("x", centre + 0.2, 0.1, lower, upper)
            .add_limited("y", centre + 0.1, 0.1, lower, upper)
            .minimize(&objective);
        let minimum = MnHesse::new().calculate(&objective, &minimum);
        let points = MnContours::new(&objective, &minimum).points(0, 1, 40);
        assert_eq!(points.len(), 40, "limits {lower} and {upper}");
        assert_eq!(outside.get(), 0, "limits {lower} and {upper}");
    }
}

/// The result grows with the points found, not with the number requested.
#[test]
fn a_huge_request_returns_the_points_found() {
    let calls = Cell::new(0);
    let budget = Cell::new(usize::MAX);
    let objective = |p: &[f64]| {
        calls.set(calls.get() + 1);
        if calls.get() > budget.get() {
            return f64::NAN;
        }
        p[0] * p[0] + p[0] * p[1] + p[1] * p[1]
    };
    let minimum = MnMigrad::new()
        .add("x", 0.5, 0.1)
        .add("y", 0.5, 0.1)
        .minimize(&objective);
    let minimum = MnHesse::new().calculate(&objective, &minimum);
    calls.set(0);
    let extremes = MnContours::new(&objective, &minimum).points(0, 1, 4);
    assert_eq!(extremes.len(), 4);

    // The objective fails right after the four extremes.
    budget.set(calls.replace(0));
    let points = MnContours::new(&objective, &minimum).points(0, 1, usize::MAX);
    assert_eq!(points.len(), 4);
}

/// MINOS can end on a limit without a capped error. The sum of the fitted value and that
/// error must not round past the limit.
#[test]
fn extremes_on_a_limit_do_not_round_past_it() {
    for k in 0..60 {
        let centre = 0.137 * f64::from(k + 1);
        let lower = centre - 0.9 - 0.0002 * f64::from(k);
        let upper = centre + 0.9 + 0.0003 * f64::from(k);
        let outside = Cell::new(0);
        // Near its limits each term is one rounding step above the level, so MINOS
        // accepts its first trial there. The objective is NaN outside the limits.
        let term = |v: f64| {
            if !(lower..=upper).contains(&v) {
                outside.set(outside.get() + 1);
                f64::NAN
            } else if (v - centre).abs() < 0.8 {
                (v - centre).powi(2)
            } else {
                1.0 + f64::EPSILON
            }
        };
        let objective = |p: &[f64]| term(p[0]) + term(p[1]);
        let minimum = MnMigrad::new()
            .add_limited("x", centre, 0.1, lower, upper)
            .add_limited("y", centre, 0.1, lower, upper)
            .minimize(&objective);
        let minimum = MnHesse::new().calculate(&objective, &minimum);
        let points = MnContours::new(&objective, &minimum).points(0, 1, 4);
        assert_eq!(points.len(), 4, "limits {lower} and {upper}");
        assert_eq!(outside.get(), 0, "limits {lower} and {upper}");
    }
}

/// As in ROOT, the search ends at the first gap without a point.
#[test]
fn a_gap_without_a_point_ends_the_search() {
    // The objective jumps over the level between the right and the upper end.
    let objective = |p: &[f64]| {
        let jump = if p[0] + p[1] > 1.2 { 10.0 } else { 0.0 };
        p[0] * p[0] + p[1] * p[1] + jump
    };
    let minimum = MnMigrad::new()
        .add("x", 0.1, 0.1)
        .add("y", 0.1, 0.1)
        .minimize(&objective);
    let contours = MnContours::new(&objective, &minimum);
    let extremes = contours.contour(0, 1, 4);
    assert_eq!(extremes.points.len(), 4);
    let contour = contours.contour(0, 1, 8);
    // Rounding decides whether a smooth gap gets its point before the gap with the jump.
    let count = contour.points.len();
    assert!((4..8).contains(&count), "{count} points");
    // Both contours start from the same MINOS ends. The margin is far above rounding.
    for end in &extremes.points {
        let found = contour
            .points
            .iter()
            .any(|p| (p.0 - end.0).abs() < 1e-9 && (p.1 - end.1).abs() < 1e-9);
        assert!(found, "end {end:?} is missing");
    }
    assert!(contour.nfcn() > extremes.nfcn(), "it has to search");
}

/// The contour of a valley is a circle in the plane of `x` and the distance from the middle line,
/// so the angle on that circle gives the order of the points. The other parameters have their best
/// values on a curved surface, and do not change the contour.
#[test]
fn points_of_a_bent_valley_are_in_order() {
    use std::f64::consts::TAU;
    for others in [0, 1] {
        // The middle line rises by this many half thicknesses from its centre to its ends.
        for bend in [2.0, 3.0, 4.0, 6.0, 10.0, 15.0] {
            for (center, stiffness) in [(-0.38, 1.0), (-0.1, 73.0), (0.05, 11.0), (0.3, 1500.0)] {
                let rise = bend / f64::sqrt(stiffness);
                let off = |x: f64, y: f64| f64::sqrt(stiffness) * (y - rise * x * x);
                let valley = |p: &[f64]| {
                    let rest = p.get(2).map_or(0.0, |z| z - 0.5 * p[0] * p[0] - 0.3 * p[1]);
                    off(p[0], p[1]).powi(2) + (p[0] - center).powi(2) + 2.0 * rest * rest
                };
                let mut migrad = MnMigrad::new().add("x", 0.3, 0.1).add("y", 0.2, 0.1);
                if others == 1 {
                    migrad = migrad.add("z", 0.1, 0.1);
                }
                let minimum = migrad.minimize(&valley);
                // Migrad stops at an expected distance of 0.002 * 0.1 * `up` from the minimum, zero here.
                assert!(minimum.fval() < 2e-4, "{}", minimum.fval());
                let points = MnContours::new(&valley, &minimum).points(0, 1, 12);
                let name = format!("{others} others, bend {bend}, center {center}: {points:?}");
                assert_eq!(points.len(), 12, "{name}");
                let mut angles = Vec::new();
                for &(x, y) in &points {
                    let radius = off(x, y).hypot(x - center);
                    // The search accepts a point within 2 percent of the level. It counts from the
                    // fitted minimum, which can be 2e-4 higher than the exact one.
                    assert!((radius * radius - 1.0).abs() < 0.021, "{name}");
                    angles.push(off(x, y).atan2(x - center));
                }
                let next = angles.iter().cycle().skip(1);
                let steps: Vec<f64> = angles
                    .iter()
                    .zip(next)
                    .map(|(a, b)| (b - a).rem_euclid(TAU))
                    .collect();
                // The sum is a whole number of turns, up to the rounding of 12 angles, which is
                // about 1e-14. A wrong order adds at least one turn.
                let turned: f64 = steps.iter().sum();
                assert!((turned - TAU).abs() < 1e-6, "{name}");
                // Points on one side only would leave half a turn empty.
                let widest = steps.iter().copied().fold(0.0, f64::max);
                assert!(widest < 0.5 * TAU, "{name}");
            }
        }
    }
}

/// A contour that does not bend needs no walk around it, however close its points are. The
/// accuracy of the points must not look like a bend. The numbers of calls are those of 0.8.0.
#[test]
fn a_contour_without_a_bend_takes_no_extra_calls() {
    for (rho, expected) in [
        (0.0, [300, 900]),
        (0.5, [344, 944]),
        (-0.9, [344, 948]),
        (0.99, [378, 978]),
    ] {
        let objective = move |p: &[f64]| {
            let (x, y) = (p[0] - 1.0, p[1] - 2.0);
            (x * x - 2.0 * rho * x * y + y * y) / (1.0 - rho * rho)
        };
        let minimum = MnMigrad::new()
            .add("x", 0.5, 0.1)
            .add("y", 1.5, 0.1)
            .minimize(&objective);
        let contours = MnContours::new(&objective, &minimum);
        let calls = [100, 400].map(|n| {
            let contour = contours.contour(0, 1, n);
            assert_eq!(contour.points.len(), n, "rho {rho}");
            contour.nfcn()
        });
        assert_eq!(calls, expected, "rho {rho}");
    }
}

/// The walk around a bent contour takes the slope of the function from two points. Both must be
/// inside the limits, because the function can be undefined outside.
#[test]
fn the_slope_at_a_bent_contour_is_taken_inside_the_limits() {
    let mut walked = 0;
    for k in 0..200 {
        let center = 0.002 * f64::from(k) - 0.2;
        // The contour ends just inside one of these limits, by up to 2e-6 of its width.
        let margin = 2e-8 * f64::from(k + 1);
        let (lower, upper) = (center - 1.0 - margin, center + 1.0 + margin);
        let outside = Cell::new(0);
        let valley = |p: &[f64]| {
            if !(lower..=upper).contains(&p[0]) {
                outside.set(outside.get() + 1);
            }
            100.0 * (p[1] - 0.5 * p[0] * p[0]).powi(2) + (p[0] - center).powi(2)
        };
        let minimum = MnMigrad::new()
            .add_limited("x", center + 0.3, 0.1, lower, upper)
            .add("y", 0.2, 0.1)
            .minimize(&valley);
        let points = MnContours::new(&valley, &minimum).points(0, 1, 12);
        assert_eq!(outside.get(), 0, "limits {lower} and {upper}");
        // The walk only runs around a contour without a point on a limit. Without it, some of these
        // contours miss points. The contours with a point on a limit can have fewer points.
        if points.iter().all(|p| p.0 > lower && p.0 < upper) {
            assert_eq!(points.len(), 12, "limits {lower} and {upper}");
            walked += 1;
        }
    }
    assert!(walked > 0, "each contour has a point on a limit");
}

/// A lower minimum ends the search without a contour, in each refit of the walk. That includes the
/// refit at a sharp end, closer to the level.
#[test]
fn a_lower_minimum_in_any_refit_leaves_no_contour() {
    let calls = std::cell::RefCell::new(Vec::new());
    let lower_at = std::cell::Cell::new(usize::MAX);
    let valley = |p: &[f64]| {
        let mut calls = calls.borrow_mut();
        calls.push((p[0], p[1]));
        if calls.len() == lower_at.get() {
            return -1.0;
        }
        100.0 * (p[1] - p[0] * p[0]).powi(2) + (p[0] - 1.0).powi(2) + p[2] * p[2]
    };
    let minimum = MnMigrad::new()
        .add("x", 1.0, 0.1)
        .add("y", 1.0, 0.1)
        .add("z", 0.1, 0.1)
        .minimize(&valley);
    let points = |call| {
        lower_at.set(call);
        calls.borrow_mut().clear();
        MnContours::new(&valley, &minimum).points(0, 1, 12)
    };
    let contour = points(usize::MAX);
    assert_eq!(contour.len(), 12);
    // A refit keeps x and y, and takes more than 8 calls for z.
    let all = calls.take();
    // After a complete walk, the search looks for each point on its path, and the last point comes
    // last. A walk that fails leaves the 12 points as they are, and its last call is elsewhere. A
    // point is found to about 1e-6, and its neighbours are 0.8 away.
    let (last, end) = (contour[11], all[all.len() - 1]);
    let distance = (last.0 - end.0).hypot(last.1 - end.1);
    assert!(distance < 1e-3, "the walk ends {distance} from {last:?}");
    // For 12 points and three parameters ROOT allows 100 * (12 + 5) * (3 + 1) calls, so 6,800. The
    // walk can take twice as many on top, so 13,600, and must leave half of these. That makes at most
    // 13,600 of 20,400 calls in total. A walk that never ends stops at most one refit before the
    // limit, and makes the loop below very slow.
    let allowed = 2 * 100 * (12 + 5) * (3 + 1);
    assert!(all.len() < allowed, "{} calls", all.len());
    let mut refits = 0;
    let mut first = 1;
    for refit in all.chunk_by(|a, b| a == b) {
        if refit.len() > 8 {
            let found = points(first);
            assert!(found.is_empty(), "lower in call {first}: {found:?}");
            refits += 1;
        }
        first += refit.len();
    }
    assert!(refits > 100, "only {refits} refits");
}
