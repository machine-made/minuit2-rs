// SPDX-License-Identifier: LGPL-2.1-or-later
//! Walk along a bent contour, to put its points in order and to fill its gaps.
//!
//! A search at right angles to the line between two neighbours can end on the other side of a
//! narrow, bent contour. The point is on the level, but not between the two neighbours. The walk
//! goes around the contour in small steps instead. The direction of each step comes from the
//! gradient of the profile, so the two sides of a narrow contour cannot be mixed up: the contour
//! runs in opposite directions there.

use super::crossing::{CrossingError, CrossingFinder, Point};
use super::widest_gap;
use crate::minos::function_cross::RefitStart;
use std::f64::consts::{PI, TAU};

/// Largest change of direction in one step, in radians. A longer step is repeated with half the
/// length.
const MAX_TURN: f64 = 0.9;
/// Below this change of direction, the next step is twice as long.
const SMALL_TURN: f64 = 0.3;
/// Length of the first and of the longest step, in widths of the contour.
const FIRST_STEP: f64 = 0.01;
const MAX_STEP: f64 = 0.25;
/// The walk stops if a step gets shorter than this.
const MIN_STEP: f64 = 1e-7;
const MAX_STEPS: usize = 1000;
const MAX_CORRECTIONS: usize = 6;
/// Distance of a place from the level, in error definitions. The ends of a narrow contour are
/// sharp, so its direction there changes over a short distance.
const ON_LEVEL: f64 = 1e-6;
/// The same if other parameters are refitted. Such a refit is less exact.
const ON_LEVEL_REFITTED: f64 = 1e-3;
/// The walk can take this many times the call budget of the search. It takes about 40 steps.
const EXTRA_CALLS: usize = 2;
/// Two points at most this far apart are the same, in widths of the contour.
const SAME_LENGTH: f64 = 1e-3;
/// Largest angle between the contour at a point and the line to its neighbour, if both are surely in
/// order.
const CLEAR_TURN: f64 = 2.0;

/// Point of the contour with the direction in which the contour goes on, counterclockwise.
#[derive(Clone)]
struct Place {
    /// In widths of the contour.
    at: Point,
    /// Unit vector.
    direction: Point,
    /// Gradient of the profile, in error definitions per width of the contour.
    gradient: Point,
    /// Fit of the other parameters.
    fit: RefitStart,
}

/// Position on the walk: length from its start, in widths of the contour.
#[derive(Clone, Copy)]
struct Found {
    point: Point,
    length: f64,
}

fn minus(a: Point, b: Point) -> Point {
    (a.0 - b.0, a.1 - b.1)
}

fn along(a: Point, step: f64, direction: Point) -> Point {
    (a.0 + step * direction.0, a.1 + step * direction.1)
}

fn dot(a: Point, b: Point) -> f64 {
    a.0 * b.0 + a.1 * b.1
}

fn length(a: Point) -> f64 {
    a.0.hypot(a.1)
}

/// Angle from `a` to `b`, positive counterclockwise.
fn turn(a: Point, b: Point) -> f64 {
    (a.0 * b.1 - a.1 * b.0).atan2(dot(a, b))
}

/// Points of the contour in counterclockwise order from the first of `points`, with new ones up to
/// `npoints`.
///
/// Returns `None` if the walk does not come back to its start after one full turn. This is so if a
/// parameter limit cuts the contour.
pub(super) fn follow(
    finder: &mut CrossingFinder,
    points: &[Point],
    scale: Point,
    npoints: usize,
) -> Result<Option<Vec<Point>>, CrossingError> {
    finder.allow_more(EXTRA_CALLS);
    let mut walk = Walk {
        on_level: if finder.has_others() {
            ON_LEVEL_REFITTED
        } else {
            ON_LEVEL
        },
        finder,
        scale,
    };
    match walk.follow(points, npoints) {
        Ok(points) => Ok(Some(points)),
        Err(CrossingError::NotFound | CrossingError::CallLimit) => Ok(None),
        Err(CrossingError::NewMinimum) => Err(CrossingError::NewMinimum),
    }
}

struct Walk<'w, 'f> {
    finder: &'w mut CrossingFinder<'f>,
    scale: Point,
    /// Distance of a place from the level, in error definitions.
    on_level: f64,
}

impl Walk<'_, '_> {
    fn follow(&mut self, points: &[Point], npoints: usize) -> Result<Vec<Point>, CrossingError> {
        let first = *points.first().ok_or(CrossingError::NotFound)?;
        let from = self.finder.fitted();
        let start = self.near(self.scaled(first), &from, 1e-3)?;
        if points.len() >= npoints && self.are_in_order(points)? {
            return Ok(points.to_vec());
        }
        let path = self.around(start)?;
        let mut lengths = vec![0.0];
        let mut total = 0.0;
        for (a, b) in path.iter().zip(path.iter().skip(1)) {
            total += length(minus(b.at, a.at));
            lengths.push(total);
        }

        let mut found = vec![Found {
            point: first,
            length: 0.0,
        }];
        for &point in points.iter().skip(1) {
            match self.position(point, &path, &lengths) {
                Ok(length) => found.push(Found { point, length }),
                // The walk does not pass this point. The next loop finds others.
                Err(CrossingError::NotFound) => {}
                Err(error) => return Err(error),
            }
        }
        found.sort_by(|a, b| a.length.total_cmp(&b.length));
        // Two points this close cannot be told apart, and a new one is more useful.
        found.dedup_by(|b, a| b.length - a.length <= SAME_LENGTH);

        let mut closed: Vec<(Point, Point)> = Vec::new();
        while found.len() < npoints {
            let points: Vec<Point> = found.iter().map(|found| found.point).collect();
            let skip = |from, to| closed.contains(&(from, to));
            let Some((index, from, to)) = widest_gap(&points, self.scale, skip) else {
                break;
            };
            let begin = found.get(index).map_or(0.0, |found| found.length);
            let next = index.saturating_add(1);
            let end = found.get(next).map_or(total, |found| found.length);
            let middle = begin.midpoint(end);
            match self.between(middle, &path, &lengths) {
                Ok(point) => found.insert(
                    next,
                    Found {
                        point,
                        length: middle,
                    },
                ),
                Err(CrossingError::NotFound) => closed.push((from, to)),
                Err(CrossingError::CallLimit) => break,
                Err(error @ CrossingError::NewMinimum) => return Err(error),
            }
        }
        Ok(found.into_iter().map(|found| found.point).collect())
    }

    /// Whether the contour goes on from each point to the next, and around once.
    fn are_in_order(&mut self, points: &[Point]) -> Result<bool, CrossingError> {
        let mut places = Vec::with_capacity(points.len());
        for &point in points {
            let from = self.finder.fitted();
            places.push(self.look(self.scaled(point), &from)?.1);
        }
        let mut turned = 0.0;
        for (a, b) in places.iter().zip(places.iter().cycle().skip(1)) {
            let chord = minus(b.at, a.at);
            let (out, back) = (turn(a.direction, chord), turn(chord, b.direction));
            if out.abs().max(back.abs()) > CLEAR_TURN {
                return Ok(false);
            }
            turned += out + back;
        }
        Ok((turned - TAU).abs() < 0.1)
    }

    /// Walk once around the contour. The last place is the first one again.
    fn around(&mut self, start: Place) -> Result<Vec<Place>, CrossingError> {
        let on_level = self.on_level;
        let mut path = vec![start.clone()];
        let mut here = start.clone();
        let (mut step, mut bend, mut turned) = (FIRST_STEP, 0.0, 0.0);
        for _ in 0..MAX_STEPS {
            // A circle through this place with the bend of the last step.
            let half = (0.5 * bend * step).clamp(-0.5 * MAX_TURN, 0.5 * MAX_TURN);
            let (sin, cos) = half.sin_cos();
            let (x, y) = here.direction;
            let direction = (x * cos - y * sin, x * sin + y * cos);
            let next = match self.near(along(here.at, step, direction), &here.fit, step) {
                Ok(next) => Some(next),
                Err(CrossingError::NotFound) => None,
                Err(error @ (CrossingError::CallLimit | CrossingError::NewMinimum)) => {
                    return Err(error);
                }
            };
            let next = next.filter(|next| {
                let chord = minus(next.at, here.at);
                turn(here.direction, next.direction).abs() <= MAX_TURN
                    && turn(here.direction, chord).abs() <= MAX_TURN
                    && (0.5 * step..=2.0 * step).contains(&length(chord))
            });
            let Some(next) = next else {
                step *= 0.5;
                bend = 0.0;
                if self.on_level > ON_LEVEL {
                    // At a sharp end, only a start closer to the level has the right direction.
                    self.on_level = (0.1 * self.on_level).max(ON_LEVEL);
                    match self.near(here.at, &here.fit, step) {
                        Ok(closer) => {
                            turned += turn(here.direction, closer.direction);
                            here = closer;
                            // The start stays, because the walk ends there.
                            if path.len() > 1 {
                                path.pop();
                            }
                            path.push(here.clone());
                        }
                        Err(CrossingError::NotFound | CrossingError::CallLimit) => {}
                        Err(error @ CrossingError::NewMinimum) => return Err(error),
                    }
                }
                if step < MIN_STEP {
                    return Err(CrossingError::NotFound);
                }
                continue;
            };
            let chord = minus(next.at, here.at);
            let change = turn(here.direction, next.direction);
            if turned > PI {
                let back = minus(start.at, here.at);
                let part = dot(back, chord) / dot(chord, chord);
                let is_near = length(minus(back, along((0.0, 0.0), part, chord))) < length(chord);
                let last = turn(here.direction, start.direction);
                if (0.0..=1.0).contains(&part) && is_near && last.abs() <= MAX_TURN {
                    path.push(start);
                    let is_once = (turned + last - TAU).abs() < 0.1;
                    return is_once.then_some(path).ok_or(CrossingError::NotFound);
                }
            }
            turned += change;
            bend = change / length(chord);
            if change.abs() < SMALL_TURN {
                step = (2.0 * step).min(MAX_STEP);
            }
            here = next.clone();
            self.on_level = (10.0 * self.on_level).min(on_level);
            path.push(next);
        }
        Err(CrossingError::NotFound)
    }

    /// Length of the walk up to a point of the contour.
    fn position(
        &mut self,
        point: Point,
        path: &[Place],
        lengths: &[f64],
    ) -> Result<f64, CrossingError> {
        let at = self.scaled(point);
        let nearest = path
            .iter()
            .min_by(|a, b| length(minus(a.at, at)).total_cmp(&length(minus(b.at, at))))
            .ok_or(CrossingError::NotFound)?;
        let place = self.near(at, &nearest.fit, 1e-2)?;
        let at = place.at;
        let mut best = (f64::INFINITY, 0.0);
        for ((a, b), begin) in path.iter().zip(path.iter().skip(1)).zip(lengths) {
            let chord = minus(b.at, a.at);
            let part = (dot(minus(at, a.at), chord) / dot(chord, chord)).clamp(0.0, 1.0);
            let off = length(minus(at, along(a.at, part, chord)));
            if dot(place.direction, chord) > 0.0 && off < best.0 {
                best = (off, begin + part * length(chord));
            }
        }
        if best.0.is_finite() {
            Ok(best.1)
        } else {
            Err(CrossingError::NotFound)
        }
    }

    /// Point of the contour after a length of the walk.
    fn between(
        &mut self,
        middle: f64,
        path: &[Place],
        lengths: &[f64],
    ) -> Result<Point, CrossingError> {
        let after = lengths.partition_point(|&length| length <= middle);
        let before = after.saturating_sub(1);
        let (Some(a), Some(b), Some(begin)) =
            (path.get(before), path.get(after), lengths.get(before))
        else {
            return Err(CrossingError::NotFound);
        };
        let chord = length(minus(b.at, a.at));
        let t = (middle - begin) / chord;
        // Cubic curve through both places in their directions.
        let guess = |a: f64, b: f64, from: f64, to: f64| {
            let u = 1.0 - t;
            u * u * (1.0 + 2.0 * t) * a
                + t * t * (3.0 - 2.0 * t) * b
                + t * u * chord * (u * from - t * to)
        };
        let guess = (
            guess(a.at.0, b.at.0, a.direction.0, b.direction.0),
            guess(a.at.1, b.at.1, a.direction.1, b.direction.1),
        );
        let place = self.near(guess, &a.fit, chord)?;
        let is_same_side = turn(a.direction, place.direction).abs() <= 2.0 * MAX_TURN;
        let point = (place.at.0 / self.scale.0, place.at.1 / self.scale.1);
        is_same_side.then_some(point).ok_or(CrossingError::NotFound)
    }

    /// Point of the contour near `guess`, found along the gradient.
    fn near(
        &mut self,
        guess: Point,
        from: &RefitStart,
        reach: f64,
    ) -> Result<Place, CrossingError> {
        let mut at = guess;
        let mut fit = from.clone();
        for _ in 0..MAX_CORRECTIONS {
            let (excess, place) = self.look(at, &fit)?;
            if excess.abs() <= self.on_level {
                return Ok(place);
            }
            let slope = place.gradient;
            at = along(at, -excess / dot(slope, slope), slope);
            if length(minus(at, guess)) > reach || !(at.0.is_finite() && at.1.is_finite()) {
                return Err(CrossingError::NotFound);
            }
            fit = place.fit;
        }
        Err(CrossingError::NotFound)
    }

    /// Height above the level, and the direction of the contour, at a point.
    fn look(&mut self, at: Point, from: &RefitStart) -> Result<(f64, Place), CrossingError> {
        let point = self.unscaled(at);
        let (excess, base, fit) = self.finder.height(point, from, self.on_level)?;
        let (x, y) = self.finder.slope(point, base, &fit, self.scale)?;
        let size = x.hypot(y);
        if !(size.is_finite() && size > 0.0) {
            return Err(CrossingError::NotFound);
        }
        // The function falls towards the inside, which is on the left.
        let direction = (-y / size, x / size);
        let gradient = (x, y);
        Ok((
            excess,
            Place {
                at,
                direction,
                gradient,
                fit,
            },
        ))
    }

    fn scaled(&self, point: Point) -> Point {
        (point.0 * self.scale.0, point.1 * self.scale.1)
    }

    fn unscaled(&self, at: Point) -> Point {
        (at.0 / self.scale.0, at.1 / self.scale.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MnMigrad;
    use crate::fcn::FCN;
    use crate::minimum::FunctionMinimum;
    use crate::strategy::MnStrategy;

    /// The contour of this function is a circle with a radius of 1, half of its width.
    fn circle(p: &[f64]) -> f64 {
        p[0] * p[0] + p[1] * p[1]
    }

    fn fit(function: &dyn FCN) -> FunctionMinimum {
        MnMigrad::new()
            .add("x", 0.0, 0.5)
            .add("y", 0.0, 0.5)
            .minimize(function)
    }

    fn with_walk<T>(calls: usize, test: impl FnOnce(&mut Walk) -> T) -> T {
        let minimum = fit(&circle);
        let mut finder = CrossingFinder::new(&circle, &minimum, (0, 1), &MnStrategy::new(1), calls);
        test(&mut Walk {
            finder: &mut finder,
            scale: (0.5, 0.5),
            on_level: ON_LEVEL,
        })
    }

    /// Walk around the circle, with the length of the walk at each place.
    fn go_around(walk: &mut Walk) -> (Vec<Place>, Vec<f64>) {
        let from = walk.finder.fitted();
        let start = walk.near((0.5, 0.0), &from, 1e-3).unwrap();
        let path = walk.around(start).unwrap();
        let mut lengths = vec![0.0];
        for pair in path.windows(2) {
            lengths.push(lengths.last().unwrap() + length(minus(pair[1].at, pair[0].at)));
        }
        (path, lengths)
    }

    fn at_angles(degrees: &[f64]) -> Vec<Point> {
        degrees
            .iter()
            .map(|angle| (angle.to_radians().cos(), angle.to_radians().sin()))
            .collect()
    }

    #[test]
    fn a_walk_goes_once_around_a_circle() {
        with_walk(100_000, |walk| {
            let (path, _) = go_around(walk);
            let mut angle = 0.0;
            for (index, pair) in path.windows(2).enumerate() {
                assert!(
                    (length(pair[0].at) - 0.5).abs() <= ON_LEVEL,
                    "place {index}"
                );
                // The contour runs at right angles to the line from the centre.
                assert!(
                    dot(pair[0].at, pair[0].direction).abs() < 1e-6,
                    "place {index}"
                );
                let step = turn(pair[0].at, pair[1].at);
                assert!(step > 0.0 && step < MAX_TURN, "place {index}: {step}");
                angle += step;
            }
            assert!((angle - TAU).abs() < 1e-12, "{angle}");
            // Zero tolerance: a copy of the first place closes the path.
            assert_eq!(path.first().unwrap().at, path.last().unwrap().at);
            // The steps get longer from 0.01 to 0.16, and then the direction changes by more than
            // SMALL_TURN: 5 steps, and 19 for the rest of the circumference of pi.
            assert!(path.len() <= 25, "{} places", path.len());
            // A place takes 3 calls. With the bend of the last step, the next step ends on the circle at
            // once. Only the start and the first steps need more than one try.
            assert!(
                walk.finder.calls() <= 3 * (path.len() + 5),
                "{} calls",
                walk.finder.calls()
            );
        });
    }

    /// The length of the walk grows with the angle, and leads back to the same point.
    #[test]
    fn a_length_of_the_walk_stands_for_a_point() {
        with_walk(100_000, |walk| {
            let (path, lengths) = go_around(walk);
            for degrees in (3_u32..360).step_by(9) {
                let angle = f64::from(degrees).to_radians();
                let place = walk
                    .position((angle.cos(), angle.sin()), &path, &lengths)
                    .unwrap();
                // A chord of a circle with a radius of 0.5 is at most 0.5 percent shorter than its arc.
                assert!(
                    (0.995..1.000_001).contains(&(place / (0.5 * angle))),
                    "{degrees}: {place}"
                );
                let (x, y) = walk.between(place, &path, &lengths).unwrap();
                let back = turn((angle.cos(), angle.sin()), (x, y));
                // Both places between two others are good to the third order of the step of 0.32 radians.
                assert!(back.abs() < 0.32_f64.powi(3) / 32.0, "{degrees}: {back}");
                assert!((x.hypot(y) - 1.0).abs() <= 2.0 * ON_LEVEL, "{degrees}");
            }
        });
    }

    #[test]
    fn points_in_order_go_once_around() {
        with_walk(100_000, |walk| {
            for (degrees, expected) in [
                (vec![0.0, 90.0, 180.0, 270.0], true),
                (vec![0.0, 100.0, 200.0], true),
                (vec![0.0, 270.0, 180.0, 90.0], false),
                (vec![0.0, 180.0, 90.0, 270.0], false),
                (
                    vec![0.0, 90.0, 180.0, 270.0, 0.0, 90.0, 180.0, 270.0],
                    false,
                ),
                // The contour turns by 240 degrees from the first point to the second, so the order is
                // not clear.
                (vec![0.0, 240.0], false),
            ] {
                assert_eq!(
                    walk.are_in_order(&at_angles(&degrees)),
                    Ok(expected),
                    "{degrees:?}"
                );
            }
        });
    }

    /// The points that the search found stay, in order, and the new ones fill the widest gaps.
    #[test]
    fn follow_keeps_the_points_and_fills_the_gaps() {
        with_walk(100_000, |walk| {
            let points = at_angles(&[0.0, 180.0, 90.0, 270.0]);
            let result = walk.follow(&points, 8).unwrap();
            assert_eq!(result.len(), 8);
            for (index, &(x, y)) in result.iter().enumerate() {
                let angle = f64::from(u32::try_from(index).unwrap()) * PI / 4.0;
                // Halfway on the walk is not exactly halfway on the circle, as in the test above.
                assert!(
                    turn((angle.cos(), angle.sin()), (x, y)).abs() < 0.01,
                    "{index}: {x}, {y}"
                );
            }
            // Zero tolerance: these points are kept as they are.
            for point in points {
                assert!(result.contains(&point), "{point:?}");
            }
        });
    }

    #[test]
    fn two_equal_points_are_kept_once() {
        with_walk(100_000, |walk| {
            let points = at_angles(&[0.0, 120.0, 120.05, 240.0]);
            let result = walk.follow(&points, 6).unwrap();
            assert_eq!(result.len(), 6);
            // Zero tolerance: these points are kept as they are.
            assert!(result.contains(&points[1]) && !result.contains(&points[2]));
        });
    }

    #[test]
    fn a_place_is_not_looked_for_beyond_the_reach() {
        with_walk(100_000, |walk| {
            let from = walk.finder.fitted();
            for guess in [(0.6, 0.0), (0.4, 0.0)] {
                assert!(walk.near(guess, &from, 0.05).is_err());
                let place = walk.near(guess, &from, 0.2).unwrap().at;
                assert!(
                    (place.0 - 0.5).abs() <= ON_LEVEL && place.1.abs() < 1e-6,
                    "{place:?}"
                );
            }
            // There is no direction at the minimum itself.
            assert!(walk.near((0.0, 0.0), &from, 10.0).is_err());
        });
    }
}
