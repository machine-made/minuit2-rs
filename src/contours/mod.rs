// SPDX-License-Identifier: LGPL-2.1-or-later
//! `MnContours`: 2D confidence contours.
//!
//! Computes points tracing a contour where `F(x, y) = Fmin + Up` in the
//! `(par_x, par_y)` plane, with every other parameter refitted.

pub mod contours_error;
mod crossing;
mod follow;

pub use contours_error::ContoursError;

use self::crossing::{CrossingError, CrossingFinder, Point};
use crate::error::{ParameterError, check_free};
use crate::fcn::FCN;
use crate::minimum::FunctionMinimum;
use crate::minos::MnMinos;
use crate::minos::minos_error::MinosError;
use crate::strategy::MnStrategy;
use std::fmt;

/// Compute 2D confidence contours.
/// # Examples
///
/// ```
/// use minuit2::{MnMigrad, MnContours};
/// let f = |p: &[f64]| p[0] * p[0] + p[1] * p[1];
/// let minimum = MnMigrad::new().add("x", 0.1, 0.1).add("y", 0.1, 0.1).minimize(&f);
/// let points = MnContours::new(&f, &minimum).points(0, 1, 4);
/// assert_eq!(points.len(), 4);
/// ```
pub struct MnContours<'a> {
    fcn: &'a dyn FCN,
    minimum: &'a FunctionMinimum,
    strategy: MnStrategy,
}

impl fmt::Debug for MnContours<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MnContours")
            .field("minimum", &self.minimum)
            .field("strategy", &self.strategy)
            .finish_non_exhaustive()
    }
}

impl<'a> MnContours<'a> {
    /// Create a new contour calculator.
    pub fn new(fcn: &'a dyn FCN, minimum: &'a FunctionMinimum) -> Self {
        Self {
            fcn,
            minimum,
            strategy: MnStrategy::default(),
        }
    }

    /// Set strategy level.
    #[must_use]
    pub fn with_strategy(mut self, level: u32) -> Self {
        self.strategy = MnStrategy::new(level);
        self
    }

    /// Compute contour points for parameters `par_x` and `par_y`.
    ///
    /// Every other parameter is refitted at each point. The points follow the
    /// contour counterclockwise, from the largest `par_x` value. There are at
    /// least four: the MINOS extremes come first, and a request for fewer returns
    /// them all.
    ///
    /// A parameter limit can cut the contour. Two neighbouring points then lie on
    /// the limit, and the line between them is part of the boundary, as in ROOT.
    /// Each limit adds a point, so a request for four can return up to eight.
    /// Where two limits meet inside the contour, their corner is below the level
    /// and not a point of the result. A line through the points cuts it off. ROOT
    /// returns points there that are below the level.
    ///
    /// The search of ROOT can miss points of a narrow contour that bends, such as a curved valley,
    /// or give them in the wrong order. If the order is not clear, a walk around the contour sorts
    /// the points and adds the missing ones. The walk can take twice the calls that ROOT allows for
    /// the search. There is no walk if a parameter limit cuts the contour: a line through the
    /// points of a bent contour can then jump across it, as in ROOT.
    ///
    /// Returns an empty vector if the fit or any MINOS side is invalid, if one of
    /// the extremes is not found within the calls, or if a refit falls below the
    /// fitted minimum by more than 1 percent of the error definition.
    /// Returns fewer points than requested if the search finds no further
    /// crossing or uses up its calls, as ROOT does.
    /// # Examples
    ///
    /// ```
    /// use minuit2::{MnMigrad, MnContours};
    /// let f = |p: &[f64]| p[0] * p[0] + p[1] * p[1];
    /// let minimum = MnMigrad::new().add("x", 0.1, 0.1).add("y", 0.1, 0.1).minimize(&f);
    /// let points = MnContours::new(&f, &minimum).points(0, 1, 4);
    /// assert_eq!(points.len(), 4);
    /// ```
    ///
    /// # Panics
    /// Panics if either external parameter index is out of range.
    #[must_use]
    pub fn points(&self, par_x: usize, par_y: usize, npoints: usize) -> Vec<(f64, f64)> {
        self.contour(par_x, par_y, npoints).points
    }

    /// Compute full contour with MINOS errors for both axes.
    ///
    /// The points are those of [`Self::points`].
    /// # Examples
    ///
    /// ```
    /// use minuit2::{MnMigrad, MnContours};
    /// let f = |p: &[f64]| p[0] * p[0] + p[1] * p[1];
    /// let minimum = MnMigrad::new().add("x", 0.1, 0.1).add("y", 0.1, 0.1).minimize(&f);
    /// let result = MnContours::new(&f, &minimum).contour(0, 1, 4);
    /// assert_eq!(result.points.len(), 4);
    /// assert_eq!(result.xpar(), 0);
    /// ```
    ///
    /// # Panics
    /// Panics if either external parameter index is out of range.
    #[must_use]
    pub fn contour(&self, par_x: usize, par_y: usize, npoints: usize) -> ContoursError {
        let (x_minos, y_minos) = self.minos_errors(par_x, par_y);
        let npoints = npoints.max(4);
        let budget = npoints
            .saturating_add(5)
            .saturating_mul(100)
            .saturating_mul(self.minimum.n_variable_params().saturating_add(1));
        let mut finder = CrossingFinder::new(
            self.fcn,
            self.minimum,
            (par_x, par_y),
            &self.strategy,
            budget,
        );
        let points = trace(&mut finder, &x_minos, &y_minos, npoints);

        ContoursError {
            par_x,
            par_y,
            points,
            nfcn: x_minos
                .nfcn()
                .saturating_add(y_minos.nfcn())
                .saturating_add(finder.calls()),
            x_minos,
            y_minos,
        }
    }

    /// Compute the contour, or the reason why there is none to compute.
    ///
    /// The search itself can still fail. The result then has fewer points than requested.
    /// # Examples
    ///
    /// ```
    /// use minuit2::{MnContours, MnMigrad, ParameterError};
    /// let f = |p: &[f64]| p[0] * p[0] + p[1] * p[1];
    /// let minimum = MnMigrad::new().add("x", 0.1, 0.1).add("y", 0.1, 0.1).minimize(&f);
    /// let contours = MnContours::new(&f, &minimum);
    /// assert_eq!(contours.try_contour(0, 1, 8)?.points.len(), 8);
    /// assert_eq!(contours.try_contour(1, 1, 8).unwrap_err(), ParameterError::Repeated { index: 1 });
    /// # Ok::<(), ParameterError>(())
    /// ```
    ///
    /// # Errors
    /// Returns an error if a parameter does not exist or is fixed, or if both are the same.
    pub fn try_contour(
        &self,
        par_x: usize,
        par_y: usize,
        npoints: usize,
    ) -> Result<ContoursError, ParameterError> {
        check_free(self.minimum, par_x)?;
        check_free(self.minimum, par_y)?;
        if par_x == par_y {
            return Err(ParameterError::Repeated { index: par_x });
        }
        Ok(self.contour(par_x, par_y, npoints))
    }

    fn minos_errors(&self, par_x: usize, par_y: usize) -> (MinosError, MinosError) {
        let minos = MnMinos::new(self.fcn, self.minimum).with_strategy(self.strategy.strategy());

        (minos.minos_error(par_x), minos.minos_error(par_y))
    }
}

/// Trace the contour from the four MINOS extremes.
///
/// As in ROOT `MnContours`, each further point starts between the two
/// neighbours with the largest distance and searches at right angles to the
/// line that joins them. A search along rays from the minimum would fail on a
/// curved contour: a ray can meet the same side twice and miss the other.
fn trace(
    finder: &mut CrossingFinder,
    x_minos: &MinosError,
    y_minos: &MinosError,
    npoints: usize,
) -> Vec<Point> {
    if !(x_minos.is_valid() && y_minos.is_valid()) {
        return Vec::new();
    }
    let scale = (
        1.0 / (x_minos.upper_error() - x_minos.lower_error()),
        1.0 / (y_minos.upper_error() - y_minos.lower_error()),
    );
    // No contour without all four ends, whatever the reason.
    let Ok((extremes, right)) = extremes(finder, x_minos, y_minos, scale) else {
        return Vec::new();
    };

    // The caller's `npoints` has no upper bound, so the list grows with the points found.
    let mut points = extremes;
    // Gaps around a corner of two limits. The contour does not pass there.
    let mut corners: Vec<(Point, Point)> = Vec::new();
    // Points that may be on the wrong side of a bent contour, or that are missing.
    let mut is_bent = false;
    while points.len() < npoints {
        let Some((index, from, to)) = widest_gap(&points, scale, |from, to| {
            finder.along_limit(from, to) || corners.contains(&(from, to))
        }) else {
            break;
        };
        match point_between(finder, from, to, scale) {
            Ok(point) => {
                is_bent |= is_left_of(point, from, to, scale);
                points.insert(index.saturating_add(1), point);
            }
            Err(CrossingError::NewMinimum) => return Vec::new(),
            Err(CrossingError::NotFound) if finder.on_limit(from) && finder.on_limit(to) => {
                corners.push((from, to));
            }
            Err(CrossingError::CallLimit) => break,
            Err(CrossingError::NotFound) => {
                is_bent = true;
                break;
            }
        }
    }

    // The search starts at the lowest x, as in ROOT. The result starts at the highest.
    if let Some(start) = points.iter().position(|&point| point == right) {
        points.rotate_left(start);
    }
    if is_bent && !points.iter().any(|&point| finder.on_limit(point)) {
        match follow::follow(finder, &points, scale, npoints) {
            Ok(Some(ordered)) => return ordered,
            Ok(None) => {}
            Err(_) => return Vec::new(),
        }
    }
    points
}

/// The left, bottom, right and top ends of the contour, and the first of the right end.
///
/// The other parameter is refitted at each end. Its value at the minimum lies on
/// the contour only if the two parameters are not correlated. An end at a parameter
/// limit can have two points. All points are in counterclockwise order. An end without
/// a point is an error.
///
/// Two ends can be the same point, for example if the best fit is at a limit. That point
/// is in the list once.
fn extremes(
    finder: &mut CrossingFinder,
    x_minos: &MinosError,
    y_minos: &MinosError,
    scale: (f64, f64),
) -> Result<(Vec<Point>, Point), CrossingError> {
    let mut end = |minos: &MinosError, upper: bool| {
        let (error, crossing, capped) = if upper {
            (minos.upper_error(), minos.upper(), minos.at_upper_limit())
        } else {
            (minos.lower_error(), minos.lower(), minos.at_lower_limit())
        };
        let value = finder.inside(minos.parameter(), minos.min() + error);
        let points = finder.end(crossing, (minos.parameter(), value), capped)?;
        if points.is_empty() {
            return Err(CrossingError::NotFound);
        }
        Ok(points)
    };
    let mut left = end(x_minos, false)?;
    let right = end(x_minos, true)?;
    let bottom = end(y_minos, false)?;
    let mut top = end(y_minos, true)?;
    left.reverse();
    top.reverse();
    let start = *right.first().ok_or(CrossingError::NotFound)?;

    let mut points: Vec<Point> = Vec::with_capacity(8);
    for point in [left, bottom, right, top].concat() {
        match points.last_mut() {
            Some(last) if is_same(*last, point, scale) => {
                // A point at a limit has the exact value of the limit.
                if finder.on_limit(point) {
                    *last = point;
                }
            }
            _ => points.push(point),
        }
    }
    // The last end is next to the first.
    if let [first, .., last] = points.as_mut_slice()
        && is_same(*first, *last, scale)
    {
        if finder.on_limit(*last) {
            *first = *last;
        }
        points.pop();
    }
    // The first of the right end can be replaced by the copy at the limit.
    let start = points
        .iter()
        .copied()
        .find(|&point| is_same(point, start, scale))
        .unwrap_or(start);
    Ok((points, start))
}

/// Whether a point is clearly on the left of the line between two neighbours. The contour bends
/// inwards there.
///
/// Each point can be 2 percent of the error definition off the level, which is half a percent of
/// the width of the contour. So a point and the line can be 1 percent of the width off together,
/// and a smaller distance to the left does not show a bend.
fn is_left_of(point: Point, from: Point, to: Point, scale: (f64, f64)) -> bool {
    const ACCURACY: f64 = 0.01;
    let length = |a: Point| a.0.hypot(a.1);
    let of = |a: Point, b: Point| ((b.0 - a.0) * scale.0, (b.1 - a.1) * scale.1);
    let (line, side) = (of(from, to), of(from, point));
    line.0 * side.1 - line.1 * side.0 > ACCURACY * length(line)
}

/// Squared distance of two points, in widths of the contour.
fn distance(from: Point, to: Point, scale: (f64, f64)) -> f64 {
    ((from.0 - to.0) * scale.0).powi(2) + ((from.1 - to.1) * scale.1).powi(2)
}

/// Whether two ends are the same point, within the accuracy of the refits.
fn is_same(a: Point, b: Point, scale: (f64, f64)) -> bool {
    distance(a, b, scale) <= 1e-3_f64.powi(2)
}

/// Neighbouring points with the largest scaled distance, and the index of the first.
///
/// The gap between the last and the first point wins a tie, then the first gap.
/// A gap to `skip` has no point of the contour inside, such as two points on the
/// same parameter limit.
fn widest_gap(
    points: &[Point],
    scale: (f64, f64),
    skip: impl Fn(Point, Point) -> bool,
) -> Option<(usize, Point, Point)> {
    let last = points.len().checked_sub(1)?;
    let closing = (last, *points.last()?, *points.first()?);
    let neighbours = points.iter().zip(points.iter().skip(1)).enumerate();
    let mut widest: Option<(usize, Point, Point)> = None;
    for (index, from, to) in
        std::iter::once(closing).chain(neighbours.map(|(index, (&from, &to))| (index, from, to)))
    {
        let wider =
            widest.is_none_or(|(_, a, b)| distance(from, to, scale) > distance(a, b, scale));
        if wider && !skip(from, to) {
            widest = Some((index, from, to));
        }
    }
    widest
}

/// Search outward at right angles to the line between two neighbours.
///
/// The search starts halfway. If that fails, it starts closer to one of the two.
fn point_between(
    finder: &mut CrossingFinder,
    from: Point,
    to: Point,
    scale: (f64, f64),
) -> Result<Point, CrossingError> {
    let normal = (to.1 - from.1, from.0 - to.0);
    let length = (normal.0 * scale.0).abs().max((normal.1 * scale.1).abs());
    let direction = (normal.0 / length, normal.1 / length);
    let mut result = Err(CrossingError::NotFound);
    for weight in [0.5, 0.75, 0.25] {
        let start = (
            weight * from.0 + (1.0 - weight) * to.0,
            weight * from.1 + (1.0 - weight) * to.1,
        );
        result = finder.crossing(start, direction);
        if !matches!(result, Err(CrossingError::NotFound)) {
            break;
        }
    }
    result
}
