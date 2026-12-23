//! `MnContours`: 2D confidence contours.
//!
//! Computes points tracing a contour where `F(x, y) = Fmin + Up` in the
//! `(par_x, par_y)` plane, with every other parameter refitted.

pub mod contours_error;
mod crossing;

pub use contours_error::ContoursError;

use self::crossing::{CrossingError, CrossingFinder, Point};
use crate::error::{ParameterError, check_free};
use crate::fcn::FCN;
use crate::minimum::FunctionMinimum;
use crate::minos::MnMinos;
use crate::minos::minos_error::MinosError;
use crate::strategy::MnStrategy;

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
    /// contour counterclockwise, from the largest `par_x` value. Requests for
    /// fewer than four points return the four MINOS extremes.
    ///
    /// Returns an empty vector if the fit is invalid, if any MINOS side is invalid or capped at a
    /// parameter limit, or if a refit falls below the fitted minimum by more
    /// than 1 percent of the error definition. A capped interval can end below
    /// the contour level. Returns fewer points than requested if the search
    /// finds no further crossing or uses up its calls, as ROOT does.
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
    if [x_minos, y_minos]
        .into_iter()
        .any(|error| !error.is_valid() || error.at_lower_limit() || error.at_upper_limit())
    {
        return Vec::new();
    }
    let Some(extremes) = extremes(finder, x_minos, y_minos) else {
        return Vec::new();
    };
    let scale = (
        1.0 / (x_minos.upper_error() - x_minos.lower_error()),
        1.0 / (y_minos.upper_error() - y_minos.lower_error()),
    );

    // The caller's `npoints` has no upper bound, so the list grows with the points found.
    let mut points = extremes.to_vec();
    while points.len() < npoints {
        let Some((index, from, to)) = widest_gap(&points, scale) else {
            break;
        };
        match point_between(finder, from, to, scale) {
            Ok(point) => points.insert(index.saturating_add(1), point),
            Err(CrossingError::NewMinimum) => return Vec::new(),
            Err(CrossingError::CallLimit | CrossingError::NotFound) => break,
        }
    }

    // The search starts at the lowest x, as in ROOT. The result starts at the highest.
    let [_, _, right, _] = extremes;
    if let Some(start) = points.iter().position(|&point| point == right) {
        points.rotate_left(start);
    }
    points
}

/// The left, bottom, right and top ends of the contour.
///
/// The other parameter is refitted at each end. Its value at the minimum lies on
/// the contour only if the two parameters are not correlated.
fn extremes(
    finder: &mut CrossingFinder,
    x_minos: &MinosError,
    y_minos: &MinosError,
) -> Option<[Point; 4]> {
    let (x, y) = (x_minos.parameter(), y_minos.parameter());
    let left = finder.inside(x, x_minos.min() + x_minos.lower_error());
    let right = finder.inside(x, x_minos.min() + x_minos.upper_error());
    let bottom = finder.inside(y, y_minos.min() + y_minos.lower_error());
    let top = finder.inside(y, y_minos.min() + y_minos.upper_error());
    Some([
        (left, finder.refit_other(x_minos.lower(), (x, left), y)?),
        (finder.refit_other(y_minos.lower(), (y, bottom), x)?, bottom),
        (right, finder.refit_other(x_minos.upper(), (x, right), y)?),
        (finder.refit_other(y_minos.upper(), (y, top), x)?, top),
    ])
}

/// Neighbouring points with the largest scaled distance, and the index of the first.
///
/// The gap between the last and the first point wins a tie, then the first gap.
fn widest_gap(points: &[Point], scale: (f64, f64)) -> Option<(usize, Point, Point)> {
    let last = points.len().checked_sub(1)?;
    let closing = (last, *points.last()?, *points.first()?);
    let distance = |from: Point, to: Point| {
        ((from.0 - to.0) * scale.0).powi(2) + ((from.1 - to.1) * scale.1).powi(2)
    };
    let mut widest = closing;
    for (index, (&from, &to)) in points.iter().zip(points.iter().skip(1)).enumerate() {
        if distance(from, to) > distance(widest.1, widest.2) {
            widest = (index, from, to);
        }
    }
    Some(widest)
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
