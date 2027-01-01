// SPDX-License-Identifier: LGPL-2.1-or-later
//! Crossing search along a line in the plane of two parameters.
//!
//! Every trial fixes both parameters and refits all others, so a crossing lies
//! on the contour of the profiled objective. The search follows the steps of
//! ROOT `MnFunctionCross` for two parameters, with three differences:
//!
//! - Trials and results stay inside the limits of both parameters.
//! - For a midpoint near the level we check a correction along the chord normal.
//! - The result is checked against the level. ROOT returns points that can be off it.

use crate::fcn::FCN;
use crate::minimum::FunctionMinimum;
use crate::minos::MnCross;
use crate::minos::function_cross::{self, RefitStart, external_values};
use crate::minos::search::{CrossingSearch, SearchError, TOLERANCE, Trial};
use crate::parameter::MinuitParameter;
use crate::strategy::MnStrategy;

/// MIGRAD tolerance of each refit: half the MINOS default of 0.1.
const REFIT_TOLERANCE: f64 = 0.05;
/// MIGRAD tolerance of the refits at the ends of both MINOS intervals.
const END_TOLERANCE: f64 = 0.1;
/// Largest distance of a point of the contour from the level, in units of the error definition.
const LEVEL_TOLERANCE: f64 = 0.02;
/// Largest step along the line when no parameter limit is closer.
const MAX_STEP: f64 = 100.0;

/// Point in the plane of the two contour parameters.
pub(super) type Point = (f64, f64);

/// Reason why a search returned no crossing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CrossingError {
    /// A refit went below the fitted minimum.
    NewMinimum,
    /// The objective call budget is used up.
    CallLimit,
    /// A refit failed, or the line does not reach the level.
    NotFound,
}

/// Search line, with the steps that keep both parameters inside their limits.
struct Line {
    start: Point,
    direction: Point,
    /// Lower and upper limits of both parameters, infinite where there is none.
    limits: [(f64, f64); 2],
    first_step: f64,
    last_step: f64,
}

impl Line {
    fn new(start: Point, direction: Point, x: &MinuitParameter, y: &MinuitParameter) -> Self {
        let mut line = Self {
            start,
            direction,
            limits: [x, y].map(limits),
            first_step: f64::NEG_INFINITY,
            last_step: MAX_STEP,
        };
        for ((lower, upper), start, direction) in [
            (line.limits[0], start.0, direction.0),
            (line.limits[1], start.1, direction.1),
        ] {
            if direction != 0.0 {
                let (a, b) = ((lower - start) / direction, (upper - start) / direction);
                line.first_step = line.first_step.max(a.min(b));
                line.last_step = line.last_step.min(a.max(b));
            }
        }
        line
    }

    /// Move a proposed step into the allowed range.
    fn feasible(&self, step: f64) -> f64 {
        step.max(self.first_step).min(self.last_step)
    }

    /// For a quadratic profile, scaling the radius from the minimum by
    /// sqrt(up / rise) puts the midpoint on the ellipse. Project that move
    /// onto the chord normal. On a circle this reaches the level exactly.
    /// A clipped chord need not have two ends on the ellipse.
    fn midpoint_step(&self, centre: Point, up: f64, excess: f64) -> f64 {
        if self
            .limits
            .iter()
            .any(|(lo, hi)| lo.is_finite() || hi.is_finite())
        {
            return 0.0;
        }
        let (dx, dy) = self.direction;
        let norm = dx.hypot(dy);
        let (nx, ny) = (dx / norm, dy / norm);
        let radius = (self.start.0 - centre.0) * nx + (self.start.1 - centre.1) * ny;
        let step = ((up / (up + excess)).sqrt() - 1.0) * radius / norm;
        if step.is_finite() { step } else { 0.0 }
    }

    /// Point at a step. Rounding can put a coordinate past its limit at the last step,
    /// so both are held at their limits.
    fn at(&self, step: f64) -> Point {
        let [x, y] = self.limits;
        (
            (self.start.0 + step * self.direction.0).max(x.0).min(x.1),
            (self.start.1 + step * self.direction.1).max(y.0).min(y.1),
        )
    }
}

fn limits(parameter: &MinuitParameter) -> (f64, f64) {
    let lower = parameter.has_lower_limit().then(|| parameter.lower_limit());
    let upper = parameter.has_upper_limit().then(|| parameter.upper_limit());
    (
        lower.unwrap_or(f64::NEG_INFINITY),
        upper.unwrap_or(f64::INFINITY),
    )
}

/// Finds contour crossings for one pair of parameters and counts objective calls.
pub(super) struct CrossingFinder<'a> {
    fcn: &'a dyn FCN,
    minimum: &'a FunctionMinimum,
    x: usize,
    y: usize,
    strategy: MnStrategy,
    max_calls: usize,
    calls: usize,
}

impl<'a> CrossingFinder<'a> {
    /// Use one strategy level below `strategy` for the refits, as MINOS does.
    pub(super) fn new(
        fcn: &'a dyn FCN,
        minimum: &'a FunctionMinimum,
        (x, y): (usize, usize),
        strategy: &MnStrategy,
        max_calls: usize,
    ) -> Self {
        Self {
            fcn,
            minimum,
            x,
            y,
            strategy: MnStrategy::new(strategy.strategy().saturating_sub(1)),
            max_calls,
            calls: 0,
        }
    }

    /// Objective calls used by all refits so far.
    pub(super) fn calls(&self) -> usize {
        self.calls
    }

    /// Hold a value of parameter `index` at its limits.
    ///
    /// The sum of a fitted value and a MINOS error can round past a limit.
    pub(super) fn inside(&self, index: usize, value: f64) -> f64 {
        let (lower, upper) = limits(self.minimum.user_state().parameter(index));
        value.max(lower).min(upper)
    }

    /// Whether both points lie on the same limit of a parameter.
    #[expect(clippy::float_cmp, reason = "points at a limit hold its exact value")]
    pub(super) fn along_limit(&self, from: Point, to: Point) -> bool {
        let state = self.minimum.user_state();
        let on = |index: usize, a: f64, b: f64| {
            let (lower, upper) = limits(state.parameter(index));
            a == b && (a == lower || a == upper)
        };
        on(self.x, from.0, to.0) || on(self.y, from.1, to.1)
    }

    /// Whether a point lies on a limit of one of the two parameters.
    #[expect(clippy::float_cmp, reason = "points at a limit hold its exact value")]
    pub(super) fn on_limit(&self, point: Point) -> bool {
        let state = self.minimum.user_state();
        let on = |index: usize, value: f64| {
            let (lower, upper) = limits(state.parameter(index));
            value == lower || value == upper
        };
        on(self.x, point.0) || on(self.y, point.1)
    }

    /// Points of the contour where parameter `fixed` is held at `value`, an end of its MINOS
    /// interval.
    ///
    /// An end on the contour level gives one point, at the refitted value of the other
    /// parameter. An interval that is `capped` by a limit can end below the level. The
    /// contour then follows the limit between two points, one on each side of that value.
    /// The first point is the one with the lower value of the other parameter. A contour that
    /// only touches the limit has one point there. There is no point if the refit ends off the
    /// level or if both searches fail.
    ///
    /// A lower minimum and a used up call budget are errors. The points found before belong to
    /// the old minimum, or the end would miss a point that exists.
    pub(super) fn end(
        &mut self,
        near: &MnCross,
        (fixed, value): (usize, f64),
        capped: bool,
    ) -> Result<Vec<Point>, CrossingError> {
        let other = if fixed == self.x { self.y } else { self.x };
        let point = |finder: &Self, free: f64| {
            if fixed == finder.x {
                (value, free)
            } else {
                (free, value)
            }
        };
        let Some(fit) = self.refit_end(near, (fixed, value), capped)? else {
            return Ok(Vec::new());
        };
        let centre = fit.user_state().parameter(other).value();
        // The refit gives the lowest value along the limit. If that value reaches the level,
        // there is nothing to look for on either side.
        let up = self.minimum.up();
        let below = self.minimum.fval() + up - fit.fval();
        if !capped || below <= 0.0 {
            return Ok(vec![point(self, centre)]);
        }
        // ROOT starts at this distance. It changes the number of calls, not the points.
        let reach = fit.user_state().parameter(other).error() * below / up;
        let mut points: Vec<Point> = Vec::with_capacity(2);
        for reach in [-reach, reach] {
            let direction = if fixed == self.x {
                (0.0, reach)
            } else {
                (reach, 0.0)
            };
            match self.crossing(point(self, centre), direction) {
                Ok(found) => points.push(found),
                Err(CrossingError::NotFound) => {}
                Err(error @ (CrossingError::NewMinimum | CrossingError::CallLimit)) => {
                    return Err(error);
                }
            }
        }
        // The contour only touches the limit if both points are the same.
        let same = 1e-4 * self.minimum.user_state().parameter(other).error();
        points.dedup_by(|b, a| (b.0 - a.0).abs() + (b.1 - a.1).abs() <= same);
        Ok(points)
    }

    /// Refit with one contour parameter at an end of its MINOS interval.
    ///
    /// The refit starts from the fitted minimum, as in ROOT. If it ends off the level, on
    /// another branch of a curved valley, the next one starts from the MINOS crossing `near`.
    /// There is no result if both end off the level. An end that is `capped` by a limit can
    /// be below it.
    fn refit_end(
        &mut self,
        near: &MnCross,
        end: (usize, f64),
        capped: bool,
    ) -> Result<Option<FunctionMinimum>, CrossingError> {
        let from_minimum = RefitStart::new(self.minimum);
        let from_crossing = from_minimum
            .clone()
            .without_covariance()
            .with_values(external_values(near.state()));
        for start in [from_minimum, from_crossing] {
            match self.refit(&start, &[end], END_TOLERANCE) {
                Ok(fit) => {
                    let up = self.minimum.up();
                    let excess = (fit.fval() - self.minimum.fval()) / up - 1.0;
                    if excess <= LEVEL_TOLERANCE && (capped || excess >= -LEVEL_TOLERANCE) {
                        return Ok(Some(fit));
                    }
                }
                Err(CrossingError::NotFound) => {}
                Err(error @ (CrossingError::NewMinimum | CrossingError::CallLimit)) => {
                    return Err(error);
                }
            }
        }
        Ok(None)
    }

    /// Find the point on the line through `start` where the refitted objective
    /// rises through the contour level.
    pub(super) fn crossing(
        &mut self,
        start: Point,
        direction: Point,
    ) -> Result<Point, CrossingError> {
        let state = self.minimum.user_state();
        let line = Line::new(
            start,
            direction,
            state.parameter(self.x),
            state.parameter(self.y),
        );
        let (x, y) = (self.x, self.y);
        let centre = (state.parameter(x).value(), state.parameter(y).value());
        let (fitted, up) = (self.minimum.fval(), self.minimum.up());
        // Each refit starts from the result of the last one.
        let mut from = RefitStart::new(self.minimum);
        let mut best = Trial {
            step: 0.0,
            excess: f64::INFINITY,
        };
        let mut trial = |step: f64, best: &mut Trial| {
            let feasible = line.feasible(step);
            let point = line.at(feasible);
            let fit = self.refit(&from, &[(x, point.0), (y, point.1)], REFIT_TOLERANCE)?;
            let excess = (fit.fval() - fitted) - up;
            let observed = Trial {
                step: feasible,
                excess,
            };
            if excess.abs() < best.excess.abs() {
                *best = observed;
            }
            if step > line.last_step && excess < 0.0 {
                return Err(CrossingError::NotFound);
            }
            from = RefitStart::new(&fit);
            Ok(observed)
        };
        let step = CrossingSearch::new(|step| trial(step, &mut best), up, None)
            .run()
            .map_err(|error| match error {
                SearchError::Refit(error) => error,
                SearchError::NotFound => CrossingError::NotFound,
            })?;
        // When the midpoint was close enough the search returned zero. Use
        // the final refit to check a correction instead of repeating that point.
        let correction = if step == 0.0 && best.step == 0.0 && best.excess.abs() < TOLERANCE * up {
            line.midpoint_step(centre, up, best.excess)
        } else {
            0.0
        };
        // The search returns an interpolated step. Where the profile is strongly curved, that step
        // can be off the level, but the last trials of the search are close to it.
        let is_on_level = |trial: Trial| trial.excess.abs() <= LEVEL_TOLERANCE * up;
        match trial(step + correction, &mut best) {
            Ok(_) if correction != 0.0 => Ok(line.at(best.step)),
            Ok(last) if is_on_level(last) => Ok(line.at(last.step)),
            // The level belongs to the old minimum, so no earlier trial is a contour point.
            Err(CrossingError::NewMinimum) => Err(CrossingError::NewMinimum),
            _ if is_on_level(best) => Ok(line.at(best.step)),
            _ => Err(CrossingError::NotFound),
        }
    }

    /// Add some more times the first call budget.
    pub(super) fn allow_more(&mut self, times: usize) {
        self.max_calls = self.max_calls.saturating_mul(times.saturating_add(1));
    }

    /// Whether each point needs a refit of other parameters.
    pub(super) fn has_others(&self) -> bool {
        self.minimum.n_variable_params() > 2
    }

    /// Fitted minimum as a start for refits.
    pub(super) fn fitted(&self) -> RefitStart {
        RefitStart::new(self.minimum)
    }

    /// Height of the profile above the contour level at a point, in error definitions, its value, and
    /// the refit there, exact enough to tell if the point is within `on_level` of the level.
    pub(super) fn height(
        &mut self,
        point: Point,
        from: &RefitStart,
        on_level: f64,
    ) -> Result<(f64, f64, RefitStart), CrossingError> {
        if (self.inside(self.x, point.0), self.inside(self.y, point.1)) != point {
            return Err(CrossingError::NotFound);
        }
        let held = [(self.x, point.0), (self.y, point.1)];
        let fit = self.refit(from, &held, REFIT_TOLERANCE * (on_level / 1e-3).min(1.0))?;
        let excess = (fit.fval() - self.minimum.fval()) / self.minimum.up() - 1.0;
        Ok((excess, fit.fval(), RefitStart::new(&fit)))
    }

    /// Gradient of the profile at a point, in error definitions per `1 / scale`.
    ///
    /// The other parameters stay at their refitted values. The refit has no slope along them, so
    /// the gradient of the objective is the gradient of the profile. `base` is the value at the
    /// point, so this takes two calls. Both stay inside the limits of the parameters.
    pub(super) fn slope(
        &mut self,
        point: Point,
        base: f64,
        fit: &RefitStart,
        scale: Point,
    ) -> Result<Point, CrossingError> {
        /// Far below the width of a contour. The square root of the machine accuracy, 1.5e-8, would be
        /// best for a one-sided difference, and this leaves room for noise in the function.
        const STEP: f64 = 1e-7;
        let state = self.minimum.user_state();
        let mut values = fit.values().to_vec();
        let mut slope = |index: usize, at: f64, scale: f64| {
            let mut value = |at: f64| {
                if self.calls >= self.max_calls {
                    return Err(CrossingError::CallLimit);
                }
                self.calls = self.calls.saturating_add(1);
                for (index, value) in [(self.x, point.0), (self.y, point.1), (index, at)] {
                    if let Some(place) = values.get_mut(index) {
                        *place = value;
                    }
                }
                Ok(self.fcn.value(&values))
            };
            // The contour is inside the limits and much wider than the step. So a step that would go
            // over one limit fits on the other side.
            let (lower, upper) = limits(state.parameter(index));
            let step = STEP / scale;
            let next = [at + step, at - step]
                .into_iter()
                .find(|next| (lower..=upper).contains(next))
                .ok_or(CrossingError::NotFound)?;
            let rise = value(next)? - base;
            Ok(rise / (self.minimum.up() * (next - at) * scale))
        };
        Ok((
            slope(self.x, point.0, scale.0)?,
            slope(self.y, point.1, scale.1)?,
        ))
    }

    /// Refit from `start`, with each parameter in `fixed` held at its given value.
    fn refit(
        &mut self,
        start: &RefitStart,
        fixed: &[(usize, f64)],
        tolerance: f64,
    ) -> Result<FunctionMinimum, CrossingError> {
        let remaining = self.max_calls.saturating_sub(self.calls);
        if remaining == 0 {
            return Err(CrossingError::CallLimit);
        }
        let (fit, calls) = function_cross::refit(
            self.fcn,
            self.minimum,
            start,
            fixed,
            &self.strategy,
            tolerance,
            remaining,
        );
        self.calls = self.calls.saturating_add(calls);
        let up = self.minimum.up();
        if fit.fval() < self.minimum.fval() - TOLERANCE * up {
            return Err(CrossingError::NewMinimum);
        }
        if fit.reached_call_limit() {
            return Err(CrossingError::CallLimit);
        }
        if !fit.has_converged() || !fit.fval().is_finite() {
            return Err(CrossingError::NotFound);
        }
        Ok(fit)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::{MnMigrad, MnMinos};

    /// Points of the contour of a circle at a lower limit of `x`, with at most `calls` calls.
    fn end_at_limit(limit: f64, calls: usize) -> Result<Vec<Point>, CrossingError> {
        let circle = |p: &[f64]| p[0].powi(2) + p[1].powi(2);
        let minimum = MnMigrad::new()
            .add_lower_limited("x", 0.0, 0.1, limit)
            .add("y", 0.0, 0.1)
            .minimize(&circle);
        let minos = MnMinos::new(&circle, &minimum).minos_error(0);
        CrossingFinder::new(&circle, &minimum, (0, 1), &MnStrategy::new(1), calls).end(
            minos.lower(),
            (0, limit),
            true,
        )
    }

    #[test]
    fn end_on_or_just_above_the_level_is_one_point() {
        // The lowest value at the limit is 0, 0.0025 and 0.015 above the level of 1.
        for limit in [-1.0, -1.00125, -1.0075] {
            let points = end_at_limit(limit, 1000).unwrap();
            assert_eq!(points.len(), 1, "{limit}: {points:?}");
            assert_eq!(points[0].0, limit);
            assert!(points[0].1.abs() < 0.1, "{limit}: {points:?}");
        }
    }

    #[test]
    fn end_below_the_level_starts_with_the_lower_value() {
        let points = end_at_limit(-0.5, 1000).unwrap();
        assert_eq!(points.len(), 2);
        assert!(points[0].1 < 0.0 && points[1].1 > 0.0, "{points:?}");
    }

    #[test]
    fn end_reports_a_used_up_call_budget() {
        // The refit at the limit and the first search fit in some of these budgets.
        let mut failed = 0;
        for calls in 0..200 {
            match end_at_limit(-0.5, calls) {
                Ok(points) => assert_eq!(points.len(), 2, "{calls} calls"),
                Err(error) => {
                    assert_eq!(error, CrossingError::CallLimit, "{calls} calls");
                    failed += 1;
                }
            }
        }
        assert!((1..200).contains(&failed), "{failed} budgets are too small");
    }

    #[test]
    fn no_refit_starts_without_calls() {
        let circle = |p: &[f64]| p[0].powi(2) + p[1].powi(2);
        let minimum = MnMigrad::new()
            .add("x", 0.0, 0.1)
            .add("y", 0.0, 0.1)
            .minimize(&circle);
        let mut finder = CrossingFinder::new(&circle, &minimum, (0, 1), &MnStrategy::new(1), 0);
        let found = finder.crossing((0.0, 0.0), (1.0, 1.0));
        assert_eq!(found, Err(CrossingError::CallLimit));
        assert_eq!(finder.calls(), 0);
    }

    /// The correction assumes a quadratic profile. This one is about nine times steeper at the
    /// level, so the corrected point lands further from the level than the start point.
    #[test]
    fn a_worse_correction_keeps_the_start_point() {
        let height = |x: f64, y: f64| 0.1 * (x * x + y * y) + 0.9 * x.powi(20);
        let tried = RefCell::new(Vec::new());
        let steep = |p: &[f64]| {
            tried.borrow_mut().push((p[0], p[1]));
            height(p[0], p[1])
        };
        let minimum = MnMigrad::new()
            .add("x", 0.0, 0.1)
            .add("y", 0.0, 0.1)
            .minimize(&steep);
        assert!(minimum.is_valid());
        let start = (1.000_25, 0.0);
        let miss = |point: Point| (height(point.0, point.1) - 1.0).abs();
        assert!(miss(start) > 0.0 && miss(start) < TOLERANCE);

        tried.borrow_mut().clear();
        let mut finder = CrossingFinder::new(&steep, &minimum, (0, 1), &MnStrategy::new(1), 1000);
        assert_eq!(finder.crossing(start, (1.0, 0.0)), Ok(start));
        // The corrected point was the last one tried, and it is worse.
        let corrected = *tried.borrow().last().unwrap();
        assert!(corrected.0 < start.0, "{corrected:?}");
        assert!(miss(corrected) > miss(start), "{corrected:?}");
    }

    #[test]
    fn line_stops_at_the_limits_of_both_parameters() {
        let x = MinuitParameter::with_limits(0, "x", 0.5, 0.1, 0.0, 1.0);
        let y = MinuitParameter::with_limits(1, "y", 0.5, 0.1, 0.0, 4.0);
        let line = Line::new((0.5, 1.0), (-1.0, 2.0), &x, &y);
        assert_eq!((line.first_step, line.last_step), (-0.5, 0.5));
        assert_eq!(line.at(line.feasible(7.0)), (0.0, 2.0));
        assert_eq!(line.at(line.feasible(-7.0)), (1.0, 0.0));
    }

    #[test]
    fn rounding_does_not_move_a_point_past_a_limit() {
        let upper = 0.596_619_611_760_608_1;
        let (start, direction) = (0.059_602_358_817_243_57, 1.192_047_176_344_871_7);
        let x = MinuitParameter::new(0, "x", 0.0, 0.1);
        let y = MinuitParameter::with_limits(1, "y", 0.5, 0.1, -upper, upper);
        let line = Line::new((0.0, start), (0.0, direction), &x, &y);
        assert!(start + line.last_step * direction > upper);
        assert_eq!(line.at(line.last_step), (0.0, upper));
        let line = Line::new((0.0, -start), (0.0, -direction), &x, &y);
        assert_eq!(line.at(line.last_step), (0.0, -upper));
    }

    #[test]
    fn line_without_limits_is_open_backward() {
        let free = MinuitParameter::new(0, "x", 0.5, 0.1);
        let line = Line::new((0.0, 0.0), (1.0, 0.0), &free, &free);
        assert_eq!(line.first_step, f64::NEG_INFINITY);
        assert_eq!(line.last_step, MAX_STEP);
    }

    /// A bowl with a width of 2 million. Its height above the level is 0 at (1e6, 0).
    fn wide_bowl(p: &[f64]) -> f64 {
        1e-12 * (p[0] * p[0] + 4.0 * p[1] * p[1])
    }

    /// The gradient of the bowl in error definitions, for a unit of one width of the contour.
    #[test]
    fn slope_of_a_wide_contour() {
        let minimum = MnMigrad::new()
            .add_upper_limited("x", 0.0, 1e5, 1e6)
            .add("y", 0.0, 1e5)
            .minimize(&wide_bowl);
        let mut finder =
            CrossingFinder::new(&wide_bowl, &minimum, (0, 1), &MnStrategy::new(1), 1000);
        let (scale, from) = ((0.5e-6, 1e-6), finder.fitted());
        // The first point is at the limit of `x`, so the step goes back there.
        for point in [(1e6, 0.0), (6e5, 4e5), (0.0, -5e5)] {
            let calls = finder.calls();
            let (x, y) = finder
                .slope(point, wide_bowl(&[point.0, point.1]), &from, scale)
                .unwrap();
            assert_eq!(finder.calls(), calls + 2);
            let expected = (2e-12 * point.0 / scale.0, 8e-12 * point.1 / scale.1);
            // The step is 1e-7 of a width, so the error is 1e-7 times the curvature of 8. The
            // rounding of the function adds 1e-16 / 1e-7.
            assert!(
                (x - expected.0).abs() < 1e-6,
                "{point:?}: {x}, {expected:?}"
            );
            assert!(
                (y - expected.1).abs() < 1e-6,
                "{point:?}: {y}, {expected:?}"
            );
        }
        // No calls are left for the last value.
        let calls = finder.calls();
        let mut finder = CrossingFinder::new(&wide_bowl, &minimum, (0, 1), &MnStrategy::new(1), 1);
        assert!(calls > 1);
        assert_eq!(
            finder.slope((0.0, 0.0), 0.0, &from, scale),
            Err(CrossingError::CallLimit)
        );
        assert_eq!(finder.calls(), 1);
        finder.allow_more(2);
        assert!(finder.slope((0.0, 0.0), 0.0, &from, scale).is_ok());
        assert_eq!(finder.calls(), 3);
        assert_eq!(
            finder.slope((0.0, 0.0), 0.0, &from, scale),
            Err(CrossingError::CallLimit)
        );
    }

    /// With the profile over `z`, the level is at x² + y² = 1, and the height is in error definitions.
    #[test]
    fn height_of_the_profile() {
        let fcn = |p: &[f64]| p[0].powi(2) + p[1].powi(2) + 3.0 * (p[2] - p[0]).powi(2) + 5.0;
        let start = || {
            MnMigrad::new()
                .add("x", 0.0, 0.1)
                .add_limited("y", 0.0, 0.1, -3.0, 3.0)
        };
        let minimum = start().add("z", 0.0, 0.1).minimize(&fcn);
        let mut finder = CrossingFinder::new(&fcn, &minimum, (0, 1), &MnStrategy::new(1), 1000);
        assert!(finder.has_others());
        let from = finder.fitted();
        let (excess, value, fit) = finder.height((1.0, 2.0), &from, 1e-6).unwrap();
        assert!((excess - 4.0).abs() <= 1e-6, "{excess}");
        assert!((value - 10.0).abs() <= 1e-6, "{value}");
        assert!((fit.values()[2] - 1.0).abs() < 1e-3, "{:?}", fit.values());
        // A point beyond a limit has no height.
        assert!(finder.height((0.0, 3.5), &from, 1e-6).is_err());

        let circle = |p: &[f64]| p[0].powi(2) + p[1].powi(2);
        let minimum = start().minimize(&circle);
        let finder = CrossingFinder::new(&circle, &minimum, (0, 1), &MnStrategy::new(1), 1000);
        assert!(!finder.has_others());
    }
}
