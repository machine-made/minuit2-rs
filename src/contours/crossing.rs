//! Crossing search along a line in the plane of two parameters.
//!
//! Every trial fixes both parameters and refits all others, so a crossing lies
//! on the contour of the profiled objective. The search follows the steps of
//! ROOT `MnFunctionCross` for two parameters, with two differences:
//!
//! - Trials and results stay inside the limits of both parameters.
//! - A start point that is already on the level is returned as it is.

use crate::fcn::FCN;
use crate::migrad::MnMigrad;
use crate::minimum::FunctionMinimum;
use crate::minos::function_cross::add_parameter_to_builder;
use crate::parabola::{MnParabola, MnParabolaPoint, from_3_points};
use crate::parameter::MinuitParameter;
use crate::strategy::MnStrategy;
use crate::user_parameter_state::MnUserParameterState;

/// Tolerance for the step and, scaled by the error definition, for the level.
const TOLERANCE: f64 = 0.01;
/// MIGRAD tolerance of each refit: half the MINOS default of 0.1.
const REFIT_TOLERANCE: f64 = 0.05;
/// Largest number of refits in one search.
const MAX_TRIALS: usize = 30;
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

/// One refit on the line.
#[derive(Debug, Clone, Copy)]
struct Trial {
    step: f64,
    /// Refitted objective above the contour level.
    excess: f64,
}

impl Trial {
    fn error(self) -> f64 {
        self.excess.abs()
    }

    fn slope_to(self, other: Self) -> f64 {
        (other.excess - self.excess) / (other.step - self.step)
    }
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
    strategy: u32,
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
            strategy: strategy.strategy().saturating_sub(1),
            max_calls,
            calls: 0,
        }
    }

    /// Objective calls used by all refits so far.
    pub(super) fn calls(&self) -> usize {
        self.calls
    }

    /// Fix one contour parameter at `value` and return the refitted value of `other`.
    pub(super) fn refit_other(&mut self, fixed: usize, value: f64, other: usize) -> Option<f64> {
        let start = external_values(self.minimum.user_state());
        let fit = self.refit(&start, &[(fixed, value)]).ok()?;
        Some(fit.user_state().parameter(other).value())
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
        let step = LineSearch {
            values: external_values(self.minimum.user_state()),
            finder: self,
            line: &line,
            trials: 0,
        }
        .run()?;
        Ok(line.at(line.feasible(step)))
    }

    /// Refit from `values`, with each parameter in `fixed` held at its given value.
    fn refit(
        &mut self,
        values: &[f64],
        fixed: &[(usize, f64)],
    ) -> Result<FunctionMinimum, CrossingError> {
        let remaining = self.max_calls.saturating_sub(self.calls);
        if remaining == 0 {
            return Err(CrossingError::CallLimit);
        }
        let state = self.minimum.user_state();
        let mut builder = MnMigrad::new()
            .with_strategy(self.strategy)
            .tolerance(REFIT_TOLERANCE)
            .max_fcn(remaining);
        for (i, &value) in values.iter().enumerate() {
            let parameter = state.parameter(i);
            let held = fixed.iter().find(|(index, _)| *index == i);
            let value = held.map_or(value, |&(_, value)| value);
            builder = add_parameter_to_builder(builder, parameter, value);
            if held.is_some() || (parameter.is_fixed() && !parameter.is_const()) {
                builder = builder.fix(i);
            }
        }
        let fit = builder.minimize(self.fcn);
        self.calls = self.calls.saturating_add(fit.nfcn());
        let up = self.minimum.up();
        if fit.fval() < self.minimum.fval() - TOLERANCE * up {
            return Err(CrossingError::NewMinimum);
        }
        if fit.reached_call_limit() {
            return Err(CrossingError::CallLimit);
        }
        if !fit.is_valid() || !fit.fval().is_finite() {
            return Err(CrossingError::NotFound);
        }
        Ok(fit)
    }
}

/// State of one search along a line.
struct LineSearch<'s, 'a> {
    finder: &'s mut CrossingFinder<'a>,
    line: &'s Line,
    /// Start values of the next refit: the result of the last one.
    values: Vec<f64>,
    trials: usize,
}

impl LineSearch<'_, '_> {
    fn run(mut self) -> Result<f64, CrossingError> {
        let up = self.finder.minimum.up();
        let tolerance = TOLERANCE * up;

        let first = self.trial(0.0)?;
        if self.line.last_step < TOLERANCE && first.excess < 0.0 {
            return Err(CrossingError::NotFound);
        }
        let mut older = Trial {
            step: first.step,
            excess: first.excess.max(-0.9 * up),
        };
        // ROOT returns an extrapolated step here. That step assumes a minimum at
        // step -1, so on a narrow contour it moves the point off the level.
        if older.error() < tolerance {
            return Ok(older.step);
        }
        // Exact for a parabola with its minimum at step -1.
        let step = (up / (older.excess + up)).sqrt() - 1.0;
        let mut newer = self.trial(step.clamp(-0.5, 1.0))?;

        loop {
            // The objective must rise along the line at the crossing.
            let mut advance = 0.0;
            while older.slope_to(newer) < 0.0 {
                advance += 0.2;
                older = newer;
                newer = self.trial(older.step + advance)?;
            }

            // Follow the straight line through two trials to the level.
            let step = newer.step - newer.excess / older.slope_to(newer);
            if step.is_nan() {
                return Err(CrossingError::NotFound);
            }
            let step_error = (step - older.step).abs().min((step - newer.step).abs());
            let level_error = older.error().min(newer.error());
            if step_error < step_tolerance(step) && level_error < tolerance {
                return Ok(step);
            }
            let lowest = older.step.min(newer.step) - 1.0;
            let highest = older.step.max(newer.step) + 1.0;
            let third = self.trial(step.max(lowest).min(highest))?;

            let below = [older, newer, third]
                .iter()
                .filter(|trial| trial.excess < 0.0)
                .count();
            if below == 1 || below == 2 {
                return self.between([older, newer, third], tolerance);
            }
            let third_is_best = third.error() <= older.error().min(newer.error());
            if !third_is_best && below == 0 {
                return Err(CrossingError::NotFound);
            }
            // Three trials below the level without progress: look again for
            // the rising side from the last two. Drop the worst one otherwise.
            if !third_is_best || older.error() >= newer.error() {
                older = newer;
            }
            newer = third;
        }
    }

    /// Converge with a parabola through three trials on both sides of the level.
    fn between(&mut self, mut trials: [Trial; 3], tolerance: f64) -> Result<f64, CrossingError> {
        let [a, b, c] = trials;
        let mut best = [a, b]
            .into_iter()
            .fold(c, |best, t| if t.error() < best.error() { t } else { best });
        loop {
            let [p1, p2, p3] = trials.map(|trial| MnParabolaPoint::new(trial.step, trial.excess));
            let (mut step, slope) =
                rising_root(&from_3_points(p1, p2, p3)).ok_or(CrossingError::NotFound)?;
            let step_tolerance = step_tolerance(step);
            if (step - best.step).abs() < step_tolerance && best.error() < tolerance {
                return Ok(step);
            }

            // The order by value gives the two trials next to the level and the odd one.
            trials.sort_by(|a, b| a.excess.total_cmp(&b.excess));
            let [low, middle, high] = trials;
            let (left, right, odd) = if middle.excess > 0.0 {
                (low, middle, high)
            } else {
                (middle, high, low)
            };
            // Pull toward the middle if one end of the bracket is far off.
            if left.error().max(right.error()) > 10.0 * odd.error() {
                step = step.midpoint(left.step.midpoint(right.step));
            }
            // Keep the next trial away from the ends of the bracket.
            let margin = (0.1 * step_tolerance).min(tolerance / slope);
            let (first, last) = (left.step + margin, right.step - margin);
            let next = if first > last {
                first.midpoint(last)
            } else {
                step.max(first).min(last)
            };
            best = self.trial(next)?;
            trials = [left, right, best];
        }
    }

    /// Refit at one step. A step past a limit moves onto the limit.
    fn trial(&mut self, step: f64) -> Result<Trial, CrossingError> {
        if self.trials >= MAX_TRIALS {
            return Err(CrossingError::NotFound);
        }
        self.trials += 1;
        let feasible = self.line.feasible(step);
        let point = self.line.at(feasible);
        let fixed = [(self.finder.x, point.0), (self.finder.y, point.1)];
        let fit = self.finder.refit(&self.values, &fixed)?;
        let minimum = self.finder.minimum;
        let excess = (fit.fval() - minimum.fval()) - minimum.up();
        if step > self.line.last_step && excess < 0.0 {
            return Err(CrossingError::NotFound);
        }
        self.values = external_values(fit.user_state());
        Ok(Trial {
            step: feasible,
            excess,
        })
    }
}

fn external_values(state: &MnUserParameterState) -> Vec<f64> {
    (0..state.len())
        .map(|i| state.parameter(i).value())
        .collect()
}

/// The step tolerance grows with steps longer than one.
fn step_tolerance(step: f64) -> f64 {
    TOLERANCE * step.abs().max(1.0)
}

/// Root of the parabola at which it rises, and the slope there.
fn rising_root(parabola: &MnParabola) -> Option<(f64, f64)> {
    let (a, b, c) = (parabola.a(), parabola.b(), parabola.c());
    let discriminant = b * b - 4.0 * a * c;
    if discriminant.is_nan() || discriminant <= 0.0 {
        return None;
    }
    let slope = discriminant.sqrt();
    // Both forms are the same root. Each avoids the cancellation of the other.
    let step = if b > 0.0 {
        -2.0 * c / (b + slope)
    } else {
        (slope - b) / (2.0 * a)
    };
    step.is_finite().then_some((step, slope))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root_of(a: f64, b: f64, c: f64) -> Option<(f64, f64)> {
        rising_root(&MnParabola::new(a, b, c))
    }

    #[test]
    fn rising_root_has_positive_slope() {
        // (s - 1)(s - 3) rises at 3. Its negative rises at 1.
        assert_eq!(root_of(1.0, -4.0, 3.0), Some((3.0, 2.0)));
        assert_eq!(root_of(-1.0, 4.0, -3.0), Some((1.0, 2.0)));
        // (s + 1)(s + 3) rises at -1.
        assert_eq!(root_of(1.0, 4.0, 3.0), Some((-1.0, 2.0)));
    }

    #[test]
    fn rising_root_of_a_straight_line() {
        assert_eq!(root_of(0.0, 2.0, -4.0), Some((2.0, 2.0)));
        assert_eq!(root_of(0.0, -2.0, 4.0), None);
        assert_eq!(root_of(0.0, 0.0, 4.0), None);
    }

    #[test]
    fn no_root_above_or_touching_the_level() {
        assert_eq!(root_of(1.0, 0.0, 1.0), None);
        assert_eq!(root_of(1.0, 0.0, 0.0), None);
        assert_eq!(root_of(f64::NAN, 1.0, 0.0), None);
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
}
