// SPDX-License-Identifier: LGPL-2.1-or-later
//! Search for the step at which a profile rises through its target level.
//!
//! MINOS and the contours share this search. It follows the steps of ROOT
//! `MnFunctionCross`: step out from the start, follow a straight line, then
//! converge with parabolas that keep one trial on each side of the level.

use crate::parabola::{MnParabola, MnParabolaPoint, from_3_points};

/// Tolerance for the step and, scaled by the error definition, for the level.
pub(crate) const TOLERANCE: f64 = 0.01;
/// Largest number of refits in one search.
const MAX_TRIALS: usize = 30;

/// One refit on the search line.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Trial {
    /// Step of the refit. It can be shorter than the requested step at a limit.
    pub(crate) step: f64,
    /// Refitted objective above the target level.
    pub(crate) excess: f64,
}

impl Trial {
    fn error(self) -> f64 {
        self.excess.abs()
    }

    fn slope_to(self, other: Self) -> f64 {
        (other.excess - self.excess) / (other.step - self.step)
    }
}

/// Reason why a search ended without a crossing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SearchError<E> {
    /// A refit ended the search.
    Refit(E),
    /// The profile did not rise through the level where the search looked.
    NotFound,
}

/// State of one search.
pub(crate) struct CrossingSearch<F> {
    refit: F,
    up: f64,
    minimum_step: Option<f64>,
    trials: usize,
}

impl<E, F: FnMut(f64) -> Result<Trial, E>> CrossingSearch<F> {
    /// Search with `refit`, which evaluates the profile at a step, for the rise `up`.
    ///
    /// Pass the step of the fitted minimum if it lies on the search line.
    pub(crate) fn new(refit: F, up: f64, minimum_step: Option<f64>) -> Self {
        Self {
            refit,
            up,
            minimum_step,
            trials: 0,
        }
    }

    /// Start at step zero and return the step of the crossing.
    pub(crate) fn run(mut self) -> Result<f64, SearchError<E>> {
        let tolerance = TOLERANCE * self.up;
        let first = self.trial(0.0)?;
        let mut older = Trial {
            step: first.step,
            excess: first.excess.max(-0.9 * self.up),
        };
        // Exact for a parabola with its minimum at step -1.
        let scale = (self.up / (older.excess + self.up)).sqrt();
        let stretch = |factor: f64| older.step + factor * (1.0 + older.step);
        if older.error() < tolerance {
            // Off the minimum, ROOT's extrapolated step can move a point of a
            // narrow contour far off the level.
            return Ok(self
                .minimum_step
                .map_or(older.step, |_| stretch(scale - 1.0)));
        }
        let mut newer = self.trial(stretch((scale - 1.0).clamp(-0.5, 1.0)))?;
        if older.excess > tolerance
            && newer.excess > tolerance
            && let Some(inside) = self.minimum_step.filter(|&step| step < newer.step)
        {
            return self.back_off(inside, newer);
        }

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
                return Err(SearchError::NotFound);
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
                return Err(SearchError::NotFound);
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
    fn between(&mut self, mut trials: [Trial; 3], tolerance: f64) -> Result<f64, SearchError<E>> {
        let [a, b, c] = trials;
        let mut best = [a, b]
            .into_iter()
            .fold(c, |best, t| if t.error() < best.error() { t } else { best });
        loop {
            let [p1, p2, p3] = trials.map(|trial| MnParabolaPoint::new(trial.step, trial.excess));
            let (mut step, slope) =
                rising_root(&from_3_points(p1, p2, p3)).ok_or(SearchError::NotFound)?;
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

    /// Recover from two trials beyond the level on a steep profile.
    ///
    /// The fitted minimum is the inner end of the bracket.
    fn back_off(&mut self, minimum_step: f64, beyond: Trial) -> Result<f64, SearchError<E>> {
        let mut inner = Trial {
            step: minimum_step,
            excess: -self.up,
        };
        let mut outer = beyond;
        loop {
            let fraction = inner.excess / (inner.excess - outer.excess);
            let step = if (0.2..=0.8).contains(&fraction) {
                inner.step + fraction * (outer.step - inner.step)
            } else {
                inner.step.midpoint(outer.step)
            };
            let trial = self.trial(step)?;
            if trial.error() < 0.1 * TOLERANCE * self.up {
                return Ok(trial.step);
            }
            if trial.excess < 0.0 {
                inner = trial;
            } else {
                outer = trial;
            }
        }
    }

    fn trial(&mut self, step: f64) -> Result<Trial, SearchError<E>> {
        if self.trials >= MAX_TRIALS {
            return Err(SearchError::NotFound);
        }
        self.trials = self.trials.saturating_add(1);
        (self.refit)(step).map_err(SearchError::Refit)
    }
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

    /// The tests use small integers, for which every step is exact.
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

    /// Run a search on a profile given as height above the minimum, with `up` = 1.
    fn search(
        profile: impl Fn(f64) -> f64,
        minimum_step: Option<f64>,
    ) -> Result<f64, SearchError<()>> {
        let refit = |step| {
            Ok(Trial {
                step,
                excess: profile(step) - 1.0,
            })
        };
        CrossingSearch::new(refit, 1.0, minimum_step).run()
    }

    #[test]
    fn finds_the_rising_crossing_of_smooth_profiles() {
        // Flat, steep, offset and falling at the start.
        type Profile = fn(f64) -> f64;
        let profiles: [(Profile, f64); 5] = [
            (|s| (s + 1.0).powi(2), 0.0),
            (|s| (s + 1.0).powi(2) / 9.0, 2.0),
            (|s| (s + 1.0).powi(4) / 16.0, 1.0),
            (|s| (s + 1.0).exp() - 1.0, 2.0_f64.ln() - 1.0),
            (|s| (s - 2.0).powi(2) / 2.0, 2.0 + 2.0_f64.sqrt()),
        ];
        for (index, (profile, expected)) in profiles.into_iter().enumerate() {
            let step = search(profile, None).expect("the profile crosses the level");
            // The search accepts a step within `TOLERANCE` of its last trial.
            assert!(
                (step - expected).abs() < TOLERANCE,
                "profile {index}: {step}"
            );
        }
    }

    #[test]
    fn known_minimum_rescues_a_steep_profile() {
        let quartic = |s: f64| 1e6 * (s + 1.0).powi(4);
        let step = search(quartic, Some(-1.0)).expect("the bracket holds the crossing");
        // The bracket ends at a tenth of `TOLERANCE` in the level.
        assert!((quartic(step) - 1.0).abs() < 0.1 * TOLERANCE);
    }

    #[test]
    fn saturating_profile_has_no_crossing() {
        let saturating = |s: f64| 0.5 * (1.0 - (-(s + 1.0).powi(2)).exp());
        assert_eq!(search(saturating, Some(-1.0)), Err(SearchError::NotFound));
    }

    #[test]
    fn failed_refit_ends_the_search() {
        let search = CrossingSearch::new(|_| Err::<Trial, _>("failed"), 1.0, None);
        assert_eq!(search.run(), Err(SearchError::Refit("failed")));
    }
}
