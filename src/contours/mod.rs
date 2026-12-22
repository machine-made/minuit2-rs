//! `MnContours`: 2D confidence contours.
//!
//! Computes points tracing a contour where `F(x, y) = Fmin + Up` in the
//! `(par_x, par_y)` plane.
//!
//! Each added point after the four MINOS cardinal points uses a bracketed
//! ray solve. The solve runs at most 32 bracket-expansion profile MIGRAD runs
//! and 32 profile evaluations per added point.
//! One `points` call keeps profile MIGRAD count at or below
//! `100 * (npoints + 5) * (nvar + 1)`, as in ROOT `MnContours`.

/// Maximum ray bracket-expansion steps per added contour point.
const RAY_BRACKET_MAX_STEPS: usize = 32;
/// Maximum ray solve steps per added contour point.
const RAY_SOLVE_MAX_STEPS: usize = 32;

pub mod contours_error;

pub use contours_error::ContoursError;

use std::cell::Cell;
use std::collections::HashSet;

use crate::fcn::FCN;
use crate::migrad::MnMigrad;
use crate::minimum::FunctionMinimum;
use crate::minos::MnMinos;
use crate::minos::function_cross::add_parameter_to_builder;
use crate::minos::minos_error::MinosError;
use crate::strategy::MnStrategy;

type GapKey = (u64, u64, u64, u64);

fn gap_key(points: &[(f64, f64)], index: usize) -> GapKey {
    let next = (index + 1) % points.len();
    (
        points[index].0.to_bits(),
        points[index].1.to_bits(),
        points[next].0.to_bits(),
        points[next].1.to_bits(),
    )
}

fn largest_gap(
    points: &[(f64, f64)],
    horizontal_scale: f64,
    vertical_scale: f64,
    failed: &HashSet<GapKey>,
) -> Option<usize> {
    (0..points.len())
        .filter(|&i| !failed.contains(&gap_key(points, i)))
        .map(|i| {
            let next = (i + 1) % points.len();
            let dx = (points[next].0 - points[i].0) * horizontal_scale;
            let dy = (points[next].1 - points[i].1) * vertical_scale;
            (i, dx * dx + dy * dy)
        })
        .filter(|(_, distance)| distance.is_finite() && *distance > 0.0)
        .max_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| right.0.cmp(&left.0))
        })
        .map(|(index, _)| index)
}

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
    /// Requests at least four points, beginning with the MINOS cardinal points.
    /// Returns an empty vector if any MINOS side is invalid or capped at a
    /// parameter limit, or if a refinement midpoint is more than `1e-15` below
    /// the fitted minimum. A capped interval can end below the contour level.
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
        self.points_with_profile_budget(par_x, par_y, npoints).0
    }

    /// Compute contour points and count profile MIGRAD runs.
    #[expect(
        clippy::manual_midpoint,
        reason = "keeps the operation order of the ROOT reference"
    )]
    fn points_with_profile_budget(
        &self,
        par_x: usize,
        par_y: usize,
        npoints: usize,
    ) -> (Vec<(f64, f64)>, usize) {
        let npoints = npoints.max(4);
        let nvar = self.minimum.n_variable_params();
        let max_profile_migrad = 100 * (npoints + 5) * (nvar + 1);
        let profile_migrad_calls = Cell::new(0_usize);

        let up = self.minimum.up();
        let user_state = self.minimum.user_state();

        let (x_minos, y_minos) = self.minos_errors(par_x, par_y);

        if [&x_minos, &y_minos]
            .into_iter()
            .any(|error| !error.is_valid() || error.at_lower_limit() || error.at_upper_limit())
        {
            return (Vec::new(), profile_migrad_calls.get());
        }

        // 4 cardinal points from MINOS
        let x_val = user_state.parameter(par_x).value();
        let y_val = user_state.parameter(par_y).value();

        // Use each crossing state's values for both coordinates. A
        // cardinal point such as (x_up, y_val) is not on the contour:
        // with x at its MINOS tip the profile optimum over y is
        // generally not y_val. Nor is x_val + upper_error always the
        // crossing state's x: the MINOS error is
        // hesse_error * (1 + cross.value), and near a parameter limit
        // the crossing start is adjusted. The crossing state is the
        // point that lies on the profiled contour.
        let right = (
            x_minos.upper().state().parameter(par_x).value(),
            x_minos.upper().state().parameter(par_y).value(),
        );
        let top = (
            y_minos.upper().state().parameter(par_x).value(),
            y_minos.upper().state().parameter(par_y).value(),
        );
        let left = (
            x_minos.lower().state().parameter(par_x).value(),
            x_minos.lower().state().parameter(par_y).value(),
        );
        let bottom = (
            y_minos.lower().state().parameter(par_x).value(),
            y_minos.lower().state().parameter(par_y).value(),
        );

        // The 4 cardinal points on the contour boundary, in cyclic order.
        let mut pts = vec![right, top, left, bottom];

        if npoints <= 4 {
            return (pts, profile_migrad_calls.get());
        }

        // Scale factors for distance computation
        let horizontal_scale = if (right.0 - left.0).abs() > 1e-15 {
            1.0 / (right.0 - left.0)
        } else {
            1.0
        };
        let vertical_scale = if (top.1 - bottom.1).abs() > 1e-15 {
            1.0 / (top.1 - bottom.1)
        } else {
            1.0
        };

        // Add more points by bisecting largest gaps
        let remaining = npoints - 4;
        // Skip a gap after a failed solve, so the next attempt tries another gap.
        let mut failed_gaps = HashSet::new();
        for _ in 0..remaining {
            if pts.len() < 2 {
                break;
            }

            let Some(max_idx) = largest_gap(&pts, horizontal_scale, vertical_scale, &failed_gaps)
            else {
                break;
            };

            let j = (max_idx + 1) % pts.len();
            let mid_x = 0.5 * (pts[max_idx].0 + pts[j].0);
            let mid_y = 0.5 * (pts[max_idx].1 + pts[j].1);

            // Perpendicular direction from center
            let dx = pts[j].0 - pts[max_idx].0;
            let dy = pts[j].1 - pts[max_idx].1;
            // Normal to the gap segment, pointing outward from minimum
            let nx = -dy * horizontal_scale;
            let ny = dx * vertical_scale;
            let norm = (nx * nx + ny * ny).sqrt();
            if norm < 1e-15 {
                failed_gaps.insert(gap_key(&pts, max_idx));
                continue;
            }

            if self.midpoint_below_minimum(par_x, par_y, mid_x, mid_y) {
                return (Vec::new(), profile_migrad_calls.get());
            }

            let (new_x, new_y) = self.added_point(
                par_x,
                par_y,
                x_val,
                y_val,
                mid_x,
                mid_y,
                up,
                max_profile_migrad,
                &profile_migrad_calls,
            );
            if !new_x.is_finite() || !new_y.is_finite() {
                failed_gaps.insert(gap_key(&pts, max_idx));
                continue;
            }

            // Check it's a reasonable point
            let seg_dist =
                ((new_x - pts[max_idx].0).powi(2) + (new_y - pts[max_idx].1).powi(2)).sqrt();
            if seg_dist < 1e-10 {
                failed_gaps.insert(gap_key(&pts, max_idx));
                continue;
            }

            // Insert after max_idx
            pts.insert(max_idx + 1, (new_x, new_y));
        }

        (pts, profile_migrad_calls.get())
    }

    /// Compute full contour with MINOS errors for both axes.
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

        let (points, profile_migrad) = self.points_with_profile_budget(par_x, par_y, npoints);

        ContoursError {
            par_x,
            par_y,
            points,
            x_minos,
            y_minos,
            nfcn: profile_migrad,
        }
    }

    /// Return true when this midpoint is below the fitted minimum.
    fn midpoint_below_minimum(&self, par_x: usize, par_y: usize, mid_x: f64, mid_y: f64) -> bool {
        let user_state = self.minimum.user_state();
        let nparams = user_state.len();
        let mut pars: Vec<f64> = (0..nparams)
            .map(|i| user_state.parameter(i).value())
            .collect();
        pars[par_x] = mid_x;
        pars[par_y] = mid_y;
        let increment = self.fcn.value(&pars) - self.minimum.fval();
        increment < -1e-15
    }

    /// Contour point near a gap midpoint, on the profiled contour.
    ///
    /// Places the point along the ray from the centre through the
    /// midpoint at the scale whose profiled rise equals `up`, found by
    /// [`Self::ray_scale_on_level`]. Returns NaN coordinates when no
    /// point on that ray inside the fit limits reaches the level.
    #[expect(
        clippy::too_many_arguments,
        reason = "keeps the contour geometry arguments together"
    )]
    fn added_point(
        &self,
        par_x: usize,
        par_y: usize,
        x_val: f64,
        y_val: f64,
        mid_x: f64,
        mid_y: f64,
        up: f64,
        max_profile_migrad: usize,
        profile_migrad_calls: &Cell<usize>,
    ) -> (f64, f64) {
        if !up.is_finite()
            || up.is_sign_negative()
            || matches!(up.partial_cmp(&0.0), Some(std::cmp::Ordering::Equal))
        {
            return (f64::NAN, f64::NAN);
        }
        let dir_x = mid_x - x_val;
        let dir_y = mid_y - y_val;
        if matches!(dir_x.partial_cmp(&0.0), Some(std::cmp::Ordering::Equal))
            && matches!(dir_y.partial_cmp(&0.0), Some(std::cmp::Ordering::Equal))
        {
            return (f64::NAN, f64::NAN);
        }
        let s_max = self.ray_limit_scale(par_x, par_y, x_val, y_val, dir_x, dir_y);
        let scale = self.ray_scale_on_level(
            par_x,
            par_y,
            x_val,
            y_val,
            dir_x,
            dir_y,
            s_max,
            up,
            max_profile_migrad,
            profile_migrad_calls,
        );
        if scale.is_finite() {
            (x_val + dir_x * scale, y_val + dir_y * scale)
        } else {
            (f64::NAN, f64::NAN)
        }
    }

    /// Largest ray scale that stays inside both axes' fit limits.
    ///
    /// The ray starts at the minimum, which lies inside the limits, so
    /// every scale up to this bound keeps both coordinates inside. The
    /// bound is infinite for an axis without a limit in the ray direction.
    fn ray_limit_scale(
        &self,
        par_x: usize,
        par_y: usize,
        x_val: f64,
        y_val: f64,
        dir_x: f64,
        dir_y: f64,
    ) -> f64 {
        let user_state = self.minimum.user_state();
        let mut s_max = f64::INFINITY;
        for (centre, dir, par) in [(x_val, dir_x, par_x), (y_val, dir_y, par_y)] {
            let param = user_state.parameter(par);
            if dir > 0.0 && param.has_upper_limit() {
                s_max = s_max.min((param.upper_limit() - centre) / dir);
            } else if dir.is_sign_negative()
                && matches!(
                    dir.partial_cmp(&0.0),
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Greater)
                )
                && param.has_lower_limit()
            {
                s_max = s_max.min((param.lower_limit() - centre) / dir);
            }
        }
        s_max
    }

    /// Scale along the ray whose profiled rise equals `up` (bracketed solve).
    ///
    /// The profiled rise at scale 0 is 0. When the midpoint scale 1 is
    /// short of the level, the bracket end doubles (capped at the limit
    /// scale) until the rise passes `up`. Inside the bracket, false
    /// position steps alternate with bisection steps, so the bracket
    /// keeps shrinking on nonquadratic profiles where the fixed
    /// square-root iteration oscillates (for a quartic rise it cycles
    /// between half and twice the level). The first scale whose rise is
    /// within 0.1 percent of `up` wins. If the bracket closes first, the
    /// best evaluated scale wins when its rise is within 1 percent of
    /// `up`; otherwise there is no scale on the level inside the limits.
    #[expect(
        clippy::too_many_arguments,
        reason = "keeps the contour geometry arguments together"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "keeps the bracket formation and the bracketed solve together"
    )]
    fn ray_scale_on_level(
        &self,
        par_x: usize,
        par_y: usize,
        x_val: f64,
        y_val: f64,
        dir_x: f64,
        dir_y: f64,
        s_max: f64,
        up: f64,
        max_profile_migrad: usize,
        profile_migrad_calls: &Cell<usize>,
    ) -> f64 {
        fn strictly_inside(scale: f64, lo: f64, hi: f64) -> bool {
            matches!(scale.partial_cmp(&lo), Some(std::cmp::Ordering::Greater))
                && matches!(scale.partial_cmp(&hi), Some(std::cmp::Ordering::Less))
        }
        let tolerance = 1e-3 * up;
        let delta_at = |scale: f64| {
            self.profile_delta(
                par_x,
                par_y,
                x_val + dir_x * scale,
                y_val + dir_y * scale,
                max_profile_migrad,
                profile_migrad_calls,
            )
        };
        let s_mid = s_max.min(1.0);
        if !matches!(s_mid.partial_cmp(&0.0), Some(std::cmp::Ordering::Greater)) {
            return f64::NAN;
        }
        let first = delta_at(s_mid);
        if !first.is_finite() {
            return f64::NAN;
        }
        if (first - up).abs().partial_cmp(&tolerance) != Some(std::cmp::Ordering::Greater) {
            return s_mid;
        }
        let (mut lo, mut lo_delta, mut hi, mut hi_delta);
        if matches!(first.partial_cmp(&up), Some(std::cmp::Ordering::Less)) {
            lo = s_mid;
            lo_delta = first;
            hi = s_mid;
            hi_delta = first;
            let mut bracketed = false;
            for _ in 0..RAY_BRACKET_MAX_STEPS {
                let next = (hi * 2.0).min(s_max);
                if !matches!(next.partial_cmp(&hi), Some(std::cmp::Ordering::Greater)) {
                    return f64::NAN;
                }
                hi = next;
                let delta = delta_at(hi);
                if !delta.is_finite() {
                    return f64::NAN;
                }
                if (delta - up).abs().partial_cmp(&tolerance) != Some(std::cmp::Ordering::Greater) {
                    return hi;
                }
                if matches!(delta.partial_cmp(&up), Some(std::cmp::Ordering::Greater)) {
                    hi_delta = delta;
                    bracketed = true;
                    break;
                }
                lo = hi;
                lo_delta = delta;
            }
            if !bracketed {
                return f64::NAN;
            }
        } else {
            lo = 0.0;
            lo_delta = 0.0;
            hi = s_mid;
            hi_delta = first;
        }
        let mut best_scale = lo;
        let mut best_dev = f64::INFINITY;
        for (scale, delta) in [(lo, lo_delta), (hi, hi_delta)] {
            let dev = (delta - up).abs();
            if matches!(dev.partial_cmp(&best_dev), Some(std::cmp::Ordering::Less)) {
                best_dev = dev;
                best_scale = scale;
            }
        }
        for step in 0..RAY_SOLVE_MAX_STEPS {
            let eps = 1e-12 * (1.0 + hi);
            if !matches!(
                (hi - lo).partial_cmp(&eps),
                Some(std::cmp::Ordering::Greater)
            ) {
                break;
            }
            let mut scale = if step % 2 == 1 {
                lo.midpoint(hi)
            } else {
                let denom = hi_delta - lo_delta;
                if matches!(denom.partial_cmp(&0.0), Some(std::cmp::Ordering::Greater)) {
                    lo + (up - lo_delta) * (hi - lo) / denom
                } else {
                    lo.midpoint(hi)
                }
            };
            if !strictly_inside(scale, lo, hi) {
                scale = lo.midpoint(hi);
            }
            if !strictly_inside(scale, lo, hi) {
                break;
            }
            let mut delta = delta_at(scale);
            if !delta.is_finite() {
                scale = lo.midpoint(hi);
                delta = delta_at(scale);
                if !delta.is_finite() {
                    return f64::NAN;
                }
            }
            let dev = (delta - up).abs();
            if matches!(dev.partial_cmp(&best_dev), Some(std::cmp::Ordering::Less)) {
                best_dev = dev;
                best_scale = scale;
            }
            if dev.partial_cmp(&tolerance) != Some(std::cmp::Ordering::Greater) {
                return scale;
            }
            if matches!(delta.partial_cmp(&up), Some(std::cmp::Ordering::Less)) {
                lo = scale;
                lo_delta = delta;
            } else {
                hi = scale;
                hi_delta = delta;
            }
        }
        if best_dev.partial_cmp(&(0.01 * up)) == Some(std::cmp::Ordering::Greater) {
            f64::NAN
        } else {
            best_scale
        }
    }

    /// Profiled rise above the minimum with both contour axes fixed.
    ///
    /// Minimises every other parameter from the minimum values. Returns
    /// NaN when that refit is not valid.
    fn profile_delta(
        &self,
        par_x: usize,
        par_y: usize,
        x: f64,
        y: f64,
        max_profile_migrad: usize,
        profile_migrad_calls: &Cell<usize>,
    ) -> f64 {
        if profile_migrad_calls.get() >= max_profile_migrad {
            return f64::NAN;
        }
        profile_migrad_calls.set(profile_migrad_calls.get() + 1);
        let user_state = self.minimum.user_state();
        let nparams = user_state.len();
        let mut builder = MnMigrad::new()
            .with_strategy(self.strategy.strategy())
            .tolerance(0.05);
        for i in 0..nparams {
            let p = user_state.parameter(i);
            let val = if i == par_x {
                x
            } else if i == par_y {
                y
            } else {
                p.value()
            };
            builder = add_parameter_to_builder(builder, p, val);
            if i != par_x && i != par_y && p.is_fixed() && !p.is_const() {
                builder = builder.fix(i);
            }
        }
        builder = builder.fix(par_x).fix(par_y);
        let result = builder.minimize(self.fcn);
        if result.is_valid() {
            result.fval() - self.minimum.fval()
        } else {
            f64::NAN
        }
    }

    fn minos_errors(&self, par_x: usize, par_y: usize) -> (MinosError, MinosError) {
        let minos = MnMinos::new(self.fcn, self.minimum).with_strategy(self.strategy.strategy());

        (minos.minos_error(par_x), minos.minos_error(par_y))
    }
}

#[cfg(test)]
mod gap_tests {
    use super::{gap_key, largest_gap};
    use std::collections::HashSet;

    #[test]
    fn failed_largest_gap_moves_to_next_gap() {
        let points = [(0.0, 0.0), (3.0, 0.0), (3.0, 2.0), (0.0, 2.0)];
        let mut failed = HashSet::new();
        assert_eq!(largest_gap(&points, 1.0, 1.0, &failed), Some(0));
        failed.insert(gap_key(&points, 0));
        assert_eq!(largest_gap(&points, 1.0, 1.0, &failed), Some(2));
    }
}
