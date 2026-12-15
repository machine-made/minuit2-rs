//! `MnContours`: 2D confidence contours.
//!
//! Computes points tracing a contour where `F(x, y) = Fmin + Up` in the
//! `(par_x, par_y)` plane.

pub mod contours_error;

pub use contours_error::ContoursError;

use crate::fcn::FCN;
use crate::migrad::MnMigrad;
use crate::minimum::FunctionMinimum;
use crate::minos::MnMinos;
use crate::minos::function_cross::add_parameter_to_builder;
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
    /// Requests at least four points, beginning with the MINOS cardinal points.
    /// Returns an empty vector if either axis has invalid MINOS errors.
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
    #[expect(
        clippy::manual_midpoint,
        reason = "keeps the operation order of the ROOT reference"
    )]
    #[expect(
        clippy::no_effect_underscore_binding,
        reason = "retains the reference call budget calculation"
    )]
    pub fn points(&self, par_x: usize, par_y: usize, npoints: usize) -> Vec<(f64, f64)> {
        let npoints = npoints.max(4);
        let nvar = self.minimum.n_variable_params();
        let _maxcalls = 100 * (npoints + 5) * (nvar + 1);

        let up = self.minimum.up();
        let user_state = self.minimum.user_state();

        let (x_minos, y_minos) = self.minos_errors(par_x, par_y);

        if !x_minos.is_valid() || !y_minos.is_valid() {
            return Vec::new();
        }

        // 4 cardinal points from MINOS
        let x_val = user_state.parameter(par_x).value();
        let y_val = user_state.parameter(par_y).value();

        // The MINOS crossings also carry the profiled value of the other
        // axis at the crossing. A cardinal point such as (x_up, y_val) is
        // not on the contour: with x at its MINOS tip the profile optimum
        // over y is generally not y_val. Use the crossing states so every
        // cardinal point lies on the profiled contour.
        let x_up = x_val + x_minos.upper_error();
        let x_lo = x_val + x_minos.lower_error(); // lower_error is negative
        let y_up = y_val + y_minos.upper_error();
        let y_lo = y_val + y_minos.lower_error();
        let y_at_x_up = x_minos.upper().state().parameter(par_y).value();
        let y_at_x_lo = x_minos.lower().state().parameter(par_y).value();
        let x_at_y_up = y_minos.upper().state().parameter(par_x).value();
        let x_at_y_lo = y_minos.lower().state().parameter(par_x).value();

        // The 4 cardinal points on the contour boundary, in cyclic order.
        let mut pts = vec![
            (x_up, y_at_x_up), // right
            (x_at_y_up, y_up), // top
            (x_lo, y_at_x_lo), // left
            (x_at_y_lo, y_lo), // bottom
        ];

        if npoints <= 4 {
            return pts;
        }

        // Scale factors for distance computation
        let horizontal_scale = if (x_up - x_lo).abs() > 1e-15 {
            1.0 / (x_up - x_lo)
        } else {
            1.0
        };
        let vertical_scale = if (y_up - y_lo).abs() > 1e-15 {
            1.0 / (y_up - y_lo)
        } else {
            1.0
        };

        // Add more points by bisecting largest gaps
        let remaining = npoints - 4;
        for _ in 0..remaining {
            if pts.len() < 2 {
                break;
            }

            // Find largest gap (in scaled distance)
            let mut max_dist = 0.0_f64;
            let mut max_idx = 0;
            for i in 0..pts.len() {
                let j = (i + 1) % pts.len();
                let dx = (pts[j].0 - pts[i].0) * horizontal_scale;
                let dy = (pts[j].1 - pts[i].1) * vertical_scale;
                let dist = (dx * dx + dy * dy).sqrt();
                if dist > max_dist {
                    max_dist = dist;
                    max_idx = i;
                }
            }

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
                continue;
            }

            let (new_x, new_y) = self.added_point(par_x, par_y, x_val, y_val, mid_x, mid_y, up);
            if !new_x.is_finite() || !new_y.is_finite() {
                continue;
            }

            // Check it's a reasonable point
            let seg_dist =
                ((new_x - pts[max_idx].0).powi(2) + (new_y - pts[max_idx].1).powi(2)).sqrt();
            if seg_dist < 1e-10 {
                continue;
            }

            // Insert after max_idx
            pts.insert(max_idx + 1, (new_x, new_y));
        }

        pts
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

        let pts = self.points(par_x, par_y, npoints);

        ContoursError {
            par_x,
            par_y,
            points: pts,
            x_minos,
            y_minos,
            nfcn: 0,
        }
    }

    /// Contour point near a gap midpoint, on the profiled contour.
    ///
    /// Scales along the ray from the centre through the midpoint. At each
    /// trial point both axes are fixed and every other parameter is
    /// minimised, so the level reached is the profiled level. Along the ray
    /// the profiled function rises roughly quadratically, giving the scale
    /// factor sqrt(up / delta) from the minimum value. Using fmin + up
    /// instead of up would overstate the distance on every objective whose
    /// minimum value is not near zero. Three passes cover objectives that
    /// are not quadratic along the ray. Returns NaN coordinates when no
    /// point inside the fit limits was found.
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
    ) -> (f64, f64) {
        let mut new_x = mid_x;
        let mut new_y = mid_y;
        let mut placed = false;
        for _ in 0..3 {
            let delta = self.profile_delta(par_x, par_y, new_x, new_y);
            if delta.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                break;
            }
            let scale = (up / delta).sqrt();
            if !scale.is_finite() {
                break;
            }
            new_x = x_val + (new_x - x_val) * scale;
            new_y = y_val + (new_y - y_val) * scale;
            placed = true;
            if (scale - 1.0).abs().partial_cmp(&0.01) == Some(std::cmp::Ordering::Less) {
                break;
            }
        }
        if !placed {
            return (f64::NAN, f64::NAN);
        }
        let user_state = self.minimum.user_state();
        let x_param = user_state.parameter(par_x);
        let y_param = user_state.parameter(par_y);
        let x_lo = if x_param.has_lower_limit() {
            x_param.lower_limit()
        } else {
            f64::NEG_INFINITY
        };
        let x_hi = if x_param.has_upper_limit() {
            x_param.upper_limit()
        } else {
            f64::INFINITY
        };
        let y_lo = if y_param.has_lower_limit() {
            y_param.lower_limit()
        } else {
            f64::NEG_INFINITY
        };
        let y_hi = if y_param.has_upper_limit() {
            y_param.upper_limit()
        } else {
            f64::INFINITY
        };
        let outside = (new_x - new_x.clamp(x_lo, x_hi)).abs() > 0.0
            || (new_y - new_y.clamp(y_lo, y_hi)).abs() > 0.0;
        if outside {
            return (f64::NAN, f64::NAN);
        }
        (new_x, new_y)
    }

    /// Profiled rise above the minimum with both contour axes fixed.
    ///
    /// Minimises every other parameter from the minimum values. Returns
    /// NaN when that refit is not valid.
    fn profile_delta(&self, par_x: usize, par_y: usize, x: f64, y: f64) -> f64 {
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
