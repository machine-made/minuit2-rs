// SPDX-License-Identifier: LGPL-2.1-or-later
//! Least-squares fits that use the residuals, not only their sum. This is not part of ROOT.
//!
//! Migrad sees one number per call, so it has to learn the curvature step by step.
//! `MnLeastSquares` asks for every residual. Their derivatives give the curvature directly.
//! A Levenberg-Marquardt search uses that curvature. Migrad takes over if the search does not converge.
//! The result is the usual `FunctionMinimum`, so errors, Hesse, MINOS and contours keep their meaning.
//!
//! Sources of the search:
//! - Scale of each parameter, and the damped step as a least-squares problem that QR solves:
//!   J. J. Moré, "The Levenberg-Marquardt algorithm: Implementation and theory" (1978),
//!   <https://doi.org/10.1007/BFb0067700>. His trust region is not used.
//! - Change of the damping: H. B. Nielsen, "Damping parameter in Marquardt's method",
//!   IMM-REP-1999-05 (1999), and K. Madsen, H. B. Nielsen and O. Tingleff, "Methods for non-linear
//!   least squares problems" (2004), Algorithm 3.16. One step lowers it by up to 10 here, not 3.
//! - Bend of a step: M. K. Transtrum and J. P. Sethna, "Improvements to the Levenberg-Marquardt
//!   algorithm for nonlinear least-squares minimization" (2012), <https://arxiv.org/abs/1201.5885>.
#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::float_cmp
)]

use std::cell::Cell;
use std::error::Error;
use std::fmt;

use nalgebra::{DMatrix, DVector};

use crate::application::{DEFAULT_TOLERANCE, default_max_fcn};
use crate::fcn::FCN;
use crate::migrad::minimizer::VariableMetricMinimizer;
use crate::minimum::FunctionMinimum;
use crate::minimum::error::MinimumError;
use crate::minimum::gradient::FunctionGradient;
use crate::minimum::parameters::MinimumParameters;
use crate::minimum::seed::MinimumSeed;
use crate::minimum::state::MinimumState;
use crate::mn_fcn::MnFcn;
use crate::strategy::MnStrategy;
use crate::user_parameters::MnUserParameters;
use crate::user_transformation::MnUserTransformation;

/// Weakest and strongest damping of one step, relative to the curvature of each parameter.
const DAMPING: std::ops::RangeInclusive<f64> = 1e-15..=1e15;
const FIRST_DAMPING: f64 = 1e-3;
/// The search ends when the best possible relative decrease of the sum is below this value.
const SMALLEST_DECREASE: f64 = 1e-12;
/// Fraction of a step at which the curvature of the residuals is measured.
const PROBE: f64 = 0.1;
/// Largest bend of an accepted step, relative to its length.
const LARGEST_BEND: f64 = 0.375;
/// Migrad's stopping value for the expected distance to the minimum, per tolerance and `error_def`.
const EDM_GOAL: f64 = 0.002;
/// Distance of the last test for a lower point, relative to the same error.
const NEARBY: f64 = 0.1;
/// Smallest part of a derivative that the other parameters cannot replace. The derivatives have
/// about 9 digits, so below this value the covariance has less than 2.
const INDEPENDENT: f64 = 1e-7;
/// Step for later numerical derivatives, relative to the error of a parameter with all others fixed.
const STEP_PER_ERROR: f64 = 0.001;

/// Residuals of a fit, such as `(data - model) / sigma` for each point.
///
/// The fit minimizes the sum of their squares. A closure can be used directly.
pub trait Residuals {
    /// Return all residuals for external parameter values. Their number must not change.
    fn residuals(&self, par: &[f64]) -> Vec<f64>;

    /// Increase of the sum of squares that defines one standard deviation.
    fn error_def(&self) -> f64 {
        1.0
    }
}

impl<F: Fn(&[f64]) -> Vec<f64>> Residuals for F {
    fn residuals(&self, par: &[f64]) -> Vec<f64> {
        self(par)
    }
}

/// Sum of squared residuals as an objective function.
///
/// Pass it to `MnHesse`, `MnMinos` or `MnContours` after a least-squares fit.
/// # Examples
///
/// ```
/// use minuit2::{MnLeastSquares, MnMinos, SumOfSquares};
/// let residuals = |p: &[f64]| vec![p[0] - 1.0, p[0] - 3.0];
/// let minimum = MnLeastSquares::new().add("mean", 0.0, 0.1).minimize(&residuals)?;
/// let (lower, upper) = MnMinos::new(&SumOfSquares(&residuals), &minimum).errors(0);
/// assert!((upper - 0.5_f64.sqrt()).abs() < 0.01 && (lower + upper).abs() < 0.01);
/// # Ok::<(), minuit2::LeastSquaresError>(())
/// ```
pub struct SumOfSquares<'a, R: ?Sized>(pub &'a R);

impl<R: ?Sized> fmt::Debug for SumOfSquares<'_, R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SumOfSquares").finish_non_exhaustive()
    }
}

impl<R: Residuals + ?Sized> FCN for SumOfSquares<'_, R> {
    fn value(&self, par: &[f64]) -> f64 {
        self.0.residuals(par).iter().map(|r| r * r).sum()
    }

    fn error_def(&self) -> f64 {
        self.0.error_def()
    }
}

/// Reason why a least-squares fit cannot start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LeastSquaresError {
    /// The residuals or their sum of squares are not finite at the starting values.
    NotFiniteAtStart,
    /// There are fewer residuals than free parameters.
    TooFewResiduals {
        /// Number of residuals.
        residuals: usize,
        /// Number of free parameters.
        parameters: usize,
    },
}

impl fmt::Display for LeastSquaresError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFiniteAtStart => {
                write!(f, "the sum of squares is not finite at the starting values")
            }
            Self::TooFewResiduals {
                residuals,
                parameters,
            } => write!(
                f,
                "{residuals} residuals cannot determine {parameters} free parameters"
            ),
        }
    }
}

impl Error for LeastSquaresError {}

/// Builder for a least-squares fit.
/// # Examples
///
/// ```
/// use minuit2::MnLeastSquares;
/// let (x, y) = ([0.0, 1.0, 2.0, 3.0], [2.0, 1.2, 0.75, 0.44]);
/// let residuals = |p: &[f64]| -> Vec<f64> {
///     x.iter().zip(&y).map(|(x, y)| (y - p[0] * (-p[1] * x).exp()) / 0.1).collect()
/// };
/// let minimum = MnLeastSquares::new()
///     .add("height", 1.0, 0.1)
///     .add("rate", 1.0, 0.1)
///     .minimize(&residuals)?;
/// assert!(minimum.is_valid());
/// assert!((minimum.params()[1] - 0.5).abs() < 0.02);
/// # Ok::<(), minuit2::LeastSquaresError>(())
/// ```
#[derive(Debug, Clone)]
pub struct MnLeastSquares {
    params: MnUserParameters,
    strategy: MnStrategy,
    max_fcn: Option<usize>,
    tolerance: f64,
}

impl MnLeastSquares {
    /// Create a fit without parameters.
    #[must_use]
    pub fn new() -> Self {
        Self::with_parameters(MnUserParameters::new())
    }

    /// Create a fit with the given parameters, with their limits and fixed values.
    #[must_use]
    pub fn with_parameters(params: MnUserParameters) -> Self {
        Self {
            params,
            strategy: MnStrategy::default(),
            max_fcn: None,
            tolerance: DEFAULT_TOLERANCE,
        }
    }

    /// Add a free parameter.
    #[must_use]
    pub fn add(mut self, name: impl Into<String>, value: f64, error: f64) -> Self {
        self.params.add(name, value, error);
        self
    }

    /// Add a parameter with both bounds.
    #[must_use]
    pub fn add_limited(
        mut self,
        name: impl Into<String>,
        value: f64,
        error: f64,
        lower: f64,
        upper: f64,
    ) -> Self {
        self.params.add_limited(name, value, error, lower, upper);
        self
    }

    /// Set the strategy of Migrad, if it is needed.
    #[must_use]
    pub fn with_strategy(mut self, level: u32) -> Self {
        self.strategy = MnStrategy::new(level);
        self
    }

    /// Set the call limit of each stage: the residual search and up to two runs of Migrad.
    ///
    /// The default is that of Migrad. Each stage tests the limit between its steps, so it can take
    /// a few calls more, as Migrad does.
    #[must_use]
    pub fn max_fcn(mut self, max: usize) -> Self {
        self.max_fcn = Some(max);
        self
    }

    /// Set the tolerance, as for Migrad.
    #[must_use]
    pub fn tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Run the fit.
    ///
    /// The residual search stops with Migrad's criterion, and the covariance is that of the
    /// residuals linearized at the minimum. `MnHesse` gives the one with second derivatives.
    /// Before it stops, the search looks for a lower point next to its end point, one call for each
    /// parameter, because the first derivatives are also zero at a maximum and at a saddle. This
    /// finds a way down along one parameter. It does not find one that needs two parameters at
    /// once, so a fit that starts on or very close to such a saddle can end there and be valid.
    /// `MnHesse` then still returns a valid result, but its `has_made_pos_def_covar()` is true.
    /// The steps are a tenth of the error that the first derivatives give. For a parameter at a
    /// limit, these derivatives are almost zero, so its step can end anywhere between the limits.
    /// If the search does not converge, Migrad continues from its end point. If that gives no valid
    /// minimum either, a plain Migrad runs from the starting values, and its result is used if it
    /// is valid or lower. The call count of the result includes all stages.
    ///
    /// # Errors
    /// Returns an error if the fit cannot start. A fit that starts but does not converge
    /// returns a minimum that is not valid, as Migrad does.
    pub fn minimize<R: Residuals + ?Sized>(
        &self,
        residuals: &R,
    ) -> Result<FunctionMinimum, LeastSquaresError> {
        let mut params = self.params.clone();
        let max_fcn = self
            .max_fcn
            .unwrap_or_else(|| default_max_fcn(params.variable_parameters()));
        let up = residuals.error_def();
        let goal = EDM_GOAL * self.tolerance * up;
        let search = Search {
            residuals,
            up,
            goal,
            trafo: params.trafo().clone(),
            steps: params.trafo().initial_internal_errors(),
            calls: Cell::new(0),
            max_calls: max_fcn,
        };
        let (best, jacobian) = search.run()?;
        let state = jacobian.and_then(|j| minimum_state(&best, &j, search.calls.get()));
        if let Some(state) = state.filter(|state| (0.0..=goal).contains(&state.edm())) {
            let seed = MinimumSeed::new(state, search.trafo);
            return Ok(FunctionMinimum::new(seed, Vec::new(), up));
        }
        for (ext, value) in search
            .trafo
            .transform(best.x.as_slice())
            .into_iter()
            .enumerate()
        {
            if search.trafo.int_of_ext(ext).is_some() {
                params.set_value(ext, value);
            }
        }

        let objective = SumOfSquares(residuals);
        let migrad = |params: &MnUserParameters, calls: usize| {
            VariableMetricMinimizer::minimize(
                &MnFcn::with_num_calls(&objective, params.trafo(), calls),
                params.trafo(),
                &self.strategy,
                calls.saturating_add(max_fcn),
                self.tolerance,
            )
        };
        let minimum = migrad(&params, search.calls.get());
        if minimum.is_valid() {
            return Ok(minimum);
        }
        let plain = migrad(&self.params, minimum.nfcn());
        let calls = plain.nfcn();
        let better = plain.is_valid() || plain.fval() < minimum.fval();
        Ok(if better { plain } else { minimum }.with_nfcn(calls))
    }
}

impl Default for MnLeastSquares {
    fn default() -> Self {
        Self::new()
    }
}

/// Residuals at one internal point.
struct Point {
    x: DVector<f64>,
    r: DVector<f64>,
    sum: f64,
}

/// Levenberg-Marquardt search in internal coordinates.
struct Search<'a, R: ?Sized> {
    residuals: &'a R,
    /// Increase of the sum for one standard deviation.
    up: f64,
    /// Smallest decrease of the sum that matters.
    goal: f64,
    trafo: MnUserTransformation,
    /// Starting errors of the parameters, as a scale for derivatives near zero.
    steps: Vec<f64>,
    calls: Cell<usize>,
    max_calls: usize,
}

impl<R: Residuals + ?Sized> Search<'_, R> {
    fn run(&self) -> Result<(Point, Option<DMatrix<f64>>), LeastSquaresError> {
        let start = DVector::from_vec(self.trafo.initial_internal_values());
        let n = start.len();
        let mut best = self
            .evaluate(start, None)
            .ok_or(LeastSquaresError::NotFiniteAtStart)?;
        if best.r.len() < n {
            return Err(LeastSquaresError::TooFewResiduals {
                residuals: best.r.len(),
                parameters: n,
            });
        }
        let mut scale = DVector::<f64>::zeros(n);
        let mut damping = FIRST_DAMPING;
        let mut growth = 2.0;
        loop {
            let Some(jacobian) = self.jacobian(&best) else {
                return Ok((best, None));
            };
            for (scale, column) in scale.iter_mut().zip(jacobian.column_iter()) {
                *scale = scale.max(column.norm());
            }
            match self.step(&best, &jacobian, &scale, &mut damping, &mut growth) {
                Some(next) => best = next,
                None => match self.lower_nearby(&best, &jacobian) {
                    Some(next) => (best, damping, growth) = (next, FIRST_DAMPING, 2.0),
                    None => return Ok((best, Some(jacobian))),
                },
            }
        }
    }

    /// Find a lower point close to the end of the search, with one step along each parameter. The
    /// first derivatives are zero at a maximum and at a saddle too. A saddle with a way down only
    /// between the parameter directions is not found.
    fn lower_nearby(&self, at: &Point, jacobian: &DMatrix<f64>) -> Option<Point> {
        let highest = at.sum - self.goal - SMALLEST_DECREASE * at.sum;
        for (i, column) in jacobian.column_iter().enumerate() {
            if self.exhausted() {
                return None;
            }
            let step = NEARBY * self.up.sqrt() / column.norm();
            if step.is_finite() {
                let mut x = at.x.clone();
                if let Some(entry) = x.get_mut(i) {
                    *entry += step;
                }
                let point = self.evaluate(x, Some(at.r.len()));
                if let Some(point) = point.filter(|point| point.sum < highest) {
                    return Some(point);
                }
            }
        }
        None
    }

    /// Try steps with growing damping until one lowers the sum. `None` ends the search.
    fn step(
        &self,
        from: &Point,
        jacobian: &DMatrix<f64>,
        scale: &DVector<f64>,
        damping: &mut f64,
        growth: &mut f64,
    ) -> Option<Point> {
        while DAMPING.contains(damping) {
            let solver = DampedSolver::new(jacobian, scale, *damping)?;
            let step = solver.solve(&from.r)?;
            let linear = (&from.r + jacobian * &step).norm_squared();
            let expected = (from.sum - linear) / from.sum;
            if expected.is_nan() || expected <= SMALLEST_DECREASE || self.exhausted() {
                return None;
            }
            let trial = self
                .curved(from, jacobian, scale, &solver, step)
                .and_then(|step| self.evaluate(&from.x + step, Some(from.r.len())));
            if let Some(next) = trial.filter(|next| next.sum < from.sum) {
                // Weaker damping after a step that went as predicted, stronger after a poor one (Nielsen).
                let quality = (from.sum - next.sum) / (from.sum * expected);
                *damping *= (1.0 - (2.0 * quality - 1.0).powi(3)).clamp(0.1, 2.0);
                *damping = damping.max(*DAMPING.start());
                *growth = 2.0;
                return Some(next);
            }
            *damping *= *growth;
            *growth *= 2.0;
        }
        None
    }

    /// Bend the step along the curve of the residuals (geodesic acceleration, Transtrum and Sethna).
    /// `None` rejects the step: the residuals curve too much for a linear model of this length.
    fn curved(
        &self,
        from: &Point,
        jacobian: &DMatrix<f64>,
        scale: &DVector<f64>,
        solver: &DampedSolver,
        step: DVector<f64>,
    ) -> Option<DVector<f64>> {
        let probe = self.evaluate(&from.x + &step * PROBE, Some(from.r.len()))?;
        let second = ((probe.r - &from.r) / PROBE - jacobian * &step) * (2.0 / PROBE);
        let bend = solver.solve(&second)? * 0.5;
        let length = |v: &DVector<f64>| v.component_mul(scale).norm();
        (length(&bend) <= LARGEST_BEND * length(&step)).then(|| step + bend)
    }

    /// Central differences of all residuals for each internal parameter.
    /// `None` without parameters, without finite neighbours, or without calls left.
    fn jacobian(&self, at: &Point) -> Option<DMatrix<f64>> {
        if at.x.is_empty() {
            return None;
        }
        let mut columns = Vec::with_capacity(at.x.len());
        for (i, &value) in at.x.iter().enumerate() {
            let relative = f64::EPSILON.cbrt();
            let step = self.steps.get(i).map_or(0.0, |step| step.abs());
            let size = value.abs().max(relative * step);
            let h = relative * if size > 0.0 { size } else { 1.0 };
            let shifted = |sign: f64| {
                let mut x = at.x.clone();
                if let Some(entry) = x.get_mut(i) {
                    *entry = value + sign * h;
                }
                self.evaluate(x, Some(at.r.len()))
            };
            columns.push(match (shifted(1.0), shifted(-1.0)) {
                (Some(up), Some(down)) => (up.r - down.r) / (2.0 * h),
                (Some(up), None) => (up.r - &at.r) / h,
                (None, Some(down)) => (&at.r - down.r) / h,
                (None, None) => return None,
            });
            if self.exhausted() {
                return None;
            }
        }
        Some(DMatrix::from_columns(&columns))
    }

    /// Return `None` if a residual is not finite or their number changed.
    fn evaluate(&self, x: DVector<f64>, count: Option<usize>) -> Option<Point> {
        self.calls.set(self.calls.get().saturating_add(1));
        let r = DVector::from_vec(
            self.residuals
                .residuals(&self.trafo.transform(x.as_slice())),
        );
        let sum = r.norm_squared();
        (sum.is_finite() && count.is_none_or(|count| count == r.len())).then_some(Point {
            x,
            r,
            sum,
        })
    }

    fn exhausted(&self) -> bool {
        self.calls.get() >= self.max_calls
    }
}

/// Describe the end point as Migrad would, with the curvature `2 J^T J` of the residuals.
/// `None` if the residuals do not determine all parameters, each separately.
fn minimum_state(at: &Point, jacobian: &DMatrix<f64>, calls: usize) -> Option<MinimumState> {
    let n = at.x.len();
    let r = jacobian.clone().qr().r();
    let diagonal = r.diagonal();
    let mut parts = diagonal.iter().zip(jacobian.column_iter());
    if !parts.all(|(part, column)| part.abs() > INDEPENDENT * column.norm()) {
        return None;
    }
    let inverse = r.solve_upper_triangular(&DMatrix::identity(n, n))?;
    let covariance = &inverse * inverse.transpose() * 0.5;
    if !covariance.iter().all(|v| v.is_finite()) {
        return None;
    }
    let gradient = jacobian.tr_mul(&at.r) * 2.0;
    let g2 = DVector::from_iterator(n, jacobian.column_iter().map(|c| 2.0 * c.norm_squared()));
    let step = g2.map(|g2| STEP_PER_ERROR / g2.sqrt());
    let edm = 0.5 * gradient.dot(&(&covariance * &gradient));
    Some(MinimumState::new(
        MinimumParameters::new(at.x.clone(), at.sum),
        MinimumError::new(covariance, 0.0),
        FunctionGradient::new(gradient, g2, step),
        edm,
        calls,
    ))
}

/// Solves `min |r + J s|^2 + damping |D s|^2`. The QR form keeps digits that `J^T J` loses.
struct DampedSolver {
    q_transposed: DMatrix<f64>,
    r: DMatrix<f64>,
}

impl DampedSolver {
    fn new(jacobian: &DMatrix<f64>, scale: &DVector<f64>, damping: f64) -> Option<Self> {
        let (m, n) = jacobian.shape();
        let rows = m.checked_add(n)?;
        let mut matrix = jacobian.clone().resize_vertically(rows, 0.0);
        // A parameter without effect keeps its value.
        let diagonal = scale.map(|s| if s > 0.0 { damping.sqrt() * s } else { 1.0 });
        matrix.rows_mut(m, n).set_diagonal(&diagonal);
        let qr = matrix.qr();
        Some(Self {
            q_transposed: qr.q().rows(0, m).transpose(),
            r: qr.r(),
        })
    }

    fn solve(&self, residuals: &DVector<f64>) -> Option<DVector<f64>> {
        self.r
            .solve_upper_triangular(&-(&self.q_transposed * residuals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numerical derivatives of two parameters that only act together differ by rounding, so the
    /// covariance exists but means nothing.
    #[test]
    fn parameters_that_only_act_together_give_no_covariance() {
        let state = |independent: f64| {
            let first = [1.0, 2.0, 3.0, 4.0];
            let wave = [1.0, -1.0, -1.0, 1.0];
            let second = first
                .iter()
                .zip(wave)
                .map(|(f, w)| 0.5 * f + independent * w);
            let columns = [
                DVector::from_row_slice(&first),
                DVector::from_iterator(4, second),
            ];
            let at = Point {
                x: DVector::from_row_slice(&[1.0, 1.0]),
                r: DVector::zeros(4),
                sum: 0.0,
            };
            minimum_state(&at, &DMatrix::from_columns(&columns), 0)
        };
        assert!(state(1e-10).is_none());
        assert!(state(1e-4).is_some());
    }
}
