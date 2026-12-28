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

use std::cell::{Cell, RefCell};
use std::error::Error;
use std::fmt;

use nalgebra::{DMatrix, DVector};

use crate::application::{DEFAULT_TOLERANCE, default_max_fcn};
use crate::fcn::FCN;
use crate::migrad::minimizer::{VariableMetricMinimizer, edm_goal};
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
/// Distance of the last test for a lower point, relative to the same error.
const NEARBY: f64 = 0.1;
/// Smallest part of a derivative that the other parameters cannot replace. The derivatives have
/// about 9 digits, so below this value the covariance has less than 2.
const INDEPENDENT: f64 = 1e-7;
/// Step for later numerical derivatives, relative to the error of a parameter with all others fixed.
const STEP_PER_ERROR: f64 = 0.001;

/// Size of the steps that measure second derivatives, as a change of the sum relative to the sum.
/// Migrad's stopping value is added to it. Rounding of the sum is 10 digits smaller.
const CURVATURE_CHANGE: f64 = 1e-6;
/// Most tries to find that step for one parameter, as in Hesse.
const CURVATURE_TRIES: usize = 5;
/// Largest growth of that step from one try to the next.
const LONGER: f64 = 1e3;
/// Largest change of the sum in such a step, relative to the planned one.
const TOO_LARGE: f64 = 10.0;
/// A smaller part of the change that a step should give is rounding.
const WITHOUT_EFFECT: f64 = 1e-6;
/// Longest test step, relative to the value and the starting error of a parameter.
const LONGEST: f64 = 10.0;
/// Largest expected distance to the minimum of a valid result, relative to the stopping value.
/// Migrad and ROOT have the same factor.
const LARGEST_EDM: f64 = 10.0;
/// Largest distance from the start, relative to the start and its error, of a result that needs no
/// second fit.
const FAR: f64 = 1e4;
/// Largest squared error of a first derivative, relative to the curvature.
const WRONG_SLOPE: f64 = 1e-4;
/// A smaller negative curvature is noise. The curvature along a parameter is about 1 or -1.
const NEGATIVE: f64 = -1e-3;
/// Most times that Migrad starts again from a lower point next to its result.
const REPEATS: usize = 5;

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
                write!(
                    f,
                    "the sum of squares is not finite at the starting values, so the fit cannot \
                     start; choose starting values at which all residuals are finite"
                )
            }
            Self::TooFewResiduals {
                residuals,
                parameters,
            } => write!(
                f,
                "{residuals} residuals cannot determine {parameters} free parameters; add residuals \
                 or fix parameters"
            ),
        }
    }
}

impl Error for LeastSquaresError {}

/// Builder for a least-squares fit.
///
/// # Starting values
/// The fit finds a minimum near the start, which is not always the lowest one. This matters most for
/// the frequency of a wave, which has many local minima. There this fit is valid
/// at a higher minimum more often than [`MnMigrad`](crate::MnMigrad): 3,688 against 1,893 of 9,000
/// random fits in `tests/least_squares_models.rs`. So start close to the frequency.
///
/// First steps that are much too short make fewer results valid. With first steps of 1e-6 for
/// parameters of about 1, 10,375 of 12,000 random fits in `tests/least_squares_saddles.rs` are valid.
/// Migrad has 11,550, but 1,612 of these are no minimum.
///
/// # Valid results
/// A valid result passed a test of the second derivatives, and it can still be no minimum. In the
/// random fits of the two files, this happened in none of 99,000 with eleven common models and in 1
/// of 48,000 from starts at or near 0. Other models can do worse. If in doubt, compare with Migrad
/// or start from other values.
///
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

    /// Set the call limit of each stage: the residual search, up to two runs of Migrad, and the
    /// test of each result of Migrad.
    ///
    /// The default is that of Migrad. Each stage tests the limit between its steps, so it can take
    /// a few calls more, as Migrad does.
    ///
    /// So the whole fit can take several times this limit. `FunctionMinimum::nfcn` reports all
    /// calls. A fit without free parameters has one possible result, so the limit does not apply.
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
    /// The first derivatives are zero at a maximum and at a saddle too, for example at the start 0
    /// of a parameter that is only used as its square. So the search tests the second derivatives
    /// before it stops, and goes on if a lower point is next to it. This takes about
    /// `3 n + n (n - 1) / 2` calls for `n` parameters, more if the first steps have the wrong size.
    /// If the search does not converge, Migrad continues from its end point. If that gives no valid
    /// minimum either, a plain Migrad runs from the starting values, and its result is used if it
    /// is valid or lower. The same test follows each valid result of Migrad.
    /// The call count of the result includes all stages.
    ///
    /// A result without a complete test is not valid. If a parameter ends more than 10,000 times
    /// its start or starting error away from the start, the result is valid only if the plain
    /// Migrad is valid too. The exception is a parameter so weak that it is still within its own
    /// error: by the slope at the result, this move changes the residuals by no more than the error
    /// definition. A result that is not valid stays so after `MnHesse`, see
    /// [`FunctionMinimum::is_unproven`].
    ///
    /// # Errors
    /// Returns an error if the fit cannot start. A fit that starts but does not converge
    /// returns a minimum that is not valid, as Migrad does.
    pub fn minimize<R: Residuals + ?Sized>(
        &self,
        residuals: &R,
    ) -> Result<FunctionMinimum, LeastSquaresError> {
        let minimum = self.search(residuals)?;
        // The mark stays when `MnHesse` gives the result new errors, also after a call limit.
        Ok(if minimum.is_valid() {
            minimum
        } else {
            minimum.with_failed_test()
        })
    }

    fn search<R: Residuals + ?Sized>(
        &self,
        residuals: &R,
    ) -> Result<FunctionMinimum, LeastSquaresError> {
        let mut params = self.params.clone();
        let mut max_fcn = self
            .max_fcn
            .unwrap_or_else(|| default_max_fcn(params.variable_parameters()));
        if params.variable_parameters() == 0 {
            // One point is possible, and Migrad ends there. No limit can make it a better result.
            max_fcn = max_fcn.max(default_max_fcn(0));
        }
        let up = residuals.error_def();
        let goal = edm_goal(self.tolerance, up, params.trafo().precision());
        let search = Search {
            residuals,
            up,
            goal,
            trafo: params.trafo().clone(),
            start: params.trafo().initial_internal_values(),
            steps: params.trafo().initial_internal_errors(),
            shortest: RefCell::new(vec![0.0; params.variable_parameters()]),
            calls: Cell::new(0),
            max_calls: Cell::new(max_fcn),
        };
        let (best, jacobian) = search.run()?;
        let is_far = match &jacobian {
            Some(jacobian) => search.is_far_with_effect(&best.x, jacobian),
            None => search.is_far(&best.x),
        };
        let state = jacobian.and_then(|j| minimum_state(&best, &j, search.calls.get()));
        let state = state.filter(|state| (0.0..=goal).contains(&state.edm()));
        let found = state.map(|state| {
            let seed = MinimumSeed::new(state, search.trafo.clone());
            FunctionMinimum::new(seed, Vec::new(), up)
        });
        if let Some(found) = found.as_ref().filter(|_| !is_far) {
            return Ok(found.clone());
        }
        set_values(&mut params, &search.trafo, &best);

        let objective = SumOfSquares(residuals);
        let migrad = |params: &MnUserParameters, calls: usize, limit: usize| {
            VariableMetricMinimizer::minimize(
                &MnFcn::with_num_calls(&objective, params.trafo(), calls),
                params.trafo(),
                &self.strategy,
                limit,
                self.tolerance,
            )
        };
        // Migrad can stop at a saddle too. It goes on from a lower point next to it.
        let migrad = |params: &mut MnUserParameters| {
            let mut limit = search.calls.get().saturating_add(max_fcn);
            search.max_calls.set(limit);
            let mut minimum = migrad(params, search.calls.get(), limit);
            for repeat in 0..=REPEATS {
                // The test is a stage of its own.
                let calls = minimum.nfcn();
                search.max_calls.set(calls.saturating_add(max_fcn));
                match search.test(&minimum) {
                    Shape::Lower(lower) if repeat < REPEATS => {
                        set_values(params, &search.trafo, &lower);
                        // The calls of the test do not count for Migrad.
                        limit = limit.saturating_add(search.calls.get().saturating_sub(calls));
                    }
                    Shape::Lower(_) => {
                        minimum = minimum.with_failed_test();
                        break;
                    }
                    Shape::Unknown if minimum.is_valid() => {
                        // Without a complete test, the result can be a saddle.
                        minimum = if search.exhausted() {
                            minimum.at_call_limit()
                        } else {
                            minimum.with_failed_test()
                        };
                        break;
                    }
                    _ => break,
                }
                minimum = migrad(params, search.calls.get(), limit);
            }
            search.calls.set(search.calls.get().max(minimum.nfcn()));
            minimum
        };
        let minimum = found.unwrap_or_else(|| migrad(&mut params));
        if minimum.is_valid() && !search.is_far(minimum.state().parameters().vec()) {
            return Ok(minimum.with_nfcn(search.calls.get()));
        }
        // Far outside the scale of the start, a result counts only if this run is valid too.
        let plain = migrad(&mut self.params.clone());
        let calls = search.calls.get();
        let lower = plain.fval() < minimum.fval();
        let minimum = match (plain.is_valid(), minimum.is_valid()) {
            (true, true) if !lower => minimum,
            (true, _) => plain,
            (false, _) if lower => plain,
            (false, true) => minimum.with_failed_test(),
            (false, false) => minimum,
        };
        Ok(minimum.with_nfcn(calls))
    }
}

impl Default for MnLeastSquares {
    fn default() -> Self {
        Self::new()
    }
}

/// Start the next fit at `point`. Fixed parameters keep their values.
fn set_values(params: &mut MnUserParameters, trafo: &MnUserTransformation, point: &Point) {
    let values = trafo.transform(point.x.as_slice());
    for (ext, value) in values.into_iter().enumerate() {
        if trafo.int_of_ext(ext).is_some() {
            params.set_value(ext, value);
        }
    }
}

/// Residuals at one internal point.
#[derive(Clone)]
struct Point {
    x: DVector<f64>,
    r: DVector<f64>,
    sum: f64,
}

/// Half the second derivatives of the sum of squares.
struct HalfHessian {
    matrix: DMatrix<f64>,
    /// Size of each diagonal element, without the cancellation of its two parts.
    scale: DVector<f64>,
    /// Change of the sum for the steps that measured it.
    change: f64,
}

impl HalfHessian {
    /// The scales, but a parameter that has no effect alone gets one from its largest pair.
    /// For example, `x y` has a saddle at 0 although it is zero along `x` and along `y`.
    fn scale_with_pairs(&self) -> DVector<f64> {
        let from_pairs = |row: usize| {
            let pairs = self
                .matrix
                .row(row)
                .into_iter()
                .zip(&self.scale)
                .enumerate();
            let pairs = pairs.filter(|(column, _)| *column != row);
            pairs.fold(0.0, |largest: f64, (_, (&pair, &scale))| {
                largest.max(if scale > 0.0 {
                    pair * (pair / scale)
                } else {
                    pair.abs()
                })
            })
        };
        let scales = self.scale.iter().enumerate();
        let scales = scales.map(|(row, &s)| if s > 0.0 { s } else { from_pairs(row) });
        DVector::from_iterator(self.scale.len(), scales)
    }
}

/// What the second derivatives say about a point without a slope.
enum Shape {
    Minimum,
    /// Not a minimum, and this point is lower.
    Lower(Point),
    /// Not a minimum, or there were not enough calls to know.
    Unknown,
    /// The first derivatives were wrong. The next ones use longer steps.
    Again,
}

/// Levenberg-Marquardt search in internal coordinates.
struct Search<'a, R: ?Sized> {
    residuals: &'a R,
    /// Increase of the sum for one standard deviation.
    up: f64,
    /// Smallest decrease of the sum that matters.
    goal: f64,
    trafo: MnUserTransformation,
    start: Vec<f64>,
    /// Starting errors of the parameters, as a scale for derivatives near zero.
    steps: Vec<f64>,
    /// Shortest steps for the first derivatives, once the starting errors turn out too small.
    shortest: RefCell<Vec<f64>>,
    calls: Cell<usize>,
    max_calls: Cell<usize>,
}

impl<R: Residuals + ?Sized> Search<'_, R> {
    fn run(&self) -> Result<(Point, Option<DMatrix<f64>>), LeastSquaresError> {
        let start = DVector::from_column_slice(&self.start);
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
            if let Some(next) = self.step(&best, &jacobian, &scale, &mut damping, &mut growth) {
                best = next;
                continue;
            }
            let lower = self.lower_nearby(&best, &jacobian);
            match lower.map_or_else(|| self.shape(&best, &jacobian), Shape::Lower) {
                Shape::Lower(next) => (best, damping, growth) = (next, FIRST_DAMPING, 2.0),
                Shape::Minimum => return Ok((best, Some(jacobian))),
                Shape::Unknown => return Ok((best, None)),
                Shape::Again => (damping, growth) = (FIRST_DAMPING, 2.0),
            }
        }
    }

    /// Find a lower point with one step along each parameter. Next to a limit, the derivative is
    /// almost zero, and the step can go anywhere between the limits. Without limits, a parameter
    /// with almost no effect gets a step no longer than the other test steps.
    fn lower_nearby(&self, at: &Point, jacobian: &DMatrix<f64>) -> Option<Point> {
        let highest = at.sum - self.goal - SMALLEST_DECREASE * at.sum;
        for (i, column) in jacobian.column_iter().enumerate() {
            if self.exhausted() {
                return None;
            }
            let mut step = NEARBY * self.up.sqrt() / column.norm();
            let parameter = self.trafo.parameter(self.trafo.ext_of_int(i));
            let longest = self.longest(i, at.x.get(i).copied().unwrap_or(0.0));
            if !parameter.has_lower_limit() && !parameter.has_upper_limit() && longest > 0.0 {
                step = step.min(longest);
            }
            if step.is_finite() {
                let point = self.moved(at, &[(i, step)]);
                if let Some(point) = point.filter(|point| point.sum < highest) {
                    return Some(point);
                }
            }
        }
        None
    }

    /// Expected distance to the minimum of the linearized residuals. A parameter whose own curvature
    /// comes from second derivatives stays out, for example one at a limit.
    fn edm(at: &Point, jacobian: &DMatrix<f64>, scale: &DVector<f64>) -> f64 {
        let columns = jacobian.column_iter().zip(scale);
        let columns: Vec<_> = columns
            .filter(|(column, scale)| **scale < 2.0 * column.norm_squared())
            .map(|(column, _)| column.into_owned())
            .collect();
        if columns.is_empty() {
            return 0.0;
        }
        let qr = DMatrix::from_columns(&columns).qr();
        let r = qr.r();
        let parts = qr.q().tr_mul(&at.r);
        let known = r.diagonal();
        let known = known.iter().zip(&columns).zip(&parts);
        known
            .filter(|((part, column), _)| part.abs() > INDEPENDENT * column.norm())
            .map(|(_, part)| part * part)
            .sum()
    }

    /// Whether a parameter is far outside the scale of its start.
    fn is_far(&self, x: &DVector<f64>) -> bool {
        let starts = self.start.iter().zip(&self.steps);
        x.iter()
            .zip(starts)
            .any(|(x, (start, step))| (x - start).abs() > FAR * start.abs().max(step.abs()))
    }

    /// Whether a parameter is far outside the scale of its start, and this changes the residuals. The
    /// slope at `x` gives the size of the change, so a function that flattens out has changed more
    /// than this. A weak parameter can move far within its own error. A fit that runs away does not
    /// look like this: its parameters change the residuals a lot, and two of them compensate each
    /// other.
    fn is_far_with_effect(&self, x: &DVector<f64>, jacobian: &DMatrix<f64>) -> bool {
        let mut near = x.clone();
        let columns = near.iter_mut().zip(&self.start).zip(jacobian.column_iter());
        for ((x, &start), column) in columns {
            if (*x - start).abs() * column.norm() <= self.up.sqrt() {
                *x = start;
            }
        }
        self.is_far(&near)
    }

    /// Longest test step along a parameter.
    fn longest(&self, i: usize, value: f64) -> f64 {
        LONGEST
            * value
                .abs()
                .max(self.steps.get(i).map_or(0.0, |step| step.abs()))
    }

    /// Test the second derivatives at a valid result of Migrad.
    fn test(&self, minimum: &FunctionMinimum) -> Shape {
        self.calls.set(minimum.nfcn());
        if !minimum.is_valid() {
            return Shape::Unknown;
        }
        if self.trafo.variable_parameters() == 0 {
            return Shape::Minimum;
        }
        if self.exhausted() {
            return Shape::Unknown;
        }
        let Some(at) = self.evaluate(minimum.state().parameters().vec().clone(), None) else {
            return Shape::Unknown;
        };
        loop {
            let Some(jacobian) = self.jacobian(&at) else {
                return Shape::Unknown;
            };
            if self.is_far(&at.x) && triangular(&jacobian).is_none() {
                return Shape::Unknown;
            }
            match self.shape(&at, &jacobian) {
                Shape::Again => {}
                shape => return shape,
            }
        }
    }

    /// Tell a minimum from a maximum or a saddle, where the first derivatives are zero too.
    ///
    /// Half the matrix of second derivatives is `J^T J + B`. `J^T J` is never negative, so it does
    /// not show the difference. `B` is the sum of each residual times its second derivatives.
    fn shape(&self, at: &Point, jacobian: &DMatrix<f64>) -> Shape {
        let half = match self.half_hessian(at, jacobian) {
            Ok(half) => half,
            Err(shape) => return shape,
        };
        let largest = LARGEST_EDM * self.goal;
        let linear = Self::edm(at, jacobian, &half.scale);
        // Along one parameter alone, the curvature is now 1 or between -1 and 1.
        let scale = half
            .scale_with_pairs()
            .map(|s| if s > 0.0 { s.sqrt().recip() } else { 0.0 });
        let scaled = DMatrix::from_diagonal(&scale) * half.matrix * DMatrix::from_diagonal(&scale);
        if !scaled.iter().all(|v| v.is_finite()) {
            return Shape::Unknown;
        }
        let eigen = scaled.symmetric_eigen();
        // In a long valley, all slopes are almost zero, but the minimum is far away. With a clear
        // curvature in all directions, the second derivatives tell the distance better.
        let slope = jacobian.tr_mul(&at.r).component_mul(&scale);
        let slope = eigen.eigenvectors.tr_mul(&slope);
        let parts = slope.iter().zip(&eigen.eigenvalues);
        let clear = eigen.eigenvalues.min() > -NEGATIVE;
        let edm: f64 = parts.map(|(slope, value)| slope * slope / value).sum();
        let is_near = linear <= largest || (clear && edm <= largest);
        let directions = eigen
            .eigenvalues
            .iter()
            .zip(eigen.eigenvectors.column_iter());
        let Some((&lowest, direction)) = directions
            .min_by(|(a, _), (b, _)| a.total_cmp(b))
            .filter(|(value, _)| **value < NEGATIVE)
        else {
            return if is_near {
                Shape::Minimum
            } else {
                Shape::Unknown
            };
        };
        // Any real decrease will do: the search goes on from there. In a bent valley, a long step
        // along a straight line goes up.
        let highest = at.sum - 1e-4 * self.goal - SMALLEST_DECREASE * at.sum;
        let mut step = direction.component_mul(&scale) * (4.0 * (half.change / -lowest).sqrt());
        let parts = step.iter().zip(&at.x).enumerate();
        let too_long = parts.map(|(i, (step, x))| step.abs() / self.longest(i, *x));
        step /= too_long.fold(1.0, f64::max);
        for _ in 0..8 {
            for _ in 0..2 {
                if self.exhausted() {
                    return Shape::Unknown;
                }
                let point = self.evaluate(&at.x + &step, Some(at.r.len()));
                if let Some(point) = point.filter(|point| point.sum < highest) {
                    return Shape::Lower(point);
                }
                step.neg_mut();
            }
            step *= 0.5;
        }
        Shape::Unknown
    }

    /// Measure `J^T J + B` with second differences of the residuals.
    /// The error is a lower point, or `Unknown` without calls left.
    fn half_hessian(&self, at: &Point, jacobian: &DMatrix<f64>) -> Result<HalfHessian, Shape> {
        let change = self.goal + CURVATURE_CHANGE * at.sum;
        let highest = at.sum - self.goal - SMALLEST_DECREASE * at.sum;
        let mut matrix = jacobian.tr_mul(jacobian);
        let mut scale = matrix.diagonal();
        let mut sides: Vec<(usize, f64, DVector<f64>)> = Vec::with_capacity(at.x.len());
        for (i, ((value, scale), start)) in
            at.x.iter()
                .zip(scale.iter_mut())
                .zip(&self.steps)
                .enumerate()
        {
            let linear = *scale;
            let shortest = 1e-7 * value.abs();
            // The internal value of a parameter with limits is an angle or similar to one.
            let ext = self.trafo.ext_of_int(i);
            let longest = if self.trafo.parameter(ext).has_limits() {
                1.0
            } else {
                self.longest(i, *value)
            };
            // The step that changes the sum by `change`, if the curvature is right.
            let step_for = |curvature: f64, longest: f64| {
                let step = (change / curvature).sqrt();
                step.min(longest).max(shortest)
            };
            // A derivative of almost zero asks for a step without end, so the first one is short.
            let first = start.abs().max(1e-3 * value.abs());
            let mut step = step_for(linear, longest.min(first));
            let mut without_effect = None;
            let mut short_enough = 0.0;
            for tries in 1..=CURVATURE_TRIES {
                if self.exhausted() {
                    return Err(Shape::Unknown);
                }
                let sides_of_i = (self.moved(at, &[(i, step)]), self.moved(at, &[(i, -step)]));
                let (Some(up), Some(down)) = sides_of_i else {
                    step *= 0.1;
                    continue;
                };
                // At a lower point, the first derivatives were too small to measure.
                if up.sum < highest {
                    return Err(Shape::Lower(up));
                }
                if down.sum < highest {
                    return Err(Shape::Lower(down));
                }
                // A sum that changes far more than planned is that of another place, and its
                // residuals no longer show the curvature here.
                let changed = (up.sum - at.sum).abs().max((down.sum - at.sum).abs());
                if changed > TOO_LARGE * change {
                    if tries == CURVATURE_TRIES {
                        return Err(Shape::Unknown);
                    }
                    step = (step * (change / changed).sqrt()).max((step * short_enough).sqrt());
                    continue;
                }
                short_enough = step;
                let bend = (&up.r + &down.r - &at.r * 2.0).dot(&at.r) / (step * step);
                *scale = linear + bend.abs();
                if *scale * step * step <= WITHOUT_EFFECT * change {
                    // Alone, it has no effect here. The pairs use the first step, not the longest.
                    let (step, side) = without_effect
                        .take()
                        .unwrap_or_else(|| (step, up.r.clone()));
                    if tries == CURVATURE_TRIES {
                        *scale = 0.0;
                        sides.push((i, step, side));
                        break;
                    }
                    without_effect = Some((step, side));
                }
                let better = step_for(*scale, longest.min(LONGER * step));
                if tries == CURVATURE_TRIES || (step <= 3.0 * better && better <= 30.0 * step) {
                    let slope = (&up.r - &down.r) / (2.0 * step);
                    let error = (slope - jacobian.column(i)).norm_squared();
                    if error > WRONG_SLOPE * *scale && self.lengthen(i, 0.1 * step) {
                        return Err(Shape::Again);
                    }
                    if let Some(entry) = matrix.get_mut((i, i)) {
                        *entry += bend;
                    }
                    sides.push((i, step, up.r));
                    break;
                }
                step = better;
            }
            if sides.len() <= i {
                // No try had finite neighbours.
                return Err(Shape::Unknown);
            }
        }
        self.add_pairs(at, &sides, &mut matrix)?;
        Ok(HalfHessian {
            matrix,
            scale,
            change,
        })
    }

    /// Add the mixed second derivatives of each pair, from the steps along single parameters.
    fn add_pairs(
        &self,
        at: &Point,
        sides: &[(usize, f64, DVector<f64>)],
        matrix: &mut DMatrix<f64>,
    ) -> Result<(), Shape> {
        for (place, (i, step, side)) in sides.iter().enumerate() {
            for (j, other_step, other) in sides.iter().take(place) {
                if self.exhausted() {
                    return Err(Shape::Unknown);
                }
                let Some(both) = self.moved(at, &[(*i, *step), (*j, *other_step)]) else {
                    return Err(Shape::Unknown);
                };
                let bend = (both.r - side - other + &at.r).dot(&at.r) / (step * other_step);
                for place in [(*i, *j), (*j, *i)] {
                    if let Some(entry) = matrix.get_mut(place) {
                        *entry += bend;
                    }
                }
            }
        }
        Ok(())
    }

    /// Set a longer step for the first derivatives of a parameter. `false` if it is not longer.
    fn lengthen(&self, i: usize, step: f64) -> bool {
        let mut shortest = self.shortest.borrow_mut();
        let Some(entry) = shortest.get_mut(i).filter(|entry| 2.0 * **entry < step) else {
            return false;
        };
        *entry = step;
        true
    }

    /// Evaluate the point after a step along some parameters.
    fn moved(&self, at: &Point, steps: &[(usize, f64)]) -> Option<Point> {
        let mut x = at.x.clone();
        for &(i, step) in steps {
            if let Some(entry) = x.get_mut(i) {
                *entry += step;
            }
        }
        self.evaluate(x, Some(at.r.len()))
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
            let h = h.max(self.shortest.borrow().get(i).copied().unwrap_or(0.0));
            let shifted = |sign: f64| self.moved(at, &[(i, sign * h)]);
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
        self.calls.get() >= self.max_calls.get()
    }
}

/// `R` of the QR form. `None` if the residuals do not determine all parameters, each separately.
fn triangular(jacobian: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let r = jacobian.clone().qr().r();
    let diagonal = r.diagonal();
    let mut parts = diagonal.iter().zip(jacobian.column_iter());
    parts
        .all(|(part, column)| part.abs() > INDEPENDENT * column.norm())
        .then_some(r)
}

/// Describe the end point as Migrad would, with the curvature `2 J^T J` of the residuals.
/// `None` if the residuals do not determine all parameters, each separately.
fn minimum_state(at: &Point, jacobian: &DMatrix<f64>, calls: usize) -> Option<MinimumState> {
    let n = at.x.len();
    let r = triangular(jacobian)?;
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

    /// A search with free parameters of these values and errors, and a stopping value of 1e-4.
    fn search<'a, R: Residuals>(residuals: &'a R, parameters: &[(f64, f64)]) -> Search<'a, R> {
        let mut params = MnUserParameters::new();
        for (i, &(value, error)) in parameters.iter().enumerate() {
            params.add(format!("p{i}"), value, error);
        }
        Search {
            residuals,
            up: residuals.error_def(),
            goal: 1e-4,
            trafo: params.trafo().clone(),
            start: parameters.iter().map(|p| p.0).collect(),
            steps: parameters.iter().map(|p| p.1).collect(),
            shortest: RefCell::new(vec![0.0; parameters.len()]),
            calls: Cell::new(0),
            max_calls: Cell::new(1000),
        }
    }

    /// The start is 2, so -20,000 is far, and 20,002 away. At a slope of 1/20,002 this changes the
    /// residuals by exactly the error definition of 1, up to rounding. A little less does not count.
    #[test]
    fn a_far_move_counts_from_the_error_definition() {
        let residuals = |p: &[f64]| p.to_vec();
        let search = search(&residuals, &[(2.0, 0.1)]);
        let x = DVector::from_element(1, -20_000.0);
        let is_far = |distance: f64| {
            let jacobian = DMatrix::from_element(1, 1, 1.0 / distance);
            search.is_far_with_effect(&x, &jacobian)
        };
        assert!(search.is_far(&x));
        assert!(is_far(20_001.0));
        assert!(!is_far(20_003.0));
    }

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
