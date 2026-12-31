// SPDX-License-Identifier: LGPL-2.1-or-later
//! `MnMinos`: asymmetric profile-likelihood errors.
//!
//! After Migrad, and optionally Hesse, `MnMinos` computes asymmetric errors by
//! finding where `F(x) = Fmin + Up` for each parameter.

pub mod cross;
pub mod function_cross;
pub mod minos_error;
pub(crate) mod search;

pub use cross::MnCross;
pub use minos_error::MinosError;

use crate::application::default_max_fcn;
use crate::error::{ParameterError, check_free};
use crate::fcn::FCN;
use crate::minimum::FunctionMinimum;
use crate::strategy::MnStrategy;
use std::fmt;

/// Compute MINOS asymmetric errors.
///
/// The minimum must be valid. For an invalid fit every result is invalid, without a call of the
/// objective: the errors are relative to a minimum that the fit did not reach.
/// # Examples
///
/// ```
/// use minuit2::MnMigrad;
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
/// let errors = minuit2::MnMinos::new(&f, &minimum).minos(0);
/// assert!(errors.is_valid());
/// assert!(errors.lower_error() < 0.0);
/// assert!(errors.upper_error() > 0.0);
/// ```
pub struct MnMinos<'a> {
    fcn: &'a dyn FCN,
    minimum: &'a FunctionMinimum,
    strategy: MnStrategy,
    max_calls: Option<usize>,
    tolerance: f64,
}

impl fmt::Debug for MnMinos<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MnMinos")
            .field("minimum", &self.minimum)
            .field("strategy", &self.strategy)
            .field("max_calls", &self.max_calls)
            .field("tolerance", &self.tolerance)
            .finish_non_exhaustive()
    }
}

impl<'a> MnMinos<'a> {
    /// Create a new MINOS error calculator.
    pub fn new(fcn: &'a dyn FCN, minimum: &'a FunctionMinimum) -> Self {
        Self {
            fcn,
            minimum,
            strategy: MnStrategy::default(),
            max_calls: None,
            tolerance: 0.1,
        }
    }

    /// Set strategy level.
    #[must_use]
    pub fn with_strategy(mut self, level: u32) -> Self {
        self.strategy = MnStrategy::new(level);
        self
    }

    /// Set maximum function calls.
    #[must_use]
    pub fn with_max_calls(mut self, max: usize) -> Self {
        self.max_calls = Some(max);
        self
    }

    /// Set the tolerance for the nuisance-parameter refits (default 0.1).
    ///
    /// Each refit uses half this value as its MIGRAD tolerance. The crossing
    /// search uses a fixed tolerance of 0.01, scaled by the error definition
    /// for objective-value comparisons.
    /// Values below 0.01 do not tighten the crossing search.
    #[must_use]
    pub fn with_tolerance(mut self, tol: f64) -> Self {
        self.tolerance = tol;
        self
    }

    /// Compute both upper and lower MINOS errors for parameter `par`.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let minos = minuit2::MnMinos::new(&f, &minimum);
    /// let (lo, hi) = minos.errors(0);
    /// assert!(lo < 0.0 && hi > 0.0);
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn errors(&self, par: usize) -> (f64, f64) {
        let me = self.minos_error(par);
        (me.lower_error(), me.upper_error())
    }

    /// Return both crossing results and the resulting asymmetric errors.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let minos = minuit2::MnMinos::new(&f, &minimum);
    /// assert!(minos.minos(0).is_valid());
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn minos(&self, par: usize) -> MinosError {
        self.minos_error(par)
    }

    /// Full `MinosError` (both crossings) for parameter `par`.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let minos = minuit2::MnMinos::new(&f, &minimum);
    /// assert!(minos.minos_error(0).is_valid());
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn minos_error(&self, par: usize) -> MinosError {
        let p = self.minimum.user_state().parameter(par);
        let min_val = p.value();
        let hesse_err = p.error();
        let lo = self.lower(par);
        let up = self.upper(par);
        MinosError::new(par, min_val, hesse_err, lo, up)
    }

    /// Asymmetric error of one parameter, or the reason why there is none to compute.
    ///
    /// The search itself can still fail. [`MinosError::is_valid`] tells.
    /// # Examples
    ///
    /// ```
    /// use minuit2::{MnMigrad, MnMinos};
    /// let f = |p: &[f64]| p[0] * p[0];
    /// let minimum = MnMigrad::new().add("x", 1.0, 0.1).minimize(&f);
    /// let minos = MnMinos::new(&f, &minimum);
    /// assert!(minos.try_minos_error(0)?.is_valid());
    /// assert!(minos.try_minos_error(1).is_err());
    /// # Ok::<(), minuit2::ParameterError>(())
    /// ```
    ///
    /// # Errors
    /// Returns an error if the parameter does not exist or is fixed.
    pub fn try_minos_error(&self, par: usize) -> Result<MinosError, ParameterError> {
        check_free(self.minimum, par)?;
        Ok(self.minos_error(par))
    }

    /// Lower crossing only.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let minos = minuit2::MnMinos::new(&f, &minimum);
    /// assert!(minos.lower(0).is_valid());
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn lower(&self, par: usize) -> MnCross {
        self.find_crossing(par, -1.0)
    }

    /// Upper crossing only.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let minos = minuit2::MnMinos::new(&f, &minimum);
    /// assert!(minos.upper(0).is_valid());
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn upper(&self, par: usize) -> MnCross {
        self.find_crossing(par, 1.0)
    }

    /// Alias for the lower crossing object.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let minos = minuit2::MnMinos::new(&f, &minimum);
    /// assert!(minos.loval(0).is_valid());
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn loval(&self, par: usize) -> MnCross {
        self.lower(par)
    }

    /// Alias for the upper crossing object.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let minos = minuit2::MnMinos::new(&f, &minimum);
    /// assert!(minos.upval(0).is_valid());
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn upval(&self, par: usize) -> MnCross {
        self.upper(par)
    }

    /// Helper with explicit crossing direction.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let minos = minuit2::MnMinos::new(&f, &minimum);
    /// assert!(minos.find_cross_value(1, 0, 1000, 0.1).is_valid());
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn find_cross_value(&self, dir: i32, par: usize, maxcalls: usize, toler: f64) -> MnCross {
        let direction = if dir < 0 { -1.0 } else { 1.0 };
        let maxcalls = if maxcalls == 0 {
            default_cross_calls(self.minimum.n_variable_params())
        } else {
            maxcalls
        };
        self.search(par, direction, maxcalls, toler)
    }

    fn find_crossing(&self, par: usize, direction: f64) -> MnCross {
        let maxcalls = self
            .max_calls
            .unwrap_or_else(|| default_cross_calls(self.minimum.n_variable_params()));
        self.search(par, direction, maxcalls, self.tolerance)
    }

    fn search(&self, par: usize, direction: f64, maxcalls: usize, tolerance: f64) -> MnCross {
        let user_state = self.minimum.user_state();
        let p = user_state.parameter(par);

        // ROOT MnMinos.cxx asserts a valid minimum and a free parameter. A release build of ROOT
        // skips the assertions; Minuit2Minimizer::GetMinosError then refuses the minimum instead.
        if !self.minimum.is_valid() || p.is_fixed() || p.is_const() {
            return MnCross::invalid(0);
        }

        // The search starts one parabolic error away from the minimum.
        let step = direction * p.error();
        function_cross::find_crossing(
            self.fcn,
            self.minimum,
            par,
            p.value() + step,
            step,
            tolerance,
            maxcalls,
            &self.strategy,
        )
    }
}

fn default_cross_calls(nvar: usize) -> usize {
    default_max_fcn(nvar)
        .saturating_mul(nvar.saturating_add(1))
        .saturating_mul(2)
}
