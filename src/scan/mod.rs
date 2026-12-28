// SPDX-License-Identifier: LGPL-2.1-or-later
//! `MnScan` / `MnParameterScan`: 1D parameter scan.
//!
//! Evaluates the function along one parameter direction, keeping others at
//! their minimum values.

pub mod builder;
pub mod minimizer;
pub mod seed;

use crate::application::default_max_fcn;
use crate::error::{ParameterError, check_known};
use crate::fcn::FCN;
use crate::minimum::FunctionMinimum;
use crate::mn_fcn::MnFcn;
use crate::strategy::MnStrategy;
use crate::user_parameters::MnUserParameters;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::fmt;

/// Builder for ROOT Minuit2's brute-force `SCAn` minimizer.
///
/// `SCAn` evaluates a coarse one-dimensional grid around the starting point for
/// each variable parameter and keeps the best point found.  Use it as a robust
/// pre-pass for bad starting values, often before running `MnMigrad`.  `SCAn` does
/// not calculate parameter errors or a covariance matrix; run `MnHesse` after it
/// when uncertainties are needed.
/// # Examples
///
/// ```
/// use minuit2::MnScanMinimizer;
/// let f = |p: &[f64]| p[0] * p[0];
/// let minimum = MnScanMinimizer::new().add("x", 0.0, 0.1).minimize(&f);
/// assert!(minimum.fval().abs() < 1e-3);
/// ```
#[derive(Debug)]
pub struct MnScanMinimizer {
    params: MnUserParameters,
    strategy: MnStrategy,
    max_fcn: Option<usize>,
}

impl MnScanMinimizer {
    /// Create a new `SCAn` minimizer with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self {
            params: MnUserParameters::new(),
            strategy: MnStrategy::default(),
            max_fcn: None,
        }
    }

    /// Set the optimization strategy level used for seed generation.
    #[must_use]
    pub fn with_strategy(mut self, level: u32) -> Self {
        self.strategy = MnStrategy::new(level);
        self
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

    /// Set maximum number of function calls. Default = 200 + 100*n + 5*n^2.
    #[must_use]
    pub fn max_fcn(mut self, max: usize) -> Self {
        self.max_fcn = Some(max);
        self
    }

    /// Run the `SCAn` minimization.
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnScanMinimizer;
    /// let f = |p: &[f64]| p[0] * p[0];
    /// let minimum = MnScanMinimizer::new().add("x", 0.0, 0.1).minimize(&f);
    /// assert!(minimum.fval().abs() < 1e-3);
    /// ```
    pub fn minimize(&self, fcn: &dyn FCN) -> FunctionMinimum {
        let n = self.params.variable_parameters();
        let max_fcn = self.max_fcn.unwrap_or_else(|| default_max_fcn(n));
        let trafo = self.params.trafo().clone();
        let mn_fcn = MnFcn::new(fcn, &trafo);
        minimizer::ScanMinimizer::minimize(&mn_fcn, &trafo, &self.strategy, max_fcn)
    }
}

impl Default for MnScanMinimizer {
    fn default() -> Self {
        Self::new()
    }
}

/// Low-level 1D parameter scan.
/// # Examples
///
/// ```
/// use minuit2::{MnUserParameters, scan::MnParameterScan};
/// let f = |p: &[f64]| p[0] * p[0];
/// let mut params = MnUserParameters::new();
/// params.add("x", 0.0, 0.1);
/// let mut scan = MnParameterScan::new(&f, params, 0.0);
/// assert_eq!(scan.scan(0, 10, -1.0, 1.0).len(), 11);
/// ```
pub struct MnParameterScan<'a, F: FCN + ?Sized> {
    fcn: &'a F,
    params: MnUserParameters,
    fval: f64,
}

impl<F: FCN + ?Sized> fmt::Debug for MnParameterScan<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MnParameterScan")
            .field("params", &self.params)
            .field("fval", &self.fval)
            .finish_non_exhaustive()
    }
}

impl<'a, F: FCN + ?Sized> MnParameterScan<'a, F> {
    /// Start a scan with user parameters and their known objective value.
    pub fn new(fcn: &'a F, params: MnUserParameters, fval: f64) -> Self {
        Self { fcn, params, fval }
    }

    /// Scan an external parameter, returning pairs of external values and objective values.
    ///
    /// `nsteps` is the number of intervals, at least 2. Both endpoints are included, so the result has
    /// `nsteps + 1` points and takes as many calls. ROOT counts points and puts the start point in front.
    /// Equal bounds select the current value plus or minus twice its error.
    /// Bounds are clipped to parameter limits. The best value updates this scanner.
    ///
    /// # Examples
    ///
    /// ```
    /// use minuit2::{MnUserParameters, scan::MnParameterScan};
    /// let f = |p: &[f64]| p[0] * p[0];
    /// let mut params = MnUserParameters::new();
    /// params.add("x", 0.0, 0.1);
    /// let mut scan = MnParameterScan::new(&f, params, 0.0);
    /// assert_eq!(scan.scan(0, 10, -1.0, 1.0).len(), 11);
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    pub fn scan(&mut self, par: usize, nsteps: usize, low: f64, high: f64) -> Vec<(f64, f64)> {
        self.scan_serial(par, nsteps, low, high)
    }

    /// Serial implementation of 1D scan.
    ///
    /// # Examples
    ///
    /// ```
    /// use minuit2::{MnUserParameters, scan::MnParameterScan};
    /// let f = |p: &[f64]| p[0] * p[0];
    /// let mut params = MnUserParameters::new();
    /// params.add("x", 0.0, 0.1);
    /// let mut scan = MnParameterScan::new(&f, params, 0.0);
    /// assert_eq!(scan.scan_serial(0, 10, -1.0, 1.0).len(), 11);
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    pub fn scan_serial(
        &mut self,
        par: usize,
        nsteps: usize,
        low: f64,
        high: f64,
    ) -> Vec<(f64, f64)> {
        let (nsteps, low, high, values) = self.setup_scan(par, nsteps, low, high);
        let result = self.scan_points(par, nsteps, low, high, values.as_slice(), || true);
        self.update_best(par, &result);

        result
    }

    /// Parallel implementation of 1D scan (requires `parallel` feature).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[cfg(feature = "parallel")]
    /// # {
    /// use minuit2::{MnUserParameters, scan::MnParameterScan};
    /// let f = |p: &[f64]| p[0] * p[0];
    /// let mut params = MnUserParameters::new();
    /// params.add("x", 0.0, 0.1);
    /// let mut scan = MnParameterScan::new(&f, params, 0.0);
    /// assert_eq!(scan.scan_parallel(0, 10, -1.0, 1.0).len(), 11);
    /// # }
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[cfg(feature = "parallel")]
    pub fn scan_parallel(
        &mut self,
        par: usize,
        nsteps: usize,
        low: f64,
        high: f64,
    ) -> Vec<(f64, f64)>
    where
        F: Sync,
    {
        let (nsteps, low, high, values) = self.setup_scan(par, nsteps, low, high);
        let result = self.scan_points_parallel(par, nsteps, low, high, values.as_slice());
        self.update_best(par, &result);

        result
    }

    fn update_best(&mut self, par: usize, result: &[(f64, f64)]) {
        if let Some((x_best, f_best)) = result.iter().copied().min_by(|a, b| a.1.total_cmp(&b.1))
            && f_best < self.fval
        {
            self.fval = f_best;
            self.params.set_value(par, x_best);
        }
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "the count is far below 2^53, so the conversion is exact"
    )]
    #[expect(
        clippy::indexing_slicing,
        reason = "the scan methods read this parameter first and document the panic"
    )]
    fn scan_points(
        &self,
        par: usize,
        nsteps: usize,
        low: f64,
        high: f64,
        values: &[f64],
        mut keep_going: impl FnMut() -> bool,
    ) -> Vec<(f64, f64)> {
        let step = (high - low) / nsteps as f64;
        let mut pars = values.to_vec();
        (0..=nsteps)
            .map_while(|i| {
                let x = low + i as f64 * step;
                pars[par] = x;
                let f = self.fcn.value(&pars);
                keep_going().then_some((x, f))
            })
            .collect()
    }

    #[cfg(feature = "parallel")]
    #[expect(
        clippy::indexing_slicing,
        reason = "the scan methods read this parameter first and document the panic"
    )]
    fn scan_point(&self, par: usize, x: f64, values: &[f64]) -> (f64, f64) {
        let mut pars = values.to_vec();
        pars[par] = x;
        let f = self.fcn.value(&pars);
        (x, f)
    }

    #[cfg(feature = "parallel")]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the count is far below 2^53, so the conversion is exact"
    )]
    fn scan_points_parallel(
        &self,
        par: usize,
        nsteps: usize,
        low: f64,
        high: f64,
        values: &[f64],
    ) -> Vec<(f64, f64)>
    where
        F: Sync,
    {
        let step = (high - low) / nsteps as f64;
        (0..=nsteps)
            .into_par_iter()
            .map(|i| {
                let x = low + i as f64 * step;
                self.scan_point(par, x, values)
            })
            .collect()
    }

    #[expect(
        clippy::float_cmp,
        reason = "a parameter can be so small that a short range is a real one"
    )]
    fn setup_scan(
        &self,
        par: usize,
        nsteps: usize,
        low: f64,
        high: f64,
    ) -> (usize, f64, f64, Vec<f64>) {
        let nsteps = nsteps.max(2);
        let p = self.params.trafo().parameter(par);
        let val = p.value();
        let err = p.error();

        let (low, high) = if low == high {
            let lo = val - 2.0 * err;
            let hi = val + 2.0 * err;
            Self::clamp_scan_bounds(
                lo,
                hi,
                p.has_lower_limit(),
                p.lower_limit(),
                p.has_upper_limit(),
                p.upper_limit(),
            )
        } else {
            Self::clamp_scan_bounds(
                low,
                high,
                p.has_lower_limit(),
                p.lower_limit(),
                p.has_upper_limit(),
                p.upper_limit(),
            )
        };

        // Build parameter vector at minimum
        let nparams = self.params.len();
        let values: Vec<f64> = (0..nparams)
            .map(|i| self.params.trafo().parameter(i).value())
            .collect();

        (nsteps, low, high, values)
    }

    /// Current best function value (may have been updated by scan).
    #[must_use]
    pub fn fval(&self) -> f64 {
        self.fval
    }

    /// Current parameters (may have been updated by scan).
    #[must_use]
    pub fn params(&self) -> &MnUserParameters {
        &self.params
    }
}

/// High-level scan builder working with a `FunctionMinimum`.
/// # Examples
///
/// ```
/// use minuit2::MnMigrad;
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
/// let points = minuit2::MnScan::new(&f, &minimum).scan(0, 10, 0.0, 2.0);
/// assert_eq!(points.len(), 11);
/// ```
pub struct MnScan<'a, F: FCN + ?Sized> {
    fcn: &'a F,
    minimum: &'a FunctionMinimum,
}

impl<F: FCN + ?Sized> fmt::Debug for MnScan<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MnScan")
            .field("minimum", &self.minimum)
            .finish_non_exhaustive()
    }
}

impl<'a, F: FCN + ?Sized> MnScan<'a, F> {
    /// Create a new high-level scan from a minimization result.
    pub fn new(fcn: &'a F, minimum: &'a FunctionMinimum) -> Self {
        Self { fcn, minimum }
    }

    /// Scan an external parameter, returning pairs of external values and objective values.
    ///
    /// `nsteps` is the number of intervals, at least 2. Both endpoints are included, so the result has
    /// `nsteps + 1` points and takes as many calls. ROOT counts points and puts the start point in front.
    /// Equal bounds select the current value plus or minus twice its error.
    /// Bounds are clipped to parameter limits.
    ///
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let points = minuit2::MnScan::new(&f, &minimum).scan(0, 10, 0.0, 2.0);
    /// assert_eq!(points.len(), 11);
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn scan(&self, par: usize, nsteps: usize, low: f64, high: f64) -> Vec<(f64, f64)> {
        self.scan_serial(par, nsteps, low, high)
    }

    /// Scan one parameter, or say that it does not exist. A fixed parameter can be scanned.
    /// # Examples
    ///
    /// ```
    /// use minuit2::{MnMigrad, MnScan};
    /// let f = |p: &[f64]| p[0] * p[0];
    /// let minimum = MnMigrad::new().add("x", 1.0, 0.1).minimize(&f);
    /// let scan = MnScan::new(&f, &minimum);
    /// assert_eq!(scan.try_scan(0, 10, -1.0, 1.0)?.len(), 11);
    /// assert!(scan.try_scan(1, 10, -1.0, 1.0).is_err());
    /// # Ok::<(), minuit2::ParameterError>(())
    /// ```
    ///
    /// # Errors
    /// Returns an error if the parameter does not exist.
    pub fn try_scan(
        &self,
        par: usize,
        nsteps: usize,
        low: f64,
        high: f64,
    ) -> Result<Vec<(f64, f64)>, ParameterError> {
        check_known(self.minimum, par)?;
        Ok(self.scan(par, nsteps, low, high))
    }

    /// Serial scan implementation.
    ///
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let points = minuit2::MnScan::new(&f, &minimum).scan_serial(0, 10, 0.0, 2.0);
    /// assert_eq!(points.len(), 11);
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn scan_serial(&self, par: usize, nsteps: usize, low: f64, high: f64) -> Vec<(f64, f64)> {
        let mut scanner =
            MnParameterScan::new(self.fcn, self.build_user_parameters(), self.minimum.fval());
        scanner.scan_serial(par, nsteps, low, high)
    }

    /// Scan like [`scan`](Self::scan), but stop when `keep_going` returns false.
    ///
    /// `keep_going` is called after each call of the function. When it returns false, the scan ends,
    /// and the result has the points before that call. Use it when the function can fail, or to cancel a
    /// long scan.
    ///
    /// # Examples
    ///
    /// ```
    /// use minuit2::MnMigrad;
    /// use std::cell::Cell;
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&|p: &[f64]| p[0] * p[0]);
    /// let failed = Cell::new(false);
    /// let f = |p: &[f64]| {
    ///     failed.set(p[0] > 0.5);
    ///     p[0] * p[0]
    /// };
    /// let points = minuit2::MnScan::new(&f, &minimum).scan_while(0, 4, 0.0, 1.0, || !failed.get());
    /// assert_eq!(points, [(0.0, 0.0), (0.25, 0.0625), (0.5, 0.25)]);
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn scan_while(
        &self,
        par: usize,
        nsteps: usize,
        low: f64,
        high: f64,
        keep_going: impl FnMut() -> bool,
    ) -> Vec<(f64, f64)> {
        let scanner =
            MnParameterScan::new(self.fcn, self.build_user_parameters(), self.minimum.fval());
        let (nsteps, low, high, values) = scanner.setup_scan(par, nsteps, low, high);
        scanner.scan_points(par, nsteps, low, high, &values, keep_going)
    }

    /// Parallel scan implementation (requires `parallel` feature).
    ///
    /// # Examples
    ///
    /// ```
    /// # #[cfg(feature = "parallel")]
    /// # {
    /// use minuit2::MnMigrad;
    /// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
    /// let minimum = MnMigrad::new().add("x", 0.0, 0.1).minimize(&f);
    /// let points = minuit2::MnScan::new(&f, &minimum).scan_parallel(0, 10, 0.0, 2.0);
    /// assert_eq!(points.len(), 11);
    /// # }
    /// ```
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[cfg(feature = "parallel")]
    #[must_use]
    pub fn scan_parallel(&self, par: usize, nsteps: usize, low: f64, high: f64) -> Vec<(f64, f64)>
    where
        F: Sync,
    {
        let mut scanner =
            MnParameterScan::new(self.fcn, self.build_user_parameters(), self.minimum.fval());
        scanner.scan_parallel(par, nsteps, low, high)
    }

    fn build_user_parameters(&self) -> MnUserParameters {
        // Build MnUserParameters from the minimum
        let user_state = self.minimum.user_state();
        let nparams = user_state.len();

        let mut params = MnUserParameters::new();
        for i in 0..nparams {
            add_param_from_state(&mut params, user_state.parameter(i));
        }

        params
    }
}

fn add_param_from_state(params: &mut MnUserParameters, p: &crate::parameter::MinuitParameter) {
    if p.has_limits() {
        params.add_limited(
            p.name(),
            p.value(),
            p.error(),
            p.lower_limit(),
            p.upper_limit(),
        );
    } else if p.has_lower_limit() {
        params.add_lower_limited(p.name(), p.value(), p.error(), p.lower_limit());
    } else if p.has_upper_limit() {
        params.add_upper_limited(p.name(), p.value(), p.error(), p.upper_limit());
    } else if p.is_const() {
        params.add_const(p.name(), p.value());
    } else {
        params.add(p.name(), p.value(), p.error());
    }
}

impl<F: FCN + ?Sized> MnParameterScan<'_, F> {
    fn clamp_scan_bounds(
        low: f64,
        high: f64,
        has_lower: bool,
        lower: f64,
        has_upper: bool,
        upper: f64,
    ) -> (f64, f64) {
        let low = if has_lower { low.max(lower) } else { low };
        let high = if has_upper { high.min(upper) } else { high };
        (low, high)
    }
}
