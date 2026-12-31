// SPDX-License-Identifier: LGPL-2.1-or-later
//! Call-counting FCN wrapper that operates in internal parameter space.
//!
//! Takes internal parameter vectors, transforms them to external space via
//! `MnUserTransformation`, calls the user's FCN, and counts every call.

use std::cell::Cell;
use std::fmt;

use crate::fcn::FCN;
use crate::user_transformation::MnUserTransformation;

/// FCN wrapper that counts calls and operates in internal parameter space.
/// # Examples
///
/// ```
/// use minuit2::{MinuitParameter, MnStrategy, MnUserTransformation};
/// use minuit2::mn_fcn::MnFcn;
/// let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 0.0, 0.1)]);
/// let f = |p: &[f64]| (p[0] - 1.0).powi(2);
/// let fcn = MnFcn::new(&f, &trafo);
/// let strategy = MnStrategy::default();
/// assert!((fcn.call(&[0.0]) - 1.0).abs() < 1e-12);
/// assert_eq!(fcn.num_of_calls(), 1);
/// ```
pub struct MnFcn<'a> {
    fcn: &'a dyn FCN,
    trafo: &'a MnUserTransformation,
    num_calls: Cell<usize>,
}

impl fmt::Debug for MnFcn<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MnFcn")
            .field("trafo", &self.trafo)
            .field("num_calls", &self.num_calls)
            .finish_non_exhaustive()
    }
}

impl<'a> MnFcn<'a> {
    /// Create a new `MnFcn` wrapper.
    pub fn new(fcn: &'a dyn FCN, trafo: &'a MnUserTransformation) -> Self {
        Self::with_num_calls(fcn, trafo, 0)
    }

    /// Continue counting from an earlier seed or minimum.
    pub(crate) fn with_num_calls(
        fcn: &'a dyn FCN,
        trafo: &'a MnUserTransformation,
        num_calls: usize,
    ) -> Self {
        Self {
            fcn,
            trafo,
            num_calls: Cell::new(num_calls),
        }
    }

    /// Count calls that were made without this wrapper.
    pub(crate) fn add_calls(&self, calls: usize) {
        self.num_calls
            .set(self.num_calls.get().saturating_add(calls));
    }

    /// Evaluate the function given internal-space parameters.
    /// Transforms to external space, then calls the user's FCN.
    ///
    /// # Panics
    /// Panics if the internal vector is too short for the variable parameters.
    pub fn call(&self, internal: &[f64]) -> f64 {
        self.num_calls.set(self.num_calls.get().saturating_add(1));
        let external = self.trafo.transform(internal);
        self.fcn.value(&external)
    }

    /// Evaluate an FCN with already transformed (external) parameters.
    pub fn call_with_transformed_params(&self, external: &[f64]) -> f64 {
        self.call_external(external)
    }

    /// Evaluate without applying the internal->external transformation.
    pub fn call_without_doing_trafo(&self, external: &[f64]) -> f64 {
        self.call_external(external)
    }

    /// Access the objective without evaluating it.
    pub(crate) fn fcn(&self) -> &dyn FCN {
        self.fcn
    }

    /// Get the total number of function calls made.
    pub fn num_of_calls(&self) -> usize {
        self.num_calls.get()
    }

    /// Get the error definition from the user's FCN.
    pub fn error_def(&self) -> f64 {
        self.fcn.error_def()
    }

    /// Get the Up value (error definition).
    pub fn up(&self) -> f64 {
        self.error_def()
    }

    fn call_external(&self, external: &[f64]) -> f64 {
        self.num_calls.set(self.num_calls.get().saturating_add(1));
        self.fcn.value(external)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parameter::MinuitParameter;

    /// The external entry points skip the limit transform and count their calls.
    #[test]
    fn external_calls_use_the_values_as_given() {
        let trafo = MnUserTransformation::new(vec![MinuitParameter::with_limits(
            0, "x", 5.0, 0.1, 0.0, 10.0,
        )]);
        let f = |p: &[f64]| 3.0 * p[0];
        let fcn = MnFcn::new(&f, &trafo);
        // Zero tolerance: products of small integers are exact.
        assert_eq!(fcn.call_with_transformed_params(&[2.0]), 6.0);
        assert_eq!(fcn.call_without_doing_trafo(&[4.0]), 12.0);
        assert_eq!(fcn.num_of_calls(), 2);
    }

    #[test]
    fn debug_shows_the_number_of_calls() {
        let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 1.0, 0.1)]);
        let square = |p: &[f64]| p[0] * p[0];
        let fcn = MnFcn::new(&square, &trafo);
        fcn.call(&[1.0]);
        assert!(format!("{fcn:?}").contains("num_calls: Cell { value: 1 }"));
    }
}
