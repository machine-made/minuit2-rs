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
    /// Free, unbounded parameters can go straight to the objective.
    external: Option<Cell<Vec<f64>>>,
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
        let needs_transform = trafo
            .parameters()
            .iter()
            .any(|p| p.is_fixed() || p.has_lower_limit() || p.has_upper_limit());
        Self {
            fcn,
            trafo,
            num_calls: Cell::new(num_calls),
            external: needs_transform
                .then(|| Cell::new(Vec::with_capacity(trafo.parameters_len()))),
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
    #[expect(
        clippy::expect_used,
        reason = "the documented length is the full parameter count for an identity transform"
    )]
    pub fn call(&self, internal: &[f64]) -> f64 {
        self.num_calls.set(self.num_calls.get().saturating_add(1));
        let Some(buffer) = &self.external else {
            let values = internal
                .get(..self.trafo.parameters_len())
                .expect("internal vector is too short");
            return self.fcn.value(values);
        };

        // Take ownership across the callback. A nested call gets its own buffer.
        let mut external = buffer.take();
        external.clear();
        external.extend(self.trafo.external_values(internal));
        let result = self.fcn.value(&external);
        buffer.set(external);
        result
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

    #[test]
    fn identity_passes_only_the_parameters_and_preserves_signed_zero() {
        let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 1.0, 0.1)]);
        let f = |p: &[f64]| {
            assert_eq!(p.len(), 1);
            p[0]
        };
        let fcn = MnFcn::new(&f, &trafo);
        assert_eq!(fcn.call(&[-0.0, 3.0]).to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn a_nested_call_does_not_change_the_outer_parameters() {
        let trafo = MnUserTransformation::new(vec![
            MinuitParameter::constant(0, "x", 2.0),
            MinuitParameter::new(1, "y", 1.0, 0.1),
        ]);
        let nested = Cell::new(None::<&MnFcn<'_>>);
        let f = |p: &[f64]| {
            let inner = nested.take().map_or(0.0, |fcn| fcn.call(&[7.0]));
            p[0] + p[1] + inner
        };
        let fcn = MnFcn::new(&f, &trafo);
        nested.set(Some(&fcn));
        assert_eq!(fcn.call(&[3.0]), 14.0);
        assert_eq!(fcn.num_of_calls(), 2);
    }

    #[test]
    #[should_panic(expected = "internal vector is too short")]
    fn identity_rejects_a_short_vector() {
        let trafo = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 1.0, 0.1)]);
        MnFcn::new(&|_: &[f64]| 0.0, &trafo).call(&[]);
    }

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
