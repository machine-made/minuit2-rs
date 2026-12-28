// SPDX-License-Identifier: LGPL-2.1-or-later
//! External / internal parameter mapping.
//!
//! Manages the index mapping between user (external) parameter indices and
//! optimizer (internal) indices. Fixed/const parameters are excluded from
//! the internal space. Bounded parameters go through transforms.
//!
//! Owns parameter transforms and internal/external index mappings.

use std::borrow::Cow;

use crate::parameter::MinuitParameter;
use crate::precision::MnMachinePrecision;
use crate::transform::{ParameterTransform, SinTransform, SqrtLowTransform, SqrtUpTransform};
use crate::user_covariance::{MnUserCovariance, packed_len};
use nalgebra::DMatrix;

/// Coordinate mappings for free, bounded, fixed, and constant parameters.
/// # Examples
///
/// ```
/// use minuit2::{MinuitParameter, MnUserTransformation};
/// let t = MnUserTransformation::new(vec![MinuitParameter::with_limits(0, "x", 2.0, 0.1, 0.0, 4.0)]);
/// let internal = t.ext2int(0, 2.0);
/// assert!((t.int2ext(0, internal) - 2.0).abs() < 1e-12);
/// ```
#[derive(Debug, Clone)]
pub struct MnUserTransformation {
    precision: MnMachinePrecision,
    parameters: Vec<MinuitParameter>,
    index: ParameterIndex,
    /// The caller of `parameter_mut` can fix or release a parameter, so `index` can be out of date.
    index_is_stale: bool,
}

/// The place of each parameter in the external and the internal order.
#[derive(Debug, Clone)]
struct ParameterIndex {
    /// Maps internal index → external index.
    external: Vec<usize>,
    /// For each external param: `Some(internal_index)` if variable, None if fixed.
    internal: Vec<Option<usize>>,
}

impl ParameterIndex {
    fn new(parameters: &[MinuitParameter]) -> Self {
        let mut index = Self {
            external: Vec::new(),
            internal: Vec::with_capacity(parameters.len()),
        };
        index.update_from(parameters, 0);
        index
    }

    /// An edit at `start` cannot change any earlier index. In particular,
    /// appending a parameter only appends its entries to the two vectors.
    fn update_from(&mut self, parameters: &[MinuitParameter], start: usize) {
        self.internal.truncate(start);
        while self.external.last().is_some_and(|&ext| ext >= start) {
            self.external.pop();
        }
        for (ext, p) in parameters.iter().enumerate().skip(start) {
            if p.is_fixed() {
                self.internal.push(None);
            } else {
                self.internal.push(Some(self.external.len()));
                self.external.push(ext);
            }
        }
    }
}

impl MnUserTransformation {
    /// Build coordinate mappings from external parameters, excluding fixed and constant parameters from internal space.
    #[must_use]
    pub fn new(params: Vec<MinuitParameter>) -> Self {
        Self {
            precision: MnMachinePrecision::new(),
            index: ParameterIndex::new(&params),
            index_is_stale: false,
            parameters: params,
        }
    }

    /// Return the precision used for coordinate transformations.
    #[must_use]
    pub fn precision(&self) -> &MnMachinePrecision {
        &self.precision
    }

    /// Return mutable access to the coordinate transformation precision.
    pub fn precision_mut(&mut self) -> &mut MnMachinePrecision {
        &mut self.precision
    }

    /// Number of variable (non-fixed) parameters = internal dimension.
    #[must_use]
    pub fn variable_parameters(&self) -> usize {
        self.current_index().external.len()
    }

    /// Total number of parameters (including fixed).
    #[must_use]
    pub fn parameters_len(&self) -> usize {
        self.parameters.len()
    }

    /// Return all parameter definitions in external order.
    #[must_use]
    pub fn parameters(&self) -> &[MinuitParameter] {
        &self.parameters
    }

    /// Return a parameter by external index.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    #[expect(
        clippy::indexing_slicing,
        reason = "the documentation states this panic"
    )]
    pub fn parameter(&self, ext: usize) -> &MinuitParameter {
        &self.parameters[ext]
    }

    /// Return mutable access to a parameter by external index.
    ///
    /// A parameter that is fixed or released here leaves or enters the internal space at once.
    /// Each later call then rebuilds the index, so prefer [`Self::fix`], [`Self::release`] and the
    /// setters of this type.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[expect(
        clippy::indexing_slicing,
        reason = "the documentation states this panic"
    )]
    pub fn parameter_mut(&mut self, ext: usize) -> &mut MinuitParameter {
        self.index_is_stale = true;
        &mut self.parameters[ext]
    }

    /// Return a parameter for a change that does not fix or release it.
    #[expect(
        clippy::indexing_slicing,
        reason = "the documentation of the callers states this panic"
    )]
    fn parameter_to_set(&mut self, ext: usize) -> &mut MinuitParameter {
        &mut self.parameters[ext]
    }

    /// Return the index for the present state of the parameters.
    fn current_index(&self) -> Cow<'_, ParameterIndex> {
        if self.index_is_stale {
            Cow::Owned(ParameterIndex::new(&self.parameters))
        } else {
            Cow::Borrowed(&self.index)
        }
    }

    /// External indices in free-parameter order. A matrix sweep needs the
    /// current mapping once, even if `parameter_mut` invalidated the cache.
    pub(crate) fn variable_indices(&self) -> Cow<'_, [usize]> {
        match self.current_index() {
            Cow::Borrowed(index) => Cow::Borrowed(&index.external),
            Cow::Owned(index) => Cow::Owned(index.external),
        }
    }

    /// Return all parameter values in external order.
    #[must_use]
    pub fn params(&self) -> Vec<f64> {
        self.parameters
            .iter()
            .map(super::parameter::MinuitParameter::value)
            .collect()
    }

    /// Return parameter errors in external order and external units.
    #[must_use]
    pub fn errors(&self) -> Vec<f64> {
        self.parameters
            .iter()
            .map(super::parameter::MinuitParameter::error)
            .collect()
    }

    /// Return the parameter value in external coordinates.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn value(&self, ext: usize) -> f64 {
        self.parameter(ext).value()
    }

    /// Return the parameter error in external coordinates.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn error(&self, ext: usize) -> f64 {
        self.parameter(ext).error()
    }

    /// Find a parameter by name, returning its external index if present.
    #[must_use]
    pub fn index(&self, name: &str) -> Option<usize> {
        self.parameters.iter().position(|p| p.name() == name)
    }

    /// Find a parameter by name, returning its external index if present.
    #[must_use]
    pub fn find_index(&self, name: &str) -> Option<usize> {
        self.index(name)
    }

    /// Set the parameter value in external coordinates.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    pub fn set_value(&mut self, ext: usize, val: f64) {
        self.parameter_to_set(ext).set_value(val);
    }

    /// Set the parameter error in external coordinates.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    pub fn set_error(&mut self, ext: usize, err: f64) {
        self.parameter_to_set(ext).set_error(err);
    }

    /// Set both bounds in external coordinates.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    /// Panics if the lower bound is not less than the upper bound.
    pub fn set_limits(&mut self, ext: usize, lower: f64, upper: f64) {
        self.parameter_to_set(ext).set_limits(lower, upper);
    }

    /// Set the lower bound in external coordinates.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    pub fn set_lower_limit(&mut self, ext: usize, lower: f64) {
        self.parameter_to_set(ext).set_lower_limit(lower);
    }

    /// Set the upper bound in external coordinates.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    pub fn set_upper_limit(&mut self, ext: usize, upper: f64) {
        self.parameter_to_set(ext).set_upper_limit(upper);
    }

    /// Remove both parameter bounds.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    pub fn remove_limits(&mut self, ext: usize) {
        self.parameter_to_set(ext).remove_limits();
    }

    /// Set the parameter name.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    pub fn set_name(&mut self, ext: usize, name: impl Into<String>) {
        self.parameter_to_set(ext).set_name(name);
    }

    /// Set the epsilon used to compute numerical transformation steps.
    pub fn set_precision(&mut self, eps: f64) {
        self.precision.set_precision(eps);
    }

    /// External index → internal index. Returns None if fixed.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    #[expect(
        clippy::indexing_slicing,
        reason = "the documentation states this panic"
    )]
    pub fn int_of_ext(&self, ext: usize) -> Option<usize> {
        self.current_index().internal[ext]
    }

    /// Internal index → external index.
    ///
    /// # Panics
    /// Panics if the internal parameter index is out of range.
    #[must_use]
    #[expect(
        clippy::indexing_slicing,
        reason = "the documentation states this panic"
    )]
    pub fn ext_of_int(&self, int: usize) -> usize {
        self.current_index().external[int]
    }

    /// Transform a full internal vector to external values.
    ///
    /// # Panics
    /// Panics if the internal vector is too short for the variable parameters.
    #[must_use]
    pub fn transform(&self, internal: &[f64]) -> Vec<f64> {
        self.external_values(internal).collect()
    }

    /// Variable parameters appear in external order. Walking them in order also
    /// works after `parameter_mut` without rebuilding a stale index.
    #[expect(
        clippy::indexing_slicing,
        reason = "transform and MnFcn::call document the panic for a short vector"
    )]
    pub(crate) fn external_values<'a>(
        &'a self,
        internal: &'a [f64],
    ) -> impl Iterator<Item = f64> + 'a {
        let mut free = 0_usize;
        self.parameters.iter().enumerate().map(move |(ext, p)| {
            if p.is_fixed() {
                p.value()
            } else {
                let value = self.int2ext(ext, internal[free]);
                free = free.saturating_add(1);
                value
            }
        })
    }

    /// Transform a single internal value to external.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn int2ext(&self, ext: usize, internal: f64) -> f64 {
        let p = self.parameter(ext);
        if p.has_limits() {
            SinTransform.int2ext(internal, p.upper_limit(), p.lower_limit())
        } else if p.has_lower_limit() {
            SqrtLowTransform.int2ext(internal, p.upper_limit(), p.lower_limit())
        } else if p.has_upper_limit() {
            SqrtUpTransform.int2ext(internal, p.upper_limit(), p.lower_limit())
        } else {
            internal
        }
    }

    /// Transform a single external value to internal.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn ext2int(&self, ext: usize, value: f64) -> f64 {
        let p = self.parameter(ext);
        if p.has_limits() {
            SinTransform.ext2int(value, p.upper_limit(), p.lower_limit(), &self.precision)
        } else if p.has_lower_limit() {
            SqrtLowTransform.ext2int(value, p.upper_limit(), p.lower_limit(), &self.precision)
        } else if p.has_upper_limit() {
            SqrtUpTransform.ext2int(value, p.upper_limit(), p.lower_limit(), &self.precision)
        } else {
            value
        }
    }

    /// Derivative d(external)/d(internal) for parameter `ext`.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn dint2ext(&self, ext: usize, internal: f64) -> f64 {
        let p = self.parameter(ext);
        if p.has_limits() {
            SinTransform.dint2ext(internal, p.upper_limit(), p.lower_limit())
        } else if p.has_lower_limit() {
            SqrtLowTransform.dint2ext(internal, p.upper_limit(), p.lower_limit())
        } else if p.has_upper_limit() {
            SqrtUpTransform.dint2ext(internal, p.upper_limit(), p.lower_limit())
        } else {
            1.0
        }
    }

    /// Add the gradient term in the diagonal second-order chain rule.
    /// `jacobian_term` is the diagonal external curvature times the squared Jacobian.
    pub(crate) fn internal_curvature(
        &self,
        ext: usize,
        internal: f64,
        jacobian_term: f64,
        external_gradient: f64,
    ) -> f64 {
        let parameter = self.parameter(ext);
        let second_derivative = if parameter.has_limits() {
            -0.5 * (parameter.upper_limit() - parameter.lower_limit()) * internal.sin()
        } else if parameter.has_lower_limit() {
            (1.0 + internal * internal).powf(-1.5)
        } else if parameter.has_upper_limit() {
            -(1.0 + internal * internal).powf(-1.5)
        } else {
            0.0
        };
        if second_derivative == 0.0 {
            jacobian_term
        } else {
            jacobian_term + external_gradient * second_derivative
        }
    }

    /// Derivative d(internal)/d(external) for parameter `ext`.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn dext2int(&self, ext: usize, internal: f64) -> f64 {
        let p = self.parameter(ext);
        if p.has_limits() {
            return SinTransform::inverse_at_angle(
                internal,
                p.upper_limit(),
                p.lower_limit(),
                &self.precision,
            );
        }
        let d = self.dint2ext(ext, internal);
        if d.abs() > self.precision.eps2() {
            1.0 / d
        } else {
            0.0
        }
    }

    /// External error from the internal error `err`, as ROOT `MnUserTransformation::Int2extError`.
    /// The transform is not linear, so a parameter with limits takes the mean of the two
    /// one-sided changes of its external value at `internal + err` and `internal - err`.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    #[must_use]
    pub fn int2ext_error(&self, ext: usize, internal: f64, err: f64) -> f64 {
        let p = self.parameter(ext);
        if !p.has_lower_limit() && !p.has_upper_limit() {
            return err;
        }
        let ui = self.int2ext(ext, internal);
        let mut du1 = self.int2ext(ext, internal + err) - ui;
        let du2 = self.int2ext(ext, internal - err) - ui;
        if p.has_limits() && err > 1.0 {
            du1 = p.upper_limit() - p.lower_limit();
        }
        du1.abs().midpoint(du2.abs())
    }

    #[must_use]
    /// # Panics
    /// Panics if the vector length or either matrix dimension differs from the number of variable parameters.
    #[expect(clippy::indexing_slicing, reason = "the assertions check all lengths")]
    pub fn int2ext_covariance(&self, internal: &[f64], cov: &DMatrix<f64>) -> MnUserCovariance {
        let n = self.variable_parameters();
        assert_eq!(internal.len(), n, "internal vector size mismatch");
        assert_eq!(cov.nrows(), n, "covariance row size mismatch");
        assert_eq!(cov.ncols(), n, "covariance col size mismatch");

        let jac: Vec<f64> = (0..n)
            .map(|int| {
                let ext = self.ext_of_int(int);
                self.dint2ext(ext, internal[int])
            })
            .collect();

        let mut data = Vec::with_capacity(packed_len(n));
        for i in 0..n {
            for j in 0..=i {
                data.push(jac[i] * cov[(i, j)] * jac[j]);
            }
        }

        MnUserCovariance::from_vec(data, n)
    }

    #[must_use]
    /// # Panics
    /// Panics if the vector length or either matrix dimension differs from the number of variable parameters.
    #[expect(clippy::indexing_slicing, reason = "the assertions check all lengths")]
    pub fn ext2int_covariance(&self, internal: &[f64], cov: &DMatrix<f64>) -> MnUserCovariance {
        let n = self.variable_parameters();
        assert_eq!(internal.len(), n, "internal vector size mismatch");
        assert_eq!(cov.nrows(), n, "covariance row size mismatch");
        assert_eq!(cov.ncols(), n, "covariance col size mismatch");

        let jac_inv: Vec<f64> = (0..n)
            .map(|int| {
                let ext = self.ext_of_int(int);
                self.dext2int(ext, internal[int])
            })
            .collect();

        let mut data = Vec::with_capacity(packed_len(n));
        for i in 0..n {
            for j in 0..=i {
                data.push(jac_inv[i] * cov[(i, j)] * jac_inv[j]);
            }
        }

        MnUserCovariance::from_vec(data, n)
    }

    /// Add a new variable parameter. Returns external index.
    pub fn add(&mut self, param: MinuitParameter) -> usize {
        let ext = self.parameters.len();
        self.parameters.push(param);
        self.update_index(ext);
        ext
    }

    /// Fix parameter at external index. Removes from internal space.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    pub fn fix(&mut self, ext: usize) {
        self.parameter_to_set(ext).fix();
        self.update_index(ext);
    }

    /// Release parameter at external index. Adds back to internal space.
    ///
    /// # Panics
    /// Panics if the external parameter index is out of range.
    pub fn release(&mut self, ext: usize) {
        self.parameter_to_set(ext).release();
        self.update_index(ext);
    }

    fn update_index(&mut self, ext: usize) {
        // An earlier direct edit through parameter_mut may affect any index.
        let start = if self.index_is_stale { 0 } else { ext };
        self.index.update_from(&self.parameters, start);
        self.index_is_stale = false;
    }

    /// Build internal parameter vector from current external values.
    #[must_use]
    pub fn initial_internal_values(&self) -> Vec<f64> {
        self.current_index()
            .external
            .iter()
            .map(|&ext| {
                let p = self.parameter(ext);
                self.ext2int(ext, p.value())
            })
            .collect()
    }

    /// Build internal error vector from current external errors.
    #[must_use]
    pub fn initial_internal_errors(&self) -> Vec<f64> {
        self.current_index()
            .external
            .iter()
            .map(|&ext| {
                let p = self.parameter(ext);
                let int_val = self.ext2int(ext, p.value());
                let dx = self.dint2ext(ext, int_val);
                if dx > 0.0 { p.error() / dx } else { p.error() }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn editing_the_index_preserves_free_parameter_order(
            edits in proptest::collection::vec((0u8..6, 0usize..64), 1..100),
        ) {
            let mut t = MnUserTransformation::new(Vec::new());
            for (action, position) in edits {
                let n = t.parameters_len();
                let i = position % n.max(1);
                match action {
                    0 if n > 0 => t.fix(i),
                    1 if n > 0 => t.release(i),
                    2 if n > 0 => t.parameter_mut(i).fix(),
                    3 if n > 0 => t.parameter_mut(i).release(),
                    4 => { t.add(MinuitParameter::constant(n, "constant", 0.0)); }
                    _ => { t.add(MinuitParameter::new(n, "free", 1.0, 0.1)); }
                }

                // Reconstruct both directions independently from the flags.
                let index = t.current_index();
                let mut free = 0;
                for (ext, p) in t.parameters().iter().enumerate() {
                    if p.is_fixed() {
                        prop_assert_eq!(index.internal[ext], None);
                    } else {
                        prop_assert_eq!(index.internal[ext], Some(free));
                        prop_assert_eq!(index.external[free], ext);
                        free += 1;
                    }
                }
                prop_assert_eq!(index.external.len(), free);
                prop_assert_eq!(index.internal.len(), t.parameters_len());
            }
        }
    }

    #[test]
    fn variable_count() {
        let params = vec![
            MinuitParameter::new(0, "x", 1.0, 0.1),
            MinuitParameter::new(1, "y", 2.0, 0.2),
        ];
        let t = MnUserTransformation::new(params);
        assert_eq!(t.variable_parameters(), 2);
        assert_eq!(t.parameters_len(), 2);
    }

    #[test]
    fn fix_reduces_variable_count() {
        let params = vec![
            MinuitParameter::new(0, "x", 1.0, 0.1),
            MinuitParameter::new(1, "y", 2.0, 0.2),
        ];
        let mut t = MnUserTransformation::new(params);
        t.fix(0);
        assert_eq!(t.variable_parameters(), 1);
        assert_eq!(t.ext_of_int(0), 1); // internal 0 → external 1 (y)
    }

    #[test]
    fn bounded_transform_roundtrip() {
        let params = vec![MinuitParameter::with_limits(0, "x", 5.0, 0.1, 0.0, 10.0)];
        let t = MnUserTransformation::new(params);
        let int_val = t.ext2int(0, 5.0);
        let back = t.int2ext(0, int_val);
        assert!((back - 5.0).abs() < 1e-12);
    }

    #[test]
    fn unbounded_passthrough() {
        let pi = std::f64::consts::PI;
        let params = vec![MinuitParameter::new(0, "x", pi, 0.1)];
        let t = MnUserTransformation::new(params);
        assert!((t.ext2int(0, pi) - pi).abs() < 1e-15);
        assert!((t.int2ext(0, pi) - pi).abs() < 1e-15);
    }

    #[test]
    fn find_index_by_name() {
        let params = vec![
            MinuitParameter::new(0, "x", 1.0, 0.1),
            MinuitParameter::new(1, "y", 2.0, 0.2),
        ];
        let t = MnUserTransformation::new(params);
        assert_eq!(t.find_index("x"), Some(0));
        assert_eq!(t.find_index("y"), Some(1));
        assert_eq!(t.find_index("z"), None);
    }

    #[test]
    fn set_precision_updates_machine_precision() {
        let params = vec![MinuitParameter::new(0, "x", 1.0, 0.1)];
        let mut t = MnUserTransformation::new(params);
        t.set_precision(1.0e-12);
        assert!((t.precision().eps() - 1.0e-12).abs() < 1.0e-24);
    }

    #[test]
    fn bounded_covariance_is_independent_of_external_units() {
        for unit in [1.0, 1e-12] {
            let mut t = MnUserTransformation::new(vec![
                MinuitParameter::new(0, "fixed", 42.0, 1.0),
                MinuitParameter::with_limits(1, "x", 2.0 * unit, 0.1 * unit, 0.0, 4.0 * unit),
                MinuitParameter::new(2, "y", 1.0, 1.0),
            ]);
            t.fix(0);
            let u = t.initial_internal_values();
            let cov = DMatrix::from_row_slice(2, 2, &[unit * unit, 0.2 * unit, 0.2 * unit, 4.0]);
            let int = t.ext2int_covariance(&u, &cov);
            assert!((int.get(0, 0) - 0.25).abs() < 1e-12);
            assert!((int.get(1, 0) - 0.1).abs() < 1e-12);
            assert!((int.get(1, 1) - 4.0).abs() < 1e-12);
            let inv = SinTransform.dext2int(2.0 * unit, 4.0 * unit, 0.0, t.precision());
            assert!((inv * unit - 0.5).abs() < 1e-12);
            assert!(t.dext2int(1, std::f64::consts::PI) < 0.0);
            assert_eq!(t.dext2int(1, std::f64::consts::FRAC_PI_2), 0.0);
        }
    }

    #[test]
    fn int2ext_covariance_identity_for_unbounded() {
        let params = vec![
            MinuitParameter::new(0, "x", 1.0, 0.1),
            MinuitParameter::new(1, "y", 2.0, 0.2),
        ];
        let t = MnUserTransformation::new(params);
        let internal = t.initial_internal_values();
        let cov = DMatrix::from_row_slice(2, 2, &[1.0, 0.2, 0.2, 4.0]);
        let ucov = t.int2ext_covariance(&internal, &cov);
        assert!((ucov.get(0, 0) - 1.0).abs() < 1e-12);
        assert!((ucov.get(0, 1) - 0.2).abs() < 1e-12);
        assert!((ucov.get(1, 1) - 4.0).abs() < 1e-12);
    }

    #[test]
    fn setters_change_the_parameter_that_the_getters_read() {
        let mut t = MnUserTransformation::new(vec![
            MinuitParameter::new(0, "x", 2.0, 0.25),
            MinuitParameter::new(1, "y", 3.0, 0.5),
        ]);
        // Zero tolerance in this test: the setters and the getters copy the values.
        assert_eq!((t.value(1), t.error(1)), (3.0, 0.5));
        t.set_value(1, 4.0);
        t.set_error(1, 0.75);
        t.set_name(1, "slope");
        assert_eq!((t.value(1), t.error(1)), (4.0, 0.75));
        assert_eq!(t.index("slope"), Some(1));
        assert_eq!((t.value(0), t.error(0)), (2.0, 0.25));
        assert_eq!(t.index("x"), Some(0));
    }

    #[test]
    fn limit_setters_change_the_stated_bounds() {
        let bounds = |t: &MnUserTransformation| {
            let p = t.parameter(0);
            (
                p.has_lower_limit().then(|| p.lower_limit()),
                p.has_upper_limit().then(|| p.upper_limit()),
            )
        };
        let mut t = MnUserTransformation::new(vec![MinuitParameter::new(0, "x", 2.0, 0.25)]);
        t.set_limits(0, 1.0, 5.0);
        // Zero tolerance in this test: the limits are copied.
        assert_eq!(bounds(&t), (Some(1.0), Some(5.0)));
        t.remove_limits(0);
        assert_eq!(bounds(&t), (None, None));
        t.set_lower_limit(0, -1.0);
        assert_eq!(bounds(&t).0, Some(-1.0));
        t.remove_limits(0);
        t.set_upper_limit(0, 7.0);
        assert_eq!(bounds(&t).1, Some(7.0));
    }

    #[test]
    fn internal_errors_divide_by_the_slope_of_the_limit_transform() {
        let mut t = MnUserTransformation::new(vec![
            MinuitParameter::new(0, "fixed", 1.0, 9.0),
            MinuitParameter::new(1, "free", 1.0, 0.125),
            MinuitParameter::with_limits(2, "limited", 2.0, 0.5, 0.0, 4.0),
        ]);
        t.fix(0);
        // At the midpoint of [0, 4] the slope of the sine transform is half the width, 2.
        // Zero tolerance: both errors are powers of two, and so is the slope.
        assert_eq!(t.initial_internal_errors(), vec![0.125, 0.25]);
    }

    #[test]
    fn errors_in_external_order() {
        let t = MnUserTransformation::new(vec![
            MinuitParameter::new(0, "x", 1.0, 0.25),
            MinuitParameter::constant(1, "c", 3.0),
            MinuitParameter::new(2, "y", 2.0, 0.5),
        ]);
        // Zero tolerance: copies of the values.
        assert_eq!(t.errors(), [0.25, 0.0, 0.5]);
    }

    /// The second derivative of F(x(u)) is F'' x'^2 + F' x''. The kinds of limits differ in x''.
    #[test]
    fn internal_curvature_of_each_kind_of_limit() {
        let t = MnUserTransformation::new(vec![
            MinuitParameter::with_lower_limit(0, "low", 1.0, 0.1, 0.0),
            MinuitParameter::with_upper_limit(1, "up", 1.0, 0.1, 4.0),
            MinuitParameter::with_limits(2, "both", 1.0, 0.1, 0.0, 6.0),
            MinuitParameter::new(3, "free", 1.0, 0.1),
        ]);
        // u = sqrt(3) gives 1 + u^2 = 4, so x'' = 4^(-3/2) = 1/8 for a lower limit.
        let u = 3.0_f64.sqrt();
        // The sine map has x'' = -(6 - 0) / 2 * sin(u), and sin(pi / 6) = 1/2.
        let angle = std::f64::consts::FRAC_PI_6;
        for (ext, internal, second) in
            [(0, u, 0.125), (1, u, -0.125), (2, angle, -1.5), (3, u, 0.0)]
        {
            let curvature = t.internal_curvature(ext, internal, 10.0, 16.0);
            // The rounding of the square root, the sine and the power is a few 1e-16.
            assert!(
                (curvature - (10.0 + 16.0 * second)).abs() < 1e-13,
                "{ext}: {curvature}"
            );
        }
    }

    /// dx/du = u / sqrt(1 + u^2) for one limit, so its inverse at u = sqrt(3) is 2 / sqrt(3).
    #[test]
    fn dext2int_with_one_limit() {
        let t = MnUserTransformation::new(vec![MinuitParameter::with_lower_limit(
            0, "low", 1.0, 0.1, 0.0,
        )]);
        let u = 3.0_f64.sqrt();
        assert!((t.dext2int(0, u) - 2.0 / u).abs() < 1e-15);
        // The slope is zero at the limit, and its inverse does not exist. Zero stands for that.
        assert_eq!(t.dext2int(0, 0.0), 0.0);
    }

    /// The error of a parameter at its limit stays as it is, since dx/du is zero there.
    #[test]
    fn initial_internal_error_at_a_limit() {
        let t = MnUserTransformation::new(vec![MinuitParameter::with_lower_limit(
            0, "low", 2.0, 0.5, 2.0,
        )]);
        // Zero tolerance: a copy of the value.
        assert_eq!(t.initial_internal_errors(), [0.5]);
    }
}
