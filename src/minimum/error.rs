// SPDX-License-Identifier: LGPL-2.1-or-later
//! Error matrix (inverse Hessian) at the minimum.
//!
//! The stored matrix is an internal inverse Hessian.
//! External covariance also needs the coordinate Jacobian and scaling by twice the objective error definition.
//! Status flags track how it was obtained and whether it is reliable.

use nalgebra::DMatrix;

/// How the error matrix was obtained.
/// # Examples
///
/// ```
/// use minuit2::minimum::error::{MinimumError, ErrorMatrixStatus};
/// let e = MinimumError::from_diagonal(1);
/// assert_eq!(e.status(), ErrorMatrixStatus::ApproximateFromSteps);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorMatrixStatus {
    /// Not calculated yet.
    NotAvailable,
    /// Approximation from initial step sizes.
    ApproximateFromSteps,
    /// Forced positive-definite (may not be accurate).
    MadePositiveDefinite,
    /// Full accurate calculation.
    Accurate,
}

/// Internal inverse Hessian with flags describing its availability and validity.
/// # Examples
///
/// ```
/// use minuit2::minimum::error::MinimumError;
/// use nalgebra::DMatrix;
/// let error = MinimumError::new(DMatrix::identity(2, 2), 0.0);
/// assert!(error.is_accurate());
/// assert_eq!(error.matrix().nrows(), 2);
/// ```
#[derive(Debug, Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "the public signature stays as it is"
)]
pub struct MinimumError {
    /// Inverse Hessian matrix in internal space.
    matrix: DMatrix<f64>,
    /// The Dcovar value (distance from full covariance).
    dcovar: f64,
    /// Status of the error matrix calculation.
    status: ErrorMatrixStatus,
    /// Whether the Hessian was inverted successfully.
    hesse_failed: bool,
    /// Whether the matrix was made positive definite.
    made_pos_def: bool,
    /// Whether the inversion was valid.
    invert_failed: bool,
    /// Whether a builder reached the call limit while forming this matrix.
    reached_call_limit: bool,
    /// Valid overall.
    valid: bool,
}

impl MinimumError {
    /// Create an identity inverse Hessian marked as an approximation from steps.
    #[must_use]
    pub fn from_diagonal(n: usize) -> Self {
        Self {
            matrix: DMatrix::identity(n, n),
            dcovar: 1.0,
            status: ErrorMatrixStatus::ApproximateFromSteps,
            hesse_failed: false,
            made_pos_def: false,
            invert_failed: false,
            reached_call_limit: false,
            valid: true,
        }
    }

    /// An error matrix that was never computed, as ROOT's default `MinimumError`:
    /// status `NotAvailable`, not valid, and no failure flag set.
    #[must_use]
    pub(crate) fn not_available(n: usize) -> Self {
        Self {
            matrix: DMatrix::identity(n, n),
            dcovar: 1.0,
            status: ErrorMatrixStatus::NotAvailable,
            hesse_failed: false,
            made_pos_def: false,
            invert_failed: false,
            reached_call_limit: false,
            valid: false,
        }
    }

    /// Create from a full inverse Hessian matrix.
    #[must_use]
    pub fn new(matrix: DMatrix<f64>, dcovar: f64) -> Self {
        Self {
            matrix,
            dcovar,
            status: ErrorMatrixStatus::Accurate,
            hesse_failed: false,
            made_pos_def: false,
            invert_failed: false,
            reached_call_limit: false,
            valid: true,
        }
    }

    /// Return the internal inverse Hessian, before scaling by twice the objective error definition.
    #[must_use]
    pub fn matrix(&self) -> &DMatrix<f64> {
        &self.matrix
    }

    /// Return the dimensionless covariance change estimate.
    #[must_use]
    pub fn dcovar(&self) -> f64 {
        self.dcovar
    }

    /// Get the status of the error matrix.
    #[must_use]
    pub fn status(&self) -> ErrorMatrixStatus {
        self.status
    }

    /// Set how the matrix was obtained.
    pub fn set_status(&mut self, status: ErrorMatrixStatus) {
        self.status = status;
    }

    /// Return whether the inverse Hessian is marked valid.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    /// Whether the matrix is a complete one: computed without a failure or a correction, and with a
    /// change estimate ([`dcovar`](Self::dcovar)) below 0.1, as in ROOT.
    ///
    /// An error matrix that stopped at the call limit is never accurate.
    #[must_use]
    pub fn is_accurate(&self) -> bool {
        // ROOT MinimumError.h:83. A failure has its own status there, here it clears `valid`.
        // A forced matrix has its own status too, here the flag `made_pos_def`.
        self.status == ErrorMatrixStatus::Accurate
            && self.valid
            && !self.made_pos_def
            && self.dcovar < 0.1
    }

    /// Return whether no positive definite correction was made; this does not check eigenvalues.
    #[must_use]
    pub fn is_pos_def(&self) -> bool {
        !self.made_pos_def
    }

    /// Check if the Hessian calculation failed.
    #[must_use]
    pub fn hesse_failed(&self) -> bool {
        self.hesse_failed
    }

    /// Set the Hessian failure flag and clear validity when it is true.
    pub fn set_hesse_failed(&mut self, failed: bool) {
        self.hesse_failed = failed;
        if failed {
            self.valid = false;
        }
    }

    /// Return whether matrix inversion failed.
    #[must_use]
    pub fn invert_failed(&self) -> bool {
        self.invert_failed
    }

    /// Return whether matrix construction reached its call limit.
    #[must_use]
    pub fn has_reached_call_limit(&self) -> bool {
        self.reached_call_limit
    }

    /// Set the call limit flag and clear validity when it is true.
    pub fn set_reached_call_limit(&mut self, reached: bool) {
        self.reached_call_limit = reached;
        if reached {
            self.valid = false;
        }
    }

    /// Return the matrix validity flag, also used to report availability.
    #[must_use]
    pub fn is_available(&self) -> bool {
        self.valid
    }

    /// Return whether the matrix was forced positive definite.
    #[must_use]
    pub fn is_made_pos_def(&self) -> bool {
        self.made_pos_def
    }

    /// Return the inversion failure flag; this does not check eigenvalues.
    #[must_use]
    pub fn is_not_pos_def(&self) -> bool {
        self.invert_failed
    }

    /// Set the positive definite correction flag and update the matrix status.
    pub fn set_made_pos_def(&mut self, made: bool) {
        self.made_pos_def = made;
        if made {
            self.status = ErrorMatrixStatus::MadePositiveDefinite;
        }
    }

    /// Set the inversion failure flag and clear validity when it is true.
    pub fn set_invert_failed(&mut self, failed: bool) {
        self.invert_failed = failed;
        if failed {
            self.valid = false;
        }
    }

    /// Inverse of the error matrix = the Hessian itself.
    #[must_use]
    pub fn hessian(&self) -> Option<DMatrix<f64>> {
        self.matrix.clone().try_inverse()
    }

    /// Invert a matrix and return `None` on failure.
    #[must_use]
    pub fn invert_matrix(matrix: &DMatrix<f64>) -> Option<DMatrix<f64>> {
        matrix.clone().try_inverse()
    }

    /// Debug rendering helper.
    #[must_use]
    pub fn print(&self) -> String {
        format!(
            "MinimumError(valid={}, accurate={}, made_pos_def={}, invert_failed={}, dcovar={:.6e})",
            self.is_valid(),
            self.is_accurate(),
            self.is_made_pos_def(),
            self.invert_failed(),
            self.dcovar()
        )
    }

    /// Compatibility shim for a heuristic parser false positive in upstream header extraction.
    #[must_use]
    pub fn tmp(&self) -> Option<DMatrix<f64>> {
        self.hessian()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn not_available_has_no_matrix_and_no_failure_flag() {
        let error = MinimumError::not_available(3);
        assert_eq!(error.status(), ErrorMatrixStatus::NotAvailable);
        assert!(!error.is_valid());
        assert!(!error.is_available());
        assert!(!error.is_accurate());
        assert!(!error.invert_failed());
        assert!(!error.is_not_pos_def());
        assert!(!error.hesse_failed());
        assert!(!error.is_made_pos_def());
        assert!(!error.has_reached_call_limit());
        assert_eq!(error.matrix().nrows(), 3);
    }

    /// ROOT's limit of 0.1 itself is not accurate.
    #[test]
    fn a_matrix_that_still_changes_is_not_accurate() {
        for (dcovar, accurate) in [(0.0, true), (0.1_f64.next_down(), true), (0.1, false)] {
            let error = MinimumError::new(DMatrix::identity(2, 2), dcovar);
            assert_eq!(error.is_accurate(), accurate, "{dcovar}");
        }
    }

    #[test]
    fn a_failed_inversion_is_not_accurate() {
        let mut error = MinimumError::new(DMatrix::identity(2, 2), 0.0);
        error.set_invert_failed(true);
        assert!(!error.is_accurate());
    }

    #[test]
    fn a_corrected_matrix_is_not_reported_as_positive_definite() {
        let mut error = MinimumError::new(DMatrix::identity(2, 2), 0.0);
        assert!(error.is_pos_def() && error.is_available());
        error.set_made_pos_def(true);
        assert!(!error.is_pos_def());
        assert_eq!(error.status(), ErrorMatrixStatus::MadePositiveDefinite);
        error.set_status(ErrorMatrixStatus::ApproximateFromSteps);
        assert_eq!(error.status(), ErrorMatrixStatus::ApproximateFromSteps);
        assert!(!error.is_not_pos_def());
        error.set_invert_failed(true);
        assert!(error.is_not_pos_def() && !error.is_available());
    }

    /// The matrix [[2, 1], [1, 1]] has the inverse [[1, -1], [-1, 2]].
    #[test]
    fn the_hessian_is_the_inverse_of_the_matrix() {
        let matrix = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 1.0]);
        let inverse = DMatrix::from_row_slice(2, 2, &[1.0, -1.0, -1.0, 2.0]);
        let error = MinimumError::new(matrix.clone(), 0.0);
        // Zero tolerance: small integers and halves have no rounding errors.
        assert_eq!(MinimumError::invert_matrix(&matrix), Some(inverse.clone()));
        assert_eq!(error.hessian(), Some(inverse.clone()));
        assert_eq!(error.tmp(), Some(inverse));
        assert_eq!(MinimumError::invert_matrix(&DMatrix::zeros(2, 2)), None);
    }

    #[test]
    fn print_names_each_flag() {
        let mut error = MinimumError::new(DMatrix::identity(1, 1), 0.25);
        error.set_invert_failed(true);
        assert_eq!(
            error.print(),
            "MinimumError(valid=false, accurate=false, made_pos_def=false, invert_failed=true, \
             dcovar=2.500000e-1)"
        );
    }
}
