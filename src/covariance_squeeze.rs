// SPDX-License-Identifier: LGPL-2.1-or-later
//! Remove a parameter from a covariance/Hessian matrix.
//!
//! Three covariance squeeze operations:
//! 1. Squeeze a `DMatrix` (remove row/col n)
//! 2. Squeeze an `MnUserCovariance` (invert → squeeze Hessian → invert back)
//! 3. Squeeze a `MinimumError` (extract Hessian → squeeze → invert → new `MinimumError`)

use nalgebra::DMatrix;

use crate::minimum::error::MinimumError;
use crate::user_covariance::MnUserCovariance;

/// Remove row and column `n` from a square matrix.
///
/// # Panics
/// Panics if `n` is outside the rows. The matrix must be square: a matrix with fewer columns
/// than rows can panic when the function reads a column that does not exist.
#[must_use]
pub fn squeeze_matrix(mat: &DMatrix<f64>, n: usize) -> DMatrix<f64> {
    let dim = mat.nrows();
    assert!(n < dim, "index {n} out of range for {dim}x{dim} matrix");
    mat.clone().remove_row(n).remove_column(n)
}

/// Squeeze a user covariance matrix: invert → remove row/col → invert back.
///
/// If inversion fails, returns a diagonal matrix from the remaining elements.
///
/// # Panics
/// Panics if `n` is outside the covariance matrix.
#[must_use]
pub fn squeeze_user_covariance(cov: &MnUserCovariance, n: usize) -> MnUserCovariance {
    let nrow = cov.nrow();
    assert!(
        n < nrow,
        "index {n} out of range for {nrow}x{nrow} covariance"
    );

    // Invert to get Hessian
    let Some(hessian) = cov.to_matrix().try_inverse() else {
        // Inversion failure keeps the diagonal of the remaining elements.
        return make_diagonal_user_cov(cov, n);
    };

    // Squeeze the Hessian
    let squeezed_h = squeeze_matrix(&hessian, n);

    // Invert back to covariance
    let Some(squeezed_cov) = squeezed_h.try_inverse() else {
        return make_diagonal_user_cov(cov, n);
    };

    // Convert back to MnUserCovariance
    let mut result = MnUserCovariance::new(squeezed_cov.nrows());
    for (col, column) in squeezed_cov.column_iter().enumerate() {
        for (row, &value) in column.iter().enumerate().take(col.saturating_add(1)) {
            result.set(row, col, value);
        }
    }
    result
}

/// Squeeze a `MinimumError`: extract Hessian → squeeze → invert → new error.
///
/// # Panics
/// Panics if `n` is outside the matrix, or the matrix has fewer columns than rows.
#[must_use]
pub fn squeeze_error(err: &MinimumError, n: usize) -> MinimumError {
    let mat = err.matrix();
    let dim = mat.nrows();
    assert!(
        n < dim,
        "index {n} out of range for {dim}x{dim} error matrix"
    );

    // Get Hessian (inverse of error matrix)
    let Some(hessian) = mat.clone().try_inverse() else {
        // Inversion failure keeps the squeezed covariance.
        let squeezed = squeeze_matrix(mat, n);
        return MinimumError::new(squeezed, err.dcovar());
    };

    // Squeeze the Hessian
    let squeezed_h = squeeze_matrix(&hessian, n);

    // Invert back to covariance
    if let Some(cov) = squeezed_h.try_inverse() {
        MinimumError::new(cov, err.dcovar())
    } else {
        // Fallback: use diagonal
        let diag = DMatrix::from_diagonal(&mat.diagonal().remove_row(n));
        MinimumError::new(diag, err.dcovar())
    }
}

/// Fallback: create diagonal `MnUserCovariance` from remaining elements.
fn make_diagonal_user_cov(cov: &MnUserCovariance, skip: usize) -> MnUserCovariance {
    let kept: Vec<f64> = (0..cov.nrow())
        .filter(|&i| i != skip)
        .map(|i| cov.get(i, i))
        .collect();
    let mut result = MnUserCovariance::new(kept.len());
    for (i, value) in kept.into_iter().enumerate() {
        result.set(i, i, value);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squeeze_3x3_to_2x2() {
        // Remove middle row/col from:
        // [[1, 2, 3],
        //  [4, 5, 6],
        //  [7, 8, 9]]
        let mat = DMatrix::from_row_slice(3, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let squeezed = squeeze_matrix(&mat, 1);
        assert_eq!(squeezed.nrows(), 2);
        assert!((squeezed[(0, 0)] - 1.0).abs() < 1e-15);
        assert!((squeezed[(0, 1)] - 3.0).abs() < 1e-15);
        assert!((squeezed[(1, 0)] - 7.0).abs() < 1e-15);
        assert!((squeezed[(1, 1)] - 9.0).abs() < 1e-15);
    }

    #[test]
    fn squeeze_first_element() {
        let mat = DMatrix::from_row_slice(3, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let squeezed = squeeze_matrix(&mat, 0);
        assert_eq!(squeezed.nrows(), 2);
        assert!((squeezed[(0, 0)] - 5.0).abs() < 1e-15);
        assert!((squeezed[(0, 1)] - 6.0).abs() < 1e-15);
        assert!((squeezed[(1, 0)] - 8.0).abs() < 1e-15);
        assert!((squeezed[(1, 1)] - 9.0).abs() < 1e-15);
    }

    #[test]
    fn squeeze_error_preserves_structure() {
        // Create a valid 3x3 covariance (positive definite)
        let mut mat = DMatrix::zeros(3, 3);
        mat[(0, 0)] = 2.0;
        mat[(1, 1)] = 3.0;
        mat[(2, 2)] = 4.0;
        mat[(0, 1)] = 0.5;
        mat[(1, 0)] = 0.5;
        let err = MinimumError::new(mat, 0.0);

        let squeezed = squeeze_error(&err, 1);
        assert_eq!(squeezed.matrix().nrows(), 2);
    }

    /// A covariance without an inverse keeps the variances of the other parameters.
    #[test]
    fn singular_user_covariance_keeps_the_other_variances() {
        let mut cov = MnUserCovariance::new(3);
        cov.set(0, 0, 2.0);
        cov.set(2, 2, 5.0);
        let squeezed = squeeze_user_covariance(&cov, 1);
        assert_eq!(squeezed.nrow(), 2);
        // Zero tolerance: the entries are copied.
        assert_eq!((squeezed.get(0, 0), squeezed.get(1, 1)), (2.0, 5.0));
        assert_eq!(squeezed.get(0, 1), 0.0);
    }
}
