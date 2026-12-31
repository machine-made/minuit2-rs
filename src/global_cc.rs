// SPDX-License-Identifier: LGPL-2.1-or-later
//! Global correlation coefficients from a covariance matrix.
//!
//! Computes `gcc(i) = sqrt(1 - 1/(V_inv(i,i) * V(i,i)))`, which measures how
//! correlated each parameter is with all others combined.

use nalgebra::DMatrix;

use crate::user_covariance::MnUserCovariance;

/// Compute global correlation coefficients from a covariance matrix.
///
/// Returns `(coefficients, is_valid)`. If the matrix cannot be inverted,
/// returns zeros and `is_valid = false`.
///
/// # Panics
/// Panics if the covariance matrix is not square.
#[must_use]
pub fn global_correlation_coefficients(cov: &DMatrix<f64>) -> (Vec<f64>, bool) {
    assert_eq!(cov.nrows(), cov.ncols(), "covariance matrix must be square");
    coefficients(cov.clone(), diagonal(cov))
}

/// Transfer the temporary dense matrix to the inverter. The packed input
/// already holds the original variances needed after inversion.
pub(crate) fn from_packed_covariance(cov: &MnUserCovariance) -> (Vec<f64>, bool) {
    coefficients(cov.to_matrix(), (0..cov.nrow()).map(|i| cov.get(i, i)))
}

// A dense square matrix has one diagonal entry every n + 1 elements.
// Borrow the entries directly instead of allocating two diagonal vectors.
fn diagonal(matrix: &DMatrix<f64>) -> impl Iterator<Item = f64> + '_ {
    matrix
        .as_slice()
        .iter()
        .step_by(matrix.nrows().saturating_add(1))
        .copied()
}

fn coefficients(cov: DMatrix<f64>, variances: impl Iterator<Item = f64>) -> (Vec<f64>, bool) {
    let n = cov.nrows();
    let Some(inv) = cov.try_inverse() else {
        return (vec![0.0; n], false);
    };

    let mut gcc = Vec::with_capacity(n);
    let mut valid = true;

    for (inverse, variance) in diagonal(&inv).zip(variances) {
        let denom = inverse * variance;
        if denom < 1.0 {
            // Rounding: correlation should be 0 if denom < 1
            gcc.push(0.0);
        } else {
            gcc.push((1.0 - 1.0 / denom).sqrt());
        }
    }

    // Check for NaN (shouldn't happen with the guard, but be safe)
    if gcc.iter().any(|&g| g.is_nan()) {
        valid = false;
    }

    (gcc, valid)
}

/// Return whether inversion succeeds and the computed correlation coefficients contain no NaN values.
///
/// # Panics
/// Panics if the covariance matrix is not square.
#[must_use]
pub fn is_valid(cov: &DMatrix<f64>) -> bool {
    global_correlation_coefficients(cov).1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonal_has_zero_correlation() {
        // Diagonal covariance → no correlations
        let cov = DMatrix::from_diagonal_element(3, 3, 1.0);
        let (gcc, valid) = global_correlation_coefficients(&cov);
        assert!(valid);
        for &g in &gcc {
            assert!(g.abs() < 1e-12, "diagonal should give gcc=0, got {g}");
        }
    }

    #[test]
    fn correlated_2x2() {
        // V = [[1, 0.8], [0.8, 1]] → known correlation
        let mut cov = DMatrix::zeros(2, 2);
        cov[(0, 0)] = 1.0;
        cov[(0, 1)] = 0.8;
        cov[(1, 0)] = 0.8;
        cov[(1, 1)] = 1.0;

        let (gcc, valid) = global_correlation_coefficients(&cov);
        assert!(valid);
        // For 2x2, gcc(i) = |rho| = 0.8
        assert!(
            (gcc[0] - 0.8).abs() < 1e-10,
            "gcc[0] should be 0.8, got {}",
            gcc[0]
        );
        assert!(
            (gcc[1] - 0.8).abs() < 1e-10,
            "gcc[1] should be 0.8, got {}",
            gcc[1]
        );
    }

    #[test]
    fn singular_matrix_returns_invalid() {
        let cov = DMatrix::zeros(2, 2);
        let (_, valid) = global_correlation_coefficients(&cov);
        assert!(!valid);
    }

    #[test]
    fn is_valid_needs_an_inverse() {
        assert!(is_valid(&DMatrix::identity(2, 2)));
        assert!(!is_valid(&DMatrix::zeros(2, 2)));
    }
}
