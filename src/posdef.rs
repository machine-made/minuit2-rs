//! Force a symmetric matrix to be positive-definite.
//!
//! Uses eigendecomposition to detect and correct non-positive-definite error
//! matrices by shifting eigenvalues.

use crate::precision::MnMachinePrecision;
use nalgebra::DMatrix;

/// Force `mat` to be positive-definite by raising its diagonal if needed.
///
/// Returns `(corrected_matrix, was_modified)`. The correction follows ROOT's
/// `MnPosDef`: a shift when a diagonal entry is not positive, then a scaling of
/// the diagonal when the normalized matrix still has an eigenvalue near zero.
///
/// # Panics
/// Panics if the matrix is not square.
#[must_use]
pub fn make_pos_def(mat: &DMatrix<f64>, prec: &MnMachinePrecision) -> (DMatrix<f64>, bool) {
    assert_eq!(mat.nrows(), mat.ncols(), "matrix must be square");
    let (corrected, _made_pos_def) = force_pos_def(mat.clone(), prec);
    let was_modified = corrected != *mat;
    (corrected, was_modified)
}

/// Apply ROOT `MnPosDef` (MnPosDef.cxx:28-102) to a square matrix.
///
/// The flag tells whether ROOT marks the matrix as made positive definite. It
/// stays false when a shift of the diagonal is enough, although the matrix changed.
#[expect(
    clippy::indexing_slicing,
    reason = "every index is below `n`, the dimension of the matrix"
)]
pub(crate) fn force_pos_def(
    mut matrix: DMatrix<f64>,
    precision: &MnMachinePrecision,
) -> (DMatrix<f64>, bool) {
    let n = matrix.nrows();
    if n == 0 {
        return (matrix, false);
    }
    if n == 1 {
        if matrix[(0, 0)] < precision.eps() {
            matrix[(0, 0)] = 1.0;
            return (matrix, true);
        }
        if matrix[(0, 0)] > precision.eps() {
            return (matrix, false);
        }
    }

    // A larger limit would also change the matrix of a strongly correlated fit,
    // and its errors would come out far too small.
    let epspdf = precision.eps2().max(1e-12);
    let minimum_diagonal = matrix.diagonal().min();
    let shift = if minimum_diagonal <= 0.0 {
        0.5 + epspdf - minimum_diagonal
    } else {
        0.0
    };
    for i in 0..n {
        matrix[(i, i)] += shift;
        if matrix[(i, i)] < 0.0 {
            matrix[(i, i)] = 1.0;
        }
    }
    let scale = matrix.diagonal().map(|value| 1.0 / value.sqrt());
    let normalized = DMatrix::from_fn(n, n, |i, j| matrix[(i, j)] * scale[i] * scale[j]);
    let eigenvalues = normalized.symmetric_eigen().eigenvalues;
    let pmin = eigenvalues.min();
    let pmax = eigenvalues.max().abs().max(1.0);
    if pmin > epspdf * pmax {
        // ROOT preserves the normal status when the initial diagonal shift suffices.
        return (matrix, false);
    }

    let addition = 0.001 * pmax - pmin;
    for i in 0..n {
        matrix[(i, i)] *= 1.0 + addition;
    }
    (matrix, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn already_posdef_unchanged() {
        // Identity matrix is already positive-definite
        let m = DMatrix::identity(3, 3);
        let prec = MnMachinePrecision::new();
        let (result, was_modified) = make_pos_def(&m, &prec);
        assert!(!was_modified);
        for i in 0..3 {
            for j in 0..3 {
                assert!((result[(i, j)] - m[(i, j)]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn non_posdef_gets_fixed() {
        // Matrix with a negative diagonal
        let mut m = DMatrix::identity(3, 3);
        m[(0, 0)] = -1.0;
        m[(0, 1)] = 0.5;
        m[(1, 0)] = 0.5;
        let prec = MnMachinePrecision::new();
        let (result, was_modified) = make_pos_def(&m, &prec);
        assert!(was_modified);

        // Check all eigenvalues of result are positive
        let eigen = result.symmetric_eigen();
        for ev in eigen.eigenvalues.iter() {
            assert!(*ev > 0.0, "eigenvalue {ev} should be positive");
        }
    }

    #[test]
    fn diagonal_matrix_with_zero() {
        let mut m = DMatrix::zeros(2, 2);
        m[(0, 0)] = 1.0;
        m[(1, 1)] = 0.0; // zero eigenvalue = not positive-definite
        let prec = MnMachinePrecision::new();
        let (result, was_modified) = make_pos_def(&m, &prec);
        assert!(was_modified);

        let eigen = result.symmetric_eigen();
        for ev in eigen.eigenvalues.iter() {
            assert!(*ev > 0.0, "eigenvalue {ev} should be positive");
        }
    }

    /// Lower triangles, status and values from ROOT 6.36.08 `MnPosDef`.
    #[test]
    #[expect(
        clippy::unreadable_literal,
        clippy::excessive_precision,
        reason = "values as ROOT prints them"
    )]
    fn corrections_match_root() {
        let half = 0.50000005960464478;
        for (input, expected, made) in [
            ([-1.0, 0.5, 1.0], [half, 0.5, 2.5000000596046448], false),
            ([1.0, 0.0, 0.0], [1.5000000596046448, 0.0, half], false),
            (
                [1.0, 1.2, 1.0],
                [1.2021999999999999, 1.2, 1.2021999999999999],
                true,
            ),
            (
                [1.0, 2.0, -3.0],
                [6.0104996818503036, 2.0, 0.66783336874952881],
                true,
            ),
            (
                [4.0, 1e-3, 1e-9],
                [63.312798756570956, 1e-3, 1.5828199689142739e-08],
                true,
            ),
        ] {
            let [a, b, d] = input;
            let matrix = DMatrix::from_row_slice(2, 2, &[a, b, b, d]);
            let (got, flag) = force_pos_def(matrix, &MnMachinePrecision::new());
            assert_eq!(flag, made, "{input:?}");
            for (value, root) in [got[(0, 0)], got[(1, 0)], got[(1, 1)]]
                .into_iter()
                .zip(expected)
            {
                assert!(
                    (value - root).abs() <= 1e-14 * root.abs(),
                    "{input:?}: {value} against ROOT {root}"
                );
            }
        }
    }

    #[test]
    fn one_parameter_is_set_to_one_like_root() {
        for (input, expected, made) in [(-2.0, 1.0, true), (0.0, 1.0, true), (3.0, 3.0, false)] {
            let matrix = DMatrix::from_element(1, 1, input);
            let (got, flag) = force_pos_def(matrix, &MnMachinePrecision::new());
            assert_eq!(got[(0, 0)], expected);
            assert_eq!(flag, made);
        }
    }

    /// A correlation of 0.9999997 is far from singular in double precision.
    #[test]
    fn a_strong_correlation_is_left_alone() {
        let d = 5e-7;
        let matrix = DMatrix::from_row_slice(2, 2, &[2.0, 2.0 * d - 2.0, 2.0 * d - 2.0, 2.0]);
        let (got, made) = force_pos_def(matrix.clone(), &MnMachinePrecision::new());
        assert!(!made);
        assert_eq!(got, matrix);
    }
}
