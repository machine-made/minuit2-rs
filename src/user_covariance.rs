// SPDX-License-Identifier: LGPL-2.1-or-later
use nalgebra::DMatrix;

/// User-level covariance matrix stored as lower triangle.
///
/// Stores a symmetric matrix as `n * (n + 1) / 2` entries: its lower triangle, row by row.
/// Three parameters give `[c00, c10, c11, c20, c21, c22]`.
/// Each entry has the product of the corresponding external parameter units.
/// # Examples
///
/// ```
/// use minuit2::MnUserCovariance;
/// let mut cov = MnUserCovariance::new(2);
/// cov.set(0, 1, 0.25);
/// assert!((cov.get(1, 0) - 0.25).abs() < 1e-12);
/// assert_eq!(cov.size(), 3);
/// ```
#[derive(Debug, Clone)]
pub struct MnUserCovariance {
    data: Vec<f64>,
    nrow: usize,
}

impl MnUserCovariance {
    /// Create a zero covariance matrix for `n` parameters.
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            data: vec![0.0; packed_len(n)],
            nrow: n,
        }
    }

    /// Create from the lower triangle, row by row.
    ///
    /// # Panics
    /// Panics if the data length differs from `n * (n + 1) / 2`.
    #[must_use]
    pub fn from_vec(data: Vec<f64>, n: usize) -> Self {
        assert_eq!(data.len(), packed_len(n), "data size mismatch");
        Self { data, nrow: n }
    }

    /// Get the number of rows (parameters).
    #[must_use]
    pub fn nrow(&self) -> usize {
        self.nrow
    }

    /// Access element (row, col). Symmetric: (i,j) == (j,i).
    ///
    /// # Panics
    /// Panics if the computed packed index is outside the stored covariance data.
    #[must_use]
    #[expect(
        clippy::indexing_slicing,
        reason = "the documentation states this panic"
    )]
    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.data[packed_index(row, col)]
    }

    /// Set element (row, col). Also sets (col, row).
    ///
    /// # Panics
    /// Panics if the computed packed index is outside the stored covariance data.
    #[expect(
        clippy::indexing_slicing,
        reason = "the documentation states this panic"
    )]
    pub fn set(&mut self, row: usize, col: usize, val: f64) {
        self.data[packed_index(row, col)] = val;
    }

    /// The full symmetric matrix.
    pub(crate) fn to_matrix(&self) -> DMatrix<f64> {
        DMatrix::from_fn(self.nrow, self.nrow, |row, col| self.get(row, col))
    }

    /// Get the lower triangle, row by row.
    #[must_use]
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Return the lower triangle, row by row, to change it.
    pub fn data_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Multiply every covariance entry by the supplied dimensionless factor.
    pub fn scale(&mut self, value: f64) {
        for x in &mut self.data {
            *x *= value;
        }
    }

    /// Return the number of stored entries.
    #[must_use]
    pub fn size(&self) -> usize {
        self.data.len()
    }
}

/// Number of entries in the packed triangle of an `n` by `n` matrix.
pub(crate) fn packed_len(n: usize) -> usize {
    n.saturating_mul(n.saturating_add(1)) / 2
}

/// Position of a symmetric element in the packed triangle.
///
/// An index too large for `usize` gives a position outside any stored triangle.
pub(crate) fn packed_index(row: usize, col: usize) -> usize {
    packed_len(row.max(col)).saturating_add(row.min(col))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_access() {
        let mut cov = MnUserCovariance::new(3);
        cov.set(0, 1, 0.5);
        assert!((cov.get(0, 1) - 0.5).abs() < 1e-15);
        assert!((cov.get(1, 0) - 0.5).abs() < 1e-15);
    }

    #[test]
    fn diagonal() {
        let mut cov = MnUserCovariance::new(2);
        cov.set(0, 0, 1.0);
        cov.set(1, 1, 4.0);
        assert!((cov.get(0, 0) - 1.0).abs() < 1e-15);
        assert!((cov.get(1, 1) - 4.0).abs() < 1e-15);
    }

    #[test]
    fn data_length() {
        let cov = MnUserCovariance::new(4);
        assert_eq!(cov.data().len(), 10); // 4*5/2
    }

    #[test]
    fn scale_multiplies_each_entry() {
        let mut cov = MnUserCovariance::from_vec(vec![1.0, -2.0, 8.0], 2);
        cov.scale(0.25);
        // Zero tolerance: a power of two times a power of two.
        assert_eq!(cov.data(), [0.25, -0.5, 2.0]);
    }
}
