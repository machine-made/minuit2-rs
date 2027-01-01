// SPDX-License-Identifier: LGPL-2.1-or-later
//! ROOT v6-42-02, `math/minuit2/test/testMinuit2.cxx`, both
//! `SecondDerivativeAlwaysVanishes` cases.
use std::cell::Cell;

use minuit2::{FCN, MnHesse, MnMigrad};
use nalgebra::DMatrix;

struct Coupled {
    sparse: bool,
    calls: Cell<usize>,
}

impl FCN for Coupled {
    fn value(&self, p: &[f64]) -> f64 {
        self.calls.set(self.calls.get() + 1);
        let (a, b, c) = (p[0], p[1], p[2]);
        (a - 1.0).powi(2)
            + (a - c).powi(2)
            + (c - 1.0).powi(2)
            + (b - c).powi(2)
            + (b - 1.0).powi(2)
    }

    fn second_derivative_always_vanishes(&self, i: usize, j: usize) -> bool {
        assert_ne!(i, j);
        self.sparse && matches!((i, j), (0, 1) | (1, 0))
    }
}

fn hessian(sparse: bool, fix_a: bool) -> (DMatrix<f64>, usize) {
    let fcn = Coupled {
        sparse,
        calls: Cell::new(0),
    };
    let migrad = MnMigrad::new()
        .add("a", if fix_a { 1.0 } else { 0.5 }, 0.1)
        .add("b", 0.5, 0.1)
        .add("c", 0.5, 0.1);
    let migrad = if fix_a { migrad.fix(0) } else { migrad };
    let minimum = migrad.minimize(&fcn);
    assert!(minimum.is_valid());
    fcn.calls.set(0);
    let result = MnHesse::new().calculate(&fcn, &minimum);
    assert!(result.is_valid());
    let calls = fcn.calls.get();
    assert_eq!(result.nfcn(), minimum.nfcn() + calls);
    (result.state().error().hessian().expect("invertible"), calls)
}

#[test]
fn a_known_zero_saves_the_mixed_probe() {
    let (dense, dense_calls) = hessian(false, false);
    let (sparse, sparse_calls) = hessian(true, false);
    let expected = DMatrix::from_row_slice(3, 3, &[4., 0., -2., 0., 4., -2., -2., -2., 6.]);
    // ROOT allows 1e-5 for finite differences and only 1e-12 for the
    // inverse-covariance round trip of an explicitly zero entry.
    assert!((&dense - &expected).amax() <= 1e-5);
    assert!((&sparse - &expected).amax() <= 1e-5);
    assert!(sparse[(0, 1)].abs() <= 1e-12);
    assert_eq!(sparse_calls + 1, dense_calls);
}

#[test]
fn fixing_the_first_parameter_preserves_the_external_pair() {
    // Internal (0, 1) now means external (b, c), whose derivative is -2.
    let (sparse, calls) = hessian(true, true);
    let (dense, dense_calls) = hessian(false, true);
    let expected = DMatrix::from_row_slice(2, 2, &[4., -2., -2., 6.]);
    // Same finite-difference tolerance as the three-parameter regression.
    assert!((&sparse - expected).amax() <= 1e-5);
    assert_eq!(sparse.map(f64::to_bits), dense.map(f64::to_bits));
    assert_eq!(calls, dense_calls);
}

#[test]
fn a_separable_fit_saves_one_call_per_unordered_pair() {
    struct Separable;
    impl FCN for Separable {
        fn value(&self, p: &[f64]) -> f64 {
            p.iter().map(|x| x * x).sum()
        }

        fn second_derivative_always_vanishes(&self, i: usize, j: usize) -> bool {
            assert_ne!(i, j);
            true
        }
    }

    // Start both Hesse passes at the very same minimum. Closure objectives
    // use the default (dense) implementation.
    let dense = |p: &[f64]| Separable.value(p);
    let n = 8;
    let fit = (0..n).fold(MnMigrad::new(), |fit, i| fit.add(format!("x{i}"), 0.5, 0.1));
    let minimum = fit.minimize(&dense);
    assert!(minimum.is_valid());
    let full = MnHesse::new().calculate(&dense, &minimum);
    let sparse = MnHesse::new().calculate(&Separable, &minimum);
    assert!(full.is_valid() && sparse.is_valid());
    assert_eq!(sparse.nfcn() + n * (n - 1) / 2, full.nfcn());
    let hessian = sparse.state().error().hessian().expect("invertible");
    // The same finite-difference bound as the upstream quadratic above.
    assert!((hessian - DMatrix::identity(n, n) * 2.0).amax() <= 1e-5);
}
