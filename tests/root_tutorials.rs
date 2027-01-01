// SPDX-License-Identifier: LGPL-2.1-or-later
//! ROOT v6-36-08 and v6-42-02, math/minuit2/test/MnTutorial.
//! Both releases give the same counts. Verify the quadratic solutions
//! independently using their exact curvature and the profile x² = Up.

use minuit2::{FCN, FCNGradient, FunctionMinimum, MnHesse, MnMigrad, MnMinos};

struct Square(f64);

impl FCN for Square {
    fn value(&self, p: &[f64]) -> f64 {
        p[0] * p[0]
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn error_def(&self) -> f64 {
        self.0
    }
}

impl FCNGradient for Square {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        vec![2.0 * p[0]]
    }
}

#[test]
fn quad1_minos_intervals_scale_with_the_error_definition() {
    let mut f = Square(1.0);
    let mut fit = MnMigrad::new().add("x", 1.0, 0.1).minimize_grad(&f);
    assert!(fit.is_valid());
    assert_eq!(fit.nfcn(), 15);
    // ROOT stops at |x| = 8.27e-11. This also bounds the displacement
    // of the reported intervals from the exact endpoints.
    assert!(fit.params()[0].abs() < 1e-9);
    for radius in [1.0, 2.0] {
        f.0 = radius * radius;
        // Rust stores Up on the minimum used by MINOS.
        fit.set_error_def(f.0);
        let interval = MnMinos::new(&f, &fit).minos(0);
        assert!(interval.is_valid());
        assert!((interval.lower_error() + radius).abs() < 1e-9);
        assert!((interval.upper_error() - radius).abs() < 1e-9);
    }
}

struct Quad;

impl FCN for Quad {
    fn value(&self, point: &[f64]) -> f64 {
        // Keep the order of additions in the repeated four-dimensional blocks.
        point
            .as_chunks::<4>()
            .0
            .iter()
            .fold(0.0, |sum, &[x, y, z, w]| {
                let form = 21.0 * x * x + 20.0 * y * y + 19.0 * z * z - 14.0 * x * z - 20.0 * y * z;
                sum + (1.0 / 70.0) * form + w * w
            })
    }

    fn has_gradient(&self) -> bool {
        true
    }
}

impl FCNGradient for Quad {
    fn gradient(&self, point: &[f64]) -> Vec<f64> {
        let [x, y, z, w] = point.as_chunks::<4>().0[0];
        vec![
            (1.0 / 70.0) * (42.0 * x - 14.0 * z),
            (1.0 / 70.0) * (40.0 * y - 20.0 * z),
            (1.0 / 70.0) * (38.0 * z - 14.0 * x - 20.0 * y),
            2.0 * w,
        ]
    }
}

fn starting_point(n: usize) -> MnMigrad {
    (0..n).fold(MnMigrad::new(), |fit, i| fit.add(format!("p{i}"), 1.0, 0.1))
}

fn check_blocks(fit: &FunctionMinimum, n: usize, calls: usize) {
    assert!(fit.is_valid());
    assert_eq!(fit.nfcn(), calls);
    // In the two reference runs, |p| <= 3.05e-5 and f and EDM <= 3.38e-9.
    assert!(fit.params().iter().all(|v| v.abs() < 4e-5));
    assert!(fit.fval().abs() < 4e-9 && fit.edm().abs() < 4e-9);
    let cov = fit.user_state().covariance().expect("valid covariance");
    assert_eq!(cov.nrow(), n);
    let exact = [
        [4., 1., 2., 0.],
        [1., 5., 3., 0.],
        [2., 3., 6., 0.],
        [0., 0., 0., 1.],
    ];
    for i in 0..n {
        for j in 0..=i {
            let expected = if i / 4 == j / 4 {
                exact[i % 4][j % 4]
            } else {
                0.0
            };
            // As in the upstream numerical Hessian regression, retain
            // five decimal places through finite differences and inversion.
            assert!((cov.get(i, j) - expected).abs() <= 1e-5, "entry {i},{j}");
        }
    }
}

#[test]
fn quad4_quad8_and_quad12_numerical_gradients() {
    for (n, calls) in [(4, 74), (8, 160), (12, 260)] {
        let fit = starting_point(n).minimize(&|p: &[f64]| Quad.value(p));
        check_blocks(&fit, n, calls);
    }
}

#[test]
fn quad4_analytical_gradient_then_hesse() {
    let fit = starting_point(4).minimize_grad(&Quad);
    check_blocks(&fit, 4, 52);
    check_blocks(&MnHesse::new().calculate(&Quad, &fit), 4, 75);
}
