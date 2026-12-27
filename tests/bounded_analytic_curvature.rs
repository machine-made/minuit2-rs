// SPDX-License-Identifier: LGPL-2.1-or-later
//! Regression for analytical curvature at a constrained minimum.
#![expect(
    clippy::print_stdout,
    reason = "the test prints the accuracy that it measures"
)]

use minuit2::{FCN, FCNGradient, MnHesse, MnMigrad};

#[derive(Clone, Copy)]
enum Curvature {
    GradientOnly,
    Diagonal,
    Hessian,
}

impl std::fmt::Display for Curvature {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::GradientOnly => "gradient only",
            Self::Diagonal => "G2",
            Self::Hessian => "Hessian",
        };
        out.write_str(name)
    }
}

struct Quadratic(Curvature);

impl FCN for Quadratic {
    fn value(&self, p: &[f64]) -> f64 {
        (p[0] - 2.0).powi(2)
    }

    fn error_def(&self) -> f64 {
        0.5
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn has_g2(&self) -> bool {
        matches!(self.0, Curvature::Diagonal)
    }

    fn g2(&self, _: &[f64]) -> Vec<f64> {
        vec![2.0]
    }

    fn has_hessian(&self) -> bool {
        matches!(self.0, Curvature::Hessian)
    }

    fn hessian(&self, _: &[f64]) -> Vec<f64> {
        vec![2.0]
    }
}

impl FCNGradient for Quadratic {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        vec![2.0 * (p[0] - 2.0)]
    }
}

#[test]
fn migrad_accepts_boundary_minimum_with_analytical_hessian() {
    let migrad = MnMigrad::new()
        .add_limited("x", 0.0, 1.0, 0.0, 1.0)
        .with_strategy(1)
        .tolerance(1e-4);
    for mode in [
        Curvature::GradientOnly,
        Curvature::Diagonal,
        Curvature::Hessian,
    ] {
        let minimum = migrad.minimize_grad(&Quadratic(mode));
        let x = minimum.params()[0];
        let fval = minimum.fval();
        let edm = minimum.edm();
        println!(
            "{mode}: x={x}, f={fval}, EDM={edm}, valid={}",
            minimum.is_valid()
        );
        assert!(minimum.is_valid(), "{mode}: x={x}, f={fval}, EDM={edm}");
        // The fit lands within about 1.2e-9 of x = 1. Allow room for
        // changes in the stopping point near the constrained minimum.
        assert!((x - 1.0).abs() < 1e-6, "{mode}: x={x}");
        // The local objective slope is -2, giving twice the point tolerance.
        assert!((fval - 1.0).abs() < 2e-6, "{mode}: f={fval}");
        // Migrad scales this tolerance to an EDM goal of 1e-7. The
        // patched analytical Hessian gives about 5.12e-12 where the
        // Jacobian-only Hessian gives about 1 at essentially the same x.
        assert!(edm < 1e-7, "{mode}: EDM={edm}");
    }
}

#[test]
fn seed_escape_recomputes_supplied_curvature_at_its_new_position() {
    let migrad = MnMigrad::new().add_limited("x", 0.0, 1.0, 0.0, 1.0);
    for mode in [Curvature::Diagonal, Curvature::Hessian] {
        let minimum = migrad.minimize_grad(&Quadratic(mode));
        let seed = minimum.seed();
        assert!(
            seed.nfcn() > 1,
            "{mode}: expected a negative-curvature line search"
        );
        let x = seed.trafo().int2ext(0, seed.parameters().vec()[0]);
        let expected = 2.0 * x * (1.0 - x) + (0.5 - x) * 2.0 * (x - 2.0);
        let actual = seed.gradient().g2()[0];
        // Allow roundoff in the sine-map derivatives at unit-scale curvature.
        assert!(
            (actual - expected).abs() < 1e-12,
            "{mode}: {actual} vs {expected}"
        );
    }
}

#[test]
fn analytical_hesse_retains_curvature_at_one_sided_limits() {
    let fcn = Quadratic(Curvature::Hessian);
    for migrad in [
        MnMigrad::new().add_lower_limited("x", 3.0, 1.0, 3.0),
        MnMigrad::new().add_upper_limited("x", 1.0, 1.0, 1.0),
    ] {
        // Both square root maps have J = 0 at the limit and x'' = ±1.
        // For this objective the external gradients are ±2, so the complete
        // second derivative is 2 even though the Jacobian term vanishes.
        // A 1e-12 margin allows roundoff in the curvature and its inverse.
        let minimum = migrad.with_strategy(0).minimize_grad(&fcn);
        assert!(minimum.is_valid());
        assert!((minimum.seed().gradient().g2()[0] - 2.0).abs() < 1e-12);
        let hesse = MnHesse::new().calculate(&fcn, &minimum);
        assert!(hesse.is_valid());
        assert_eq!(hesse.nfcn(), minimum.nfcn());
        assert!((hesse.state().gradient().g2()[0] - 2.0).abs() < 1e-12);
        assert!((hesse.state().error().matrix()[(0, 0)] - 0.5).abs() < 1e-12);
    }
}
