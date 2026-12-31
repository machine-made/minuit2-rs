// SPDX-License-Identifier: LGPL-2.1-or-later
//! Derivative-space checks for the analytical APIs.

use std::cell::Cell;

use minuit2::fcn::GradientParameterSpace;
use minuit2::gradient::AnalyticalGradientCalculator;
use minuit2::migrad::builder::VariableMetricBuilder;
use minuit2::migrad::seed::MigradSeedGenerator;
use minuit2::minimum::parameters::MinimumParameters;
use minuit2::mn_fcn::MnFcn;
use minuit2::{
    FCN, FCNGradient, MinuitParameter, MnHesse, MnMigrad, MnStrategy, MnUserTransformation,
};
use nalgebra::DVector;

struct Quadratic {
    space: GradientParameterSpace,
    curvature: bool,
    calls: Cell<usize>,
    gradient_calls: Cell<usize>,
}

impl Quadratic {
    fn new(space: GradientParameterSpace, curvature: bool) -> Self {
        Self {
            space,
            curvature,
            calls: Cell::new(0),
            gradient_calls: Cell::new(0),
        }
    }

    fn count(&self) {
        self.calls.set(self.calls.get() + 1);
    }
}

impl FCN for Quadratic {
    fn value(&self, p: &[f64]) -> f64 {
        self.count();
        p.iter().map(|x| (x - 2.0).powi(2)).sum()
    }

    fn grad_parameter_space(&self) -> GradientParameterSpace {
        self.space
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn has_g2(&self) -> bool {
        self.curvature
    }

    fn g2(&self, p: &[f64]) -> Vec<f64> {
        self.count();
        vec![2.0; p.len()]
    }

    fn has_hessian(&self) -> bool {
        self.curvature
    }

    fn hessian(&self, p: &[f64]) -> Vec<f64> {
        self.count();
        let mut packed = vec![0.0; p.len() * (p.len() + 1) / 2];
        for i in 0..p.len() {
            packed[i * (i + 3) / 2] = 2.0;
        }
        packed
    }
}

impl FCNGradient for Quadratic {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        self.count();
        self.gradient_calls.set(self.gradient_calls.get() + 1);
        p.iter().map(|x| 2.0 * (x - 2.0)).collect()
    }
}

#[test]
fn analytical_migrad_rejects_internal_derivatives_before_evaluation() {
    for curvature in [false, true] {
        let f = Quadratic::new(GradientParameterSpace::Internal, curvature);
        for budget in [0, 500] {
            // Include a fixed middle parameter and an exact start at the
            // lower bound, which the sine transform moves before evaluation.
            let minimum = MnMigrad::new()
                .add_limited("x", 0.0, 0.1, 0.0, 4.0)
                .add("fixed", 3.0, 0.1)
                .fix(1)
                .add("y", 1.0, 0.1)
                .max_fcn(budget)
                .minimize_grad(&f);
            assert_eq!(f.calls.get(), 0, "internal FCN callbacks were evaluated");
            assert!(!minimum.is_valid());
            assert!(!minimum.has_valid_parameters());
            assert!(!minimum.user_state().is_valid());
            assert!(!minimum.reached_call_limit());
            assert!(!minimum.user_state().has_covariance());
            assert_eq!(minimum.nfcn(), 0);
            assert!(minimum.fval().is_nan());
            // These are the untouched input coordinates, not computed values.
            assert_eq!(minimum.params(), vec![0.0, 3.0, 1.0]);
            assert_eq!(minimum.user_state().errors(), vec![0.1; 3]);
        }
    }
}

#[test]
fn analytical_calculator_and_seed_reject_internal_derivatives() {
    let f = Quadratic::new(GradientParameterSpace::Internal, true);
    let trafo = MnUserTransformation::new(vec![MinuitParameter::with_limits(
        0, "x", 1.0, 0.1, 0.0, 4.0,
    )]);
    let params = MinimumParameters::new(DVector::from_vec(trafo.initial_internal_values()), 1.0);
    let gradient = AnalyticalGradientCalculator::compute(&f, &trafo, &params);
    assert!(!gradient.is_valid());
    assert_eq!(f.calls.get(), 0);

    let seed = MigradSeedGenerator::generate_with_gradient(&f, &trafo, &MnStrategy::default());
    assert!(!seed.is_valid());
    assert_eq!(seed.nfcn(), 0);
    assert_eq!(f.calls.get(), 0);
}

#[test]
fn analytical_builder_rejects_internal_derivatives() {
    let external = Quadratic::new(GradientParameterSpace::External, true);
    let minimum = MnMigrad::new().add("x", 1.0, 0.1).minimize_grad(&external);
    assert!(minimum.is_valid());
    let f = Quadratic::new(GradientParameterSpace::Internal, true);
    let fcn = MnFcn::new(&f, minimum.seed().trafo());
    let states = VariableMetricBuilder::minimum_with_gradient(
        &fcn,
        &f,
        minimum.seed(),
        &MnStrategy::default(),
        500,
        1e-4,
    );
    assert!(states.is_empty());
    assert_eq!(fcn.num_of_calls(), 0);
    assert_eq!(f.calls.get(), 0);
}

#[test]
fn analytical_builder_accepts_a_separate_external_gradient_provider() {
    let external = Quadratic::new(GradientParameterSpace::External, true);
    let minimum = MnMigrad::new().add("x", 1.0, 0.1).minimize_grad(&external);
    assert!(minimum.is_valid());
    let internal = Quadratic::new(GradientParameterSpace::Internal, true);
    let fcn = MnFcn::new(&internal, minimum.seed().trafo());
    external.gradient_calls.set(0);
    let states = VariableMetricBuilder::minimum_with_gradient(
        &fcn,
        &external,
        minimum.seed(),
        &MnStrategy::default(),
        500,
        1e-4,
    );
    assert!(!states.is_empty());
    assert!(
        external.gradient_calls.get() > 0,
        "the external provider supplies the derivatives"
    );
}

#[test]
fn external_second_derivatives_are_available_with_internal_gradient_metadata() {
    let external = Quadratic::new(GradientParameterSpace::External, true);
    let minimum = MnMigrad::new().add("x", 1.0, 0.1).minimize_grad(&external);
    assert!(minimum.is_valid());
    let f = Quadratic::new(GradientParameterSpace::Internal, true);

    // G2 and Hesse receive external derivatives, independent of the
    // coordinate convention of a first-derivative callback.
    assert_eq!(
        AnalyticalGradientCalculator::g2(&f, &[2.0]),
        Some(vec![2.0])
    );
    assert_eq!(
        AnalyticalGradientCalculator::hessian(&f, &[2.0]),
        Some(vec![2.0])
    );
    let hesse = MnHesse::new().calculate(&f, &minimum);
    assert!(hesse.is_valid());
    assert_eq!(hesse.nfcn(), minimum.nfcn());
    let errors = MnHesse::new().calculate_errors(&f, &minimum);
    assert!(errors.has_covariance());
    assert_eq!(errors.nfcn(), minimum.nfcn());
    assert_eq!(f.gradient_calls.get(), 0);
}

#[test]
fn analytical_external_derivatives_still_work_with_bounds_and_a_fixed_parameter() {
    let f = Quadratic::new(GradientParameterSpace::External, true);
    let minimum = MnMigrad::new()
        .add_limited("x", 0.0, 0.1, 0.0, 4.0)
        .add("fixed", 3.0, 0.1)
        .fix(1)
        .add("y", 1.0, 0.1)
        .with_strategy(2)
        .tolerance(1e-6)
        .minimize_grad(&f);
    assert!(minimum.is_valid());
    // The test allows the normal EDM stopping margin for free parameters.
    for index in [0, 2] {
        assert!((minimum.params()[index] - 2.0).abs() < 1e-4);
    }
    assert_eq!(minimum.params()[1].to_bits(), 3.0_f64.to_bits());
    assert!(
        MnHesse::new()
            .calculate(&f, &minimum)
            .state()
            .error()
            .is_valid()
    );
}

#[test]
fn numerical_migrad_and_hesse_ignore_derivative_space() {
    let f = Quadratic::new(GradientParameterSpace::Internal, true);
    let minimum = MnMigrad::new()
        .add_limited("x", 1.0, 0.1, 0.0, 4.0)
        .tolerance(1e-6)
        .minimize(&f);
    assert!(minimum.is_valid());
    // The test allows the normal EDM stopping margin for the bounded fit.
    assert!((minimum.params()[0] - 2.0).abs() < 1e-4);
    assert_eq!(f.calls.get(), minimum.nfcn());
    let hesse = MnHesse::new().calculate(&f, &minimum);
    assert!(hesse.state().error().is_valid());
    assert_eq!(f.calls.get(), hesse.nfcn());
}

#[test]
fn a_rejected_seed_cannot_be_used_to_start_hesse_or_migrad() {
    let internal = Quadratic::new(GradientParameterSpace::Internal, true);
    let rejected = MnMigrad::new().add("x", 1.0, 0.1).minimize_grad(&internal);
    let external = Quadratic::new(GradientParameterSpace::External, true);

    let hesse = MnHesse::new();
    let errors = hesse.calculate_errors(&external, &rejected);
    assert!(!errors.is_valid());
    assert!(!errors.has_covariance());
    assert_eq!(errors.nfcn(), 0);
    let errors = hesse.calculate(&external, &rejected);
    assert!(!errors.is_valid());
    assert!(errors.state().error().hesse_failed());
    assert!(
        !errors.is_above_max_edm(),
        "the gradient was rejected; no EDM was computed"
    );

    let fcn = MnFcn::new(&external, rejected.seed().trafo());
    let strategy = MnStrategy::default();
    let states = VariableMetricBuilder::minimum(&fcn, rejected.seed(), &strategy, 500, 1e-4);
    assert!(states.is_empty());
    let states = VariableMetricBuilder::minimum_with_gradient(
        &fcn,
        &external,
        rejected.seed(),
        &strategy,
        500,
        1e-4,
    );
    assert!(states.is_empty());
    assert_eq!(fcn.num_of_calls(), 0);
    assert_eq!(external.calls.get(), 0);
}
