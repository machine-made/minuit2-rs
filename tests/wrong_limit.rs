// SPDX-License-Identifier: LGPL-2.1-or-later
//! The function falls from the limit towards the inside, so the limit is no minimum. The gradient
//! in internal coordinates is zero there. ROOT 6.36.08 stops at the limit in each of these fits,
//! and calls it valid.

use std::cell::{Cell, RefCell};

use minuit2::{FCN, FCNGradient, FunctionMinimum, MnMigrad, MnMinos};

/// A convex quadratic with its minimum at (1, -2, 0.5).
struct Quadratic {
    up: f64,
    has_hessian: bool,
    calls: Cell<usize>,
}

impl Quadratic {
    fn new(up: f64, has_hessian: bool) -> Self {
        Self {
            up,
            has_hessian,
            calls: Cell::new(0),
        }
    }
}

impl FCN for Quadratic {
    fn error_def(&self) -> f64 {
        self.up
    }

    fn value(&self, p: &[f64]) -> f64 {
        self.calls.set(self.calls.get() + 1);
        let (x, y, z) = (p[0] - 1.0, p[1] + 2.0, p[2] - 0.5);
        3.0 * x * x + 2.0 * y * y + z * z + x * y + 0.5 * y * z
    }

    fn has_hessian(&self) -> bool {
        self.has_hessian
    }

    fn hessian(&self, _: &[f64]) -> Vec<f64> {
        vec![6.0, 1.0, 4.0, 0.0, 0.5, 2.0]
    }
}

impl FCNGradient for Quadratic {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        let (x, y, z) = (p[0] - 1.0, p[1] + 2.0, p[2] - 0.5);
        vec![6.0 * x + y, 4.0 * y + x + 0.5 * z, 2.0 * z + 0.5 * y]
    }
}

/// The value is the exact minimum inside the limits, up to ten times the EDM goal.
fn assert_minimum(fcn: &Quadratic, minimum: &FunctionMinimum, exact: f64, tolerance: f64) {
    assert!(minimum.is_valid());
    let above = minimum.fval() - exact;
    let allowed = 10.0 * 0.002 * tolerance * fcn.up;
    // The value is a sum of rounded terms, so it can be a little below the exact minimum.
    assert!(
        (-1e-12..=allowed).contains(&above),
        "{:?} is {above:e} above the minimum",
        minimum.params()
    );
    assert_eq!(minimum.nfcn(), fcn.calls.get());
}

#[test]
fn a_fit_without_derivatives_leaves_the_wrong_limit() {
    // ROOT stops at z = 0.2095, its lower limit.
    let fcn = Quadratic::new(100.0, false);
    let minimum = MnMigrad::new()
        .add_lower_limited("x", -2.313, 0.02717, -20.19)
        .add("y", 1.658, 1.0)
        .add_limited("z", 1.159, 0.01, 0.2095, 1.21)
        .tolerance(0.001)
        .minimize(&fcn);
    assert_minimum(&fcn, &minimum, 0.0, 0.001);
}

#[test]
fn a_fit_with_a_gradient_leaves_the_wrong_limit() {
    // Without a Hessian, only the sign of the gradient shows the wrong limit.
    let fcn = Quadratic::new(1.0, false);
    let minimum = MnMigrad::new()
        .with_strategy(0)
        .tolerance(10.0)
        .add_lower_limited("x", 14.2, 1.65, 14.19)
        .add_upper_limited("y", 0.04779, 0.01, 10.86)
        .add_limited("z", 0.7504, 1.0, 0.7331, 3.913)
        .minimize_grad(&fcn);
    // With x at its limit, the rest is a quadratic in y and z.
    let x = 13.19_f64;
    let (y, z) = (-x / 3.875, x / 15.5);
    let exact = 3.0 * x * x + 2.0 * y * y + z * z + x * y + 0.5 * y * z;
    assert_minimum(&fcn, &minimum, exact, 10.0);
}

#[test]
fn a_fit_with_a_hessian_leaves_the_wrong_limit() {
    let fcn = Quadratic::new(1.0, true);
    let minimum = MnMigrad::new()
        .with_strategy(0)
        .tolerance(1e-3)
        .add("x", -0.83, 0.01)
        .add("y", 2.743, 0.01)
        .add_limited("z", 0.4935, 0.03759, 0.4736, 27.63)
        .minimize_grad(&fcn);
    assert_minimum(&fcn, &minimum, 0.0, 1e-3);
}

#[test]
fn a_fit_with_a_gradient_leaves_a_limit_that_it_starts_on() {
    let fcn = Quadratic::new(1.0, false);
    let minimum = MnMigrad::new()
        .add_lower_limited("x", -3.0, 0.1, -3.0)
        .add("y", 0.0, 0.1)
        .add_upper_limited("z", 4.0, 0.1, 4.0)
        .minimize_grad(&fcn);
    assert_minimum(&fcn, &minimum, 0.0, 0.1);
}

/// The fit stops at the lower limit of `z` after 12 calls. ROOT calls it valid from a limit of 13
/// calls on. The next call finds a lower point, the seed there takes 11, and the search one more.
#[test]
fn a_fit_that_runs_out_of_calls_at_a_wrong_limit_is_not_valid() {
    for (max_fcn, calls) in [(12, 12), (13, 13), (14, 24), (24, 24), (25, 25)] {
        let fcn = Quadratic::new(1.0, false);
        let minimum = MnMigrad::new()
            .with_strategy(0)
            .tolerance(10.0)
            .add_lower_limited("x", 14.2, 1.65, 14.19)
            .add_upper_limited("y", 0.04779, 0.01, 10.86)
            .add_limited("z", 0.7504, 1.0, 0.7331, 3.913)
            .max_fcn(max_fcn)
            .minimize_grad(&fcn);
        assert!(!minimum.is_valid(), "limit {max_fcn}");
        assert!(minimum.reached_call_limit(), "limit {max_fcn}");
        assert_eq!(minimum.nfcn(), calls, "limit {max_fcn}");
        assert_eq!(fcn.calls.get(), calls, "limit {max_fcn}");
    }
}

/// `(x - 1)^2`, which keeps the points at which it is called.
struct Parabola {
    has_hessian: bool,
    points: RefCell<Vec<f64>>,
}

impl FCN for Parabola {
    fn value(&self, p: &[f64]) -> f64 {
        self.points.borrow_mut().push(p[0]);
        (p[0] - 1.0) * (p[0] - 1.0)
    }

    fn has_hessian(&self) -> bool {
        self.has_hessian
    }

    fn hessian(&self, _: &[f64]) -> Vec<f64> {
        vec![2.0]
    }
}

impl FCNGradient for Parabola {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        vec![2.0 * (p[0] - 1.0)]
    }
}

/// The derivative in internal coordinates is exactly zero at a single limit, on both sides.
#[test]
fn a_gradient_tells_a_right_limit_that_the_fit_starts_on() {
    for strategy in 0..=2 {
        for has_hessian in [false, true] {
            let fcn = Parabola {
                has_hessian,
                points: RefCell::new(Vec::new()),
            };
            let minimum = MnMigrad::new()
                .with_strategy(strategy)
                .add_lower_limited("x", 2.0, 0.01, 2.0)
                .minimize_grad(&fcn);
            assert!(minimum.is_valid());
            let points = fcn.points.take();
            assert_eq!(minimum.nfcn(), points.len());
            // The first try would be 0.3 away from the limit.
            assert!(points.iter().all(|&x| x < 2.1), "{points:?}");
        }
    }
}

/// A gradient that fails inside the limits, beyond a given `z`.
struct Failing {
    fcn: Quadratic,
    beyond: f64,
}

impl FCN for Failing {
    fn value(&self, p: &[f64]) -> f64 {
        self.fcn.value(p)
    }

    fn has_hessian(&self) -> bool {
        self.fcn.has_hessian()
    }

    fn hessian(&self, p: &[f64]) -> Vec<f64> {
        self.fcn.hessian(p)
    }
}

impl FCNGradient for Failing {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        if p[2] > self.beyond {
            return Vec::new();
        }
        self.fcn.gradient(p)
    }
}

/// The new search cannot start without a gradient. The point at the limit stays the result.
#[test]
fn a_gradient_that_fails_inside_the_limits_keeps_the_last_point() {
    let fcn = Failing {
        fcn: Quadratic::new(1.0, true),
        beyond: 0.4996,
    };
    let minimum = MnMigrad::new()
        .with_strategy(0)
        .tolerance(1e-3)
        .add("x", -0.83, 0.01)
        .add("y", 2.743, 0.01)
        .add_limited("z", 0.4935, 0.03759, 0.4736, 27.63)
        .minimize_grad(&fcn);
    assert!(!minimum.is_valid());
    assert!(minimum.is_above_max_edm());
    assert_eq!(minimum.nfcn(), fcn.fcn.calls.get());
    let point = minimum.params();
    // The fit stops next to the limit, and the value belongs to exactly this point.
    assert!((point[2] - 0.4736).abs() < 1e-3, "{point:?}");
    assert_eq!(minimum.fval(), fcn.value(&point));
}

#[test]
fn a_right_limit_costs_no_call() {
    // Both limits are right: the function rises from each of them towards the inside.
    let fcn = Quadratic::new(1.0, false);
    let minimum = MnMigrad::new()
        .add_lower_limited("x", 2.5, 0.1, 2.0)
        .add("y", 0.0, 0.1)
        .add_upper_limited("z", -1.0, 0.1, -0.5)
        .minimize(&fcn);
    assert!(minimum.is_valid());
    // ROOT takes the same number of calls.
    assert_eq!(minimum.nfcn(), 51);
}

#[test]
fn minos_refits_leave_the_wrong_limit() {
    // Each pair of parameters has the same correlation. While MINOS moves `x` down, the best `y`
    // goes from its upper limit to the lower one. ROOT's refit stays at the upper limit, and its
    // error is -2.647.
    let f = |p: &[f64]| {
        let (mut sum, mut squares) = (0.0, 0.0);
        for x in p {
            sum += x + 0.7066;
            squares += (x + 0.7066).powi(2);
        }
        (squares - 0.3 * sum * sum) / 4.0
    };
    let minimum = MnMigrad::new()
        .with_strategy(2)
        .add("x", -0.6559, 1.0)
        .add_limited("y", -3.111, 0.1, -3.164, -2.981)
        .add("z", -0.6869, 0.01)
        .minimize(&f);
    let error = MnMinos::new(&f, &minimum).with_strategy(2).minos_error(0);
    assert!(error.is_valid());
    // For a given x, the best z is 3/7 of the distance of x and y from the center together.
    let profile = |x: f64| {
        [-3.164, -2.981]
            .map(|y| f(&[x, y, -0.7066 + 3.0 / 7.0 * (x + y + 1.4132)]))
            .into_iter()
            .fold(f64::INFINITY, f64::min)
    };
    let end = minimum.params()[0] + error.lower_error();
    let level = profile(end) - minimum.fval();
    // MINOS stops within 0.01 of the level. It ends ten times closer on this quadratic.
    assert!((level - 1.0).abs() < 1e-3, "the level is {level}");
}

/// `sign * (x^2 + offset * x)`, with its gradient.
struct Hill {
    sign: f64,
    offset: f64,
}

impl FCN for Hill {
    fn value(&self, p: &[f64]) -> f64 {
        self.sign * (p[0] * p[0] + self.offset * p[0])
    }
}

impl FCNGradient for Hill {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        vec![self.sign * (2.0 * p[0] + self.offset)]
    }
}

/// A slope of zero at the limit does not tell whether the function falls further inside.
#[test]
fn a_gradient_of_zero_at_a_limit_is_not_enough() {
    for strategy in 0..=2 {
        for offset in [0.0, 1e-9, -1e-9] {
            for (sign, best) in [(-1.0, 1.0), (1.0, 0.0)] {
                let fcn = Hill { sign, offset };
                let minimum = MnMigrad::new()
                    .with_strategy(strategy)
                    .add_limited("x", 0.0, 0.1, 0.0, 1.0)
                    .minimize_grad(&fcn);
                let name = format!("strategy {strategy}, sign {sign}, offset {offset}");
                assert!(minimum.is_valid(), "{name}");
                // The goal of the EDM is 2e-4, and the value has at least this curvature.
                let above = minimum.fval() - fcn.value(&[best]);
                assert!(above.abs() < 2e-4, "{name}: {above:e} above the minimum");
            }
        }
    }
}

/// `x^2 exp(-b t) + c` against exact values. The derivative for `x` is always zero at `x = 0`,
/// because the model depends on its square.
struct Amplitude;

impl Amplitude {
    /// The difference from the data and the exponential, at each of six times.
    fn terms(p: &[f64]) -> [(f64, f64, f64); 6] {
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0_f64].map(|t| {
            let decay = (-p[1] * t).exp();
            let data = 1.5 * (-0.4 * t).exp() + 0.7;
            (t, p[0] * p[0] * decay + p[2] - data, decay)
        })
    }
}

impl FCN for Amplitude {
    fn value(&self, p: &[f64]) -> f64 {
        Self::terms(p).iter().map(|(_, off, _)| off * off).sum()
    }
}

impl FCNGradient for Amplitude {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        let mut slopes = vec![0.0; 3];
        for (t, off, decay) in Self::terms(p) {
            slopes[0] += 4.0 * off * p[0] * decay;
            slopes[1] -= 2.0 * off * p[0] * p[0] * t * decay;
            slopes[2] += 2.0 * off;
        }
        slopes
    }
}

#[test]
fn a_fit_leaves_a_limit_where_the_gradient_is_zero() {
    let minimum = MnMigrad::new()
        .with_strategy(0)
        .add_limited("x", 2.6, 0.19, 0.0, 3.0)
        .add_limited("b", 1.1, 0.035, 0.0, 2.0)
        .add("c", 2.6, 0.028)
        .minimize_grad(&Amplitude);
    assert!(minimum.is_valid());
    // The data are exact, so the lowest value is 0. At the limit it is 1.2. The goal of the EDM
    // is 2e-4, and ten times that is allowed, as in the other fits.
    assert!(minimum.fval() < 2e-3, "{}", minimum.fval());
}
