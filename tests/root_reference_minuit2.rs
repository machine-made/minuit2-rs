// SPDX-License-Identifier: LGPL-2.1-or-later
//! Checks minimization, Hessian indexing, and call accounting against ROOT reference behavior.
use minuit2::{FCN, FCNGradient, MnHesse, MnMigrad, MnMinimize, MnSimplex};
use std::cell::Cell;

/// ROOT stores the internal point and inverse Hessian a second time on
/// `MnUserParameterState`. Rust retains them on the last `MinimumState` and
/// exposes the transformed covariance and all names in user coordinates.
#[test]
fn internal_and_external_views_of_a_fit() {
    let objective = |p: &[f64]| (p[1] - p[0]).powi(2) + (p[2] + 0.5 * p[1]).powi(2);
    let minimum = MnMigrad::new()
        .add("fixed", 1.0, 0.1)
        .fix(0)
        .add_limited("x", 0.0, 0.1, -2.0, 2.0)
        .add("y", 0.5, 0.1)
        .minimize(&objective);
    assert!(minimum.is_valid());
    let seed = minimum.seed();
    let initial = seed.trafo();
    // The seed starts from exactly these values, without arithmetic, so they must be equal.
    assert_eq!(initial.params(), [1.0, 0.0, 0.5]);
    assert_eq!(
        seed.parameters().vec().as_slice(),
        initial.initial_internal_values()
    );
    assert_eq!(seed.error().matrix(), seed.state().error().matrix());
    assert_eq!(seed.gradient().grad(), seed.state().gradient().grad());
    assert_eq!(seed.gradient().g2().len(), 2);
    assert!(seed.gradient().gstep().iter().all(|step| *step > 0.0));
    assert_eq!(
        seed.precision().eps().to_bits(),
        initial.precision().eps().to_bits()
    );

    let fit = MnHesse::new().calculate(&objective, &minimum);
    assert!(fit.is_valid());
    let last = fit.state();
    let user = fit.user_state();
    let params = user.params();
    let trafo = params.trafo();
    assert_eq!(
        trafo.precision().eps().to_bits(),
        initial.precision().eps().to_bits()
    );
    assert_eq!(trafo.parameters().len(), 3);
    assert_eq!(trafo.ext_of_int(0), 1);
    assert_eq!(trafo.ext_of_int(1), 2);
    for (i, name) in ["fixed", "x", "y"].into_iter().enumerate() {
        assert_eq!(user.parameter(i).name(), name);
        assert_eq!(params.params()[i].name(), name);
        assert_eq!(params.parameter(name).expect("named parameter").number(), i);
        assert_eq!(trafo.parameter(i).name(), name);
    }

    // As in MnUserParameterState.cxx, apply the Jacobian and 2 * Up only
    // to the external matrix. All three independent entries must agree.
    let internal = last.parameters().vec().as_slice();
    // Both sides map the same internal point with the same function, so they must be equal.
    assert_eq!(initial.transform(internal), trafo.params());
    let inverse = last.error().matrix();
    let covariance = user.covariance().expect("valid Hesse covariance");
    assert_eq!(inverse.shape(), (2, 2));
    assert_eq!(covariance.nrow(), 2);
    for i in 0..2 {
        for j in 0..=i {
            let di = initial.dint2ext(initial.ext_of_int(i), internal[i]);
            let dj = initial.dint2ext(initial.ext_of_int(j), internal[j]);
            let expected = 2.0 * fit.up() * di * inverse[(i, j)] * dj;
            // Only the multiplication order differs, with four factors.
            let bound = 4.0 * f64::EPSILON * expected.abs();
            assert!((covariance.get(i, j) - expected).abs() <= bound);
        }
    }
}

/// Regression behavior checked against ROOT Minuit2 `math/minuit2/test/testMinuit2.cxx`:
/// Hessian indexing must follow floating parameters when fixed parameters exist.
#[test]
fn root_hessian_external_indexing_numeric() {
    let f = |p: &[f64]| {
        let (x, y, z) = (p[0], p[1], p[2]);
        x * x + 10.0 * y * y + 100.0 * z * z + 2.0 * x * y + 4.0 * x * z + 8.0 * y * z
    };

    let minimum = MnMigrad::new()
        .add("x", 1.0, 0.1)
        .add("y", 2.0, 0.1)
        .add("z", 3.0, 0.1)
        .fix(0) // break ext/int identity mapping
        .minimize(&f);
    assert!(minimum.is_valid());

    let hesse = MnHesse::new().calculate(&f, &minimum);
    assert!(hesse.is_valid());
    let state = hesse.user_state();
    let cov = state.covariance().expect("Hesse should provide covariance");

    // Only floating parameters should appear in covariance (y, z).
    assert_eq!(cov.nrow(), 2);

    // For fixed x, Hessian(y,z) = [[20, 8], [8, 200]].
    // ROOT Minuit2 user covariance convention is 2 * Hessian^-1.
    // So expected covariance = 2 * [[200, -8], [-8, 20]] / 3936.
    let c00 = 400.0 / 3936.0;
    let c01 = -16.0 / 3936.0;
    let c11 = 40.0 / 3936.0;

    // 5e-4 allows finite-difference cancellation in Hesse while resolving this Hessian block.
    assert!(
        (cov.get(0, 0) - c00).abs() < 5e-4,
        "cov(0,0) expected ~{c00}, got {}",
        cov.get(0, 0)
    );
    // Same Hesse rounding allowance for the off-diagonal element.
    assert!(
        (cov.get(0, 1) - c01).abs() < 5e-4,
        "cov(0,1) expected ~{c01}, got {}",
        cov.get(0, 1)
    );
    // Same Hesse rounding allowance for the second diagonal element.
    assert!(
        (cov.get(1, 1) - c11).abs() < 5e-4,
        "cov(1,1) expected ~{c11}, got {}",
        cov.get(1, 1)
    );
}

struct QuadraticGrad;

impl FCN for QuadraticGrad {
    fn value(&self, p: &[f64]) -> f64 {
        let (x, y, z) = (p[0], p[1], p[2]);
        x * x + 10.0 * y * y + 100.0 * z * z + 2.0 * x * y + 4.0 * x * z + 8.0 * y * z
    }
}

impl FCNGradient for QuadraticGrad {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        let (x, y, z) = (p[0], p[1], p[2]);
        vec![
            2.0 * x + 2.0 * y + 4.0 * z,
            2.0 * x + 20.0 * y + 8.0 * z,
            4.0 * x + 8.0 * y + 200.0 * z,
        ]
    }
}

/// Same regression objective as above, but minimizing with analytical gradient path.
#[test]
fn root_hessian_external_indexing_with_gradient() {
    let f = QuadraticGrad;
    let minimum = MnMigrad::new()
        .add("x", 1.0, 0.1)
        .add("y", 2.0, 0.1)
        .add("z", 3.0, 0.1)
        .fix(0)
        .minimize_grad(&f);
    assert!(minimum.is_valid());

    let hesse = MnHesse::new().calculate(&f, &minimum);
    let cov = hesse
        .user_state()
        .covariance()
        .expect("Hesse should provide covariance");
    assert_eq!(cov.nrow(), 2);

    // Same 2*H^-1 block; 5e-4 allows finite-difference cancellation in each Hesse element.
    assert!((cov.get(0, 0) - 400.0 / 3936.0).abs() < 5e-4);
    assert!((cov.get(0, 1) - (-16.0 / 3936.0)).abs() < 5e-4);
    assert!((cov.get(1, 1) - 40.0 / 3936.0).abs() < 5e-4);
}

struct Quadratic2;

impl FCN for Quadratic2 {
    fn value(&self, p: &[f64]) -> f64 {
        let (x, y) = (p[0], p[1]);
        let dx = x - 1.0;
        let dy = y + 2.0;
        dx * dx + 4.0 * dy * dy + 0.3 * x * y
    }
}

struct Rosenbrock2;

impl FCN for Rosenbrock2 {
    fn value(&self, p: &[f64]) -> f64 {
        let (x, y) = (p[0], p[1]);
        let t1 = y - x * x;
        let t2 = 1.0 - x;
        100.0 * t1 * t1 + t2 * t2
    }
}

struct QuadraticNoG2 {
    g2_called: Cell<usize>,
}

impl FCN for QuadraticNoG2 {
    fn value(&self, p: &[f64]) -> f64 {
        let (x, y) = (p[0], p[1]);
        let dx = x - 1.0;
        let dy = y + 2.0;
        dx * dx + dy * dy
    }

    fn has_hessian(&self) -> bool {
        true
    }

    fn hessian(&self, _p: &[f64]) -> Vec<f64> {
        // Lower triangle, row by row, of the 2x2 identity-scaled Hessian.
        vec![2.0, 0.0, 2.0]
    }

    fn has_g2(&self) -> bool {
        false
    }

    fn g2(&self, _p: &[f64]) -> Vec<f64> {
        self.g2_called.set(self.g2_called.get() + 1);
        vec![2.0, 2.0]
    }
}

impl FCNGradient for QuadraticNoG2 {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        let (x, y) = (p[0], p[1]);
        vec![2.0 * (x - 1.0), 2.0 * (y + 2.0)]
    }
}

/// Regression for ROOT v6-36-08 parity:
/// Simplex uses tolerance directly as EDM target (scaled by Up),
/// not tolerance*1e-3.
#[test]
fn root_simplex_reference_quadratic2() {
    let f = Quadratic2;
    let min = MnSimplex::new()
        .add("x", 0.4, 0.1)
        .add("y", -1.0, 0.1)
        .tolerance(0.1)
        .minimize(&f);

    assert!(min.is_valid());
    let params = min.params();
    // 5e-3 permits small endpoint drift at Simplex EDM target 0.1 around ROOT's (1.15, -2.05).
    assert!((params[0] - 1.15).abs() < 5e-3, "x mismatch: {}", params[0]);
    assert!((params[1] + 2.05).abs() < 5e-3, "y mismatch: {}", params[1]);
    // 5e-4 resolves the reference value despite endpoint drift at EDM target 0.1.
    assert!(
        (min.fval() - (-0.67475)).abs() < 5e-4,
        "fval mismatch: {}",
        min.fval()
    );
    // 5e-4 covers endpoint drift and rounding the stored ROOT EDM to seven decimal places.
    assert!(
        (min.edm() - 0.033_488_7).abs() < 5e-4,
        "edm mismatch: {}",
        min.edm()
    );
}

/// Regression for ROOT v6-36-08 parity:
/// `MnMinimize` is not "Simplex then Migrad" by default.
/// It runs Migrad first and falls back only if needed, yielding a covariant minimum here.
#[test]
fn root_minimize_reference_rosenbrock2() {
    let f = Rosenbrock2;
    let min = MnMinimize::new()
        .add("x", 0.0, 0.1)
        .add("y", 0.0, 0.1)
        .tolerance(0.1)
        .minimize(&f);

    assert!(min.is_valid());
    assert!(
        min.user_state().has_covariance(),
        "MnMinimize should end with covariance for this workload"
    );
    // More than 50 calls distinguishes this Migrad trajectory from a short Simplex fallback.
    assert!(
        min.nfcn() > 50,
        "unexpectedly low call count: {}",
        min.nfcn()
    );

    let params = min.params();
    // 0.02 covers convergence-path drift at tolerance 0.1; ROOT coordinates are rounded to five decimals.
    assert!(
        (params[0] - 0.99415).abs() < 0.02,
        "x mismatch: {}",
        params[0]
    );
    assert!(
        (params[1] - 0.98827).abs() < 0.02,
        "y mismatch: {}",
        params[1]
    );
}

/// Regression for the rosenbrock2 Migrad seed NFCN path against ROOT v6-36-08.
/// ROOT's Hesse-verification loop appends the post-Hesse state for this
/// strategy-1 fit; the Rust path now includes the same verification calls.
#[test]
#[expect(
    clippy::items_after_statements,
    reason = "keeps the reference call count beside its assertion"
)]
fn root_migrad_rosenbrock2_nfcn_stays_at_root_parity() {
    let calls = std::cell::Cell::new(0_usize);
    let f = |p: &[f64]| {
        calls.set(calls.get() + 1);
        Rosenbrock2.value(p)
    };
    let min = MnMigrad::new()
        .add("x", 0.0, 0.1)
        .add("y", 0.0, 0.1)
        .tolerance(0.1)
        .minimize(&f);

    assert!(min.is_valid());
    assert_eq!(min.nfcn(), calls.get());
    // Both enter Hesse at 130 and make four gradient refinement calls.
    const ROOT_NFCN: usize = 140;
    assert_eq!(min.nfcn(), ROOT_NFCN);
}

/// Check the strategy-2 Rosenbrock seed and its first covariance update.
#[test]
fn strategy2_rosenbrock_first_dcovar_matches_reference() {
    let f = Rosenbrock2;
    let min = MnMigrad::new()
        .add("x", 0.0, 0.1)
        .add("y", 0.0, 0.1)
        .with_strategy(2)
        .minimize(&f);

    assert!(min.is_valid());
    // Successful Hesse constructs MinimumError with literal dcovar 0.0, so equality is exact.
    assert_eq!(min.seed().error().dcovar(), 0.0);

    let first = min.states().first().expect("the first accepted state");
    // ROOT v6-36-08, iteration 1 in
    // reports/verification/raw/trace/rosenbrock2_migrad_strategy2.root.jsonl.
    let reference_dcovar = 0.160_987_493_483_025_52;
    // 1e-8 covers finite-difference cancellation in Hesse and the first matrix update.
    assert!(
        (first.error().dcovar() - reference_dcovar).abs() < 1e-8,
        "first dcovar is {}, reference is {}",
        first.error().dcovar(),
        reference_dcovar
    );
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the positive continuation budget fits in usize"
)]
#[expect(clippy::cast_sign_loss, reason = "the continuation budget is positive")]
#[expect(
    clippy::cast_precision_loss,
    reason = "the call budget is 139, so the conversion is exact"
)]
fn root_migrad_continuation_budget_does_not_report_call_limit_when_converged() {
    let f = Rosenbrock2;
    // A budget below the 140-call fit keeps this test inside the continuation window.
    let maxfcn = 139;
    let min = MnMigrad::new()
        .add("x", 0.0, 0.1)
        .add("y", 0.0, 0.1)
        .max_fcn(maxfcn)
        .tolerance(0.1)
        .minimize(&f);

    // ROOT permits a 30% larger continuation budget (VariableMetricBuilder.cxx:179).
    assert!(
        min.nfcn() > maxfcn && min.nfcn() <= (1.3 * maxfcn as f64) as usize,
        "regression must exercise the continuation window: nfcn={} maxfcn={}",
        min.nfcn(),
        maxfcn
    );
    assert!(
        min.is_valid(),
        "continuation-converged fit should be valid: nfcn={} call_limit={} above_edm={} edm={:.17e}",
        min.nfcn(),
        min.reached_call_limit(),
        min.is_above_max_edm(),
        min.edm()
    );
    assert!(
        !min.reached_call_limit(),
        "continuation-converged fit must not report call limit"
    );
}

/// Reference behavior for `NoG2CallsWhenFCHasNoG2`:
/// if FCN reports no G2 support, G2 must not be called.
#[test]
fn root_no_g2_calls_when_fcn_has_no_g2() {
    let f = QuadraticNoG2 {
        g2_called: Cell::new(0),
    };
    let min = MnMigrad::new()
        .add("x", 0.4, 0.1)
        .add("y", -1.0, 0.1)
        .tolerance(0.1)
        .minimize_grad(&f);

    assert!(min.is_valid());
    assert_eq!(
        f.g2_called.get(),
        0,
        "G2() must not be called when has_g2() reports false"
    );
}

#[cfg(feature = "trace")]
fn check_trace(child_case: &str, test_name: &str) {
    // Run in a child process so setting the trace destination cannot affect other tests.
    if std::env::var("MINUIT2_TRACE_TEST_CASE").as_deref() == Ok(child_case) {
        if child_case == "analytical" {
            MnMigrad::new()
                .add("x", 1.0, 0.1)
                .add("y", 2.0, 0.1)
                .add("z", 3.0, 0.1)
                .with_strategy(2)
                .minimize_grad(&QuadraticGrad);
        } else {
            // Hesse raises the EDM above this loose target, so the search goes on after it.
            let f = |p: &[f64]| 100.0 * (p[1] - p[0] * p[0]).powi(2) + (1.0 - p[0]).powi(2);
            let min = MnMigrad::new()
                .add("x", -1.2, 0.1)
                .add("y", 1.0, 0.1)
                .with_strategy(2)
                .tolerance(100.0)
                .minimize(&f);
            // The state from Hesse repeats the point of the iteration before it.
            let verified = min
                .states()
                .windows(2)
                .filter(|pair| pair[0].parameters().vec() == pair[1].parameters().vec())
                .count();
            assert!(verified > 1, "must exercise multiple passes");
        }
        return;
    }
    let path = std::env::temp_dir().join(format!(
        "minuit2-trace-{}-{child_case}.jsonl",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test_name, "--nocapture"])
        .env("MINUIT2_TRACE_TEST_CASE", child_case)
        .env("MINUIT2_RS_TRACE_JSONL", &path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let trace = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    let field = |line: &str, key: &str| -> usize {
        line.split(&format!("\"{key}\":"))
            .nth(1)
            .unwrap()
            .split([',', '}'])
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    let records: Vec<_> = trace
        .lines()
        .map(|line| (field(line, "iter"), field(line, "nfcn")))
        .collect();
    assert!(records.len() >= 2);
    assert_eq!(records[0].0, 0);
    assert_eq!(
        records.iter().filter(|r| r.0 == 0).count(),
        1,
        "{records:?}"
    );
    for pair in records.windows(2) {
        assert!(
            pair[1].0 > pair[0].0,
            "iteration went backward: {records:?}"
        );
        assert!(pair[1].1 >= pair[0].1, "nfcn went backward: {records:?}");
    }
}

#[cfg(feature = "trace")]
#[test]
fn analytical_trace_counts_forward_from_the_seed() {
    check_trace(
        "analytical",
        "analytical_trace_counts_forward_from_the_seed",
    );
}

#[cfg(feature = "trace")]
#[test]
fn reseeded_trace_has_one_seed_record() {
    check_trace("reseed", "reseeded_trace_has_one_seed_record");
}
