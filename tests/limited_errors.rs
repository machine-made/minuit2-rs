// SPDX-License-Identifier: LGPL-2.1-or-later
//! Errors of parameters with limits against ROOT Minuit2 v6-36-08.
//!
//! The transform from internal to external values is not linear, so ROOT takes the external
//! error of a parameter with limits as the mean of two one-sided changes of its value.
#![expect(
    clippy::print_stdout,
    reason = "the test prints the accuracy that it measures"
)]

use std::f64::consts::PI;
use std::path::PathBuf;
use std::process::Command;

use minuit2::{FCN, MnHesse, MnMigrad, MnUserParameters};
use serde_json::Value;

/// Limits of one parameter, as `ref_compare_runner` sets them for each workload.
#[derive(Clone, Copy)]
enum Limits {
    Lower(f64),
    Upper(f64),
    /// Both limits. The sine transform reaches every external value at two internal angles:
    /// `theta` on the rising side of the sine and `pi - theta` on the falling side.
    /// `falling` tells which side the fit ended on.
    Both {
        lower: f64,
        upper: f64,
        falling: bool,
    },
}

const STATE_CASES: [(&str, [Limits; 2]); 3] = [
    (
        "quadratic2_lower_limited_migrad",
        [Limits::Lower(0.0), Limits::Lower(-2.5)],
    ),
    (
        "quadratic2_upper_limited_migrad",
        [Limits::Upper(1.8), Limits::Upper(-1.5)],
    ),
    (
        "quadratic2_limited_migrad",
        [
            Limits::Both {
                lower: 0.0,
                upper: 2.0,
                falling: true,
            },
            Limits::Both {
                lower: -3.0,
                upper: -1.0,
                falling: false,
            },
        ],
    ),
];

fn numbers(value: &Value, what: &str) -> Vec<f64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("{what}: not an array"))
        .iter()
        .map(|v| {
            v.as_f64()
                .unwrap_or_else(|| panic!("{what}: entry is not a number"))
        })
        .collect()
}

fn rust_report(id: &str) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_ref_compare_runner"))
        .args(["--workload", id])
        .output()
        .expect("run ref_compare_runner");
    assert!(output.status.success(), "runner failed for {id}");
    serde_json::from_slice(&output.stdout).expect("runner output is JSON")
}

fn root_report(id: &str) -> Value {
    let path: PathBuf = [
        env!("CARGO_MANIFEST_DIR"),
        "reports",
        "verification",
        "raw",
        "ref",
        &format!("{id}.json"),
    ]
    .iter()
    .collect();
    let text = std::fs::read_to_string(&path).expect("read the stored ROOT file");
    serde_json::from_str(&text).expect("stored ROOT file is JSON")
}

/// Print one error, and record it when it is further from ROOT than `tolerance` (relative).
fn compare(label: &str, got: f64, want: f64, tolerance: f64, mismatches: &mut Vec<String>) {
    let rel = (got - want).abs() / want.abs();
    println!("{label}: rust {got} root {want} relative difference {rel:e}");
    if rel.is_nan() || rel > tolerance {
        mismatches.push(format!("{label}: rust {got} root {want}"));
    }
}

fn assert_no_mismatch(mismatches: &[String], tolerance: f64) {
    assert!(
        mismatches.is_empty(),
        "errors differ from ROOT by more than {tolerance:e} (relative):\n{}",
        mismatches.join("\n")
    );
}

/// ROOT's stored fit state gives ROOT's stored errors through `int2ext_error`.
///
/// The stored file holds the external values and the external covariance. The internal error
/// follows from them: `sqrt(cov_ii)` is the external error scaled by the derivative of the
/// transform, so dividing by that derivative gives the internal error that ROOT passed in.
///
/// For two limits, the branch of the internal angle matters. When the internal error is above
/// one, ROOT replaces the change at `internal + err` by `upper - lower`. That is the change
/// on the rising side of the sine on one branch and on the falling side on the other, so the
/// two branches give different errors. The stored file keeps only the external value, so the
/// table above records the branch the fit ended on. Only `x` of `quadratic2_limited_migrad`
/// has an internal error above one, and it ended on the falling side.
///
/// The worst relative difference measured is 5e-16. The tolerance leaves a margin of about
/// 2000. A wrong formula moves an error by tens of percent.
#[test]
fn limited_error_formula_matches_root_state() {
    const TOLERANCE: f64 = 1e-12;
    let mut mismatches = Vec::new();
    for (id, limits) in STATE_CASES {
        let root = root_report(id);
        let values = numbers(&root["params"], id);
        let errors = numbers(&root["errors"], id);
        assert_eq!(errors.len(), limits.len(), "{id}: number of errors");

        let mut params = MnUserParameters::new();
        for (k, limit) in limits.iter().enumerate() {
            let name = format!("p{k}");
            match *limit {
                Limits::Lower(lower) => params.add_lower_limited(name, values[k], 0.1, lower),
                Limits::Upper(upper) => params.add_upper_limited(name, values[k], 0.1, upper),
                Limits::Both { lower, upper, .. } => {
                    params.add_limited(name, values[k], 0.1, lower, upper)
                }
            };
        }
        let trafo = params.trafo();

        for (k, want) in errors.iter().enumerate() {
            let mut internal = trafo.ext2int(k, values[k]);
            if matches!(limits[k], Limits::Both { falling: true, .. }) {
                internal = PI - internal;
            }
            let covariance = root["covariance"][k][k]
                .as_f64()
                .unwrap_or_else(|| panic!("{id}: covariance entry is not a number"));
            let internal_error = covariance.sqrt() / trafo.dint2ext(k, internal).abs();
            let got = trafo.int2ext_error(k, internal, internal_error);
            compare(
                &format!("{id} errors[{k}]"),
                got,
                *want,
                TOLERANCE,
                &mut mismatches,
            );
        }
    }
    assert_no_mismatch(&mismatches, TOLERANCE);
}

/// The Rust fit reports ROOT's errors for lower, upper, and two-sided limits.
///
/// The worst relative difference measured is 1.2e-10, against a tolerance of 1e-6.
#[test]
fn limited_errors_match_root_end_to_end() {
    const TOLERANCE: f64 = 1e-6;
    let mut mismatches = Vec::new();
    for id in [
        "quadratic2_lower_limited_migrad",
        "quadratic2_upper_limited_migrad",
        "quadratic2_limited_migrad",
    ] {
        let rust = numbers(&rust_report(id)["errors"], id);
        let root = numbers(&root_report(id)["errors"], id);
        assert_eq!(rust.len(), root.len(), "{id}: number of errors differs");
        for (k, (r, o)) in rust.iter().zip(&root).enumerate() {
            compare(
                &format!("{id} errors[{k}]"),
                *r,
                *o,
                TOLERANCE,
                &mut mismatches,
            );
        }
    }
    assert_no_mismatch(&mismatches, TOLERANCE);
}

/// The same quadratic as `ref_compare_runner`, so the stored ROOT errors apply.
struct Quadratic2;

impl FCN for Quadratic2 {
    fn value(&self, p: &[f64]) -> f64 {
        let (x, y) = (p[0], p[1]);
        let dx = x - 1.0;
        let dy = y + 2.0;
        dx * dx + 4.0 * dy * dy + 0.3 * x * y
    }
}

/// HESSE reports the same nonlinear errors as MIGRAD and as ROOT.
///
/// Before this test, the HESSE path set each error to sqrt(covariance(i, i)).
/// That is the linearised error. ROOT takes `Int2extError` of the internal
/// error instead. For `quadratic2_limited_migrad` the linearised error of x
/// is 1.003 against ROOT's 1.336. HESSE has its own accuracy profile here:
/// its worst measured relative difference against the stored ROOT errors is
/// 5.6e-7, against the 1e-6 tolerance (a margin of about 1.8). The MIGRAD
/// end-to-end test above measures 1.2e-10 on the same cases, so it does not
/// set this tolerance. The old linearised formula was off by 2.6 to 25
/// percent on these cases, far outside the tolerance.
/// The stored ROOT errors come from ROOT MIGRAD runs. ROOT builds the user
/// errors of a minimum through the same nonlinear transform after MIGRAD
/// and after HESSE, so they are the reference for the reported errors here.
#[test]
fn hesse_errors_match_root_for_limited_parameters() {
    const TOLERANCE: f64 = 1e-6;
    let mut mismatches = Vec::new();
    let cases: [(&str, MnMigrad); 3] = [
        (
            "quadratic2_lower_limited_migrad",
            MnMigrad::new()
                .add_lower_limited("x", 0.4, 0.1, 0.0)
                .add_lower_limited("y", -1.0, 0.1, -2.5)
                .tolerance(0.1),
        ),
        (
            "quadratic2_upper_limited_migrad",
            MnMigrad::new()
                .add_upper_limited("x", 0.4, 0.1, 1.8)
                .add_upper_limited("y", -1.0, 0.1, -1.5)
                .tolerance(0.1),
        ),
        (
            "quadratic2_limited_migrad",
            MnMigrad::new()
                .add_limited("x", 0.4, 0.1, 0.0, 2.0)
                .add_limited("y", -1.0, 0.1, -3.0, -1.0)
                .tolerance(0.1),
        ),
    ];
    for (id, fit) in cases {
        let f = Quadratic2;
        let minimum = fit.minimize(&f);
        let hesse = MnHesse::new().calculate(&f, &minimum);
        assert!(hesse.is_valid(), "{id}: HESSE did not converge");
        let got = hesse.user_state().errors();
        let want = numbers(&root_report(id)["errors"], id);
        assert_eq!(got.len(), want.len(), "{id}: number of errors differs");
        for (k, (r, o)) in got.iter().zip(&want).enumerate() {
            compare(
                &format!("{id} hesse errors[{k}]"),
                *r,
                *o,
                TOLERANCE,
                &mut mismatches,
            );
        }
    }
    assert_no_mismatch(&mismatches, TOLERANCE);
}

fn assert_close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-15,
        "{what}: got {got}, want {want}"
    );
}

#[test]
fn both_limits_error_is_sine_of_internal_error() {
    let mut params = MnUserParameters::new();
    params.add_limited("x", 0.0, 0.1, -1.0, 1.0);
    let got = params.trafo().int2ext_error(0, 0.0, 0.1);
    assert_close(got, 0.1_f64.sin(), "limits -1 and 1");
    assert_close(got, 0.099_833_416_646_828_15, "limits -1 and 1, literal");
}

#[test]
fn both_limits_error_above_one_uses_the_whole_range() {
    let mut params = MnUserParameters::new();
    params.add_limited("x", 0.0, 0.1, -1.0, 1.0);
    let got = params.trafo().int2ext_error(0, 0.0, 2.0);
    // ROOT sets du1 to upper - lower = 2; du2 is sin(-2).
    assert_close(
        got,
        2.0_f64.midpoint(2.0_f64.sin()),
        "limits -1 and 1, error 2",
    );
}

#[test]
fn lower_limit_error_averages_the_two_one_sided_changes() {
    let mut params = MnUserParameters::new();
    params.add_lower_limited("x", 1.0, 0.1, 0.0);
    let got = params.trafo().int2ext_error(0, 1.0, 0.5);
    assert_close(got, 0.342_370_824_491_049_83, "lower limit 0");
}

#[test]
fn upper_limit_error_averages_the_two_one_sided_changes() {
    let mut params = MnUserParameters::new();
    params.add_upper_limited("x", 1.0, 0.1, 0.0);
    let got = params.trafo().int2ext_error(0, 1.0, 0.5);
    assert_close(got, 0.342_370_824_491_049_83, "upper limit 0");
}

/// HESSE at an exact upper limit reports the nonlinear transform of the
/// internal error, not the square root of the covariance diagonal.
///
/// The fit of (x - 2)^2 with an upper limit of 1 ends at x = 1. There the
/// derivative of the square-root transform is zero, so the linearly
/// transformed covariance diagonal is zero to roundoff. The internal error
/// is 1: the internal curvature there is the external slope -2 times the
/// transform second derivative -1. ROOT's `Int2extError` at internal 0
/// with error 1 is sqrt(2) - 1 on each side, hence the reported error.
///
/// Tolerances, each with its measured margin:
/// - Landing at the limit: 1e-9 absolute in x. MIGRAD reaches the bound
///   through its internal line search rather than an exact projection,
///   so an exact equality assertion would break on rounding-level
///   changes. The measured landing is exactly 1.0. At 1e-9 from the
///   limit the square-root transform internal coordinate is 4.5e-5 from
///   0 and the nonlinear error shifts by about 1.6e-9 relative, far
///   below the 1e-6 tolerance below.
/// - Reported error: 1e-6 relative. The measured relative difference
///   from sqrt(2) - 1 is 5.2e-9, a margin of about 190.
/// - Linearised error: at most 1 percent of the reported error. The
///   measured ratio is 1.3e-9, because the transform derivative at the
///   limit is zero. A report using the linearised value would sit at
///   ratio 1, a hundredfold above this threshold, so the threshold
///   separates the two formulas with wide margins on both sides.
#[test]
fn hesse_error_at_exact_upper_limit_uses_nonlinear_transform() {
    let f = |p: &[f64]| (p[0] - 2.0).powi(2);
    let min = MnMigrad::new()
        .add_upper_limited("x", 0.0, 0.1, 1.0)
        .minimize(&f);
    assert!(min.is_valid(), "MIGRAD did not converge");
    assert!(
        matches!(
            (min.params()[0] - 1.0).abs().partial_cmp(&1e-9),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        ),
        "fit must end at the upper limit within 1e-9: got {}",
        min.params()[0]
    );
    let hesse = MnHesse::new().calculate(&f, &min);
    assert!(hesse.is_valid(), "HESSE did not converge");
    let got = hesse.user_state().errors()[0];
    let want = 2.0_f64.sqrt() - 1.0;
    assert!(
        matches!(
            (got - want).abs().partial_cmp(&(1e-6 * want)),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        ),
        "HESSE error at the limit: got {got}, want {want}"
    );
    let linearised = hesse
        .user_state()
        .covariance()
        .expect("HESSE covariance")
        .get(0, 0)
        .sqrt();
    assert!(
        matches!(
            linearised.partial_cmp(&(0.01 * got)),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        ),
        "linearised error {linearised} must differ from the reported error {got} at the limit"
    );
}

#[test]
fn error_without_limits_is_unchanged() {
    let mut params = MnUserParameters::new();
    params.add("x", 1.0, 0.1);
    assert_eq!(
        params.trafo().int2ext_error(0, 1.0, 0.5).to_bits(),
        0.5_f64.to_bits()
    );
}

/// The external value of a parameter with two limits must not round past one of them.
#[test]
fn two_limits_hold_to_the_last_digit() {
    use minuit2::transform::{ParameterTransform, SinTransform};
    let mut old = 0;
    for k in 0..1000 {
        let lower = 0.137 * f64::from(k) - 70.0;
        let upper = 0.0113 * f64::from(k) + 71.3;
        for angle in [1.0, -1.0, 0.999_999_99, -0.999_999_99] {
            let angle = angle * std::f64::consts::FRAC_PI_2;
            let sum = lower + 0.5 * (upper - lower) * (angle.sin() + 1.0);
            old += u32::from(!(lower..=upper).contains(&sum));
            let external = SinTransform.int2ext(angle, upper, lower);
            assert!(
                (lower..=upper).contains(&external),
                "{external} is not in {lower}..={upper}"
            );
        }
    }
    assert!(
        old > 0,
        "no sum rounds past a limit, so this test shows nothing"
    );
    assert!(SinTransform.int2ext(f64::NAN, 1.0, 0.0).is_nan());
    // The comparisons are exact, because infinity and the largest number are the expected results,
    // and no rounding is allowed.
    // The width of these limits is too large for a number, and the result shows it.
    assert_eq!(SinTransform.int2ext(0.0, 1e308, -1e308), f64::INFINITY);
    // This width is a number, but the sum at the upper limit rounds to infinity.
    let largest = SinTransform.int2ext(std::f64::consts::FRAC_PI_2, f64::MAX, 3e307);
    assert_eq!(largest, f64::MAX);
    // Swapped limits give the same range. The sine of 0 is exact, and the bound is about two last
    // digits of the result.
    assert!((SinTransform.int2ext(0.0, 1.0, 3.0) - 2.0).abs() < 1e-15);
}
