// SPDX-License-Identifier: LGPL-2.1-or-later
//! Run local numerical reference comparisons from command line arguments.
#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "the program prints its results and errors"
)]

use minuit2::{
    FCN, FCNGradient, MnContours, MnHesse, MnMigrad, MnMinimize, MnMinos, MnScan, MnSimplex,
};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
struct RunResult {
    workload: String,
    algorithm: String,
    valid: bool,
    fval: f64,
    edm: f64,
    nfcn: usize,
    params: Vec<f64>,
    errors: Vec<f64>,
    covariance: Option<Vec<Vec<f64>>>,
    minos: Option<MinosResult>,
    points: Option<Vec<(f64, f64)>>,
    contour: Option<ContourResult>,
}

#[derive(Debug, Clone)]
struct MinosResult {
    valid: bool,
    parameter: usize,
    lower: f64,
    upper: f64,
    nfcn: usize,
}

#[derive(Debug, Clone)]
struct ContourResult {
    points: Vec<(f64, f64)>,
    x_minos_valid: bool,
    y_minos_valid: bool,
}

fn parse_workload_arg() -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--workload" {
            return args.next();
        }
        if let Some(rest) = arg.strip_prefix("--workload=") {
            return Some(rest.to_string());
        }
    }
    None
}

fn vec_json(v: &[f64]) -> String {
    // Debug formatting preserves the exact f64 when the browser parity runner parses JSON.
    let items = v
        .iter()
        .map(|x| format!("{x:?}"))
        .collect::<Vec<_>>()
        .join(",");
    format!("[{items}]")
}

fn mat_json(m: &[Vec<f64>]) -> String {
    let rows = m.iter().map(|r| vec_json(r)).collect::<Vec<_>>().join(",");
    format!("[{rows}]")
}

fn points_json(points: &[(f64, f64)]) -> String {
    let rows = points
        .iter()
        .map(|(x, y)| vec_json(&[*x, *y]))
        .collect::<Vec<_>>()
        .join(",");
    format!("[{rows}]")
}

fn to_json(result: &RunResult) -> String {
    let cov_json = result
        .covariance
        .as_ref()
        .map_or_else(|| "null".to_string(), |m| mat_json(m));
    let minos_json = result.minos.as_ref().map_or_else(
        || "null".to_string(),
        |m| {
            format!(
                "{{\"valid\":{},\"parameter\":{},\"lower\":{:?},\"upper\":{:?},\"nfcn\":{}}}",
                if m.valid { "true" } else { "false" },
                m.parameter,
                m.lower,
                m.upper,
                m.nfcn
            )
        },
    );
    let scan_points_json = result
        .points
        .as_deref()
        .map_or_else(|| "null".to_string(), points_json);
    let contour_json = result.contour.as_ref().map_or_else(
        || "null".to_string(),
        |contour| {
            format!(
                "{{\"points\":{},\"xMinosValid\":{},\"yMinosValid\":{}}}",
                points_json(&contour.points),
                contour.x_minos_valid,
                contour.y_minos_valid
            )
        },
    );

    format!(
        concat!(
            "{{",
            "\"runner\":\"minuit2-rs\",",
            "\"workload\":\"{}\",",
            "\"algorithm\":\"{}\",",
            "\"valid\":{},",
            "\"fval\":{:?},",
            "\"edm\":{:?},",
            "\"nfcn\":{},",
            "\"params\":{},",
            "\"errors\":{},",
            "\"has_covariance\":{},",
            "\"covariance\":{},",
            "\"has_minos\":{},",
            "\"minos\":{},",
            "\"points\":{},",
            "\"contour\":{}",
            "}}"
        ),
        result.workload,
        result.algorithm,
        if result.valid { "true" } else { "false" },
        result.fval,
        result.edm,
        result.nfcn,
        vec_json(&result.params),
        vec_json(&result.errors),
        if result.covariance.is_some() {
            "true"
        } else {
            "false"
        },
        cov_json,
        if result.minos.is_some() {
            "true"
        } else {
            "false"
        },
        minos_json,
        scan_points_json,
        contour_json
    )
}

fn covariance_dense(min: &minuit2::FunctionMinimum) -> Option<Vec<Vec<f64>>> {
    let cov = min.user_state().covariance()?;
    let n = cov.nrow();
    let mut out = vec![vec![0.0; n]; n];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = cov.get(i, j);
        }
    }
    Some(out)
}

fn common_result(workload: &str, algorithm: &str, min: &minuit2::FunctionMinimum) -> RunResult {
    RunResult {
        workload: workload.to_string(),
        algorithm: algorithm.to_string(),
        valid: min.is_valid(),
        fval: min.fval(),
        edm: min.edm(),
        nfcn: min.nfcn(),
        params: min.params(),
        errors: min.user_state().errors(),
        covariance: covariance_dense(min),
        minos: None,
        points: None,
        contour: None,
    }
}

struct Quadratic3;

impl FCN for Quadratic3 {
    fn value(&self, p: &[f64]) -> f64 {
        let (x, y, z) = (p[0], p[1], p[2]);
        x * x + 10.0 * y * y + 100.0 * z * z + 2.0 * x * y + 4.0 * x * z + 8.0 * y * z
    }
}

impl FCNGradient for Quadratic3 {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        let (x, y, z) = (p[0], p[1], p[2]);
        vec![
            2.0 * x + 2.0 * y + 4.0 * z,
            2.0 * x + 20.0 * y + 8.0 * z,
            4.0 * x + 8.0 * y + 200.0 * z,
        ]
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

struct Quadratic2;

impl FCN for Quadratic2 {
    fn value(&self, p: &[f64]) -> f64 {
        let (x, y) = (p[0], p[1]);
        let dx = x - 1.0;
        let dy = y + 2.0;
        dx * dx + 4.0 * dy * dy + 0.3 * x * y
    }
}

/// Two strongly correlated parameters in a slightly curved valley, which leaves no equal gaps on the contour.
struct Curved2;

impl FCN for Curved2 {
    fn value(&self, p: &[f64]) -> f64 {
        let dx = p[0] - 1.0;
        let dy = p[1] + 2.0 - 0.1 * dx * dx;
        (dx * dx - 1.9 * dx * dy + dy * dy) / 0.0975
    }
}

struct QuadraticNoG2;

impl FCN for QuadraticNoG2 {
    fn has_gradient(&self) -> bool {
        true
    }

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
        vec![2.0, 0.0, 2.0]
    }

    fn has_g2(&self) -> bool {
        false
    }
}

impl FCNGradient for QuadraticNoG2 {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        vec![2.0 * (p[0] - 1.0), 2.0 * (p[1] + 2.0)]
    }
}

/// Coupled quadratic with a supplied gradient and either G2 or the Hessian.
struct Quadratic3Limited {
    hessian: bool,
}

impl FCN for Quadratic3Limited {
    fn value(&self, p: &[f64]) -> f64 {
        let (dx, dy, dz) = (p[0] - 1.0, p[1] + 2.0, p[2] - 3.0);
        dx * dx + 4.0 * dy * dy + 2.0 * dz * dz + 0.3 * dx * dy + 0.2 * dy * dz
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn has_g2(&self) -> bool {
        !self.hessian
    }

    fn g2(&self, _p: &[f64]) -> Vec<f64> {
        vec![2.0, 8.0, 4.0]
    }

    fn has_hessian(&self) -> bool {
        self.hessian
    }

    // Symmetric matrix, stored as the lower triangle by rows.
    fn hessian(&self, _p: &[f64]) -> Vec<f64> {
        vec![2.0, 0.3, 8.0, 0.0, 0.2, 4.0]
    }
}

impl FCNGradient for Quadratic3Limited {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        let (dx, dy, dz) = (p[0] - 1.0, p[1] + 2.0, p[2] - 3.0);
        vec![
            2.0 * dx + 0.3 * dy,
            8.0 * dy + 0.3 * dx + 0.2 * dz,
            4.0 * dz + 0.2 * dy,
        ]
    }
}

/// x has two limits, y a lower limit, z an upper limit.
fn limited3_migrad() -> MnMigrad {
    MnMigrad::new()
        .add_limited("x", 3.0, 0.1, 0.0, 5.0)
        .add_lower_limited("y", 0.0, 0.1, -3.0)
        .add_upper_limited("z", 1.0, 0.1, 4.0)
        .tolerance(0.1)
}

fn run_quadratic3_limited_g2_migrad() -> RunResult {
    let f = Quadratic3Limited { hessian: false };
    let min = limited3_migrad().minimize_grad(&f);
    common_result("quadratic3_limited_g2_migrad", "migrad", &min)
}

fn run_quadratic3_limited_hessian_hesse() -> RunResult {
    let f = Quadratic3Limited { hessian: true };
    let min = limited3_migrad().minimize_grad(&f);
    let min_h = MnHesse::new().calculate(&f, &min);
    common_result("quadratic3_limited_hessian_hesse", "migrad+hesse", &min_h)
}

fn run_quadratic3_fixx_migrad() -> RunResult {
    let f = Quadratic3;
    let min = MnMigrad::new()
        .add("x", 1.0, 0.1)
        .add("y", 2.0, 0.1)
        .add("z", 3.0, 0.1)
        .fix(0)
        .tolerance(0.1)
        .minimize_grad(&f);
    common_result("quadratic3_fixx_migrad", "migrad", &min)
}

fn run_quadratic3_fixx_hesse() -> RunResult {
    let f = Quadratic3;
    let min = MnMigrad::new()
        .add("x", 1.0, 0.1)
        .add("y", 2.0, 0.1)
        .add("z", 3.0, 0.1)
        .fix(0)
        .tolerance(0.1)
        .minimize_grad(&f);
    let min_h = MnHesse::new().calculate(&f, &min);
    common_result("quadratic3_fixx_hesse", "migrad+hesse", &min_h)
}

fn run_rosenbrock2_migrad() -> RunResult {
    let f = Rosenbrock2;
    let min = MnMigrad::new()
        .add("x", 0.0, 0.1)
        .add("y", 0.0, 0.1)
        .tolerance(0.1)
        .minimize(&f);
    common_result("rosenbrock2_migrad", "migrad", &min)
}

fn run_quadratic2_minos_p0() -> RunResult {
    let f = Quadratic2;
    let min = MnMigrad::new()
        .add("x", 0.4, 0.1)
        .add("y", -1.0, 0.1)
        .tolerance(0.1)
        .minimize(&f);
    let min_h = MnHesse::new().calculate(&f, &min);
    let me = MnMinos::new(&f, &min_h).minos_error(0);

    let mut result = common_result("quadratic2_minos_p0", "migrad+hesse+minos", &min_h);
    result.minos = Some(MinosResult {
        valid: me.is_valid(),
        parameter: me.parameter(),
        lower: me.lower_error(),
        upper: me.upper_error(),
        nfcn: me.nfcn(),
    });
    result
}

fn run_quadratic2_minos_p1() -> RunResult {
    let f = Quadratic2;
    let min = MnMigrad::new()
        .add("x", 0.4, 0.1)
        .add("y", -1.0, 0.1)
        .tolerance(0.1)
        .minimize(&f);
    let min_h = MnHesse::new().calculate(&f, &min);
    let me = MnMinos::new(&f, &min_h).minos_error(1);

    let mut result = common_result("quadratic2_minos_p1", "migrad+hesse+minos", &min_h);
    result.minos = Some(MinosResult {
        valid: me.is_valid(),
        parameter: me.parameter(),
        lower: me.lower_error(),
        upper: me.upper_error(),
        nfcn: me.nfcn(),
    });
    result
}

fn run_quadratic2_simplex() -> RunResult {
    let f = Quadratic2;
    let min = MnSimplex::new()
        .add("x", 0.4, 0.1)
        .add("y", -1.0, 0.1)
        .tolerance(0.1)
        .minimize(&f);
    common_result("quadratic2_simplex", "simplex", &min)
}

fn run_rosenbrock2_minimize() -> RunResult {
    let f = Rosenbrock2;
    let min = MnMinimize::new()
        .add("x", 0.0, 0.1)
        .add("y", 0.0, 0.1)
        .tolerance(0.1)
        .minimize(&f);
    common_result("rosenbrock2_minimize", "minimize", &min)
}

fn run_quadratic2_limited_migrad() -> RunResult {
    let f = Quadratic2;
    let min = MnMigrad::new()
        .add_limited("x", 0.4, 0.1, 0.0, 2.0)
        .add_limited("y", -1.0, 0.1, -3.0, -1.0)
        .tolerance(0.1)
        .minimize(&f);
    common_result("quadratic2_limited_migrad", "migrad", &min)
}

fn run_quadratic2_lower_limited_migrad() -> RunResult {
    let f = Quadratic2;
    let min = MnMigrad::new()
        .add_lower_limited("x", 0.4, 0.1, 0.0)
        .add_lower_limited("y", -1.0, 0.1, -2.5)
        .tolerance(0.1)
        .minimize(&f);
    common_result("quadratic2_lower_limited_migrad", "migrad", &min)
}

fn run_quadratic2_upper_limited_migrad() -> RunResult {
    let f = Quadratic2;
    let min = MnMigrad::new()
        .add_upper_limited("x", 0.4, 0.1, 1.8)
        .add_upper_limited("y", -1.0, 0.1, -1.5)
        .tolerance(0.1)
        .minimize(&f);
    common_result("quadratic2_upper_limited_migrad", "migrad", &min)
}

fn run_rosenbrock2_migrad_strategy2() -> RunResult {
    let f = Rosenbrock2;
    let min = MnMigrad::new()
        .add("x", 0.0, 0.1)
        .add("y", 0.0, 0.1)
        .with_strategy(2)
        .tolerance(0.1)
        .minimize(&f);
    common_result("rosenbrock2_migrad_strategy2", "migrad_s2", &min)
}

fn run_quadratic2_scan_p0() -> RunResult {
    let f = Quadratic2;
    let min = MnMigrad::new()
        .add("x", 0.4, 0.1)
        .add("y", -1.0, 0.1)
        .tolerance(0.1)
        .minimize(&f);
    // 60 steps are the grid of ROOT's `Scan(0, 61, 0, 0)`: ROOT counts points, and we count steps.
    let points = MnScan::new(&f, &min).scan(0, 60, 0.0, 0.0);
    let mut result = common_result("quadratic2_scan_p0", "migrad+scan", &min);
    result.points = Some(points);
    result
}

fn run_quadratic2_scan_p1_limited() -> RunResult {
    let f = Quadratic2;
    let min = MnMigrad::new()
        .add_limited("x", 0.4, 0.1, 0.0, 2.0)
        .add_limited("y", -1.0, 0.1, -3.0, -1.0)
        .tolerance(0.1)
        .minimize(&f);
    let points = MnScan::new(&f, &min).scan(1, 60, 0.0, 0.0);
    let mut result = common_result("quadratic2_scan_p1_limited", "migrad+scan", &min);
    result.points = Some(points);
    result
}

fn run_contours(workload: &'static str, f: &impl FCN, points: usize) -> RunResult {
    let min = MnMigrad::new()
        .add("x", 0.4, 0.1)
        .add("y", -1.0, 0.1)
        .tolerance(0.1)
        .minimize(f);
    let min_h = MnHesse::new().calculate(f, &min);
    let contour = MnContours::new(f, &min_h).contour(0, 1, points);
    let mut result = common_result(workload, "migrad+hesse+contours", &min_h);
    result.contour = Some(ContourResult {
        points: contour.points,
        x_minos_valid: contour.x_minos.is_valid(),
        y_minos_valid: contour.y_minos.is_valid(),
    });
    result
}

fn run_quadratic2_contours_01() -> RunResult {
    run_contours("quadratic2_contours_01", &Quadratic2, 12)
}

fn run_curved2_contours_01() -> RunResult {
    run_contours("curved2_contours_01", &Curved2, 20)
}

fn run_quadratic2_no_g2_migrad() -> RunResult {
    let f = QuadraticNoG2;
    let min = MnMigrad::new()
        .add("x", 0.4, 0.1)
        .add("y", -1.0, 0.1)
        .tolerance(0.1)
        .minimize_grad(&f);
    common_result("quadratic2_no_g2_migrad", "migrad_no_g2", &min)
}

/// Match the display units of ROOT Math/Util.cxx for diagnostic runs.
/// Keep the elapsed time out of the machine-readable comparison.
fn print_time(elapsed: Duration) -> String {
    use std::fmt::Write;

    let mut secs = elapsed.as_secs();
    let mut text = String::new();
    for (scale, unit) in [(86400, "d"), (3600, "h"), (60, "min")] {
        if secs >= scale {
            let _ = write!(text, "{} {unit} ", secs / scale);
            secs %= scale;
        }
    }
    let ns = elapsed.subsec_nanos();
    let (value, unit) = if elapsed.as_secs() > 0 {
        (Duration::new(secs, ns).as_secs_f64(), "s")
    } else if ns >= 1_000_000 {
        (f64::from(ns) * 1e-6, "ms")
    } else if ns >= 1_000 {
        (f64::from(ns) * 1e-3, "μs")
    } else {
        return format!("{ns} ns");
    };
    // The C++ stream uses six significant digits.
    let places = if value >= 1.0 {
        if value >= 100.0 {
            3
        } else if value >= 10.0 {
            4
        } else {
            5
        }
    } else if ns == 0 {
        return format!("{text}0 s");
    } else if ns < 100_000 {
        // The seconds remaining after an exact minute can be tiny. The
        // integral nanosecond remainder has at most five significant digits.
        return format!("{text}{} s", format!("{value:e}").replace("e-", "e-0"));
    } else {
        14 - ns.ilog10() as usize
    };
    let number = format!("{value:.places$}");
    let _ = write!(
        text,
        "{} {unit}",
        number.trim_end_matches('0').trim_end_matches('.')
    );
    text
}

#[test]
fn timing_units_match_root() {
    for (ns, expected) in [
        (0, "0 ns"),
        (999, "999 ns"),
        (1_000, "1 μs"),
        (1_234_567, "1.23457 ms"),
        (123_456_789, "123.457 ms"),
        (1_000_000_000, "1 s"),
        (60_000_000_000, "1 min 0 s"),
        (60_000_000_001, "1 min 1e-09 s"),
        (60_012_345_678, "1 min 0.0123457 s"),
        (90_061_000_000_000, "1 d 1 h 1 min 1 s"),
    ] {
        assert_eq!(print_time(Duration::from_nanos(ns)), expected);
    }
}

fn main() {
    let Some(workload) = parse_workload_arg() else {
        eprintln!("usage: cargo run --bin ref_compare_runner -- --workload <id> [--timing]");
        std::process::exit(2);
    };

    let started = std::env::args()
        .any(|arg| arg == "--timing")
        .then(Instant::now);
    let result = match workload.as_str() {
        "quadratic3_fixx_migrad" => run_quadratic3_fixx_migrad(),
        "quadratic3_fixx_hesse" => run_quadratic3_fixx_hesse(),
        "rosenbrock2_migrad" => run_rosenbrock2_migrad(),
        "quadratic2_minos_p0" => run_quadratic2_minos_p0(),
        "quadratic2_minos_p1" => run_quadratic2_minos_p1(),
        "quadratic2_simplex" => run_quadratic2_simplex(),
        "rosenbrock2_minimize" => run_rosenbrock2_minimize(),
        "quadratic2_limited_migrad" => run_quadratic2_limited_migrad(),
        "quadratic2_lower_limited_migrad" => run_quadratic2_lower_limited_migrad(),
        "quadratic2_upper_limited_migrad" => run_quadratic2_upper_limited_migrad(),
        "rosenbrock2_migrad_strategy2" => run_rosenbrock2_migrad_strategy2(),
        "quadratic2_scan_p0" => run_quadratic2_scan_p0(),
        "quadratic2_scan_p1_limited" => run_quadratic2_scan_p1_limited(),
        "quadratic2_contours_01" => run_quadratic2_contours_01(),
        "curved2_contours_01" => run_curved2_contours_01(),
        "quadratic2_no_g2_migrad" => run_quadratic2_no_g2_migrad(),
        "quadratic3_limited_g2_migrad" => run_quadratic3_limited_g2_migrad(),
        "quadratic3_limited_hessian_hesse" => run_quadratic3_limited_hessian_hesse(),
        _ => {
            eprintln!("unknown workload: {workload}");
            std::process::exit(3);
        }
    };

    if let Some(start) = started {
        eprintln!("{workload} {}", print_time(start.elapsed()));
    }
    println!("{}", to_json(&result));
}
