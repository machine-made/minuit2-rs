// SPDX-License-Identifier: LGPL-2.1-or-later
//! Models, input and results of the random fits. `tools/random_fits_cpp/main.cpp` does the same
//! with ROOT, and has the same models with the same order of operations.

use std::cell::Cell;
use std::hash::{DefaultHasher, Hash, Hasher};

use minuit2::minimum::error::ErrorMatrixStatus;
use minuit2::{
    FCN, FCNGradient, FunctionMinimum, MinuitParameter, MnContours, MnHesse, MnMigrad, MnMinos,
    MnScanMinimizer, MnSimplex,
};
use serde_json::{Value, json};

/// An objective made of `+`, `-`, `*`, `/` and `sqrt`, so every machine gets the same bits.
struct Model<'a> {
    name: &'a str,
    c: Vec<f64>,
    /// 0: none, 1: gradient, 2: and second derivatives, 3: gradient and Hessian.
    derivatives: u64,
    up: f64,
    /// Seed of the noise, if the values have noise.
    noise: Option<u64>,
    calls: Cell<usize>,
}

/// Largest noise, relative to the value: two units in the last place of 1.
const NOISE: f64 = 2.0 * f64::EPSILON;

impl Model<'_> {
    fn take_calls(&self) -> usize {
        self.calls.replace(0)
    }

    /// Add noise that depends only on the point, as rounding does.
    fn with_noise(&self, value: f64, p: &[f64]) -> f64 {
        let Some(seed) = self.noise else {
            return value;
        };
        let mut hasher = DefaultHasher::new();
        seed.hash(&mut hasher);
        for x in p {
            x.to_bits().hash(&mut hasher);
        }
        let share = f64::from(u32::try_from(hasher.finish() >> 32).unwrap()) / f64::from(u32::MAX);
        value + value * NOISE * (2.0 * share - 1.0)
    }

    /// Lower triangle of the Hessian, row by row.
    fn packed_hessian(&self, p: &[f64]) -> Vec<f64> {
        let c = &self.c;
        match self.name {
            "quadratic" => vec![6.0, 1.0, 4.0, 0.0, 0.5, 2.0],
            "valley" => vec![
                c[2] * (12.0 * c[0] * c[0] * p[0] * p[0] - 4.0 * c[0] * p[1]) + 2.0,
                -4.0 * c[2] * c[0] * p[0],
                2.0 * c[2],
            ],
            "well" => vec![12.0 * p[0] * p[0] - 4.0, 1.0, 8.0],
            name => panic!("{name} has no derivatives"),
        }
    }
}

impl FCN for Model<'_> {
    fn error_def(&self) -> f64 {
        self.up
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "each model is a short formula"
    )]
    fn value(&self, p: &[f64]) -> f64 {
        self.calls.set(self.calls.get() + 1);
        let c = &self.c;
        let value = match self.name {
            "quadratic" => {
                let (x, y, z) = (p[0] - 1.0, p[1] + 2.0, p[2] - 0.5);
                3.0 * x * x + 2.0 * y * y + z * z + x * y + 0.5 * y * z
            }
            // A curved valley: the contour of level `u` is known exactly.
            "valley" => {
                let (a, b) = (p[1] - c[0] * p[0] * p[0], c[1] - p[0]);
                c[2] * a * a + b * b
            }
            // Curved valleys in a row, for any number of parameters.
            "chain" => (1..p.len()).fold(0.0, |sum, i| {
                let (a, b) = (p[i] - c[0] * p[i - 1] * p[i - 1], c[1] - p[i - 1]);
                sum + c[2] * a * a + b * b
            }),
            // Every pair of parameters has the same correlation.
            "correlated" => {
                let (mut sum, mut squares, mut count) = (0.0, 0.0, 0.0);
                for x in p {
                    sum += x - c[1];
                    squares += (x - c[1]) * (x - c[1]);
                    count += 1.0;
                }
                squares - c[0] * sum * sum / count
            }
            "powell" => {
                let (a, b) = (p[0] + 10.0 * p[1], p[2] - p[3]);
                let (d, e) = (p[1] - 2.0 * p[2], p[0] - p[3]);
                a * a + 5.0 * b * b + d * d * d * d + 10.0 * e * e * e * e
            }
            "well" => {
                let a = p[0] * p[0] - 1.0;
                a * a + 0.3 * p[0] + 4.0 * p[1] * p[1] + p[0] * p[1]
            }
            "decay" => (0..12).fold(0.0, |sum, i| {
                let t = 0.5 * f64::from(i);
                let y = 2.0 / (1.0 + 0.7 * t) + 0.3 + 0.05 * f64::from((i * 7) % 5 - 2);
                let r = (y - (p[0] / (1.0 + p[1] * t) + p[2])) / 0.05;
                sum + r * r
            }),
            "peak" => (0..16).fold(0.0, |sum, i| {
                let x = 0.3 * f64::from(i) - 2.0;
                let (t, u) = ((x - 0.5) / 0.8, (x - p[1]) / p[2]);
                let y = 2.0 / (1.0 + t * t) + 0.02 * f64::from((i * 5) % 7 - 3);
                let r = (y - p[0] / (1.0 + u * u)) / 0.1;
                sum + r * r
            }),
            "beale" => {
                let (x, y) = (p[0], p[1]);
                let a = 1.5 - x + x * y;
                let b = 2.25 - x + x * y * y;
                let d = 2.625 - x + x * y * y * y;
                a * a + b * b + d * d
            }
            "root" => {
                let a = p[0] - 0.4;
                (1.0 + a * a).sqrt()
            }
            // A small well far above zero, so rounding matters.
            "offset" => {
                let (a, b) = (p[0] - 1.0, p[1] - 1.0);
                1e5 + a * a + b * b * b * b + 0.5 * b * b + a * b
            }
            // No lower bound for a small `x`.
            "cubic" => {
                let a = p[0] - 2.0;
                a * a * (1.0 + 0.1 * a)
            }
            "quartic" => {
                let a = p[0] * p[0] - 0.25;
                a * a
            }
            "kinks" => {
                let (a, b) = (p[0] - 1.0, p[1] - 1.0);
                a.abs() + b * b + 0.5 * (a + b).abs()
            }
            // Only the first two parameters matter.
            "flat" => {
                let (a, b) = (p[0] - 1.0, p[1] - 2.0);
                a * a + 2.0 * b * b + a * b
            }
            name => panic!("unknown model {name}"),
        };
        self.with_noise(value, p)
    }

    fn has_gradient(&self) -> bool {
        self.derivatives > 0
    }

    fn has_g2(&self) -> bool {
        self.derivatives == 2
    }

    fn g2(&self, p: &[f64]) -> Vec<f64> {
        let packed = self.packed_hessian(p);
        // The diagonal is at 0, 2, 5, ...
        (0..p.len()).map(|i| packed[i * (i + 3) / 2]).collect()
    }

    fn has_hessian(&self) -> bool {
        self.derivatives == 3
    }

    fn hessian(&self, p: &[f64]) -> Vec<f64> {
        self.packed_hessian(p)
    }
}

impl FCNGradient for Model<'_> {
    #[expect(
        clippy::many_single_char_names,
        reason = "each gradient is a short formula"
    )]
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        let c = &self.c;
        match self.name {
            "quadratic" => {
                let (x, y, z) = (p[0] - 1.0, p[1] + 2.0, p[2] - 0.5);
                vec![6.0 * x + y, 4.0 * y + x + 0.5 * z, 2.0 * z + 0.5 * y]
            }
            "valley" => {
                let a = p[1] - c[0] * p[0] * p[0];
                vec![
                    -4.0 * c[2] * c[0] * a * p[0] - 2.0 * (c[1] - p[0]),
                    2.0 * c[2] * a,
                ]
            }
            "well" => vec![
                4.0 * p[0] * (p[0] * p[0] - 1.0) + 0.3 + p[1],
                8.0 * p[1] + p[0],
            ],
            name => panic!("{name} has no derivatives"),
        }
    }
}

/// A number, or its name if JSON has no way to write it.
fn number(x: f64) -> Value {
    match x {
        x if x.is_nan() => json!("nan"),
        f64::INFINITY => json!("inf"),
        f64::NEG_INFINITY => json!("-inf"),
        x => json!(x),
    }
}

fn numbers(values: impl IntoIterator<Item = f64>) -> Value {
    values.into_iter().map(number).collect()
}

/// A small whole number.
fn index<T: TryFrom<u64, Error: std::fmt::Debug>>(value: &Value) -> T {
    T::try_from(value.as_u64().unwrap()).unwrap()
}

fn max_calls(case: &Value) -> usize {
    case.get("max_calls").map_or(0, index)
}

/// Add the parameters, limits and settings of a case to a minimizer.
macro_rules! configure {
    ($minimizer:expr, $case:expr) => {{
        let mut minimizer = $minimizer
            .with_strategy(index(&$case["strategy"]))
            .tolerance($case["tolerance"].as_f64().unwrap());
        // ROOT reads 0 as its default.
        if let calls @ 1.. = max_calls($case) {
            minimizer = minimizer.max_fcn(calls);
        }
        for (i, p) in $case["parameters"].as_array().unwrap().iter().enumerate() {
            let name = format!("p{i}");
            let (value, error) = (p["value"].as_f64().unwrap(), p["error"].as_f64().unwrap());
            minimizer = match (p["lower"].as_f64(), p["upper"].as_f64()) {
                (None, None) => minimizer.add(name, value, error),
                (Some(low), None) => minimizer.add_lower_limited(name, value, error, low),
                (None, Some(high)) => minimizer.add_upper_limited(name, value, error, high),
                (Some(low), Some(high)) => minimizer.add_limited(name, value, error, low, high),
            };
            if p["fixed"].as_bool() == Some(true) {
                minimizer = minimizer.fix(i);
            }
        }
        minimizer
    }};
}

/// The scan has no tolerance, no fixed parameters and no single limits.
fn scan(case: &Value) -> MnScanMinimizer {
    let mut minimizer = MnScanMinimizer::new().with_strategy(index(&case["strategy"]));
    if let calls @ 1.. = max_calls(case) {
        minimizer = minimizer.max_fcn(calls);
    }
    for (i, p) in case["parameters"].as_array().unwrap().iter().enumerate() {
        let name = format!("p{i}");
        let (value, error) = (p["value"].as_f64().unwrap(), p["error"].as_f64().unwrap());
        minimizer = match (p["lower"].as_f64(), p["upper"].as_f64()) {
            (None, None) => minimizer.add(name, value, error),
            (Some(low), Some(high)) => minimizer.add_limited(name, value, error, low, high),
            limits => panic!("a scan has no single limit: {limits:?}"),
        };
    }
    minimizer
}

fn describe(minimum: &FunctionMinimum, calls: usize) -> Value {
    let error = minimum.state().error();
    let state = minimum.user_state();
    let parameters = state.params().params();
    // Simplex and Scan have no covariance.
    let change = if error.status() == ErrorMatrixStatus::NotAvailable {
        Value::Null
    } else {
        number(error.dcovar())
    };
    json!({
        "valid": minimum.is_valid(),
        "call_limit": minimum.reached_call_limit(),
        "above_edm": minimum.is_above_max_edm(),
        "forced": minimum.has_made_pos_def_covar(),
        "calls": calls,
        "fval": number(minimum.fval()),
        "edm": number(minimum.edm()),
        "change": change,
        "values": numbers(parameters.iter().map(MinuitParameter::value)),
        "errors": numbers(parameters.iter().map(MinuitParameter::error)),
    })
}

/// Parameter indices of a case.
pub(super) fn list(value: &Value) -> Vec<usize> {
    let indices = value.as_array().into_iter().flatten();
    indices.map(index).collect()
}

fn model(case: &Value, noise: Option<u64>) -> Model<'_> {
    let constants = case["constants"].as_array().into_iter().flatten();
    Model {
        name: case["model"].as_str().unwrap(),
        c: constants.map(|c| c.as_f64().unwrap()).collect(),
        derivatives: case["derivatives"].as_u64().unwrap_or(0),
        up: case["up"].as_f64().unwrap(),
        noise,
        calls: Cell::new(0),
    }
}

/// The objective of a case at a point.
pub(super) fn value(case: &Value, point: &[f64]) -> f64 {
    model(case, None).value(point)
}

/// Run one case and describe every result. `noise` is the seed of the noise, if there is any.
pub(super) fn run(case: &Value, noise: Option<u64>) -> Value {
    let strategy = index(&case["strategy"]);
    let model = model(case, noise);
    let minimum = match case["method"].as_str().unwrap() {
        "migrad" if model.derivatives > 0 => {
            configure!(MnMigrad::new(), case).minimize_grad(&model)
        }
        "migrad" => configure!(MnMigrad::new(), case).minimize(&model),
        "simplex" => configure!(MnSimplex::new(), case).minimize(&model),
        "scan" => scan(case).minimize(&model),
        method => panic!("unknown method {method}"),
    };
    let mut result = json!({ "fit": describe(&minimum, model.take_calls()) });
    if !minimum.is_valid() {
        return result;
    }
    let minos = list(&case["minos"]);
    if !minos.is_empty() {
        let search = MnMinos::new(&model, &minimum).with_strategy(strategy);
        let describe = |parameter| {
            let error = search.minos(parameter);
            json!({
                "valid": [error.lower_valid(), error.upper_valid()],
                "at_limit": [error.at_lower_limit(), error.at_upper_limit()],
                "calls": model.take_calls(),
                "errors": numbers([error.lower_error(), error.upper_error()]),
            })
        };
        result["minos"] = minos.into_iter().map(describe).collect();
    }
    if let [x, y, points] = list(&case["contour"])[..] {
        let search = MnContours::new(&model, &minimum).with_strategy(strategy);
        let points = search.contour(x, y, points).points;
        result["contour"] = json!({
            "calls": model.take_calls(),
            "points": points.iter().map(|&(x, y)| numbers([x, y])).collect::<Value>(),
        });
    }
    if case["hesse"].as_bool() == Some(true) {
        let hesse = MnHesse::new().with_strategy(strategy);
        let minimum = hesse.calculate(&model, &minimum);
        result["hesse"] = describe(&minimum, model.take_calls());
    }
    result
}
