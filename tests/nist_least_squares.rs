// SPDX-License-Identifier: LGPL-2.1-or-later
//! Least-squares fits on every committed NIST `StRD` dataset, from both NIST starting points.
//!
//! No rescaling, no search over starts and no limits: `MnLeastSquares` gets the model and the start.
//! NIST calls Start 1 the harder one.
#![expect(clippy::print_stdout, reason = "prints the table of all fits")]

use std::path::Path;

use minuit2::{FunctionMinimum, MnLeastSquares, MnMigrad, SumOfSquares};

type Model = fn(&[f64], f64) -> f64;

struct Dataset {
    starts: [Vec<f64>; 2],
    certified: Vec<f64>,
    deviations: Vec<f64>,
    sigma: f64,
    points: Vec<(f64, f64)>,
}

fn numbers(text: &str) -> Vec<f64> {
    text.split_whitespace()
        .filter_map(|token| token.parse().ok())
        .collect()
}

fn load(name: &str) -> Dataset {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("examples/data/nist/{name}.dat"));
    let text = std::fs::read_to_string(path).unwrap();
    let mut data = Dataset {
        starts: [Vec::new(), Vec::new()],
        certified: Vec::new(),
        deviations: Vec::new(),
        sigma: 0.0,
        points: Vec::new(),
    };
    let mut in_data = false;
    for line in text.lines().map(str::trim) {
        if let Some(value) = line.strip_prefix("Residual Standard Deviation:") {
            data.sigma = numbers(value)[0];
        }
        if in_data {
            if let [y, x] = numbers(line)[..] {
                data.points.push((x, y));
            }
        } else if let Some(tail) = line.strip_prefix("Data:") {
            in_data = tail.trim_start().starts_with('y');
        } else if let Some((_, values)) = line.split_once('=').filter(|(name, _)| {
            let number = name.trim().strip_prefix('b');
            number.is_some_and(|n| n.parse::<u32>().is_ok())
        }) {
            let values = numbers(values);
            data.starts[0].push(values[0]);
            data.starts[1].push(values[1]);
            data.certified.push(values[2]);
            data.deviations.push(values[3]);
        }
    }
    data
}

fn misra1a(p: &[f64], x: f64) -> f64 {
    p[0] * (1.0 - (-p[1] * x).exp())
}

fn lanczos3(p: &[f64], x: f64) -> f64 {
    p[0] * (-p[1] * x).exp() + p[2] * (-p[3] * x).exp() + p[4] * (-p[5] * x).exp()
}

fn mgh09(p: &[f64], x: f64) -> f64 {
    let x2 = x * x;
    let den = x2 + x * p[2] + p[3];
    p[0] * (x2 + x * p[1]) / den
}

fn misra1b(p: &[f64], x: f64) -> f64 {
    let base = 1.0 + p[1] * x / 2.0;
    p[0] * (1.0 - base.powi(-2))
}

fn chwirut2(p: &[f64], x: f64) -> f64 {
    let den = p[1] + p[2] * x;
    (-p[0] * x).exp() / den
}

fn rat42(p: &[f64], x: f64) -> f64 {
    let expo = p[1] - p[2] * x;
    p[0] / (1.0 + expo.exp())
}

fn kirby2(p: &[f64], x: f64) -> f64 {
    let x2 = x * x;
    let den = 1.0 + p[3] * x + p[4] * x2;
    (p[0] + p[1] * x + p[2] * x2) / den
}

fn thurber(p: &[f64], x: f64) -> f64 {
    let x2 = x * x;
    let x3 = x2 * x;
    let num = p[0] + p[1] * x + p[2] * x2 + p[3] * x3;
    let den = 1.0 + p[4] * x + p[5] * x2 + p[6] * x3;
    num / den
}

fn gauss1(p: &[f64], x: f64) -> f64 {
    let g1 = p[0] * (-p[1] * x).exp();
    let g2 = p[2] * (-((x - p[3]).powi(2)) / (p[4] * p[4])).exp();
    let g3 = p[5] * (-((x - p[6]).powi(2)) / (p[7] * p[7])).exp();
    g1 + g2 + g3
}

fn enso(p: &[f64], x: f64) -> f64 {
    let w = 2.0 * std::f64::consts::PI * x;
    p[0] + p[1] * (w / 12.0).cos()
        + p[2] * (w / 12.0).sin()
        + p[4] * (w / p[3]).cos()
        + p[5] * (w / p[3]).sin()
        + p[7] * (w / p[6]).cos()
        + p[8] * (w / p[6]).sin()
}

fn hahn1(p: &[f64], x: f64) -> f64 {
    let (x2, x3) = (x * x, x * x * x);
    (p[0] + p[1] * x + p[2] * x2 + p[3] * x3) / (1.0 + p[4] * x + p[5] * x2 + p[6] * x3)
}

fn rat43(p: &[f64], x: f64) -> f64 {
    p[0] / (1.0 + (p[1] - p[2] * x).exp()).powf(1.0 / p[3])
}

const SUITE: [(&str, Model); 13] = [
    ("Misra1a", misra1a),
    ("Misra1b", misra1b),
    ("Chwirut2", chwirut2),
    ("Lanczos3", lanczos3),
    ("Gauss1", gauss1),
    ("ENSO", enso),
    ("Kirby2", kirby2),
    ("Hahn1", hahn1),
    ("MGH09", mgh09),
    ("Thurber", thurber),
    ("BoxBOD", misra1a),
    ("Rat42", rat42),
    ("Rat43", rat43),
];

/// Largest distance from the certified parameters in units of their certified standard
/// deviations, or infinity for a minimum that is not valid.
fn distance(minimum: &FunctionMinimum, data: &Dataset) -> f64 {
    if !minimum.is_valid() {
        return f64::INFINITY;
    }
    let certified = data.certified.iter().zip(&data.deviations);
    let pairs = minimum.params().into_iter().zip(certified);
    pairs
        .map(|(p, (c, deviation))| ((p - c) / deviation).abs())
        .fold(0.0, f64::max)
}

/// Largest relative difference of the parameter errors from the certified standard deviations.
fn error_distance(minimum: &FunctionMinimum, certified: &[f64]) -> f64 {
    let errors = minimum.user_state().errors();
    let pairs = errors.into_iter().zip(certified);
    pairs.map(|(e, c)| (e / c - 1.0).abs()).fold(0.0, f64::max)
}

/// Default settings, residuals divided by the certified residual standard deviation.
#[test]
fn every_dataset_reaches_the_certified_values_and_errors_from_both_starts() {
    let mut migrad_missed = Vec::new();
    for (name, model) in SUITE {
        let data = load(name);
        assert_eq!(data.certified.len(), data.starts[0].len());
        let residuals = |p: &[f64]| -> Vec<f64> {
            let points = data.points.iter();
            points
                .map(|&(x, y)| (y - model(p, x)) / data.sigma)
                .collect()
        };
        for (start, number) in data.starts.iter().zip(1..) {
            let mut fit = MnLeastSquares::new();
            let mut migrad = MnMigrad::new();
            for (k, &value) in start.iter().enumerate() {
                let step = (0.1 * value.abs()).max(1e-4);
                fit = fit.add(format!("b{}", k + 1), value, step);
                migrad = migrad.add(format!("b{}", k + 1), value, step);
            }
            let minimum = fit.minimize(&residuals).unwrap();
            let error = distance(&minimum, &data);
            let sigma_error = error_distance(&minimum, &data.deviations);
            let plain = migrad.minimize(&SumOfSquares(&residuals));
            let plain_error = distance(&plain, &data);
            if plain_error >= 0.1 {
                migrad_missed.push((name, number));
            }
            println!(
                "{name:9} start {number}: values {error:7.1e}, errors {sigma_error:7.1e}, {:3} calls; \
                 Migrad: values {plain_error:7.1e}, errors {:7.1e}, {:4} calls",
                minimum.nfcn(),
                error_distance(&plain, &data.deviations),
                plain.nfcn()
            );
            // Values off by 1e-4 of their error, and errors off by 1e-5, change nothing in a fit.
            // The stopping rule alone allows sqrt(0.002 * 0.1) = 0.014 of an error, so the first
            // bound shows that the last steps converge faster than the rule needs. A second
            // derivative in place of the linearized model misses the second bound.
            assert!(error < 1e-4, "{name} start {number}: values {error:e}");
            assert!(
                sigma_error < 1e-5,
                "{name} start {number}: errors {sigma_error:e}"
            );
        }
    }
    // The numbers in the README and the changelog.
    let missed = [
        ("Lanczos3", 1),
        ("Lanczos3", 2),
        ("MGH09", 1),
        ("Thurber", 1),
    ];
    assert_eq!(migrad_missed, missed);
}
