// SPDX-License-Identifier: LGPL-2.1-or-later
//! Compare `MnLeastSquares` with Migrad in random fits with parameter limits.
//!
//! `cargo test --release --test least_squares_limits -- --ignored --nocapture` prints the counts.
#![expect(clippy::print_stdout, reason = "prints the table of all fits")]

use minuit2::{FunctionMinimum, MnLeastSquares, MnMigrad, SumOfSquares};

type Model = fn(&[f64], f64) -> f64;

/// Model, and the values around which the true values are drawn.
const MODELS: [(&str, Model, [f64; 3]); 4] = [
    (
        "parabola",
        |p, x| p[0] + p[1] * x + p[2] * x * x * 0.1,
        [1.0, -0.5, 2.0],
    ),
    (
        "decay",
        |p, x| p[0] * (-p[1] * x).exp() + p[2],
        [5.0, 0.7, 1.0],
    ),
    (
        "wave",
        |p, x| p[0] * (p[1] * x + p[2]).sin(),
        [3.0, 1.0, 0.5],
    ),
    (
        "peak",
        |p, x| p[0] * (-((x - p[1]) / p[2]).powi(2)).exp(),
        [4.0, 3.0, 1.2],
    ),
];
const NOISE: f64 = 0.1;
/// Fits of each model in the long run.
const ALL_FITS: usize = 3000;

/// Xorshift, so that the fits are the same in each run.
struct Random(u64);

impl Random {
    #[expect(clippy::cast_precision_loss, reason = "53 bits are exact")]
    fn between(&mut self, low: f64, high: f64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        low + (high - low) * ((self.0 >> 11) as f64 / (1_u64 << 53) as f64)
    }
}

struct Parameter {
    value: f64,
    step: f64,
    limits: Option<(f64, f64)>,
}

/// Limits around or next to the true value. Two thirds of the starts are at a limit or close to it.
fn random_parameter(random: &mut Random, truth: f64, size: f64) -> Parameter {
    let lower = truth - random.between(-0.2, 1.5) * size;
    let upper = lower + random.between(0.5, 3.0) * size;
    let width = upper - lower;
    let start = random.between(0.0, 6.0);
    let value = if start < 1.0 {
        lower
    } else if start < 2.0 {
        upper
    } else if start < 3.0 {
        lower + 1e-3 * width * random.between(0.0, 1.0)
    } else if start < 4.0 {
        upper - 1e-3 * width * random.between(0.0, 1.0)
    } else {
        random.between(lower, upper)
    };
    let is_limited = random.between(0.0, 1.0) < 0.8;
    Parameter {
        value,
        step: 0.1 * size,
        limits: is_limited.then_some((lower, upper)),
    }
}

/// A valid fit is wrong if the function is lower a little further inside of a limit.
fn is_at_wrong_limit(
    fit: &FunctionMinimum,
    parameters: &[Parameter],
    sum: impl Fn(&[f64]) -> f64,
) -> bool {
    let best = fit.params();
    parameters.iter().enumerate().any(|(i, parameter)| {
        let Some((lower, upper)) = parameter.limits else {
            return false;
        };
        let width = upper - lower;
        [(lower, width), (upper, -width)]
            .into_iter()
            .any(|(limit, inside)| {
                (best[i] - limit).abs() <= 1e-4 * width
                    && [3e-3, 1e-3, 3e-4, 1e-4].into_iter().any(|share| {
                        let mut moved = best.clone();
                        moved[i] = limit + share * inside;
                        sum(&moved) < sum(&best) - 0.01
                    })
            })
    })
}

/// The first fits of each model, as a check in each test run.
#[test]
fn fits_with_limits_are_valid_as_often_as_with_migrad() {
    compare(30);
}

#[test]
#[ignore = "12,000 fits for the numbers in the documentation; run it by hand"]
fn fits_with_limits_compared_with_migrad() {
    compare(ALL_FITS);
}

/// Fit `count` random datasets of each model, print a table and compare the valid fits.
fn compare(count: usize) {
    println!("| model | fits | valid | Migrad | wrong limit | Migrad | calls | Migrad |");
    println!("|---|---|---|---|---|---|---|---|");
    let mut total = [0; 2];
    for (name, model, center) in MODELS {
        let mut random = Random(88_172_645_463_325_252);
        let (mut valid, mut wrong, mut calls) = ([0; 2], [0; 2], [0; 2]);
        for _ in 0..count {
            let truth = center.map(|v| v * random.between(0.6, 1.4));
            let data: Vec<(f64, f64)> = (0..20)
                .map(|i| {
                    let x = f64::from(i) * 0.35;
                    let normal = (0..12).map(|_| random.between(0.0, 1.0)).sum::<f64>() - 6.0;
                    (x, model(&truth, x) + NOISE * normal)
                })
                .collect();
            let residuals = |p: &[f64]| -> Vec<f64> {
                data.iter()
                    .map(|&(x, y)| (y - model(p, x)) / NOISE)
                    .collect()
            };
            let parameters: Vec<Parameter> = truth
                .iter()
                .zip(center)
                .map(|(&truth, center)| random_parameter(&mut random, truth, center.abs()))
                .collect();
            let (mut fit, mut migrad) = (MnLeastSquares::new(), MnMigrad::new());
            for (i, p) in parameters.iter().enumerate() {
                let name = format!("p{i}");
                if let Some((lower, upper)) = p.limits {
                    fit = fit.add_limited(&*name, p.value, p.step, lower, upper);
                    migrad = migrad.add_limited(name, p.value, p.step, lower, upper);
                } else {
                    fit = fit.add(&*name, p.value, p.step);
                    migrad = migrad.add(name, p.value, p.step);
                }
            }
            let fits = [
                fit.minimize(&residuals).unwrap(),
                migrad.minimize(&SumOfSquares(&residuals)),
            ];
            let sum = |p: &[f64]| residuals(p).iter().map(|r| r * r).sum::<f64>();
            for (i, fit) in fits.iter().enumerate() {
                calls[i] += fit.nfcn();
                valid[i] += u32::from(fit.is_valid());
                let is_wrong = fit.is_valid() && is_at_wrong_limit(fit, &parameters, sum);
                wrong[i] += u32::from(is_wrong);
            }
        }
        println!(
            "| {name} | {count} | {} | {} | {} | {} | {} | {} |",
            valid[0], valid[1], wrong[0], wrong[1], calls[0], calls[1]
        );
        assert!(valid[0] >= valid[1], "{name}: {valid:?}");
        total[0] += valid[0];
        total[1] += valid[1];
    }
    println!("valid in all models: {} and {}", total[0], total[1]);
    if count == ALL_FITS {
        assert!(total[0] > total[1], "{total:?}");
    } else {
        // So few fits can end in a draw.
        assert!(total[0] >= total[1], "{total:?}");
    }
}
