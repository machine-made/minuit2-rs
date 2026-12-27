// SPDX-License-Identifier: LGPL-2.1-or-later
//! Compare `MnLeastSquares` with Migrad in fits that often start at a maximum or a saddle.
//!
//! `run.py` builds this program against a revision. The package does not build it.
//!
//! 1. 144 fits with models made by hand, for example a parameter that is only used as its square.
//! 2. 27,000 fits with random models.
//! 3. 27,000 fits with three common models: a Lorentz peak on a line, a Hill curve with limits, and
//!    a rotated peak in two dimensions.
//! 4. `MnHesse` for each result that `MnLeastSquares` rejects in 27,000 random models. It must not
//!    make any of them valid. This is the only part that can fail.
//!
//! A valid result is wrong if a new Migrad run gets clearly lower from a random point next to it.

use std::process::ExitCode;

use minuit2::{FunctionMinimum, MnHesse, MnLeastSquares, MnMigrad, MnUserParameters, SumOfSquares};

type Residuals<'a> = &'a dyn Fn(&[f64]) -> Vec<f64>;

#[derive(Clone, Copy)]
enum Start {
    Free(f64),
    /// Value, lower and upper limit.
    Limited(f64, f64, f64),
    /// Value and lower limit.
    Above(f64, f64),
    Constant(f64),
}

use Start::{Above, Constant, Free, Limited};

fn parameters(starts: &[Start], step: f64) -> MnUserParameters {
    let mut parameters = MnUserParameters::new();
    for (i, start) in starts.iter().enumerate() {
        let name = format!("p{i}");
        match *start {
            Free(value) => parameters.add(name, value, step),
            Limited(value, lower, upper) => parameters.add_limited(name, value, step, lower, upper),
            Above(value, lower) => parameters.add_lower_limited(name, value, step, lower),
            Constant(value) => parameters.add_const(name, value),
        };
    }
    parameters
}

fn migrad(residuals: Residuals, starts: &[Start], step: f64) -> FunctionMinimum {
    let mut fit = MnMigrad::new();
    for (i, start) in starts.iter().enumerate() {
        let name = format!("p{i}");
        fit = match *start {
            Free(value) => fit.add(name, value, step),
            Limited(value, lower, upper) => fit.add_limited(name, value, step, lower, upper),
            Above(value, lower) => fit.add_lower_limited(name, value, step, lower),
            Constant(value) => fit.add_const(name, value),
        };
    }
    fit.minimize(&SumOfSquares(&residuals))
}

/// The results of `MnLeastSquares` and of Migrad.
fn both(residuals: Residuals, starts: &[Start], step: f64) -> [FunctionMinimum; 2] {
    let fit = MnLeastSquares::with_parameters(parameters(starts, step));
    let minimum = fit
        .minimize(&residuals)
        .expect("the start has a finite value");
    [minimum, migrad(residuals, starts, step)]
}

/// The same parameters with other values, inside of the limits.
fn moved(starts: &[Start], values: &[f64]) -> Vec<Start> {
    let pairs = starts.iter().zip(values);
    pairs
        .map(|(start, &value)| match *start {
            Free(_) => Free(value),
            Limited(_, lower, upper) => Limited(value.clamp(lower, upper), lower, upper),
            Above(_, lower) => Above(value.max(lower), lower),
            Constant(value) => Constant(value),
        })
        .collect()
}

/// `SplitMix64`, so that the fits are the same in each run.
struct Random(u64);

impl Random {
    /// From 0 to 1.
    fn share(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn below(&mut self, count: usize) -> usize {
        ((self.share() * count as f64) as usize).min(count - 1)
    }

    /// From -1 to 1.
    fn signed(&mut self) -> f64 {
        2.0 * self.share() - 1.0
    }
}

/// Counts of `MnLeastSquares` and of Migrad.
#[derive(Clone, Copy, Default)]
struct Counts {
    fits: usize,
    valid: [usize; 2],
    wrong: [usize; 2],
    calls: [usize; 2],
}

impl Counts {
    fn add(&mut self, other: Self) {
        self.fits += other.fits;
        for i in 0..2 {
            self.valid[i] += other.valid[i];
            self.wrong[i] += other.wrong[i];
            self.calls[i] += other.calls[i];
        }
    }

    fn print(&self, name: &str) {
        let Self {
            fits,
            valid,
            wrong,
            calls,
        } = self;
        println!(
            "| {name} | {fits} | {}, {} | {}, {} | {}, {} |",
            valid[0], valid[1], wrong[0], wrong[1], calls[0], calls[1]
        );
    }
}

fn print_head(title: &str) {
    println!("\n{title}. The second number is Migrad.\n");
    println!("| fits with | fits | valid | valid and wrong | calls |");
    println!("|---|---|---|---|---|");
}

/// Models made by hand. Returns the number of valid results that are above Migrad.
fn made_by_hand() -> usize {
    const X: [f64; 4] = [1.0, 2.0, 3.0, 4.0];
    let mut above = 0;
    for error in [0.1, 1e-2, 1e-4] {
        let e = error;
        let line = |p: &[f64]| {
            let points = X.map(|x| {
                (0.3 + 0.5 * x + 0.02 * x * x - p[1] - p[2] * x - p[0] * p[0] * x * x) / e
            });
            [&p[..1], &points].concat()
        };
        let product = |p: &[f64]| vec![p[0], p[1] / 100.0, (0.5 - p[0] * p[1]) / e];
        let cosine = |p: &[f64]| X.map(|x| ((0.7 * x).cos() - (p[0] * x).cos()) / e).to_vec();
        let constant = |p: &[f64]| {
            let square = p[1] * p[1] * p[0];
            vec![
                p[1],
                (0.01 - square) / e,
                (0.012 - square) / e,
                (p[2] - 1.0) / e,
            ]
        };
        let constant_second = |p: &[f64]| constant(&[p[1], p[0], p[2]]);
        let width = |p: &[f64]| {
            let square = |x: f64| -(x - 2.5).powi(2);
            let peak = |x| 2.0 * (square(x) / 2.0).exp();
            X.map(|x| (peak(x) - p[0] * (square(x) * p[1] * p[1] / 2.0).exp()) / e)
                .to_vec()
        };
        let products = |p: &[f64]| vec![p[0], p[1], p[2], (0.1 - p[0] * p[1] - p[1] * p[2]) / e];
        let pairs = |p: &[f64]| {
            let ends = [(0.1 - p[0] * p[1]) / e, (0.2 - p[2] * p[3]) / e];
            [&p[..4], &ends].concat()
        };
        let root = |p: &[f64]| vec![p[0], (0.2 - (1.0 - p[0] * p[0]).sqrt()) / e];
        let fourth = |p: &[f64]| vec![p[0], (0.2 - p[0].powi(4)) / e];
        let cases: [(&str, Residuals, &[Start]); 16] = [
            ("line with a square", &line, &[Free(0.0); 3]),
            ("product", &product, &[Free(0.0); 2]),
            (
                "product, limits",
                &product,
                &[Limited(0.0, -1.0, 1.0), Limited(0.0, -3.0, 3.0)],
            ),
            (
                "product, uneven limits",
                &product,
                &[Limited(0.0, -0.2, 1.0), Limited(0.0, -30.0, 3.0)],
            ),
            ("cosine", &cosine, &[Free(0.0)]),
            ("cosine, limits", &cosine, &[Limited(0.0, -1.0, 1.0)]),
            ("cosine, at a limit", &cosine, &[Limited(0.0, 0.0, 1.0)]),
            ("cosine, lower limit", &cosine, &[Above(0.0, -0.5)]),
            ("cosine, at the lower limit", &cosine, &[Above(0.0, 0.0)]),
            (
                "constant first",
                &constant,
                &[Constant(1.0), Free(0.0), Free(0.0)],
            ),
            (
                "constant second",
                &constant_second,
                &[Free(0.0), Constant(1.0), Free(0.0)],
            ),
            ("width of a peak", &width, &[Free(1.0), Free(0.0)]),
            ("two products", &products, &[Free(0.0); 3]),
            ("two pairs", &pairs, &[Free(0.0); 4]),
            ("square root", &root, &[Free(0.0)]),
            ("fourth power", &fourth, &[Free(0.0)]),
        ];
        for (name, residuals, starts) in cases {
            for step in [1e-3, 0.1, 5.0] {
                let [fit, other] = both(residuals, starts, step);
                if fit.is_valid() && fit.fval() > other.fval() + 0.01 + 1e-5 * other.fval() {
                    above += 1;
                    println!(
                        "{name}, error {error}, first step {step}: {}, Migrad {}",
                        fit.fval(),
                        other.fval()
                    );
                }
            }
        }
    }
    above
}

/// Random sums of six kinds of terms, with 1 to 4 parameters. Most start at 0.
fn random_model(
    random: &mut Random,
    limits: bool,
) -> (Box<dyn Fn(&[f64]) -> Vec<f64>>, Vec<Start>) {
    let n = 1 + random.below(4);
    let error = 10_f64.powf(-4.0 * random.share());
    let terms: Vec<(usize, usize, usize, f64)> = (0..=n)
        .map(|j| {
            (
                random.below(6),
                j % n,
                random.below(n),
                0.5 + random.share(),
            )
        })
        .collect();
    let factors: Vec<Vec<f64>> = (0..n + 2 + random.below(4))
        .map(|_| terms.iter().map(|_| random.signed()).collect())
        .collect();
    let model = move |p: &[f64]| -> Vec<f64> {
        let values = terms.iter().map(|&(kind, a, b, scale)| {
            let (a, b) = (p[a], p[b]);
            match kind {
                0 => scale * a,
                1 => scale * a * a,
                2 => scale * a * b,
                3 => (-scale * a * a).exp(),
                4 => (scale * a).cosh(),
                _ => (scale * a).sin() * (b + 0.2 * a),
            }
        });
        let values: Vec<f64> = values.collect();
        let sum = |row: &Vec<f64>| row.iter().zip(&values).map(|(f, v)| f * v).sum();
        factors.iter().map(sum).collect()
    };
    let truth: Vec<f64> = (0..n).map(|_| 1.5 * random.signed()).collect();
    let mut data = model(&truth);
    for y in &mut data {
        *y += error * random.signed();
    }
    let has_constraint = random.share() < 0.8;
    let residuals = move |p: &[f64]| {
        let constraint = p.iter().filter(|_| has_constraint).map(|v| v / 2.0);
        let points = model(p)
            .into_iter()
            .zip(&data)
            .map(|(m, y)| (y - m) / error);
        constraint.chain(points).collect()
    };
    let starts = (0..n)
        .map(|_| {
            let is_zero = random.share() < 0.7;
            let value = if is_zero { 0.0 } else { 0.9 * random.signed() };
            let (lower, upper) = (-1.0 - random.share(), 1.0 + random.share());
            if limits {
                Limited(value, lower, upper)
            } else {
                Free(value)
            }
        })
        .collect();
    (Box::new(residuals), starts)
}

const FITS: usize = 1500;

/// Calls `each` with the random fits: 1,500 for each seed, with and without limits, and each step.
fn for_random_models(mut each: impl FnMut(f64, &mut Random, Residuals, &[Start])) {
    for step in [1e-3, 0.1, 10.0] {
        for seed in [41, 42, 43] {
            for limits in [false, true] {
                let mut random = Random(seed * 1000 + u64::from(limits));
                for _ in 0..FITS {
                    let (residuals, starts) = random_model(&mut random, limits);
                    each(step, &mut random, &*residuals, &starts);
                }
            }
        }
    }
}

fn random_models() {
    print_head("Random models");
    let mut rows: Vec<(f64, Counts)> = Vec::new();
    for_random_models(|step, random, residuals, starts| {
        let mut counts = Counts {
            fits: 1,
            ..Counts::default()
        };
        for (i, fit) in both(residuals, starts, step).iter().enumerate() {
            let is_wrong = fit.is_valid()
                && (0..4).any(|_| {
                    let near = fit
                        .params()
                        .iter()
                        .map(|v| v + 1e-3 * random.signed())
                        .collect::<Vec<_>>();
                    let other = migrad(residuals, &moved(starts, &near), 0.01);
                    other.fval() < fit.fval() - 0.02 - 1e-4 * fit.fval()
                });
            counts.valid[i] = usize::from(fit.is_valid());
            counts.wrong[i] = usize::from(is_wrong);
            counts.calls[i] = fit.nfcn();
        }
        match rows.last_mut() {
            Some((last, row)) if last.to_bits() == step.to_bits() => row.add(counts),
            _ => rows.push((step, counts)),
        }
    });
    print_rows(&rows);
}

fn print_rows(rows: &[(f64, Counts)]) {
    let mut all = Counts::default();
    for (step, counts) in rows {
        counts.print(&format!("first steps of {step}"));
        all.add(*counts);
    }
    all.print("all");
}

struct Common {
    name: &'static str,
    truth: fn(&mut Random) -> Vec<f64>,
    model: fn(&[f64], f64, f64) -> f64,
    /// 7 times 7 points in a plane, not 24 points on a line.
    is_flat: bool,
    limits: &'static [(f64, f64)],
}

const COMMON: [Common; 3] = [
    Common {
        name: "Lorentz peak on a line",
        truth: |r| {
            let (height, position, width) = (r.share(), r.share(), r.share());
            let peak = [1.0 + 3.0 * height, 1.5 + 3.0 * position, 0.3 + width];
            [&peak[..], &[r.signed(), 0.3 * r.signed()]].concat()
        },
        model: |p, x, _| {
            let square = p[2] * p[2];
            p[0] * p[2] * p[2] / ((x - p[1]).powi(2) + square) + p[3] + p[4] * x
        },
        is_flat: false,
        limits: &[],
    },
    Common {
        name: "Hill curve with limits",
        truth: |r| {
            let mut values: Vec<f64> = (0..3).map(|_| 1.0 + 3.0 * r.share()).collect();
            values.push(r.signed());
            values
        },
        model: |p, x, _| {
            let t = (x / p[1].abs().max(1e-12)).powf(p[2]);
            p[0] * (1.0 - 1.0 / (1.0 + t)) + p[3]
        },
        is_flat: false,
        limits: &[(0.0, 20.0), (0.05, 20.0), (0.0, 12.0), (-5.0, 5.0)],
    },
    Common {
        name: "rotated peak in 2D",
        truth: |r| {
            vec![
                1.0 + 3.0 * r.share(),
                r.signed(),
                r.signed(),
                0.4 + 0.8 * r.share(),
                0.4 + 0.8 * r.share(),
                0.3 * r.signed(),
            ]
        },
        model: |p, x, y| {
            let (a, b) = (x - p[1], y - p[2]);
            p[0] * (-0.5 * ((p[3] * a).powi(2) + (p[4] * b).powi(2)) - p[5] * a * b).exp()
        },
        is_flat: true,
        limits: &[],
    },
];

/// Starts near the truth, or half of the values at 0.
fn common_models() {
    print_head("Common models");
    let mut all = Counts::default();
    for common in &COMMON {
        let mut counts = Counts::default();
        for step in [1e-2, 0.1, 1.0] {
            for zeros in [0.0, 0.5] {
                counts.add(common_model(common, step, zeros));
            }
        }
        counts.print(common.name);
        all.add(counts);
    }
    all.print("all");
}

fn common_model(common: &Common, step: f64, zeros: f64) -> Counts {
    let count = (common.truth)(&mut Random(0)).len();
    let mut random = Random(count as u64 * 7919 + (step * 1000.0) as u64);
    let points: Vec<(f64, f64)> = if common.is_flat {
        (0..49)
            .map(|i| (f64::from(i % 7) - 3.0, f64::from(i / 7) - 3.0))
            .collect()
    } else {
        (1..=24).map(|i| (0.25 * f64::from(i), 0.0)).collect()
    };
    let mut counts = Counts {
        fits: FITS,
        ..Counts::default()
    };
    for _ in 0..FITS {
        let truth = (common.truth)(&mut random);
        let error = 10_f64.powf(-1.0 - 2.0 * random.share());
        let data: Vec<f64> = points
            .iter()
            .map(|&(x, y)| {
                let noise = random.signed() + random.signed() + random.signed();
                (common.model)(&truth, x, y) + error * noise
            })
            .collect();
        let residuals = |p: &[f64]| -> Vec<f64> {
            let pairs = points.iter().zip(&data);
            pairs
                .map(|(&(x, y), v)| ((common.model)(p, x, y) - v) / error)
                .collect()
        };
        let starts: Vec<Start> = truth
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let is_zero = random.share() < zeros;
                let value = if is_zero {
                    0.0
                } else {
                    t * (1.0 + 0.8 * random.signed()) + 0.3 * random.signed()
                };
                match common.limits.get(i) {
                    Some(&(lower, upper)) => Limited(value.clamp(lower, upper), lower, upper),
                    None => Free(value),
                }
            })
            .collect();
        for (i, fit) in both(&residuals, &starts, step).iter().enumerate() {
            let is_wrong = fit.is_valid()
                && (0..6).any(|j| {
                    let size = if j < 3 { 1e-3 } else { 1e-2 };
                    let near: Vec<f64> = fit
                        .params()
                        .iter()
                        .map(|v| v + size * (0.1 + v.abs()) * random.signed())
                        .collect();
                    let other = migrad(&residuals, &moved(&starts, &near), 0.01);
                    other.fval() < fit.fval() - 0.05 - 1e-4 * fit.fval()
                });
            counts.valid[i] += usize::from(fit.is_valid());
            counts.wrong[i] += usize::from(is_wrong);
            counts.calls[i] += fit.nfcn();
        }
    }
    counts
}

/// Returns how many rejected results become valid.
fn hesse_after_a_rejected_fit() -> usize {
    let (mut rejected, mut at_call_limit, mut valid) = (0, 0, 0);
    for_random_models(|step, _, residuals, starts| {
        let fit = MnLeastSquares::with_parameters(parameters(starts, step));
        let fit = fit
            .minimize(&residuals)
            .expect("the start has a finite value");
        if fit.is_valid() {
            return;
        }
        rejected += 1;
        at_call_limit += usize::from(fit.reached_call_limit());
        for hesse in [MnHesse::new(), MnHesse::new().with_max_calls(1_000_000)] {
            let result = hesse.calculate(&SumOfSquares(&residuals), &fit);
            valid += usize::from(result.is_valid());
        }
    });
    println!(
        "\nMnHesse after {rejected} rejected results, {at_call_limit} of them at the call limit:"
    );
    println!("{valid} are valid, with the default call limit or with 1,000,000 calls");
    valid
}

fn main() -> ExitCode {
    let above = made_by_hand();
    println!("Models made by hand: {above} of 144 fits are valid and above Migrad");
    random_models();
    common_models();
    if hesse_after_a_rejected_fit() == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
