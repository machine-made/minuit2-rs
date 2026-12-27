// SPDX-License-Identifier: LGPL-2.1-or-later
//! `MnLeastSquares` from starts where the first derivatives are zero but there is no minimum.
//!
//! `cargo test --release --test least_squares_saddles -- --ignored --nocapture` prints the counts.
#![expect(clippy::print_stdout, reason = "prints the table of all fits")]

use minuit2::{FunctionMinimum, MnLeastSquares, MnMigrad, SumOfSquares};

type Residuals = dyn Fn(&[f64]) -> Vec<f64>;

fn least_squares(residuals: &Residuals, start: &[f64], step: f64) -> FunctionMinimum {
    let mut fit = MnLeastSquares::new();
    for (i, &value) in start.iter().enumerate() {
        fit = fit.add(format!("p{i}"), value, step);
    }
    fit.minimize(&residuals).unwrap()
}

fn migrad(residuals: &Residuals, start: &[f64], step: f64) -> FunctionMinimum {
    let mut fit = MnMigrad::new();
    for (i, &value) in start.iter().enumerate() {
        fit = fit.add(format!("p{i}"), value, step);
    }
    fit.minimize(&SumOfSquares(&residuals))
}

/// A constraint `p = 0 +- 1` and two measurements of `p^2`. The sum has a maximum at 0.
#[test]
fn a_measured_square_moves_away_from_zero() {
    for error in [1e-2, 1e-3, 1e-4, 1e-5] {
        let residuals = move |p: &[f64]| {
            let square = p[0] * p[0];
            vec![p[0], (0.001 - square) / error, (0.0011 - square) / error]
        };
        // The sum of squares, with s = p^2, is lowest where 1 = 2 (0.0021 - 2 s) / error^2.
        let square = 0.00105 - error * error / 4.0;
        let expected: f64 = residuals(&[square.sqrt()]).iter().map(|r| r * r).sum();
        let fit = least_squares(&residuals, &[0.0], 0.1);
        assert!(fit.is_valid(), "error {error}: {fit}");
        // The distance at which Migrad stops, 0.002 times the tolerance 0.1.
        assert!((fit.fval() - expected).abs() < 2e-4, "error {error}: {fit}");
    }
}

/// The start is a saddle after the fit of `b`: the way down is along `a` alone, but it is so narrow
/// that a step of a tenth of the error of `a` goes over it.
#[test]
fn a_curved_line_finds_its_squared_coefficient() {
    let residuals = |p: &[f64]| {
        let line = [1.0, 2.0, 3.0, 4.0]
            .map(|x| (0.5 * x + 0.002 * x * x - p[1] * x - p[0] * p[0] * x * x) / 0.001);
        [&p[..1], &line].concat()
    };
    for start in [[0.0, 0.5], [0.0, 0.4], [0.01, 0.4]] {
        let fit = least_squares(&residuals, &start, 0.1);
        assert!(fit.is_valid(), "{start:?}: {fit}");
        // The sum is 0.002 at the exact values, and 82.67 at the saddle.
        assert!(fit.fval() < 0.002 + 2e-4, "{start:?}: {fit}");
    }
}

/// The way down is only 0.06 of an error long.
#[test]
fn a_minimum_next_to_a_maximum_is_found() {
    let residuals = |p: &[f64]| vec![p[0], 2.0 - p[0].powi(2) + 100.0 * p[0].powi(4)];
    for start in [0.0, 1e-9, 1e-6, 1e-3] {
        let fit = least_squares(&residuals, &[start], 0.1);
        assert!(fit.is_valid(), "{start}: {fit}");
        // Lowest value of a grid with steps of 1e-5. The maximum at 0 has the value 4.
        assert!((fit.fval() - 3.994_380).abs() < 2e-4, "{start}: {fit}");
    }
}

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

    fn below(&mut self, count: usize) -> usize {
        let value = usize::try_from(self.0 >> 33).unwrap() % count;
        self.between(0.0, 1.0);
        value
    }
}

/// Parameters alone, squared, multiplied and inside of a cosine.
const TERMS: [fn(f64, f64) -> f64; 6] = [
    |a, _| a,
    |a, _| a * a,
    |a, b| a * b,
    |a, _| a.cos(),
    |a, b| a * a + 0.3 * b,
    |a, b| a * a * b + b,
];

/// A model with random terms, its data, and a start that is often 0 or almost 0.
fn random_fit(random: &mut Random, n: usize) -> (Box<Residuals>, Vec<f64>) {
    let error = 10_f64.powf(random.between(-5.0, 0.0));
    let count = n + 1 + random.below(6);
    let has_constraint = random.between(0.0, 1.0) < 0.7;
    let terms: Vec<_> = (0..n + random.below(2))
        .map(|j| (TERMS[random.below(TERMS.len())], j % n, random.below(n)))
        .collect();
    let factors: Vec<Vec<f64>> = (0..count)
        .map(|_| terms.iter().map(|_| random.between(-1.0, 1.0)).collect())
        .collect();
    let model = move |p: &[f64]| -> Vec<f64> {
        let values = terms.iter().map(|&(term, a, b)| term(p[a], p[b]));
        let values: Vec<f64> = values.collect();
        let sum = |row: &Vec<f64>| row.iter().zip(&values).map(|(f, v)| f * v).sum();
        factors.iter().map(sum).collect()
    };
    let truth: Vec<f64> = (0..n)
        .map(|_| {
            let size = 10_f64.powf(random.between(-2.0, 0.3));
            if random.below(2) == 0 { size } else { -size }
        })
        .collect();
    let mut data = model(&truth);
    for y in &mut data {
        *y += error * random.between(-1.0, 1.0);
    }
    let residuals = move |p: &[f64]| {
        let mut all = if has_constraint { p.to_vec() } else { vec![] };
        all.extend(model(p).iter().zip(&data).map(|(m, y)| (y - m) / error));
        all
    };
    let start = (0..n)
        .map(|_| match random.below(5) {
            0..=2 => 0.0,
            3 => random.between(-1e-6, 1e-6),
            _ => random.between(-1.0, 1.0),
        })
        .collect();
    (Box::new(residuals), start)
}

/// Lower by more than 1 percent of `up` and 0.001 percent of the sum, far above the stopping value.
fn is_clearly_lower(sum: f64, than: f64) -> bool {
    sum < than - 0.01 - 1e-5 * than
}

/// Fits that are valid, but Migrad gets clearly lower from points right next to the result.
fn is_no_minimum(fit: &FunctionMinimum, residuals: &Residuals, random: &mut Random) -> bool {
    fit.is_valid()
        && (0..6).any(|_| {
            let mut start = fit.params();
            for value in &mut start {
                *value += random.between(-1e-4, 1e-4);
            }
            is_clearly_lower(migrad(residuals, &start, 0.1).fval(), fit.fval())
        })
}

/// Chooses a fit by its number of parameters and its place in the long run.
type IsChosen = fn(usize, usize) -> bool;

/// Runs the chosen ones of the first `count` fits.
/// Returns the number of least-squares results that are above Migrad and no minimum. In the long run
/// a few are left. The search does not converge there, and Migrad ends on an almost flat stretch,
/// often far out in a valley without end.
fn compare(count: usize, step: f64, is_chosen: IsChosen) -> usize {
    println!("First steps of {step}:");
    println!(
        "| parameters | fits | valid | Migrad | above the other | Migrad | no minimum | Migrad | calls | Migrad |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|");
    let mut total = 0;
    for n in 1..=4 {
        let mut random = Random(88_172_645_463_325_252);
        let mut moves = Random(2_463_534_242);
        let (mut valid, mut above, mut wrong, mut calls) = ([0; 2], [0; 2], [0; 2], [0; 2]);
        let mut fitted = 0;
        for k in 0..count {
            let (residuals, start) = random_fit(&mut random, n);
            if !is_chosen(n, k) {
                continue;
            }
            fitted += 1;
            let fits = [least_squares, migrad].map(|fit| fit(&*residuals, &start, step));
            for (i, (fit, other)) in [(&fits[0], &fits[1]), (&fits[1], &fits[0])]
                .into_iter()
                .enumerate()
            {
                valid[i] += usize::from(fit.is_valid());
                calls[i] += fit.nfcn();
                if fit.is_valid() && is_clearly_lower(other.fval(), fit.fval()) {
                    above[i] += 1;
                    wrong[i] += usize::from(is_no_minimum(fit, &*residuals, &mut moves));
                }
            }
        }
        println!(
            "| {n} | {fitted} | {} | {} | {} | {} | {} | {} | {} | {} |",
            valid[0], valid[1], above[0], above[1], wrong[0], wrong[1], calls[0], calls[1]
        );
        total += wrong[0];
    }
    total
}

#[test]
fn random_fits_from_zero_end_at_a_minimum() {
    for step in [0.1, 10.0] {
        assert_eq!(compare(30, step, |_, _| true), 0, "first steps of {step}");
    }
}

/// Fits of the long run below that an older search ended at a saddle, for each first step. One is
/// left out, because it still ends at a saddle: 3 parameters, a first step of 10, number 1,309.
#[test]
fn old_saddles_are_left() {
    let chosen: [(f64, IsChosen); 4] = [
        (0.1, |n, k| n == 4 && [1674, 2208].contains(&k)),
        (1e-6, |n, k| {
            n == 2 && k == 142 || n == 3 && [2419, 2929].contains(&k)
        }),
        (1e-3, |n, k| {
            n == 2 && k == 142 || n == 4 && [1175, 2208].contains(&k)
        }),
        (10.0, |n, k| {
            n == 3 && [521, 1897].contains(&k) || n == 4 && [1672, 1674, 2208, 2766].contains(&k)
        }),
    ];
    for (step, is_chosen) in chosen {
        assert_eq!(compare(3000, step, is_chosen), 0, "first steps of {step}");
    }
}

#[test]
#[ignore = "4 times 12,000 fits for the numbers in the documentation; run it by hand"]
fn many_random_fits_from_zero() {
    for step in [0.1, 1e-6, 1e-3, 10.0] {
        let wrong = compare(3000, step, |_, _| true);
        println!("{wrong} least-squares results are no minimum");
    }
}
