// SPDX-License-Identifier: LGPL-2.1-or-later
//! `MnLeastSquares` and `MnMigrad` with models that people fit, from starts at 0 and near the truth.
//!
//! `cargo test --release --test least_squares_models -- --ignored --nocapture` prints the counts.
#![expect(clippy::print_stdout, reason = "prints the table of all fits")]

use minuit2::{FunctionMinimum, MnLeastSquares, MnMigrad, SumOfSquares};

type Model = fn(&[f64], f64) -> f64;

const PEAK: &str = "rotated peak in 2D";

/// Name, function of `x`, and typical values. `x` goes from 0 to 3. For the peak in two dimensions,
/// it is the number of a point on a grid of 7 times 7.
const MODELS: [(&str, Model, &[f64]); 11] = [
    (
        "growth",
        |p, x| p[0] * (p[1] * x).exp_m1() + p[2],
        &[2.0, 0.5, 1.0],
    ),
    (
        "decay",
        |p, x| p[0] * (-p[1] * x).exp() + p[2],
        &[3.0, 1.2, 0.5],
    ),
    (
        "saturation",
        |p, x| p[0] * (1.0 - (-p[1] * x).exp()),
        &[4.0, 0.8],
    ),
    (
        "product",
        |p, x| p[0] * p[1] * x + p[2] * p[1],
        &[2.0, 1.5, 1.0],
    ),
    (
        "Gaussian",
        |p, x| p[0] * (-0.5 * ((x - p[1]) / p[2]).powi(2)).exp() + p[3],
        &[5.0, 1.4, 0.5, 1.0],
    ),
    (
        "sigmoid",
        |p, x| p[0] / (1.0 + (-p[1] * (x - p[2])).exp()),
        &[3.0, 2.5, 1.5],
    ),
    (
        "power law",
        |p, x| p[0] * (x + 0.2).powf(p[1]) + p[2],
        &[2.0, 1.6, 0.7],
    ),
    (
        "damped wave",
        |p, x| p[0] * (-p[1] * x).exp() * (p[2] * x + p[3]).sin(),
        &[3.0, 0.5, 4.0, 0.6],
    ),
    (
        "wave",
        |p, x| p[0] * (p[1] * x).sin() + p[2],
        &[2.0, 2.5, 1.0],
    ),
    (
        "two decays",
        |p, x| p[0] * (-p[1] * x).exp() + p[2] * (-p[3] * x).exp(),
        &[3.0, 3.0, 2.0, 0.4],
    ),
    (
        PEAK,
        |p, x| {
            let (a, b) = (x % 7.0 - 3.0 - p[1], (x / 7.0).floor() - 3.0 - p[2]);
            let widths = (p[3] * a).powi(2) + (p[4] * b).powi(2);
            p[0] * (-0.5 * widths - p[5] * a * b).exp()
        },
        &[2.5, 0.5, -0.5, 0.8, 0.8, 0.15],
    ),
];

/// Xorshift, so that the fits are the same in each run.
struct Random(u64);

impl Random {
    #[expect(clippy::cast_precision_loss, reason = "a random fraction")]
    fn between(&mut self, low: f64, high: f64) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        low + (high - low) * (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }
}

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

/// Lower by more than 1 percent of `up` and 0.001 percent of the sum, far above the stopping value.
fn is_clearly_lower(sum: f64, than: f64) -> bool {
    sum < than - 0.01 - 1e-5 * than
}

/// Migrad gets clearly lower from points next to the result.
///
/// The points are at most 0.1 away. The minima of a wave are about 2 apart in the frequency, for
/// `x` up to 3, so 1 percent of a frequency of hundreds is already next to another minimum. The
/// first count had no such limit, and all five least-squares results that it named were real local
/// minima: 200,000 random points in each of five boxes around them, up to 0.1 away, are
/// not lower by more than 2e-6, a hundredth of the distance at which Migrad stops.
fn is_no_minimum(fit: &FunctionMinimum, residuals: &Residuals, random: &mut Random) -> bool {
    (0..6).any(|i| {
        let relative = if i < 3 { 0.0 } else { 0.01 };
        let mut start = fit.params();
        for value in &mut start {
            *value += random.between(-1.0, 1.0) * (1e-4 + (relative * value.abs()).min(0.1));
        }
        is_clearly_lower(migrad(residuals, &start, 0.1).fval(), fit.fval())
    })
}

/// Starts: all 0, some 0, or all near the truth. Only the chosen ones of the first `count` run.
/// `is_chosen` gets the model, the number of the fit, and its start.
/// Returns how many valid results of both fits are no minimum or ran away.
fn compare(count: usize, step: f64, is_chosen: impl Fn(&str, usize, &[f64]) -> bool) -> [usize; 2] {
    println!("First steps of {step}. The second number is Migrad.");
    println!(
        "| model | fits | valid | best | valid at another minimum | valid, no minimum | valid, ran away | valid, above a valid result of the other | calls |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    let mut total = [0; 2];
    for (name, model, typical) in MODELS {
        let mut random = Random(88_172_645_463_325_252);
        let mut moves = Random(2_463_534_242);
        let mut table = [[0_usize; 2]; 7];
        let mut fitted = 0;
        for k in 0..count {
            let truth: Vec<f64> = typical
                .iter()
                .map(|t| t * random.between(0.6, 1.5))
                .collect();
            let error = 10_f64.powf(random.between(-3.0, -0.5));
            let (points, spacing) = if name == PEAK { (49, 1.0) } else { (16, 0.2) };
            let data: Vec<(f64, f64)> = (0..points)
                .map(|i| spacing * f64::from(i))
                .map(|x| (x, model(&truth, x) + error * random.between(-1.5, 1.5)))
                .collect();
            let residuals = move |p: &[f64]| -> Vec<f64> {
                data.iter()
                    .map(|&(x, y)| (y - model(p, x)) / error)
                    .collect()
            };
            let start: Vec<f64> = truth
                .iter()
                .map(|t| match k % 3 {
                    0 => 0.0,
                    1 if random.between(0.0, 1.0) < 0.5 => 0.0,
                    _ => t * random.between(0.3, 2.0),
                })
                .collect();
            // A width of 0 has no value.
            let is_finite = residuals(&start).iter().all(|r| r.is_finite());
            let start = if is_finite {
                start
            } else {
                truth.iter().map(|t| 0.7 * t).collect()
            };
            if !is_chosen(name, k, &start) {
                continue;
            }
            fitted += 1;
            let best = migrad(&residuals, &truth, 0.1).fval();
            let fits = [least_squares, migrad].map(|fit| fit(&residuals, &start, step));
            let best = fits
                .iter()
                .filter(|f| f.is_valid())
                .fold(best, |b, f| b.min(f.fval()));
            for (i, fit) in fits.iter().enumerate() {
                table[6][i] += fit.nfcn();
                if !fit.is_valid() {
                    continue;
                }
                table[0][i] += 1;
                let other = &fits[1 - i];
                if other.is_valid() && is_clearly_lower(other.fval(), fit.fval()) {
                    table[5][i] += 1;
                }
                if !is_clearly_lower(best, fit.fval()) {
                    table[1][i] += 1;
                } else if fit.params().iter().any(|p| p.abs() > 1e6) {
                    table[4][i] += 1;
                } else if is_no_minimum(fit, &residuals, &mut moves) {
                    table[3][i] += 1;
                } else {
                    table[2][i] += 1;
                }
            }
        }
        let cells: Vec<String> = table.iter().map(|[a, b]| format!("{a}, {b}")).collect();
        println!("| {name} | {fitted} | {} |", cells.join(" | "));
        for i in 0..2 {
            total[i] += table[3][i] + table[4][i];
        }
    }
    println!("wrong but valid: {}, {}", total[0], total[1]);
    total
}

/// The amplitude and the rate both start at 0, where neither has an effect alone.
#[test]
fn a_growth_from_zero_is_valid_only_at_the_minimum() {
    let data = (0..16).map(|i| 0.2 * f64::from(i));
    let data: Vec<f64> = data.map(|x| 2.0 * (0.5 * x).exp_m1() + 1.0).collect();
    let residuals = move |p: &[f64]| -> Vec<f64> {
        let points = data.iter().zip(0..16);
        points
            .map(|(y, i)| (y - MODELS[0].1(p, 0.2 * f64::from(i))) / 0.1)
            .collect()
    };
    for step in [1e-3, 1e-2, 0.1, 1.0, 10.0] {
        let fit = least_squares(&residuals, &[0.0; 3], step);
        // The distance at which Migrad stops, 0.002 times the tolerance 0.1.
        assert!(!fit.is_valid() || fit.fval() < 2e-4, "step {step}: {fit}");
    }
}

/// Both second derivatives are 0 at the start, and only the mixed one is not.
#[test]
fn a_saddle_with_only_a_mixed_derivative_is_left() {
    let residuals = |p: &[f64]| vec![p[0] * p[1] - 1.0, p[0] * p[0] - p[1] * p[1]];
    let fit = least_squares(&residuals, &[0.0; 2], 0.1);
    assert!(fit.is_valid(), "{fit}");
    // The distance at which Migrad stops, 0.002 times the tolerance 0.1.
    assert!(fit.fval() < 2e-4, "{fit}");
}

/// The result is 10 million starting errors away. It counts because Migrad gets there too.
#[test]
fn a_result_far_from_the_start_is_checked_with_migrad() {
    let line = |p: &[f64]| -> Vec<f64> {
        let points = (0..8).map(f64::from);
        points.map(|x| 1e6 + 2.0 * x - p[0] - p[1] * x).collect()
    };
    let fit = least_squares(&line, &[0.0; 2], 0.1);
    assert!(fit.is_valid(), "{fit}");
    // The distance at which Migrad stops, 0.002 times the tolerance 0.1.
    assert!(fit.fval() < 2e-4, "{fit}");
}

/// With few calls, the last test ends early. Then a saddle is not valid.
#[test]
fn a_saddle_is_not_valid_at_any_call_limit() {
    let mixed = |p: &[f64]| vec![p[0] * p[1] - 1.0, p[0] * p[0] - p[1] * p[1]];
    let square = |p: &[f64]| vec![p[0] * p[0] - 1.0, p[1]];
    let functions: [&Residuals; 2] = [&mixed, &square];
    for residuals in functions {
        for limit in 0..200 {
            let fit = MnLeastSquares::new().add("x", 0.0, 0.1).add("y", 0.0, 0.1);
            let fit = fit.max_fcn(limit).minimize(&residuals).unwrap();
            // The saddle has a sum of 1, the minimum 0.
            assert!(!fit.is_valid() || fit.fval() < 0.5, "limit {limit}: {fit}");
        }
    }
}

#[test]
fn common_models_end_at_a_minimum() {
    let [wrong, migrad] = compare(30, 0.1, |_, _, _| true);
    assert_eq!(wrong, 0);
    assert!(migrad > 0, "the check finds nothing");
}

/// The amplitude and the rate start at 0. An older search ran away there and called it valid.
#[test]
fn amplitudes_and_rates_from_zero_end_at_a_minimum() {
    let [wrong, _] = compare(300, 0.1, |name, _, start| {
        ["growth", "wave"].contains(&name) && start[..2] == [0.0; 2]
    });
    assert_eq!(wrong, 0);
}

/// All of the first 300 starts of the peak at which an older search called a saddle valid.
const OLD_SADDLES: [usize; 65] = [
    6, 16, 19, 21, 22, 24, 27, 28, 30, 40, 46, 49, 60, 64, 72, 73, 76, 87, 93, 94, 103, 108, 111,
    115, 123, 129, 133, 136, 139, 141, 142, 153, 159, 166, 168, 178, 180, 181, 184, 187, 195, 196,
    198, 202, 204, 213, 216, 219, 222, 229, 234, 243, 246, 247, 253, 261, 262, 268, 270, 274, 277,
    285, 286, 295, 298,
];

#[test]
fn the_rotated_peak_does_not_end_at_an_old_saddle() {
    // These fits are the slowest ones, so four threads share them.
    let [wrong, migrad] = std::thread::scope(|scope| {
        let threads = OLD_SADDLES
            .chunks(OLD_SADDLES.len().div_ceil(4))
            .map(|share| {
                scope.spawn(|| compare(300, 0.1, |name, k, _| name == PEAK && share.contains(&k)))
            });
        let threads: Vec<_> = threads.collect();
        threads.into_iter().fold([0; 2], |[wrong, migrad], thread| {
            let [more, others] = thread.join().unwrap();
            [wrong + more, migrad + others]
        })
    });
    assert_eq!(wrong, 0);
    assert!(migrad > 0, "the check finds nothing");
}

#[test]
#[ignore = "33,000 fits for each of three first steps"]
fn common_models_compared_with_migrad() {
    for step in [0.1, 1e-3, 3.0] {
        compare(3000, step, |_, _, _| true);
    }
}
