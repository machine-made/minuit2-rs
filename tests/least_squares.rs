// SPDX-License-Identifier: LGPL-2.1-or-later
//! `MnLeastSquares` outside the NIST suite: exact cases, limits, failures and hard starting points.

use std::cell::Cell;
use std::f64::consts::PI;

use minuit2::{
    LeastSquaresError, MnContours, MnHesse, MnLeastSquares, MnMigrad, MnMinos, MnUserParameters,
    SumOfSquares,
};
use nalgebra::DMatrix;

/// `y = a + b x` at `x` = 0 to 4 with unit errors.
fn line(p: &[f64]) -> Vec<f64> {
    let y = [1.1, 2.9, 5.2, 7.1, 8.7];
    let points = (0..5).map(f64::from).zip(y);
    points.map(|(x, y)| y - p[0] - p[1] * x).collect()
}

#[test]
fn a_straight_line_gives_the_textbook_result() {
    let fit = MnLeastSquares::new().add("a", 0.0, 0.1).add("b", 0.0, 0.1);
    let minimum = fit.minimize(&line).unwrap();
    assert!(minimum.is_valid());
    // Normal equations with sums n = 5, x = 10, x^2 = 30: the determinant is 50.
    // The errors are 0.77 and 0.32, so 1e-6 is far below what matters in a fit.
    let (a, b) = (1.12, 1.94);
    assert!((minimum.params()[0] - a).abs() < 1e-6 && (minimum.params()[1] - b).abs() < 1e-6);
    // The residuals are linear. Only rounding is left, about 4e-11 for central differences.
    let covariance = minimum.user_state().covariance().unwrap();
    for (i, j, expected) in [(0, 0, 0.6), (0, 1, -0.2), (1, 1, 0.1)] {
        assert!((covariance.get(i, j) - expected).abs() < 1e-9);
    }
    let sum = SumOfSquares(&line);
    // Hesse and MINOS measure the same error with finite steps. These bounds of about 0.1 and 1
    // percent show a wrong factor or a missing correlation.
    let hesse = MnHesse::new().calculate(&sum, &minimum);
    assert!((hesse.user_state().errors()[0] - 0.6_f64.sqrt()).abs() < 1e-3);
    let (lower, upper) = MnMinos::new(&sum, &minimum).errors(0);
    assert!((upper - 0.6_f64.sqrt()).abs() < 0.01 && (lower + upper).abs() < 0.02);
    assert_eq!(MnContours::new(&sum, &minimum).points(0, 1, 8).len(), 8);
}

#[test]
fn every_call_is_counted() {
    let calls = Cell::new(0);
    let counted = |p: &[f64]| {
        calls.set(calls.get() + 1);
        line(p)
    };
    let fit = MnLeastSquares::new().add("a", 0.0, 0.1).add("b", 0.0, 0.1);
    assert_eq!(fit.minimize(&counted).unwrap().nfcn(), calls.get());
}

/// If the search does not end at a minimum, Migrad goes on from its end point. If that fails too,
/// Migrad starts again from the starting values. One call limit holds for all of them.
#[test]
fn migrad_takes_over_and_the_calls_of_all_stages_count() {
    let valley = |p: &[f64]| vec![10.0 * (p[1] - p[0] * p[0]), 1.0 - p[0]];
    let decay = |p: &[f64]| -> Vec<f64> {
        (0..8)
            .map(f64::from)
            .map(|x| p[1] * (-p[0] * x).exp() - 3.0 * (-0.5 * x).exp())
            .collect()
    };
    // Calls of the whole fit, and whether it and Migrad alone are valid with this limit.
    let run = |residuals: &dyn Fn(&[f64]) -> Vec<f64>, start: [f64; 2], limit| {
        let calls = Cell::new(0);
        let counted = |p: &[f64]| {
            calls.set(calls.get() + 1);
            residuals(p)
        };
        let fit = MnLeastSquares::new()
            .add("a", start[0], 0.1)
            .add("b", start[1], 0.1)
            .max_fcn(limit)
            .minimize(&counted)
            .unwrap();
        assert_eq!(fit.nfcn(), calls.get(), "limit {limit}");
        assert_eq!(fit.user_state().nfcn(), calls.get(), "limit {limit}");
        let migrad = MnMigrad::new()
            .add("a", start[0], 0.1)
            .add("b", start[1], 0.1)
            .max_fcn(limit)
            .minimize(&SumOfSquares(&residuals));
        (calls.get(), fit.is_valid(), migrad.is_valid())
    };
    // Neither run of Migrad ends in time.
    for limit in [1, 2, 5, 8] {
        let (_, valid, _) = run(&valley, [-1.2, 1.0], limit);
        assert!(!valid, "limit {limit}");
    }
    // The limit is too low for Migrad alone, so the search helped.
    let (calls, valid, alone) = run(&valley, [-1.2, 1.0], 70);
    assert!(valid && !alone && calls <= 70, "{calls} calls");
    // Only the run from the starting values ends at the minimum. The calls show three stages.
    let (calls, valid, alone) = run(&decay, [5.0, -1.0], 150);
    assert!(
        valid && alone && calls > 2 * 55 && calls <= 150,
        "{calls} calls"
    );
    // Without calls for the last stage, the fit is not valid. A stage that has begun takes a few
    // calls more, but no stage gets the whole limit again.
    for limit in 50..=110 {
        let (calls, valid, _) = run(&decay, [5.0, -1.0], limit);
        assert!(!valid && calls < 2 * limit, "limit {limit}: {calls} calls");
    }
}

#[test]
fn limits_and_fixed_parameters_hold() {
    let mut params = MnUserParameters::new();
    params.add("a", 0.5, 0.1);
    params.add_limited("b", 0.5, 0.1, 0.0, 1.5);
    let inside = |p: &[f64]| {
        assert!((0.0..=1.5).contains(&p[1]), "b = {}", p[1]);
        line(p)
    };
    // The best slope inside the limits is 1.5. The mean of y - 1.5 x is 2. The error of the mean
    // is 0.45, so the bounds are a few percent of an error or less.
    let minimum = MnLeastSquares::with_parameters(params.clone())
        .minimize(&inside)
        .unwrap();
    assert!(
        (minimum.params()[1] - 1.5).abs() < 1e-3,
        "{:?}",
        minimum.params()
    );
    assert!(
        (minimum.params()[0] - 2.0).abs() < 1e-2,
        "{:?}",
        minimum.params()
    );

    params.fix(1);
    let minimum = MnLeastSquares::with_parameters(params)
        .minimize(&line)
        .unwrap();
    assert!(minimum.is_valid());
    assert_eq!(minimum.params()[1].to_bits(), 0.5_f64.to_bits());
    // The error is 0.45, so 1e-6 is far below what matters in a fit.
    assert!((minimum.params()[0] - 4.0).abs() < 1e-6);
}

/// The internal derivative is zero at a limit, so a search that starts there sees no slope.
#[test]
fn a_fit_leaves_a_limit_at_which_it_starts() {
    for start in [0.0, 10.0] {
        let mut params = MnUserParameters::new();
        params.add("a", 0.5, 0.1);
        params.add_limited("b", start, 0.1, 0.0, 10.0);
        let minimum = MnLeastSquares::with_parameters(params)
            .minimize(&line)
            .unwrap();
        assert!(minimum.is_valid());
        // About 3 percent of the error, 0.32. A fit that stays at the limit is 6 errors away or more.
        assert!(
            (minimum.params()[1] - 1.94).abs() < 1e-2,
            "{start}: {:?}",
            minimum.params()
        );
    }
}

#[test]
fn a_fit_that_cannot_start_returns_an_error() {
    let fit = MnLeastSquares::new().add("a", 0.0, 0.1).add("b", 0.0, 0.1);
    let nan = |_: &[f64]| vec![f64::NAN; 3];
    assert_eq!(
        fit.minimize(&nan).unwrap_err(),
        LeastSquaresError::NotFiniteAtStart
    );
    let one = |p: &[f64]| vec![p[0]];
    let error = fit.minimize(&one).unwrap_err();
    let expected = LeastSquaresError::TooFewResiduals {
        residuals: 1,
        parameters: 2,
    };
    assert_eq!(error, expected);
    assert_eq!(
        error.to_string(),
        "1 residuals cannot determine 2 free parameters; add residuals or fix parameters"
    );
}

#[test]
fn a_fit_without_free_parameters_or_calls_does_not_panic() {
    let fit = MnLeastSquares::new();
    let _ = fit.minimize(&|_: &[f64]| vec![1.0]).unwrap();
    let fit = fit.add("a", 0.0, 0.1).add("b", 0.0, 0.1).max_fcn(1);
    assert!(!fit.minimize(&line).unwrap().is_valid());
}

/// The start is a saddle. With few calls, some results are rejected at it or next to it.
/// New errors are no proof of a minimum, so nothing that starts from such a result makes it valid.
#[test]
fn a_rejected_result_stays_rejected_after_hesse() {
    let saddle = |p: &[f64]| vec![p[0] * p[1] - 1.0, p[0] * p[0] - p[1] * p[1]];
    let sum = SumOfSquares(&saddle);
    let mut rejected = 0;
    for limit in 0..200 {
        let fit = MnLeastSquares::new().add("x", 0.0, 0.1).add("y", 0.0, 0.1);
        let mut fit = fit.max_fcn(limit).minimize(&saddle).unwrap();
        assert_eq!(fit.is_unproven(), !fit.is_valid(), "limit {limit}: {fit}");
        assert_eq!(fit.user_state().is_valid(), fit.is_valid(), "limit {limit}");
        if fit.is_valid() {
            continue;
        }
        rejected += 1;
        for hesse in [
            MnHesse::new(),
            MnHesse::new().with_max_calls(1_000_000),
            MnHesse::new().with_strategy(2),
        ] {
            let result = hesse.calculate(&sum, &fit);
            assert!(result.is_unproven(), "limit {limit}: {result}");
            assert!(!result.is_valid(), "limit {limit}: {result}");
            assert!(!result.user_state().is_valid(), "limit {limit}: {result}");
            assert!(!hesse.calculate_errors(&sum, &fit).is_valid());
            assert!(!MnMinos::new(&sum, &result).minos_error(0).is_valid());
            assert_eq!(MnContours::new(&sum, &result).points(0, 1, 8).len(), 0);
        }
        fit.set_error_def(4.0);
        assert!(!fit.is_valid() && !fit.user_state().is_valid());
    }
    assert!(
        rejected > 0,
        "no result is rejected, so this test shows nothing"
    );
}

#[test]
fn a_parameter_without_effect_does_not_stop_the_others() {
    let residuals = |p: &[f64]| vec![p[0] - 3.0, p[0] - 5.0, 1.0];
    let fit = MnLeastSquares::new()
        .add("a", 0.0, 0.1)
        .add("unused", 7.0, 0.1);
    let minimum = fit.minimize(&residuals).unwrap();
    // Far below the error, 0.71.
    assert!((minimum.params()[0] - 4.0).abs() < 1e-3);
}

type Problem = (&'static str, fn(&[f64]) -> Vec<f64>, Vec<f64>, Vec<f64>);

/// The first derivatives are zero at a maximum and at a saddle too. The sum of squares of
/// the first two residuals is `x^4 - 3 x^2 + 4`, with minima at `x^2 = 1.5` and a maximum at 0.
/// The bound is the distance at which Migrad stops, 0.002 times the tolerance 0.1.
#[test]
fn a_start_at_a_maximum_or_a_saddle_is_not_the_result() {
    let maximum = |p: &[f64]| vec![p[0], 2.0 - p[0] * p[0]];
    for start in [0.0, 1e-12, 1e-9, -1e-9, 1e-6, 1e-4, 0.01, 1.0] {
        let fit = MnLeastSquares::new().add("x", start, 0.1);
        let fit = fit.minimize(&maximum).unwrap();
        assert!(fit.is_valid(), "start {start}");
        assert!((fit.fval() - 1.75).abs() < 2e-4, "start {start}: {fit}");
    }

    let saddle = |p: &[f64]| vec![p[0], 2.0 - p[0] * p[0], p[1] - 3.0 + p[0] * p[0]];
    let fit = MnLeastSquares::new().add("x", 0.0, 0.1).add("y", 1.0, 0.1);
    let fit = fit.minimize(&saddle).unwrap();
    assert!(fit.is_valid());
    assert!((fit.fval() - 1.75).abs() < 2e-4, "{}", fit.fval());
}

/// The way down from (0, 0) needs both parameters, with equal or with opposite signs.
/// The bound is the distance at which Migrad stops, 0.002 times the tolerance 0.1.
#[test]
fn a_saddle_between_two_parameters_is_not_the_result() {
    for sign in [1.0, -1.0] {
        for (x, y) in [
            (0.0, 0.0),
            (1e-9, 1e-9),
            (1e-6, 1e-6),
            (1e-6, 0.0),
            (0.1, 0.1),
        ] {
            let saddle = |p: &[f64]| vec![p[0], p[1], 2.0 - sign * p[0] * p[1]];
            let fit = MnLeastSquares::new()
                .add("x", x, 0.1)
                .add("y", y, 0.1)
                .minimize(&saddle)
                .unwrap();
            assert!(fit.is_valid(), "sign {sign}, start {x} {y}");
            assert!((fit.fval() - 3.0).abs() < 2e-4, "start {x} {y}: {fit}");
        }
    }
}

/// Only the sum of the two parameters matters, so the residuals give no covariance. The result is
/// that of Migrad, which makes its matrix positive definite and says so.
#[test]
fn parameters_that_only_act_together_go_to_migrad() {
    let three = |p: &[f64]| vec![p[0] + p[1] - 1.0; 3];
    let five = |p: &[f64]| -> Vec<f64> {
        (0..5)
            .map(f64::from)
            .map(|x| (p[0] + p[1]) * (0.1 + x) - 1.3 * x)
            .collect()
    };
    let check = |residuals: &dyn Fn(&[f64]) -> Vec<f64>, start: [f64; 2]| {
        let fit = MnLeastSquares::new()
            .add("a", start[0], 0.1)
            .add("b", start[1], 0.1)
            .minimize(&residuals)
            .unwrap();
        let migrad = MnMigrad::new()
            .add("a", start[0], 0.1)
            .add("b", start[1], 0.1)
            .minimize(&SumOfSquares(&residuals));
        assert!(fit.is_valid() && fit.has_made_pos_def_covar(), "{fit}");
        assert!(fit.edm() >= 0.0, "{fit}");
        // Migrad makes both matrices. The errors differ only because its start is not the same.
        let errors = [&fit, &migrad].map(|fit| fit.user_state().errors()[0]);
        assert!((errors[0] / errors[1] - 1.0).abs() < 1e-3, "{errors:?}");
    };
    check(&three, [2.0, 5.0]);
    check(&three, [0.3, 0.1]);
    check(&five, [0.0, 0.0]);
}

/// Test functions of More, Garbow and Hillstrom, ACM TOMS 7 (1981) 17: name, residuals, start,
/// and the sums of squares of the known minima. The constants of the search
/// were not tuned on them.
#[expect(clippy::too_many_lines, reason = "a table of test functions")]
fn more_garbow_hillstrom() -> Vec<Problem> {
    vec![
        (
            "rosenbrock",
            |p| vec![10.0 * (p[1] - p[0] * p[0]), 1.0 - p[0]],
            vec![-1.2, 1.0],
            vec![0.0],
        ),
        (
            "freudenstein",
            |p| {
                let (x, y) = (p[0], p[1]);
                vec![
                    -13.0 + x + ((5.0 - y) * y - 2.0) * y,
                    -29.0 + x + ((y + 1.0) * y - 14.0) * y,
                ]
            },
            vec![0.5, -2.0],
            vec![0.0, 48.98425],
        ),
        (
            "powell bad",
            |p| {
                vec![
                    1e4 * p[0] * p[1] - 1.0,
                    (-p[0]).exp() + (-p[1]).exp() - 1.0001,
                ]
            },
            vec![0.0, 1.0],
            vec![0.0],
        ),
        (
            "brown bad",
            |p| vec![p[0] - 1e6, p[1] - 2e-6, p[0] * p[1] - 2.0],
            vec![1.0, 1.0],
            vec![0.0],
        ),
        (
            "beale",
            |p| {
                [1.5, 2.25, 2.625]
                    .iter()
                    .zip(1..)
                    .map(|(y, i)| y - p[0] * (1.0 - p[1].powi(i)))
                    .collect()
            },
            vec![1.0, 1.0],
            vec![0.0],
        ),
        (
            "jennrich",
            |p| {
                (1..=10)
                    .map(|i| {
                        let i = f64::from(i);
                        2.0 + 2.0 * i - ((i * p[0]).exp() + (i * p[1]).exp())
                    })
                    .collect()
            },
            vec![0.3, 0.4],
            vec![124.362_182],
        ),
        (
            "helical",
            |p| {
                let mut t = (p[1] / p[0]).atan() / (2.0 * PI);
                if p[0] < 0.0 {
                    t += 0.5;
                }
                vec![
                    10.0 * (p[2] - 10.0 * t),
                    10.0 * ((p[0] * p[0] + p[1] * p[1]).sqrt() - 1.0),
                    p[2],
                ]
            },
            vec![-1.0, 0.0, 0.0],
            vec![0.0],
        ),
        (
            "box3d",
            |p| {
                (1..=10)
                    .map(|i| {
                        let t = 0.1 * f64::from(i);
                        (-t * p[0]).exp()
                            - (-t * p[1]).exp()
                            - p[2] * ((-t).exp() - (-10.0 * t).exp())
                    })
                    .collect()
            },
            vec![0.0, 10.0, 20.0],
            vec![0.0],
        ),
        (
            "powell sing",
            |p| {
                vec![
                    p[0] + 10.0 * p[1],
                    5_f64.sqrt() * (p[2] - p[3]),
                    (p[1] - 2.0 * p[2]).powi(2),
                    10_f64.sqrt() * (p[0] - p[3]).powi(2),
                ]
            },
            vec![3.0, -1.0, 0.0, 1.0],
            vec![0.0],
        ),
        (
            "wood",
            |p| {
                vec![
                    10.0 * (p[1] - p[0] * p[0]),
                    1.0 - p[0],
                    90_f64.sqrt() * (p[3] - p[2] * p[2]),
                    1.0 - p[2],
                    10_f64.sqrt() * (p[1] + p[3] - 2.0),
                    (p[1] - p[3]) / 10_f64.sqrt(),
                ]
            },
            vec![-3.0, -1.0, -3.0, -1.0],
            vec![0.0],
        ),
        (
            "brown-dennis",
            |p| {
                (1..=20)
                    .map(|i| {
                        let t = f64::from(i) / 5.0;
                        (p[0] + t * p[1] - t.exp()).powi(2)
                            + (p[2] + p[3] * t.sin() - t.cos()).powi(2)
                    })
                    .collect()
            },
            vec![25.0, 5.0, -5.0, -1.0],
            vec![85822.2016],
        ),
        (
            "biggs6",
            |p| {
                (1..=13)
                    .map(|i| {
                        let t = 0.1 * f64::from(i);
                        let y = (-t).exp() - 5.0 * (-10.0 * t).exp() + 3.0 * (-4.0 * t).exp();
                        p[2] * (-t * p[0]).exp() - p[3] * (-t * p[1]).exp()
                            + p[5] * (-t * p[4]).exp()
                            - y
                    })
                    .collect()
            },
            vec![1.0, 2.0, 1.0, 1.0, 1.0, 1.0],
            vec![0.0, 5.65565e-3],
        ),
        (
            "trig5",
            |p| {
                let s: f64 = p.iter().map(|x| x.cos()).sum();
                p.iter()
                    .zip(1..=5)
                    .map(|(x, i)| 5.0 - s + f64::from(i) * (1.0 - x.cos()) - x.sin())
                    .collect()
            },
            vec![0.2; 5],
            vec![0.0],
        ),
        (
            "vardim10",
            |p| {
                let s: f64 = p
                    .iter()
                    .zip(1..=10)
                    .map(|(x, i)| f64::from(i) * (x - 1.0))
                    .sum();
                let mut r: Vec<f64> = p.iter().map(|x| x - 1.0).collect();
                r.push(s);
                r.push(s * s);
                r
            },
            (1..=10).map(|i| 1.0 - f64::from(i) / 10.0).collect(),
            vec![0.0],
        ),
    ]
}

/// Default settings, from the standard start and from 10 and 100 times that start.
#[test]
fn hard_starting_points_are_solved_more_often_than_by_migrad() {
    let (mut solved, mut migrad_solved, mut only_migrad) = (0, 0, Vec::new());
    for (name, residuals, start, minima) in more_garbow_hillstrom() {
        for factor in [1.0, 10.0, 100.0] {
            let mut fit = MnLeastSquares::new();
            let mut migrad = MnMigrad::new();
            for (i, &value) in start.iter().enumerate() {
                let (value, step) = (factor * value, (0.1 * factor * value).abs().max(0.1));
                fit = fit.add(format!("x{i}"), value, step);
                migrad = migrad.add(format!("x{i}"), value, step);
            }
            let reached = |valid: bool, sum: f64| {
                // The values from the paper have six digits. The known minima are further apart.
                let known = |m: &f64| (sum - m).abs() <= 1e-3 * m.max(1.0);
                valid && minima.iter().any(known)
            };
            let plain = migrad.minimize(&SumOfSquares(&residuals));
            let plain = reached(plain.is_valid(), plain.fval());
            let fit = fit.minimize(&residuals);
            let fit = fit.is_ok_and(|fit| reached(fit.is_valid(), fit.fval()));
            solved += u32::from(fit);
            migrad_solved += u32::from(plain);
            if plain && !fit {
                only_migrad.push((name, factor));
            }
        }
    }
    assert!(only_migrad.is_empty(), "{only_migrad:?}");
    assert_eq!((solved, migrad_solved), (36, 31));
}

/// ROOT gives the stopping value a floor, so a tolerance of zero is allowed.
#[test]
fn a_tolerance_of_zero_gives_a_valid_result() {
    for start in [1.0, 0.5, 3.0] {
        let fit = MnLeastSquares::new().add("x", start, 0.1).tolerance(0.0);
        let min = fit.minimize(&|p: &[f64]| vec![p[0] - 1.0]).unwrap();
        assert!(min.is_valid(), "start {start}");
        // The model is linear, so the first step is exact up to rounding and its derivative.
        assert!((min.params()[0] - 1.0).abs() < 1e-9, "start {start}");
    }
}

/// Migrad gives the only possible point as the result, and there is no direction to test.
#[test]
fn a_fit_with_all_parameters_fixed_is_valid() {
    let mut params = MnUserParameters::new();
    params.add("x", 1.5, 0.1);
    params.fix(0);
    let fit = MnLeastSquares::with_parameters(params);
    for fit in [fit.clone(), fit.clone().max_fcn(1), fit.max_fcn(0)] {
        let min = fit.minimize(&|p: &[f64]| vec![p[0] - 1.0]).unwrap();
        assert!(min.is_valid());
        assert_eq!(min.fval(), 0.25);
        // Nothing can move, so the stages only look at the start point, a few times in all.
        assert!(min.nfcn() < 5, "{}", min.nfcn());
    }
}

/// The first residual hardly changes, and the second one overflows far away.
#[test]
fn a_parameter_with_almost_no_effect_gets_no_long_step() {
    let farthest = Cell::new(0.0_f64);
    let residuals = |p: &[f64]| {
        farthest.set(farthest.get().max(p[0].abs()));
        vec![1e-12 * p[0], (p[0] * p[0]).exp()]
    };
    let fit = MnLeastSquares::new().add("x", 0.0, 0.1);
    let min = fit.minimize(&residuals).unwrap();
    assert!(min.is_valid());
    assert_eq!(min.params(), [0.0]);
    // Ten times the first step.
    assert!(farthest.get() <= 1.0, "{}", farthest.get());
}

/// The unit of a parameter does not change the best fit. In a small unit, the background is
/// millions of first steps away from its start, but still within its own error.
#[test]
fn a_weak_parameter_can_move_far_within_its_error() {
    let residuals = |p: &[f64], unit: f64| -> Vec<f64> {
        let points = (0..20).map(|i| (f64::from(i) * 0.25, f64::from(i * 7 % 5 - 2)));
        let points = points.map(|(x, noise)| {
            let y = 2.0 * (-0.7 * x).exp() + 0.01 * noise;
            (y - p[0] * (p[1] * x).exp() - unit * p[2]) / 0.02
        });
        points.collect()
    };
    let fit = |unit: f64| {
        let fit = MnLeastSquares::new().add("a", 1.0, 0.1).add("b", -0.1, 0.1);
        let fit = fit.add("c", 0.0, 0.1);
        fit.minimize(&|p: &[f64]| residuals(p, unit)).unwrap()
    };
    let expected = fit(1.0);
    assert!(expected.is_valid());
    for unit in [1e-3, 1e-6, 1e-9] {
        let result = fit(unit);
        assert!(result.is_valid(), "unit {unit}: {result}");
        // The stopping value is 2e-4 for the sum, and about 0.01 of an error for a parameter.
        assert!(
            (result.fval() - expected.fval()).abs() < 2e-4,
            "unit {unit}"
        );
        let shift = (result.params()[2] * unit - expected.params()[2]).abs();
        assert!(
            shift < 0.01 * expected.user_state().error("c").unwrap(),
            "unit {unit}"
        );
    }
}

/// A Gaussian peak on a constant background, for a curve without a peak. The fit makes the peak very
/// wide, and its amplitude and the background thousands of times larger than the data. They cancel.
/// Migrad does not get there from the start, so the result does not count.
#[test]
fn a_fit_that_runs_away_is_not_valid() {
    let residuals = |p: &[f64]| -> Vec<f64> {
        let points = (0..20).map(|i| (0.25 * f64::from(i), f64::from(i * 7 % 5 - 2)));
        let points = points.map(|(x, noise)| {
            let y = x - x * x + 0.005 * noise;
            (p[0] * (-0.5 * ((x - p[1]) / p[2]).powi(2)).exp() + p[3] - y) / 0.01
        });
        points.collect()
    };
    for start in [[1.0, 1.0, 1.0], [0.0, 1.0, 0.5], [1.0, 0.0, 1.0]] {
        let fit = MnLeastSquares::new().add("amplitude", start[0], 0.1);
        let fit = fit
            .add("position", start[1], 0.1)
            .add("width", start[2], 0.1);
        let result = fit.add("background", 0.0, 0.1).minimize(&residuals);
        let result = result.unwrap();
        assert!(!result.is_valid(), "{start:?}: {result}");
        assert!(result.is_unproven(), "{start:?}: {result}");
        let (amplitude, background) = (result.params()[0], result.params()[3]);
        assert!(amplitude > 1000.0, "{start:?}: {result}");
        // The data go from 0.25 down to -18.
        assert!((amplitude + background).abs() < 20.0, "{start:?}: {result}");
    }
}

/// The second residual is 1 up to about 50 and falls to 0 there. The first one hardly changes.
fn far_step(x: f64) -> Vec<f64> {
    vec![1e-9 * x, 1.0 / (1.0 + (x - 50.0).exp())]
}

/// Ten times the value or the starting error does not reach the lower place. A parameter with a limit
/// on one side has no such bound, because its internal derivative is small next to the limit too.
#[test]
fn a_parameter_with_one_limit_gets_a_long_step() {
    let fit = |sign: f64, set_limit: fn(&mut MnUserParameters)| {
        let mut params = MnUserParameters::new();
        params.add("x", sign, 0.1);
        set_limit(&mut params);
        let fit = MnLeastSquares::with_parameters(params);
        fit.minimize(&|p: &[f64]| far_step(sign * p[0])).unwrap()
    };
    let lower = fit(1.0, |params| params.set_lower_limit(0, 0.0));
    let upper = fit(-1.0, |params| params.set_upper_limit(0, 0.0));
    for result in [lower, upper] {
        assert!(result.is_valid(), "{result}");
        // The distance at which Migrad stops, 0.002 times the tolerance 0.1.
        assert!(result.fval() < 2e-4, "{result}");
    }
    // Without a long step, the second residual stays at 1, and so does the sum.
    let without = fit(1.0, |_| {});
    assert!(without.fval() > 0.9, "{without}");
}

/// A start of 0 with an error of 0 says nothing about the scale of the parameter, so it does not
/// bound the step.
#[test]
fn a_parameter_without_a_scale_gets_a_long_step() {
    let fit = MnLeastSquares::new().add("x", 0.0, 0.0);
    let result = fit.minimize(&|p: &[f64]| far_step(p[0])).unwrap();
    // The distance at which Migrad stops, 0.002 times the tolerance 0.1.
    assert!(result.fval() < 2e-4, "{result}");
}

/// The fit uses eigenvectors of the scaled second derivatives. nalgebra 0.33 loses digits there if
/// the parameters are strongly correlated: this matrix came back with an error of 5e-4.
#[test]
fn eigenvectors_are_right_for_strongly_correlated_parameters() {
    #[rustfmt::skip]
    let matrix = DMatrix::from_row_slice(4, 4, &[
        1.0,    0.9996, 1.0,    1.0,
        0.9996, 1.0,    1.0,    0.9999,
        1.0,    1.0,    1.0,    0.9997,
        1.0,    0.9999, 0.9997, 1.0,
    ]);
    let error = matrix.clone().symmetric_eigen().recompose() - matrix;
    // Each of the few dozen operations rounds by at most 1.1e-16 of a number up to 4.
    assert!(error.amax() < 1e-14, "{error}");
}
