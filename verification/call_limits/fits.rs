// SPDX-License-Identifier: LGPL-2.1-or-later
//! Run `MnMinimize` on difficult functions from random starts, with six call limits.
//!
//! `run.py` builds this program against two revisions. The package does not build it.
//! `fits.cpp` runs the same fits with ROOT. The only argument is the number of starts.
//!
//! Each line holds the function, the start, the limit (0 is the default), whether the fit is
//! valid, the reported calls, the calls made, and the value at the minimum.

use std::cell::Cell;
use std::f64::consts::PI;

use minuit2::MnMinimize;

const LIMITS: [usize; 6] = [0, 25, 50, 100, 200, 400];

type Function = fn(&[f64]) -> f64;

/// The number of parameters and the function, in the order of `fits.cpp`.
const FUNCTIONS: [(usize, Function); 6] = [
    // Rosenbrock.
    (2, |p| 100.0 * sq(p[1] - p[0] * p[0]) + sq(1.0 - p[0])),
    // Powell's singular function.
    (4, |p| {
        sq(p[0] + 10.0 * p[1])
            + 5.0 * sq(p[2] - p[3])
            + sq(sq(p[1] - 2.0 * p[2]))
            + 10.0 * sq(sq(p[0] - p[3]))
    }),
    // Wood.
    (4, |p| {
        100.0 * sq(p[1] - p[0] * p[0])
            + sq(1.0 - p[0])
            + 90.0 * sq(p[3] - p[2] * p[2])
            + sq(1.0 - p[2])
            + 10.1 * (sq(p[1] - 1.0) + sq(p[3] - 1.0))
            + 19.8 * (p[1] - 1.0) * (p[3] - 1.0)
    }),
    // Box, three parameters.
    (3, |p| {
        let mut sum = 0.0;
        for i in 1..=10 {
            let t = 0.1 * f64::from(i);
            sum +=
                sq((-t * p[0]).exp() - (-t * p[1]).exp() - p[2] * ((-t).exp() - (-10.0 * t).exp()));
        }
        sum
    }),
    // Beale.
    (2, |p| {
        sq(1.5 - p[0] * (1.0 - p[1]))
            + sq(2.25 - p[0] * (1.0 - p[1] * p[1]))
            + sq(2.625 - p[0] * (1.0 - p[1] * p[1] * p[1]))
    }),
    // Helical valley, with one branch of the angle.
    (3, |p| {
        let radius = (p[0] * p[0] + p[1] * p[1]).sqrt();
        let turn = p[1].atan2(p[0]) / (2.0 * PI);
        100.0 * (sq(p[2] - 10.0 * turn) + sq(radius - 1.0)) + p[2] * p[2]
    }),
];

fn sq(x: f64) -> f64 {
    x * x
}

fn main() {
    let starts: usize = std::env::args()
        .nth(1)
        .and_then(|text| text.parse().ok())
        .expect("the number of starts");
    let mut random: u64 = 12345;
    for (index, (parameters, function)) in FUNCTIONS.iter().enumerate() {
        for start in 0..starts {
            let values: Vec<f64> = (0..*parameters)
                .map(|_| {
                    random = (random * 1_103_515_245 + 12345) % 2_147_483_648;
                    -4.0 + 8.0 * (random as f64 / 2_147_483_648.0)
                })
                .collect();
            for limit in LIMITS {
                let calls = Cell::new(0_u32);
                let objective = |p: &[f64]| {
                    calls.set(calls.get() + 1);
                    function(p)
                };
                let mut fit = MnMinimize::new().with_strategy(1).tolerance(0.1);
                for (i, value) in values.iter().enumerate() {
                    fit = fit.add(format!("p{i}"), *value, 0.1);
                }
                if limit > 0 {
                    fit = fit.max_fcn(limit);
                }
                let minimum = fit.minimize(&objective);
                println!(
                    "{index} {start} {limit} {} {} {} {:e}",
                    u8::from(minimum.is_valid()),
                    minimum.nfcn(),
                    calls.get(),
                    minimum.fval()
                );
            }
        }
    }
}
