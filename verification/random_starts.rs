// SPDX-License-Identifier: LGPL-2.1-or-later
//! Print the results of 480 fits from random starts, with every float as its raw bits.
//!
//! `scripts/compare_random_starts.py` builds this program against two revisions and compares
//! the output. The package does not build it.

use std::cell::Cell;

use minuit2::{
    FCN, FCNGradient, FunctionMinimum, MnContours, MnHesse, MnMigrad, MnMinimize, MnMinos, MnScan,
    MnScanMinimizer, MnSimplex,
};

/// Starts for each model, and for each set of user derivatives.
const VALUE_STARTS: u32 = 40;
const GRADIENT_STARTS: u32 = 60;

type Model = fn(&[f64]) -> f64;

const MODELS: [(&str, Model); 6] = [
    ("rosen", |p| {
        (1.0 - p[0]).powi(2) + 100.0 * (p[1] - p[0] * p[0]).powi(2) + (p[2] - p[0]).powi(2)
    }),
    ("corr", |p| {
        let (x, y, z) = (p[0] - 1.0, p[1] - 2.0, p[2] - 0.5);
        (x * x - 1.96 * x * y + y * y) / 0.0396 + z * z + 0.5 * x * z
    }),
    ("cosh", |p| {
        let term = |(i, x): (usize, &f64)| (x * (1.0 + i as f64) - 0.3).cosh();
        p.iter().enumerate().map(term).sum()
    }),
    ("saddle", |p| {
        p[0].powi(4) - p[0] * p[0] + (p[1] - p[0]).powi(2) + (p[2] * p[2] - 0.5).powi(2)
    }),
    // Undefined beyond x = 1.3.
    ("nan", |p| {
        if p[0] > 1.3 {
            f64::NAN
        } else {
            (p[0] - 1.2).powi(2) + p[1] * p[1] + p[2].abs()
        }
    }),
    // Does not depend on y.
    ("flat", |p| p[0] * p[0] + p[1] * 0.0 + p[2] * p[2]),
];

/// A model with a user gradient, and optionally a user Hessian and second derivatives.
struct WithDerivatives {
    hessian: bool,
    g2: bool,
}

impl FCN for WithDerivatives {
    fn value(&self, p: &[f64]) -> f64 {
        (p[0] * p[0] - 1.0).powi(2) + 4.0 * p[1] * p[1] + 0.3 * p[0] * p[1] + (p[2] - 0.4).powi(2)
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn has_hessian(&self) -> bool {
        self.hessian
    }

    fn has_g2(&self) -> bool {
        self.g2
    }

    fn g2(&self, p: &[f64]) -> Vec<f64> {
        vec![12.0 * p[0] * p[0] - 4.0, 8.0, 2.0]
    }

    fn hessian(&self, p: &[f64]) -> Vec<f64> {
        vec![12.0 * p[0] * p[0] - 4.0, 0.3, 8.0, 0.0, 0.0, 2.0]
    }
}

impl FCNGradient for WithDerivatives {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        vec![
            4.0 * p[0] * (p[0] * p[0] - 1.0) + 0.3 * p[1],
            8.0 * p[1] + 0.3 * p[0],
            2.0 * (p[2] - 0.4),
        ]
    }
}

/// A linear congruential generator, so that every run uses the same starts.
struct Random(u64);

impl Random {
    /// The next number from 0 to 1.
    fn unit(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn start(&mut self) -> [f64; 3] {
        [(); 3].map(|()| 3.0 * self.unit() - 1.5)
    }
}

fn bits(value: f64) -> String {
    format!("{:016x}", value.to_bits())
}

fn points(values: &[(f64, f64)]) -> String {
    let point = |p: &(f64, f64)| bits(p.0) + &bits(p.1);
    values.iter().map(point).collect::<Vec<_>>().join(" ")
}

fn print_fit(label: &str, fit: &FunctionMinimum) {
    let state = fit.user_state();
    let mut line = format!(
        "{label} v{} f{} e{} n{}",
        fit.is_valid(),
        bits(fit.fval()),
        bits(fit.edm()),
        fit.nfcn()
    );
    for i in 0..state.len() {
        let parameter = state.parameter(i);
        line += &format!(" {}/{}", bits(parameter.value()), bits(parameter.error()));
    }
    for value in state.covariance().iter().flat_map(|c| c.data()) {
        line += &format!(" {}", bits(*value));
    }
    for value in state.global_cc().into_iter().flatten() {
        line += &format!(" g{}", bits(*value));
    }
    println!("{line}");
}

/// Add the parameters. The case number selects the limits of `x`, and if `y` is fixed.
macro_rules! with_parameters {
    ($minimizer:expr, $case:expr, $start:expr, $steps:expr) => {{
        let ([x, y, z], [step_x, step_y]) = ($start, $steps);
        let minimizer = $minimizer;
        let minimizer = match $case % 5 {
            1 => minimizer.add_limited("x", x, step_x, -1.6, 1.7),
            2 => minimizer.add_lower_limited("x", x, step_x, -1.6),
            3 => minimizer.add_upper_limited("x", x, step_x, 1.6),
            _ => minimizer.add("x", x, step_x),
        };
        let minimizer = minimizer
            .add("y", y, step_y)
            .add_limited("z", z, 0.1, -2.0, 2.0);
        if $case % 7 == 6 {
            minimizer.fix(1)
        } else {
            minimizer
        }
    }};
}

fn value_fits(name: &str, model: Model, case: u32, random: &mut Random) {
    let start = random.start();
    let steps = [0.05 + random.unit(), 0.05 + random.unit()];
    let calls = Cell::new(0_usize);
    let fcn = |p: &[f64]| {
        calls.set(calls.get() + 1);
        model(p)
    };
    let label = format!("{name}{case}");

    let migrad = with_parameters!(MnMigrad::new(), case, start, steps);
    let fit = migrad.with_strategy(case % 3).minimize(&fcn);
    print_fit(&format!("{label} migrad"), &fit);
    let hesse = MnHesse::new().calculate(&fcn, &fit);
    print_fit(&format!("{label} hesse"), &hesse);
    let simplex = with_parameters!(MnSimplex::new(), case, start, steps);
    print_fit(&format!("{label} simplex"), &simplex.minimize(&fcn));
    let minimize = with_parameters!(MnMinimize::new(), case, start, steps);
    print_fit(&format!("{label} minimize"), &minimize.minimize(&fcn));

    for i in 0..3 {
        let error = MnMinos::new(&fcn, &hesse)
            .with_max_calls(3000)
            .minos_error(i);
        println!(
            "{label} minos{i} {} {} {} {}",
            error.is_valid(),
            bits(error.lower_error()),
            bits(error.upper_error()),
            error.nfcn()
        );
    }
    if case % 2 == 0 {
        let contour = MnContours::new(&fcn, &hesse).contour(0, 2, 14);
        println!(
            "{label} contour {} {}",
            contour.nfcn,
            points(&contour.points)
        );
    }
    let scan = MnScan::new(&fcn, &hesse).scan(0, 21, -1.0, 1.0);
    println!("{label} scan {}", points(&scan));
    println!("{label} calls {}", calls.get());

    let scan_fit = MnScanMinimizer::new()
        .add("x", start[0], steps[0])
        .add("y", start[1], steps[1])
        .add_limited("z", start[2], 0.1, -2.0, 2.0)
        .minimize(&fcn);
    print_fit(&format!("{label} scanmin"), &scan_fit);
}

fn gradient_fits(fcn: &WithDerivatives, case: u32, random: &mut Random) {
    let [x, y, z] = random.start();
    let migrad = MnMigrad::new().with_strategy(case % 3);
    let migrad = if case % 2 == 0 {
        migrad.add("x", x, 0.1)
    } else {
        migrad.add_limited("x", x, 0.1, -1.6, 1.7)
    };
    let migrad = migrad.add("y", y, 0.2).add_lower_limited("z", z, 0.1, -1.7);
    let migrad = if case % 5 == 4 { migrad.fix(0) } else { migrad };
    let fit = migrad.minimize_grad(fcn);
    let label = format!("{}{}{case}", fcn.hessian, fcn.g2);
    print_fit(&format!("grad{label}"), &fit);
    print_fit(
        &format!("gradh{label}"),
        &MnHesse::new().calculate(fcn, &fit),
    );
}

fn main() {
    let mut random = Random(7);
    for (name, model) in MODELS {
        for case in 0..VALUE_STARTS {
            value_fits(name, model, case, &mut random);
        }
    }
    for (hessian, g2) in [(false, false), (true, false), (false, true), (true, true)] {
        for case in 0..GRADIENT_STARTS {
            gradient_fits(&WithDerivatives { hessian, g2 }, case, &mut random);
        }
    }
}
