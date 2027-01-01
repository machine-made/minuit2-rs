// SPDX-License-Identifier: LGPL-2.1-or-later
//! ROOT v6-42-02, math/minuit2/test/testMinuit2.cxx,
//! `AnalyticalHessianLimitTransformation`. Same observations, start and step.

use super::internal_hessian;
use crate::gradient::AnalyticalGradientCalculator;
use crate::minimum::parameters::MinimumParameters;
use crate::{FCN, FCNGradient, MinuitParameter, MnUserTransformation};
use nalgebra::DVector;

const OBSERVATIONS: [f64; 31] = [
    0.001_467_782_589_148_255_3,
    0.181_880_133_787_855_22,
    0.329_925_583_562_123_37,
    0.450_415_531_883_953_67,
    0.547_946_019_215_191_9,
    0.631_951_120_244_760_2,
    0.698_536_334_491_063_2,
    0.752_864_908_038_596_6,
    0.798_161_697_736_564_2,
    0.833_319_491_550_314_8,
    0.866_168_636_248_962_3,
    0.781_749_229_060_996_1,
    0.708_182_680_462_337_3,
    0.642_714_249_057_450_1,
    0.578_988_305_908_607_2,
    0.524_259_586_365_112_8,
    0.474_598_456_735_119_9,
    0.430_809_727_730_167,
    0.388_349_966_551_539_47,
    0.351_788_615_106_585_2,
    0.319_251_501_665_782,
    0.287_324_046_600_339_3,
    0.262_526_345_882_359_24,
    0.235_407_722_398_578_96,
    0.212_669_278_962_626_63,
    0.193_940_388_745_204_33,
    0.174_467_753_990_996_32,
    0.158_416_191_328_829_9,
    0.144_788_620_984_946_58,
    0.131_113_859_205_447_55,
    0.115_646_806_418_765_9,
];

struct Kinetics {
    full_hessian: bool,
}

#[derive(Default)]
struct Derivatives {
    value: f64,
    gradient: [f64; 2],
    hessian: [f64; 3],
}

// Both phases are a difference of exponentials. The first rate acts for at
// most 100 time units, the second for the full time t.
fn evaluate(ka: f64, kd: f64) -> Derivatives {
    let mut result = Derivatives::default();
    for (time, observed) in (0..=300).step_by(10).zip(OBSERVATIONS) {
        let t = f64::from(time);
        let duration = t.min(100.0);
        let decay = t - duration;
        let u = (-kd * decay).exp();
        let v = (-ka * duration - kd * t).exp();
        let residual = u - v - observed;
        let binding_slope = duration * v;
        let decay_slope = t * v - decay * u;
        // The observations have standard deviation 0.001.
        result.value += 1e6 * residual * residual;
        result.gradient[0] += 2e6 * residual * binding_slope;
        result.gradient[1] += 2e6 * residual * decay_slope;
        result.hessian[0] +=
            2e6 * (binding_slope * binding_slope - residual * duration * binding_slope);
        result.hessian[1] += 2e6 * (binding_slope * decay_slope - residual * t * binding_slope);
        result.hessian[2] +=
            2e6 * (decay_slope * decay_slope + residual * (decay * decay * u - t * t * v));
    }
    result
}

impl FCN for Kinetics {
    fn value(&self, p: &[f64]) -> f64 {
        evaluate(p[0], p[1]).value
    }

    fn has_gradient(&self) -> bool {
        true
    }

    fn has_g2(&self) -> bool {
        !self.full_hessian
    }

    fn g2(&self, p: &[f64]) -> Vec<f64> {
        let [aa, _, bb] = evaluate(p[0], p[1]).hessian;
        vec![aa, bb]
    }

    fn has_hessian(&self) -> bool {
        self.full_hessian
    }

    fn hessian(&self, p: &[f64]) -> Vec<f64> {
        evaluate(p[0], p[1]).hessian.to_vec()
    }
}

impl FCNGradient for Kinetics {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        evaluate(p[0], p[1]).gradient.to_vec()
    }
}

#[test]
fn analytical_hessian_limit_transformation() {
    let trafo = MnUserTransformation::new(vec![
        MinuitParameter::with_lower_limit(0, "ka", 1e-7, 1e-8, 0.0),
        MinuitParameter::with_lower_limit(1, "kd", 1e-7, 1e-8, 0.0),
    ]);
    let point = DVector::from_fn(2, |i, _| trafo.ext2int(i, 1e-7));
    let full = Kinetics { full_hessian: true };
    let diagonal = Kinetics {
        full_hessian: false,
    };
    let gradient = |f: &Kinetics, q| {
        AnalyticalGradientCalculator::compute(f, &trafo, &MinimumParameters::new(q, 0.0))
    };
    let hessian = internal_hessian(&full, &trafo, &point, &gradient(&full, point.clone()))
        .expect("the Hessian must be finite before any repair");
    let g2 = gradient(&diagonal, point.clone());
    // ROOT uses this central difference and a relative bound for derivatives
    // spanning several orders of magnitude. Dropping the gradient term gives
    // a relative error near one at this start.
    for j in 0..2 {
        let mut q = point.clone();
        q[j] += 1e-6;
        let plus = gradient(&full, q.clone());
        q[j] = point[j] - 1e-6;
        let minus = gradient(&full, q);
        for i in 0..2 {
            let fd = (plus.grad()[i] - minus.grad()[i]) / 2e-6;
            let tolerance = 1e-3 * fd.abs().max(1.0);
            assert!((hessian[(i, j)] - fd).abs() <= tolerance, "H({i}, {j})");
            if i == j {
                assert!((g2.g2()[i] - fd).abs() <= tolerance, "G2({i})");
            }
        }
    }
}
