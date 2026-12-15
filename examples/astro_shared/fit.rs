// SPDX-License-Identifier: LGPL-2.1-or-later
//! Native reference fits for the astronomy cases.

use std::cell::Cell;
use std::fs;
use std::path::Path;

use minuit2::{FCN, MnContours, MnHesse, MnMigrad, MnMinos};
use serde_json::json;

use crate::astro_shared::{Case, Datum};

struct ChiSquared {
    case: Case,
    data: Vec<Datum>,
    calls: Cell<usize>,
}

impl FCN for ChiSquared {
    fn value(&self, parameters: &[f64]) -> f64 {
        self.calls.set(self.calls.get() + 1);
        let value = self.data.iter().fold(0.0, |sum, datum| {
            let residual = (datum.y - self.case.predict(parameters, datum)) / datum.sigma;
            sum + residual * residual
        });
        if value.is_finite() { value } else { 1e30 }
    }
}

fn builder(case: Case) -> MnMigrad {
    let fit = match case {
        Case::Crab => MnMigrad::new()
            .add_lower_limited("amplitude", 3.0, 0.2, 0.0)
            .add_limited("index", 2.5, 0.1, 0.5, 5.0)
            .add_limited("curvature", 0.0, 0.02, -0.5, 0.5)
            .add_limited("inverse_cutoff", 0.0, 0.01, -0.5, 0.5),
        Case::Transit => MnMigrad::new()
            .add_limited("radius_ratio", 0.1, 0.005, 0.01, 0.2)
            .add_limited("impact_parameter", 0.3, 0.05, 0.0, 1.0)
            .add_limited("a_over_r", 3.5, 0.2, 1.0, 8.0)
            .add("baseline", 0.0, 0.0001),
        Case::Rotation => MnMigrad::new()
            .add_limited("mass_to_light", 0.5, 0.1, 0.0, 2.0)
            .add_lower_limited("halo_density_1e7", 1.0, 0.1, 0.01)
            .add_lower_limited("halo_scale_kpc", 4.0, 0.3, 0.1),
        Case::Supernova => MnMigrad::new()
            .add_limited("omega_m", 0.3, 0.02, 0.05, 0.95)
            .add_limited("w", -1.0, 0.05, -2.0, -0.2)
            .add("absolute_magnitude", -19.3, 0.02),
        Case::RadialVelocity => MnMigrad::new()
            .add_limited("period_days", 4.23, 0.01, 3.5, 5.0)
            .add_lower_limited("amplitude_m_s", 55.0, 2.0, 0.0)
            .add_const("eccentricity", 0.0)
            .add_const("omega_rad", 0.0)
            .add("mean_anomaly_rad", 0.0, 0.1)
            .add("zero_point_m_s", 0.0, 2.0),
    };
    fit.with_strategy(2).tolerance(1e-8).max_fcn(20_000)
}

pub fn run(case: Case) -> Result<(), Box<dyn std::error::Error>> {
    let fcn = ChiSquared {
        case,
        data: case.data(),
        calls: Cell::new(0),
    };
    let minimum = builder(case).minimize(&fcn);
    if !minimum.is_valid() {
        return Err(format!("{}: MIGRAD did not converge", case.name()).into());
    }
    let hesse = MnHesse::new().calculate(&fcn, &minimum);
    if !hesse.is_valid() {
        return Err(format!("{}: HESSE failed", case.name()).into());
    }
    let state = hesse.user_state();
    let mut parameters = Vec::with_capacity(state.len());
    for index in 0..state.len() {
        let parameter = state.parameter(index);
        let minos = if parameter.is_const() {
            None
        } else {
            Some(MnMinos::new(&fcn, &hesse).minos(index))
        };
        parameters.push(json!({
            "name": parameter.name(),
            "value": parameter.value(),
            "hesse": parameter.error(),
            "minos_lower": minos.as_ref().map(minuit2::minos::MinosError::lower_error),
            "minos_upper": minos.as_ref().map(minuit2::minos::MinosError::upper_error),
            "minos_valid": minos.as_ref().is_some_and(minuit2::minos::MinosError::is_valid),
        }));
    }
    let contour_axes = match case {
        Case::Transit => (1, 2),
        Case::Rotation => (0, 2),
        Case::Crab | Case::Supernova | Case::RadialVelocity => (0, 1),
    };
    let contour = MnContours::new(&fcn, &hesse).points(contour_axes.0, contour_axes.1, 8);
    let result = json!({
        "case": case.name(),
        "data_points": fcn.data.len(),
        "chi2": hesse.fval(),
        "edm": hesse.edm(),
        "valid": hesse.is_valid(),
        "nfcn_migrad_hesse": hesse.nfcn(),
        "nfcn_total": fcn.calls.get(),
        "parameters": parameters,
        "contour_axes": [contour_axes.0, contour_axes.1],
        "contour": contour,
    });
    let output = format!("examples/data/astro/{}/reference.json", case.name());
    fs::write(
        Path::new(&output),
        serde_json::to_string_pretty(&result)? + "\n",
    )?;
    println!(
        "{}: {} points, chi2={:.4}, {} evaluations, {} contour points",
        case.name(),
        fcn.data.len(),
        hesse.fval(),
        fcn.calls.get(),
        contour.len()
    );
    Ok(())
}
