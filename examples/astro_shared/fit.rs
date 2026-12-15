// SPDX-License-Identifier: LGPL-2.1-or-later
//! Native reference fits for the astronomy cases.

use std::cell::{Cell, RefCell};
use std::fs;
use std::path::Path;

use minuit2::migrad::seed::MigradSeedGenerator;
use minuit2::mn_fcn::MnFcn;
use minuit2::{
    FCN, FunctionMinimum, MnContours, MnHesse, MnMigrad, MnMinos, MnStrategy, MnUserParameters,
};
use serde_json::{Value, json};

use crate::astro_shared::{Case, Datum};

struct ChiSquared {
    case: Case,
    data: Vec<Datum>,
    calls: Cell<usize>,
    fixed: Vec<bool>,
    trace: RefCell<Vec<Vec<f64>>>,
}

impl FCN for ChiSquared {
    fn value(&self, parameters: &[f64]) -> f64 {
        self.calls.set(self.calls.get() + 1);
        let value = self.data.iter().fold(0.0, |sum, datum| {
            let residual = (datum.y - self.case.predict(parameters, datum)) / datum.sigma;
            sum + residual * residual
        });
        let mut entry = vec![value];
        entry.extend_from_slice(parameters);
        self.trace.borrow_mut().push(entry);
        if value.is_finite() { value } else { 1e30 }
    }
}

/// One parameter of a case: name, MIGRAD start, start step, limits.
/// The independent iminuit check (`scripts/astro/check_iminuit.py`) uses the
/// same starts, steps and limits, so both fits see the same problem.
struct ParamSpec {
    name: &'static str,
    start: f64,
    step: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    konst: bool,
}

fn specs(case: Case) -> Vec<ParamSpec> {
    let s = |name, start, step, lower, upper| ParamSpec {
        name,
        start,
        step,
        lower,
        upper,
        konst: false,
    };
    let c = |name, start| ParamSpec {
        name,
        start,
        step: 0.1,
        lower: None,
        upper: None,
        konst: true,
    };
    match case {
        Case::Blazar => vec![
            s("amplitude", 3.0, 0.3, Some(0.0), None),
            s("index", 2.2, 0.1, Some(0.5), Some(5.0)),
            s("curvature", 0.0, 0.02, Some(-0.5), Some(0.5)),
            s("inverse_cutoff", 0.0, 0.01, Some(-0.5), Some(0.5)),
        ],
        Case::Transit => vec![
            s("radius_ratio", 0.1, 0.005, Some(0.01), Some(0.2)),
            s("impact_parameter", 0.3, 0.05, Some(0.0), Some(1.0)),
            s("a_over_r", 3.5, 0.2, Some(1.0), Some(8.0)),
            s("baseline", 0.0, 0.0001, None, None),
        ],
        Case::Rotation => vec![
            s("mass_to_light", 0.5, 0.1, Some(0.0), Some(2.0)),
            s("halo_density_1e7", 1.0, 0.1, Some(0.01), None),
            s("halo_scale_kpc", 4.0, 0.3, Some(0.1), None),
        ],
        Case::Supernova => vec![
            s("omega_m", 0.3, 0.02, Some(0.05), Some(0.95)),
            s("w", -1.0, 0.05, Some(-2.0), Some(-0.2)),
            s("absolute_magnitude", -19.3, 0.02, None, None),
        ],
        Case::RadialVelocity => vec![
            s("period_days", 4.23, 0.01, Some(3.5), Some(5.0)),
            s("amplitude_m_s", 55.0, 2.0, Some(0.0), None),
            c("eccentricity", 0.0),
            c("omega_rad", 0.0),
            s("mean_anomaly_rad", 0.0, 0.1, None, None),
            s("zero_point_m_s", 0.0, 2.0, None, None),
            s("hires_offset_m_s", 0.0, 2.0, None, None),
        ],
    }
}

fn add_migrad(fit: MnMigrad, spec: &ParamSpec, value: f64, force_const: bool) -> MnMigrad {
    if spec.konst || force_const {
        fit.add_const(spec.name, value)
    } else if let (Some(lower), Some(upper)) = (spec.lower, spec.upper) {
        fit.add_limited(spec.name, value, spec.step, lower, upper)
    } else if let Some(lower) = spec.lower {
        fit.add_lower_limited(spec.name, value, spec.step, lower)
    } else if let Some(upper) = spec.upper {
        fit.add_upper_limited(spec.name, value, spec.step, upper)
    } else {
        fit.add(spec.name, value, spec.step)
    }
}

fn add_user(params: &mut MnUserParameters, spec: &ParamSpec, value: f64, force_const: bool) {
    if spec.konst || force_const {
        params.add_const(spec.name, value);
    } else if let (Some(lower), Some(upper)) = (spec.lower, spec.upper) {
        params.add_limited(spec.name, value, spec.step, lower, upper);
    } else if let Some(lower) = spec.lower {
        params.add_lower_limited(spec.name, value, spec.step, lower);
    } else if let Some(upper) = spec.upper {
        params.add_upper_limited(spec.name, value, spec.step, upper);
    } else {
        params.add(spec.name, value, spec.step);
    }
}

fn builder(case: Case, values: &[f64], fixed: &[bool], strategy: u32) -> MnMigrad {
    let mut fit = MnMigrad::new();
    for (index, spec) in specs(case).iter().enumerate() {
        fit = add_migrad(fit, spec, values[index], fixed[index]);
    }
    fit.with_strategy(strategy).tolerance(1e-8).max_fcn(20_000)
}

/// HESSE errors at the fitted values, from a fresh strategy-1 seed.
///
/// `MnHesse` starts its finite-difference steps from the saved gradient
/// steps of the state it is given. After two independent MIGRAD runs the
/// minima agree but the saved steps differ, so repeated HESSE calls at an
/// unchanged minimum need not return identical errors. A fresh seed at the
/// same values with the same start steps is the same input state on both
/// sides. This is the controlled comparison the iminuit check uses: it
/// compares its fresh-seed HESSE errors against the `hesse_fresh` values
/// written to the reference JSON, at its error tolerance. The MIGRAD-state
/// HESSE errors are not written, because they depend on the saved steps of
/// that particular run and are not a stable reference value.
fn fresh_errors(fcn: &ChiSquared, case: Case, values: &[f64]) -> Vec<Option<f64>> {
    let spec_list = specs(case);
    let mut params = MnUserParameters::new();
    for (index, (spec, value)) in spec_list.iter().zip(values).enumerate() {
        add_user(&mut params, spec, *value, fcn.fixed[index]);
    }
    let trafo = params.trafo().clone();
    let mn_fcn = MnFcn::new(fcn, &trafo);
    let strategy = MnStrategy::new(1);
    let seed = MigradSeedGenerator::generate(&mn_fcn, &trafo, &strategy);
    let fresh_minimum = FunctionMinimum::new(seed.clone(), vec![seed.state().clone()], 1.0);
    let hesse = MnHesse::new().calculate(fcn, &fresh_minimum);
    let errors = hesse.user_state().errors();
    spec_list
        .iter()
        .enumerate()
        .map(|(index, spec)| (!spec.konst && !fcn.fixed[index]).then(|| errors[index]))
        .collect()
}
/// Effective start, step and limits of one parameter of a fit.
#[allow(dead_code)] // The browser engine reads every field.
pub struct SpecOut {
    pub name: String,
    pub start: f64,
    pub step: f64,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
    pub fixed: bool,
}

/// A completed fit: the reference JSON value plus the browser extras.
#[allow(dead_code)] // The browser engine reads every field; native runs write only `reference`.
pub struct FitResult {
    pub reference: Value,
    pub trace: Vec<Vec<f64>>,
    pub model: Vec<f64>,
    pub data: Vec<[f64; 5]>,
    pub covariance: Option<Vec<Vec<Option<f64>>>>,
    pub specs: Vec<SpecOut>,
}

/// Run one case. `starts`, `fixed` and `strategy` override the defaults in
/// `specs` when given; with `None` starts and flags and strategy 2 the
/// result is the native reference fit.
#[allow(clippy::too_many_lines)] // One straight-line fit pipeline: seed, MIGRAD, HESSE, MINOS, contour.
pub fn compute(
    case: Case,
    starts: Option<&[f64]>,
    fixed: Option<&[bool]>,
    strategy: u32,
) -> Result<FitResult, String> {
    let spec_list = specs(case);
    let starts_used: Vec<f64> = spec_list
        .iter()
        .enumerate()
        .map(|(index, spec)| {
            starts
                .and_then(|values| values.get(index).copied())
                .unwrap_or(spec.start)
        })
        .collect();
    let fixed_used: Vec<bool> = spec_list
        .iter()
        .enumerate()
        .map(|(index, spec)| {
            spec.konst
                || fixed
                    .and_then(|flags| flags.get(index).copied())
                    .unwrap_or(false)
        })
        .collect();
    let fcn = ChiSquared {
        case,
        fixed: fixed_used.clone(),
        data: case.data(),
        calls: Cell::new(0),
        trace: RefCell::new(Vec::new()),
    };
    let minimum = builder(case, &starts_used, &fixed_used, strategy).minimize(&fcn);
    if !minimum.is_valid() {
        return Err(format!(
            "{}: MIGRAD did not converge after {} evaluations (edm {:e}); check the parameter starts and steps in the case spec, or raise the call budget",
            case.name(),
            minimum.nfcn(),
            minimum.edm()
        ));
    }
    let hesse = MnHesse::new().calculate(&fcn, &minimum);
    if !hesse.is_valid() {
        return Err(format!(
            "{}: HESSE failed after {} evaluations (edm {:e}); check the parameter starts and steps in the case spec, or raise the call budget",
            case.name(),
            hesse.nfcn(),
            hesse.edm()
        ));
    }
    let state = hesse.user_state();
    let values: Vec<f64> = (0..state.len())
        .map(|index| state.parameter(index).value())
        .collect();
    let fresh = fresh_errors(&fcn, case, &values);
    let mut parameters = Vec::with_capacity(state.len());
    for (index, fresh_error) in fresh.iter().enumerate() {
        let parameter = state.parameter(index);
        let minos = if parameter.is_const() {
            None
        } else {
            Some(MnMinos::new(&fcn, &hesse).minos(index))
        };
        parameters.push(json!({
            "name": parameter.name(),
            "value": parameter.value(),
            "hesse_fresh": fresh_error,
            "minos_lower": minos.as_ref().map(minuit2::minos::MinosError::lower_error),
            "minos_upper": minos.as_ref().map(minuit2::minos::MinosError::upper_error),
            "minos_valid": minos.as_ref().is_some_and(minuit2::minos::MinosError::is_valid),
        }));
    }
    let contour_axes = match case {
        Case::Transit => (1, 2),
        Case::Rotation => (0, 2),
        Case::Blazar | Case::Supernova | Case::RadialVelocity => (0, 1),
    };
    let contour = MnContours::new(&fcn, &hesse).points(contour_axes.0, contour_axes.1, 8);
    let reference = json!({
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
    let model: Vec<f64> = fcn
        .data
        .iter()
        .map(|datum| case.predict(&values, datum))
        .collect();
    let data: Vec<[f64; 5]> = fcn
        .data
        .iter()
        .map(|datum| {
            [
                datum.x,
                datum.y,
                datum.sigma,
                datum.extra[0],
                datum.extra[1],
            ]
        })
        .collect();
    let specs: Vec<SpecOut> = spec_list
        .iter()
        .enumerate()
        .map(|(index, spec)| SpecOut {
            name: spec.name.to_string(),
            start: starts_used[index],
            step: spec.step,
            lower: spec.lower,
            upper: spec.upper,
            fixed: fixed_used[index],
        })
        .collect();
    let variable: Vec<usize> = (0..values.len())
        .filter(|index| !fixed_used[*index])
        .collect();
    let covariance = state.covariance().map(|cov| {
        let mut matrix = vec![vec![None; values.len()]; values.len()];
        for (row, main_index) in variable.iter().enumerate() {
            for (col, other_index) in variable.iter().enumerate() {
                matrix[*main_index][*other_index] = Some(cov.get(row, col));
            }
        }
        matrix
    });
    let trace = std::mem::take(&mut *fcn.trace.borrow_mut());
    Ok(FitResult {
        reference,
        trace,
        model,
        data,
        covariance,
        specs,
    })
}

pub fn run(case: Case) -> Result<(), Box<dyn std::error::Error>> {
    let result = compute(case, None, None, 2)?;
    let output = format!("examples/data/astro/{}/reference.json", case.name());
    fs::write(
        Path::new(&output),
        serde_json::to_string_pretty(&result.reference)? + "\n",
    )?;
    println!(
        "{}: {} points, chi2={:.4}, {} evaluations, {} contour points",
        case.name(),
        result.data.len(),
        result.reference["chi2"].as_f64().unwrap_or(0.0),
        result.reference["nfcn_total"].as_u64().unwrap_or(0),
        result.reference["contour"].as_array().map_or(0, Vec::len),
    );
    Ok(())
}
