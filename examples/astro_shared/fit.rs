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

/// Chi-square where the model has no finite value.
const PENALTY: f64 = 1e30;

struct ChiSquared {
    case: Case,
    data: Vec<Datum>,
    calls: Cell<usize>,
    fixed: Vec<bool>,
    trace: RefCell<Vec<Vec<f64>>>,
    record_trace: bool,
}

impl ChiSquared {
    /// The chi-square itself, without the penalty and without counting a call.
    fn chi_square(&self, parameters: &[f64]) -> f64 {
        self.data.iter().fold(0.0, |sum, datum| {
            let residual = (datum.y - self.case.predict(parameters, datum)) / datum.sigma;
            sum + residual * residual
        })
    }
}

impl FCN for ChiSquared {
    fn value(&self, parameters: &[f64]) -> f64 {
        self.calls.set(self.calls.get() + 1);
        let value = self.chi_square(parameters);
        if self.record_trace {
            let mut entry = vec![value];
            entry.extend_from_slice(parameters);
            self.trace.borrow_mut().push(entry);
        }
        if value.is_finite() { value } else { PENALTY }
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
            s("radius_ratio", 0.097, 0.005, Some(0.01), Some(0.2)),
            s("impact_parameter", 0.33, 0.05, Some(0.0), Some(1.0)),
            s("a_over_r", 3.55, 0.2, Some(1.0), Some(8.0)),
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
            ParamSpec {
                name: "eccentricity",
                start: 0.0,
                step: 0.02,
                lower: Some(0.0),
                upper: Some(0.9),
                konst: true,
            },
            c("omega_rad", 0.0),
            s("mean_anomaly_rad", 0.0, 0.1, None, None),
            s("zero_point_m_s", 0.0, 2.0, None, None),
            s("hires_offset_m_s", 0.0, 2.0, None, None),
        ],
    }
}

fn add_migrad(fit: MnMigrad, spec: &ParamSpec, value: f64, force_const: bool) -> MnMigrad {
    if force_const {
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
    if force_const {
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

/// Call limit of one fit.
const MAX_CALLS: usize = 20_000;

fn builder(case: Case, values: &[f64], fixed: &[bool], strategy: u32) -> MnMigrad {
    let mut fit = MnMigrad::new();
    for (index, spec) in specs(case).iter().enumerate() {
        fit = add_migrad(fit, spec, values[index], fixed[index]);
    }
    fit.with_strategy(strategy)
        .tolerance(1e-8)
        .max_fcn(MAX_CALLS)
}

/// Minimize. If the EDM stays above its limit, go on from there with a wider limit.
///
/// The tolerance of `builder` is below the rounding noise of chi-squared, so
/// MIGRAD can stop at the minimum with an EDM just above the limit. It can also
/// stop far from the minimum, and then the second run is a new start from there.
/// The second run has the tolerance 1e-5, which is still 10,000 times tighter
/// than the default. A fit that is valid at once has one run. The second value
/// is the number of calls of the first run if there are two.
fn minimize(
    case: Case,
    starts: &[f64],
    fixed: &[bool],
    strategy: u32,
    fcn: &ChiSquared,
) -> (FunctionMinimum, usize) {
    let first = builder(case, starts, fixed, strategy).minimize(fcn);
    if first.is_valid() || !first.is_above_max_edm() {
        return (first, 0);
    }
    let values = fitted_values(&first, starts.len());
    let second = builder(case, &values, fixed, strategy)
        .tolerance(1e-5)
        .minimize(fcn);
    (second, first.nfcn())
}

/// HESSE at a minimum. Its call limit counts the MIGRAD calls too, and the
/// default leaves nothing after a long way to the minimum.
fn hesse_of(fcn: &ChiSquared, minimum: &FunctionMinimum) -> FunctionMinimum {
    MnHesse::new()
        .with_max_calls(MAX_CALLS)
        .calculate(fcn, minimum)
}

fn fitted_values(minimum: &FunctionMinimum, count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| minimum.user_state().parameter(index).value())
        .collect()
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
    if !hesse.is_valid() {
        return vec![None; spec_list.len()];
    }
    let errors = hesse.user_state().errors();
    spec_list
        .iter()
        .enumerate()
        .map(|(index, _spec)| (!fcn.fixed[index]).then(|| errors[index]))
        .collect()
}
/// Effective start, step and limits of one parameter of a fit.
pub(crate) struct SpecOut {
    pub(crate) name: String,
    pub(crate) start: f64,
    pub(crate) step: f64,
    pub(crate) lower: Option<f64>,
    pub(crate) upper: Option<f64>,
    pub(crate) fixed: bool,
}

/// A completed fit: the reference JSON value plus the browser extras.
pub(crate) struct FitResult {
    pub(crate) reference: Value,
    pub(crate) trace: Vec<Vec<f64>>,
    pub(crate) model: Vec<f64>,
    pub(crate) data: Vec<[f64; 5]>,
    pub(crate) covariance: Option<Vec<Vec<Option<f64>>>>,
    /// HESSE error of each parameter at the minimum, `None` for a fixed one.
    /// Near a limit it differs from the square root of the covariance.
    pub(crate) errors: Vec<Option<f64>>,
    pub(crate) specs: Vec<SpecOut>,
    /// The fit needed the second run of `minimize`, with the wider EDM limit.
    pub(crate) wider_limit: bool,
}

/// Run one case. `starts`, `fixed` and `strategy` override the defaults in
/// `specs` when given; with `None` starts and flags and strategy 2 the
/// result is the native reference fit. `record_trace` keeps each evaluation
/// for the browser. The native writer leaves it false.
#[expect(
    clippy::too_many_lines,
    reason = "one straight-line fit pipeline: seed, MIGRAD, HESSE, MINOS, contour"
)]
pub(crate) fn compute(
    case: Case,
    starts: Option<&[f64]>,
    fixed: Option<&[bool]>,
    strategy: u32,
    record_trace: bool,
) -> Result<FitResult, String> {
    let spec_list = specs(case);
    if let Some(values) = starts.filter(|values| values.len() != spec_list.len()) {
        return Err(format!(
            "{}: start vector length is {}, expected {}",
            case.name(),
            values.len(),
            spec_list.len()
        ));
    }
    if let Some(index) = starts.and_then(|values| values.iter().position(|v| !v.is_finite())) {
        return Err(format!(
            "{}: the start value of {} is not a finite number",
            case.name(),
            spec_list[index].name
        ));
    }
    if let Some(flags) = fixed.filter(|flags| flags.len() != spec_list.len()) {
        return Err(format!(
            "{}: fixed-flag length is {}, expected {}",
            case.name(),
            flags.len(),
            spec_list.len()
        ));
    }
    let starts_used: Vec<f64> = spec_list
        .iter()
        .enumerate()
        .map(|(index, spec)| starts.map_or(spec.start, |values| values[index]))
        .collect();
    let fixed_used: Vec<bool> = spec_list
        .iter()
        .enumerate()
        .map(|(index, spec)| fixed.map_or(spec.konst, |flags| flags[index]))
        .collect();
    let fcn = ChiSquared {
        case,
        fixed: fixed_used.clone(),
        data: case.data()?,
        calls: Cell::new(0),
        trace: RefCell::new(Vec::new()),
        record_trace,
    };
    // MIGRAD stops at an EDM of about 1e-8 for any smaller tolerance. The
    // error of mass_to_light is 68 percent of its value, so that stop leaves
    // more than the 1e-6 relative that the iminuit check allows. A second pass
    // gives the rotation curve its last digits.
    let (mut minimum, mut earlier_calls) =
        minimize(case, &starts_used, &fixed_used, strategy, &fcn);
    let mut wider_limit = earlier_calls > 0;
    if matches!(case, Case::Rotation) && minimum.is_valid() {
        earlier_calls += minimum.nfcn();
        let values = fitted_values(&minimum, spec_list.len());
        let (second, calls) = minimize(case, &values, &fixed_used, strategy, &fcn);
        minimum = second;
        earlier_calls += calls;
        wider_limit |= calls > 0;
    }
    if !minimum.is_valid() {
        return Err(format!(
            "{}: MIGRAD did not converge after {} evaluations (edm {:e}); try start values closer to the data",
            case.name(),
            earlier_calls + minimum.nfcn(),
            minimum.edm()
        ));
    }
    // The penalty itself is finite, so the check needs the chi-square without it.
    let fitted = fitted_values(&minimum, spec_list.len());
    if !fcn.chi_square(&fitted).is_finite() {
        return Err(format!(
            "{}: the model has no finite value at these parameters; change the start values or the fixed values",
            case.name()
        ));
    }
    let hesse = hesse_of(&fcn, &minimum);
    if !hesse.is_valid() {
        return Err(format!(
            "{}: HESSE failed after {} evaluations (edm {:e}); try start values closer to the data",
            case.name(),
            hesse.nfcn(),
            hesse.edm()
        ));
    }
    let state = hesse.user_state();
    let errors = (0..state.len())
        .map(|index| (!fixed_used[index]).then(|| state.parameter(index).error()))
        .collect();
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
        "nfcn_migrad_hesse": earlier_calls + hesse.nfcn(),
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
        errors,
        specs,
        wider_limit,
    })
}

/// Write the reference JSON of one case and a summary.
#[expect(
    clippy::print_stdout,
    reason = "the example reports its result to the user"
)]
pub(crate) fn run(case: Case) -> Result<(), Box<dyn std::error::Error>> {
    let result = compute(case, None, None, 2, false)?;
    // A missing error in the reference would switch off its comparison in the browser.
    let parameters = result.reference["parameters"].as_array();
    for (parameter, spec) in parameters.into_iter().flatten().zip(&result.specs) {
        if !spec.fixed && parameter["hesse_fresh"].is_null() {
            return Err(format!(
                "{}: a fresh HESSE run gives no error for {}, so the reference file stays as it is; find out why HESSE fails there, then run the example again",
                case.name(),
                spec.name
            )
            .into());
        }
    }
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

/// One scan point: x, the profile (none if the refit fails or finds a better fit) and
/// the slice.
type ScanPoint = (f64, Option<f64>, Option<f64>);

/// The delta-chi2 of a point, or none if it lies below the shown fit.
///
/// A point below shows that the fit is not the minimum. Such a point has no place on
/// a curve. Rounding stays far below 0.01.
fn above_fit(height: f64) -> Option<f64> {
    (height > -0.01).then(|| height.max(0.0))
}

/// Add scan points where straight lines between the points miss the profile.
///
/// Each round halves the interval with the largest estimated gap, until every
/// gap is below 0.05 in delta-chi2 or 24 points are added. Only the drawn part
/// of the chart counts, up to a delta-chi2 of 9.5. A bend, such as another
/// parameter that reaches its limit, gets most of the points.
fn refine_profile(points: &mut Vec<ScanPoint>, mut scan: impl FnMut(f64) -> ScanPoint) {
    const LARGEST_GAP: f64 = 0.05;
    const DRAWN: f64 = 9.5;
    for _ in 0..24 {
        // The change of slope at a point, over the width of the interval
        // beside it, bounds the gap in that interval for a smooth curve.
        let mut worst = (LARGEST_GAP, None);
        for (middle, three) in points.windows(3).enumerate() {
            let (Some(y0), Some(y1), Some(y2)) = (three[0].1, three[1].1, three[2].1) else {
                continue;
            };
            let (left, right) = (three[1].0 - three[0].0, three[2].0 - three[1].0);
            let bend = ((y2 - y1) / right - (y1 - y0) / left).abs() / 4.0;
            for (index, width, lowest) in
                [(middle, left, y0.min(y1)), (middle + 1, right, y1.min(y2))]
            {
                let gap = bend * width * width / (left + right);
                if lowest < DRAWN && gap > worst.0 {
                    worst = (gap, Some(index));
                }
            }
        }
        let (_, Some(index)) = worst else {
            return;
        };
        let x = f64::midpoint(points[index].0, points[index + 1].0);
        points.insert(index + 1, scan(x));
    }
}

/// Evaluate the 1D profiled and conditional delta-chi2 around `values` for `param_index`.
pub(crate) fn profile_1d(
    case: Case,
    values: &[f64],
    fixed: &[bool],
    param_index: usize,
    lo: f64,
    hi: f64,
    n_points: usize,
) -> Result<Value, String> {
    let spec_list = specs(case);
    if param_index >= spec_list.len() {
        return Err(format!("parameter index {param_index} out of range"));
    }
    if values.len() != spec_list.len() || fixed.len() != spec_list.len() {
        return Err("parameter vector length mismatch".to_string());
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err("a parameter value is not a finite number".to_string());
    }
    if n_points < 5 {
        return Err("n_points must be at least 5".to_string());
    }
    let spec = &spec_list[param_index];
    if fixed[param_index] {
        return Err(format!("parameter {} is fixed", spec.name));
    }
    if !lo.is_finite() || !hi.is_finite() {
        return Err(format!(
            "invalid profile bounds [{lo}, {hi}]; both must be finite numbers"
        ));
    }
    let eff_lo = spec.lower.map_or(lo, |bound| lo.max(bound + 1e-9));
    let eff_hi = spec.upper.map_or(hi, |bound| hi.min(bound - 1e-9));
    if eff_hi <= eff_lo {
        return Err(format!(
            "invalid profile bounds [{eff_lo}, {eff_hi}]; the lower one must be below the upper one, inside the limits of the parameter"
        ));
    }

    let data = case.data()?;
    let fcn = ChiSquared {
        case,
        fixed: fixed.to_vec(),
        data,
        calls: Cell::new(0),
        trace: RefCell::new(Vec::new()),
        record_trace: false,
    };
    let chi2_min = fcn.value(values);
    // `fixed` is the effective flag. A default-constant parameter is free
    // when the caller clears that flag, the same rule as `add_migrad`.
    let has_other_free = fixed
        .iter()
        .enumerate()
        .any(|(index, flag)| index != param_index && !flag);

    let count = u32::try_from(n_points.min(256)).unwrap_or(256);
    let mut grid = Vec::with_capacity(count as usize);
    for i in 0..count {
        let frac = f64::from(i) / f64::from(count - 1);
        grid.push(eff_lo + frac * (eff_hi - eff_lo));
    }

    let scan = |x: f64| {
        let mut trial = values.to_vec();
        let mut held = fixed.to_vec();
        held[param_index] = true;
        trial[param_index] = x;
        let slice = above_fit(fcn.value(&trial) - chi2_min);
        if !has_other_free {
            return (x, slice, slice);
        }
        let refit_from = |starts: &[f64], tolerance: f64| {
            let mut fit = MnMigrad::new();
            for (index, item) in spec_list.iter().enumerate() {
                fit = add_migrad(fit, item, starts[index], held[index]);
            }
            fit.with_strategy(1)
                .tolerance(tolerance)
                .max_fcn(2_000)
                .minimize(&fcn)
        };
        let mut refit = refit_from(&trial, 1e-4);
        if !refit.is_valid() {
            // Two parameters that hardly differ, such as the period and the mean
            // anomaly, give an EDM of up to about 1e-4 from rounding noise alone.
            // Far from the start, a fit can also stop at the call limit.
            // The second run goes on from there with the default tolerance of ROOT.
            // Its limit is an EDM of 2e-3, far below one pixel of the chart (0.04).
            refit = refit_from(&fitted_values(&refit, trial.len()), 0.1);
        }
        let profile = above_fit(refit.fval() - chi2_min).filter(|_| refit.is_valid());
        (x, profile, slice)
    };
    let mut points: Vec<_> = grid.into_iter().map(scan).collect();
    refine_profile(&mut points, scan);
    let points: Vec<Value> = points
        .into_iter()
        .map(|(x, profile, slice)| json!({ "x": x, "profile": profile, "slice": slice }))
        .collect();
    let mut trial = values.to_vec();

    // The slice needs one model evaluation per point, so it gets a fine grid.
    let mut slice_points = Vec::with_capacity(241);
    for i in 0..=240_u32 {
        let x = eff_lo + f64::from(i) / 240.0 * (eff_hi - eff_lo);
        trial[param_index] = x;
        slice_points.push([Some(x), above_fit(fcn.value(&trial) - chi2_min)]);
    }

    Ok(json!({
        "param_index": param_index,
        "name": spec.name,
        "best": values[param_index],
        "lower_bound": spec.lower,
        "upper_bound": spec.upper,
        "points": points,
        "slice_points": slice_points,
    }))
}

/// Compute a 2D `MnContours` polygon for an arbitrary pair of free parameters.
pub(crate) fn contour_2d(
    case: Case,
    values: &[f64],
    fixed: &[bool],
    strategy: u32,
    axis_x: usize,
    axis_y: usize,
    n_points: usize,
) -> Result<Value, String> {
    let spec_list = specs(case);
    if axis_x >= spec_list.len() || axis_y >= spec_list.len() || axis_x == axis_y {
        return Err("invalid contour axis indices".to_string());
    }
    if values.len() != spec_list.len() || fixed.len() != spec_list.len() {
        return Err("parameter vector length mismatch".to_string());
    }
    let fixed_used = fixed.to_vec();
    if fixed_used[axis_x] || fixed_used[axis_y] {
        return Err("contour axes must both be free parameters".to_string());
    }
    let fcn = ChiSquared {
        case,
        fixed: fixed_used.clone(),
        data: case.data()?,
        calls: Cell::new(0),
        trace: RefCell::new(Vec::new()),
        record_trace: false,
    };
    let (minimum, _) = minimize(case, values, &fixed_used, strategy, &fcn);
    if !minimum.is_valid() {
        return Err(format!(
            "{}: MIGRAD did not converge for contour",
            case.name()
        ));
    }
    let hesse = hesse_of(&fcn, &minimum);
    if !hesse.is_valid() {
        return Err(format!("{}: HESSE failed for contour", case.name()));
    }
    let contour = MnContours::new(&fcn, &hesse)
        .with_strategy(strategy)
        .points(axis_x, axis_y, n_points.clamp(8, 256));
    Ok(json!({
        "axis_x": axis_x,
        "axis_y": axis_y,
        "points": contour,
    }))
}

/// Evaluate the physical model at arbitrary x coordinates for smooth plotting.
///
/// `instrument` is `datum.extra[0]`. Radial velocity uses `1` for the HIRES
/// zero point and `0` for the reference instrument. Other cases ignore it.
///
/// # Errors
///
/// Returns an error when `values` does not match the case parameter count.
pub(crate) fn eval_curve(
    case: Case,
    values: &[f64],
    xs: &[f64],
    instrument: f64,
) -> Result<Vec<f64>, String> {
    let count = specs(case).len();
    if values.len() != count {
        return Err(format!(
            "{}: parameter vector length is {}, expected {count}",
            case.name(),
            values.len()
        ));
    }
    if matches!(case, Case::Rotation) {
        return Err(
            "rotation: the gas and disk speeds exist only at the table radii; use the model values of the fit"
                .to_string(),
        );
    }
    // The model does not hide the planet behind the star, half an orbit away.
    if matches!(case, Case::Transit) && xs.iter().any(|x| x.is_nan() || x.abs() > 0.25) {
        return Err("transit: the model holds for phases from -0.25 to 0.25".to_string());
    }
    Ok(xs
        .iter()
        .map(|&x| {
            case.predict(
                values,
                &Datum {
                    x,
                    y: 0.0,
                    sigma: 1.0,
                    extra: [instrument, 0.0],
                    transit_cadences: Vec::new(),
                },
            )
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::{Case, ChiSquared, compute, eval_curve, profile_1d};
    use crate::astro_shared::transit;
    use minuit2::FCN;
    use std::cell::{Cell, RefCell};

    #[test]
    fn vendored_tables_parse() {
        assert_eq!(Case::Blazar.data().unwrap().len(), 23);
        assert_eq!(Case::Transit.data().unwrap().len(), 160);
        assert_eq!(Case::Rotation.data().unwrap().len(), 12);
        assert_eq!(Case::Supernova.data().unwrap().len(), 80);
        assert_eq!(Case::RadialVelocity.data().unwrap().len(), 27);
    }

    #[test]
    fn trace_records_only_when_requested() {
        let fcn = ChiSquared {
            case: Case::Blazar,
            data: Case::Blazar.data().unwrap(),
            calls: Cell::new(0),
            fixed: vec![false; 4],
            trace: RefCell::new(Vec::new()),
            record_trace: false,
        };
        let parameters = [3.0, 2.2, 0.0, 0.0];
        let _ = fcn.value(&parameters);
        assert!(fcn.trace.borrow().is_empty());
        let recording = ChiSquared {
            record_trace: true,
            trace: RefCell::new(Vec::new()),
            ..fcn
        };
        let _ = recording.value(&parameters);
        assert_eq!(recording.trace.borrow().len(), 1);
    }

    #[test]
    fn hires_curve_differs_by_the_offset() {
        let values = [4.23, 55.0, 0.0, 0.0, 0.0, 1.0, -7.9];
        let apf = eval_curve(Case::RadialVelocity, &values, &[1_000.0], 0.0).unwrap();
        let hires = eval_curve(Case::RadialVelocity, &values, &[1_000.0], 1.0).unwrap();
        // Rounding of a sum of terms up to 55 m/s is below 1e-13.
        assert!((hires[0] - apf[0] - values[6]).abs() < 1e-12);
    }

    #[test]
    fn curves_outside_the_model_are_refused() {
        let transit = [0.097, 0.33, 3.55, 0.0];
        assert!(eval_curve(Case::Transit, &transit, &[0.09], 0.0).is_ok());
        assert!(eval_curve(Case::Transit, &transit, &[0.5], 0.0).is_err());
        assert!(eval_curve(Case::Rotation, &[0.5, 1.0, 4.0], &[1.0], 0.0).is_err());
    }

    // Zero tolerance: without covered light, the radius of the planet is in no term.
    #[test]
    fn a_planet_behind_the_star_covers_no_light() {
        let flux = |radius_ratio, phase| transit(&[radius_ratio, 0.33, 3.55, 0.0], phase);
        for phase in [0.45, 0.5, 0.55] {
            assert_eq!(flux(0.097, phase).to_bits(), flux(0.0, phase).to_bits());
        }
        // In front, it covers about the square of its radius, 0.0094. Limb darkening adds a little.
        let dip = flux(0.0, 0.0) - flux(0.097, 0.0);
        assert!((0.009..0.012).contains(&dip), "{dip}");
    }

    // The fit error is not the root of the covariance near a limit. ROOT and
    // iminuit report the fit error.
    #[test]
    fn errors_are_those_of_the_fit() {
        let fit = compute(Case::Supernova, None, None, 2, false).unwrap();
        let error = fit.errors[0].unwrap();
        let root = fit.covariance.unwrap()[0][0].unwrap().sqrt();
        // The two differ by 1.6 percent here, and the bounds allow 0.3 percent around it.
        assert!((1.013..1.019).contains(&(root / error)), "{root} {error}");
        let fixed = compute(Case::RadialVelocity, None, None, 2, false).unwrap();
        assert!(fixed.errors[2].is_none());
    }

    // Independent value: central second differences of chi-square at the
    // minimum give a period error of 5.672e-5 days.
    #[test]
    fn covariance_gives_the_51_peg_period_error() {
        let fit = compute(Case::RadialVelocity, None, None, 2, false).unwrap();
        let variance = fit.covariance.unwrap()[0][0].unwrap();
        // The differences are good to about 1 percent. The old wrong error was 21 percent off.
        assert!((variance.sqrt() / 5.672e-5 - 1.0).abs() < 0.01);
    }

    #[test]
    fn profile_carries_a_fine_slice_over_the_same_range() {
        let values = [3.457, 2.21, 0.058, 0.143];
        let profile = profile_1d(Case::Blazar, &values, &[false; 4], 1, 2.1, 2.3, 5).unwrap();
        let slice = profile["slice_points"].as_array().unwrap();
        let points = profile["points"].as_array().unwrap();
        assert_eq!(slice.len(), 241);
        for part in 0..5 {
            let x = slice[part * 60][0].as_f64().unwrap();
            let point = points.iter().find(|p| p["x"].as_f64() == Some(x)).unwrap();
            assert!(point["slice"].is_f64());
            assert_eq!(slice[part * 60][1], point["slice"]);
        }
    }

    // The profile of w bends where omega_m reaches its lower limit. The line
    // through the scan points must follow a scan with 241 points there.
    #[test]
    fn supernova_w_profile_line_follows_the_curve_at_the_bend() {
        let fit = compute(Case::Supernova, None, None, 2, false).unwrap();
        let values: Vec<f64> = fit.reference["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["value"].as_f64().unwrap())
            .collect();
        let line = |count: usize| -> Vec<(f64, f64)> {
            let free = [false; 3];
            let scan = profile_1d(Case::Supernova, &values, &free, 1, -0.7, -0.5, count);
            scan.unwrap()["points"]
                .as_array()
                .unwrap()
                .iter()
                .map(|p| (p["x"].as_f64().unwrap(), p["profile"].as_f64().unwrap()))
                .collect()
        };
        let drawn = line(7);
        for (x, exact) in line(241) {
            let index = drawn
                .partition_point(|p| p.0 <= x)
                .clamp(1, drawn.len() - 1);
            let (a, b) = (drawn[index - 1], drawn[index]);
            let shown = a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0);
            if exact < 9.0 {
                // `refine_profile` aims at gaps below 0.05. Its estimate is rough, so allow twice that.
                assert!((shown - exact).abs() < 0.1, "{x}: {shown} {exact}");
            }
        }
    }

    fn profile_heights(starts: [f64; 7], fixed: [bool; 7], index: usize) -> Vec<Option<f64>> {
        let case = Case::RadialVelocity;
        let fit = compute(case, Some(&starts), Some(&fixed), 2, false).unwrap();
        let param = &fit.reference["parameters"][index];
        let (best, sigma) = (
            param["value"].as_f64().unwrap(),
            param["hesse_fresh"].as_f64().unwrap(),
        );
        let values: Vec<f64> = fit.reference["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p["value"].as_f64().unwrap())
            .collect();
        let (low, high) = (best - 2.7 * sigma, best + 2.7 * sigma);
        let scan = profile_1d(case, &values, &fixed, index, low, high, 19).unwrap();
        let points = scan["points"].as_array().unwrap();
        points.iter().map(|p| p["profile"].as_f64()).collect()
    }

    #[test]
    fn a_profile_has_no_holes_where_the_edm_is_noisy() {
        // One refit per point leaves 12 of 19 points without a value here.
        let starts = [4.23, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let fixed = [false, true, true, true, false, false, false];
        let heights = profile_heights(starts, fixed, 5);
        assert!(heights.iter().all(Option::is_some), "{heights:?}");
    }

    #[test]
    fn a_profile_leaves_out_points_below_the_shown_fit() {
        // The first value is far from the best one, so each refit finds a better fit.
        let values = [3.0, 2.21, 0.058, 0.143];
        let scan = profile_1d(Case::Blazar, &values, &[false; 4], 1, 2.1, 2.3, 5).unwrap();
        let points = scan["points"].as_array().unwrap();
        assert!(points.iter().all(|p| p["profile"].is_null()), "{points:?}");
    }

    #[test]
    fn a_scan_of_the_only_free_parameter_leaves_out_points_below_the_shown_fit() {
        // The index is far from its best value for these fixed values, which is near 2.21.
        let values = [3.457, 2.4, 0.058, 0.143];
        let fixed = [true, false, true, true];
        let scan = profile_1d(Case::Blazar, &values, &fixed, 1, 2.2, 2.22, 5).unwrap();
        for point in scan["points"].as_array().unwrap() {
            assert!(point["profile"].is_null() && point["slice"].is_null());
        }
        for point in scan["slice_points"].as_array().unwrap() {
            assert!(point[0].is_f64() && point[1].is_null());
        }
    }

    #[test]
    fn a_profile_refuses_bounds_that_are_not_finite() {
        let values = [3.457, 2.21, 0.058, 0.143];
        for (low, high) in [(f64::NAN, 2.3), (2.1, f64::NAN), (f64::NEG_INFINITY, 2.3)] {
            let scan = profile_1d(Case::Blazar, &values, &[false; 4], 1, low, high, 5);
            assert!(scan.unwrap_err().contains("invalid profile bounds"));
        }
    }

    #[test]
    fn a_fit_without_a_finite_model_is_refused() {
        // No ellipse has an eccentricity of 2.
        let starts = [4.23, 55.0, 2.0, 0.0, 0.0, 0.0, 0.0];
        let fit = compute(
            Case::RadialVelocity,
            Some(&starts),
            Some(&[true; 7]),
            2,
            false,
        );
        assert!(fit.err().unwrap().contains("no finite value"));
    }

    #[test]
    fn a_finite_chi_square_above_the_penalty_is_not_refused_as_infinite() {
        // A velocity amplitude of 1e20 m/s gives a chi-square far above 1e30.
        let starts = [4.23, 1e20, 0.0, 0.0, 0.0, 0.0, 0.0];
        let fit = compute(
            Case::RadialVelocity,
            Some(&starts),
            Some(&[true; 7]),
            2,
            false,
        );
        assert!(!fit.err().unwrap_or_default().contains("no finite value"));
    }

    #[test]
    fn a_fit_at_the_minimum_with_a_noisy_edm_is_valid() {
        let best = compute(Case::RadialVelocity, None, None, 2, false).unwrap();
        let chi2 = best.reference["chi2"].as_f64().unwrap();
        // One MIGRAD run from each of these starts ends at the minimum with an EDM above its limit.
        for (index, start) in [(1, 67.375), (4, -0.5), (6, 10.0)] {
            let mut starts = [4.23, 55.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            starts[index] = start;
            let fit = compute(Case::RadialVelocity, Some(&starts), None, 2, false).unwrap();
            // The second run stops at an EDM below 2e-8, far below this limit.
            assert!((fit.reference["chi2"].as_f64().unwrap() - chi2).abs() < 1e-6);
            assert!(fit.wider_limit && !best.wider_limit);
        }
    }

    #[test]
    fn hesse_has_calls_left_after_a_long_migrad() {
        // MIGRAD needs 681 calls from here. The default limit of HESSE is 680 calls in all.
        let starts = [
            5.214_250_734_233_426,
            1.578_117_111_253_373_8,
            -0.015_401_529_755_388,
            -0.023_095_170_937_007_355,
        ];
        let fit = compute(Case::Blazar, Some(&starts), None, 2, false).unwrap();
        // The chi-square of the default fit. Both stop at an EDM far below this limit.
        assert!((fit.reference["chi2"].as_f64().unwrap() - 36.000_572_781).abs() < 1e-6);
    }

    #[test]
    fn short_vectors_fail_before_a_fit() {
        let Err(message) = eval_curve(Case::Blazar, &[1.0], &[1.0], 0.0) else {
            panic!("short curve vector was accepted");
        };
        assert!(message.contains("expected 4"));
        let Err(message) = compute(Case::Blazar, Some(&[1.0]), None, 2, false) else {
            panic!("short start vector was accepted");
        };
        assert!(message.contains("start vector"));
        let all_fixed = [true; 4];
        for bad in [f64::NAN, f64::INFINITY] {
            let starts = [1.0, bad, 1.0, 1.0];
            let Err(message) = compute(Case::Blazar, Some(&starts), Some(&all_fixed), 2, false)
            else {
                panic!("start value {bad} was accepted");
            };
            assert!(message.contains("not a finite number"));
        }
        let Err(message) = compute(Case::Blazar, None, Some(&[true]), 2, false) else {
            panic!("short fixed-flag vector was accepted");
        };
        assert!(message.contains("fixed-flag"));
        let values = [4.23, 55.0, 0.0, 0.0, 0.0, 1.0, -7.9];
        let fixed = [false, false, true, true, false, false, false];
        let Err(message) = profile_1d(Case::RadialVelocity, &values, &fixed, 2, 0.01, 0.2, 5)
        else {
            panic!("fixed eccentricity was profiled");
        };
        assert!(message.contains("eccentricity is fixed"));
        let values = [3.457, f64::NAN, 0.058, 0.143];
        let Err(message) = profile_1d(Case::Blazar, &values, &[false; 4], 1, 2.1, 2.3, 5) else {
            panic!("a profile around NaN was accepted");
        };
        assert!(message.contains("not a finite number"));
    }
}
