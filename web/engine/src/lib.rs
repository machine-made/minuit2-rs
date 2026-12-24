// SPDX-License-Identifier: LGPL-2.1-or-later
//! Browser engine for the astronomy dashboard.
//!
//! The five models and their fits are the same Rust source the native
//! examples run (`examples/astro_shared/`), so a browser fit and a native
//! fit execute identical model code. This crate adds only the
//! WebAssembly boundary: `fit_case` takes a case name, optional parameter
//! starts, optional fixed flags and a MIGRAD strategy, and returns the
//! reference result as a JSON string, extended with the recorded
//! evaluation trace, the fitted model curve, the data table, the
//! parameter specs and the HESSE covariance matrix.
#![forbid(unsafe_code)]

#[path = "../../../examples/astro_shared/mod.rs"]
mod astro_shared;
#[path = "../../../examples/astro_shared/fit.rs"]
#[allow(dead_code)] // `run` writes files; the browser uses `compute`.
mod fit;

use astro_shared::Case;
use js_sys::{Float64Array, Uint8Array};
use serde_json::json;
use wasm_bindgen::prelude::*;

/// The five case names, as a JSON array string.
#[wasm_bindgen]
#[must_use]
pub fn case_names() -> String {
    serde_json::json!([
        Case::Blazar.name(),
        Case::Transit.name(),
        Case::Rotation.name(),
        Case::Supernova.name(),
        Case::RadialVelocity.name(),
    ])
    .to_string()
}

/// SHA-256 of the sources of this engine. `web/build.ts` sets it.
#[wasm_bindgen]
#[must_use]
pub fn source_hash() -> String {
    option_env!("MINUIT2_ENGINE_SOURCE")
        .unwrap_or("unknown")
        .to_string()
}

/// Fit one case and return the result as a JSON string.
///
/// `starts` overrides the default parameter starts when given and has one
/// entry per parameter. `fixed` marks parameters held constant at their
/// start value. The returned JSON carries the native reference fields
/// (`chi2`, `parameters` with `hesse_fresh` and MINOS errors,
/// `contour`, counts) plus `trace` (sampled `[chi2, params...]` per
/// evaluation), `model` (fitted value per data point), `data`
/// (`[x, y, sigma, extra0, extra1]` per point), `specs`,
/// `covariance` (full-size matrix, `null` for fixed parameters) and
/// `errors` (HESSE error per parameter, `null` for fixed parameters).
///
/// # Errors
///
/// Returns a JavaScript error for an unknown case name, a failed fit, or
/// a result that cannot be serialized.
#[wasm_bindgen]
pub fn fit_case(
    name: &str,
    starts: Option<Float64Array>,
    fixed: Option<Uint8Array>,
    strategy: u32,
) -> Result<String, JsValue> {
    let case = parse_case(name)?;
    let starts = starts.map(|values| values.to_vec());
    let fixed: Option<Vec<bool>> =
        fixed.map(|flags| flags.to_vec().iter().map(|flag| *flag != 0).collect());
    let result = fit::compute(case, starts.as_deref(), fixed.as_deref(), strategy, true)
        .map_err(|message| JsValue::from_str(&message))?;
    let mut value = result.reference;
    let stride = result.trace.len().div_ceil(600).max(1);
    let trace: Vec<_> = result
        .trace
        .iter()
        .step_by(stride)
        .map(|entry| json!(entry))
        .collect();
    let specs: Vec<_> = result
        .specs
        .iter()
        .map(|spec| {
            json!({
                "name": spec.name,
                "start": spec.start,
                "step": spec.step,
                "lower": spec.lower,
                "upper": spec.upper,
                "fixed": spec.fixed,
            })
        })
        .collect();
    if let Some(object) = value.as_object_mut() {
        object.insert("trace".to_string(), json!(trace));
        object.insert("model".to_string(), json!(result.model));
        object.insert("data".to_string(), json!(result.data));
        object.insert("covariance".to_string(), json!(result.covariance));
        object.insert("errors".to_string(), json!(result.errors));
        object.insert("specs".to_string(), json!(specs));
    }
    serde_json::to_string(&value).map_err(|error| JsValue::from_str(&error.to_string()))
}

fn parse_case(name: &str) -> Result<Case, JsValue> {
    match name {
        "blazar" => Ok(Case::Blazar),
        "transit" => Ok(Case::Transit),
        "rotation" => Ok(Case::Rotation),
        "supernova" => Ok(Case::Supernova),
        "radial_velocity" => Ok(Case::RadialVelocity),
        other => Err(JsValue::from_str(&format!(
            "unknown case {other}; use blazar, transit, rotation, supernova or radial_velocity"
        ))),
    }
}

/// Evaluate a 1D likelihood profile (`profile` and `slice` delta-chi2) for one parameter.
///
/// # Errors
///
/// Returns a JavaScript error for an unknown case name, invalid parameter index or
/// bounds, or serialization failure.
#[wasm_bindgen]
pub fn profile_param(
    name: &str,
    values: &Float64Array,
    fixed: &Uint8Array,
    param_index: usize,
    lo: f64,
    hi: f64,
    n_points: usize,
) -> Result<String, JsValue> {
    let case = parse_case(name)?;
    let values_vec = values.to_vec();
    let fixed_vec: Vec<bool> = fixed.to_vec().iter().map(|flag| *flag != 0).collect();
    let result = fit::profile_1d(case, &values_vec, &fixed_vec, param_index, lo, hi, n_points)
        .map_err(|message| JsValue::from_str(&message))?;
    serde_json::to_string(&result).map_err(|error| JsValue::from_str(&error.to_string()))
}

/// Compute a 2D `MnContours` confidence curve for any pair of free parameters.
///
/// # Errors
///
/// Returns a JavaScript error if the case is unknown, the axes are fixed/invalid,
/// or the contour fit fails.
#[wasm_bindgen]
pub fn contour_pair(
    name: &str,
    values: &Float64Array,
    fixed: &Uint8Array,
    strategy: u32,
    axis_x: usize,
    axis_y: usize,
    n_points: usize,
) -> Result<String, JsValue> {
    let case = parse_case(name)?;
    let values_vec = values.to_vec();
    let fixed_vec: Vec<bool> = fixed.to_vec().iter().map(|flag| *flag != 0).collect();
    let result = fit::contour_2d(
        case,
        &values_vec,
        &fixed_vec,
        strategy,
        axis_x,
        axis_y,
        n_points,
    )
    .map_err(|message| JsValue::from_str(&message))?;
    serde_json::to_string(&result).map_err(|error| JsValue::from_str(&error.to_string()))
}

/// Evaluate the fitted Rust model across a dense grid of x coordinates.
///
/// `instrument` is the radial-velocity flag in `datum.extra[0]`. Pass `1`
/// for the HIRES zero point and `0` for the reference instrument. Other
/// cases ignore it.
///
/// # Errors
///
/// Returns a JavaScript error if the case name is unknown or `values` has
/// the wrong length, for the rotation curve, and for transit phases beyond
/// a quarter of an orbit.
#[wasm_bindgen]
pub fn model_curve(
    name: &str,
    values: &Float64Array,
    xs: &Float64Array,
    instrument: f64,
) -> Result<Float64Array, JsValue> {
    let case = parse_case(name)?;
    let values_vec = values.to_vec();
    let xs_vec = xs.to_vec();
    let ys = fit::eval_curve(case, &values_vec, &xs_vec, instrument)
        .map_err(|message| JsValue::from_str(&message))?;
    Ok(Float64Array::from(ys.as_slice()))
}
