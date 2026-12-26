// SPDX-License-Identifier: LGPL-2.1-or-later
//! Browser API for Minuit2 with synchronous JavaScript cost functions.
#![forbid(unsafe_code)]

use js_sys::{Array, Float64Array, Function, Object, Reflect};
use minuit2::{
    FCN, FCNGradient, FunctionMinimum, MnContours, MnHesse, MnMigrad, MnMinimize, MnMinos, MnScan,
    MnSimplex,
};
use std::cell::RefCell;
use wasm_bindgen::prelude::*;

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &'static str = r#"
export interface FitResult {
  valid: boolean;
  fval: number;
  edm: number;
  nfcn: number;
  params: Float64Array;
  errors: Float64Array;
  covariance: Float64Array[] | null;
}
export interface MinosResult { valid: boolean; parameter: number; lower: number; upper: number; nfcn: number; }
export interface ContourResult { points: Float64Array[]; xMinosValid: boolean; yMinosValid: boolean; }
"#;

fn put(obj: &Object, key: &str, value: &JsValue) -> Result<(), JsValue> {
    Reflect::set(obj, &key.into(), value).map(|_| ())
}
#[expect(
    clippy::cast_precision_loss,
    reason = "counts stay far below 2^53, so the conversion to a JavaScript number is exact"
)]
fn count(n: usize) -> JsValue {
    JsValue::from_f64(n as f64)
}
fn numbers(values: &[f64]) -> JsValue {
    Float64Array::from(values).into()
}
fn snapshot(min: &FunctionMinimum) -> Result<JsValue, JsValue> {
    let obj = Object::new();
    put(&obj, "valid", &JsValue::from_bool(min.is_valid()))?;
    put(&obj, "fval", &JsValue::from_f64(min.fval()))?;
    put(&obj, "edm", &JsValue::from_f64(min.edm()))?;
    put(&obj, "nfcn", &count(min.nfcn()))?;
    put(&obj, "params", &numbers(&min.params()))?;
    put(&obj, "errors", &numbers(&min.user_state().errors()))?;
    let cov = min.user_state().covariance().map_or(JsValue::NULL, |cov| {
        let rows = Array::new();
        for i in 0..cov.nrow() {
            let row: Vec<_> = (0..cov.nrow()).map(|j| cov.get(i, j)).collect();
            rows.push(&numbers(&row));
        }
        rows.into()
    });
    put(&obj, "covariance", &cov)?;
    Ok(obj.into())
}

/// Build a `Float64Array` from a callback result. The constructor can throw,
/// for example on `[1n, 2n]`, so the exception is returned and not raised
/// through the running Rust frames.
fn to_float64_array(value: &JsValue) -> Result<Float64Array, JsValue> {
    let constructor: Function =
        Reflect::get(&js_sys::global(), &"Float64Array".into())?.dyn_into()?;
    Reflect::construct(&constructor, &Array::of1(value))?.dyn_into()
}

#[derive(Debug)]
struct Objective {
    value: Function,
    gradient: Option<Function>,
    hessian: Option<Function>,
    up: f64,
    failure: RefCell<Option<JsValue>>,
}
impl Objective {
    fn call(&self, f: &Function, p: &[f64]) -> JsValue {
        if self.failure.borrow().is_some() {
            return JsValue::UNDEFINED;
        }
        match f.call1(&JsValue::NULL, &numbers(p)) {
            Ok(v) => v,
            Err(e) => {
                self.failure.borrow_mut().get_or_insert(e);
                JsValue::UNDEFINED
            }
        }
    }
    fn checked_derivatives(&self, result: &JsValue, expected: usize, label: &str) -> Vec<f64> {
        if !result.is_object() {
            if self.failure.borrow().is_none() {
                *self.failure.borrow_mut() = Some(JsValue::from_str(&format!(
                    "{label} must return {expected} numbers"
                )));
            }
            return vec![f64::NAN; expected];
        }
        let values = match to_float64_array(result) {
            Ok(array) => array.to_vec(),
            Err(error) => {
                self.failure.borrow_mut().get_or_insert(error);
                return vec![f64::NAN; expected];
            }
        };
        if values.len() != expected {
            self.failure.borrow_mut().get_or_insert_with(|| {
                JsValue::from_str(&format!(
                    "{label} must return {expected} numbers; got {}",
                    values.len()
                ))
            });
            return vec![f64::NAN; expected];
        }
        values
    }
    fn fail(&self, message: &str) {
        self.failure
            .borrow_mut()
            .get_or_insert_with(|| JsValue::from_str(message));
    }
    fn check(&self) -> Result<(), JsValue> {
        self.failure.borrow_mut().take().map_or(Ok(()), Err)
    }
}
impl FCN for Objective {
    fn value(&self, p: &[f64]) -> f64 {
        // A number, including NaN, is returned as is. Any other type is an error.
        self.call(&self.value, p).as_f64().unwrap_or_else(|| {
            self.fail("cost function must return a number");
            f64::NAN
        })
    }
    fn error_def(&self) -> f64 {
        self.up
    }
    fn has_gradient(&self) -> bool {
        self.hessian.is_some()
    }
    fn has_hessian(&self) -> bool {
        self.hessian.is_some()
    }
    fn hessian(&self, p: &[f64]) -> Vec<f64> {
        let Some(f) = &self.hessian else {
            return Vec::new();
        };
        let expected = p.len() * (p.len() + 1) / 2;
        self.checked_derivatives(&self.call(f, p), expected, "hessian")
    }
}
impl FCNGradient for Objective {
    fn gradient(&self, p: &[f64]) -> Vec<f64> {
        let Some(f) = &self.gradient else {
            return vec![f64::NAN; p.len()];
        };
        self.checked_derivatives(&self.call(f, p), p.len(), "gradient")
    }
}

#[derive(Debug)]
struct Parameter {
    name: String,
    value: f64,
    step: f64,
    lower: Option<f64>,
    upper: Option<f64>,
    fixed: bool,
}

/// A fit whose cost function receives external parameter values as a `Float64Array`.
#[derive(Debug)]
#[wasm_bindgen]
pub struct Fit {
    objective: Objective,
    parameters: Vec<Parameter>,
    strategy: u32,
    tolerance: f64,
    minimum: Option<FunctionMinimum>,
}

#[wasm_bindgen]
impl Fit {
    /// Create a fit; `up` is 1 for chi-square or 0.5 for negative log likelihood.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    #[wasm_bindgen(constructor)]
    pub fn new(value: Function, up: f64, gradient: Option<Function>) -> Result<Fit, JsValue> {
        if !up.is_finite() || up <= 0.0 {
            return Err("up must be positive and finite".into());
        }
        Ok(Self {
            objective: Objective {
                value,
                gradient,
                hessian: None,
                up,
                failure: RefCell::new(None),
            },
            parameters: Vec::new(),
            strategy: 1,
            tolerance: 0.1,
            minimum: None,
        })
    }
    /// Supply a Hessian callback for analytical gradients.
    ///
    /// It returns the lower triangle, row by row, for all parameters. Three parameters give
    /// `[h00, h10, h11, h20, h21, h22]`.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    pub fn set_hessian(&mut self, hessian: Function) -> Result<(), JsValue> {
        if self.objective.gradient.is_none() {
            return Err("a Hessian requires a gradient callback".into());
        }
        self.objective.hessian = Some(hessian);
        self.minimum = None;
        Ok(())
    }
    /// Add one parameter. Omit a bound for an open side.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    pub fn add(
        &mut self,
        name: String,
        value: f64,
        step: f64,
        lower: Option<f64>,
        upper: Option<f64>,
    ) -> Result<(), JsValue> {
        if !value.is_finite()
            || !step.is_finite()
            || step <= 0.0
            || lower.is_some_and(|x| !x.is_finite())
            || upper.is_some_and(|x| !x.is_finite())
            || lower.zip(upper).is_some_and(|(lo, hi)| lo >= hi)
        {
            return Err("invalid parameter value, step, or bounds".into());
        }
        self.parameters.push(Parameter {
            name,
            value,
            step,
            lower,
            upper,
            fixed: false,
        });
        self.minimum = None;
        Ok(())
    }
    /// Fix a parameter by zero-based index.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    pub fn fix(&mut self, index: usize) -> Result<(), JsValue> {
        self.parameters
            .get_mut(index)
            .ok_or_else(|| JsValue::from_str("index out of range"))?
            .fixed = true;
        self.minimum = None;
        Ok(())
    }
    /// Set strategy level (0, 1, or 2).
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    pub fn set_strategy(&mut self, level: u32) -> Result<(), JsValue> {
        if level > 2 {
            return Err("strategy must be 0, 1, or 2".into());
        }
        self.strategy = level;
        self.minimum = None;
        Ok(())
    }
    /// Set relative EDM tolerance.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    pub fn set_tolerance(&mut self, value: f64) -> Result<(), JsValue> {
        if !value.is_finite() || value <= 0.0 {
            return Err("tolerance must be positive and finite".into());
        }
        self.tolerance = value;
        self.minimum = None;
        Ok(())
    }
    /// Run Migrad, saving the minimum for later analysis.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    #[wasm_bindgen(unchecked_return_type = "FitResult")]
    pub fn migrad(&mut self) -> Result<JsValue, JsValue> {
        self.validate()?;
        let mut migrad = MnMigrad::new()
            .with_strategy(self.strategy)
            .tolerance(self.tolerance);
        for p in &self.parameters {
            migrad = match (p.lower, p.upper) {
                (Some(lo), Some(hi)) => migrad.add_limited(&p.name, p.value, p.step, lo, hi),
                (Some(lo), None) => migrad.add_lower_limited(&p.name, p.value, p.step, lo),
                (None, Some(hi)) => migrad.add_upper_limited(&p.name, p.value, p.step, hi),
                (None, None) => migrad.add(&p.name, p.value, p.step),
            };
        }
        for (index, p) in self.parameters.iter().enumerate() {
            if p.fixed {
                migrad = migrad.fix(index);
            }
        }
        let min = if self.objective.gradient.is_some() {
            migrad.minimize_grad(&self.objective)
        } else {
            migrad.minimize(&self.objective)
        };
        self.objective.check()?;
        let result = snapshot(&min)?;
        self.minimum = Some(min);
        Ok(result)
    }
    /// Run Nelder-Mead Simplex and save its minimum.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    #[wasm_bindgen(unchecked_return_type = "FitResult")]
    pub fn simplex(&mut self) -> Result<JsValue, JsValue> {
        self.validate()?;
        let mut solver = MnSimplex::new()
            .with_strategy(self.strategy)
            .tolerance(self.tolerance);
        for p in &self.parameters {
            solver = match (p.lower, p.upper) {
                (Some(lo), Some(hi)) => solver.add_limited(&p.name, p.value, p.step, lo, hi),
                (Some(lo), None) => solver.add_lower_limited(&p.name, p.value, p.step, lo),
                (None, Some(hi)) => solver.add_upper_limited(&p.name, p.value, p.step, hi),
                (None, None) => solver.add(&p.name, p.value, p.step),
            };
        }
        for (index, p) in self.parameters.iter().enumerate() {
            if p.fixed {
                solver = solver.fix(index);
            }
        }
        let min = solver.minimize(&self.objective);
        self.objective.check()?;
        let result = snapshot(&min)?;
        self.minimum = Some(min);
        Ok(result)
    }
    /// Run hybrid Simplex plus Migrad and save its minimum.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    #[wasm_bindgen(unchecked_return_type = "FitResult")]
    pub fn minimize(&mut self) -> Result<JsValue, JsValue> {
        self.validate()?;
        let mut solver = MnMinimize::new()
            .with_strategy(self.strategy)
            .tolerance(self.tolerance);
        for p in &self.parameters {
            solver = match (p.lower, p.upper) {
                (Some(lo), Some(hi)) => solver.add_limited(&p.name, p.value, p.step, lo, hi),
                (Some(lo), None) => solver.add_lower_limited(&p.name, p.value, p.step, lo),
                (None, Some(hi)) => solver.add_upper_limited(&p.name, p.value, p.step, hi),
                (None, None) => solver.add(&p.name, p.value, p.step),
            };
        }
        for (index, p) in self.parameters.iter().enumerate() {
            if p.fixed {
                solver = solver.fix(index);
            }
        }
        let min = solver.minimize(&self.objective);
        self.objective.check()?;
        let result = snapshot(&min)?;
        self.minimum = Some(min);
        Ok(result)
    }
    /// Scan a parameter around the saved minimum.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    #[wasm_bindgen(unchecked_return_type = "Float64Array[]")]
    pub fn scan(
        &self,
        index: usize,
        count: usize,
        low: f64,
        high: f64,
    ) -> Result<JsValue, JsValue> {
        let min = self
            .minimum
            .as_ref()
            .ok_or_else(|| JsValue::from_str("run migrad first"))?;
        self.check_index(index)?;
        // After an error, the rest of the grid has no use.
        let values = MnScan::new(&self.objective, min).scan_while(index, count, low, high, || {
            self.objective.failure.borrow().is_none()
        });
        self.objective.check()?;
        let arr = Array::new();
        for (x, y) in values {
            arr.push(&numbers(&[x, y]));
        }
        Ok(arr.into())
    }
    /// Recalculate errors and covariance.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    #[wasm_bindgen(unchecked_return_type = "FitResult")]
    pub fn hesse(&mut self) -> Result<JsValue, JsValue> {
        let min = self
            .minimum
            .as_ref()
            .ok_or_else(|| JsValue::from_str("run migrad first"))?;
        let result = MnHesse::new()
            .with_strategy(self.strategy)
            .calculate(&self.objective, min);
        self.objective.check()?;
        let output = snapshot(&result)?;
        self.minimum = Some(result);
        Ok(output)
    }
    /// Calculate asymmetric errors for one parameter.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    #[wasm_bindgen(unchecked_return_type = "MinosResult")]
    pub fn minos(&self, index: usize) -> Result<JsValue, JsValue> {
        let min = self
            .minimum
            .as_ref()
            .ok_or_else(|| JsValue::from_str("run migrad first"))?;
        self.check_index(index)?;
        let error = MnMinos::new(&self.objective, min)
            .with_strategy(self.strategy)
            .minos_error(index);
        self.objective.check()?;
        let obj = Object::new();
        put(&obj, "valid", &JsValue::from_bool(error.is_valid()))?;
        put(&obj, "parameter", &count(index))?;
        put(&obj, "lower", &JsValue::from_f64(error.lower_error()))?;
        put(&obj, "upper", &JsValue::from_f64(error.upper_error()))?;
        put(&obj, "nfcn", &count(error.nfcn()))?;
        Ok(obj.into())
    }
    /// Calculate a two-dimensional contour.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    #[wasm_bindgen(unchecked_return_type = "ContourResult")]
    pub fn contours(&self, x: usize, y: usize, count: usize) -> Result<JsValue, JsValue> {
        let min = self
            .minimum
            .as_ref()
            .ok_or_else(|| JsValue::from_str("run migrad first"))?;
        self.check_index(x)?;
        self.check_index(y)?;
        if x == y || count < 4 {
            return Err("use distinct indices and at least four points".into());
        }
        let result = MnContours::new(&self.objective, min)
            .with_strategy(self.strategy)
            .contour(x, y, count);
        self.objective.check()?;
        let obj = Object::new();
        let arr = Array::new();
        for (px, py) in &result.points {
            arr.push(&numbers(&[*px, *py]));
        }
        put(&obj, "points", &arr)?;
        put(
            &obj,
            "xMinosValid",
            &JsValue::from_bool(result.x_minos.is_valid()),
        )?;
        put(
            &obj,
            "yMinosValid",
            &JsValue::from_bool(result.y_minos.is_valid()),
        )?;
        Ok(obj.into())
    }
    /// Read the saved minimum.
    ///
    /// # Errors
    ///
    /// Throws a JavaScript error when an argument is invalid, no minimum exists yet,
    /// or the cost function (or a derivative callback) throws or returns a wrong type.
    #[wasm_bindgen(unchecked_return_type = "FitResult")]
    pub fn result(&self) -> Result<JsValue, JsValue> {
        self.minimum
            .as_ref()
            .ok_or_else(|| JsValue::from_str("run migrad first"))
            .and_then(snapshot)
    }
}
impl Fit {
    fn validate(&self) -> Result<(), JsValue> {
        if self.parameters.is_empty() || self.parameters.iter().all(|p| p.fixed) {
            Err("add at least one free parameter".into())
        } else {
            Ok(())
        }
    }
    fn check_index(&self, index: usize) -> Result<(), JsValue> {
        if self.parameters.get(index).is_some_and(|p| !p.fixed) {
            Ok(())
        } else {
            Err("index is out of range or fixed".into())
        }
    }
}
