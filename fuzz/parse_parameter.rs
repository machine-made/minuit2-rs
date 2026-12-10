//! Fuzz target for MinuitParameter parsing and validation.
//!
//! This fuzzer exercises parameter creation, bounds setting, and state transitions
//! to find edge cases in the parameter handling logic.

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use minuit2::MinuitParameter;

/// Input structure for fuzzing parameter operations.
#[derive(Debug, Arbitrary)]
struct FuzzInput {
    name: String,
    value: f64,
    error: f64,
    lower_limit: Option<f64>,
    upper_limit: Option<f64>,
    is_const: bool,
    fix_after_create: bool,
    release_after_fix: bool,
    set_new_value: Option<f64>,
    set_new_error: Option<f64>,
    set_new_limits: Option<(f64, f64)>,
    remove_limits: bool,
}

fuzz_target!(|input: FuzzInput| {
    // Filter out problematic inputs
    if !input.value.is_finite() || !input.error.is_finite() {
        return;
    }
    if let Some(l) = input.lower_limit {
        if !l.is_finite() {
            return;
        }
    }
    if let Some(u) = input.upper_limit {
        if !u.is_finite() {
            return;
        }
    }
    if let Some(v) = input.set_new_value {
        if !v.is_finite() {
            return;
        }
    }
    if let Some(e) = input.set_new_error {
        if !e.is_finite() {
            return;
        }
    }
    if let Some((l, u)) = input.set_new_limits {
        if !l.is_finite() || !u.is_finite() || l >= u {
            return;
        }
    }

    // Create a parameter
    let mut param = MinuitParameter::new(0, &input.name, input.value, input.error);

    // Apply limits if provided
    if let (Some(l), Some(u)) = (input.lower_limit, input.upper_limit) {
        if l < u {
            param.set_limits(l, u);
        }
    } else if let Some(l) = input.lower_limit {
        param.set_lower_limit(l);
    } else if let Some(u) = input.upper_limit {
        param.set_upper_limit(u);
    }

    // Set const if requested
    if input.is_const {
        param = MinuitParameter::constant(0, &input.name, input.value);
    }

    // Fix after creation
    if input.fix_after_create && !param.is_const() {
        param.fix();
    }

    // Release after fix
    if input.release_after_fix {
        param.release();
    }

    // Set new value/error
    if let Some(v) = input.set_new_value {
        param.set_value(v);
    }
    if let Some(e) = input.set_new_error {
        param.set_error(e);
    }

    // Set new limits
    if let Some((l, u)) = input.set_new_limits {
        param.set_limits(l, u);
    }

    // Remove limits
    if input.remove_limits {
        param.remove_limits();
    }

    // Validate invariants
    assert_eq!(param.number(), 0);
    assert_eq!(param.name(), &input.name);

    // Value and error should be finite if they were set to finite values
    assert!(param.value().is_finite());
    assert!(param.error().is_finite());

    // If const, it should be fixed
    if param.is_const() {
        assert!(param.is_fixed());
    }

    // Limits consistency
    if param.has_lower_limit() {
        assert!(param.lower_limit().is_finite());
    }
    if param.has_upper_limit() {
        assert!(param.upper_limit().is_finite());
    }
    if param.has_limits() {
        assert!(param.has_lower_limit() && param.has_upper_limit());
        assert!(param.lower_limit() < param.upper_limit());
    }
});