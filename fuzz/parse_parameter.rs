// SPDX-License-Identifier: LGPL-2.1-or-later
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
    // Create a parameter
    let mut param = MinuitParameter::new(0, &input.name, input.value, input.error);

    // Track expected state for validation
    let mut expected_value = input.value;
    let mut expected_error = input.error;
    let mut expected_fixed = false;
    let mut expected_const = input.is_const;
    let mut expected_has_lower = false;
    let mut expected_has_upper = false;
    let mut expected_lower = 0.0;
    let mut expected_upper = 0.0;

    // Apply initial limits if provided (skip invalid ones but continue)
    if let (Some(l), Some(u)) = (input.lower_limit, input.upper_limit) {
        if l < u && l.is_finite() && u.is_finite() {
            param.set_limits(l, u);
            expected_has_lower = true;
            expected_has_upper = true;
            expected_lower = l;
            expected_upper = u;
        }
    } else if let Some(l) = input.lower_limit {
        if l.is_finite() {
            param.set_lower_limit(l);
            expected_has_lower = true;
            expected_lower = l;
        }
    } else if let Some(u) = input.upper_limit {
        if u.is_finite() {
            param.set_upper_limit(u);
            expected_has_upper = true;
            expected_upper = u;
        }
    }

    // Set const if requested (overwrites previous parameter)
    if input.is_const {
        param = MinuitParameter::constant(0, &input.name, input.value);
        expected_const = true;
        expected_fixed = true;
        expected_has_lower = false;
        expected_has_upper = false;
        expected_error = 0.0;
        // A constant parameter can never be released or unfixed
        // Track this separately so we can validate correctly
    }

    // Fix after creation
    if input.fix_after_create && !param.is_const() {
        param.fix();
        expected_fixed = true;
    }

    // Release after fix (only works if not constant)
    if input.release_after_fix {
        param.release();
        if !expected_const {
            expected_fixed = false;
        }
    }

    // Set new value/error (skip non-finite but continue)
    if let Some(v) = input.set_new_value {
        if v.is_finite() {
            param.set_value(v);
            expected_value = v;
        }
    }
    if let Some(e) = input.set_new_error {
        if e.is_finite() {
            param.set_error(e);
            expected_error = e;
        }
    }

    // Set new limits (skip invalid but continue)
    if let Some((l, u)) = input.set_new_limits {
        if l.is_finite() && u.is_finite() && l < u {
            param.set_limits(l, u);
            expected_has_lower = true;
            expected_has_upper = true;
            expected_lower = l;
            expected_upper = u;
        }
    }

    // Remove limits
    if input.remove_limits {
        param.remove_limits();
        expected_has_lower = false;
        expected_has_upper = false;
    }

    // Value and error should match expected (handle NaN specially)
    if expected_value.is_nan() {
        assert!(param.value().is_nan());
    } else {
        assert_eq!(param.value(), expected_value);
    }
    if expected_error.is_nan() {
        assert!(param.error().is_nan());
    } else {
        assert_eq!(param.error(), expected_error);
    }

    // Fixed state should match expected
    assert_eq!(param.number(), 0);
    assert_eq!(param.name(), input.name);
    assert_eq!(param.is_fixed(), expected_fixed);
    assert_eq!(param.is_const(), expected_const);

    // Limits should match expected
    assert_eq!(param.has_lower_limit(), expected_has_lower);
    assert_eq!(param.has_upper_limit(), expected_has_upper);
    if expected_has_lower {
        if expected_lower.is_nan() {
            assert!(param.lower_limit().is_nan());
        } else {
            assert_eq!(param.lower_limit(), expected_lower);
        }
    }
    if expected_has_upper {
        if expected_upper.is_nan() {
            assert!(param.upper_limit().is_nan());
        } else {
            assert_eq!(param.upper_limit(), expected_upper);
        }
    }
    assert_eq!(param.has_limits(), expected_has_lower && expected_has_upper);
    if param.has_limits() {
        assert!(param.lower_limit() < param.upper_limit());
    }
});
