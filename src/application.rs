// SPDX-License-Identifier: LGPL-2.1-or-later
//! Shared minimization logic: default maxfcn calculation.
//!
//! The default maximum number of function calls is `200 + 100*n + 5*n^2`,
//! where `n` is the number of variable parameters.

/// Compute default maximum function calls for `n` variable parameters.
#[must_use]
pub fn default_max_fcn(n: usize) -> usize {
    n.saturating_mul(5)
        .saturating_add(100)
        .saturating_mul(n)
        .saturating_add(200)
}

/// Default tolerance.
pub const DEFAULT_TOLERANCE: f64 = 0.1;
