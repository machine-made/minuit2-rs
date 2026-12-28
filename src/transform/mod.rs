// SPDX-License-Identifier: LGPL-2.1-or-later
//! Parameter transformations between external (user) and internal (optimizer) spaces.
//!
//! Bounded parameters are transformed to an unbounded internal space so the
//! optimizer can search freely. Three transforms cover all bound combinations:
//! - `SinTransform`: both upper and lower bounds
//! - `SqrtLowTransform`: lower bound only
//! - `SqrtUpTransform`: upper bound only

/// Coordinate transformation for parameters with two bounds.
pub mod sin;
/// Coordinate transformation for a lower bound.
pub mod sqrt_low;
/// Coordinate transformation for an upper bound.
pub mod sqrt_up;

pub use sin::SinTransform;
pub use sqrt_low::SqrtLowTransform;
pub use sqrt_up::SqrtUpTransform;

// 2 sqrt(f64::EPSILON). Near a limit, forming 1 + distance discards roughly
// half of the significant bits of the distance.
const SMALL_ONE_SIDED_DISTANCE: f64 = 1.0 / 33_554_432.0;

fn small_one_sided_distance(internal: f64) -> Option<f64> {
    let square = internal * internal;
    // Use a power of two for the internal switch. Its external distance is
    // slightly smaller than the inverse switch, since u² = d * (2 + d).
    // Both formulas are well resolved across the gap of order d².
    if square <= 2.0 * SMALL_ONE_SIDED_DISTANCE {
        // Rationalize sqrt(1 + y²) - 1 before adding the result to the limit.
        Some(internal * (internal / (1.0 + (1.0 + square).sqrt())))
    } else {
        None
    }
}

fn one_sided_transition_distance() -> f64 {
    let square = 2.0 * SMALL_ONE_SIDED_DISTANCE;
    square / (1.0 + (1.0 + square).sqrt())
}

fn one_sided_internal(distance: f64) -> f64 {
    if distance <= 0.0 {
        0.0
    } else if distance <= SMALL_ONE_SIDED_DISTANCE {
        // Expand (1 + distance)² - 1 without canceling the low-order bits.
        (distance * (2.0 + distance)).sqrt()
    } else {
        let shifted = 1.0 + distance;
        (shifted * shifted - 1.0).sqrt()
    }
}

/// Common interface for parameter transformations.
/// Interface for parameter transformations (bounded <-> unbounded).
/// # Examples
///
/// ```
/// use minuit2::transform::{SinTransform, ParameterTransform};
/// use minuit2::MnMachinePrecision;
/// let t = SinTransform;
/// let internal = t.ext2int(2.0, 4.0, 0.0, &MnMachinePrecision::new());
/// assert!((t.int2ext(internal, 4.0, 0.0) - 2.0).abs() < 1e-12);
/// ```
pub trait ParameterTransform {
    /// Transform internal value to external (user) space.
    fn int2ext(&self, value: f64, upper: f64, lower: f64) -> f64;

    /// Transform external value to internal (optimizer) space.
    fn ext2int(
        &self,
        value: f64,
        upper: f64,
        lower: f64,
        precision: &crate::precision::MnMachinePrecision,
    ) -> f64;

    /// Derivative d(external)/d(internal).
    fn dint2ext(&self, value: f64, upper: f64, lower: f64) -> f64;
}
