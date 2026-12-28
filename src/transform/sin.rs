// SPDX-License-Identifier: LGPL-2.1-or-later
use std::f64::consts::FRAC_PI_2;

use super::ParameterTransform;
use crate::precision::MnMachinePrecision;

/// Sine transform for doubly-bounded parameters.
///
/// Maps a bounded external parameter `x in [lower, upper]` to an internal
/// angle `theta` with
/// `x = lower + (upper - lower) * (sin(theta) + 1) / 2`.
/// Near exact bounds, the inverse is clamped away from `+/- pi/2` so the
/// derivative remains numerically usable.
/// # Examples
///
/// ```
/// use minuit2::transform::{SinTransform, ParameterTransform};
/// use minuit2::MnMachinePrecision;
/// let t = SinTransform;
/// let internal = t.ext2int(2.0, 4.0, 0.0, &MnMachinePrecision::new());
/// assert!((t.int2ext(internal, 4.0, 0.0) - 2.0).abs() < 1e-12);
/// ```
#[derive(Debug)]
pub struct SinTransform;

impl SinTransform {
    /// Return the derivative of the internal coordinate with respect to the external value.
    #[must_use]
    pub fn dext2int(&self, value: f64, upper: f64, lower: f64, prec: &MnMachinePrecision) -> f64 {
        let int = self.ext2int(value, upper, lower, prec);
        Self::inverse_at_angle(int, upper, lower, prec)
    }

    pub(crate) fn inverse_at_angle(
        angle: f64,
        upper: f64,
        lower: f64,
        prec: &MnMachinePrecision,
    ) -> f64 {
        // Test the dimensionless cosine. The size of dx/du also depends
        // on the external unit, even at the midpoint of the interval.
        let cosine = angle.cos();
        if cosine.abs() <= prec.eps2() {
            return 0.0;
        }
        let inverse = (0.5 * ((upper - lower) * cosine)).recip();
        if inverse.is_finite() { inverse } else { 0.0 }
    }
}

impl ParameterTransform for SinTransform {
    fn int2ext(&self, angle: f64, upper: f64, lower: f64) -> f64 {
        let width = upper - lower;
        let external = lower + 0.5 * width * (angle.sin() + 1.0);
        // Rounding of the sum can go past a limit, and the function can be undefined there.
        // ROOT computes the sum in long double and does not hold it.
        if external.is_nan() || !width.is_finite() {
            // The width of the limits is too large for a number. A limit would hide that.
            return external;
        }
        let (lowest, highest) = (lower.min(upper), lower.max(upper));
        if external > highest {
            highest
        } else if external < lowest {
            lowest
        } else {
            external
        }
    }

    fn ext2int(&self, value: f64, upper: f64, lower: f64, prec: &MnMachinePrecision) -> f64 {
        let width = upper - lower;
        let normalized = 2.0 * (value - lower) / width - 1.0;

        // ROOT tests the squared sine coordinate. The safety margin is an angle.
        if normalized * normalized > 1.0 - prec.eps2() {
            let boundary_margin = 8.0 * prec.eps2().sqrt();
            (FRAC_PI_2 - boundary_margin).copysign(normalized)
        } else {
            normalized.asin()
        }
    }

    fn dint2ext(&self, angle: f64, upper: f64, lower: f64) -> f64 {
        // ROOT SinParameterTransformation.cxx:53-56 keeps the cosine's sign.
        0.5 * ((upper - lower) * angle.cos())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivative_on_falling_branch_is_negative() {
        let angle = 2.0 * std::f64::consts::PI / 3.0;
        let derivative = SinTransform.dint2ext(angle, 2.0, 0.0);
        assert!((derivative + 0.5).abs() < 1e-15);
    }

    #[test]
    fn roundtrip() {
        let t = SinTransform;
        let prec = MnMachinePrecision::new();
        let (lo, hi) = (1.0, 10.0);

        for &ext in &[2.0, 5.5, 9.0] {
            let int = t.ext2int(ext, hi, lo, &prec);
            let back = t.int2ext(int, hi, lo);
            assert!((back - ext).abs() < 1e-12, "roundtrip failed for {ext}");
        }
    }

    #[test]
    fn midpoint() {
        let t = SinTransform;
        // internal = 0 should map to midpoint
        let ext = t.int2ext(0.0, 10.0, 0.0);
        assert!((ext - 5.0).abs() < 1e-15);
    }

    #[test]
    fn derivative_positive() {
        let t = SinTransform;
        let d = t.dint2ext(0.0, 10.0, 0.0);
        assert!(d > 0.0);
    }

    #[test]
    fn near_boundary() {
        let t = SinTransform;
        let prec = MnMachinePrecision::new();
        // Very close to upper bound
        let int = t.ext2int(9.999_999_999_9, 10.0, 0.0, &prec);
        let ext = t.int2ext(int, 10.0, 0.0);
        assert!((ext - 10.0).abs() < 0.01);
    }

    #[test]
    fn exact_bounds_are_clamped_to_finite_internal_values() {
        let t = SinTransform;
        let prec = MnMachinePrecision::new();

        let lower = t.ext2int(0.0, 10.0, 0.0, &prec);
        let upper = t.ext2int(10.0, 10.0, 0.0, &prec);

        assert!(lower > -FRAC_PI_2);
        assert!(upper < FRAC_PI_2);
        assert!(lower.is_finite());
        assert!(upper.is_finite());
    }

    #[test]
    fn dext2int_matches_reciprocal_midpoint_derivative() {
        let t = SinTransform;
        let prec = MnMachinePrecision::new();

        let reciprocal = t.dext2int(5.0, 10.0, 0.0, &prec);

        assert!((reciprocal - 0.2).abs() < 1e-15);
    }

    /// With limits 3 and 7, the value at `u` is `5 + 2 sin(u)` and its derivative `2 cos(u)`.
    #[test]
    fn dext2int_is_the_inverse_of_the_derivative() {
        let prec = MnMachinePrecision::new();
        let slope = SinTransform.dext2int(5.0 + 2.0 * 0.5_f64.sin(), 7.0, 3.0, &prec);
        // A few roundings of 1e-16, and the inverse sine makes them at most twice as large here.
        assert!((slope * 2.0 * 0.5_f64.cos() - 1.0).abs() < 1e-14, "{slope}");
    }
}
