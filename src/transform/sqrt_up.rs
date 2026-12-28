// SPDX-License-Identifier: LGPL-2.1-or-later
use super::{
    ParameterTransform, one_sided_internal, one_sided_transition_distance, small_one_sided_distance,
};
use crate::precision::MnMachinePrecision;

/// Square-root transform for upper-bounded parameters.
///
/// Maps `x in (-inf, upper]` to an unconstrained internal coordinate with
/// `x = upper + 1 - sqrt(y^2 + 1)`.
/// # Examples
///
/// ```
/// use minuit2::transform::{SqrtUpTransform, ParameterTransform};
/// use minuit2::MnMachinePrecision;
/// let t = SqrtUpTransform;
/// let internal = t.ext2int(2.0, 4.0, 0.0, &MnMachinePrecision::new());
/// assert!((t.int2ext(internal, 4.0, 0.0) - 2.0).abs() < 1e-12);
/// ```
#[derive(Debug)]
pub struct SqrtUpTransform;

impl SqrtUpTransform {
    /// Return the derivative of the internal coordinate with respect to the external value.
    #[must_use]
    pub fn dext2int(&self, value: f64, upper: f64, lower: f64, prec: &MnMachinePrecision) -> f64 {
        let int = self.ext2int(value, upper, lower, prec);
        let d = self.dint2ext(int, upper, lower);
        if d.abs() > prec.eps2() { 1.0 / d } else { 0.0 }
    }
}

impl ParameterTransform for SqrtUpTransform {
    #[expect(
        clippy::disallowed_methods,
        reason = "mul_add gives the exact rounding errors of the square and of the root"
    )]
    fn int2ext(&self, value: f64, upper: f64, _lower: f64) -> f64 {
        if let Some(distance) = small_one_sided_distance(value) {
            return upper - distance;
        }
        // ROOT SqrtUpParameterTransformation.cxx:22-26 evaluates this expression
        // in long double before returning an external double.
        // Keep rounding residuals through the same operations to avoid premature rounding.
        let square = value * value;
        let (radicand, addition_error) = sum_with_error(square, 1.0);
        let root = radicand.sqrt();
        let (offset, offset_error) = sum_with_error(upper, 1.0);
        let (external, external_error) = sum_with_error(offset, -root);
        if !external.is_finite() {
            return external;
        }
        let radicand_error = value.mul_add(value, -square) + addition_error;
        let root_error = ((-root).mul_add(root, radicand) + radicand_error) / (2.0 * root);
        let external = external + (external_error + offset_error - root_error);
        // Roundoff in the ordinary branch can step backwards at the switch.
        let transition = upper - one_sided_transition_distance();
        if external > transition {
            transition
        } else {
            external
        }
    }

    fn ext2int(&self, value: f64, upper: f64, _lower: f64, _prec: &MnMachinePrecision) -> f64 {
        one_sided_internal(upper - value)
    }

    fn dint2ext(&self, value: f64, _upper: f64, _lower: f64) -> f64 {
        -value / (value * value + 1.0).sqrt()
    }
}

/// Return a sum and its rounding residual for finite inputs.
fn sum_with_error(left: f64, right: f64) -> (f64, f64) {
    let sum = left + right;
    let recovered_right = sum - left;
    let error = (left - (sum - recovered_right)) + (right - recovered_right);
    (sum, error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let t = SqrtUpTransform;
        let prec = MnMachinePrecision::new();
        let hi = 10.0;

        for &ext in &[9.0, 5.0, -100.0] {
            let int = t.ext2int(ext, hi, f64::NEG_INFINITY, &prec);
            let back = t.int2ext(int, hi, f64::NEG_INFINITY);
            assert!(
                (back - ext).abs() < 1e-10,
                "roundtrip failed for {ext}: got {back}"
            );
        }
    }

    #[test]
    fn at_bound() {
        let t = SqrtUpTransform;
        let prec = MnMachinePrecision::new();
        let int = t.ext2int(10.0, 10.0, f64::NEG_INFINITY, &prec);
        assert!((int).abs() < 1e-10, "at bound should be ~0, got {int}");
    }

    #[test]
    fn int_zero_maps_to_bound() {
        let t = SqrtUpTransform;
        let ext = t.int2ext(0.0, 5.0, f64::NEG_INFINITY);
        // int=0: hi + 1 - sqrt(0+1) = hi + 1 - 1 = hi
        assert!((ext - 5.0).abs() < 1e-15);
    }

    /// At a distance d from the limit, the slope is (1 + d) / sqrt(d (2 + d)). It has no value at
    /// the limit itself, and zero stands for that.
    #[test]
    fn dext2int_is_the_slope_of_ext2int() {
        let prec = MnMachinePrecision::new();
        for distance in [0.25_f64, 1.5, 40.0] {
            let expected = -(1.0 + distance) / (distance * (2.0 + distance)).sqrt();
            let slope = SqrtUpTransform.dext2int(5.0 - distance, 5.0, 5.0, &prec);
            // A few roundings, each at most half of the last digit.
            assert!(
                (slope / expected - 1.0).abs() < 1e-15,
                "{distance}: {slope}"
            );
        }
        // Zero tolerance: a constant that stands for "no value".
        assert_eq!(SqrtUpTransform.dext2int(5.0, 5.0, 5.0, &prec), 0.0);
    }

    /// The distance from the limit is `sqrt(1 + u^2) - 1`, or `u^2 / 2` for a small `u`.
    #[test]
    fn values_next_to_the_limit_are_below_it() {
        for value in [1e-7_f64, 1e-5] {
            let distance = -SqrtUpTransform.int2ext(value, 0.0, 0.0);
            // The next term of the series is u^2 / 4 of the first, 2.5e-11 for the larger value.
            assert!((distance / (value * value / 2.0) - 1.0).abs() < 1e-9);
        }
    }
}
