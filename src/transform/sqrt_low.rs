// SPDX-License-Identifier: LGPL-2.1-or-later
use super::{
    ParameterTransform, one_sided_internal, one_sided_transition_distance, small_one_sided_distance,
};
use crate::precision::MnMachinePrecision;

/// Square-root transform for lower-bounded parameters.
///
/// Maps `x in [lower, +inf)` to an unconstrained internal coordinate with
/// `x = lower - 1 + sqrt(y^2 + 1)`.
/// # Examples
///
/// ```
/// use minuit2::transform::{SqrtLowTransform, ParameterTransform};
/// use minuit2::MnMachinePrecision;
/// let t = SqrtLowTransform;
/// let internal = t.ext2int(2.0, 0.0, 0.0, &MnMachinePrecision::new());
/// assert!((t.int2ext(internal, 0.0, 0.0) - 2.0).abs() < 1e-12);
/// ```
#[derive(Debug)]
pub struct SqrtLowTransform;

impl SqrtLowTransform {
    /// Return the derivative of the internal coordinate with respect to the external value.
    #[must_use]
    pub fn dext2int(&self, value: f64, upper: f64, lower: f64, prec: &MnMachinePrecision) -> f64 {
        let int = self.ext2int(value, upper, lower, prec);
        let d = self.dint2ext(int, upper, lower);
        if d.abs() > prec.eps2() { 1.0 / d } else { 0.0 }
    }
}

impl ParameterTransform for SqrtLowTransform {
    fn int2ext(&self, value: f64, _upper: f64, lower: f64) -> f64 {
        if let Some(distance) = small_one_sided_distance(value) {
            return lower + distance;
        }
        let external = lower - 1.0 + (value * value + 1.0).sqrt();
        // Roundoff in the ordinary branch can step backwards at the switch.
        let transition = lower + one_sided_transition_distance();
        if external < transition {
            transition
        } else {
            external
        }
    }

    fn ext2int(&self, value: f64, _upper: f64, lower: f64, _prec: &MnMachinePrecision) -> f64 {
        one_sided_internal(value - lower)
    }

    fn dint2ext(&self, value: f64, _upper: f64, _lower: f64) -> f64 {
        value / (value * value + 1.0).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let t = SqrtLowTransform;
        let prec = MnMachinePrecision::new();
        let lo = 2.0;

        for &ext in &[3.0, 5.0, 100.0] {
            let int = t.ext2int(ext, f64::INFINITY, lo, &prec);
            let back = t.int2ext(int, f64::INFINITY, lo);
            assert!(
                (back - ext).abs() < 1e-10,
                "roundtrip failed for {ext}: got {back}"
            );
        }
    }

    #[test]
    fn at_bound() {
        let t = SqrtLowTransform;
        let prec = MnMachinePrecision::new();
        let int = t.ext2int(2.0, f64::INFINITY, 2.0, &prec);
        assert!((int).abs() < 1e-10, "at bound should be ~0, got {int}");
    }

    #[test]
    fn int_zero_maps_to_bound() {
        let t = SqrtLowTransform;
        let ext = t.int2ext(0.0, f64::INFINITY, 5.0);
        // int=0: lo - 1 + sqrt(0+1) = lo - 1 + 1 = lo
        assert!((ext - 5.0).abs() < 1e-15);
    }

    /// At a distance d from the limit, the slope is (1 + d) / sqrt(d (2 + d)). It has no value at
    /// the limit itself, and zero stands for that.
    #[test]
    fn dext2int_is_the_slope_of_ext2int() {
        let prec = MnMachinePrecision::new();
        for distance in [0.25_f64, 1.5, 40.0] {
            let expected = (1.0 + distance) / (distance * (2.0 + distance)).sqrt();
            let slope = SqrtLowTransform.dext2int(5.0 + distance, 5.0, 5.0, &prec);
            // A few roundings, each at most half of the last digit.
            assert!(
                (slope / expected - 1.0).abs() < 1e-15,
                "{distance}: {slope}"
            );
        }
        // Zero tolerance: a constant that stands for "no value".
        assert_eq!(SqrtLowTransform.dext2int(5.0, 5.0, 5.0, &prec), 0.0);
    }
}
