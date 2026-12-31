// SPDX-License-Identifier: LGPL-2.1-or-later
//! Quadratic parabola utilities for line search.
//!
//! A simple quadratic `f(x) = a*x^2 + b*x + c` used during parabolic line
//! search to interpolate function values along a search direction.

/// A point (x, y) on the parabola.
/// # Examples
///
/// ```
/// use minuit2::parabola::MnParabolaPoint;
/// let p = MnParabolaPoint::new(2.0, 4.0);
/// assert!((p.y() - p.x() * p.x()).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct MnParabolaPoint {
    /// Point coordinate.
    pub x: f64,
    /// Objective value at the point.
    pub y: f64,
}

impl MnParabolaPoint {
    /// Construct a point from its coordinate and objective value.
    #[must_use]
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// Return the point coordinate.
    #[must_use]
    pub fn x(&self) -> f64 {
        self.x
    }

    /// Return the objective value at the point.
    #[must_use]
    pub fn y(&self) -> f64 {
        self.y
    }
}

/// Quadratic f(x) = a*x² + b*x + c.
/// # Examples
///
/// ```
/// use minuit2::parabola::MnParabola;
/// let p = MnParabola::new(1.0, -2.0, 1.0);
/// assert!((p.min() - 1.0).abs() < 1e-12);
/// assert!(p.y_min().abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct MnParabola {
    a: f64,
    b: f64,
    c: f64,
}

impl MnParabola {
    /// Construct a quadratic from its quadratic, linear, and constant coefficients.
    #[must_use]
    pub fn new(a: f64, b: f64, c: f64) -> Self {
        Self { a, b, c }
    }

    /// x coordinate of the minimum: -b / (2a).
    #[must_use]
    pub fn min(&self) -> f64 {
        -self.b / (2.0 * self.a)
    }

    /// y value at the minimum.
    #[must_use]
    pub fn y_min(&self) -> f64 {
        let xmin = self.min();
        self.a * xmin * xmin + self.b * xmin + self.c
    }

    /// Evaluate at a given x.
    #[must_use]
    pub fn y(&self, x: f64) -> f64 {
        self.a * x * x + self.b * x + self.c
    }

    /// Larger x root for a target y value.
    #[must_use]
    pub fn x_pos(&self, y: f64) -> f64 {
        (y / self.a + self.min() * self.min() - self.c / self.a).sqrt() + self.min()
    }

    /// Smaller x root for a target y value.
    #[must_use]
    pub fn x_neg(&self, y: f64) -> f64 {
        -(y / self.a + self.min() * self.min() - self.c / self.a).sqrt() + self.min()
    }

    /// Get the quadratic coefficient.
    #[must_use]
    pub fn a(&self) -> f64 {
        self.a
    }

    /// Get the linear coefficient.
    #[must_use]
    pub fn b(&self) -> f64 {
        self.b
    }

    /// Get the constant coefficient.
    #[must_use]
    pub fn c(&self) -> f64 {
        self.c
    }
}

/// Fit a parabola through two points with a known derivative at the first.
///
/// Given (x1, y1) with dfdx at x1, and (x2, y2), solve for a, b, c.
#[must_use]
pub fn from_2_points_gradient(
    p1: MnParabolaPoint,
    p2: MnParabolaPoint,
    dfdx_at_p1: f64,
) -> MnParabola {
    // f(x) = a*x² + b*x + c
    // f'(x1) = 2*a*x1 + b = dfdx_at_p1
    // f(x1) = a*x1² + b*x1 + c = y1
    // f(x2) = a*x2² + b*x2 + c = y2
    //
    // From the first two:  b = dfdx_at_p1 - 2*a*x1
    // Substituting into the third:
    //   a*x2² + (dfdx_at_p1 - 2*a*x1)*x2 + c = y2
    //   a*(x2² - 2*x1*x2) + dfdx_at_p1*x2 + c = y2
    // From the second: c = y1 - a*x1² - b*x1 = y1 - a*x1² - (dfdx_at_p1 - 2*a*x1)*x1
    //   c = y1 - a*x1² - dfdx_at_p1*x1 + 2*a*x1² = y1 + a*x1² - dfdx_at_p1*x1
    // Substituting:
    //   a*(x2² - 2*x1*x2) + dfdx_at_p1*x2 + y1 + a*x1² - dfdx_at_p1*x1 = y2
    //   a*(x2² - 2*x1*x2 + x1²) = y2 - y1 - dfdx_at_p1*(x2 - x1)
    //   a*(x2 - x1)² = y2 - y1 - dfdx_at_p1*(x2 - x1)
    let dx = p2.x - p1.x;
    let dy = p2.y - p1.y;
    let a = (dy - dfdx_at_p1 * dx) / (dx * dx);
    let b = dfdx_at_p1 - 2.0 * a * p1.x;
    let c = p1.y - a * p1.x * p1.x - b * p1.x;
    MnParabola::new(a, b, c)
}

/// Fit a parabola through three points.
///
/// The points are centred first, as in ROOT's `MnParabolaFactory`, which keeps
/// the precision when they lie close together.
#[must_use]
pub fn from_3_points(p1: MnParabolaPoint, p2: MnParabolaPoint, p3: MnParabolaPoint) -> MnParabola {
    let dx12 = p1.x - p2.x;
    let dx13 = p1.x - p3.x;
    let dx23 = p2.x - p3.x;

    let xm = (p1.x + p2.x + p3.x) / 3.0;
    let x1 = p1.x - xm;
    let x2 = p2.x - xm;
    let x3 = p3.x - xm;

    let a = p1.y / (dx12 * dx13) - p2.y / (dx12 * dx23) + p3.y / (dx13 * dx23);
    let mut b = -p1.y * (x2 + x3) / (dx12 * dx13) + p2.y * (x1 + x3) / (dx12 * dx23)
        - p3.y * (x1 + x2) / (dx13 * dx23);
    let mut c = p1.y - a * x1 * x1 - b * x1;

    c += xm * (xm * a - b);
    b -= 2.0 * xm * a;
    MnParabola::new(a, b, c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parabola_minimum() {
        // f(x) = (x-3)^2 + 1 = x² - 6x + 10
        let p = MnParabola::new(1.0, -6.0, 10.0);
        assert!((p.min() - 3.0).abs() < 1e-14);
        assert!((p.y_min() - 1.0).abs() < 1e-14);
    }

    #[test]
    fn from_2_points_with_gradient() {
        // f(x) = x² → f(0)=0, f'(0)=0, f(1)=1
        let p = from_2_points_gradient(
            MnParabolaPoint::new(0.0, 0.0),
            MnParabolaPoint::new(1.0, 1.0),
            0.0,
        );
        assert!((p.a() - 1.0).abs() < 1e-14);
        assert!(p.b().abs() < 1e-14);
        assert!(p.c().abs() < 1e-14);
        assert!(p.min().abs() < 1e-14);
    }

    #[test]
    fn from_3_points_recovery() {
        // f(x) = 2(x-1)^2 + 3 = 2x² - 4x + 5
        // f(0)=5, f(1)=3, f(2)=5
        let p = from_3_points(
            MnParabolaPoint::new(0.0, 5.0),
            MnParabolaPoint::new(1.0, 3.0),
            MnParabolaPoint::new(2.0, 5.0),
        );
        assert!((p.a() - 2.0).abs() < 1e-12);
        assert!((p.b() - (-4.0)).abs() < 1e-12);
        assert!((p.c() - 5.0).abs() < 1e-12);
        assert!((p.min() - 1.0).abs() < 1e-12);
        assert!((p.y_min() - 3.0).abs() < 1e-12);
    }

    /// f(x) = 2x² - 12x + 23 = 2(x - 3)² + 5. All numbers here are exact in binary.
    #[test]
    fn values_and_roots_of_a_shifted_parabola() {
        let p = MnParabola::new(2.0, -12.0, 23.0);
        assert_eq!([p.y(0.0), p.y(3.0), p.y(5.0)], [23.0, 5.0, 13.0]);
        assert_eq!([p.x_neg(13.0), p.x_pos(13.0)], [1.0, 5.0]);
        assert_eq!([p.x_neg(5.0), p.x_pos(5.0)], [3.0, 3.0]);
    }

    /// The same parabola from two points away from zero, and the slope at one of them.
    #[test]
    fn from_2_points_with_gradient_away_from_zero() {
        for (x1, x2) in [(5.0, 1.0), (1.0, 5.0), (2.0, 6.0)] {
            let y = |x: f64| 2.0 * (x - 3.0) * (x - 3.0) + 5.0;
            let slope = 4.0 * (x1 - 3.0);
            let p = from_2_points_gradient(
                MnParabolaPoint::new(x1, y(x1)),
                MnParabolaPoint::new(x2, y(x2)),
                slope,
            );
            assert_eq!([p.a(), p.b(), p.c()], [2.0, -12.0, 23.0], "{x1}, {x2}");
        }
    }
}
