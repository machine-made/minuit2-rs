//! `MnFunctionCross`: crossing-point finder.
//!
//! Finds the point where the function value equals `fmin + Up`.
//! Migrad runs with the scanned parameter fixed.
//! A first fit inside the crossing tolerance is the returned crossing.

use std::ops::ControlFlow::{Break, Continue};

use crate::fcn::FCN;
use crate::migrad::MnMigrad;
use crate::minimum::FunctionMinimum;
use crate::parabola::{MnParabolaPoint, from_3_points};
use crate::parameter::MinuitParameter;
use crate::strategy::MnStrategy;

use super::cross::MnCross;

/// Find where F(par) = Fmin + Up along one parameter direction.
///
/// # Parameters
/// - `fcn`: the user function
/// - `minimum`: the current minimum
/// - `par`: external parameter index being scanned
/// - `pmid`: midpoint parameter value (starting point for scan)
/// - `pdir`: scan direction magnitude
/// - `tlr`: Migrad tolerance. The crossing tolerance is 0.01.
/// - `maxcalls`: maximum function calls
/// - `strategy`: minimization strategy
#[expect(
    clippy::too_many_arguments,
    reason = "the public signature stays as it is"
)]
#[expect(
    clippy::too_many_lines,
    reason = "keeps the crossing search branches together in reference order"
)]
#[expect(
    clippy::manual_midpoint,
    reason = "keeps the operation order of the ROOT reference"
)]
pub fn find_crossing(
    fcn: &dyn FCN,
    minimum: &FunctionMinimum,
    par: usize,
    pmid: f64,
    pdir: f64,
    tlr: f64,
    maxcalls: usize,
    strategy: &MnStrategy,
) -> MnCross {
    if !pdir.is_finite() || pdir == 0.0 {
        return MnCross::invalid(0);
    }
    let up = minimum.up();
    let fmin = minimum.fval();
    let _nvar = minimum.n_variable_params();

    // Use lower strategy for internal Migrad calls
    let mgr_strategy = if strategy.strategy() > 0 {
        MnStrategy::new(strategy.strategy() - 1)
    } else {
        MnStrategy::new(0)
    };
    // ROOT uses the caller tolerance only for Migrad.
    // The crossing tolerance stays at 0.01.
    let mgr_tlr = 0.5 * tlr;
    let tlr = 0.01;

    let tlf = tlr * up;
    let tla = tlr;
    let target = fmin + up;

    let p = minimum.user_state().parameter(par);
    let line = CrossingLine::new(p, pmid, pdir);
    let mut nfcn_total = 0;
    let mut fit = |a| {
        let remaining = maxcalls.saturating_sub(nfcn_total);
        if remaining == 0 {
            return Break(MnCross::call_limit_reached(nfcn_total));
        }
        let (step, value, at_limit) = line.position(a);
        if !value.is_finite() {
            return Break(MnCross::invalid(nfcn_total));
        }

        let minimum = run_migrad_fixed(fcn, minimum, par, value, &mgr_strategy, mgr_tlr, remaining);
        nfcn_total += minimum.nfcn();
        let score = minimum.fval();
        if minimum.reached_call_limit() {
            return Break(MnCross::call_limit_with_state(
                minimum.user_state().clone(),
                nfcn_total,
            ));
        }
        if !minimum.is_valid() || !score.is_finite() {
            return Break(MnCross::invalid(nfcn_total));
        }
        if is_new_minimum(score, fmin, tlf) {
            return Break(MnCross::new_minimum_found(
                minimum.user_state().clone(),
                nfcn_total,
            ));
        }
        if at_limit && score <= target {
            return Break(MnCross::bounded_endpoint(
                step,
                minimum.user_state().clone(),
                nfcn_total,
            ));
        }
        Continue((step, minimum, nfcn_total))
    };

    let (a0, migrad_result, mut nfcn_total) = match fit(0.0) {
        Continue(trial) => trial,
        Break(crossing) => return crossing,
    };
    let f0 = migrad_result.fval();

    // --- Phase 3: Heuristic step ---
    let adjustment = if (f0 - fmin).abs() < up * 0.01 {
        // Very close to fmin — take a unit step
        1.0
    } else {
        let ratio = up / (f0 - fmin);
        if ratio > 0.0 {
            (ratio.sqrt() - 1.0).clamp(-0.5, 1.0)
        } else {
            1.0
        }
    };

    // Scale the adjustment from the distance actually traveled if the first
    // step was clipped. The returned multiplier keeps the original scan scale.
    let aopt = a0 + adjustment * (1.0 + a0);
    if (f0 - target).abs() < tlf {
        let (step, _, _) = line.position(aopt);
        let state = migrad_result.user_state().clone();
        return MnCross::valid(step, state, nfcn_total);
    }

    // --- Phase 4: Second Migrad ---
    let (a1, migrad2, calls) = match fit(aopt) {
        Continue(trial) => trial,
        Break(crossing) => return crossing,
    };
    nfcn_total = calls;
    let f1 = migrad2.fval();

    // --- Phase 5: Ensure positive slope ---
    let f_left = f0;
    let a_left = a0;
    let mut f_right = f1;
    let mut a_right = a1;

    // On a steep profile both trials can overshoot by more than the crossing
    // tolerance. Bracket against the minimum for unbounded parameters. A
    // limit can shift the midpoint away from the original error step.
    let level = fmin + up;
    let a_min = (p.value() - pmid) / pdir;
    if !p.has_lower_limit()
        && !p.has_upper_limit()
        && f0 - level > tlf
        && f1 - level > tlf
        && a_min.is_finite()
        && a_min < a1
    {
        let mut inner = (a_min, -up);
        let mut outer = (a1, f1 - level);
        for _ in 0..30 {
            let remaining = maxcalls.saturating_sub(nfcn_total);
            if remaining == 0 {
                return MnCross::call_limit_reached(nfcn_total);
            }
            let fraction = -inner.1 / (outer.1 - inner.1);
            let a = if (0.2..=0.8).contains(&fraction) {
                inner.0 + fraction * (outer.0 - inner.0)
            } else {
                inner.0.midpoint(outer.0)
            };
            let mgr = run_migrad_fixed(
                fcn,
                minimum,
                par,
                pmid + a * pdir,
                &mgr_strategy,
                mgr_tlr,
                remaining,
            );
            nfcn_total += mgr.nfcn();
            if mgr.reached_call_limit() {
                return MnCross::call_limit_reached(nfcn_total);
            }
            if !mgr.is_valid() || !mgr.fval().is_finite() {
                return MnCross::invalid(nfcn_total);
            }
            if is_new_minimum(mgr.fval(), fmin, tlf) {
                return MnCross::new_minimum_found(mgr.user_state().clone(), nfcn_total);
            }

            let delta = mgr.fval() - level;
            if delta.abs() < 0.1 * tlf {
                return MnCross::valid(a, mgr.user_state().clone(), nfcn_total);
            }
            if delta < 0.0 {
                inner = (a, delta);
            } else {
                outer = (a, delta);
            }
        }
        return MnCross::invalid(nfcn_total);
    }

    // dfda = (f1 - f0) / (a1 - a0)
    let mut dfda = if (a1 - a0).abs() > 1e-15 {
        (f1 - f0) / (a1 - a0)
    } else {
        0.0
    };

    // If slope is negative, we need to go further
    let mut maxiter_slope = 15;
    while dfda < 0.0 && maxiter_slope > 0 {
        maxiter_slope -= 1;
        let (step, mgr, calls) = match fit(a_right + 0.2) {
            Continue(trial) => trial,
            Break(crossing) => return crossing,
        };
        if step <= a_right {
            return MnCross::invalid(calls);
        }
        a_right = step;
        nfcn_total = calls;

        f_right = mgr.fval();
        dfda = (f_right - f_left) / (a_right - a_left);
    }

    if dfda <= 0.0 || !dfda.is_finite() {
        return MnCross::invalid(nfcn_total);
    }

    // --- Phase 6: Linear extrapolation to crossing ---
    let mut a_cross = a_left + (target - f_left) / dfda;
    let (step, mgr_cross, calls) = match fit(a_cross) {
        Continue(trial) => trial,
        Break(crossing) => return crossing,
    };
    a_cross = step;
    nfcn_total = calls;

    let f_cross = mgr_cross.fval();

    // Check convergence
    let adist = (a_cross - a_right).abs();
    let fdist = (f_cross - fmin - up).abs();
    let tla_scaled = if aopt.abs() > 1.0 {
        tla * aopt.abs()
    } else {
        tla
    };

    if adist < tla_scaled && fdist < tlf {
        let state = mgr_cross.user_state().clone();
        return MnCross::valid(a_cross, state, nfcn_total);
    }

    // --- Phase 7: Parabolic convergence ---
    // We have 3 points: (a_left, f_left), (a_right, f_right), (a_cross, f_cross)
    let mut pts = Vec::from([(a_left, f_left), (a_right, f_right), (a_cross, f_cross)]);
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let maxitr = 15;
    for _itr in 0..maxitr {
        // Sort points by parameter value
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        // Fit parabola through 3 points (function value vs parameter value)
        let p1 = MnParabolaPoint::new(pts[0].0, pts[0].1);
        let p2 = MnParabolaPoint::new(pts[1].0, pts[1].1);
        let p3 = MnParabolaPoint::new(pts[2].0, pts[2].1);

        let parab = from_3_points(p1, p2, p3);

        // Where does the parabola equal fmin + up?
        // a*x^2 + b*x + c = fmin + up
        // a*x^2 + b*x + (c - fmin - up) = 0
        let disc = parab.b() * parab.b() - 4.0 * parab.a() * (parab.c() - target);

        if disc < 0.0 || parab.a().abs() < 1e-15 {
            // Parabola doesn't cross target — fall back to linear
            let slope = (pts[2].1 - pts[0].1) / (pts[2].0 - pts[0].0);
            if slope.abs() < 1e-15 {
                return MnCross::invalid(nfcn_total);
            }
            a_cross = pts[0].0 + (target - pts[0].1) / slope;
        } else {
            let sqrt_disc = disc.sqrt();
            let root1 = (-parab.b() + sqrt_disc) / (2.0 * parab.a());
            let root2 = (-parab.b() - sqrt_disc) / (2.0 * parab.a());

            // Choose root closest to the bracket
            let mid_a = 0.5 * (pts[0].0 + pts[2].0);
            a_cross = if (root1 - mid_a).abs() < (root2 - mid_a).abs() {
                root1
            } else {
                root2
            };
        }

        // Clamp to reasonable range (slightly beyond bracket)
        let smalla = 0.01 * (pts[2].0 - pts[0].0).abs().max(1e-10);
        let a_lo = pts[0].0 - smalla;
        let a_hi = pts[2].0 + smalla;
        a_cross = a_cross.clamp(a_lo, a_hi);

        let (step, mgr, calls) = match fit(a_cross) {
            Continue(trial) => trial,
            Break(crossing) => return crossing,
        };
        a_cross = step;
        nfcn_total = calls;

        let f_new = mgr.fval();

        // Check convergence
        let adist = (a_cross - pts[1].0).abs();
        let fdist = (f_new - target).abs();
        let tla_scaled = if aopt.abs() > 1.0 {
            tla * aopt.abs()
        } else {
            tla
        };

        if adist < tla_scaled && fdist < tlf {
            let state = mgr.user_state().clone();
            return MnCross::valid(a_cross, state, nfcn_total);
        }

        // Replace the farthest-from-target point
        let new_pt = (a_cross, f_new);
        // Find which existing point to replace: the one whose f is farthest from target
        let mut worst_idx = 0;
        let mut worst_dist = (pts[0].1 - target).abs();
        for (idx, pt) in pts.iter().enumerate().skip(1) {
            let d = (pt.1 - target).abs();
            if d > worst_dist {
                worst_dist = d;
                worst_idx = idx;
            }
        }
        pts[worst_idx] = new_pt;
    }

    // Didn't converge after maxitr — return best estimate
    MnCross::invalid(nfcn_total)
}

/// Run Migrad with one parameter fixed at a given value.
fn run_migrad_fixed(
    fcn: &dyn FCN,
    minimum: &FunctionMinimum,
    fix_par: usize,
    fix_val: f64,
    strategy: &MnStrategy,
    tolerance: f64,
    maxcalls: usize,
) -> FunctionMinimum {
    let user_state = minimum.user_state();
    let nparams = user_state.len();

    let mut builder = MnMigrad::new()
        .with_strategy(strategy.strategy())
        .tolerance(tolerance)
        .max_fcn(maxcalls);

    // Add all parameters from the minimum, with the scan parameter fixed
    for i in 0..nparams {
        let p = user_state.parameter(i);
        let val = if i == fix_par { fix_val } else { p.value() };
        builder = add_parameter_to_builder(builder, p, val);
        if i != fix_par && p.is_fixed() && !p.is_const() {
            builder = builder.fix(i);
        }
    }

    // Fix the scan parameter.
    builder = builder.fix(fix_par);

    builder.minimize(fcn)
}

/// Maps trial multipliers to feasible external values.
struct CrossingLine {
    midpoint: f64,
    direction: f64,
    inward: Option<(f64, f64)>,
    outward: Option<(f64, f64)>,
}

impl CrossingLine {
    fn new(p: &MinuitParameter, midpoint: f64, direction: f64) -> Self {
        let lower = p.has_lower_limit().then(|| p.lower_limit());
        let upper = p.has_upper_limit().then(|| p.upper_limit());
        let (inward, outward) = if direction < 0.0 {
            (upper, lower)
        } else {
            (lower, upper)
        };
        let limit = |value| ((value - midpoint) / direction, value);
        Self {
            midpoint,
            direction,
            inward: inward.map(limit),
            outward: outward.map(limit),
        }
    }

    fn position(&self, step: f64) -> (f64, f64, bool) {
        let value = self.midpoint + step * self.direction;
        // Check the external value too, since mapping back from the
        // multiplier can round past the bound.
        let beyond = |limit| {
            if self.direction > 0.0 {
                value >= limit
            } else {
                value <= limit
            }
        };
        if let Some((a, limit)) = self
            .outward
            .filter(|&(a, limit)| step >= a || beyond(limit))
        {
            return (a, limit, true);
        }
        if let Some((a, limit)) = self
            .inward
            .filter(|&(a, limit)| step <= a || !beyond(limit))
        {
            return (a, limit, false);
        }
        (step, value, false)
    }
}

fn is_new_minimum(fval: f64, fmin: f64, fmin_delta: f64) -> bool {
    fval < fmin - fmin_delta
}

fn add_parameter_to_builder(mut builder: MnMigrad, p: &MinuitParameter, val: f64) -> MnMigrad {
    let err = p.error();
    if p.has_limits() {
        builder = builder.add_limited(p.name(), val, err, p.lower_limit(), p.upper_limit());
    } else if p.has_lower_limit() {
        builder = builder.add_lower_limited(p.name(), val, err, p.lower_limit());
    } else if p.has_upper_limit() {
        builder = builder.add_upper_limited(p.name(), val, err, p.upper_limit());
    } else if p.is_const() {
        builder = builder.add_const(p.name(), val);
    } else {
        builder = builder.add(p.name(), val, err.max(1e-10));
    }
    builder
}
