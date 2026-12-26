// SPDX-License-Identifier: LGPL-2.1-or-later
//! Lowest value of an objective while some parameters are held, without any minimizer.
//!
//! The results in `ours` come from this package. This check does not: it uses formulas for each
//! model, and tries every combination of parameters at their limits.

use serde_json::Value;

use super::{number, run};

/// Range of a parameter. A held or fixed parameter has a range of one value.
type Range = [f64; 2];

/// Lowest value of the fit of `case` with the given parameters held.
/// Returns `None` if there is no formula for the parameters that stay free.
pub(super) fn lowest(case: &Value, held: &[(usize, f64)]) -> Option<f64> {
    let parameters = case["parameters"].as_array().unwrap();
    let mut ranges: Vec<Range> = parameters.iter().map(range).collect();
    for &(parameter, value) in held {
        ranges[parameter] = [value; 2];
    }
    let constants: Vec<f64> = case["constants"]
        .as_array()
        .map_or(vec![], |list| list.iter().map(number).collect());
    if ranges.iter().all(is_held) {
        let point: Vec<f64> = ranges.iter().map(|range| range[0]).collect();
        return Some(run::value(case, &point));
    }
    match case["model"].as_str().unwrap() {
        "correlated" => Some(correlated(&ranges, constants[0], constants[1])),
        "decay" => Some(decay(&ranges, |point| run::value(case, point))),
        "beale" => Some(beale(&ranges, |point| run::value(case, point))),
        "chain" if ranges.len() == 4 && ranges[..2].iter().all(is_held) && is_free(ranges[3]) => {
            // The last parameter follows its valley, which costs nothing. The one before it has
            // the parabola `c2 (z - valley)^2 + (c1 - z)^2`.
            let y = ranges[1][0];
            let valley = constants[0] * y * y;
            let z = (constants[2] * valley + constants[1]) / (constants[2] + 1.0);
            let z = z.clamp(ranges[2][0], ranges[2][1]);
            Some(run::value(
                case,
                &[ranges[0][0], y, z, constants[0] * z * z],
            ))
        }
        _ => None,
    }
}

fn range(parameter: &Value) -> Range {
    if parameter["fixed"].as_bool() == Some(true) {
        return [number(&parameter["value"]); 2];
    }
    let limit = |name, none| parameter[name].as_f64().unwrap_or(none);
    [
        limit("lower", f64::NEG_INFINITY),
        limit("upper", f64::INFINITY),
    ]
}

/// Whether the parameter can have this value. Both ends of a limit are allowed.
pub(super) fn is_allowed(case: &Value, parameter: usize, value: f64) -> bool {
    let [lower, upper] = range(&case["parameters"][parameter]);
    value.is_finite() && (lower..=upper).contains(&value)
}

fn is_held(range: &Range) -> bool {
    range[0].to_bits() == range[1].to_bits()
}

fn is_free(range: Range) -> bool {
    range.map(f64::to_bits) == [f64::NEG_INFINITY, f64::INFINITY].map(f64::to_bits)
}

/// `sum of y^2 - share / n * (sum of y)^2`, where `y` is the distance from the center.
///
/// All parameters that are inside their limits have the same `y`, by symmetry.
fn correlated(ranges: &[Range], share: f64, center: f64) -> f64 {
    let n = f64::from(u32::try_from(ranges.len()).unwrap());
    // Each parameter is at its lower limit, at its upper limit, or inside.
    let choices = 3_usize.pow(u32::try_from(ranges.len()).unwrap());
    let mut lowest = f64::INFINITY;
    for choice in 0..choices {
        let (mut sum, mut squares, mut inside) = (0.0, 0.0, Vec::new());
        let mut rest = choice;
        for range in ranges {
            match rest % 3 {
                2 => inside.push(range),
                end => {
                    let y = range[end] - center;
                    sum += y;
                    squares += y * y;
                }
            }
            rest /= 3;
        }
        let count = f64::from(u32::try_from(inside.len()).unwrap());
        let y = share * sum / (n - share * count);
        let fits = inside
            .iter()
            .all(|range| (range[0]..=range[1]).contains(&(y + center)));
        if fits && sum.is_finite() {
            let sum = sum + count * y;
            lowest = lowest.min(squares + count * y * y - share * sum * sum / n);
        }
    }
    lowest
}

/// Lowest point of a parabola through its values at -1, 0 and 1.
fn vertex(of: impl Fn(f64) -> f64) -> f64 {
    let (left, middle, right) = (of(-1.0), of(0.0), of(1.0));
    0.5 * (left - right) / (left - 2.0 * middle + right)
}

/// `a / (1 + b t) + c` against 12 values. It is linear in `a` and `c`, so only `b` needs a scan.
fn decay(ranges: &[Range], value: impl Fn(&[f64]) -> f64) -> f64 {
    let at = |b: f64| {
        let of = |a, c| value(&[a, b, c]);
        // Each of the two is at its lower limit, at its upper limit, or inside.
        let places = |range: Range| [Some(range[0]), Some(range[1]), None];
        let mut lowest = f64::INFINITY;
        for a in places(ranges[0]) {
            for c in places(ranges[2]) {
                let best_c = |a| c.unwrap_or_else(|| vertex(|c| of(a, c)));
                let a = a.unwrap_or_else(|| vertex(|a| of(a, best_c(a))));
                let c = best_c(a);
                let is_inside =
                    |range: Range, x: f64| x.is_finite() && x >= range[0] && x <= range[1];
                if is_inside(ranges[0], a) && is_inside(ranges[2], c) {
                    lowest = lowest.min(of(a, c));
                }
            }
        }
        lowest
    };
    if is_held(&ranges[1]) {
        return at(ranges[1][0]);
    }
    // The curve has a pole at `b = -1 / 5.5`. The scan starts there and gets coarser.
    scan(-8.0, 4.0, |step| {
        at((-1.0 / 5.5 + 10_f64.powf(step)).clamp(ranges[1][0], ranges[1][1]))
    })
}

/// Three terms that are linear in `x`, so only `y` needs a scan. Its minimum is at (3, 0.5).
/// The best `y` is far from 0.5 when `x` is held at a small value.
fn beale(ranges: &[Range], value: impl Fn(&[f64]) -> f64) -> f64 {
    scan(-5.0, 5.0, |y| {
        let y = y.clamp(ranges[1][0], ranges[1][1]);
        let x = vertex(|x| value(&[x, y]));
        value(&[x.clamp(ranges[0][0], ranges[0][1]), y])
    })
}

/// Lowest value between two places. Each round looks closer around the best place of the last one.
fn scan(from: f64, to: f64, value: impl Fn(f64) -> f64) -> f64 {
    let (mut from, mut width) = (from, (to - from) / 240.0);
    let mut lowest = f64::INFINITY;
    for _ in 0..8 {
        let mut best = from;
        for i in 0..=240 {
            let place = from + width * f64::from(i);
            let found = value(place);
            if found < lowest {
                (lowest, best) = (found, place);
            }
        }
        from = best - width;
        width /= 120.0;
    }
    lowest
}
