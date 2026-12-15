# SPDX-License-Identifier: LGPL-2.1-or-later
"""Independent iminuit check of the five native astronomy fits.

Both sides start from the same starts, start steps and limits (the spec
table in examples/astro_shared/fit.rs). Values are compared after
independent MIGRAD runs at strategy 2.

Errors are compared at a controlled state, not after those MIGRAD runs.
MnHesse starts its finite-difference steps from the saved gradient steps
of its input state. After two independent MIGRAD runs the minima agree
but the saved steps differ, so HESSE errors after those runs need not
agree either, in ROOT as much as here. The reference JSON therefore
holds hesse_fresh: HESSE errors from a fresh strategy-1 seed at the
fitted values with the same start steps. This script computes the same
fresh-seed HESSE in iminuit and compares only those errors, at the same
1e-4 relative tolerance. The 1e-6 value tolerance is unchanged.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path

from iminuit import Minuit

ROOT = Path(__file__).resolve().parents[2] / "examples/data/astro"


def blazar(p: Sequence[float], row: Sequence[float]) -> float:
    energy = row[0]
    le = math.log(energy)
    return p[0] * math.exp(-p[1] * le - p[2] * le * le - p[3] * energy)


def transit(p: Sequence[float], row: Sequence[float]) -> float:
    phase = row[0]
    angle = 2 * math.pi * phase
    separation = math.sqrt((p[2] * math.sin(angle)) ** 2 + (p[1] * math.cos(angle)) ** 2)
    radius = p[0]
    if separation >= 1 + radius:
        area = 0
    elif separation <= 1 - radius:
        area = math.pi * radius * radius
    else:
        a = max(-1, min(1, (separation**2 + radius**2 - 1) / (2 * separation * radius)))
        b = max(-1, min(1, (separation**2 + 1 - radius**2) / (2 * separation)))
        triangle = math.sqrt(max(0, (1 + radius - separation) * (separation + radius - 1) * (separation + 1 - radius) * (separation + 1 + radius)))
        area = radius**2 * math.acos(a) + math.acos(b) - triangle / 2
    mu = math.sqrt(max(0, 1 - separation**2))
    intensity = 1 - 0.3 * (1 - mu) - 0.2 * (1 - mu)**2
    return p[3] - area / math.pi * intensity / (1 - 0.3 / 3 - 0.2 / 6)


def rotation(p: Sequence[float], row: Sequence[float]) -> float:
    radius, _, _, gas, disk = row
    x = radius / p[2]
    halo = math.pi * 4.30091e-6 * p[1] * 1e7 * p[2]**3 / radius * (math.log((1 + x)**2 * (1 + x*x)) - 2 * math.atan(x))
    return math.sqrt(max(0, gas**2 + p[0] * disk**2 + halo))


def supernova(p: Sequence[float], row: Sequence[float]) -> float:
    z = row[0]
    def inv_e(zz: float) -> float:
        zp1 = 1 + zz
        return 1 / math.sqrt(p[0] * zp1**3 + (1 - p[0]) * zp1**(3 * (1 + p[1])))
    step = z / 64
    summation = inv_e(0) + inv_e(z)
    for i in range(1, 64):
        summation += (2 if i % 2 == 0 else 4) * inv_e(i * step)
    distance = (299792.458 / 70) * (1 + z) * step * summation / 3
    return 5 * math.log10(distance) + 25 + p[2]


def radial_velocity(p: Sequence[float], row: Sequence[float]) -> float:
    mean = 2 * math.pi * row[0] / p[0] + p[4]
    anomaly = mean
    for _ in range(12):
        anomaly -= (anomaly - p[2] * math.sin(anomaly) - mean) / (1 - p[2] * math.cos(anomaly))
    denominator = 1 - p[2] * math.cos(anomaly)
    cos_true = (math.cos(anomaly) - p[2]) / denominator
    sin_true = math.sqrt(1 - p[2]**2) * math.sin(anomaly) / denominator
    return p[5] + p[6] * row[3] + p[1] * (cos_true * math.cos(p[3]) - sin_true * math.sin(p[3]) + p[2] * math.cos(p[3]))


# Starts, limits and start steps mirror ParamSpec in
# examples/astro_shared/fit.rs. The step tuple is in the same order.
CASES = {
    "blazar": (blazar, (3, 2.2, 0, 0), ((0, None), (0.5, 5), (-0.5, 0.5), (-0.5, 0.5)), (0.3, 0.1, 0.02, 0.01)),
    "transit": (transit, (0.1, 0.3, 3.5, 0), ((0.01, 0.2), (0, 1), (1, 8), (None, None)), (0.005, 0.05, 0.2, 0.0001)),
    "rotation": (rotation, (0.5, 1, 4), ((0, 2), (0.01, None), (0.1, None)), (0.1, 0.1, 0.3)),
    "supernova": (supernova, (0.3, -1, -19.3), ((0.05, 0.95), (-2, -0.2), (None, None)), (0.02, 0.05, 0.02)),
    "radial_velocity": (radial_velocity, (4.23, 55, 0, 0, 0, 0, 0), ((3.5, 5), (0, None), (None, None), (None, None), (None, None), (None, None), (None, None)), (0.01, 2.0, 0.1, 0.1, 0.1, 2.0, 2.0)),
}


def make_fit(
    name: str,
    chi2: Callable[..., float],
    starts: Sequence[float],
    steps: Sequence[float],
    limits: Sequence[tuple[float | None, float | None]],
    names: Sequence[str],
) -> Minuit:
    fit = Minuit(chi2, *starts, name=names)
    fit.errordef = 1
    fit.tol = 1e-8
    for index, step in enumerate(steps):
        fit.errors[index] = step
    for index, bound in enumerate(limits):
        fit.limits[index] = bound
    if name == "radial_velocity":
        fit.fixed["eccentricity"] = True
        fit.fixed["omega_rad"] = True
    return fit


def main() -> None:
    successes = 0
    for name, (model, starts, limits, steps) in CASES.items():
        with (ROOT / name / "data.csv").open() as source:
            rows = [tuple(map(float, row)) for row in list(csv.reader(source))[1:]]
        reference = json.loads((ROOT / name / "reference.json").read_text())
        names = [p["name"] for p in reference["parameters"]]

        def chi2(*parameters: float) -> float:
            return sum(((row[1] - model(parameters, row)) / row[2])**2 for row in rows)

        fit = make_fit(name, chi2, starts, steps, limits, names)
        fit.strategy = 2
        fit.migrad()
        fresh = make_fit(name, chi2, tuple(p["value"] for p in reference["parameters"]), steps, limits, names)
        fresh.strategy = 1
        fresh.hesse()

        max_value = 0.0
        worst_value = ""
        max_error = 0.0
        worst_error = ""
        for parameter in reference["parameters"]:
            key = parameter["name"]
            value = parameter["value"]
            rel = abs(fit.values[key] - value) / max(abs(value), 1e-12)
            if math.isnan(rel) or rel > max_value:
                max_value, worst_value = rel, key
            if parameter["hesse_fresh"] is not None:
                rel = abs(fresh.errors[key] - parameter["hesse_fresh"]) / max(abs(parameter["hesse_fresh"]), 1e-12)
                if math.isnan(rel) or rel > max_error:
                    max_error, worst_error = rel, key
        # Contour points must lie on the profiled level: fixing both axes
        # at a point and minimising the rest must give the reference chi2
        # plus the errordef level of 1, and every point must sit inside
        # the fit limits of its axes.
        contour_axes = reference["contour_axes"]
        contour_ok = len(reference["contour"]) == 8
        max_contour_dev = 0.0
        for point in reference["contour"]:
            for axis, coord in zip(contour_axes, point):
                lo, hi = limits[axis]
                if lo is not None and lo > coord:
                    contour_ok = False
                if hi is not None and coord > hi:
                    contour_ok = False
            profile_starts = [parameter["value"] for parameter in reference["parameters"]]
            for axis, coord in zip(contour_axes, point):
                profile_starts[axis] = coord
            profile = make_fit(name, chi2, tuple(profile_starts), steps, limits, names)
            profile.strategy = 1
            for axis in contour_axes:
                profile.fixed[names[axis]] = True
            profile.migrad()
            dev = abs(profile.fval - reference["chi2"] - 1.0)
            if math.isnan(dev) or dev > max_contour_dev:
                max_contour_dev = dev
            contour_ok = contour_ok and profile.valid and not (dev > 0.01 or math.isnan(dev))
        passed = fit.valid and fresh.valid and max_value <= 1e-6 and max_error <= 1e-4
        passed = passed and contour_ok
        successes += passed
        print(
            f"{name}: valid={fit.valid}, fresh_valid={fresh.valid}, "
            f"max value rel={max_value:.3g} ({worst_value}), "
            f"max fresh error rel={max_error:.3g} ({worst_error}), "
            f"contour profile dev={max_contour_dev:.3g}, pass={passed}"
        )
    print(f"{successes}/5 passed")
    if successes != 5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
