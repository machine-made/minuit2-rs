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
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from iminuit import Minuit

ROOT = Path(__file__).resolve().parents[2] / "examples/data/astro"


def blazar(p: Sequence[float], row: Sequence[float]) -> float:
    energy = row[0]
    le = math.log(energy)
    return p[0] * math.exp(-p[1] * le - p[2] * le * le - p[3] * energy)


# WASP-18 b transit: same model as examples/astro_shared/mod.rs.
# Quadratic limb darkening u1=0.2192, u2=0.3127 (Shporer et al. 2019 Sec. 3.1).
# Eccentric orbit e=0.0091, omega=269 deg. Phase curve Eq. 2-4; the transit
# dims the star term only. Each bin averages the 120 s exposures of its
# original cadences. The exposure samples run from -T/2 to T/2, as batman
# does. Occulted light uses a 512-point cubic table of the 32-node
# Gauss-Legendre disc integral.
_TRANSIT_U1 = 0.2192
_TRANSIT_U2 = 0.3127
_TRANSIT_E = 0.0091
_TRANSIT_W = 269.0 * math.pi / 180.0
_TRANSIT_PERIOD_DAYS = 0.9414526
_EXPOSURE_SAMPLES = 3
_OCCULT_TABLE = 512
_PHASE_NORM = 1.0 + 1e-6 * (341.0 - 174.4)
_GL_NODES = (
    -9.97263861849481570e-01,
    -9.85611511545268382e-01,
    -9.64762255587506390e-01,
    -9.34906075937739667e-01,
    -8.96321155766052091e-01,
    -8.49367613732569970e-01,
    -7.94483795967942386e-01,
    -7.32182118740289711e-01,
    -6.63044266930215231e-01,
    -5.87715757240762304e-01,
    -5.06899908932229359e-01,
    -4.21351276130635333e-01,
    -3.31868602282127667e-01,
    -2.39287362252137065e-01,
    -1.44471961582796488e-01,
    -4.83076656877383243e-02,
    4.83076656877383243e-02,
    1.44471961582796488e-01,
    2.39287362252137065e-01,
    3.31868602282127667e-01,
    4.21351276130635333e-01,
    5.06899908932229359e-01,
    5.87715757240762304e-01,
    6.63044266930215231e-01,
    7.32182118740289711e-01,
    7.94483795967942386e-01,
    8.49367613732569970e-01,
    8.96321155766052091e-01,
    9.34906075937739667e-01,
    9.64762255587506390e-01,
    9.85611511545268382e-01,
    9.97263861849481570e-01,
)
_GL_WEIGHTS = (
    7.01861000947050576e-03,
    1.62743947309057432e-02,
    2.53920653092620241e-02,
    3.42738629130217645e-02,
    4.28358980222268357e-02,
    5.09980592623760914e-02,
    5.86840934785355650e-02,
    6.58222227763616829e-02,
    7.23457941088483381e-02,
    7.81938957870702278e-02,
    8.33119242269467070e-02,
    8.76520930044037833e-02,
    9.11738786957637798e-02,
    9.38443990808045109e-02,
    9.56387200792747083e-02,
    9.65400885147276594e-02,
    9.65400885147276594e-02,
    9.56387200792747083e-02,
    9.38443990808045109e-02,
    9.11738786957637798e-02,
    8.76520930044037833e-02,
    8.33119242269467070e-02,
    7.81938957870702278e-02,
    7.23457941088483381e-02,
    6.58222227763616829e-02,
    5.86840934785355650e-02,
    5.09980592623760914e-02,
    4.28358980222268357e-02,
    3.42738629130217645e-02,
    2.53920653092620241e-02,
    1.62743947309057432e-02,
    7.01861000947050576e-03,
)
_OCCULT_CACHE: dict[float, list[float]] = {}
_TRANSIT_CADENCES: list[list[tuple[list[float], list[float], float, float]]] = []


def _blocked_light(separation: float, radius_ratio: float) -> float:
    if separation >= 1.0 + radius_ratio:
        return 0.0

    def intensity(r: float) -> float:
        mu = math.sqrt(max(0.0, 1.0 - r * r))
        return 1.0 - _TRANSIT_U1 * (1.0 - mu) - _TRANSIT_U2 * (1.0 - mu) * (1.0 - mu)

    def integrate(lo: float, hi: float, covered: bool) -> float:
        if hi <= lo:
            return 0.0
        half = (hi - lo) / 2.0
        middle = (hi + lo) / 2.0
        total = 0.0
        for node, weight in zip(_GL_NODES, _GL_WEIGHTS):
            r = middle + half * node
            if covered:
                fraction = 1.0
            else:
                arg = (
                    r * r + separation * separation - radius_ratio * radius_ratio
                ) / (2.0 * r * separation)
                fraction = math.acos(max(-1.0, min(1.0, arg))) / math.pi
            total += weight * 2.0 * r * intensity(r) * fraction
        return total * half

    if separation <= 0.0:
        return integrate(0.0, min(radius_ratio, 1.0), True) / (
            1.0 - _TRANSIT_U1 / 3.0 - _TRANSIT_U2 / 6.0
        )
    full = max(0.0, min(1.0, radius_ratio - separation))
    partial_lo = max(separation - radius_ratio, full)
    partial_hi = min(separation + radius_ratio, 1.0)
    return (integrate(0.0, full, True) + integrate(partial_lo, partial_hi, False)) / (
        1.0 - _TRANSIT_U1 / 3.0 - _TRANSIT_U2 / 6.0
    )


def _orbit_factors(phase: float) -> tuple[float, float]:
    f0 = math.pi / 2.0 - _TRANSIT_W
    e0 = 2.0 * math.atan(
        math.sqrt((1.0 - _TRANSIT_E) / (1.0 + _TRANSIT_E))
        * (math.sin(f0 / 2.0) / math.cos(f0 / 2.0))
    )
    mean = e0 - _TRANSIT_E * math.sin(e0) + 2.0 * math.pi * phase
    anomaly = mean
    for _ in range(5):
        anomaly -= (anomaly - _TRANSIT_E * math.sin(anomaly) - mean) / (
            1.0 - _TRANSIT_E * math.cos(anomaly)
        )
    true_anomaly = 2.0 * math.atan(
        math.sqrt((1.0 + _TRANSIT_E) / (1.0 - _TRANSIT_E))
        * (math.sin(anomaly / 2.0) / math.cos(anomaly / 2.0))
    )
    return 1.0 - _TRANSIT_E * math.cos(anomaly), math.sin(true_anomaly + _TRANSIT_W)


def _phase_curve_terms(phase: float) -> tuple[float, float]:
    angle = 2.0 * math.pi * phase
    star = 1.0 + 1e-6 * (
        21.0 * math.sin(angle)
        - 4.0 * math.sin(2.0 * angle)
        - 14.0 * math.sin(3.0 * angle)
        - 190.5 * math.cos(2.0 * angle)
        - 3.9 * math.cos(3.0 * angle)
    )
    planet = 1e-6 * (341.0 - 174.4 - 174.4 * math.cos(angle))
    return star, planet


def _cadence(phase: float) -> tuple[list[float], list[float], float, float]:
    exposure = 120.0 / 86400.0 / _TRANSIT_PERIOD_DAYS
    radius_over_a: list[float] = []
    projection: list[float] = []
    last = _EXPOSURE_SAMPLES - 1
    for step in range(_EXPOSURE_SAMPLES):
        sample_phase = phase - 0.5 * exposure + exposure * step / last
        radius, sine = _orbit_factors(sample_phase)
        radius_over_a.append(radius)
        projection.append(sine)
    star, planet = _phase_curve_terms(phase)
    return radius_over_a, projection, star, planet


def _table_for(radius_ratio: float) -> list[float]:
    cached = _OCCULT_CACHE.get(radius_ratio)
    if cached is not None:
        return cached
    z_max = 1.0 + radius_ratio
    table = [
        _blocked_light(z_max * index / (_OCCULT_TABLE - 1), radius_ratio)
        for index in range(_OCCULT_TABLE)
    ]
    _OCCULT_CACHE[radius_ratio] = table
    return table


def _lookup_blocked(
    table: list[float], radius_ratio: float, separation: float
) -> float:
    if separation >= 1.0 + radius_ratio:
        return 0.0
    z_max = 1.0 + radius_ratio
    scaled = (separation / z_max) * (_OCCULT_TABLE - 1)
    index = math.floor(scaled)
    if index >= _OCCULT_TABLE - 1:
        return table[_OCCULT_TABLE - 1]
    frac = scaled - index
    i1 = index
    i0 = max(i1 - 1, 0)
    i2 = min(i1 + 1, _OCCULT_TABLE - 1)
    i3 = min(i1 + 2, _OCCULT_TABLE - 1)
    p0, p1, p2, p3 = table[i0], table[i1], table[i2], table[i3]
    a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3
    b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
    c = -0.5 * p0 + 0.5 * p2
    return ((a * frac + b) * frac + c) * frac + p1


def _cosine_inclination(a_over_r: float, impact: float) -> float:
    return (
        impact
        / a_over_r
        * (1.0 + _TRANSIT_E * math.sin(_TRANSIT_W))
        / (1.0 - _TRANSIT_E * _TRANSIT_E)
    )


def _separation(
    a_over_r: float, cos_inc: float, radius_over_a: float, projection: float
) -> float:
    if projection <= 0.0:
        # Behind the star, the planet covers no light.
        return math.inf
    radius = a_over_r * radius_over_a
    return radius * math.sqrt(
        max(0.0, 1.0 - (1.0 - cos_inc * cos_inc) * projection * projection)
    )


def transit(p: Sequence[float], row: Sequence[float]) -> float:
    cadences = _TRANSIT_CADENCES[int(row[3])]
    table = _table_for(p[0])
    cos_inc = _cosine_inclination(p[2], p[1])
    total = 0.0
    for radius_over_a, projection, star, planet in cadences:
        occulted = 0.0
        covered = False
        samples = []
        for radius, sine in zip(radius_over_a, projection):
            z = _separation(p[2], cos_inc, radius, sine)
            samples.append(z)
            if z < 1.0 + p[0]:
                covered = True
        if covered:
            occulted = (
                sum(_lookup_blocked(table, p[0], z) for z in samples)
                / _EXPOSURE_SAMPLES
            )
        total += ((1.0 - occulted) * star + planet) / _PHASE_NORM - 1.0
    return total / len(cadences) + p[3]


def rotation(p: Sequence[float], row: Sequence[float]) -> float:
    radius, _, _, gas, disk = row
    x = radius / p[2]
    halo = (
        math.pi
        * 4.30091e-6
        * p[1]
        * 1e7
        * p[2] ** 3
        / radius
        * (math.log((1 + x) ** 2 * (1 + x * x)) - 2 * math.atan(x))
    )
    return math.sqrt(max(0, gas**2 + p[0] * disk**2 + halo))


def supernova(p: Sequence[float], row: Sequence[float]) -> float:
    z = row[0]

    def inv_e(zz: float) -> float:
        zp1 = 1 + zz
        return 1 / math.sqrt(p[0] * zp1**3 + (1 - p[0]) * zp1 ** (3 * (1 + p[1])))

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
        anomaly -= (anomaly - p[2] * math.sin(anomaly) - mean) / (
            1 - p[2] * math.cos(anomaly)
        )
    denominator = 1 - p[2] * math.cos(anomaly)
    cos_true = (math.cos(anomaly) - p[2]) / denominator
    sin_true = math.sqrt(1 - p[2] ** 2) * math.sin(anomaly) / denominator
    return (
        p[5]
        + p[6] * row[3]
        + p[1]
        * (
            cos_true * math.cos(p[3])
            - sin_true * math.sin(p[3])
            + p[2] * math.cos(p[3])
        )
    )


# Starts, limits and start steps mirror ParamSpec in
# examples/astro_shared/fit.rs. The step tuple is in the same order.
CASES = {
    "blazar": (
        blazar,
        (3, 2.2, 0, 0),
        ((0, None), (0.5, 5), (-0.5, 0.5), (-0.5, 0.5)),
        (0.3, 0.1, 0.02, 0.01),
    ),
    "transit": (
        transit,
        (0.097, 0.33, 3.55, 0),
        ((0.01, 0.2), (0, 1), (1, 8), (None, None)),
        (0.005, 0.05, 0.2, 0.0001),
    ),
    "rotation": (
        rotation,
        (0.5, 1, 4),
        ((0, 2), (0.01, None), (0.1, None)),
        (0.1, 0.1, 0.3),
    ),
    "supernova": (
        supernova,
        (0.3, -1, -19.3),
        ((0.05, 0.95), (-2, -0.2), (None, None)),
        (0.02, 0.05, 0.02),
    ),
    "radial_velocity": (
        radial_velocity,
        (4.23, 55, 0, 0, 0, 0, 0),
        (
            (3.5, 5),
            (0, None),
            (None, None),
            (None, None),
            (None, None),
            (None, None),
            (None, None),
        ),
        (0.01, 2.0, 0.1, 0.1, 0.1, 2.0, 2.0),
    ),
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


def fitted_value(fit: Minuit) -> float:
    """Return the function value of a fit. A fit without one stops the check."""
    if fit.fval is None:
        raise SystemExit("iminuit gave no function value")
    return fit.fval


def compare_errors(
    parameters: Sequence[Mapping[str, Any]],
    errors: Mapping[str, float],
    fixed: Mapping[str, bool],
) -> tuple[float, str]:
    """Return the largest relative difference of the fresh HESSE errors and its parameter.

    A free parameter without a finite error in the reference, and a fixed one
    with an error, give infinity, so the check fails.
    """
    worst = (0.0, "")
    for parameter in parameters:
        name, expected = parameter["name"], parameter["hesse_fresh"]
        if fixed[name]:
            difference = 0.0 if expected is None else math.inf
        elif (
            expected is None
            or not math.isfinite(expected)
            or not math.isfinite(errors[name])
        ):
            difference = math.inf
        else:
            difference = abs(errors[name] - expected) / max(abs(expected), 1e-12)
        if difference > worst[0]:
            worst = (difference, name)
    return worst


def read_rows(name: str) -> list[tuple[float, ...]]:
    """Return the data table of a case. The transit also gets its exposure samples."""
    with (ROOT / name / "data.csv").open() as source:
        rows = [tuple(map(float, row)) for row in list(csv.reader(source))[1:]]
    if name != "transit":
        return rows
    _TRANSIT_CADENCES.clear()
    _OCCULT_CACHE.clear()
    with (ROOT / "transit" / "samples.csv").open() as source:
        for line in csv.reader(source):
            _TRANSIT_CADENCES.append([_cadence(float(phase)) for phase in line])
    if len(_TRANSIT_CADENCES) != len(rows):
        raise SystemExit("transit samples.csv row count does not match data.csv")
    return [row + (float(index),) for index, row in enumerate(rows)]


def compare_contour(
    name: str, chi2: Callable[..., float], reference: Mapping[str, Any], minimum: float
) -> tuple[bool, float]:
    """Check the contour points of the reference and return the largest distance from their level.

    Contour points must lie on the profiled level: fixing both axes at a
    point and minimising the rest must give the reference chi2 plus the
    errordef level of 1, and every point must sit inside the fit limits of
    its axes.
    """
    _, _, limits, steps = CASES[name]
    names = [parameter["name"] for parameter in reference["parameters"]]
    axes = reference["contour_axes"]
    passed = len(reference["contour"]) == 8
    max_dev = 0.0
    for point in reference["contour"]:
        starts = [parameter["value"] for parameter in reference["parameters"]]
        for axis, coord in zip(axes, point):
            lo, hi = limits[axis]
            if (lo is not None and lo > coord) or (hi is not None and coord > hi):
                passed = False
            starts[axis] = coord
        profile = make_fit(name, chi2, tuple(starts), steps, limits, names)
        profile.strategy = 1
        for axis in axes:
            profile.fixed[names[axis]] = True
        profile.migrad()
        dev = abs(fitted_value(profile) - minimum - 1.0)
        if math.isnan(dev) or dev > max_dev:
            max_dev = dev
        passed = passed and profile.valid and not (dev > 0.01 or math.isnan(dev))
    return passed, max_dev


def compare_case(name: str) -> bool:
    """Fit one case with iminuit, print the differences from the reference and return the result."""
    model, starts, limits, steps = CASES[name]
    rows = read_rows(name)
    reference = json.loads((ROOT / name / "reference.json").read_text())
    names = [p["name"] for p in reference["parameters"]]

    def chi2(*parameters: float) -> float:
        return sum(((row[1] - model(parameters, row)) / row[2]) ** 2 for row in rows)

    fit = make_fit(name, chi2, starts, steps, limits, names)
    fit.strategy = 2
    fit.migrad()
    chi2_rel = abs(fitted_value(fit) - reference["chi2"]) / max(
        abs(reference["chi2"]), 1e-12
    )
    chi2_ok = math.isfinite(chi2_rel) and chi2_rel <= 1e-6
    fresh = make_fit(
        name,
        chi2,
        tuple(p["value"] for p in reference["parameters"]),
        steps,
        limits,
        names,
    )
    fresh.strategy = 1
    fresh.hesse()

    max_value = 0.0
    worst_value = ""
    max_error, worst_error = compare_errors(
        reference["parameters"],
        fresh.errors.to_dict(),
        dict(zip(names, map(bool, fresh.fixed))),
    )
    for parameter in reference["parameters"]:
        key = parameter["name"]
        value = parameter["value"]
        rel = abs(fit.values[key] - value) / max(abs(value), 1e-12)
        if math.isnan(rel) or rel > max_value:
            max_value, worst_value = rel, key
    contour_ok, max_contour_dev = compare_contour(
        name, chi2, reference, fitted_value(fit)
    )
    passed = (
        fit.valid
        and fresh.valid
        and chi2_ok
        and max_value <= 1e-6
        and max_error <= 1e-4
    )
    passed = passed and contour_ok
    print(
        f"{name}: valid={fit.valid}, fresh_valid={fresh.valid}, "
        f"chi2 rel={chi2_rel:.3g}, max value rel={max_value:.3g} ({worst_value}), "
        f"max fresh error rel={max_error:.3g} ({worst_error}), "
        f"contour profile dev={max_contour_dev:.3g}, pass={passed}"
    )
    return passed


def main() -> None:
    successes = sum(compare_case(name) for name in CASES)
    print(f"{successes}/5 passed")
    if successes != 5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
