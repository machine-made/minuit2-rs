# SPDX-License-Identifier: LGPL-2.1-or-later
"""Independent iminuit check of the five native astronomy fits."""

import csv
import json
import math
from pathlib import Path

from iminuit import Minuit

ROOT = Path(__file__).resolve().parents[2] / "examples/data/astro"


def crab(p, row):
    energy = row[0]
    le = math.log(energy)
    return p[0] * math.exp(-p[1] * le - p[2] * le * le - p[3] * energy)


def transit(p, row):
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


def rotation(p, row):
    radius, _, _, gas, disk = row
    x = radius / p[2]
    halo = math.pi * 4.30091e-6 * p[1] * 1e7 * p[2]**3 / radius * (math.log((1 + x)**2 * (1 + x*x)) - 2 * math.atan(x))
    return math.sqrt(max(0, gas**2 + p[0] * disk**2 + halo))


def supernova(p, row):
    z = row[0]
    def inv_e(zz):
        zp1 = 1 + zz
        return 1 / math.sqrt(p[0] * zp1**3 + (1 - p[0]) * zp1**(3 * (1 + p[1])))
    step = z / 64
    summation = inv_e(0) + inv_e(z)
    for i in range(1, 64):
        summation += (2 if i % 2 == 0 else 4) * inv_e(i * step)
    distance = (299792.458 / 70) * (1 + z) * step * summation / 3
    return 5 * math.log10(distance) + 25 + p[2]


def radial_velocity(p, row):
    mean = 2 * math.pi * row[0] / p[0] + p[4]
    anomaly = mean
    for _ in range(12):
        anomaly -= (anomaly - p[2] * math.sin(anomaly) - mean) / (1 - p[2] * math.cos(anomaly))
    denominator = 1 - p[2] * math.cos(anomaly)
    cos_true = (math.cos(anomaly) - p[2]) / denominator
    sin_true = math.sqrt(1 - p[2]**2) * math.sin(anomaly) / denominator
    return p[5] + p[1] * (cos_true * math.cos(p[3]) - sin_true * math.sin(p[3]) + p[2] * math.cos(p[3]))


CASES = {
    "crab": (crab, (3, 2.5, 0, 0), ((0, None), (0.5, 5), (-0.5, 0.5), (-0.5, 0.5))),
    "transit": (transit, (0.1, 0.3, 3.5, 0), ((0.01, 0.2), (0, 1), (1, 8), (None, None))),
    "rotation": (rotation, (0.5, 1, 4), ((0, 2), (0.01, None), (0.1, None))),
    "supernova": (supernova, (0.3, -1, -19.3), ((0.05, 0.95), (-2, -0.2), (None, None))),
    "radial_velocity": (radial_velocity, (4.23, 55, 0, 0, 0, 0), ((3.5, 5), (0, None), (None, None), (None, None), (None, None), (None, None))),
}


def main():
    successes = 0
    for name, (model, starts, limits) in CASES.items():
        with (ROOT / name / "data.csv").open() as source:
            rows = [tuple(map(float, row)) for row in list(csv.reader(source))[1:]]
        reference = json.loads((ROOT / name / "reference.json").read_text())

        def chi2(*parameters):
            return sum(((row[1] - model(parameters, row)) / row[2])**2 for row in rows)

        fit = Minuit(chi2, *starts, name=[p["name"] for p in reference["parameters"]])
        fit.errordef = 1
        fit.strategy = 2
        fit.tol = 1e-8
        for index, bound in enumerate(limits):
            fit.limits[index] = bound
        if name == "radial_velocity":
            fit.fixed["eccentricity"] = True
            fit.fixed["omega_rad"] = True
        fit.migrad()
        fit.hesse()
        max_value = 0.0
        max_error = 0.0
        for parameter in reference["parameters"]:
            key = parameter["name"]
            value = parameter["value"]
            error = parameter["hesse"]
            max_value = max(max_value, abs(fit.values[key] - value) / max(abs(value), 1e-12))
            if not fit.fixed[key]:
                max_error = max(max_error, abs(fit.errors[key] - error) / max(abs(error), 1e-12))
        passed = fit.valid and max_value <= 1e-6 and max_error <= 1e-4
        successes += passed
        print(f"{name}: valid={fit.valid}, max value rel={max_value:.3g}, max error rel={max_error:.3g}, pass={passed}")
    print(f"{successes}/5 passed")
    if successes != 5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
