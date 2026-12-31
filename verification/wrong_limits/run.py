#!/usr/bin/env python3
"""
Count the wrong results at parameter limits in ROOT and in two revisions.

Usage: python3 -I verification/wrong_limits/run.py RUNNER OLD [NEW]

RUNNER is the program of tools/random_fits_cpp. The first lines of
scripts/refresh_random_fits.py show how to build it. OLD and NEW are Git revisions. NEW defaults
to HEAD. Uncommitted changes do not count, except in `tests/random_fits`, which runs the fits.

There are 12,000 fits with Migrad, and 3,000 with MINOS and contours. The starts are random, with
fixed seeds. The checks use formulas, and no minimizer:

- A fit is at a wrong limit if the function has a lower value a little further inside.
- A MINOS error is right if the profile of the function crosses the level within 2 percent of it.

The script builds and runs the code of both revisions. Use only revisions that you trust.
It needs NumPy.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import io
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parents[2]
FITS = Path("tests") / "random_fits"
TEST = [
    "cargo",
    "test",
    "--release",
    "--quiet",
    "--test",
    "random_fits",
    "random_fits_match_root",
]

Case = dict[str, Any]
Result = dict[str, Any]
Value = Callable[[list[float]], float]
Gradient = Callable[[list[float]], list[float]]
Array = NDArray[np.float64]


def rounded(value: float) -> float:
    return float(f"{value:.4g}")


def random_limits(
    rng: random.Random, parameter: Case, share: float, widest: float
) -> None:
    """Give a share of the parameters a lower limit, an upper limit, or both."""
    if rng.random() < share:
        sides = rng.randrange(3)
        if sides != 1:
            parameter["lower"] = rounded(
                parameter["value"] - 10 ** rng.uniform(-2, widest)
            )
        if sides != 0:
            parameter["upper"] = rounded(
                parameter["value"] + 10 ** rng.uniform(-2, widest)
            )


def migrad_cases(seed: int, count: int) -> list[Case]:
    """Return fits from random starts, with all four kinds of derivatives."""
    rng, cases = random.Random(seed), []
    for number in range(count):
        model = rng.choice(["quadratic", "valley", "valley", "well"])
        case: Case = {
            "id": number,
            "model": model,
            "derivatives": rng.choice([0, 0, 3, 2, 1]),
            "up": rng.choice([0.5, 1.0, 4.0, 100.0, 0.001]),
            "strategy": rng.randrange(3),
            "tolerance": rng.choice([0.1, 0.1, 0.01, 1e-3, 1e-8, 1.0, 10.0]),
            "method": "migrad",
        }
        if model == "valley":
            case["constants"] = [
                rounded(rng.uniform(-3, 3)),
                rounded(rng.uniform(-2, 2)),
                rounded(10 ** rng.uniform(0, 3)),
            ]
        parameters = []
        for _ in range(3 if model == "quadratic" else 2):
            parameter = {
                "value": rounded(rng.gauss(0, rng.choice([1, 3, 10]))),
                "error": rng.choice(
                    [0.1, 0.01, 1.0, rounded(10 ** rng.uniform(-4, 0.5))]
                ),
            }
            random_limits(rng, parameter, 0.6, 1.5)
            parameters.append(parameter)
        if rng.random() < 0.1:
            parameters[rng.randrange(len(parameters))]["fixed"] = True
        case["parameters"] = parameters
        if rng.random() < 0.3:
            case["hesse"] = True
        cases.append(case)
    return cases


def minos_cases(seed: int, count: int) -> list[Case]:
    """Return fits near the minimum, with MINOS errors and, for half of them, a contour."""
    rng, cases = random.Random(seed), []
    for number in range(count):
        model = rng.choice(["quadratic", "correlated", "decay"])
        size = rng.choice([2, 3, 4]) if model == "correlated" else 3
        case: Case = {
            "id": number,
            "model": model,
            "up": rng.choice(
                [1.0, 4.0, 10.0, 100.0] if model == "decay" else [0.5, 1.0, 4.0, 100.0]
            ),
            "strategy": rng.randrange(3),
            "tolerance": rng.choice([0.1, 0.1, 0.01]),
            "method": "migrad",
        }
        if model == "correlated":
            case["constants"] = [
                rng.choice([0.9, -0.9, 0.99, 0.998, 0.5]),
                rounded(rng.uniform(-2, 2)),
            ]
        centers = {"quadratic": [1, -2, 0.5], "decay": [2, 0.6, 0.2]}.get(model)
        parameters = []
        for center in centers or [case["constants"][1]] * size:
            spread = rng.choice([0.1, 0.3] if model == "decay" else [0.1, 1, 3])
            parameter = {
                "value": rounded(center + rng.gauss(0, spread)),
                "error": rng.choice([0.1, 0.01, 1.0]),
            }
            if model == "decay" and len(parameters) == 1:
                parameter["value"] = abs(parameter["value"])
            random_limits(rng, parameter, 0.5, 1)
            parameters.append(parameter)
        case["parameters"] = parameters
        case["minos"] = [0, 1]
        if rng.random() < 0.5:
            case["contour"] = [0, 1, 8]
        cases.append(case)
    return cases


def load_refresh_script() -> ModuleType:
    """Load the script that runs ROOT for the cases of `tests/random_fits`."""
    path = REPO_ROOT / "scripts" / "refresh_random_fits.py"
    spec = importlib.util.spec_from_file_location("refresh_random_fits", path)
    if spec is None or spec.loader is None:
        sys.exit(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.cache
def fit_program() -> dict[Path, bytes]:
    """Read the fit program once, so all revisions run the same one if the working tree changes."""
    folder = REPO_ROOT / FITS
    return {
        path.relative_to(folder): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


def our_results(revision: str, cases: list[Case]) -> list[Result]:
    """Run the fits with a revision, but with the fit program of the working tree."""
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        source = work / "source"
        archive = subprocess.check_output(
            ["git", "archive", "--format=tar", revision], cwd=REPO_ROOT
        )
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(source, filter="data")
        shutil.rmtree(source / FITS, ignore_errors=True)
        for name, content in fit_program().items():
            path = source / FITS / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        (source / FITS / "cases.json").write_text(
            json.dumps({"reference": {}, "cases": cases})
        )
        path = work / "results.json"
        environment = {
            **os.environ,
            "CARGO_TARGET_DIR": str(work / "target"),
            "RANDOM_FITS_RESULTS": str(path),
        }
        # The test compares with ROOT, so it fails here. It writes the results before that.
        run = subprocess.run(
            TEST,
            check=False,
            cwd=source,
            env=environment,
            capture_output=True,
            text=True,
        )
        if not path.is_file():
            sys.exit(f"{revision} gives no results\n{run.stderr}")
        results = json.loads(path.read_text())
    if len(results) != len(cases):
        sys.exit(f"{revision} gives {len(results)} results for {len(cases)} fits")
    return results


def objective(case: Case) -> tuple[Value, Gradient]:
    """Return the function of a Migrad case and its gradient."""
    if case["model"] == "quadratic":

        def value(p: list[float]) -> float:
            x, y, z = p[0] - 1, p[1] + 2, p[2] - 0.5
            return 3 * x * x + 2 * y * y + z * z + x * y + 0.5 * y * z

        def gradient(p: list[float]) -> list[float]:
            x, y, z = p[0] - 1, p[1] + 2, p[2] - 0.5
            return [6 * x + y, 4 * y + x + 0.5 * z, 2 * z + 0.5 * y]

    elif case["model"] == "valley":
        bend, center, wall = case["constants"]

        def value(p: list[float]) -> float:
            return wall * (p[1] - bend * p[0] ** 2) ** 2 + (center - p[0]) ** 2

        def gradient(p: list[float]) -> list[float]:
            off = p[1] - bend * p[0] ** 2
            return [-4 * wall * bend * off * p[0] - 2 * (center - p[0]), 2 * wall * off]

    else:

        def value(p: list[float]) -> float:
            return (p[0] ** 2 - 1) ** 2 + 0.3 * p[0] + 4 * p[1] ** 2 + p[0] * p[1]

        def gradient(p: list[float]) -> list[float]:
            return [4 * p[0] * (p[0] ** 2 - 1) + 0.3 + p[1], 8 * p[1] + p[0]]

    return value, gradient


def is_valid(fit: Result) -> bool:
    # A value that is not a finite number is a string in the results.
    return fit["valid"] and not any(isinstance(value, str) for value in fit["values"])


def is_at_wrong_limit(case: Case, fit: Result) -> bool:
    """Tell if the function is lower inside a limit that the fit is close to."""
    value, gradient = objective(case)
    point = fit["values"]
    slopes, here = gradient(point), value(point)
    goal = max(
        0.002 * max(case["tolerance"] * case["up"], 2e-8), 1e-12 * (1 + abs(here))
    )
    for i, parameter in enumerate(case["parameters"]):
        if parameter.get("fixed"):
            continue
        both = "lower" in parameter and "upper" in parameter
        width = parameter["upper"] - parameter["lower"] if both else 1
        for side, inside in (("lower", 1), ("upper", -1)):
            if side not in parameter:
                continue
            limit = parameter[side]
            if abs(point[i] - limit) < 0.01 * width and inside * slopes[i] < 0:
                for share in np.logspace(-6, -0.3, 40):
                    other = [
                        *point[:i],
                        limit + inside * width * share,
                        *point[i + 1 :],
                    ]
                    if value(other) < here - goal:
                        return True
    return False


def ranges(case: Case) -> list[tuple[float, float]]:
    return [
        (p.get("lower", -np.inf), p.get("upper", np.inf)) for p in case["parameters"]
    ]


def quadratic_profile(case: Case, held: int, places: Array) -> Array:
    """Return the lowest value of a quadratic form with one parameter held at each place."""
    size = len(case["parameters"])
    if case["model"] == "quadratic":
        matrix, center = (
            np.array([[3, 0.5, 0], [0.5, 2, 0.25], [0, 0.25, 1]]),
            [1, -2, 0.5],
        )
    else:
        share, middle = case["constants"]
        matrix, center = np.eye(size) - share / size, [middle] * size
    limits = [(low - c, high - c) for (low, high), c in zip(ranges(case), center)]
    others = [i for i in range(size) if i != held]
    lowest = np.full(len(places), np.inf)
    # Each other parameter is at its lower limit, at its upper limit, or inside.
    for choice in itertools.product((0, 1, 2), repeat=len(others)):
        at_limit = {
            i: limits[i][0] if end == 0 else limits[i][1]
            for i, end in zip(others, choice)
            if end < 2
        }
        if not all(np.isfinite(limit) for limit in at_limit.values()):
            continue
        point = np.zeros((size, len(places)))
        point[held] = places - center[held]
        for i, limit in at_limit.items():
            point[i] = limit
        fits = np.full(len(places), True)
        inside = [i for i in others if i not in at_limit]
        if inside:
            point[inside] = np.linalg.solve(
                matrix[np.ix_(inside, inside)], -(matrix @ point)[inside]
            )
            for i in inside:
                fits &= (point[i] >= limits[i][0] - 1e-12) & (
                    point[i] <= limits[i][1] + 1e-12
                )
        value = np.einsum("ik,ij,jk->k", point, matrix, point)
        lowest = np.where(fits, np.minimum(lowest, value), lowest)
    return lowest


TIMES = 0.5 * np.arange(12)
DATA = 2 / (1 + 0.7 * TIMES) + 0.3 + 0.05 * ((np.arange(12) * 7) % 5 - 2)
# The curve of the model `decay` has a pole at a rate of -1 / 5.5.
POLE = -1 / 5.5 + 1e-8


def decay_profile(case: Case, held: int, places: Array) -> Array:
    """Return the lowest value of the model `decay` with one of the first two parameters held.

    The model is `a / (1 + b t) + c`. It is linear in `a` and `c`, so only `b` needs a scan.
    """
    amplitude, rate, offset = ranges(case)

    def value(a: Array, b: Array, c: Array) -> Array:
        rest = DATA - a[..., None] / (1 + b[..., None] * TIMES) - c[..., None]
        return (rest**2).sum(-1) / 0.05**2

    def at_rate(b: Array) -> Array:
        curve = 1 / (1 + b[..., None] * TIMES)

        def best_c(a: Array) -> Array:
            return np.clip((DATA - a[..., None] * curve).mean(-1), *offset)

        if held == 0:
            a = np.broadcast_to(places[:, None], b.shape)
            return value(a, b, best_c(a))
        spread = curve - curve.mean(-1, keepdims=True)
        # The best amplitude for a free offset, and for an offset at each of its limits.
        found = [(spread * DATA).sum(-1) / (spread**2).sum(-1)]
        found += [
            (curve * (DATA - limit)).sum(-1) / (curve**2).sum(-1)
            for limit in offset
            if np.isfinite(limit)
        ]
        amplitudes = [np.clip(a, *amplitude) for a in found]
        return np.min([value(a, b, best_c(a)) for a in amplitudes], axis=0)

    if held == 1:
        return at_rate(places[:, None])[:, 0]
    low, high = max(POLE, rate[0]), min(1e4, rate[1])
    steps = np.linspace(np.log(low - POLE + 1e-9), np.log(high - POLE + 1e-9), 200)
    steps = np.broadcast_to(steps, (len(places), 200))
    lowest = np.full(len(places), np.inf)
    for _ in range(3):
        values = at_rate(np.clip(np.exp(steps) + POLE - 1e-9, low, high))
        lowest = np.minimum(lowest, values.min(axis=1))
        best = values.argmin(axis=1)[:, None]
        # Look closer between the neighbours of the best rate.
        left = np.take_along_axis(steps, np.maximum(best - 1, 0), 1)
        right = np.take_along_axis(steps, np.minimum(best + 1, steps.shape[-1] - 1), 1)
        steps = left + (right - left) * np.linspace(0, 1, 25)
    return lowest


def is_right_error(
    case: Case, fit: Result, parameter: int, side: int, error: float
) -> bool:
    """Tell if a MINOS error ends where the profile first crosses the level."""
    profile = decay_profile if case["model"] == "decay" else quadratic_profile
    start, level, sign = (
        fit["values"][parameter],
        fit["fval"] + case["up"],
        (-1, 1)[side],
    )
    limit = ranges(case)[parameter][side]
    if case["model"] == "decay" and parameter == 1 and side == 0:
        limit = max(limit, POLE)
    # Small steps up to the error, then longer ones, to more than a thousand times the error.
    steps = np.concatenate([[0], 0.05 * np.cumsum(1.15 ** np.arange(60))]) * max(
        abs(error), 1e-6
    )
    places = start + sign * steps
    places = np.maximum(places, limit) if sign < 0 else np.minimum(places, limit)
    # If the profile stays below the level up to the limit, the error ends there.
    exact = limit - start
    for _ in range(3):
        above = profile(case, parameter, places) > level
        if not above.any():
            break
        first = int(above.argmax())
        exact = places[first] - start
        places = np.linspace(places[max(first - 1, 0)], places[first], 33)
    # Without a crossing and without a limit, no error is right.
    if not np.isfinite(exact):
        return False
    return bool(abs(error - exact) <= 0.02 * max(abs(exact), 1e-9) + 1e-9)


def count_minos(cases: list[Case], results: list[Result]) -> tuple[int, int, int]:
    """Return the numbers of wrong MINOS errors, invalid MINOS errors and empty contours."""
    wrong = invalid = empty = 0
    for case, result in zip(cases, results):
        fit = result["fit"]
        if not fit["valid"]:
            continue
        for parameter, minos in zip(case["minos"], result["minos"]):
            for side in range(2):
                if not minos["valid"][side]:
                    invalid += 1
                elif not is_right_error(
                    case, fit, parameter, side, minos["errors"][side]
                ):
                    wrong += 1
        empty += "contour" in case and not result["contour"]["points"]
    return wrong, invalid, empty


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Count the wrong results at parameter limits."
    )
    parser.add_argument("runner", type=Path)
    parser.add_argument("old")
    parser.add_argument("new", nargs="?", default="HEAD")
    args = parser.parse_args()

    fits = [case for seed in (1, 2, 3) for case in migrad_cases(seed, 4000)]
    minos = [case for seed in (1001, 1002) for case in minos_cases(seed, 1500)]
    cases = fits + minos
    root = load_refresh_script().root_results(args.runner.resolve(), cases)
    # The fit program compares with these results.
    for case, result in zip(cases, root):
        case["root"] = result
    before, after = our_results(args.old, cases), our_results(args.new, cases)

    print(f"{len(fits):,} fits, and {len(minos):,} with MINOS and contours")
    print(
        "| | valid at a wrong limit | wrong MINOS errors | invalid MINOS errors | empty contours |"
    )
    print("|---|---|---|---|---|")
    wrong = []
    for name, results in (("ROOT", root), (args.old, before), (args.new, after)):
        found = [
            is_valid(result["fit"]) and is_at_wrong_limit(case, result["fit"])
            for case, result in zip(fits, results)
        ]
        wrong.append(found)
        cells = (sum(found), *count_minos(minos, results[len(fits) :]))
        print(f"| {name} | " + " | ".join(f"{cell:,}" for cell in cells) + " |")

    right = still = failed = lost = more = most = 0
    _, wrong_before, wrong_after = wrong
    for i in range(len(fits)):
        old, new = before[i]["fit"], after[i]["fit"]
        if wrong_before[i]:
            failed += not is_valid(new)
            still += wrong_after[i]
            right += is_valid(new) and not wrong_after[i]
        elif is_valid(old):
            lost += not is_valid(new)
            more += new["calls"] > old["calls"]
            most = max(most, new["calls"] - old["calls"])
    print(
        f"Fits of {args.old} at a wrong limit: {right} are right in {args.new}, "
        f"{still} are still there, {failed} are not valid."
    )
    print(
        f"Other valid fits: {lost} are not valid in {args.new}, {more} take up to {most} more calls."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
