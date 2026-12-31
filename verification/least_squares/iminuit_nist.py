#!/usr/bin/env python3
"""
Count the NIST StRD fits that Migrad of iminuit solves.

Usage: uvx --with iminuit==2.34.0 python -I verification/least_squares/iminuit_nist.py

It runs the fits of tests/nist_least_squares.rs: the same 13 datasets, both NIST starts, the same
steps, and residuals divided by the certified residual standard deviation. A fit counts if it is
valid and each value is within 0.1 certified standard deviations.

The first line is for one run of Migrad, as `MnMigrad` does. The second one is for the default of
iminuit, which repeats a failed Migrad up to 5 times.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from math import cos, exp, pi, sin
from pathlib import Path

import iminuit

DATA = Path(__file__).resolve().parents[2] / "examples" / "data" / "nist"
Model = Callable[[Sequence[float], float], float]


def rational(p: Sequence[float], x: float) -> float:
    return (p[0] + p[1] * x + p[2] * x**2 + p[3] * x**3) / (
        1 + p[4] * x + p[5] * x**2 + p[6] * x**3
    )


def saturation(p: Sequence[float], x: float) -> float:
    return p[0] * (1 - exp(-p[1] * x))


def peaks(p: Sequence[float], x: float) -> float:
    first = p[2] * exp(-((x - p[3]) ** 2) / p[4] ** 2)
    return p[0] * exp(-p[1] * x) + first + p[5] * exp(-((x - p[6]) ** 2) / p[7] ** 2)


def cycles(p: Sequence[float], x: float) -> float:
    def cycle(a: float, b: float, period: float) -> float:
        return a * cos(2 * pi * x / period) + b * sin(2 * pi * x / period)

    return (
        p[0] + cycle(p[1], p[2], 12) + cycle(p[4], p[5], p[3]) + cycle(p[7], p[8], p[6])
    )


MODELS: dict[str, Model] = {
    "Misra1a": saturation,
    "Misra1b": lambda p, x: p[0] * (1 - (1 + p[1] * x / 2) ** -2),
    "Chwirut2": lambda p, x: exp(-p[0] * x) / (p[1] + p[2] * x),
    "Lanczos3": lambda p, x: sum(p[i] * exp(-p[i + 1] * x) for i in (0, 2, 4)),
    "Gauss1": peaks,
    "ENSO": cycles,
    "Kirby2": lambda p, x: (
        (p[0] + p[1] * x + p[2] * x**2) / (1 + p[3] * x + p[4] * x**2)
    ),
    "Hahn1": rational,
    "MGH09": lambda p, x: p[0] * (x**2 + x * p[1]) / (x**2 + x * p[2] + p[3]),
    "Thurber": rational,
    "BoxBOD": saturation,
    "Rat42": lambda p, x: p[0] / (1 + exp(p[1] - p[2] * x)),
    "Rat43": lambda p, x: p[0] / (1 + exp(p[1] - p[2] * x)) ** (1 / p[3]),
}


def solved(name: str, model: Model, repeats: int) -> list[bool]:
    """Fit one dataset from both starts."""
    # The first "Data:" line describes the columns, the second one is the head of the table.
    header, table = re.split(r"\nData:\s+y.*", (DATA / f"{name}.dat").read_text())
    # Start 1, start 2, certified value and standard deviation of each parameter.
    rows = [
        line.split("=")[1].split()
        for line in header.splitlines()
        if re.match(r"\s*b\d+\s*=", line)
    ]
    first, second, certified, deviations = zip(
        *([float(v) for v in row[:4]] for row in rows)
    )
    found = re.search(r"Residual Standard Deviation:\s*(\S+)", header)
    if found is None:
        raise ValueError(f"{name}: no residual standard deviation")
    sigma = float(found[1])
    points = [
        (float(x), float(y))
        for y, x in (line.split() for line in table.splitlines() if line.strip())
    ]

    def cost(p: Sequence[float]) -> float:
        try:
            return sum(((y - model(p, x)) / sigma) ** 2 for x, y in points)
        except (OverflowError, ZeroDivisionError):
            return math.inf

    results = []
    for start in (first, second):
        fit = iminuit.Minuit(cost, start)
        fit.errors = [max(0.1 * abs(value), 1e-4) for value in start]
        fit.migrad(iterate=repeats)
        errors = [abs(v - c) / d for v, c, d in zip(fit.values, certified, deviations)]
        results.append(fit.valid and max(errors) < 0.1)
    return results


def main() -> None:
    print(f"iminuit {iminuit.__version__}")
    for repeats in (1, 5):
        results = {name: solved(name, model, repeats) for name, model in MODELS.items()}
        missed = [
            f"{name} start {i + 1}"
            for name, both in results.items()
            for i, ok in enumerate(both)
            if not ok
        ]
        print(
            f"iterate={repeats}: {2 * len(MODELS) - len(missed)} of {2 * len(MODELS)}, missed: {', '.join(missed)}"
        )


if __name__ == "__main__":
    main()
