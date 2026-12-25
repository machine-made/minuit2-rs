#!/usr/bin/env python3
"""
Count the contours with points in the wrong order, in ROOT and in Git revisions.

Usage: python3 -I verification/contour_order/run.py RUNNER [REVISION ...]

RUNNER is the program of tools/random_fits_cpp. The first lines of
scripts/refresh_random_fits.py show how to build it. The default revision is HEAD.

There are 4,000 contours with 12 points. The function is `wall (y - bend x^2)^2 + (center - x)^2`,
a valley, from almost straight to strongly bent. In the coordinates `x - center` and
`sqrt(wall) (y - bend x^2)`, the contour is a circle with radius 1. The points are in order if they
go around this circle once.

The script builds and runs the code of the revisions. Use only revisions that you trust.
It needs NumPy.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

HELPER = Path(__file__).resolve().parents[1] / "wrong_limits" / "run.py"
# How strongly the valley bends: the product of `bend` and `sqrt(wall)`.
BENDS = (1, 2, 3, 4, 5, 6, 8, 10, 15, 30)
WALLS = (1, 10, 60, 200, 1000)


def load_helper() -> ModuleType:
    """Load the script that runs the fits in ROOT and in a revision."""
    spec = importlib.util.spec_from_file_location("wrong_limits", HELPER)
    if spec is None or spec.loader is None:
        sys.exit(f"Cannot load {HELPER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def valley_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for bend in BENDS:
        for i in range(400):
            wall = WALLS[i % 5] * (1 + 0.01 * (i // 5))
            center = round(-0.4 + 0.8 * ((i * 37) % 400) / 400, 4)
            cases.append(
                {
                    "id": len(cases),
                    "model": "valley",
                    "constants": [float(f"{bend / math.sqrt(wall):.6g}"), center, round(wall, 3)],
                    "up": 1.0,
                    "strategy": 1,
                    "tolerance": 0.1,
                    "method": "migrad",
                    "parameters": [{"value": 0.3, "error": 0.1}, {"value": 0.2, "error": 0.1}],
                    "minos": [0, 1],
                    "contour": [0, 1, 12],
                }
            )
    return cases


def is_in_order(case: dict[str, Any], points: list[list[float]]) -> bool:
    """Tell if the points go around the circle exactly once."""
    bend, center, wall = case["constants"]
    angles = [math.atan2(math.sqrt(wall) * (y - bend * x * x), x - center) for x, y in points]
    # Two ends can be the same point, so rounding can put one a little behind the other.
    turns = sum((b - a + 1e-9) % math.tau - 1e-9 for a, b in zip(angles, angles[1:] + angles[:1]))
    return abs(turns / math.tau - 1) < 1e-3


def main() -> int:
    parser = argparse.ArgumentParser(description="Count contours with points in the wrong order.")
    parser.add_argument("runner", type=Path)
    parser.add_argument("revisions", nargs="*", default=["HEAD"])
    args = parser.parse_args()

    helper = load_helper()
    cases = valley_cases()
    root = helper.load_refresh_script().root_results(args.runner.resolve(), cases)
    # The fit program compares with these results.
    for case, result in zip(cases, root):
        case["root"] = result
    columns = [("ROOT", root), *((name, helper.our_results(name, cases)) for name in args.revisions)]

    print(f"{len(cases):,} contours with 12 points")
    print("| | failed fits | wrong order | no points | mean number of calls |")
    print("|---|---|---|---|---|")
    for name, results in columns:
        # A fit that is not valid has no contour.
        contours = [(case, result["contour"]) for case, result in zip(cases, results) if "contour" in result]
        empty = sum(not contour["points"] for _, contour in contours)
        wrong = sum(
            bool(contour["points"]) and not is_in_order(case, contour["points"])
            for case, contour in contours
        )
        calls = [contour["calls"] for _, contour in contours]
        mean = f"{sum(calls) / len(calls):.0f}" if calls else "n/a"
        print(f"| {name} | {len(results) - len(contours):,} | {wrong:,} | {empty:,} | {mean} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
