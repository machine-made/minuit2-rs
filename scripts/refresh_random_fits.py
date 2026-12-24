#!/usr/bin/env python3
"""
Write ROOT's results of the random fits into tests/random_fits/cases.json.

Usage: python3 -I scripts/refresh_random_fits.py RUNNER

RUNNER is the program of tools/random_fits_cpp, built with ROOT 6.36.08:

    scripts/build_root_reference_runner.sh
    cmake -S tools/random_fits_cpp -B target/random_fits_cpp -DCMAKE_BUILD_TYPE=Release \\
        -DMinuit2_DIR="$PWD/third_party/root_ref_build/minuit2"
    cmake --build target/random_fits_cpp

To add a fit, add its input to cases.json and run this script. The script also runs our fits.
It keeps our result next to ROOT's for each part (`fit`, `minos`, `contour`, `hesse`) with a
reason in `why`. Without a reason, a part that differs from ROOT makes the test fail.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CASES = REPO_ROOT / "tests" / "random_fits" / "cases.json"
TEST = ["cargo", "test", "--quiet", "--test", "random_fits"]


def line(case: dict) -> str:
    """Return the input line of the ROOT runner for a case."""

    def counted(values: list) -> list:
        return [len(values), *values]

    words = [
        case["model"],
        *counted(case.get("constants", [])),
        case.get("derivatives", 0),
        case["up"],
        case["strategy"],
        case["tolerance"],
        case.get("max_calls", 0),
        case["method"],
        len(case["parameters"]),
    ]
    for p in case["parameters"]:
        limits = ["none" if p.get(side) is None else p[side] for side in ("lower", "upper")]
        words += [p["value"], p["error"], *limits, int(p.get("fixed", False))]
    words += counted(case.get("minos", [])) + counted(case.get("contour", []))
    return " ".join(map(str, [*words, int(case.get("hesse", False))]))


def root_results(runner: Path, cases: list[dict]) -> list[dict]:
    text = "".join(line(case) + "\n" for case in cases)
    output = subprocess.run(
        [runner], input=text, stdout=subprocess.PIPE, check=True, text=True
    ).stdout
    results = [json.loads(result) for result in output.splitlines()]
    if len(results) != len(cases):
        raise RuntimeError(f"ROOT gave {len(results)} results for {len(cases)} fits")
    return results


def our_results() -> list[dict]:
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "results.json"
        # The test can fail here: it still compares with the results from before.
        subprocess.run(
            TEST,
            cwd=REPO_ROOT,
            env={**os.environ, "RANDOM_FITS_RESULTS": str(path)},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return json.loads(path.read_text())


def pick(result: dict, name: str) -> object:
    """Return a part of a result, or one field of it for a name such as `fit.forced`."""
    part, _, field = name.partition(".")
    return result[part][field] if field else result[part]


def write(document: dict) -> None:
    """Write one case per line, so that a change shows which fits it touches."""
    lines = (json.dumps(case, separators=(",", ":")) for case in document["cases"])
    reference = json.dumps(document["reference"])
    CASES.write_text(f'{{"reference":{reference},"cases":[\n' + ",\n".join(lines) + "\n]}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh the results of the random fits.")
    parser.add_argument("runner", type=Path)
    args = parser.parse_args()

    document = json.loads(CASES.read_text())
    cases = document["cases"]
    for case, result in zip(cases, root_results(args.runner.resolve(), cases)):
        case["root"] = result
    write(document)
    for case, result in zip(cases, our_results()):
        case.pop("ours", None)
        if case.get("why"):
            case["ours"] = {name: pick(result, name) for name in case["why"]}
    write(document)
    return subprocess.run(TEST, cwd=REPO_ROOT, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
