"""Run a fixed set of upstream Minuit tests on the two Python classes.

Pass a trusted checkout of iminuit v2.34.0 and a new output directory.
Each backend gets a separate interpreter. pytest still uses the original
iminuit helpers and cost objects. A skip never counts as a match.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

CASES = (
    "tests/test_minuit.py",
    "tests/test_issue.py",
    "tests/test_analytical_derivatives.py",
    "tests/test_cost.py::test_BinnedNLL",
    "tests/test_cost.py::test_UnbinnedNLL",
)

# Hash the selected modules before running either implementation. These
# fingerprints refer to unmodified source files from the v2.34.0 tag.
MODULES = {
    "test_minuit.py": "36dc452230b025d8241d51c2cd56d94ab1726b7ee2c295c7ad92bc5e54df7a3b",
    "test_issue.py": "7987cdb9031278d90df2f310038892b704f0d7a4c44c9335695fcc24b1ee57cd",
    "test_analytical_derivatives.py": "df6343cde916bf6f3e021455df24aad45527cefe973f50ba842f30a26c08a2f7",
    "test_cost.py": "b044b6ff13710448a9e110e6ef1ed465c142d18ab43eb3a04a25dc9183c9b617",
}


class Outcomes:
    def __init__(self) -> None:
        self.rows: dict[str, str] = {}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call" or not report.passed:
            self.rows[report.nodeid] = (
                "xfail" if hasattr(report, "wasxfail") else report.outcome
            )


def run_backend(backend: str, output: Path) -> int:
    import iminuit

    if iminuit.__version__ != "2.34.0":
        raise RuntimeError("Install iminuit==2.34.0 for this comparison")
    if backend == "rust":
        import minuit2

        pytest.MonkeyPatch().setattr(iminuit, "Minuit", minuit2.Minuit)
    results = Outcomes()
    status = pytest.main(
        ["-o", "addopts=", "-ra", "-q", "--tb=short", "--color=no", *CASES],
        plugins=[results],
    )
    if (
        status not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED)
        or len(results.rows) != 304
    ):
        raise RuntimeError(
            f"expected 304 cases for {backend}, got {len(results.rows)} with status {status}"
        )
    output.write_text(json.dumps(results.rows, indent=2, sort_keys=True) + "\n")
    return int(status)


def compare(source: Path, output: Path) -> int:
    for name, digest in MODULES.items():
        if hashlib.sha256((source / "tests" / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from iminuit v2.34.0")
    output.mkdir(parents=True, exist_ok=False)
    outcomes: dict[str, dict[str, str]] = {}
    for backend in ("reference", "rust"):
        report = output / f"{backend}.json"
        command = [
            sys.executable,
            "-I",
            str(Path(__file__).resolve()),
            "--backend",
            backend,
            str(report),
        ]
        with (output / f"{backend}.log").open("w") as log:
            child = subprocess.run(
                command, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        if not report.is_file() or child.returncode not in (0, 1):
            raise RuntimeError(f"could not run {backend}, see {log.name}")
        outcomes[backend] = json.loads(report.read_text())

    reference, rust = outcomes["reference"], outcomes["rust"]
    counts: Counter[str] = Counter()
    with (output / "cases.csv").open("w", newline="") as cases:
        writer = csv.writer(cases)
        writer.writerow(("case", "reference", "rust", "result"))
        for case in sorted(reference.keys() | rust.keys()):
            a, b = reference.get(case, "missing"), rust.get(case, "missing")
            if a == b == "passed":
                result = "PASS"
            elif a == b == "skipped":
                result = "SKIP"
            elif a == "passed" and b == "failed":
                result = "GAP"
            else:
                result = "CHECK"
            writer.writerow((case, a, b, result))
            counts[result] += 1
    print(dict(counts))
    return int(counts["GAP"] > 0 or counts["CHECK"] > 0 or not counts["PASS"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("reference", "rust"), help=argparse.SUPPRESS
    )
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.backend:
        return run_backend(args.backend, args.output)
    if args.source is None:
        parser.error("provide the source directory of iminuit v2.34.0")
    return compare(args.source.resolve(), args.output.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
