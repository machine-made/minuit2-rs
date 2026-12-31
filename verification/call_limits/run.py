#!/usr/bin/env python3
"""
Compare the call limits of `MnMinimize` in two revisions with ROOT.

Usage: python3 -I verification/call_limits/run.py OLD [NEW] [--starts N]

OLD and NEW are Git revisions. NEW defaults to HEAD. Uncommitted changes do not count.
`fits.rs` and `fits.cpp` run the same fits: 6 functions, N random starts and 6 call limits.
The 400 starts of the default give 14,400 fits.

Run `scripts/build_root_reference_runner.sh` first. It builds the ROOT library that this
script links. The script builds and runs the code of both revisions. Use only revisions
that you trust.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOURCE = REPO_ROOT / "third_party" / "root_ref"
LIBRARY = REPO_ROOT / "third_party" / "root_ref_build" / "minuit2" / "lib"
FUNCTIONS = 6
LIMITS = 6
# Fields of a line after the function, the start and the limit.
VALID, REPORTED, MADE = range(3)

Fits = dict[tuple[int, int, int], tuple[int, int, int]]


def load_revision_runner() -> ModuleType:
    """Load the script that builds a program against a revision."""
    path = REPO_ROOT / "scripts" / "compare_random_starts.py"
    spec = importlib.util.spec_from_file_location("compare_random_starts", path)
    if spec is None or spec.loader is None:
        sys.exit(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def root_lines(starts: int, work: Path) -> list[str]:
    """Build the ROOT program and return its output lines."""
    if not (LIBRARY / "libMinuit2.a").is_file():
        sys.exit("No ROOT library. Run scripts/build_root_reference_runner.sh first.")
    program = work / "fits"
    includes = ["math/minuit2/inc", "math/mathcore/inc", "core/foundation/inc"]
    command: list[str | Path] = [
        "c++",
        "-std=c++17",
        "-O2",
        *(f"-I{SOURCE / path}" for path in includes),
    ]
    command += [
        HERE / "fits.cpp",
        LIBRARY / "libMinuit2.a",
        LIBRARY / "libMinuit2Math.a",
    ]
    subprocess.run([*command, "-lpthread", "-o", program], check=True)
    return subprocess.check_output([program, str(starts)], text=True).splitlines()


def read(name: str, lines: list[str], starts: int) -> Fits:
    """Return the fits of a program by function, start and limit."""
    fits: Fits = {}
    for line in lines:
        function, start, limit, valid, reported, made = map(int, line.split()[:6])
        fits[function, start, limit] = valid, reported, made
    if not len(lines) == len(fits) == FUNCTIONS * LIMITS * starts:
        sys.exit(
            f"{name} gives {len(lines)} lines for {FUNCTIONS * LIMITS * starts} fits"
        )
    return fits


def row(name: str, fits: Fits, root: Fits) -> str:
    """Return the table row of one program."""
    cells = (
        sum(fit[VALID] != root[key][VALID] for key, fit in fits.items()),
        sum(fit[REPORTED] < fit[MADE] for fit in fits.values()),
        max(fit[MADE] for key, fit in fits.items() if key[2] == 200),
        sum(fit[VALID] for key, fit in fits.items() if key[2] == 0),
    )
    return f"| {name} | " + " | ".join(f"{cell:,}" for cell in cells) + " |"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare the call limits of two revisions with ROOT."
    )
    parser.add_argument("old")
    parser.add_argument("new", nargs="?", default="HEAD")
    parser.add_argument(
        "--starts", type=int, default=400, help="random starts for each function"
    )
    args = parser.parse_args()
    if args.starts <= 0:
        parser.error("--starts must be positive")

    runner = load_revision_runner()
    program, toolchain = (HERE / "fits.rs").read_text(), runner.TOOLCHAIN.read_text()
    with tempfile.TemporaryDirectory() as work:
        root = read("ROOT", root_lines(args.starts, Path(work)), args.starts)
    programs = [("ROOT", root)]
    for revision in (args.old, args.new):
        with tempfile.TemporaryDirectory() as work:
            lines = runner.results(
                revision, Path(work), program, toolchain, str(args.starts)
            )
        programs.append((revision, read(revision, lines, args.starts)))

    print(f"{len(root):,} fits, {FUNCTIONS * args.starts:,} with the default limit")
    print(
        "| | validity differs from ROOT | too few calls reported "
        "| most calls at limit 200 | valid at the default limit |"
    )
    print("|---|---|---|---|---|")
    for name, fits in programs:
        print(row(name, fits, root))
    _, newest = programs[-1]
    for key, fit in newest.items():
        if fit[VALID] != root[key][VALID]:
            print(
                "function {}, start {}, limit {}:".format(*key),
                f"valid {fit[VALID]}, ROOT {root[key][VALID]}",
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
