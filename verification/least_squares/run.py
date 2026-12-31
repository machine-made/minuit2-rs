#!/usr/bin/env python3
"""
Compare `MnLeastSquares` with Migrad in 54,144 fits, and check `MnHesse` after rejected fits.

Usage: python3 -I verification/least_squares/run.py [REVISION]

REVISION is a Git revision and defaults to HEAD. Uncommitted changes of the library do not
count. The program is `random_fits.rs` of the working tree. The script builds and runs the
code of the revision. Use only a revision that you trust.

The exit status is 1 if `MnHesse` makes a rejected result valid. The other counts only
inform.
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
PROGRAM = Path(__file__).resolve().parent / "random_fits.rs"


def load_revision_runner() -> ModuleType:
    """Load the script that builds a program against a revision."""
    path = REPO_ROOT / "scripts" / "compare_random_starts.py"
    spec = importlib.util.spec_from_file_location("compare_random_starts", path)
    if spec is None or spec.loader is None:
        sys.exit(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare least-squares fits with Migrad."
    )
    parser.add_argument("revision", nargs="?", default="HEAD")
    args = parser.parse_args()

    runner = load_revision_runner()
    with tempfile.TemporaryDirectory() as work:
        try:
            lines = runner.results(
                args.revision,
                Path(work),
                PROGRAM.read_text(),
                runner.TOOLCHAIN.read_text(),
            )
        except subprocess.CalledProcessError as error:
            print(error.output)
            print(f"FAIL: the program ended with status {error.returncode}")
            return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
