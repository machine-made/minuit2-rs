#!/usr/bin/env python3
"""
Compare the results of two revisions, bit for bit, from 480 random starts.

Usage: python3 -I scripts/compare_random_starts.py OLD [NEW]

OLD and NEW are Git revisions. NEW defaults to HEAD. Uncommitted changes do not count.
The program is `verification/random_starts.rs` of the working tree. It runs Migrad, Simplex,
Minimize, Scan, Hesse, MINOS and contours, with limits, fixed parameters, and user
derivatives.

Both revisions use this program and the toolchain file of the working tree, read once.
The script builds and runs the code of both revisions. Use only revisions that you trust.

The exit status is 1 if a line differs.
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PROGRAM = REPO_ROOT / "verification" / "random_starts.rs"
TOOLCHAIN = REPO_ROOT / "rust-toolchain.toml"
MANIFEST = """[package]
name = "random-starts"
version = "0.0.0"
edition = "2024"

[dependencies]
minuit2 = {{ path = "{source}" }}

[workspace]
"""


def results(
    revision: str, work: Path, program: str, toolchain: str, *arguments: str
) -> list[str]:
    """Build the program against a revision and return its output lines."""
    source = work / "source"
    archive = subprocess.check_output(
        ["git", "archive", "--format=tar", revision], cwd=REPO_ROOT
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(source, filter="data")
    crate = work / "crate"
    (crate / "src").mkdir(parents=True)
    (crate / "src" / "main.rs").write_text(program)
    (crate / TOOLCHAIN.name).write_text(toolchain)
    (crate / "Cargo.toml").write_text(MANIFEST.format(source=source.as_posix()))
    command = ["cargo", "run", "--release", "--quiet", "--", *arguments]
    return subprocess.check_output(command, cwd=crate, text=True).splitlines()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare two revisions from random starts."
    )
    parser.add_argument("old")
    parser.add_argument("new", nargs="?", default="HEAD")
    args = parser.parse_args()

    program, toolchain = PROGRAM.read_text(), TOOLCHAIN.read_text()
    outputs = []
    for revision in (args.old, args.new):
        with tempfile.TemporaryDirectory() as work:
            outputs.append(results(revision, Path(work), program, toolchain))
    old, new = outputs
    if not old or len(old) != len(new):
        print(f"FAIL: {args.old} gives {len(old)} lines, {args.new} gives {len(new)}")
        return 1
    changed = [" ".join(b.split()[:2]) for a, b in zip(old, new) if a != b]
    for label in changed:
        print(f"differs: {label}")
    print(f"{'FAIL' if changed else 'PASS'}: {len(changed)} of {len(new)} lines differ")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
