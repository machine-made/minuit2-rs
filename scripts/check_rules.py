#!/usr/bin/env python3
"""Check portable Rust repository rules before the compiler gate."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

PRINT = re.compile(r"\b(?:print|println|eprint|eprintln|dbg)!\s*\(")
# Match unsafe blocks/functions, not comments or forbid attributes
UNSAFE = re.compile(r"(?://.*)?\bunsafe\s+\{|\bunsafe\s+fn\b")
PROLIFERATION = re.compile(
    r"(?:^|[._-])(?:old|backup|copy|final|new|v[2-9])(?:[._-]|$)", re.I
)


def check(root: Path, unsafe_boundary: str = "") -> list[str]:
    """Return rule violations, with paths relative to the repository."""
    problems: list[str] = []
    for path in sorted(root.rglob("*.rs")):
        rel = path.relative_to(root)
        if any(part in {"target", "vendor", ".git"} for part in rel.parts):
            continue
        if PROLIFERATION.search(path.stem):
            problems.append(f"{rel}: file proliferation name")
        source = path.read_text(encoding="utf-8")
        if "src" in rel.parts and path.name == "lib.rs":
            if "#![forbid(unsafe_code)]" not in source:
                problems.append(f"{rel}: core crate must forbid unsafe code")
        # Library code (not binaries) must not print
        if "src" in rel.parts and not any(p == "bin" for p in rel.parts):
            if PRINT.search(source):
                problems.append(f"{rel}: library must not print")
        if UNSAFE.search(source) and not (
            unsafe_boundary
            and rel.as_posix().startswith(unsafe_boundary.rstrip("/") + "/")
        ):
            problems.append(f"{rel}: unsafe outside audited boundary")
    return problems


def main() -> int:
    """Print violations and return nonzero if any rule fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."))
    parser.add_argument("--unsafe-boundary", default="")
    args = parser.parse_args()
    problems = check(args.root, args.unsafe_boundary)
    for problem in problems:
        print(problem)
    print(f"rust rules: {len(problems)} violation(s)")
    return bool(problems)


if __name__ == "__main__":
    raise SystemExit(main())