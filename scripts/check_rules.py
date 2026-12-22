#!/usr/bin/env python3
"""Check portable Rust repository rules before the compiler gate."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

PRINT = re.compile(r"\b(?:print|println|eprint|eprintln|dbg)!\s*\(")
UNSAFE = re.compile(r"\bunsafe\b")
PROLIFERATION = re.compile(
    r"(?:^|[._-])(?:old|backup|copy|final|new|v[2-9])(?:[._-]|$)", re.I
)


def check(root: Path, unsafe_boundary: str = "") -> list[str]:
    """Return rule violations, with paths relative to the repository."""
    problems: list[str] = []
    tracked = (
        subprocess.run(
            ["git", "ls-files", "-z", "--", "*.rs"],
            cwd=root,
            capture_output=True,
            check=False,
        )
        if (root / ".git").exists()
        else None
    )
    paths = (
        [root / name.decode() for name in tracked.stdout.split(b"\0") if name]
        if tracked is not None and tracked.returncode == 0
        else root.rglob("*.rs")
    )
    for path in sorted(paths):
        rel = path.relative_to(root)
        if any(
            part in {"target", "vendor", ".git", ".paperclip", ".tmp", ".scratch"}
            for part in rel.parts
        ):
            continue
        if PROLIFERATION.search(path.stem):
            problems.append(f"{rel}: file proliferation name")
        source = path.read_text(encoding="utf-8")
        code = re.sub(r'(?s)/\*.*?\*/|(?m://[^\n]*)|"(?:\\.|[^"\\])*"', "", source)
        is_library = (
            "src" in rel.parts
            and "bin" not in rel.parts
            and path.name != "main.rs"
            and "examples" not in rel.parts
            and "fuzz" not in rel.parts
        )
        if is_library and path.name == "lib.rs":
            if "#![forbid(unsafe_code)]" not in source:
                problems.append(f"{rel}: core crate must forbid unsafe code")
        if is_library and PRINT.search(code):
            problems.append(f"{rel}: library must not print")
        if UNSAFE.search(code) and not (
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
