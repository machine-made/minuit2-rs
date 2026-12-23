#!/usr/bin/env python3
"""Check portable Rust repository rules before the compiler gate."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

PRINT = re.compile(r"\b(?:print|println|eprint|eprintln|dbg)\s*!\s*[(\[{]")
CRATE_ATTRIBUTE = re.compile(r"\s*#\s*!\s*\[")
FORBID = re.compile(r"\s*forbid\s*\([^)]*\bunsafe_code\b")
BRACKET = re.compile(r"[\[\](){}]")
# A line comment, the start of a block comment, a raw string, a string or a character.
TEXT = re.compile(
    r"""//[^\n]*|/\*|\b[bc]?r(\#*)".*?"\1|"(?:\\.|[^"\\])*"|'(?:\\.[^']*|[^\\'])'""",
    re.S,
)
BLOCK_EDGE = re.compile(r"/\*|\*/")
UNSAFE = re.compile(r"\bunsafe\b")
PROLIFERATION = re.compile(
    r"(?:^|[._-])(?:old|backup|copy|final|new|v[2-9])(?:[._-]|$)", re.I
)


def code_only(source: str) -> str:
    """Return the source with a space in place of each comment, string and character."""
    kept: list[str] = []
    start = 0
    while found := TEXT.search(source, start):
        kept.append(source[start : found.start()])
        start = found.end()
        depth = int(found[0] == "/*")
        while depth:
            edge = BLOCK_EDGE.search(source, start)
            if edge is None:
                return " ".join(kept)
            depth += 1 if edge[0] == "/*" else -1
            start = edge.end()
    kept.append(source[start:])
    return " ".join(kept)


def forbids_unsafe(code: str) -> bool:
    """Say whether an attribute before the first item of the file forbids unsafe code."""
    start = 0
    while attribute := CRATE_ATTRIBUTE.match(code, start):
        if FORBID.match(code, attribute.end()):
            return True
        # Go to the bracket that closes the attribute, which can hold braces and semicolons.
        depth = 1
        start = attribute.end()
        while depth:
            bracket = BRACKET.search(code, start)
            if bracket is None:
                return False
            depth += 1 if bracket[0] in "[({" else -1
            start = bracket.end()
    return False


def check(root: Path, unsafe_boundary: str = "") -> list[str]:
    """Return rule violations, with paths relative to the repository."""
    problems: list[str] = []
    tracked = (
        subprocess.run(
            ["git", "ls-files", "-z", "-co", "--exclude-standard", "--", "*.rs"],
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
        if not path.exists():  # deleted, but still in the index
            continue
        if PROLIFERATION.search(path.stem):
            problems.append(f"{rel}: file proliferation name")
        code = code_only(path.read_text(encoding="utf-8"))
        is_library = (
            "src" in rel.parts
            and "bin" not in rel.parts
            # The workspace folder for tools. A tool can have a library too.
            and (rel.parts[0] != "bins" or path.name == "lib.rs")
            and path.name != "main.rs"
            and "examples" not in rel.parts
            and "fuzz" not in rel.parts
        )
        if is_library and path.name == "lib.rs":
            if not forbids_unsafe(code):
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
