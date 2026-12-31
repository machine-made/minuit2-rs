#!/usr/bin/env python3
"""Run the 15 reference workloads and compare the fresh output with the stored ROOT results.

The committed report compares stored files, so it stays green when the code changes. This check runs
the code. It needs no ROOT build. The report is `.tmp/root_parity/parity_ulp.json`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# `python3 -I` leaves the repository root off the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.parity_ulp import (
    MANIFEST,
    ROOT,
    main,
    object_dict,
    read_object,
    workload_entries,
    workload_id,
)

RUNNER = [
    "cargo",
    "run",
    "--quiet",
    "--locked",
    "--release",
    "--bin",
    "ref_compare_runner",
    "--",
    "--workload",
]


def check() -> int:
    output = ROOT / ".tmp/root_parity"
    fresh = output / "rust"
    fresh.mkdir(parents=True, exist_ok=True)
    for entry in workload_entries(read_object(MANIFEST)):
        name = workload_id(object_dict(entry))
        result = subprocess.check_output([*RUNNER, name], cwd=ROOT)
        _ = (fresh / f"{name}.json").write_bytes(result)
    return main(
        [
            "--ref-dir",
            str(ROOT / "reports/verification/raw/ref"),
            "--rust-dir",
            str(fresh),
            "--report",
            str(output / "parity_ulp.json"),
        ]
    )


if __name__ == "__main__":
    raise SystemExit(check())
