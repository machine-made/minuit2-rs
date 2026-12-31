#!/usr/bin/env python3
"""Compare all 15 reference workloads bit for bit in Chromium and native Rust."""

from __future__ import annotations

import copy
import html.parser
import json
import math
import os
import struct
import subprocess
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
if not TARGET.is_absolute():
    TARGET = ROOT / TARGET
PACKAGE = TARGET / "wasm-pkg"
CALLBACK_CHECKS = 9
NAMES = [
    "quadratic3_fixx_migrad",
    "quadratic3_fixx_hesse",
    "rosenbrock2_migrad",
    "quadratic2_minos_p0",
    "quadratic2_minos_p1",
    "quadratic2_simplex",
    "rosenbrock2_minimize",
    "quadratic2_limited_migrad",
    "quadratic2_lower_limited_migrad",
    "quadratic2_upper_limited_migrad",
    "rosenbrock2_migrad_strategy2",
    "quadratic2_scan_p0",
    "quadratic2_scan_p1_limited",
    "quadratic2_contours_01",
    "quadratic2_no_g2_migrad",
]


class ResultParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.inside = False
        self.result = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "pre" and ("id", "result") in attrs:
            self.inside = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "pre":
            self.inside = False

    def handle_data(self, data: str) -> None:
        if self.inside:
            self.result += data


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass

    def translate_path(self, path: str) -> str:
        if path.startswith("/__wasm_pkg__/"):
            return str(PACKAGE / Path(path.split("?", 1)[0]).name)
        return super().translate_path(path)


FIELDS = (
    "valid",
    "fval",
    "edm",
    "params",
    "errors",
    "covariance",
    "nfcn",
    "minos",
    "points",
    "contour",
)
# The browser page writes -0 as this marker because JSON turns -0 into 0.
NEGATIVE_ZERO = "NEGZERO"
Counts = dict[str, int]


def is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def same(
    path: str, browser: Any, native: Any, errors: list[str], counts: Counts
) -> None:
    """Append every difference between the two values to `errors`; numbers compare by their bits."""
    if browser == NEGATIVE_ZERO:
        browser = -0.0
        counts["negative_zero"] += 1
    if is_number(browser) and is_number(native):
        counts["numbers"] += 1
        if struct.pack(">d", browser) != struct.pack(">d", native):
            errors.append(f"{path}: browser={browser!r} native={native!r}")
    elif (
        isinstance(browser, dict)
        and isinstance(native, dict)
        and browser.keys() == native.keys()
    ):
        for key in browser:
            same(f"{path}.{key}", browser[key], native[key], errors, counts)
    elif (
        isinstance(browser, list)
        and isinstance(native, list)
        and len(browser) == len(native)
    ):
        for i, (a, b) in enumerate(zip(browser, native)):
            same(f"{path}[{i}]", a, b, errors, counts)
    elif browser != native:
        errors.append(f"{path}: browser={browser!r} native={native!r}")


def compare(
    actual: dict[str, Any], natives: dict[str, Any], counts: Counts
) -> list[str]:
    errors: list[str] = []
    for name in NAMES:
        for field in FIELDS:
            same(
                f"{name}.{field}",
                actual[name][field],
                natives[name][field],
                errors,
                counts,
            )
    return errors


def self_test(actual: dict[str, Any], natives: dict[str, Any]) -> None:
    """Show that the comparison fails when one sign of zero or one edm value changes."""
    mutated = copy.deepcopy(actual)
    found = False
    for name in NAMES:
        for row in mutated[name]["covariance"] or []:
            for i, value in enumerate(row):
                if value == 0 and not found:
                    row[i] = NEGATIVE_ZERO
                    found = True
    if not found:
        raise SystemExit("self-test: no zero covariance entry to flip")
    if not compare(mutated, natives, dict.fromkeys(("numbers", "negative_zero"), 0)):
        raise SystemExit("self-test: a flipped sign of zero was not detected")
    mutated = copy.deepcopy(actual)
    mutated[NAMES[0]]["edm"] = math.nextafter(mutated[NAMES[0]]["edm"], math.inf)
    if not compare(mutated, natives, dict.fromkeys(("numbers", "negative_zero"), 0)):
        raise SystemExit("self-test: a changed edm was not detected")
    print("self-test: a flipped sign of zero and a changed edm are both detected")


def main() -> None:
    if not (PACKAGE / "minuit2_wasm_bg.wasm").exists():
        raise SystemExit("Build the WASM package first: scripts/build_wasm_package.sh")
    subprocess.run(
        ["cargo", "build", "--release", "--bin", "ref_compare_runner"],
        cwd=ROOT,
        check=True,
    )
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT))
    ) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        chromium = os.environ.get("CHROMIUM", "chromium")
        process = subprocess.run(
            [
                chromium,
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--virtual-time-budget=60000",
                "--dump-dom",
                f"http://127.0.0.1:{server.server_port}/tests/browser/parity.html",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        server.shutdown()
    parser = ResultParser()
    parser.feed(process.stdout)
    try:
        payload = json.loads(parser.result)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"Browser did not report JSON: {parser.result!r}; stderr={process.stderr[-2000:]}"
        ) from exc
    if "error" in payload:
        raise SystemExit(f"Browser error: {payload}")
    actual = payload["results"]
    if payload.get("callbackChecks") != CALLBACK_CHECKS:
        raise SystemExit(
            f"Expected {CALLBACK_CHECKS} callback error checks: {payload!r}"
        )
    if set(actual) != set(NAMES):
        raise SystemExit(f"Expected 15 workloads, got {sorted(actual)}")
    runner = TARGET / "release/ref_compare_runner"
    natives = {
        name: json.loads(
            subprocess.check_output([runner, "--workload", name], text=True)
        )
        for name in NAMES
    }
    counts: Counts = {"numbers": 0, "negative_zero": 0}
    errors = compare(actual, natives, counts)
    if errors:
        print("\n".join(errors[:60]))
        raise SystemExit(
            f"{len(errors)} bit-identical parity mismatches across 15 workloads"
        )
    self_test(actual, natives)
    print(
        f"PASS: 15/15 browser/native workloads bit-identical (valid, fval, edm, params, errors, covariance, nfcn, MINOS, contour, scan): {counts['numbers']} numbers, {counts['negative_zero']} negative zeros; {CALLBACK_CHECKS} callback error checks"
    )


if __name__ == "__main__":
    main()
