#!/usr/bin/env python3
"""Try micropip.install('iminuit') and Migrad in headless Chromium."""

import json
import subprocess
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
# Migrad on (x - 1)^2 with its default tolerance stops with an error far below the
# parameter error of 1. 1e-6 is loose enough for that stop rule and tight enough to
# reject a wrong fit. The call count belongs to iminuit and is not checked.
X_TOLERANCE = 1e-6


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


def main() -> None:
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(QuietHandler, directory=str(ROOT))
    ) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        process = subprocess.run(
            [
                "node",
                str(ROOT / "scripts/collect_browser_result.mjs"),
                f"http://127.0.0.1:{server.server_port}/tests/browser/pyodide.html",
            ],
            capture_output=True,
            text=True,
            timeout=150,
            check=True,
        )
        server.shutdown()
    try:
        result: dict[str, Any] = json.loads(process.stdout)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"No Pyodide result: {process.stdout!r}; {process.stderr[-1000:]}"
        ) from exc
    print(json.dumps(result, indent=2))
    if "error" in result:
        raise SystemExit(1)
    _version, valid, x, _nfcn = result["iminuit"]
    if not valid:
        raise SystemExit("iminuit reported an invalid minimum")
    if not abs(x - 1.0) <= X_TOLERANCE:
        raise SystemExit(f"x = {x!r} is not within {X_TOLERANCE} of 1.0")
    print(f"PASS: valid minimum, |x - 1| = {abs(x - 1.0):.3g} <= {X_TOLERANCE}")


if __name__ == "__main__":
    main()
