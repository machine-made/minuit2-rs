#!/usr/bin/env python3
"""Download Pyodide's listed wheels for the local headless experiment."""

import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "target/tools/npm/node_modules/pyodide"
lock = json.loads((PACKAGE / "pyodide-lock.json").read_text())
for name in ("micropip", "numpy", "iminuit"):
    item = lock["packages"][name]
    url = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/" + item["file_name"]
    contents = urllib.request.urlopen(url, timeout=30).read()
    if hashlib.sha256(contents).hexdigest() != item["sha256"]:
        raise SystemExit(f"Hash mismatch for {name}")
    (PACKAGE / item["file_name"]).write_bytes(contents)
    print(f"{name}: {len(contents)} bytes, sha256 verified")
