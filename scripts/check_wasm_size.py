#!/usr/bin/env python3
"""Check the optimized browser package's compressed WebAssembly size."""

import os
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent.parent
target = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
if not target.is_absolute():
    target = root / target
wasm = target / "wasm-pkg/minuit2_wasm_bg.wasm"
raw = wasm.read_bytes()
compressed = subprocess.run(
    ["gzip", "-9", "-c"], input=raw, capture_output=True, check=True
).stdout
print(f"WASM: {len(raw)} bytes raw, {len(compressed)} bytes gzip -9")
if len(compressed) >= 300_000:
    raise SystemExit("WASM exceeds 300 kB gzipped")
