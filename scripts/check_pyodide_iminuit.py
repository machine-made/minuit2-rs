#!/usr/bin/env python3
"""Try micropip.install('iminuit') and Migrad in headless Chromium."""
import json
import subprocess
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass

with ThreadingHTTPServer(('127.0.0.1', 0), partial(QuietHandler, directory=str(ROOT))) as server:
    threading.Thread(target=server.serve_forever, daemon=True).start()
    process = subprocess.run([
        'node', str(ROOT / 'scripts/collect_browser_result.mjs'),
        f'http://127.0.0.1:{server.server_port}/tests/browser/pyodide.html',
    ], capture_output=True, text=True, timeout=150, check=True)
    server.shutdown()
try:
    result = json.loads(process.stdout)
except json.JSONDecodeError as exc:
    raise SystemExit(f'No Pyodide result: {process.stdout!r}; {process.stderr[-1000:]}') from exc
print(json.dumps(result, indent=2))
if 'error' in result:
    raise SystemExit(1)
