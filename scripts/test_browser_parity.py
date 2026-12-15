#!/usr/bin/env python3
"""Compare all 15 reference workloads bit for bit in Chromium and native Rust."""
import html.parser
import json
import os
import struct
import subprocess
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = Path(os.environ.get('CARGO_TARGET_DIR', 'target'))
if not TARGET.is_absolute():
    TARGET = ROOT / TARGET
PACKAGE = TARGET / 'wasm-pkg'
NAMES = [
    'quadratic3_fixx_migrad', 'quadratic3_fixx_hesse', 'rosenbrock2_migrad',
    'quadratic2_minos_p0', 'quadratic2_minos_p1', 'quadratic2_simplex',
    'rosenbrock2_minimize', 'quadratic2_limited_migrad',
    'quadratic2_lower_limited_migrad', 'quadratic2_upper_limited_migrad',
    'rosenbrock2_migrad_strategy2', 'quadratic2_scan_p0',
    'quadratic2_scan_p1_limited', 'quadratic2_contours_01',
    'quadratic2_no_g2_migrad',
]

class ResultParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.inside = False
        self.result = ''
    def handle_starttag(self, tag, attrs):
        if tag == 'pre' and ('id', 'result') in attrs:
            self.inside = True
    def handle_endtag(self, tag):
        if tag == 'pre':
            self.inside = False
    def handle_data(self, data):
        if self.inside:
            self.result += data

class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass
    def translate_path(self, path):
        if path.startswith('/__wasm_pkg__/'):
            return str(PACKAGE / Path(path.split('?', 1)[0]).name)
        return super().translate_path(path)

def same(path, browser, native, errors):
    if isinstance(browser, dict) and isinstance(native, dict) and browser.keys() == native.keys():
        for key in browser:
            same(f'{path}.{key}', browser[key], native[key], errors)
    elif isinstance(browser, list) and isinstance(native, list) and len(browser) == len(native):
        for i, (a, b) in enumerate(zip(browser, native)):
            same(f'{path}[{i}]', a, b, errors)
    elif isinstance(browser, float) and isinstance(native, (float, int)):
        if struct.pack('>d', browser) != struct.pack('>d', float(native)):
            errors.append(f'{path}: browser={browser!r} native={native!r}')
    elif browser != native:
        errors.append(f'{path}: browser={browser!r} native={native!r}')


def main():
    if not (PACKAGE / 'minuit2_wasm_bg.wasm').exists():
        raise SystemExit('Build the WASM package first: scripts/build_wasm_package.sh')
    subprocess.run(['cargo', 'build', '--release', '--bin', 'ref_compare_runner'], cwd=ROOT, check=True)
    with ThreadingHTTPServer(('127.0.0.1', 0), partial(QuietHandler, directory=str(ROOT))) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        chromium = os.environ.get('CHROMIUM', 'chromium')
        process = subprocess.run([
            chromium, '--headless', '--no-sandbox', '--disable-gpu',
            '--disable-dev-shm-usage', '--disable-background-networking',
            '--virtual-time-budget=60000', '--dump-dom',
            f'http://127.0.0.1:{server.server_port}/tests/browser/parity.html',
        ], capture_output=True, text=True, timeout=120, check=True)
        server.shutdown()
    parser = ResultParser()
    parser.feed(process.stdout)
    try:
        payload = json.loads(parser.result)
    except json.JSONDecodeError as exc:
        raise SystemExit(f'Browser did not report JSON: {parser.result!r}; stderr={process.stderr[-2000:]}') from exc
    if 'error' in payload:
        raise SystemExit(f'Browser error: {payload}')
    actual = payload['results']
    if payload.get('callbackChecks') != 4:
        raise SystemExit(f'Expected four callback error checks: {payload!r}')
    if set(actual) != set(NAMES):
        raise SystemExit(f'Expected 15 workloads, got {sorted(actual)}')
    errors = []
    runner = TARGET / 'release/ref_compare_runner'
    for name in NAMES:
        native = json.loads(subprocess.check_output([runner, '--workload', name], text=True))
        for field in ('params', 'errors', 'covariance', 'nfcn', 'minos', 'points', 'contour'):
            same(f'{name}.{field}', actual[name][field], native[field], errors)
    if errors:
        print('\n'.join(errors[:60]))
        raise SystemExit(f'{len(errors)} bit-identical parity mismatches across 15 workloads')
    print('PASS: 15/15 browser/native workloads bit-identical (params, errors, covariance, nfcn, MINOS, contour, scan); 4 callback error checks')

if __name__ == '__main__':
    main()
