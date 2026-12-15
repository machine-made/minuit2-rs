# minuit2-wasm

A local ES module package for synchronous browser fits. It is not published. The callback receives a `Float64Array` of external parameter values. `migrad()`, `hesse()`, `minos()`, and `contours()` return typed results; `simplex()`, `minimize()`, and `scan()` are also exposed for reference parity.

Build it from the repository root:

```sh
cargo install wasm-bindgen-cli --version 0.2.108 --locked --root target/tools
npm install --prefix target/tools/npm binaryen@132.0.0
WASM_BINDGEN=target/tools/bin/wasm-bindgen \
WASM_OPT=target/tools/npm/node_modules/binaryen/bin/wasm-opt \
scripts/build_wasm_package.sh
```

The output is `target/wasm-pkg/`. Serve the repository root and open `examples/web/` for a two-parameter fit. The generated `minuit2_wasm.d.ts` provides result interfaces and parameter method signatures.

The cost callback and optional gradient must be synchronous. `up` is 1 for a chi-square objective, or 0.5 for a negative log likelihood. Check `valid` before using the covariance. An objective exception is propagated to the caller after the running algorithm returns.

```js
import init, { Fit } from './target/wasm-pkg/minuit2_wasm.js';
await init();
const fit = new Fit(p => (p[0] - 1) ** 2, 1);
fit.add('x', 0, 0.1);
const minimum = fit.migrad();
const withErrors = fit.hesse();
fit.free();
```

## Verification on 15 December 2026

`WASM_BINDGEN=target/tools/bin/wasm-bindgen WASM_OPT=target/tools/npm/node_modules/binaryen/bin/wasm-opt scripts/build_wasm_package.sh` used Binaryen 132.0.0 with `-Oz`:

| Artifact | Raw bytes | gzip -9 bytes |
|---|---:|---:|
| wasm-bindgen output | 289,759 | 99,051 |
| after wasm-opt -Oz | 235,257 | 94,878 |

The gzip figures use `gzip -9 -c < file`, without a stored filename. The optimized file is 92.7 KiB gzipped, below the 300 kB target. The JavaScript glue is separate. `python3 scripts/test_browser_parity.py` passed all 15 reference workloads in headless Chromium, comparing the exact IEEE-754 bits of params, errors and covariance and the integer `nfcn` with native Rust. The native reference runner now emits round-trip-safe float JSON; fixed 17 decimal places lost low bits for small covariance values.

## Pyodide experiment

Pyodide 314.0.8 already ships an iminuit 2.30.1 wheel. In headless Chromium, `micropip.install('iminuit')` succeeded and a one-parameter Migrad fit returned `valid=true`, `x=1.0000000000826903`, and `nfcn=13`. To reproduce with locally served, hash-checked Pyodide files (the browser's external CDN load did not complete in this environment):

```sh
npm install --prefix target/tools/npm pyodide@314.0.8 puppeteer-core@26.0.0
python3 scripts/fetch_pyodide_iminuit.py
python3 scripts/check_pyodide_iminuit.py
```

The test page is `tests/browser/pyodide.html`; it executes `loadPyodide()`, `pyodide.loadPackage('micropip')`, `await micropip.install('iminuit')`, then `Minuit(...).migrad()`. No Pyodide wheel was built.
