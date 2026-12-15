# minuit2-wasm

A local ES module package for synchronous browser fits. It is not published. The callback receives a `Float64Array` of external parameter values. `migrad()`, `hesse()`, `minos()`, and `contours()` return typed results; `simplex()`, `minimize()`, and `scan()` are also exposed for reference parity.

## Build

Build it from the repository root. Add the WebAssembly target once, then install the tools, then build:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.108 --locked --root target/tools
npm install --prefix target/tools/npm binaryen@132.0.0
WASM_BINDGEN=target/tools/bin/wasm-bindgen \
WASM_OPT=target/tools/npm/node_modules/binaryen/bin/wasm-opt \
scripts/build_wasm_package.sh
```

The output is `target/wasm-pkg/`. Serve the repository root and open `examples/web/` for a two-parameter fit. The example page imports from the default `target` folder, so build without a custom `CARGO_TARGET_DIR`. The generated `minuit2_wasm.d.ts` provides result interfaces and parameter method signatures.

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

## Package size and parity

`WASM_BINDGEN=target/tools/bin/wasm-bindgen WASM_OPT=target/tools/npm/node_modules/binaryen/bin/wasm-opt scripts/build_wasm_package.sh` used Binaryen 132.0.0 with `-Oz`:

| Artifact | Raw bytes | gzip -9 bytes |
|---|---:|---:|
| wasm-bindgen output | 293,322 | 100,124 |
| after wasm-opt -Oz | 237,763 | 95,914 |

The gzip figures use `gzip -9 -c < file`, without a stored filename. The optimized file is below the 300 kB target; the JavaScript glue is separate. `python3 scripts/test_browser_parity.py` compares all 15 polynomial reference workloads in headless Chromium with native Rust, including parameters, errors, covariance, call counts, MINOS errors, contour points and scan points. The native reference runner emits round-trip-safe float JSON so small covariance values retain their exact bits. Costs using transcendental functions such as `Math.exp` may differ from native Rust in the low bits.

## Pyodide experiment

Pyodide 314.0.8 ships an iminuit 2.30.1 wheel. In headless Chromium, `micropip.install('iminuit')` installs that wheel, and a one-parameter Migrad fit returns `valid=true`, `x=1.0000000000826903`, and `nfcn=13`. Reproduce with locally served, hash-checked Pyodide files:

```sh
npm install --prefix target/tools/npm pyodide@314.0.8 puppeteer-core@26.0.0
python3 scripts/fetch_pyodide_iminuit.py
python3 scripts/check_pyodide_iminuit.py
```

The test page is `tests/browser/pyodide.html`; it executes `loadPyodide()`, `pyodide.loadPackage('micropip')`, `await micropip.install('iminuit')`, then `Minuit(...).migrad()`. No Pyodide wheel was built.
