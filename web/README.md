# minuit2-rs astronomy dashboard

A static page that fits five astronomy datasets live in the browser.
The fits run in a Web Worker on a WebAssembly build of `minuit2`, with
the models compiled from the same Rust source as the native examples
(`examples/astro_shared/`). There is no JavaScript cost function and no
runtime network use beyond the static files themselves.

Cases: 3C 454.3 gamma-ray spectrum (blazar), WASP-18 b transit,
DDO154 rotation curve, Pantheon+ supernovae, and 51 Peg radial
velocities. Each case page shows the data with the fitted model, the
recorded evaluation trace replayed as an animation, a parameter table
(value, fresh-seed HESSE error, MINOS errors) with start-value sliders
and fixed/free switches, the profiled contour with its HESSE ellipse,
and the HESSE correlation matrix. Strategy 0/1/2 buttons mirror the
native MIGRAD strategies. `prefers-reduced-motion` disables the replay.

## Layout

- `engine/` — `minuit2-astro-engine`, a `wasm-bindgen` crate over the
  shared example models and fit driver. `fit_case(name, starts, fixed,
  strategy)` returns the native reference JSON plus the trace, model
  curve, data, specs and covariance.
- `src/main.tsx` — the React page (Radix slider/switch, d3-scale).
- `src/worker.ts` — worker entry owning the wasm module.
- `build.ts` — cargo + wasm-bindgen + Bun production build to `dist/`.
- `scripts/check.ts` — the gate: dependency allowlist, format, build,
  `bun check` types, gzip budgets, `bun test`.
- `scripts/parity.ts` — headless-Chromium browser==native comparison
  against the five reference JSONs (CDP, no Playwright).
- `scripts/shots.ts` — one full-page screenshot per case into
  `.scratch/astro-dashboard/` for visual review.

## Build

Needs Bun 1.4.5, the `wasm32-unknown-unknown` Rust target, and the
wasm tools (the same ones as `minuit2-wasm`):

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.108 --locked --root target/tools
npm install --prefix target/tools/npm binaryen@132.0.0
```

Then, from this directory:

```sh
bun install
WASM_BINDGEN=$PWD/../target/tools/bin/wasm-bindgen \
WASM_OPT=$PWD/../target/tools/npm/node_modules/binaryen/bin/wasm-opt \
bun run build
bun run check
bun run scripts/parity.ts
bun run preview   # build + serve on http://127.0.0.1:8000
```

`CARGO_TARGET_DIR` is honoured. Without `WASM_OPT` the wasm is bundled
unoptimized (larger). The single-file `--compile --target=browser`
artifact from the plan is not built: the worker + wasm split build is
the shipped artifact.

## Budgets (measured by `bun run check`, gzip)

| Artifact | Measured | Budget |
| --- | ---: | ---: |
| wasm | 133,870 B | 250,000 B |
| JS + CSS | 100,775 B | 150,000 B |
| First load (html+js+css+wasm) | 235,098 B | 600,000 B |
| Largest dataset (transit) | 4,607 B | 200,000 B |

Measured 15 Dec 2026 on nexus. Fits take 3–30 ms per case in the
worker (MIGRAD + HESSE + MINOS + contour, headless Chromium).

## Browser == native

`scripts/parity.ts` fits all five cases in Chromium and compares with
the native reference JSONs. Measured 15 Dec 2026: transit, supernova
and radial velocity are bit-identical (values, errors, nfcn); blazar
and rotation agree to 7.1e-10 / 1.9e-10 relative in values and
1.6e-7 / 2.6e-6 in fresh-seed errors (rotation uses 2 extra function
calls). Criteria, with those margins: value 1e-6 relative or 1% of
the HESSE error, errors 5e-3 relative, chi2 1e-6 relative.

## Deviations from the plan file

- No Tailwind: plain CSS in `src/styles.css` (smaller, one less build
  dependency; the runtime allowlist is unchanged).
- Animation is our own requestAnimationFrame replay of the recorded
  evaluation trace; Motion was not re-evaluated after the 15 Dec
  publish-now direction.
- Screenshots replace screen recordings as the review artifacts;
  Lighthouse was not run.
- Geist Mono is not self-hosted; the page uses the system monospace
  stack. No webfont is fetched at runtime (same-origin CSP holds).
