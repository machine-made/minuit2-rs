# minuit2-rs astronomy dashboard

A static page that fits five astronomy datasets live in the browser.
The fits run in a Web Worker on a WebAssembly build of `minuit2`, with
the models compiled from the same Rust source as the native examples
(`examples/astro_shared/`). There is no JavaScript cost function and no
runtime network use beyond the static files themselves.

Cases: 3C 454.3 gamma-ray spectrum (`blazar`), WASP-18 b transit
(`transit`), DDO154 rotation curve (`rotation`), Pantheon+ supernovae
(`supernova`, diagonal errors only v1), and 51 Peg b radial velocities
(`radial_velocity`). Each case page displays:

- Fitted data plot with smooth WASM-evaluated model curves, synced
  normalized residuals `(y - model) / sigma`, DDO154 component breakdown
  (gas, scaled disk, Burkert halo), and phase-folded / time-series toggle
  for 51 Peg b.
- Per-case Browser = Native parity badge comparing live WASM results
  against the committed native reference JSONs (`0 ULP` / relative diff).
- Interactive parameter deck with start sliders, fix/free switches,
  strategy `0 / 1 / 2` selector, live animated MIGRAD trace values, HESSE
  `±` and MINOS `− / +` errors.
- Live 1D `Δχ²` likelihood profile (profiled vs HESSE parabola vs fixed
  slice), interactive 2D `MnContours` vs HESSE ellipse with X/Y parameter
  selectors, HESSE correlation matrix, and Rust code drawer.

## Layout

- `engine/` — `minuit2-astro-engine`, a `wasm-bindgen` crate over the
  shared example models and fit driver. Exports `case_names`, `fit_case`,
  `profile_param`, `contour_pair`, and `model_curve`.
- `src/App.tsx` & `src/components/` — React 19 dashboard built with
  Tailwind CSS v4 (`bun-plugin-tailwind`), Radix UI (`tabs`, `dialog`,
  `slider`, `switch`), Motion (`motion/mini`), and `d3-scale`.
- `src/worker.ts` — Web Worker owning the WebAssembly module.
- `build.ts` — cargo + `wasm-bindgen` + `wasm-opt` + Bun production build
  to `dist/`.
- `scripts/check.ts` — gate: dependency allowlist, `bun fmt --check`,
  production build, `bun check` types, gzip budgets, `bun test`.
- `scripts/parity.ts` — headless-Chromium browser==native comparison
  against the five reference JSONs (CDP, no Playwright).
- `scripts/a11y.ts` — headless-Chromium verification of WCAG AA contrast,
  keyboard navigation, zero horizontal overflow (1440 px & 390 px), CSP,
  same-origin network policy, and live interactive refit.
- `scripts/shots.ts` — desktop (1440 px) and phone (390 px) screenshots
  of all five cases into `.scratch/astro-dashboard/`.

## Build

Needs Bun 1.4.5, the `wasm32-unknown-unknown` Rust target, and the
wasm tools (`wasm-bindgen-cli` 0.2.108 and `binaryen` `wasm-opt`).

```sh
cd web
bun install
WASM_BINDGEN=$HOME/.cache/coders/wasm-tools/bin/wasm-bindgen \
WASM_OPT=$HOME/.cache/coders/MAC-437/cargo-target/tools/npm/node_modules/binaryen/bin/wasm-opt \
bun run check
bun run scripts/parity.ts
bun run scripts/a11y.ts
bun run scripts/shots.ts
bun run preview   # build + serve on http://127.0.0.1:8000
```

`CARGO_TARGET_DIR` is honoured. Without `WASM_OPT` the wasm is bundled
unoptimized (larger).

## Budgets (measured by `bun run check`, gzip)

| Artifact | Measured | Budget |
| --- | ---: | ---: |
| wasm | 139,034 B | 250,000 B |
| JS | 128,907 B | 150,000 B |
| CSS | 6,684 B | 150,000 B |
| JS + CSS | 135,591 B | 150,000 B |
| First load (html+js+css+wasm) | 275,098 B | 600,000 B |
| Largest dataset (transit) | 4,607 B | 200,000 B |

## Browser == native

`scripts/parity.ts` fits all five cases in headless Chromium and compares
with the native reference JSONs: transit, supernova, and radial velocity
are bit-identical (`0 ULP`, equal `nfcn`); blazar and rotation agree to
`7.07e-10` / `1.91e-10` relative in values and `1.56e-7` / `2.58e-6` in
fresh-seed HESSE errors (`nfcn` `3286/3286` and `2070/2068`).

## Deviations from the plan file

- Motion uses `motion/mini` (`animate()`) for DOM entrance transitions
  alongside an eased `requestAnimationFrame` loop for the numeric trace
  cursor. Using `motion/react` `LazyMotion` + `domAnimation` with
  Tailwind v4 and Radix `tabs`/`dialog`/`slider`/`switch` was measured at
  `178,731 B` gz for `JS + CSS` (`172,036 B` JS + `6,695 B` CSS),
  exceeding the `150,000 B` gz budget; switching to `motion/mini` brings
  `JS + CSS` to `135,591 B` gz (`~14.4 KB` margin).
- Screenshots (1440 px desktop and 390 px phone for all five cases) and
  `scripts/a11y.ts` replace screen recordings and Lighthouse as the local
  verification artifacts; `vercel` is not run here.
- Geist Mono is not self-hosted; the page uses the system monospace
  stack so zero external or extra font assets are loaded under strict
  same-origin CSP.
