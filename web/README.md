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
  `profile_param`, `contour_pair`, `model_curve`, and `source_hash`.
- `src/App.tsx` & `src/components/` — React 19 dashboard built with
  Tailwind CSS v4 (`bun-plugin-tailwind`), Radix UI (`tabs`, `dialog`,
  `slider`, `switch`), Motion (`motion/mini`), and `d3-scale`.
- `src/worker.ts` — Web Worker owning the WebAssembly module.
- `build.ts` — cargo + `wasm-bindgen` + `wasm-opt` + Bun production build
  to `dist/`. The build writes a hash of the engine sources into the wasm. The
  tests and browser checks stop if this hash does not fit the present sources.
- `scripts/check.ts` — gate: dependency allowlist, `bun fmt --check`,
  production build, `bun check` types, gzip budgets, `bun test`.
- `scripts/parity.ts` — headless-Chromium browser==native comparison
  against the five reference JSONs (CDP, no Playwright).
- `scripts/a11y.ts` — headless-Chromium verification of WCAG AA contrast,
  keyboard navigation, zero horizontal overflow (1440 px & 390 px), CSP,
  same-origin network policy, and live interactive refit.
- `scripts/shots.ts` — desktop (1440 px) and phone (390 px) screenshots
  of all five cases into `.scratch/astro-dashboard/` at the root of the repository, which
  git ignores.

## Build

The browser checks need Python 3 and Chromium. Set `CHROMIUM` if it is not on the `PATH`.
The build needs the latest stable Bun, the `wasm32-unknown-unknown` Rust target, and the
wasm tools (`wasm-bindgen-cli` 0.2.108 and `binaryen` `wasm-opt`).

```sh
cd web
bun install
bun run check
bun run scripts/parity.ts
bun run scripts/a11y.ts
bun run scripts/shots.ts
bun run preview   # build + serve on http://127.0.0.1:8000
```

Install the wasm tools as described in `minuit2-wasm/README.md`. The build
takes them from the `PATH`, so add the two install folders before the commands
above. Run this in the repository root:

```sh
export PATH="$PWD/target/tools/bin:$PWD/target/tools/npm/node_modules/.bin:$PATH"
```

To use other copies, set `WASM_BINDGEN` and
`WASM_OPT` to a tool name or a path. A relative path starts at the directory in
which you run the command. Without `wasm-opt` the wasm is bundled unoptimized
(larger). `CARGO_TARGET_DIR` is honoured.

`bun run check` takes a few minutes. Most of it is `scripts/curves.test.ts`,
which compares every drawn line with a much finer sampling of the same function
in all five cases. The largest gap allowed is one unit of the chart, about one
pixel. No profile may have a missing point. The best fit must lie inside each
of its contours. `mise run check` in the repository root installs the tools and
runs the same check.

## Budgets (measured by `bun run check`, gzip)

| Artifact                             |  Measured |    Budget |
| ------------------------------------ | --------: | --------: |
| wasm                                 | 199,924 B | 250,000 B |
| JS                                   | 131,195 B | 150,000 B |
| CSS                                  |   6,784 B | 150,000 B |
| JS + CSS + worker                    | 140,163 B | 150,000 B |
| First load (html+js+css+wasm+worker) | 340,568 B | 600,000 B |
| Largest dataset (transit samples)    |  50,302 B | 200,000 B |

## Browser == native

`scripts/parity.ts` fits all five cases in headless Chromium and compares
with the native reference JSONs. Blazar and radial velocity are
bit-identical in the checked fit values and HESSE errors. The largest
relative value difference is `2.95e-9` (rotation); the largest fresh-seed
HESSE error difference is `8.57e-6` (supernova). The number of evaluations
differs a little in three cases (browser/native): transit `1576/1586`,
rotation `1269/1271` and supernova `1547/1551`.

## Design notes

- Motion uses `motion/mini` (`animate()`) for DOM entrance transitions
  alongside an eased `requestAnimationFrame` loop for the numeric trace
  cursor. With Tailwind v4 and Radix, `motion/react` `LazyMotion` +
  `domAnimation` produces `178,731 B` gz of JS + CSS, above the
  `150,000 B` budget. `motion/mini` stays below it.
- `scripts/shots.ts` takes screenshots of all five cases at 1440 px and
  390 px, and `scripts/a11y.ts` checks accessibility and the first load. Both
  run locally in headless Chromium.
- Geist Mono is not self-hosted; the page uses the system monospace
  stack, so no extra font is loaded under the strict same-origin CSP.
