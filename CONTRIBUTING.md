# Contributing

Keep changes focused and preserve the public API unless an API change has been agreed.
Explain changes to numerical results and keep existing tolerances and waivers.

Run these checks before submitting a pull request:

```sh
mise run check
python3 -I scripts/check_rust_baseline.py
```

The second command compares with stored files from Linux on x86-64. The numbers must be exactly equal, so run it there. On another platform, it can fail because of a last digit.

[mise](https://mise.jdx.dev) installs cargo-nextest, cargo-deny, Bun, uv and the WebAssembly tools, and `mise.toml` lists every step of the check.
The WebAssembly builds need `rustup target add wasm32-unknown-unknown`.
Add `--profile quick` to a Cargo command for optimized builds while you work. Use `--release` for timings.

Run the selected house checks from outside the repository, using a local copy of the standards audit:

```sh
python3 -I path/to/standards/scripts/audit.py path/to/minuit2-rs --only changelog,files,deny,rust-toolchain,actions-pinned,dependabot
```

Every numerical change needs a differential run against the ROOT reference runner:

```sh
python3 -I scripts/compare_ref_vs_rust.py --report-dir "$PWD/target/verification"
python3 -I scripts/compare_ref_vs_rust.py --workloads verification/workloads/root_contours.json --report-dir "$PWD/target/verification/contours"
```

Build the reference runner with `scripts/build_root_reference_runner.sh` before running that comparison.
Review every changed field, including function call counts.

A change that must keep every result needs a bit-for-bit comparison with its parent commit:

```sh
python3 -I scripts/compare_random_starts.py PARENT HEAD
```

A change to the call limit of `MnMinimize` needs a comparison of its 14,400 difficult fits with ROOT:

```sh
python3 -I verification/call_limits/run.py PARENT HEAD
```

`tests/random_fits` compares 202 fits with ROOT in the normal test run.
`python3 -I scripts/refresh_random_fits.py RUNNER` writes ROOT's results again.
A result that differs from ROOT on purpose needs a reason in `why`.

A change to the search near a parameter limit, or to MINOS, needs a count of the wrong results in 15,000 random fits.
RUNNER is the same program, and the script needs NumPy:

```sh
python3 -I verification/wrong_limits/run.py RUNNER PARENT HEAD
```

A change to the order or the search of contour points needs a count of the contours in the wrong order:

```sh
python3 -I verification/contour_order/run.py RUNNER PARENT HEAD
```

Keep the committed workload results unchanged when checking lint or documentation edits.
The criterion benchmarks no longer run on GitHub Actions. Run on a quiet benchmark machine:
`bash scripts/bench_x3.sh origin/main HEAD`
