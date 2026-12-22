# Stage-2 benchmark

`run.py` compares extended Rosenbrock, a diagonal quadratic with condition number 10⁴, and a Gaussian fit at n = 2, 5, 10, 20, 50. Both runners use the same formulas and deterministic data. Each problem, dimension, side, and gradient mode has 30 timed repeats plus one untimed warmup. Parallel throughput uses 32 independent 10-dimensional quadratic fits per sample, with 1, 2, 4, or 8 Rayon workers.

## Gaussian fit

For n parameters, the model is a sum of floor(n/2) Gaussian components. Each component has a fitted amplitude and mean; its width is fixed at 0.6. Odd n adds a fitted constant background, giving exactly n fitted parameters. The true means are 3k, and true amplitudes are 1 + 0.1k/floor(n/2), for component index k. The true background is 0.02 when present. Eight observation abscissas per component lie at its mean plus offsets -1.5 to 2.0 in steps of 0.5. The synthetic observations are model values plus uniform noise in [-0.001, 0.001] from a 32-bit xorshift generator seeded with 12345. Rust and C++ generate the same data before minimization. The fit minimizes the sum of squared residuals; the analytic path supplies exact derivatives of that objective.

## Builds and timing

Build Rust with `cargo build --release --example stage2 --features parallel`. Build the C++ runner with the bundled ROOT Minuit2 libraries:

```sh
g++ -O3 -DNDEBUG -std=c++17 \
  -I<root_ref>/math/minuit2/inc benches/stage2/root.cpp \
  <root_ref_build>/minuit2/lib/libMinuit2.a \
  <root_ref_build>/minuit2/lib/libMinuit2Math.a \
  -o benches/stage2/root_runner
```

The actual build uses the absolute paths under the repository's `third_party` directory. Run `python3 benches/stage2/run.py` only in an exclusive Slurm `LocalQ` allocation with `--mem=8G`. The script records the Slurm allocation details, node, memory, load at start, source SHA, compiler versions and flags, CPU, and ROOT build line in `results.json`. Standard output is captured in a non-empty timing log. `python3 benches/stage2/run.py --render-only` regenerates `table.md` from an existing results file without timing.

## Accuracy and interpretation

The table uses Euclidean parameter distance and **relative Frobenius covariance distance**, the latter divided by the norm of the C++ covariance. For valid fits, comparison thresholds are 1e-4 for parameters and 1e-3 for relative covariance. Invalid fits are labeled INVALID and have no reported accuracy distance. These thresholds report agreement; they do not change library acceptance criteria.

Timing columns report observations, not a claim that a difference exceeds noise. MAC-174 has not supplied an applicable completed noise calibration for this benchmark; no timing difference is classified as real until that band is available. The min, median, max, and IQR expose variation in the 30 samples.

## Measured accuracy gaps

All valid Gaussian and quadratic cells, and Rosenbrock n = 2 and 5, meet both reporting thresholds. Across Gaussian n = 2..50, the largest Rust-to-C++ parameter distance is 2.25e-11 and the largest relative covariance distance is 8.09e-12.

The remaining valid Rosenbrock exceptions are n = 10 with numerical gradients (parameter distance 0.00396, relative covariance distance 0.00989), n = 20 with analytic gradients (0.00450 and 0.0446), and n = 50 with analytic gradients (0.000956 and 0.0719). These are different stopping points and local covariance estimates at the default Migrad tolerance; they are reported as gaps, not parity passes. For numerical gradients at n = 20 and 50, both sides are INVALID after roughly the default call limits: C++ and Rust use 4,201/4,235 calls at n = 20 against 4,200, and 17,776/17,766 at n = 50 against 17,700. The table reports no accuracy distance for those cells.
