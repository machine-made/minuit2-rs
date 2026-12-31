# Local 0.9.0 verification, 31 December 2026

The released reference remains ROOT v6-36-08. These runs compare the same
inputs on Linux x86-64 with Rust 1.101.0 and GCC 16.2.1. The C++17 builds
used `-O3 -DNDEBUG` and the same flags with `-march=znver4`.

| C++ source | Original fits | Contours | New bounded curvature fields |
|---|---:|---:|---:|
| [ROOT v6-36-08](https://github.com/root-project/root/tree/a8ca1b23e38d7dbe0ff24027894ca0f2ad65f1bd/math/minuit2) | 15/15 | 2/2 | 6/42 |
| [ROOT v6-42-02](https://github.com/root-project/root/tree/acbca62c4483b48d544f72e1c2a7c5483fe524ab/math/minuit2) | 15/15 | 2/2 | 42/42 |
| [GooFit used by iminuit 2.34.0](https://github.com/GooFit/Minuit2/tree/035820a70b41c3e29dafa1ea564b884b56ef0599) | 15/15 | 2/2 | 42/42 |

Both builds gave the same pass counts. The original Rust and C++ outputs
matched their respective frozen runs. Keep the [two new cases](../../verification/workloads/root_bounded_curvature.json)
separate. ROOT 6.36 took 34 and 6 objective calls. The newer references
and Rust took 37 and 9. The second-order chain rule for a bound includes
the external gradient times the second derivative of the transformation.
The older implementation omitted this term. The new comparison checks
eight flags or counts exactly and 34 numeric values within measured bounds.

With the matching reference runner, run the following from the repo root.

```sh
spec=verification/workloads/root_bounded_curvature.json
out="$PWD/.scratch/manual/bounded"
python3 -I scripts/compare_ref_vs_rust.py --workloads "$spec" --ref-bin "$REF_BIN" --report-dir "$out"
python3 -I scripts/parity_ulp.py --workloads "$spec" --ref-dir "$out/raw/ref" --rust-dir "$out/raw/rust" --report "$out/parity_ulp.json"
```

## Independent checks

- [Christoph Deil’s circle](https://github.com/cdeil/minuit-checks/tree/becd2699babe37caf4425f8f7a3b2340e71ac526/checks/profiles)
  has 64 vertices. Maximum absolute error in squared radius was 1.55% for
  all three references and 0.96% for default Rust. Both exceed the 0.1%
  target. The separate correction at `2bd94cc` reached 3.33e-16. It changed
  58 of 4,000 curved cases and remains separate for review.
- The ROOT 6.42.02 framework tests `testMinimizer` and `testADMinim` passed.
  The local [quadratic tutorials](../../tests/root_tutorials.rs) check four
  dimensions of problem size, call counts, uncertainties and covariance.
  Running upstream programs alone does not count as Rust coverage.
- Two extra ROOT sources outside the registered suite use the retired
  `UnBinData::Initialize` method. With constructor initialization in scratch
  space, `testNdimFit` passed and `testUnbinGausFit` failed. Its two independent
  component draws sample weights 0.8, 0.032 and 0.168 instead of 0.8, 0.16
  and 0.04. Correcting the draw alone still failed the fitted-parameter check.
- [Python results](../parity/dropin_compat.md) measure a separate API.

## Allocation measurements

The release probe counted allocations on the calling thread after one warm-up.
The inputs follow the Criterion workloads. The baseline was `a9a64ab` and
the candidate was `a47198e`. Run `cargo test --test allocations` to enforce
the budgets on the hot paths.

| Operation | Baseline | Candidate |
|---|---:|---:|
| 1,000 objective calls after setup, plain, mixed or 100 parameters | 1,000 | 0 |
| Rosenbrock Migrad | 667 | 265 |
| Quadratic 4D | 221 | 91 |
| Quadratic Migrad and Hesse | 266 | 137 |
| Gaussian fit and Hesse | 367 | 165 |
| MINOS | 286 | 182 |
| 12-point contour | 3,161 | 2,215 |

Rosenbrock allocated 22,242 bytes versus 34,156 before. All 3,000 random
starts matched. Timing remains inconclusive. The five-round Criterion run
covered 23 configurations and failed the 5% control threshold with 8.2%
drift. Repeat the full run before claiming a speedup.
