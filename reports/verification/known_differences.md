# Known Differences Ledger (ROOT `v6-36-08` vs `minuit2-rs`)

This ledger records currently observed differences from differential verification runs.

## D-001: Registered NFCN divergence on quadratic fixed-parameter workloads

- Workloads and call counts (ROOT / minuit2-rs):
  - `quadratic3_fixx_migrad`: 29 / 24
  - `quadratic3_fixx_hesse`: 39 / 34
- Cause: ROOT counts the seed probes of `Numerical2PGradientCalculator`; the stopping points differ as well.
- Classification: `algorithmic/path-efficiency`
- Severity: `low` (call counts, and a different stopping point)
- Expected: `yes`
- Evidence:
  - `reports/verification/diff_summary.md`
  - `reports/verification/diff_results.csv`
  - `verification/workloads/root_minuit2_v6_36_08.json` (`nfcn_rel_waiver` on the two workloads only)
- ROOT v6-36-08 source cited:
  - `third_party/root_ref/math/minuit2/src/MnSeedGenerator.cxx`: numerical seed generation first evaluates the starting point with `MnFcnCaller{fcn}(x)` and then calls `gc(pa)`.
  - `third_party/root_ref/math/minuit2/src/Numerical2PGradientCalculator.cxx`: `operator()(par)` constructs an `InitialGradientCalculator` and then central-difference probes each variable parameter via `mfcnCaller(x)` at `xtf + step` and `xtf - step` for up to `GradientNCycles()` cycles.
  - `third_party/root_ref/math/minuit2/src/InitialGradientCalculator.cxx`: the initial rough gradient itself is heuristic and does not call the FCN.
- Details:
  - The counter test in `tests/nfcn_accounting.rs` checks running totals on a synthetic fixed-parameter function.
    It does not check this runner's 24-call and 34-call totals.
  - Migrad uses 24 calls against ROOT's 29. Rust stops at EDM `1.492603e-05`; ROOT reaches `1.072811e-25`.
  - Hesse uses 34 calls against ROOT's 39. The Rust count includes 24 Migrad calls and 10 Hesse calls.
  - Analytical gradients now receive numerical curvature and steps before numerical Hesse, following `MnHesse.cxx:202-210`.
  - The runner uses analytical gradients in Rust. The remaining gap includes different seed work and stopping EDM; the old counter reset does not explain it.
  - Correctness metrics pass tolerances, including `quadratic3_fixx_migrad` parameter max abs diff `3.886512e-04` and `quadratic3_fixx_hesse` covariance max abs diff `5.869853e-10` in the current differential report.
- Disposition: registered in the manifest under `divergences`. The parity report counts each as expected only while both counts are exactly these.
  `fval` and `params` of the two workloads have their own measured tolerances for the different stopping point.
  On this quadratic the `fval` difference, 1.4926033e-5, equals the difference of the two `edm` values.
- Next step:
  - Isolate the remaining seed and stopping differences before further changes.

## D-003: Residual Rosenbrock covariance differences

- Workloads and measured maximum absolute covariance differences:
  - `rosenbrock2_migrad`: `1.771473e-09`
  - `rosenbrock2_minimize`: `1.771473e-09`
  - `rosenbrock2_migrad_strategy2`: `1.106493e-11`
- Classification: `numerical/residual`
- Severity: `low`; all covariance differences are within the relative parity tolerance of 1e-7.
- Evidence: `reports/verification/diff_results.csv` and the stored outputs in `reports/verification/raw/ref/` and `reports/verification/raw/rust/`.
- Details: the strategy-2 seed Hesse, triangular covariance-update sum, and line-search corrections closed the former 0.13–0.18 gap.
- Disposition: retain this entry for the measured residuals; their precise rounding source remains unisolated.

## Resolved since previous snapshot

- Upper-limited Migrad now follows ROOT's negative-curvature seed step at a zero gradient.
  `NegativeG2LineSearch.cxx:80-83` uses the signed gradient step when curvature is negative.
  The first differing evaluation was call 10, during seed generation.
  Rust formerly probed `[0.3999999999999999, -1.9142135623730951]`; ROOT probed `[0.4, -1.5000001261539815]`.
  The upper transform now retains rounding residuals through ROOT's expression, evaluated in `long double` at `SqrtUpParameterTransformation.cxx:22-26`.
  Both runs use 61 calls, including 39 seed calls and 10 Hesse calls.
  All call vectors agree within relative `1e-9`; the measured maximum difference is `2.3e-16`.
  The sine derivative retains its sign, following `SinParameterTransformation.cxx:53-56`, fixing covariance signs on the falling branch.
  The manifest now compares the two-sided, upper-limited, and limited-scan workloads, including errors and covariance.
  Every added numerical field differs from the stored ROOT output by less than `1e-9` absolutely.
  The live reference binary differs from those stored files in parameters, errors, covariance, function value, and EDM.
  Those residuals remain below `1e-9` absolutely; the stored reference files remain the oracle.

- D-005: the seed gradient now keeps its curvature floor fixed across each parameter's cycles, following `Numerical2PGradientCalculator.cxx:115-151`.
  Hesse refinement starts from the diagonal sweep and follows `HessianGradientCalculator.cxx:68-132` for steps and stopping.
  Rosenbrock now uses 140 calls on both sides, including four refinement calls.
  `tests/call_trace_parity.rs` compares all 140 vectors with the stored ROOT trace at relative tolerance `1e-9`.
  Hahn1 now uses 456 calls on both sides, including fourteen refinement calls.
  Its Hesse pass starts after 294 calls; both continuations take 112 calls.
  The Rust traces under `raw/trace/` were regenerated twice with identical results and verified user call totals.
- D-006: both Minos rows now report 38 calls before Minos runs.
  Both runners make 28 Migrad calls and 10 standalone Hesse calls.
  Each Hesse pass uses one centre, four diagonal, four refinement and one mixed evaluation.
  Evidence: `tools/root_evidence/nfcn_accounting.rs` and the matching stored ROOT and Rust traces under `raw/trace/`.

- Previous `NoG2CallsWhenFCHasNoG2` P0 gap resolved by adding optional FCN `has_g2()/g2()` and `has_hessian()/hessian()` contract and porting the regression as `tests/root_reference_minuit2.rs::root_no_g2_calls_when_fcn_has_no_g2`.
- Previous `quadratic2_simplex` correctness fail resolved after aligning Simplex EDM tolerance semantics with ROOT (`minedm = tolerance * Up`).
- Previous `rosenbrock2_minimize` correctness fail resolved after aligning `MnMinimize` flow with ROOT combined minimizer logic and propagating covariance from final minimum state.

## Reference trace evidence

- `nfcn_accounting_quadratic2_upper_limited_migrad.{root,rust}.json` records every upper-limited evaluation and its phase.
  The headers of `tools/root_evidence/nfcn_accounting.{cpp,rs}` give the build and run commands.
  `tests/limited_call_trace_parity.rs` checks all 61 calls against the stored ROOT trace.

- The stored ROOT trace of the strategy-2 Rosenbrock run is generated by `tools/ref_runner_cpp/main.cpp` using `MnTraceObject`, attached through `Builder().SetTraceObject`.
  The program's header gives build and run commands for `reports/verification/raw/trace/rosenbrock2_migrad_strategy2.root.jsonl`.
  It uses the reference workload's objective, start, steps, and strategy.
  Iteration 1 gives `dcovar = 0.16098749348302552`; successful seed Hesse gives exactly zero.
- The stored direct ROOT v6-36-08 line-search evidence is generated by `tools/root_evidence/linesearch_open_step.cpp`.
  Its header gives build and run commands for `reports/verification/raw/trace/linesearch_open_step.root.json`.
  It calls `MnLineSearch` on the quartic in `tests/linesearch_open_step.rs`.
  The stored start, direction, and directional derivative reproduce lambda `10.39095385821868` and fval `-2191.6554284992781`.
  Both records use the existing reference Minuit2 library.

## Open finding: Minos crossing search (not registered, fails the parity report)

- Fields: `quadratic2_minos_p1.minos.lower` and `.upper`.
- ROOT / minuit2-rs: -0.5022384042151457 / -0.5022370303189878 and 0.5006052561112967 / 0.500603969712352.
- Relative differences 2.7e-6 and 2.6e-6. The two ROOT builds differ by 6.6e-13 on these fields.
- Cause: `MnFunctionCross.cxx` sets the crossing tolerance to 0.01 and returns `sqrt(up / (f - fmin)) - 1` after the first fit when `|f - (fmin + up)| < 0.01 * up`.
  `src/minos/function_cross.rs` keeps 0.1, has no such return and extrapolates through further fits.
- Check: with that return added in a temporary build, both values equal ROOT's bit for bit.
- Also seen, with no effect on these values: ROOT starts the other parameters shifted along their correlation (`MnMinos.cxx`, `FindCrossValue`); minuit2-rs does not.
  After the same 38 calls, ROOT spends 16 calls in Minos and minuit2-rs 48.

## Parity report

`parity/parity_ulp.json` covers 15 workloads and 218 fields: 80 under exact rules, 138 under measured tolerances.
Two fields are registered divergences (D-001) and two fail (the finding above).
Each rule and its reason is in `verification/workloads/root_minuit2_v6_36_08.json`.
`verification/workloads/root_spread.json` records how far ROOT moves between two builds of the same source: one without and one with fused multiply-add (`-march=native`).
The outputs of the second build are in `raw/ref_native/`. To rebuild it:

```bash
ROOT_OPT_FLAGS="-O3 -march=native -DNDEBUG" CXX=g++ \
  ROOT_BUILD_DIR=third_party/root_ref_build/native/minuit2 \
  RUNNER_BUILD_DIR=third_party/root_ref_build/native/ref_runner \
  scripts/build_root_reference_runner.sh v6-36-08
for f in reports/verification/raw/ref/*.json; do
  w=$(basename "$f" .json)
  third_party/root_ref_build/native/ref_runner/ref_runner --workload "$w" > "reports/verification/raw/ref_native/$w.json"
done
python3 scripts/parity_ulp.py --write-spread
```

`quadratic2_no_g2_migrad` now gives `+0.0` off the covariance diagonal, as ROOT does.
The 2 x 2 inverse of `nalgebra` returned `-0.0` there.
