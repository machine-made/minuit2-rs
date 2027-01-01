# Executed Surface Mapping

Join of reference executed C++ functions with traceability matrix mappings.

## Summary

- Executed C++ functions: **618**
- Mapped to implemented Rust symbols: **193**
- Of these, **48** use exact signatures in `verification/traceability/executed_symbols.csv`.
- These are source links. Run the named tests separately to check behavior.
- Unmapped executed functions: **425**
- Unmapped priority split: P0=0, P1=0, P2=425
- Gate (`P0 == 0 and P1 == 0`): **PASS**
- Coverage workloads used: **12**

## Artifacts

- `reports/verification/executed_surface_mapping.md`
- `reports/verification/executed_surface_gaps.csv`
- `reports/verification/executed_surface_manifest.json`

## Top Gap Files

- `inc/Minuit2/MnPrint.h`: 220
- `inc/Minuit2/MnMatrix.h`: 75
- `inc/ROOT/span.hxx`: 22
- `src/MnMatrix.cxx`: 14
- `src/MnPrint.cxx`: 9
- `src/MPIProcess.h`: 5
- `src/MnApplication.cxx`: 5
- `inc/Minuit2/FunctionGradient.h`: 4
- `src/MPIProcess.cxx`: 4
- `src/MnHesse.cxx`: 4
- `inc/Minuit2/MinimumBuilder.h`: 3
- `inc/Minuit2/MinimumParameters.h`: 3
- `inc/Minuit2/MinosError.h`: 3
- `inc/Minuit2/ContoursError.h`: 2
- `inc/Minuit2/FunctionMinimum.h`: 2

## Top P0/P1 Gaps

| Priority | Upstream file | Symbol | Mapping status | Call count |
|---|---|---|---|---|
| - | - | - | - | - |

