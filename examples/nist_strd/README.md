# NIST StRD Example

## Goal
Validate nonlinear regression fits against NIST Statistical Reference Datasets (StRD) certified values.

## Data
- `examples/data/nist/Misra1a.dat`
- `examples/data/nist/Hahn1.dat`
- `examples/data/nist/Rat43.dat`

Primary references:
- `https://www.nist.gov/itl/sed/products-services/statistical-reference-data-sets-strd`
- `https://www.itl.nist.gov/div898/strd/nls/data/misra1a.shtml`
- `https://www.itl.nist.gov/div898/strd/nls/data/ratkowsky3.shtml`

## Run
```bash
examples/nist_strd/run.sh
```

`run.sh` prints the total execution time and generates figures.

## Fits
- Misra1a: exponential model (2 parameters)
- Hahn1: rational cubic/cubic model (7 parameters)
- Rat43: sigmoidal growth model (4 parameters)

The example prints fitted vs certified parameter values and RSS differences.
In the stored results, each parameter differs from its certified value by less than one part in a million.

The column `error` belongs to a sum of squares in which each point has an uncertainty of 1.
NIST's standard deviations use the scatter of the points instead. To compare them, multiply `error` by
the residual standard deviation, `sqrt(rss / (points - parameters))`.

Hesse calculates mixed second derivatives from one side only. For the strongly correlated parameters of
Hahn1, its errors are up to 3.3 percent smaller than those from exact second derivatives.

## Output
- `examples/nist_strd/output/nist_summary.csv`
- `examples/nist_strd/output/nist_misra1a_curve.csv`
- `examples/nist_strd/output/nist_hahn1_curve.csv`
- `examples/nist_strd/output/nist_rat43_curve.csv`
- Figures:
  - `examples/nist_strd/figures/nist_strd_fits.png`
  - `examples/nist_strd/figures/nist_strd_rel_error.png`
