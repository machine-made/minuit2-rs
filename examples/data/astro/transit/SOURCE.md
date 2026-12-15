# WASP-18 b transit source

- Source URL: https://exo.mast.stsci.edu/api/v0.1/dvdata/tess/100100827/table/?tce=TCE_1&sector=s0001-s0003
- Citation: TESS Science Processing Operations Center data-validation product, accessed via the [STScI API tutorial](https://spacetelescope.github.io/notebooks/notebooks/MAST/TESS/beginner_tess_exomast/beginner_tess_exomast.html). The tutorial identifies TIC 100100827 as WASP-18 b and describes `LC_DETREND`.
- Licence: [NASA-led mission data are CC0](https://science.data.nasa.gov/about/license), absent a restrictive notice. This is a TESS mission data-validation product.
- Source SHA-256: `3944488f1f64c33a5f31fae45bdc19e8961036b090b6ff54a2d0797dd87f5194`.
- Reduction: `python3 scripts/astro/reduce.py`. Select phase within 0.09 of transit, form 160 phase bins, calculate mean detrended flux and its standard error with a 2e-5 floor. The model uses a small-planet approximation with fixed quadratic limb-darkening coefficients.
