# WASP-18 b transit source

- Source URL: https://exo.mast.stsci.edu/api/v0.1/dvdata/tess/100100827/table/?tce=TCE_1&sector=s0001-s0003
- Citation: TESS Science Processing Operations Center data-validation product, accessed via the [STScI API tutorial](https://spacetelescope.github.io/notebooks/notebooks/MAST/TESS/beginner_tess_exomast/beginner_tess_exomast.html). The tutorial identifies TIC 100100827 as WASP-18 b. The tutorial describes `LC_DETREND`.
- Licence: [NASA-led mission data are CC0](https://science.data.nasa.gov/about/license), absent a restrictive notice. This is a TESS mission data-validation product.
- Source SHA-256: `3944488f1f64c33a5f31fae45bdc19e8961036b090b6ff54a2d0797dd87f5194`.
- Reduction: The reduction script in this repository rebuilds all five tables in one run. It needs numpy and pdftotext. It downloads each source. It reads downloaded sources from a local directory when given an input directory. The MAST `PHASE` field is in days; divide by the WASP-18 b period, 0.941452 days, before wrapping to orbital cycles. Select points within 0.09 cycles of transit. Form 160 phase bins. Calculate the mean detrended flux in each bin and its standard error, with a floor of 2e-5. The model uses a small-planet approximation and fixed quadratic limb-darkening coefficients.

## Comparison with the published TESS fit

[Shporer et al. (2019)](https://doi.org/10.3847/1538-3881/ab0f96) fit the TESS light curves with a quadratic limb-darkening law, coefficients `u1 = 0.2192`, `u2 = 0.3127`, and a transit model that integrates the stellar brightness across the planet's disc. They report period `0.9414526 ± 0.0000016` days, depth `(Rp/Rs)^2 = 9439 ± 27` ppm, `a/Rs = 3.562 ± 0.023`, and impact parameter `b = 0.318 ± 0.019`. This example's period `0.941452` days is an input to phase conversion, within the published error; the phase-only MAST table cannot estimate a period.

On this repository's 160 binned `LC_DETREND` points, the fits below use the same four free parameters, limits, diagonal errors, and numerical MIGRAD strategy 2. The full-disc comparison integrates the quadratic intensity over stellar annuli, splitting at the planet-contact radii and using 128-point Gauss–Legendre quadrature. Repeating with 32 and 64 nodes gave depths 9572.56 and 9572.69 ppm with the published coefficients, versus 9572.70 ppm at 128 nodes.

| Model on this reduced table | Depth (ppm) | a/Rs | b | χ² |
| --- | ---: | ---: | ---: | ---: |
| Committed small-planet model, `u1=0.30`, `u2=0.20` | 9630 | 3.371 | 0.421 | 209.85 |
| Small-planet model, published coefficients | 9658 | 3.325 | 0.446 | 238.42 |
| Full-disc integration, original coefficients | 9556 | 3.494 | 0.353 | 169.78 |
| Full-disc integration, published coefficients | 9573 | 3.479 | 0.362 | 177.97 |
| Shporer et al. (different light-curve processing and fit) | 9439 ± 27 | 3.562 ± 0.023 | 0.318 ± 0.019 | — |

Changing only the coefficients moves the small-planet depth 28 ppm **away** from the published value. Replacing the small-planet approximation with full-disc integration at the original coefficients moves depth 74 ppm, a/Rs 0.123, and b 0.068 toward the published fit. With both changes, the remaining offsets are 134 ppm in depth, 0.083 in a/Rs, and 0.044 in b. These residuals are measured but not attributed to a specific cause: this example fits the MAST data-validation detrended product after binning, while the publication fits its own processed time series and a fuller phase-curve model. The comparison does not establish which processing or model choice accounts for the residuals.
