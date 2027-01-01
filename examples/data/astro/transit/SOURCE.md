# WASP-18 b transit source

- Source URL: https://exo.mast.stsci.edu/api/v0.1/dvdata/tess/100100827/table/?tce=TCE_1&sector=s0001-s0003
- Citation: TESS Science Processing Operations Center data-validation product, accessed via the [STScI API tutorial](https://spacetelescope.github.io/notebooks/notebooks/MAST/TESS/beginner_tess_exomast/beginner_tess_exomast.html). The tutorial identifies TIC 100100827 as WASP-18 b. The tutorial describes `LC_DETREND`.
- Licence: [NASA-led mission data are CC0](https://science.data.nasa.gov/about/license), absent a restrictive notice. This is a TESS mission data-validation product.
- Source SHA-256: `3944488f1f64c33a5f31fae45bdc19e8961036b090b6ff54a2d0797dd87f5194`.
- Reduced `data.csv` SHA-256: `16be9181d21184cb6c780cb37c9a2d00e9d048620e1306be014b76cfdfed552d`.
- Cadence `samples.csv` SHA-256: `c81dd13d8bb15c6bbc7d8eb83a01ea5fd69566559703c7caecfecd8637580d88`.
- Reduction: The reduction script in this repository rebuilds all five tables in one run. It needs numpy and pdftotext. It downloads each source. It reads downloaded sources from a local directory when given an input directory. The MAST `PHASE` field is in days; divide by the WASP-18 b period, 0.941452 days, before wrapping to orbital cycles. Select points within 0.09 cycles of transit. Form 160 phase bins. Keep a bin when it holds at least five points. Write the mean phase, the mean detrended flux, and the within-bin standard error, with a floor of 2e-5. Write each bin's original cadence phases to `samples.csv`.

## Model

The transit model follows [Shporer et al. (2019)](https://doi.org/10.3847/1538-3881/ab0f96).

- Section 2: TESS observed WASP-18 with a 2-minute cadence.
- Section 3.1: the paper uses batman. Batman averages the 120 s exposure on a grid from `-T/2` to `T/2`. This model uses three samples on that grid.
- Section 3.1: quadratic limb darkening with fixed `u1 = 0.2192` and `u2 = 0.3127`. The disc integral splits at the planet-contact radii and uses 32-node Gauss–Legendre quadrature. A 512-point cubic table stores occulted light versus sky-plane separation.
- Section 3.1: eccentricity `e = 0.0091` and argument of periastron `ω = 269°` stay fixed, from Nymeyer et al. (2011) as cited there.
- Section 3.2, Equations 2–4: the phase curve uses the Table 2 harmonics. The transit occults the star term only, and only while the planet is in front of the star. The planet term stays, also at phase 0.5, where the star hides the planet. The data end at 0.09 cycles from the transit. Equation 4 normalises by `1 + fp − |B1|`.
- Table 2: `fp = 341` ppm, `A1 = 21`, `A2 = −4`, `A3 = −14`, `B1 = −174.4`, `B2 = −190.5`, `B3 = −3.9` ppm.

Each bin averages the model over that bin's original cadences from `samples.csv`. The four free parameters are the radius ratio, the impact parameter, `a/Rs`, and an additive baseline.

## Comparison with the published TESS fit

Shporer et al. report period `0.9414526 ± 0.0000016` days, depth `(Rp/Rs)^2 = 9439 ± 27` ppm, `a/Rs = 3.562 ± 0.023`, and impact parameter `b = 0.318 ± 0.019`. This example's period `0.941452` days is an input to phase conversion, within the published error. The phase-only MAST table cannot estimate a period.

The native MIGRAD fit of the 160 binned points gives depth `9452.78` ppm, `a/Rs = 3.5708`, `b = 0.3149`, and `χ² = 172.841`. Depth, `a/Rs`, and `b` sit inside the published errors.

| Fit on this MAST table | Depth (ppm) | a/Rs | b | χ² |
| --- | ---: | ---: | ---: | ---: |
| Full published model, midpoint exposure, 3 samples | 9468 | 3.550 | 0.332 | 170.36 |
| Full published model, midpoint exposure, 21 samples | 9467 | 3.552 | 0.331 | 170.58 |
| Full published model, exposure grid from `-T/2` to `T/2` as in batman, 21 samples | 9465 | 3.554 | 0.329 | 170.79 |
| This example, same batman grid, 3 samples | 9453 | 3.571 | 0.315 | 172.84 |
| Shporer et al. (PDC series and joint phase-curve fit) | 9439 ± 27 | 3.562 ± 0.023 | 0.318 ± 0.019 | — |

The first three rows come from this example with another exposure grid. Set `EXPOSURE_SAMPLES` and `EXPOSURE_STEPS` in `examples/astro_shared/mod.rs`. For a midpoint grid of `n` samples, use `(sample + 0.5) / n` for the place in the exposure in `transit_cadence`. The midpoint grid gives 9468 ppm with 3 samples and 9467 ppm with 21. The first is 2 ppm above the 9466 ppm upper edge of the published interval.

The remaining term is the exposure grid. Section 2 gives the 2-minute cadence. Section 3.1 uses batman. Batman places the samples at both ends of the exposure, `-T/2` and `T/2`. The midpoint grid never reaches those ends. The batman grid gives 9465 ppm with 21 samples. With three samples it gives 9453 ppm, `a/Rs = 3.571`, and `b = 0.315`. Both depths sit inside the published errors. The three-sample exposure calculation copies batman's endpoint grid but is not a physical box average: the 21-sample midpoint box average gives 9467 ppm, about 14 ppm deeper than this example's 9453 ppm. This quadrature error supplies about half of the 27 ppm published-depth margin. The fixed phase-curve terms come from the same star and data, so agreement with the paper is a model-consistency check, not an independent depth measurement.

Shporer et al. fit the SPOC PDC time series and a joint phase-curve model (Sections 3.3 and 3.5). This example fits the MAST data-validation `LC_DETREND` product. Contamination is negligible in Section 3.4. Depth in both comparisons is `(Rp/Rs)^2` (Table 2 note c). Section 3.5 uses a uniform per-point uncertainty on each orbit. This binned table keeps the within-bin standard error.
