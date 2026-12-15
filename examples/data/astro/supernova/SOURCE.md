# Pantheon+ Hubble diagram source

- Source URL: https://zenodo.org/records/16365279, `Pantheon_SH0ES.dat`.
- Citation: Scolnic et al. (2022), *The Pantheon+ Analysis: The Full Data Set and Light-Curve Release*, https://doi.org/10.3847/1538-4357/ac8b7a. The table supplies corrected magnitudes, Hubble-diagram redshifts and diagonal uncertainties.
- Licence: [CC BY 4.0](https://zenodo.org/records/16365279) on the archived dataset.
- Source SHA-256: `1cb0fc379ef066afdc2ffd1857681cc478024570d8a3eba284fb645775198cf8`.
- Reduction: `python3 scripts/astro/reduce.py`. Exclude calibrators; select 0.01 <= z <= 1.5; inverse-variance bin into 80 logarithmic redshift bins. The v1 fit uses diagonal errors only and omits the full Pantheon+ covariance.
