# Pantheon+ Hubble diagram source

- Source URL: https://zenodo.org/records/16365279, `Pantheon_SH0ES.dat`.
- Citation: *The Pantheon+ Analysis: The Full Data Set and Light-Curve Release* (2022), https://doi.org/10.3847/1538-4357/ac8b7a. The table supplies corrected magnitudes. The table supplies Hubble-diagram redshifts. The table supplies diagonal uncertainties.
- Licence: [CC BY 4.0](https://zenodo.org/records/16365279) on the archived dataset.
- Source SHA-256: `1cb0fc379ef066afdc2ffd1857681cc478024570d8a3eba284fb645775198cf8`.
- Reduction: The reduction script in this repository rebuilds all five tables in one run. It needs numpy and pdftotext. It downloads each source. It reads downloaded sources from a local directory when given an input directory. Exclude calibrators. Select redshifts from 0.01 to 1.5 inclusive. Bin the selected points into 80 logarithmic redshift bins. Use inverse-variance weighting in each bin. The v1 fit uses diagonal errors only. It omits the full covariance.
