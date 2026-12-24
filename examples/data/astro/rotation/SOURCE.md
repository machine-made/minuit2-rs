# DDO154 rotation curve source

- Source URL: https://zenodo.org/records/16284118, `Rotmod_LTG.zip`, `DDO154_rotmod.dat`.
- Citation: *SPARC: Mass Models for 175 Disk Galaxies with Spitzer Photometry and Accurate Rotation Curves* (2016), https://doi.org/10.3847/0004-6256/152/6/157. It supplies observed rotation contributions. It supplies gas contributions. It supplies stellar-disk contributions.
- Licence: [CC BY 4.0](https://zenodo.org/records/16284118) on the archived dataset.
- Source SHA-256: `0a80cc90714828cc28b7dd57923576714d209f2490328c087c4a4ad607faf588` for the `Rotmod_LTG.zip` archive.
- Reduction: The reduction script in this repository rebuilds all five tables in one run. It needs numpy and pdftotext. It downloads each source. It reads downloaded sources from a local directory when given an input directory. The script reads the `DDO154_rotmod.dat` file inside the archive. Keep the radius. Keep the observed velocity. Keep the observed velocity error. Keep the gas contribution. Keep the disk contribution.
