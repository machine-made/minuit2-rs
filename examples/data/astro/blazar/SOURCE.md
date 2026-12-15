# 3C 454.3 gamma-ray spectrum source

- Source URL: https://zenodo.org/records/7573123, file `3C454.3_data_seds.npy`.
- Citation: Davies, Meyer and Cotter (2023), *Constraints on axionlike particles from a combined analysis of three flaring Fermi flat-spectrum radio quasars*, Physical Review D 107, 083027, https://doi.org/10.1103/PhysRevD.107.083027. The file holds the combined-flare Fermi-LAT spectral energy distribution of 3C 454.3: 240 fine bins from 100 MeV to 500 GeV with differential flux, error and test statistic per bin.
- Licence: [CC BY 4.0](https://zenodo.org/records/7573123) on the Zenodo record.
- Source SHA-256: `f5bc15de5a50037329858e8a1352b8c78cc83919d21b999a21fb9693a97bed4c`.
- Reduction: `python3 scripts/astro/reduce.py` (needs numpy). Take entry [0, 0], the combined-flare SED. Rebin into 0.1 dex bins by inverse-variance weighted mean of the fine-bin fluxes. Keep bins whose maximum fine-bin TS exceeds 25. Convert flux from per MeV to per GeV and scale to units of 1e-6 ph cm^-2 s^-1 GeV^-1. Energy is the geometric centre of each bin, in GeV.
