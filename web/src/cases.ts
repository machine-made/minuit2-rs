// Display metadata per case: titles, axis labels, scales and the lesson
// each dataset teaches. Numbers and limits come from the engine result.

export interface CaseMeta {
  id: string;
  title: string;
  lesson: string;
  detail: string;
  xLabel: string;
  yLabel: string;
  logX: boolean;
  logY: boolean;
  sourceLabel: string;
  sourceUrl: string;
}

export const CASES: CaseMeta[] = [
  {
    id: "blazar",
    title: "Gamma-ray spectrum of 3C 454.3",
    lesson: "MIGRAD, HESSE correlation and delta chi-squared",
    detail:
      "A log-parabola with an exponential cutoff fitted to the combined-flare Fermi-LAT spectrum. Watch how strongly the amplitude, index and curvature correlate, and how the MINOS errors differ from the symmetric HESSE ones.",
    xLabel: "Energy (GeV)",
    yLabel: "Flux (1e-6 ph cm^-2 s^-1 GeV^-1)",
    logX: true,
    logY: true,
    sourceLabel: "Davies et al. 2023, Zenodo 7573123 (CC BY 4.0)",
    sourceUrl: "https://zenodo.org/records/7573123",
  },
  {
    id: "transit",
    title: "Transit of WASP-18 b",
    lesson: "Parameter limits and a banana-shaped MINOS contour",
    detail:
      "A quadratic limb-darkened transit (small-planet approximation) on TESS data. The impact parameter is limited to 0..1, and its contour against a/R* bends into the classic banana.",
    xLabel: "Phase",
    yLabel: "Relative flux",
    logX: false,
    logY: false,
    sourceLabel: "TESS data-validation product via MAST (CC0)",
    sourceUrl:
      "https://exo.mast.stsci.edu/api/v0.1/dvdata/tess/100100827/table/?tce=TCE_1&sector=s0001-s0003",
  },
  {
    id: "rotation",
    title: "Rotation curve of DDO154",
    lesson: "Degeneracy between the disk mass-to-light ratio and the halo",
    detail:
      "Gas plus a scaled stellar disk plus a Burkert halo fitted to the SPARC rotation curve of one dwarf galaxy. Fix the mass-to-light ratio and refit: the halo absorbs the change, which is the degeneracy made visible.",
    xLabel: "Radius (kpc)",
    yLabel: "Velocity (km/s)",
    logX: false,
    logY: false,
    sourceLabel: "SPARC mass models, Lelli et al. 2016 (CC BY 4.0)",
    sourceUrl: "https://zenodo.org/records/16284118",
  },
  {
    id: "supernova",
    title: "Pantheon+ Hubble diagram",
    lesson: "HESSE ellipse against the MnContours curve",
    detail:
      "Flat wCDM fitted to 80 redshift bins of Pantheon+ supernovae, diagonal errors only (v1). The contour plot draws the exact profiled delta chi-squared = 1 curve over the HESSE ellipse.",
    xLabel: "Redshift z",
    yLabel: "Corrected magnitude",
    logX: true,
    logY: false,
    sourceLabel: "Pantheon+ (CC BY 4.0)",
    sourceUrl: "https://zenodo.org/records/16365279",
  },
  {
    id: "radial_velocity",
    title: "Radial velocity of 51 Peg b",
    lesson: "Local minima and fixed parameters — try a different start period",
    detail:
      "A Keplerian with circular orbit (eccentricity and argument of periastron fixed at zero) fitted to 27 APF and HIRES velocities. Free the fixed parameters and refit to see what the data can and cannot say about eccentricity.",
    xLabel: "BJD - 2450000 (days)",
    yLabel: "Velocity (m/s)",
    logX: false,
    logY: false,
    sourceLabel: "Morgan et al. 2026, Table 1 (CC BY 4.0)",
    sourceUrl: "https://doi.org/10.3847/1538-3881/ae6cfa",
  },
];

export function caseMeta(id: string): CaseMeta {
  const meta = CASES.find((entry) => entry.id === id);
  return meta ?? (CASES[0] as CaseMeta);
}
