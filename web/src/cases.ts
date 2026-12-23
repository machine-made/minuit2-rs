// Display metadata per case: titles, axis labels, math formulas,
// Rust snippets, and the Minuit2 concept each dataset teaches.

export interface CaseMeta {
  id: string;
  shortTitle: string;
  title: string;
  instrument: string;
  lesson: string;
  detail: string;
  experimentHint: string;
  xLabel: string;
  yLabel: string;
  logX: boolean;
  logY: boolean;
  formula: string;
  rustSnippet: string;
  sourceLabel: string;
  sourceUrl: string;
  paramLabels: Record<string, string>;
}

export const CASES: CaseMeta[] = [
  {
    id: "blazar",
    shortTitle: "3C 454.3 Blazar",
    title: "Gamma-ray spectrum of 3C 454.3",
    instrument: "Fermi-LAT · 23 bins",
    lesson: "MIGRAD, HESSE correlation & delta chi-squared",
    detail:
      "A log-parabola with an exponential cutoff fitted to the combined-flare Fermi-LAT spectrum. Amplitude, spectral index, curvature and cutoff are tightly coupled — inspect the correlation matrix and asymmetric MINOS bounds.",
    experimentHint:
      "Try fixing curvature or inverse_cutoff to compare pure power-law vs curved models via delta chi-squared.",
    xLabel: "Energy (GeV)",
    yLabel: "Flux (1e-6 ph cm⁻² s⁻¹ GeV⁻¹)",
    logX: true,
    logY: true,
    formula: "F(E) = A · E^(−α − β·ln E) · exp(−E / E_cut)",
    rustSnippet: `let minimum = MnMigrad::new()
    .add_lower_limited("amplitude", 3.0, 0.3, 0.0)
    .add_limited("index", 2.2, 0.1, 0.5, 5.0)
    .add_limited("curvature", 0.0, 0.02, -0.5, 0.5)
    .add_limited("inverse_cutoff", 0.0, 0.01, -0.5, 0.5)
    .with_strategy(2)
    .tolerance(1e-8)
    .minimize(&fcn);
let hesse = MnHesse::new().calculate(&fcn, &minimum);
let contour = MnContours::new(&fcn, &hesse).points(0, 1, 8);`,
    sourceLabel: "Davies et al. 2023, Zenodo 7573123 (CC BY 4.0)",
    sourceUrl: "https://zenodo.org/records/7573123",
    paramLabels: {
      amplitude: "Amplitude A",
      index: "Spectral index α",
      curvature: "Curvature β",
      inverse_cutoff: "1 / E_cut (GeV⁻¹)",
    },
  },
  {
    id: "transit",
    shortTitle: "WASP-18 b Transit",
    title: "Exoplanet transit of WASP-18 b",
    instrument: "TESS · 160 bins",
    lesson: "Bounded transforms & banana-shaped MINOS contour",
    detail:
      "Quadratic limb-darkened transit fitted to TESS phase-folded photometry. Impact parameter b is constrained to [0, 1] using Minuit's internal sin transform, bending the b vs a/R★ contour into a curved banana.",
    experimentHint:
      "Compare the curved MnContours polygon against the linear HESSE ellipse and watch the b profile bend.",
    xLabel: "Orbital phase",
    yLabel: "Relative flux",
    logX: false,
    logY: false,
    formula: "F(φ) = baseline − blocked_light(separation(b, a/R★, φ), R_p/R★)",
    rustSnippet: `let minimum = MnMigrad::new()
    .add_limited("radius_ratio", 0.097, 0.005, 0.01, 0.2)
    .add_limited("impact_parameter", 0.33, 0.05, 0.0, 1.0)
    .add_limited("a_over_r", 3.55, 0.2, 1.0, 8.0)
    .add("baseline", 0.0, 0.0001)
    .with_strategy(2)
    .tolerance(1e-8)
    .minimize(&fcn);
let hesse = MnHesse::new().calculate(&fcn, &minimum);
let minos_b = MnMinos::new(&fcn, &hesse).minos(1);`,
    sourceLabel:
      "TESS WASP-18 b product via MAST (NASA mission data: CC0 absent a restrictive notice)",
    sourceUrl:
      "https://spacetelescope.github.io/notebooks/notebooks/MAST/TESS/beginner_tess_exomast/beginner_tess_exomast.html",
    paramLabels: {
      radius_ratio: "R_p / R★",
      impact_parameter: "Impact parameter b",
      a_over_r: "Scaled separation a / R★",
      baseline: "Flux baseline",
    },
  },
  {
    id: "rotation",
    shortTitle: "DDO154 Rotation",
    title: "Rotation curve of DDO154",
    instrument: "SPARC · 12 radii",
    lesson: "Disk-halo degeneracy, fix/free toggles & 2D contours",
    detail:
      "Baryonic gas plus a scaled stellar disk and a Burkert dark-matter halo fitted to SPARC kinematics. Fix mass_to_light at a higher or lower start value and refit: the halo scale and density absorb the shift.",
    experimentHint:
      "Slide mass_to_light to 0.8, toggle Fixed on, and click Refit to see the halo parameters shift.",
    xLabel: "Radius (kpc)",
    yLabel: "Circular velocity (km/s)",
    logX: false,
    logY: false,
    formula: "V²(r) = V_gas² + Y★·V_disk² + V_Burkert²(ρ₀, r₀)",
    rustSnippet: `let minimum = MnMigrad::new()
    .add_limited("mass_to_light", 0.5, 0.1, 0.0, 2.0)
    .add_lower_limited("halo_density_1e7", 1.0, 0.1, 0.01)
    .add_lower_limited("halo_scale_kpc", 4.0, 0.3, 0.1)
    .with_strategy(2)
    .tolerance(1e-8)
    .minimize(&fcn);
let hesse = MnHesse::new().calculate(&fcn, &minimum);
let contour = MnContours::new(&fcn, &hesse).points(0, 2, 8);`,
    sourceLabel: "SPARC mass models, Lelli et al. 2016 (CC BY 4.0)",
    sourceUrl: "https://zenodo.org/records/16284118",
    paramLabels: {
      mass_to_light: "Disk M/L (Y★)",
      halo_density_1e7: "Halo ρ₀ (10⁷ M☉/kpc³)",
      halo_scale_kpc: "Halo core r₀ (kpc)",
    },
  },
  {
    id: "supernova",
    shortTitle: "Pantheon+ SNe",
    title: "Pantheon+ Hubble diagram",
    instrument: "Pantheon+ · 80 bins",
    lesson: "Non-linear MnContours vs HESSE ellipse & 1D profile",
    detail:
      "Flat wCDM luminosity-distance fit to 80 redshift bins of Pantheon+ supernovae using diagonal errors only (v1), which understates correlated uncertainty. The model uses zHD for both redshift terms where Pantheon+ uses zHD and zHEL. Compare the profiled 1σ MnContours curve against the Gaussian HESSE approximation.",
    experimentHint:
      "Inspect the 1D Δχ² profile for w and omega_m: the non-quadratic tails separate MINOS from HESSE.",
    xLabel: "Redshift z",
    yLabel: "Corrected magnitude",
    logX: true,
    logY: false,
    formula: "μ(z) = 5·log₁₀((1+z)·(c/H₀) ∫ dz'/E(z'; Ω_m, w)) + 25 + M",
    rustSnippet: `let minimum = MnMigrad::new()
    .add_limited("omega_m", 0.3, 0.02, 0.05, 0.95)
    .add_limited("w", -1.0, 0.05, -2.0, -0.2)
    .add("absolute_magnitude", -19.3, 0.02)
    .with_strategy(2)
    .tolerance(1e-8)
    .minimize(&fcn);
let hesse = MnHesse::new().calculate(&fcn, &minimum);
let contour = MnContours::new(&fcn, &hesse).points(0, 1, 8);`,
    sourceLabel: "Pantheon+ (CC BY 4.0) · diagonal errors only (v1)",
    sourceUrl: "https://zenodo.org/records/16365279",
    paramLabels: {
      omega_m: "Matter density Ω_m",
      w: "Dark energy EOS w",
      absolute_magnitude: "Magnitude M",
    },
  },
  {
    id: "radial_velocity",
    shortTitle: "51 Peg b RV",
    title: "Radial velocity of 51 Peg b",
    instrument: "APF · HIRES · 27 pts",
    lesson: "Local minima, circular vs eccentric orbits & strategies",
    detail:
      "Keplerian orbit fitted to 27 APF and HIRES velocities with eccentricity and argument of periastron fixed at zero. Move period_days away from 4.23 d, switch strategy 0/1/2, or free eccentricity to probe what the data constrain.",
    experimentHint:
      "Toggle Phase-folded / Time series on the plot, or free eccentricity & omega_rad and refit.",
    xLabel: "BJD − 2450000 (days)",
    yLabel: "Radial velocity (m/s)",
    logX: false,
    logY: false,
    formula: "v_r(t) = γ + Δ_HIRES + K·(cos(ν + ω) + e·cos ω)",
    rustSnippet: `let minimum = MnMigrad::new()
    .add_limited("period_days", 4.23, 0.01, 3.5, 5.0)
    .add_lower_limited("amplitude_m_s", 55.0, 2.0, 0.0)
    .add_const("eccentricity", 0.0)
    .add_const("omega_rad", 0.0)
    .add("mean_anomaly_rad", 0.0, 0.1)
    .add("zero_point_m_s", 0.0, 2.0)
    .add("hires_offset_m_s", 0.0, 2.0)
    .with_strategy(2)
    .tolerance(1e-8)
    .minimize(&fcn);`,
    sourceLabel: "Morgan et al. 2026, Table 1 (CC BY 4.0)",
    sourceUrl: "https://doi.org/10.3847/1538-3881/ae6cfa",
    paramLabels: {
      period_days: "Period P (days)",
      amplitude_m_s: "Semi-amplitude K (m/s)",
      eccentricity: "Eccentricity e",
      omega_rad: "Periastron ω (rad)",
      mean_anomaly_rad: "Mean anomaly M₀ (rad)",
      zero_point_m_s: "APF zero-point γ (m/s)",
      hires_offset_m_s: "HIRES offset Δ (m/s)",
    },
  },
];

export function caseMeta(id: string): CaseMeta {
  const meta = CASES.find((entry) => entry.id === id);
  return meta ?? (CASES[0] as CaseMeta);
}
