// SPDX-License-Identifier: LGPL-2.1-or-later
//! Model functions shared by the native examples and the future browser engine.

use libm::{acos, atan, cos, exp, log, pow, sin, sqrt};

/// One TESS cadence inside a phase bin, with the 120 s exposure samples.
pub struct TransitCadence {
    pub radius_over_a: [f64; EXPOSURE_SAMPLES],
    pub projection: [f64; EXPOSURE_SAMPLES],
    pub star: f64,
    pub planet: f64,
}

pub struct Datum {
    pub x: f64,
    pub y: f64,
    pub sigma: f64,
    pub extra: [f64; 2],
    pub transit_cadences: Vec<TransitCadence>,
}

#[allow(dead_code)] // Each native binary selects one case; the browser uses all five.
#[derive(Clone, Copy)]
pub enum Case {
    Blazar,
    Transit,
    Rotation,
    Supernova,
    RadialVelocity,
}

impl Case {
    pub fn name(self) -> &'static str {
        match self {
            Self::Blazar => "blazar",
            Self::Transit => "transit",
            Self::Rotation => "rotation",
            Self::Supernova => "supernova",
            Self::RadialVelocity => "radial_velocity",
        }
    }

    /// Read the vendored table for this case.
    ///
    /// # Errors
    ///
    /// Returns an error when a row is empty, short, or not numeric.
    pub fn data(self) -> Result<Vec<Datum>, String> {
        let csv = match self {
            Self::Blazar => include_str!("../data/astro/blazar/data.csv"),
            Self::Transit => include_str!("../data/astro/transit/data.csv"),
            Self::Rotation => include_str!("../data/astro/rotation/data.csv"),
            Self::Supernova => include_str!("../data/astro/supernova/data.csv"),
            Self::RadialVelocity => include_str!("../data/astro/radial_velocity/data.csv"),
        };
        let mut rows = Vec::new();
        let transit_samples = if matches!(self, Self::Transit) {
            Some(include_str!("../data/astro/transit/samples.csv"))
        } else {
            None
        };
        let mut sample_lines = transit_samples.map(str::lines);
        for (offset, line) in csv.lines().skip(1).enumerate() {
            if line.is_empty() {
                continue;
            }
            let row = offset + 2;
            let mut values = Vec::new();
            for field in line.split(',') {
                let value = field
                    .parse::<f64>()
                    .map_err(|_| format!("{} row {row} has a non-numeric field", self.name()))?;
                values.push(value);
            }
            if values.len() < 3 {
                return Err(format!("{} row {row} needs x, y and sigma", self.name()));
            }
            rows.push(Datum {
                x: values[0],
                y: values[1],
                sigma: values[2],
                extra: [
                    values.get(3).copied().unwrap_or(0.0),
                    values.get(4).copied().unwrap_or(0.0),
                ],
                transit_cadences: if let Some(lines) = sample_lines.as_mut() {
                    lines
                        .next()
                        .ok_or_else(|| format!("transit row {row} has no sample phases"))?
                        .split(',')
                        .map(|field| {
                            let phase = field.parse::<f64>().map_err(|_| {
                                format!("transit row {row} has a non-numeric sample phase")
                            })?;
                            Ok(transit_cadence(phase))
                        })
                        .collect::<Result<Vec<_>, String>>()?
                } else {
                    Vec::new()
                },
            });
        }
        if rows.is_empty() {
            return Err(format!("{} table has no rows", self.name()));
        }
        Ok(rows)
    }

    pub fn predict(self, p: &[f64], datum: &Datum) -> f64 {
        match self {
            Self::Blazar => blazar(p, datum.x),
            Self::Transit => {
                if datum.transit_cadences.is_empty() {
                    transit(p, datum.x)
                } else {
                    transit_bin(p, &datum.transit_cadences)
                }
            }
            Self::Rotation => rotation(p, datum),
            Self::Supernova => supernova(p, datum.x),
            Self::RadialVelocity => radial_velocity(p, datum),
        }
    }
}

/// Gamma-ray differential flux in 1e-6 ph cm^-2 s^-1 GeV^-1, as a function
/// of energy in `GeV`. The parameters are the normalization before the
/// exponential cutoff (not the flux at 1 `GeV`, which also carries the
/// cutoff factor), the `index`, the log-parabola curvature and the inverse
/// cutoff energy.
pub fn blazar(p: &[f64], energy_gev: f64) -> f64 {
    let log_energy = log(energy_gev);
    p[0] * exp(-p[1] * log_energy - p[2] * log_energy * log_energy - p[3] * energy_gev)
}

const TRANSIT_U1: f64 = 0.2192;
const TRANSIT_U2: f64 = 0.3127;
const TRANSIT_E: f64 = 0.0091;
const TRANSIT_W: f64 = 269.0 * std::f64::consts::PI / 180.0;
const TRANSIT_PERIOD_DAYS: f64 = 0.941_452_6;
const EXPOSURE_SAMPLES: usize = 3;
const OCCULT_TABLE: u32 = 512;
const PHASE_NORM: f64 = 1.0 + 1e-6 * (341.0 - 174.4);
const DISC_NORM: f64 = 1.0 - TRANSIT_U1 / 3.0 - TRANSIT_U2 / 6.0;

/// 32-node Gauss-Legendre abscissae on [-1, 1].
const GL_NODES: [f64; 32] = [
    -0.997_263_861_849_481_6,
    -0.985_611_511_545_268_4,
    -0.964_762_255_587_506_4,
    -0.934_906_075_937_739_7,
    -0.896_321_155_766_052_1,
    -0.849_367_613_732_57,
    -0.794_483_795_967_942_4,
    -0.732_182_118_740_289_7,
    -0.663_044_266_930_215_2,
    -0.587_715_757_240_762_3,
    -0.506_899_908_932_229_4,
    -0.421_351_276_130_635_33,
    -0.331_868_602_282_127_67,
    -0.239_287_362_252_137_06,
    -0.144_471_961_582_796_5,
    -0.048_307_665_687_738_324,
    0.048_307_665_687_738_324,
    0.144_471_961_582_796_5,
    0.239_287_362_252_137_06,
    0.331_868_602_282_127_67,
    0.421_351_276_130_635_33,
    0.506_899_908_932_229_4,
    0.587_715_757_240_762_3,
    0.663_044_266_930_215_2,
    0.732_182_118_740_289_7,
    0.794_483_795_967_942_4,
    0.849_367_613_732_57,
    0.896_321_155_766_052_1,
    0.934_906_075_937_739_7,
    0.964_762_255_587_506_4,
    0.985_611_511_545_268_4,
    0.997_263_861_849_481_6,
];

/// 32-node Gauss-Legendre weights on [-1, 1].
const GL_WEIGHTS: [f64; 32] = [
    0.007_018_610_009_470_506,
    0.016_274_394_730_905_743,
    0.025_392_065_309_262_024,
    0.034_273_862_913_021_765,
    0.042_835_898_022_226_836,
    0.050_998_059_262_376_09,
    0.058_684_093_478_535_565,
    0.065_822_222_776_361_68,
    0.072_345_794_108_848_34,
    0.078_193_895_787_070_23,
    0.083_311_924_226_946_71,
    0.087_652_093_004_403_78,
    0.091_173_878_695_763_78,
    0.093_844_399_080_804_51,
    0.095_638_720_079_274_71,
    0.096_540_088_514_727_66,
    0.096_540_088_514_727_66,
    0.095_638_720_079_274_71,
    0.093_844_399_080_804_51,
    0.091_173_878_695_763_78,
    0.087_652_093_004_403_78,
    0.083_311_924_226_946_71,
    0.078_193_895_787_070_23,
    0.072_345_794_108_848_34,
    0.065_822_222_776_361_68,
    0.058_684_093_478_535_565,
    0.050_998_059_262_376_09,
    0.042_835_898_022_226_836,
    0.034_273_862_913_021_765,
    0.025_392_065_309_262_024,
    0.016_274_394_730_905_743,
    0.007_018_610_009_470_506,
];

/// Return the quadratic limb intensity at stellar radius `r`.
fn limb_intensity(radius: f64) -> f64 {
    let mu = sqrt((1.0 - radius * radius).max(0.0));
    1.0 - TRANSIT_U1 * (1.0 - mu) - TRANSIT_U2 * (1.0 - mu) * (1.0 - mu)
}

/// Integrate quadratic intensity over one stellar annulus.
fn integrate_annulus(lo: f64, hi: f64, covered: bool, separation: f64, radius_ratio: f64) -> f64 {
    if hi <= lo {
        return 0.0;
    }
    let half = (hi - lo) / 2.0;
    let middle = f64::midpoint(hi, lo);
    let mut sum = 0.0;
    for (node, weight) in GL_NODES.iter().zip(GL_WEIGHTS) {
        let radius = middle + half * node;
        let fraction = if covered {
            1.0
        } else {
            acos(
                ((radius * radius + separation * separation - radius_ratio * radius_ratio)
                    / (2.0 * radius * separation))
                    .clamp(-1.0, 1.0),
            ) / std::f64::consts::PI
        };
        sum += weight * 2.0 * radius * limb_intensity(radius) * fraction;
    }
    sum * half
}

/// Integrate quadratic intensity across the occulted stellar annuli.
fn blocked_light(separation: f64, radius_ratio: f64) -> f64 {
    if separation >= 1.0 + radius_ratio {
        return 0.0;
    }
    if separation <= 0.0 {
        return integrate_annulus(0.0, radius_ratio.min(1.0), true, separation, radius_ratio)
            / DISC_NORM;
    }
    let full = (radius_ratio - separation).clamp(0.0, 1.0);
    let partial_lo = (separation - radius_ratio).max(full);
    let partial_hi = (separation + radius_ratio).min(1.0);
    (integrate_annulus(0.0, full, true, separation, radius_ratio)
        + integrate_annulus(partial_lo, partial_hi, false, separation, radius_ratio))
        / DISC_NORM
}

/// Return the eccentric radius over a and the sky-plane sine factor.
fn orbit_factors(phase: f64) -> (f64, f64) {
    let f0 = std::f64::consts::FRAC_PI_2 - TRANSIT_W;
    let e0 =
        2.0 * atan(sqrt((1.0 - TRANSIT_E) / (1.0 + TRANSIT_E)) * (sin(f0 / 2.0) / cos(f0 / 2.0)));
    let mean = e0 - TRANSIT_E * sin(e0) + 2.0 * std::f64::consts::PI * phase;
    let mut anomaly = mean;
    for _ in 0..5 {
        anomaly -= (anomaly - TRANSIT_E * sin(anomaly) - mean) / (1.0 - TRANSIT_E * cos(anomaly));
    }
    let true_anomaly = 2.0
        * atan(
            sqrt((1.0 + TRANSIT_E) / (1.0 - TRANSIT_E)) * (sin(anomaly / 2.0) / cos(anomaly / 2.0)),
        );
    (
        1.0 - TRANSIT_E * cos(anomaly),
        sin(true_anomaly + TRANSIT_W),
    )
}

/// Precompute the 120 s exposure samples of one TESS cadence.
///
/// The offsets run from `-T/2` to `T/2`, as batman does for Shporer 2019.
fn transit_cadence(phase: f64) -> TransitCadence {
    let exposure = 120.0 / 86400.0 / TRANSIT_PERIOD_DAYS;
    let mut radius_over_a = [0.0; EXPOSURE_SAMPLES];
    let mut projection = [0.0; EXPOSURE_SAMPLES];
    let last = u32::try_from(EXPOSURE_SAMPLES - 1).expect("the exposure sample count fits in u32");
    for step in 0..EXPOSURE_SAMPLES {
        let step_u32 = u32::try_from(step).expect("the exposure sample index fits in u32");
        let sample_phase =
            phase - 0.5 * exposure + exposure * f64::from(step_u32) / f64::from(last);
        let (radius, sine) = orbit_factors(sample_phase);
        radius_over_a[step] = radius;
        projection[step] = sine;
    }
    let (star, planet) = phase_curve_terms(phase);
    TransitCadence {
        radius_over_a,
        projection,
        star,
        planet,
    }
}

/// Return the cosine of the orbital inclination.
fn cosine_inclination(a_over_r: f64, impact: f64) -> f64 {
    impact / a_over_r * (1.0 + TRANSIT_E * sin(TRANSIT_W)) / (1.0 - TRANSIT_E * TRANSIT_E)
}

/// Return the projected separation from stored orbit factors.
fn separation(a_over_r: f64, cos_inc: f64, radius_over_a: f64, projection: f64) -> f64 {
    let radius = a_over_r * radius_over_a;
    radius * sqrt((1.0 - (1.0 - cos_inc * cos_inc) * projection * projection).max(0.0))
}

struct OccultCache {
    tables: std::collections::HashMap<u64, Vec<f64>>,
    oldest: std::collections::VecDeque<u64>,
}

// A 2476-evaluation fit trace found 34/120/545 distinct radius-ratio keys in
// MIGRAD/MINOS/contour. FIFO replay misses 653 times at 384 entries versus 650
// with no bound; 16 entries miss 1000 times. The bound holds at most
// 384 * 512 * 8 = 1,572,864 bytes of table values, plus map/deque metadata.
const OCCULT_CACHE_CAPACITY: usize = 384;

thread_local! {
    static OCCULT_CACHE: std::cell::RefCell<OccultCache> = std::cell::RefCell::new(OccultCache {
        tables: std::collections::HashMap::new(),
        oldest: std::collections::VecDeque::new(),
    });
}

/// Fill or reuse the occultation table for this radius ratio.
fn ensure_occultation_table(radius_ratio: f64) {
    let key = radius_ratio.to_bits();
    let table_len =
        usize::try_from(OCCULT_TABLE).expect("the occultation table length fits in usize");
    OCCULT_CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.tables.contains_key(&key) {
            return;
        }
        let z_max = 1.0 + radius_ratio;
        let last = f64::from(OCCULT_TABLE - 1);
        let mut table = vec![0.0; table_len];
        for (index, slot) in table.iter_mut().enumerate() {
            let step = u32::try_from(index).expect("the occultation table index fits in u32");
            let z = z_max * f64::from(step) / last;
            *slot = blocked_light(z, radius_ratio);
        }
        if cache.tables.len() == OCCULT_CACHE_CAPACITY {
            let oldest = cache
                .oldest
                .pop_front()
                .expect("a full cache has an oldest key");
            cache.tables.remove(&oldest);
        }
        cache.oldest.push_back(key);
        cache.tables.insert(key, table);
    });
}

/// Return the table slot at or below `scaled`.
fn occult_slot(scaled: f64) -> u32 {
    let last = OCCULT_TABLE - 1;
    if !scaled.is_finite() || scaled <= 0.0 {
        return 0;
    }
    if scaled >= f64::from(last) {
        return last;
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the occultation table index is in 0..512"
    )]
    {
        scaled.floor() as u32
    }
}

/// Interpolate occulted light from one separation table.
fn lookup_blocked(table: &[f64], radius_ratio: f64, separation: f64) -> f64 {
    if separation >= 1.0 + radius_ratio {
        return 0.0;
    }
    let z_max = 1.0 + radius_ratio;
    let last = OCCULT_TABLE - 1;
    let scaled = (separation / z_max) * f64::from(last);
    let index = occult_slot(scaled);
    if index >= last {
        return table[usize::try_from(last).expect("the last table slot fits in usize")];
    }
    let frac = scaled - f64::from(index);
    let i1 = usize::try_from(index).expect("the table slot fits in usize");
    let i0 = i1.saturating_sub(1);
    let i2 = usize::try_from((index + 1).min(last)).expect("the table slot fits in usize");
    let i3 = usize::try_from((index + 2).min(last)).expect("the table slot fits in usize");
    let p0 = table[i0];
    let p1 = table[i1];
    let p2 = table[i2];
    let p3 = table[i3];
    let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    let c = -0.5 * p0 + 0.5 * p2;
    ((a * frac + b) * frac + c) * frac + p1
}

/// Return the star and planet terms of the Shporer 2019 phase curve.
fn phase_curve_terms(phase: f64) -> (f64, f64) {
    let angle = 2.0 * std::f64::consts::PI * phase;
    let star = 1.0
        + 1e-6
            * (21.0 * sin(angle)
                - 4.0 * sin(2.0 * angle)
                - 14.0 * sin(3.0 * angle)
                - 190.5 * cos(2.0 * angle)
                - 3.9 * cos(3.0 * angle));
    let planet = 1e-6 * (341.0 - 174.4 - 174.4 * cos(angle));
    (star, planet)
}

/// Average the exposure-smeared transit over the cadences in one bin.
fn transit_bin(p: &[f64], cadences: &[TransitCadence]) -> f64 {
    ensure_occultation_table(p[0]);
    let cos_inc = cosine_inclination(p[2], p[1]);
    OCCULT_CACHE.with(|cache| {
        let cache = cache.borrow();
        let table = cache
            .tables
            .get(&p[0].to_bits())
            .expect("occultation table was just ensured")
            .as_slice();
        let mut sum = 0.0;
        for cadence in cadences {
            let mut occulted = 0.0;
            let mut covered = false;
            let mut z_sample = [0.0; EXPOSURE_SAMPLES];
            for step in 0..EXPOSURE_SAMPLES {
                let z = separation(
                    p[2],
                    cos_inc,
                    cadence.radius_over_a[step],
                    cadence.projection[step],
                );
                z_sample[step] = z;
                if z < 1.0 + p[0] {
                    covered = true;
                }
            }
            if covered {
                for z in z_sample {
                    occulted += lookup_blocked(table, p[0], z);
                }
                occulted /= f64::from(
                    u32::try_from(EXPOSURE_SAMPLES).expect("the exposure sample count fits in u32"),
                );
            }
            sum += ((1.0 - occulted) * cadence.star + cadence.planet) / PHASE_NORM - 1.0;
        }
        let n = u32::try_from(cadences.len()).expect("a phase bin holds fewer than 2^32 cadences");
        sum / f64::from(n) + p[3]
    })
}

/// Phase-folded quadratic limb-darkened transit: radius ratio, impact
/// parameter, scaled semimajor axis, and additive baseline.
pub fn transit(p: &[f64], phase: f64) -> f64 {
    transit_bin(p, &[transit_cadence(phase)])
}

/// DDO154 baryonic disk plus Burkert halo. Halo density is in 1e7 solar masses per cubic kpc
/// and scale radius is in kpc (Burkert 1995).
pub fn rotation(p: &[f64], datum: &Datum) -> f64 {
    const G: f64 = 4.30091e-6; // kpc (km/s)^2 M_sun^-1
    let radius = datum.x;
    let x = radius / p[2];
    let halo_squared = std::f64::consts::PI * G * p[1] * 1e7 * pow(p[2], 3.0) / radius
        * (log((1.0 + x) * (1.0 + x) * (1.0 + x * x)) - 2.0 * atan(x));
    sqrt(
        (datum.extra[0] * datum.extra[0] + p[0] * datum.extra[1] * datum.extra[1] + halo_squared)
            .max(0.0),
    )
}

/// Flat wCDM apparent magnitude with H0 fixed at 70 km/s/Mpc.
pub fn supernova(p: &[f64], z: f64) -> f64 {
    const C_OVER_H0: f64 = 299_792.458 / 70.0;
    let inv_e = |zz: f64| {
        let zp1 = 1.0 + zz;
        1.0 / sqrt(p[0] * pow(zp1, 3.0) + (1.0 - p[0]) * pow(zp1, 3.0 * (1.0 + p[1])))
    };
    let step = z / 64.0;
    let mut sum = inv_e(0.0) + inv_e(z);
    for i in 1u16..64 {
        sum += if i % 2 == 0 { 2.0 } else { 4.0 } * inv_e(f64::from(i) * step);
    }
    let distance_mpc = C_OVER_H0 * (1.0 + z) * step * sum / 3.0;
    5.0 * log(distance_mpc) / log(10.0) + 25.0 + p[2]
}

/// Keplerian velocity: period (days), semi-amplitude (m/s), eccentricity,
/// argument of periastron (rad), mean anomaly at BJD 2450000, zero point
/// for the reference instrument, and a zero-point offset for HIRES
/// measurements (`datum.extra[0]` is 1 for HIRES, 0 otherwise).
pub fn radial_velocity(p: &[f64], datum: &Datum) -> f64 {
    let mean = 2.0 * std::f64::consts::PI * datum.x / p[0] + p[4];
    let mut eccentric_anomaly = mean;
    for _ in 0..12 {
        eccentric_anomaly -= (eccentric_anomaly - p[2] * sin(eccentric_anomaly) - mean)
            / (1.0 - p[2] * cos(eccentric_anomaly));
    }
    let denominator = 1.0 - p[2] * cos(eccentric_anomaly);
    let cos_true = (cos(eccentric_anomaly) - p[2]) / denominator;
    let sin_true = sqrt(1.0 - p[2] * p[2]) * sin(eccentric_anomaly) / denominator;
    p[5] + p[6] * datum.extra[0]
        + p[1] * (cos_true * cos(p[3]) - sin_true * sin(p[3]) + p[2] * cos(p[3]))
}
