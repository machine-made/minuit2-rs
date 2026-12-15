# SPDX-License-Identifier: LGPL-2.1-or-later
"""Rebuild the five compact astronomy tables from pinned public sources."""

import argparse
import csv
import hashlib
import io
import json
import math
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "examples/data/astro"
SOURCES = {
    "crab_hess_spec.txt": (
        "https://raw.githubusercontent.com/gammapy/gammapy-data/main/tests/unbundled/tev_spectra/crab_hess_spec.txt",
        "ae9ad343b7ec2e7cb5cb42f17e8127db3434de320ee8e83a9f2478f1bf364c58",
    ),
    "tess.json": (
        "https://exo.mast.stsci.edu/api/v0.1/dvdata/tess/100100827/table/?tce=TCE_1&sector=s0001-s0003",
        "3944488f1f64c33a5f31fae45bdc19e8961036b090b6ff54a2d0797dd87f5194",
    ),
    "Rotmod_LTG.zip": (
        "https://zenodo.org/api/records/16284118/files/Rotmod_LTG.zip/content",
        "0a80cc90714828cc28b7dd57923576714d209f2490328c087c4a4ad607faf588",
    ),
    "Pantheon_SH0ES.dat": (
        "https://zenodo.org/api/records/16365279/files/Pantheon_SH0ES.dat/content",
        "1cb0fc379ef066afdc2ffd1857681cc478024570d8a3eba284fb645775198cf8",
    ),
    "UID_0113357_RVC_001.tbl": (
        "https://exoplanetarchive.ipac.caltech.edu/data/ExoData/0113/0113357/data/UID_0113357_RVC_001.tbl",
        "853dcb6fbf9526ddb64980c26de618fa6089f481ad4102f8a8da26bc90b1753d",
    ),
}


def get(name, directory):
    url, expected = SOURCES[name]
    data = (directory / name).read_bytes() if directory else urllib.request.urlopen(url, timeout=60).read()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{name}: sha256 {actual}, expected {expected}")
    return data


def write(name, header, rows):
    path = ROOT / name / "data.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"{path.relative_to(ROOT)}: {len(rows)} rows")


def crab(data):
    rows = []
    for line in data.decode().splitlines():
        energy, flux, upper, lower = map(float, line.split())
        # Work in 1e-12 ph cm^-2 s^-1 TeV^-1 to keep fit parameters near unity.
        rows.append((energy, flux * 1e12, (upper + lower) * 0.5 * 1e12))
    write("crab", ("energy_tev", "flux_1e-12", "sigma_1e-12"), rows)


def transit(data):
    points = json.loads(data)["data"]
    bins = [[] for _ in range(160)]
    for point in points:
        flux = point["LC_DETREND"]
        if flux is None or not math.isfinite(flux):
            continue
        phase = ((point["PHASE"] + 0.5) % 1.0) - 0.5
        if abs(phase) > 0.09:
            continue
        index = min(159, int((phase + 0.09) / 0.18 * 160))
        bins[index].append((phase, flux))
    rows = []
    for bin_points in bins:
        if len(bin_points) < 5:
            continue
        phase = sum(p for p, _ in bin_points) / len(bin_points)
        flux = sum(f for _, f in bin_points) / len(bin_points)
        scatter = sum((f - flux) ** 2 for _, f in bin_points) / (len(bin_points) - 1)
        rows.append((phase, flux, max(2e-5, math.sqrt(scatter / len(bin_points)))))
    write("transit", ("phase", "delta_flux", "sigma"), rows)


def rotation(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        raw = archive.read("DDO154_rotmod.dat").decode()
    rows = [tuple(map(float, line.split()[:5])) for line in raw.splitlines() if not line.startswith("#")]
    write("rotation", ("radius_kpc", "vobs_km_s", "sigma_km_s", "vgas_km_s", "vdisk_km_s"), rows)


def supernova(data):
    lines = data.decode().splitlines()
    records = [dict(zip(lines[0].split(), line.split())) for line in lines[1:]]
    bins = [[] for _ in range(80)]
    for record in records:
        z = float(record["zHD"])
        if not 0.01 <= z <= 1.5 or record["IS_CALIBRATOR"] != "0":
            continue
        index = min(79, int(math.log(z / 0.01) / math.log(150) * 80))
        bins[index].append((z, float(record["m_b_corr"]), float(record["m_b_corr_err_DIAG"])))
    rows = []
    for group in bins:
        if not group:
            continue
        weight = sum(1 / sigma ** 2 for _, _, sigma in group)
        z = sum(z / sigma ** 2 for z, _, sigma in group) / weight
        magnitude = sum(m / sigma ** 2 for _, m, sigma in group) / weight
        rows.append((z, magnitude, 1 / math.sqrt(weight), len(group)))
    write("supernova", ("z_hd", "corrected_magnitude", "sigma_diag", "count"), rows)


def radial_velocity(data):
    rows = []
    for line in data.decode().splitlines():
        if line.startswith(("\\", "|")) or not line.strip():
            continue
        jd, velocity, sigma = map(float, line.split()[:3])
        rows.append((jd - 2450000.0, velocity, sigma))
    write("radial_velocity", ("jd_minus_2450000", "velocity_m_s", "sigma_m_s"), rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Use already downloaded source files")
    directory = parser.parse_args().input_dir
    crab(get("crab_hess_spec.txt", directory))
    transit(get("tess.json", directory))
    rotation(get("Rotmod_LTG.zip", directory))
    supernova(get("Pantheon_SH0ES.dat", directory))
    radial_velocity(get("UID_0113357_RVC_001.tbl", directory))


if __name__ == "__main__":
    main()
