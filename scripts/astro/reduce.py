# SPDX-License-Identifier: LGPL-2.1-or-later
"""Rebuild the five compact astronomy tables from pinned public sources.

The blazar table needs numpy. The radial-velocity table needs pdftotext.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import re
import subprocess
import tempfile
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "examples/data/astro"
WASP18_PERIOD_DAYS = 0.941452
SOURCES = {
    "3C454.3_data_seds.npy": (
        "https://zenodo.org/api/records/7573123/files/3C454.3_data_seds.npy/content",
        "f5bc15de5a50037329858e8a1352b8c78cc83919d21b999a21fb9693a97bed4c",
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
    "morgan2026.pdf": (
        "https://iopscience.iop.org/article/10.3847/1538-3881/ae6cfa/pdf",
        "4cd6410a9e9571d21c4d65e70646af7243b61f707cf53958b6c560f6b893ce2c",
    ),
}


def get(name: str, directory: Path | None) -> bytes:
    url, expected = SOURCES[name]
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    data = (
        (directory / name).read_bytes()
        if directory
        else urllib.request.urlopen(request, timeout=60).read()
    )
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{name}: sha256 {actual}, expected {expected}")
    return data


def write(
    name: str, header: tuple[str, ...], rows: Sequence[tuple[float, ...]]
) -> None:
    path = ROOT / name / "data.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    print(f"{path.relative_to(ROOT)}: {len(rows)} rows")


def blazar(data: bytes) -> None:
    import numpy as np

    # Entry [0, 0] is the combined-flare Fermi-LAT SED of 3C 454.3.
    # The file holds 240 fine bins from 100 MeV to 500 GeV. The 0.1 dex
    # grid below stops at about 251 GeV, so fine bins above that edge are
    # dropped. Fine bins with a non-finite flux or error, or with an error
    # of zero or below, are also dropped.
    sed = np.load(io.BytesIO(data), allow_pickle=True)[0, 0]
    energy = sed["e_ctr"] / 1000.0
    # Per GeV, then in units of 1e-6 ph cm^-2 s^-1 GeV^-1.
    flux = sed["dnde"] * 1000.0 * 1e6
    sigma = sed["dnde_err"] * 1000.0 * 1e6
    ts = sed["ts"]
    rows = []
    edges = [10 ** (-1 + 0.1 * i) for i in range(35)]
    for lo, hi in itertools.pairwise(edges):
        keep = (
            (energy >= lo)
            & (energy < hi)
            & np.isfinite(flux)
            & np.isfinite(sigma)
            & (sigma > 0)
        )
        if keep.any() and float(ts[keep].max()) > 25:
            weight = 1.0 / sigma[keep] ** 2
            rows.append(
                (
                    math.sqrt(lo * hi),
                    float(np.sum(weight * flux[keep]) / np.sum(weight)),
                    float(1.0 / math.sqrt(np.sum(weight))),
                )
            )
    write("blazar", ("energy_gev", "flux_1e-6_per_gev", "sigma_1e-6_per_gev"), rows)


def transit(data: bytes) -> None:
    points = json.loads(data)["data"]
    bins = [[] for _ in range(160)]
    for point in points:
        flux = point["LC_DETREND"]
        if flux is None or not math.isfinite(flux):
            continue
        phase_cycles = point["PHASE"] / WASP18_PERIOD_DAYS
        phase = ((phase_cycles + 0.5) % 1.0) - 0.5
        if abs(phase) > 0.09:
            continue
        index = min(159, int((phase + 0.09) / 0.18 * 160))
        bins[index].append((phase, flux))
    rows = []
    sample_rows = []
    for bin_points in bins:
        if len(bin_points) < 5:
            continue
        phase = sum(p for p, _ in bin_points) / len(bin_points)
        flux = sum(f for _, f in bin_points) / len(bin_points)
        scatter = sum((f - flux) ** 2 for _, f in bin_points) / (len(bin_points) - 1)
        rows.append((phase, flux, max(2e-5, math.sqrt(scatter / len(bin_points)))))
        sample_rows.append(tuple(p for p, _ in bin_points))
    write("transit", ("phase", "delta_flux", "sigma"), rows)
    with (ROOT / "transit/samples.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerows(sample_rows)


def rotation(data: bytes) -> None:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        raw = archive.read("DDO154_rotmod.dat").decode()
    rows = [
        tuple(map(float, line.split()[:5]))
        for line in raw.splitlines()
        if not line.startswith("#")
    ]
    write(
        "rotation",
        ("radius_kpc", "vobs_km_s", "sigma_km_s", "vgas_km_s", "vdisk_km_s"),
        rows,
    )


def supernova(data: bytes) -> None:
    lines = data.decode().splitlines()
    records = [dict(zip(lines[0].split(), line.split())) for line in lines[1:]]
    bins = [[] for _ in range(80)]
    for record in records:
        z = float(record["zHD"])
        if not 0.01 <= z <= 1.5 or record["IS_CALIBRATOR"] != "0":
            continue
        index = min(79, int(math.log(z / 0.01) / math.log(150) * 80))
        bins[index].append(
            (z, float(record["m_b_corr"]), float(record["m_b_corr_err_DIAG"]))
        )
    rows = []
    for group in bins:
        if not group:
            continue
        weight = sum(1 / sigma**2 for _, _, sigma in group)
        z = sum(z / sigma**2 for z, _, sigma in group) / weight
        magnitude = sum(m / sigma**2 for _, m, sigma in group) / weight
        rows.append((z, magnitude, 1 / math.sqrt(weight), len(group)))
    write("supernova", ("z_hd", "corrected_magnitude", "sigma_diag", "count"), rows)


def radial_velocity(data: bytes) -> None:
    # Morgan et al. (2026) Table 1: new APF and HIRES relative velocities.
    # The hires flag is 1 for HIRES rows and 0 for APF rows. The fit has
    # one zero-point offset for HIRES, as the paper fits one per instrument.
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "morgan2026.pdf"
        pdf.write_bytes(data)
        text = subprocess.run(
            ["pdftotext", "-layout", str(pdf), "-"],
            check=True,
            capture_output=True,
            encoding="utf-8",
        ).stdout
    pattern = re.compile(
        r"\s*(24[56]\d{4}\.\d+)\s+([−-]?\d+\.\d+)\s+(\d+\.\d+)\s+(APF|HIRES)\b"
    )
    rows = []
    for line in text.splitlines():
        match = pattern.match(line)
        if match:
            rows.append(
                (
                    float(match.group(1)) - 2450000.0,
                    float(match.group(2).replace("−", "-")),
                    float(match.group(3)),
                    1.0 if match.group(4) == "HIRES" else 0.0,
                )
            )
    if len(rows) != 27:
        raise ValueError(f"expected 27 Table 1 rows, found {len(rows)}")
    write(
        "radial_velocity",
        ("bjd_minus_2450000", "velocity_m_s", "sigma_m_s", "hires_flag"),
        rows,
    )


def check_pins() -> None:
    """Raise an error if a rebuilt table differs from its entry in SHA256SUMS."""
    for line in (ROOT.parent / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if name.startswith("astro/"):
            actual = hashlib.sha256((ROOT.parent / name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(
                    f"{name}: sha256 {actual}, expected {expected}. Check the change, then update SHA256SUMS"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, help="Use already downloaded source files"
    )
    directory = parser.parse_args().input_dir
    blazar(get("3C454.3_data_seds.npy", directory))
    transit(get("tess.json", directory))
    rotation(get("Rotmod_LTG.zip", directory))
    supernova(get("Pantheon_SH0ES.dat", directory))
    radial_velocity(get("morgan2026.pdf", directory))
    check_pins()


if __name__ == "__main__":
    main()
