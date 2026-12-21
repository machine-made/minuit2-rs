#!/usr/bin/env python3
"""Stage-2 Minuit2 comparison. Run on an exclusive LocalQ allocation only."""
import json
import math
import os
import pathlib
import platform
import statistics
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
PROBLEMS = ("rosenbrock", "quadratic", "gaussian")
SIZES = (2, 5, 10, 20, 50)
REPEATS = 30


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def run(binary, problem, n, mode):
    return json.loads(command(str(binary), problem, str(n), mode))


def summary(values):
    ordered = sorted(values)
    lo = statistics.median(ordered[:len(ordered)//2])
    hi = statistics.median(ordered[(len(ordered)+1)//2:])
    return {"min": ordered[0], "median": statistics.median(ordered),
            "max": ordered[-1], "iqr": hi-lo}


def distance(a, b):
    return math.sqrt(sum((x-y)**2 for x, y in zip(a, b)))


def flatten(c):
    return [x for row in c for x in row]


def write_table(result):
    rows = result["rows"]
    parallel = result["parallel"]
    lines = ["| Problem | n | Mode | Side | nfcn | ngrad | wall ms min/median/max | IQR ms | Δparams | Δcov |",
             "|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        t = r["wall_ns"]
        lines.append(f"| {r['problem']} | {r['n']} | {r['mode']} | {r['side']} | {r['nfcn']['median']:g} | {r['ngrad']['median']:g} | {t['min']/1e6:.3f}/{t['median']/1e6:.3f}/{t['max']/1e6:.3f} | {t['iqr']/1e6:.3f} | {r['parameter_distance_from_cpp']:.3g} | {r['covariance_distance_from_cpp'] if r['covariance_distance_from_cpp'] is not None else 'n/a'} |")
    lines += ["", "| Parallel workers | Fits/s min | Median | Max |", "|---:|---:|---:|---:|"]
    for p in parallel:
        t = p["fits_per_second"]
        lines.append(f"| {p['workers']} | {t['min']:.2f} | {t['median']:.2f} | {t['max']:.2f} |")
    lines += ["", "| Problem | n | Side | Analytic nfcn saved | Analytic time saved (median ms) |",
              "|---|---:|---|---:|---:|"]
    by_key = {(r["problem"], r["n"], r["mode"], r["side"]): r for r in rows}
    for problem in PROBLEMS:
        for n in SIZES:
            for side in ("cpp", "rust"):
                numeric = by_key[problem, n, "numeric", side]
                analytic = by_key[problem, n, "analytic", side]
                saved_calls = numeric["nfcn"]["median"] - analytic["nfcn"]["median"]
                saved_ms = (numeric["wall_ns"]["median"] - analytic["wall_ns"]["median"]) / 1e6
                lines.append(f"| {problem} | {n} | {side} | {saved_calls:g} | {saved_ms:.3f} |")
    lines += ["", "Accuracy uses Euclidean distance for parameters and Frobenius distance for covariance."
              " Invalid fits and missing covariance are recorded in results.json; see README.md for the measured gaps."]
    (HERE / "table.md").write_text("\n".join(lines) + "\n")


def main():
    if sys.argv[1:] == ["--render-only"]:
        write_table(json.loads((HERE / "results.json").read_text()))
        return
    if os.environ.get("SLURM_JOB_PARTITION") != "LocalQ" or not os.environ.get("SLURM_JOB_ID"):
        sys.exit("Timing requires an exclusive Slurm LocalQ allocation")
    rust = ROOT / "target/release/examples/stage2"
    cpp = HERE / "root_runner"
    if not rust.exists() or not cpp.exists():
        sys.exit("Build the Rust and ROOT runners before timing")
    provenance = {
        "git_sha": command("git", "rev-parse", "HEAD"),
        "rustc": command("rustc", "--version"),
        "cpp_compiler": command("g++", "--version").splitlines()[0],
        "cpp_flags": "-O3 -DNDEBUG -std=c++17",
        "rust_profile": "release (lto=true, codegen-units=1)",
        "cpu": platform.processor() or pathlib.Path("/proc/cpuinfo").read_text().split("model name\t: ")[1].splitlines()[0],
        "root_reference": "ROOT Minuit2 v6-36-08 bundled reference libraries",
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "repeats": REPEATS,
    }
    rows = []
    for problem in PROBLEMS:
        for n in SIZES:
            for mode in ("numeric", "analytic"):
                samples = {}
                for side, binary in (("cpp", cpp), ("rust", rust)):
                    # Warm the process and shared libraries before recording samples.
                    run(binary, problem, n, mode)
                    samples[side] = [run(binary, problem, n, mode) for _ in range(REPEATS)]
                reference = samples["cpp"][0]
                for side in ("cpp", "rust"):
                    group = samples[side]
                    if any(x["valid"] != group[0]["valid"] for x in group):
                        raise RuntimeError(f"unstable validity: {problem}, {n}, {mode}, {side}")
                    params = group[0]["params"]
                    cov = group[0]["covariance"]
                    rows.append({
                        "problem": problem, "n": n, "mode": mode, "side": side,
                        "valid": group[0]["valid"], "nfcn": summary([x["nfcn"] for x in group]),
                        "ngrad": summary([x["ngrad"] for x in group]),
                        "value_calls": summary([x["value_calls"] for x in group]),
                        "wall_ns": summary([x["ns"] for x in group]),
                        "parameters": params, "covariance": cov,
                        "parameter_distance_from_cpp": distance(params, reference["params"]),
                        "covariance_distance_from_cpp": None if cov is None or reference["covariance"] is None else distance(flatten(cov), flatten(reference["covariance"])),
                    })
    parallel = []
    for workers in (1, 2, 4, 8):
        samples = [json.loads(command(str(rust), "parallel", str(workers), "32")) for _ in range(REPEATS)]
        parallel.append({"workers": workers, "fits": 32,
                         "fits_per_second": summary([32e9/x["ns"] for x in samples])})
    result = {"provenance": provenance, "rows": rows, "parallel": parallel}
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    write_table(result)


if __name__ == "__main__":
    main()
