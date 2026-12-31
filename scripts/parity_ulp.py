#!/usr/bin/env python3
"""Compare each output with the frozen ROOT value under the rule the manifest states for it."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "verification/workloads/root_minuit2_v6_36_08.json"
SIGN = 1 << 63
MASK = (1 << 64) - 1
type Number = int | float | bool


def ulp_distance(reference: float, candidate: float) -> int | None:
    """Complement negative binary64 bits and set the sign bit on nonnegative bits to order their integers.

    Their distance counts representable steps, keeping signed zeros adjacent; equal nonfinite classes return zero, and other nonfinite pairs return None.
    """
    if math.isnan(reference) and math.isnan(candidate):
        return 0
    if not math.isfinite(reference) or not math.isfinite(candidate):
        return 0 if reference == candidate else None

    def ordered(value: float) -> int:
        bits = int.from_bytes(struct.pack(">d", value), "big")
        return (~bits & MASK) if bits & SIGN else bits | SIGN

    return abs(ordered(reference) - ordered(candidate))


def read_object(path: Path) -> dict[str, object]:
    value = cast("object", json.loads(path.read_text()))
    return object_dict(value)


def object_dict(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    result = cast("dict[object, object]", value)
    if not all(isinstance(key, str) for key in result):
        raise ValueError("Expected string keys")
    return cast("dict[str, object]", result)


def flatten(value: object) -> tuple[dict[str, Number], dict[str, str]]:
    """Collect numeric leaves and node kinds, including nulls and empty containers."""
    numbers: dict[str, Number] = {}
    nodes: dict[str, str] = {}

    def visit(item: object, path: str) -> None:
        if isinstance(item, dict):
            nodes[path] = "object"
            for key, child in sorted(object_dict(cast("object", item)).items()):
                visit(child, f"{path}.{key}" if path else key)
        elif isinstance(item, list):
            children = cast("list[object]", item)
            nodes[path] = f"array[{len(children)}]"
            for index, child in enumerate(children):
                visit(child, f"{path}[{index}]")
        elif isinstance(item, (int, float)):
            numbers[path] = item
            nodes[path] = "boolean" if isinstance(item, bool) else "number"
        elif item is None:
            nodes[path] = "null"
        elif isinstance(item, str):
            nodes[path] = "string"
        else:
            raise ValueError(f"Unsupported JSON value at {path}")

    visit(value, "")
    return numbers, nodes


def without_start_point(value: object, parameter: int | None) -> tuple[object, int]:
    """Leave out the first scan point of ROOT, and return how many points are left out.

    ROOT puts the start point in front of the grid, and minuit2-rs returns the grid only.
    The point repeats `fval` and the value of the scanned `parameter`, which have rules of their own.
    A first point that is not the start stops the comparison, so no other point can be left out.
    """
    if not isinstance(value, dict):
        return value, 0
    result = object_dict(cast("object", value))
    points = cast("list[list[float]] | None", result.get("points"))
    if result.get("runner") != "root-minuit2" or points is None:
        return result, 0
    params = cast("list[float]", result.get("params"))
    if parameter is None:
        raise ValueError("The workload does not name its scan_parameter")
    if not points or points[0] != [params[parameter], result.get("fval")]:
        raise ValueError("The first scan point of ROOT is not the start point")
    return {**result, "points": points[1:]}, 1


def from_lowest_x(value: object) -> object:
    """Start the ring of contour points at its lowest x, without changing the order around the ring.

    ROOT starts at the lowest x and minuit2-rs at the highest, so equal rings have other indices.
    The rule does not look at the other side, so it cannot hide a difference.
    """
    if not isinstance(value, dict):
        return value
    result = object_dict(cast("object", value))
    contour = result.get("contour")
    if not isinstance(contour, dict):
        return result
    fields = object_dict(cast("object", contour))
    points = cast("list[list[float]]", fields.get("points"))
    if not points:
        return result
    start = min(range(len(points)), key=lambda index: points[index][0])
    return {**result, "contour": {**fields, "points": points[start:] + points[:start]}}


def tolerance_for(
    path: str, rules: dict[str, object]
) -> tuple[dict[str, object] | None, str]:
    """Look up the rule of one output; array entries share the rule of their array."""
    key = path.split("[", 1)[0]
    if key not in rules:
        return None, "no tolerance in the manifest; distance reported only"
    rule = object_dict(rules[key])
    kind, reason = rule.get("kind"), rule.get("reason")
    if (
        kind not in ("exact", "measured")
        or not isinstance(reason, str)
        or not reason.strip()
    ):
        raise ValueError(f"Rule of {path} needs a kind and a reason")
    result: dict[str, object] = {"kind": kind, "atol": 0.0, "rtol": 0.0}
    for name in ("atol", "rtol", "bound"):
        if name not in rule:
            continue
        value = rule[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value < math.inf
        ):
            raise ValueError(f"Invalid {name} for {path}")
        if kind == "exact" and (name == "bound" or value):
            raise ValueError(f"Exact rule of {path} cannot set {name}")
        result[name] = float(value)
    if kind == "measured" and not {"atol", "rtol", "bound"} & rule.keys():
        raise ValueError(f"Measured rule of {path} needs a limit")
    if "bound" in rule and {"atol", "rtol"} & rule.keys():
        raise ValueError(f"Rule of {path} mixes bound with atol or rtol")
    result["signed_zero"] = "strict"
    result["reason"] = reason
    return result, reason


@dataclass
class FieldResult:
    """Count paired numeric leaves; unmatched leaves and containers carry structure records."""

    name: str
    workload: str
    path: str
    tolerance: dict[str, object] | None
    reason: str
    count: int = 0
    max_abs_err: float | int | None = 0.0
    max_rel_err: float | None = 0.0
    max_ulp: int | None = 0
    worst_abs_index: str | None = None
    nonfinite_mismatch: int = 0
    sign_mismatch: int = 0
    subnormal_in_ref: int = 0
    int_mismatch: int = 0
    structure: list[dict[str, str]] = field(default_factory=list)
    first_failures: list[dict[str, object]] = field(default_factory=list)
    divergence: dict[str, object] | None = None

    def as_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "workload": self.workload,
            "path": self.path,
            "pass": not self.first_failures,
            "count": self.count,
            "failures": len(self.first_failures),
            "tolerance": self.tolerance,
            "reason": self.reason,
            "max_abs_err": self.max_abs_err,
            "max_rel_err": self.max_rel_err,
            "max_ulp": self.max_ulp,
            "worst_abs_index": self.worst_abs_index,
            "nonfinite_mismatch": self.nonfinite_mismatch,
            "sign_mismatch": self.sign_mismatch,
            "subnormal_in_ref": self.subnormal_in_ref,
            "int_mismatch": self.int_mismatch,
            "structure": self.structure,
            "first_failures": self.first_failures,
            "divergence": self.divergence,
        }


def display_number(value: Number) -> Number | str:
    """Keep report JSON valid when input numbers are nonfinite."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def compare_number(result: FieldResult, reference: Number, candidate: Number) -> None:
    """Require exact integers, booleans, zero signs, and nonfinite classes independently of numeric tolerances.

    A bound rule compares each side with the bound instead of with the other side.
    """
    result.count = 1
    a, b = float(reference), float(candidate)
    result.max_ulp = (
        0
        if isinstance(reference, int) and isinstance(candidate, int)
        else ulp_distance(a, b)
    )
    result.subnormal_in_ref = int(0 < abs(a) < sys.float_info.min)
    result.sign_mismatch = int(math.copysign(1.0, a) != math.copysign(1.0, b))
    exact = isinstance(reference, int) or isinstance(candidate, int)
    boolean_mismatch = isinstance(reference, bool) != isinstance(candidate, bool)
    result.int_mismatch = int(exact and (reference != candidate or boolean_mismatch))
    failed = bool(result.int_mismatch)
    if not math.isfinite(a) or not math.isfinite(b):
        result.nonfinite_mismatch = int(result.max_ulp is None)
        result.max_abs_err = None if result.nonfinite_mismatch else 0.0
        result.max_rel_err = None if result.nonfinite_mismatch else 0.0
        failed |= bool(result.nonfinite_mismatch)
    else:
        # Subtract integers before converting, so large counters retain exact errors.
        error = abs(reference - candidate)
        scale = max(abs(reference), abs(candidate))
        relative = error / scale if scale else 0.0
        if not math.isfinite(error):
            relative = abs(a / scale - b / scale)
        result.max_abs_err = error if math.isfinite(error) else None
        result.max_rel_err = relative if math.isfinite(relative) else None
        if error:
            result.worst_abs_index = result.path
        failed |= a == b == 0.0 and bool(result.sign_mismatch)
        if (
            not exact
            and result.tolerance is not None
            and "bound" not in result.tolerance
        ):
            atol = cast("float", result.tolerance["atol"])
            rtol = cast("float", result.tolerance["rtol"])
            failed |= error > max(atol, rtol * scale)
    # A bound holds for each value, also for integers and nonfinite values.
    if result.tolerance is not None and "bound" in result.tolerance:
        bound = cast("float", result.tolerance["bound"])
        failed |= not (0 <= a <= bound and 0 <= b <= bound)
    if failed:
        reason = (
            "integer or boolean mismatch"
            if result.int_mismatch
            else "nonfinite mismatch"
            if result.nonfinite_mismatch
            else "signed zero mismatch"
            if a == b == 0.0 and result.sign_mismatch
            else "tolerance exceeded"
        )
        result.first_failures.append(
            {
                "index": result.path,
                "reference": display_number(reference),
                "candidate": display_number(candidate),
                "reason": reason,
            }
        )


def apply_divergence(result: FieldResult, divergence: dict[str, object]) -> None:
    """Count a registered difference as expected only while both values are the registered ones."""
    expected = (divergence.get("reference"), divergence.get("candidate"))
    observed = [
        (failure.get("reference"), failure.get("candidate"))
        for failure in result.first_failures
    ]
    # repr keeps the sign of a zero, which == drops.
    if not result.structure and repr(observed) == repr([expected]):
        result.first_failures = []
        result.divergence = divergence
    else:
        result.first_failures.append(
            {"index": result.path, "reason": "registered divergence not observed"}
        )


def compare_workload(
    workload: str,
    reference: object,
    candidate: object,
    rules: dict[str, object],
    divergences: dict[str, object] | None = None,
    scan_parameter: int | None = None,
) -> list[FieldResult]:
    left, left_nodes = flatten(
        from_lowest_x(without_start_point(reference, scan_parameter)[0])
    )
    right, right_nodes = flatten(
        from_lowest_x(without_start_point(candidate, scan_parameter)[0])
    )
    changed = {
        path
        for path in left_nodes.keys() | right_nodes.keys()
        if left_nodes.get(path) != right_nodes.get(path)
    }
    results: list[FieldResult] = []
    for path in sorted(left.keys() | right.keys() | changed):
        tolerance, reason = tolerance_for(path, rules)
        result = FieldResult(f"{workload}.{path}", workload, path, tolerance, reason)
        if path in changed:
            mismatch = {
                "path": path,
                "reference": left_nodes.get(path, "missing"),
                "candidate": right_nodes.get(path, "missing"),
            }
            result.structure.append(mismatch)
            result.first_failures.append(
                {"index": path, "reason": "structure mismatch"}
            )
        if path in left and path in right:
            compare_number(result, left[path], right[path])
        results.append(result)
    for path, divergence in (divergences or {}).items():
        matches = [result for result in results if result.path == path]
        if not matches:
            raise ValueError(f"Divergence of unknown output: {workload}.{path}")
        apply_divergence(matches[0], object_dict(divergence))
    return results


def fingerprint(path: Path) -> dict[str, str]:
    return {
        "path": path.resolve().relative_to(ROOT).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def summary(results: list[FieldResult]) -> dict[str, object]:
    kinds = [(result.tolerance or {}).get("kind") for result in results]
    return {
        "tolerances_exact": kinds.count("exact"),
        "tolerances_measured": kinds.count("measured"),
        "divergences": sum(result.divergence is not None for result in results),
        "fields": len(results),
        "fields_failed": sum(bool(result.first_failures) for result in results),
        "values": sum(result.count for result in results),
        "failures": sum(len(result.first_failures) for result in results),
        "max_rel_err": (
            None
            if any(result.max_rel_err is None for result in results)
            else max((result.max_rel_err or 0.0 for result in results), default=0.0)
        ),
        "max_ulp": (
            None
            if any(result.max_ulp is None for result in results)
            else max((result.max_ulp or 0 for result in results), default=0)
        ),
    }


def workload_id(workload: dict[str, object]) -> str:
    """The id names files, so it cannot hold path components."""
    name = workload.get("id")
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("Expected a workload id without path components")
    return name


def workload_entries(spec: dict[str, object]) -> list[object]:
    entries = spec.get("workloads")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty workload list")
    return cast("list[object]", entries)


def build_report(ref_dir: Path, rust_dir: Path, manifest: Path) -> dict[str, object]:
    spec = read_object(manifest)
    entries = workload_entries(spec)
    reference_inputs: list[dict[str, str]] = []
    candidate_inputs: list[dict[str, str]] = []
    workloads: list[dict[str, object]] = []
    results: list[FieldResult] = []
    seen: set[str] = set()
    named_rules = object_dict(spec.get("parity_rules", {}))
    for entry in entries:
        workload = object_dict(entry)
        name = workload_id(workload)
        if name in seen:
            raise ValueError(f"Duplicate workload: {name}")
        seen.add(name)
        ref_path, rust_path = ref_dir / f"{name}.json", rust_dir / f"{name}.json"
        reference_inputs.append(fingerprint(ref_path))
        candidate_inputs.append(fingerprint(rust_path))
        rules: dict[str, object] = {}
        for output, rule in object_dict(workload.get("parity", {})).items():
            if rule not in named_rules:
                raise ValueError(f"Unknown rule of {name}.{output}: {rule}")
            rules[output] = named_rules[cast("str", rule)]
        reference = read_object(ref_path)
        scan_parameter = cast("int | None", workload.get("scan_parameter"))
        fields = compare_workload(
            name,
            reference,
            read_object(rust_path),
            rules,
            object_dict(workload.get("divergences", {})),
            scan_parameter,
        )
        for result in fields:
            if result.tolerance is None:
                result.first_failures.append(
                    {"index": result.path, "reason": "no tolerance rule"}
                )
        results.extend(fields)
        workloads.append(
            {
                "id": name,
                "pass": not any(result.first_failures for result in fields),
                "start_points_left_out": without_start_point(reference, scan_parameter)[
                    1
                ],
                "summary": summary(fields),
                "fields": [result.name for result in fields],
            }
        )
    return {
        "tool": "parity",
        "version": 1,
        "pass": not any(result.first_failures for result in results),
        "inputs": {
            "reference": reference_inputs,
            "candidate": candidate_inputs,
            "config": fingerprint(manifest),
        },
        "summary": summary(results),
        "workloads": workloads,
        "fields": [result.as_json() for result in results],
    }


def build_spread(manifest: Path) -> dict[str, object]:
    """Measure how far ROOT moves between its two builds, per workload and output."""
    spec = read_object(manifest)
    config = object_dict(spec["root_spread"])
    first = ROOT / cast("str", config["reference_dir"])
    second = ROOT / cast("str", config["second_dir"])
    workloads: dict[str, dict[str, dict[str, float]]] = {}
    for entry in workload_entries(spec):
        workload = object_dict(entry)
        name = workload_id(workload)
        outputs: dict[str, dict[str, float]] = {}
        for result in compare_workload(
            name,
            read_object(first / f"{name}.json"),
            read_object(second / f"{name}.json"),
            {},
            scan_parameter=cast("int | None", workload.get("scan_parameter")),
        ):
            if (
                result.structure
                or result.first_failures
                or result.max_abs_err is None
                or result.max_rel_err is None
            ):
                raise ValueError(
                    f"The two ROOT builds disagree in shape or exactly: {result.name}"
                )
            worst = outputs.setdefault(
                result.path.split("[", 1)[0], {"abs": 0.0, "rel": 0.0}
            )
            worst["abs"] = max(worst["abs"], float(result.max_abs_err))
            worst["rel"] = max(worst["rel"], result.max_rel_err)
        workloads[name] = outputs
    return {"builds": config["builds"], "workloads": workloads}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("--ref-dir", type=Path)
    _ = parser.add_argument("--rust-dir", type=Path)
    _ = parser.add_argument("--workloads", type=Path, default=MANIFEST)
    _ = parser.add_argument(
        "--report", type=Path, default=ROOT / "parity/parity_ulp.json"
    )
    _ = parser.add_argument(
        "--write-spread",
        action="store_true",
        help="rewrite the ROOT spread file from the two reference folders and exit",
    )
    args = parser.parse_args(argv)
    write_spread = cast("bool", args.write_spread)
    if not write_spread and (args.ref_dir is None or args.rust_dir is None):
        parser.error("--ref-dir and --rust-dir are required")
    try:
        if write_spread:
            manifest = cast("Path", args.workloads)
            spec = read_object(manifest)
            path = ROOT / cast("str", object_dict(spec["root_spread"])["file"])
            _ = path.write_text(json.dumps(build_spread(manifest), indent=2) + "\n")
            return 0
        report = build_report(
            cast("Path", args.ref_dir),
            cast("Path", args.rust_dir),
            cast("Path", args.workloads),
        )
        report_path = cast("Path", args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        _ = report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    except (KeyError, OSError, TypeError, ValueError, OverflowError) as error:
        print(f"parity: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report["summary"]))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
