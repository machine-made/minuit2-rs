"""Exercise binary64 boundaries, field policies, and deterministic reports."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from typing import cast

# `python3 -I` leaves the repository root off the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.parity_ulp import (
    MANIFEST,
    ROOT,
    build_report,
    build_spread,
    compare_workload,
    main,
    ulp_distance,
    without_start_point,
)


def measured(**limits: float) -> dict[str, object]:
    """Return a made-up rule. Its limits fit the made-up numbers of one test and say nothing about ROOT."""
    return {"kind": "measured", "reason": "made-up rule for a test", **limits}


def incomplete_fields(report: dict[str, object]) -> list[str]:
    """Name every field that lacks a tolerance or a reason."""
    return [
        cast("str", entry["name"])
        for entry in cast("list[dict[str, object]]", report["fields"])
        if entry["tolerance"] is None
        or not cast("str", entry["reason"]).strip()
        or not cast("str", cast("dict[str, object]", entry["tolerance"])["reason"])
    ]


class UlpTests(unittest.TestCase):
    def test_ulp_equal_is_zero(self) -> None:
        for value in (0.0, -0.0, 1.0, -1.0, sys.float_info.max):
            with self.subTest(value=value):
                self.assertEqual(ulp_distance(value, value), 0)

    def test_ulp_adjacent_is_one(self) -> None:
        for value in (1.0, -1.0, sys.float_info.min, -sys.float_info.min):
            with self.subTest(value=value):
                self.assertEqual(
                    ulp_distance(value, math.nextafter(value, math.inf)), 1
                )

    def test_ulp_signed_zero(self) -> None:
        self.assertEqual(ulp_distance(0.0, -0.0), 1)
        result = compare_workload("sample", {"edm": 0.0}, {"edm": -0.0}, {})[0]
        self.assertEqual(result.sign_mismatch, 1)
        self.assertTrue(result.first_failures)

    def test_ulp_subnormal_pair(self) -> None:
        tiny = math.ulp(0.0)
        self.assertEqual(ulp_distance(tiny, tiny * 2), 1)
        self.assertEqual(ulp_distance(-tiny, tiny), 3)
        result = compare_workload("sample", {"edm": tiny}, {"edm": tiny * 2}, {})[0]
        self.assertEqual(result.subnormal_in_ref, 1)

    def test_ulp_opposite_signs(self) -> None:
        self.assertEqual(ulp_distance(-1.0, 1.0), 2 * 0x3FF0000000000000 + 1)
        self.assertEqual(ulp_distance(1.0, -1.0), ulp_distance(-1.0, 1.0))

    def test_ulp_nan_class(self) -> None:
        self.assertEqual(ulp_distance(math.nan, -math.nan), 0)
        result = compare_workload("sample", {"edm": math.nan}, {"edm": -math.nan}, {})[
            0
        ]
        self.assertFalse(result.first_failures)

    def test_ulp_nan_number(self) -> None:
        self.assertIsNone(ulp_distance(math.nan, 1.0))
        self.assertIsNone(ulp_distance(1.0, math.nan))

    def test_ulp_infinity_largest_finite(self) -> None:
        self.assertIsNone(ulp_distance(math.inf, sys.float_info.max))
        self.assertEqual(ulp_distance(math.inf, math.inf), 0)
        self.assertEqual(ulp_distance(-math.inf, -math.inf), 0)
        self.assertIsNone(ulp_distance(math.inf, -math.inf))


class ComparisonTests(unittest.TestCase):
    def test_covariance_null_on_one_side(self) -> None:
        for reference, candidate in ((None, [[1.0]]), ([[1.0]], None)):
            results = compare_workload(
                "sample", {"covariance": reference}, {"covariance": candidate}, {}
            )
            by_path = {result.path: result for result in results}
            self.assertTrue(by_path["covariance"].structure)
            leaf = by_path["covariance[0][0]"]
            self.assertTrue(leaf.structure)
            self.assertTrue(leaf.first_failures)
            self.assertEqual(leaf.count, 0)

    def test_array_length_and_empty_container(self) -> None:
        results = compare_workload(
            "sample", {"params": [1.0]}, {"params": [1.0, 2.0], "extra": []}, {}
        )
        changed = {result.path for result in results if result.structure}
        self.assertEqual(changed, {"params", "params[1]", "extra"})

    def test_all_numeric_leaves_and_strings_skipped(self) -> None:
        reference = {
            "runner": "reference",
            "minos": {"parameter": 0, "lower": -1.0, "upper": 1.0, "valid": True},
            "params": [1.0],
            "covariance": [[2.0]],
            "errors": [3.0],
            "has_minos": True,
        }
        candidate = dict(reference, runner="candidate")
        results = compare_workload("sample", reference, candidate, {})
        self.assertEqual(sum(result.count for result in results), 8)
        self.assertFalse(any(result.first_failures for result in results))
        self.assertNotIn("runner", {result.path for result in results})

    def test_a_contour_ring_may_start_anywhere_but_not_differ(self) -> None:
        ring = [[0.0, 1.0], [1.0, 2.0], [2.0, 1.0], [1.0, 0.0]]
        moved = [[0.0, 1.0], [1.0, 2.0], [2.0, 1.0], [1.0, 0.5]]
        for candidate, passes in (
            (ring[2:] + ring[:2], True),
            (ring[::-1], False),
            (moved[2:] + moved[:2], False),
            (ring[:3], False),
        ):
            with self.subTest(candidate=candidate):
                results = compare_workload(
                    "sample",
                    {"contour": {"points": ring}},
                    {"contour": {"points": candidate}},
                    {"contour.points": measured(rtol=1e-7)},
                )
                failed = any(result.first_failures for result in results)
                self.assertEqual(not failed, passes)

    def test_only_the_start_point_of_a_root_scan_is_left_out(self) -> None:
        grid = [[0.0, 2.0], [1.0, 1.0], [2.0, 2.0]]
        rust: dict[str, object] = {"runner": "minuit2-rs", "points": grid}
        root: dict[str, object] = {
            "runner": "root-minuit2",
            "params": [0.5, 1.25],
            "fval": 0.75,
            "points": [[1.25, 0.75], *grid],
        }
        self.assertEqual(without_start_point(root, 1), ({**root, "points": grid}, 1))
        self.assertEqual(without_start_point(rust, 1), (rust, 0))
        rules: dict[str, object] = {
            "params": measured(rtol=0.0),
            "fval": measured(rtol=0.0),
            "points": measured(rtol=0.0),
        }
        for points, passes in ((grid, True), (grid[1:], False), (grid[:2], False)):
            with self.subTest(points=points):
                results = compare_workload(
                    "sample",
                    root,
                    {**root, **rust, "points": points},
                    rules,
                    scan_parameter=1,
                )
                failed = any(result.first_failures for result in results)
                self.assertEqual(not failed, passes)
        # A first point that is not the start is a difference, so it must not disappear.
        # The value of the other parameter is not the start of this scan.
        for first in ([1.25, 0.5], [1.0, 0.75], [0.5, 0.75]):
            with self.subTest(first=first), self.assertRaises(ValueError):
                _ = without_start_point({**root, "points": [first, *grid]}, 1)
        with self.assertRaises(ValueError):
            _ = without_start_point(root, None)

    def test_absolute_tolerance_boundary(self) -> None:
        for value, failed in ((0.25, False), (math.nextafter(0.25, math.inf), True)):
            result = compare_workload(
                "sample", {"edm": 0.0}, {"edm": value}, {"edm": measured(atol=0.25)}
            )[0]
            self.assertEqual(bool(result.first_failures), failed)

    def test_relative_tolerance_boundary(self) -> None:
        for value, failed in ((5.0, False), (math.nextafter(5.0, math.inf), True)):
            result = compare_workload(
                "sample", {"edm": 4.0}, {"edm": value}, {"edm": measured(rtol=0.2)}
            )[0]
            self.assertEqual(bool(result.first_failures), failed)

    def test_bound_rule_checks_both_sides(self) -> None:
        rules: dict[str, object] = {"edm": measured(bound=0.25)}
        for reference, candidate, failed in (
            (0.0, 0.25, False),
            (0.0, math.nextafter(0.25, 1.0), True),
            (1.0, 0.1, True),
            (0.1, -0.1, True),
        ):
            with self.subTest(reference=reference, candidate=candidate):
                result = compare_workload(
                    "sample", {"edm": reference}, {"edm": candidate}, rules
                )[0]
                self.assertEqual(bool(result.first_failures), failed)

    def test_bound_holds_for_integers_and_infinities(self) -> None:
        for value in (1, math.inf):
            with self.subTest(value=value):
                result = compare_workload(
                    "sample",
                    {"edm": value},
                    {"edm": value},
                    {"edm": measured(bound=0.25)},
                )[0]
                self.assertTrue(result.first_failures)

    def test_divergence_keeps_the_sign_of_zero(self) -> None:
        divergences: dict[str, object] = {
            "edm": {"id": "D", "reference": 0.0, "candidate": 1.0}
        }
        result = compare_workload(
            "sample",
            {"edm": -0.0},
            {"edm": 1.0},
            {"edm": measured(atol=0.0)},
            divergences,
        )[0]
        self.assertTrue(result.first_failures)

    def test_rule_without_reason_and_inexact_exact_rule_are_rejected(self) -> None:
        for rule in (
            {"kind": "measured", "atol": 1.0},
            {"kind": "measured", "atol": 1.0, "reason": ""},
            {"kind": "exact", "atol": 1.0, "reason": "test rule"},
            {"kind": "guess", "reason": "test rule"},
            {"kind": "measured", "atol": 1.0, "reason": "  "},
            {"kind": "measured", "atol": True, "reason": "test rule"},
            {"kind": "measured", "reason": "test rule"},
            {"kind": "exact", "bound": 0.0, "reason": "test rule"},
            {"kind": "measured", "bound": 1.0, "atol": 0.001, "reason": "test rule"},
            {"kind": "measured", "bound": 1.0, "rtol": 0.001, "reason": "test rule"},
        ):
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                _ = compare_workload(
                    "sample", {"edm": 1.0}, {"edm": 1.0}, {"edm": rule}
                )

    def test_a_mixed_rule_never_ignores_its_absolute_tolerance(self) -> None:
        # With bound=1 alone, 0.1 and 0.9 both lie inside the bound and pass.
        # atol=0.001 would fail them; the rule must be refused, not half applied.
        rule = {"kind": "measured", "bound": 1.0, "atol": 0.001, "reason": "test rule"}
        with self.assertRaises(ValueError):
            _ = compare_workload("sample", {"edm": 0.1}, {"edm": 0.9}, {"edm": rule})
        alone = compare_workload(
            "sample", {"edm": 0.1}, {"edm": 0.9}, {"edm": measured(atol=0.001)}
        )[0]
        self.assertTrue(alone.first_failures)

    def test_no_tolerance_reports_distance_only(self) -> None:
        result = compare_workload("sample", {"errors": [1.0]}, {"errors": [2.0]}, {})[0]
        self.assertIsNone(result.tolerance)
        self.assertFalse(result.first_failures)
        self.assertEqual(result.max_abs_err, 1.0)
        self.assertEqual(result.max_rel_err, 0.5)

    def test_each_manifest_tolerance(self) -> None:
        for path in ("fval", "edm", "params", "errors", "covariance"):
            with self.subTest(path=path):
                result = compare_workload(
                    "sample", {path: 1.0}, {path: 2.0}, {path: measured(atol=0.5)}
                )[0]
                self.assertTrue(result.first_failures)
                self.assertIsNotNone(result.tolerance)
        results = compare_workload(
            "sample",
            {"minos": {"lower": -1.0, "upper": 1.0}},
            {"minos": {"lower": -2.0, "upper": 2.0}},
            {
                "minos.lower": measured(atol=0.5),
                "minos.upper": measured(atol=0.5),
            },
        )
        self.assertTrue(all(result.first_failures for result in results))

    def test_integer_boolean_exactness_ignores_tolerance(self) -> None:
        results = compare_workload(
            "sample",
            {"nfcn": 10, "valid": True, "parameter": 2**60},
            {"nfcn": 11, "valid": 1, "parameter": 2**60 + 1},
            {"nfcn": measured(rtol=0.5)},
        )
        self.assertTrue(all(result.int_mismatch for result in results))
        self.assertTrue(all(result.first_failures for result in results))
        integer = next(result for result in results if result.path == "parameter")
        self.assertEqual(integer.max_abs_err, 1)

    def test_divergence_counts_only_the_registered_values(self) -> None:
        divergences: dict[str, object] = {
            "nfcn": {"id": "D-001", "reference": 29, "candidate": 24}
        }
        for reference, candidate, expected in (
            (29, 24, True),
            (29, 25, False),
            (30, 24, False),
            (29, 29, False),
        ):
            with self.subTest(reference=reference, candidate=candidate):
                result = compare_workload(
                    "sample",
                    {"nfcn": reference},
                    {"nfcn": candidate},
                    {},
                    divergences,
                )[0]
                self.assertEqual(result.divergence is not None, expected)
                self.assertEqual(bool(result.first_failures), not expected)

    def test_nonfinite_metrics_are_json_safe(self) -> None:
        result = compare_workload("sample", {"edm": math.inf}, {"edm": 1.0}, {})[0]
        self.assertEqual(result.nonfinite_mismatch, 1)
        self.assertIsNone(result.max_abs_err)
        self.assertTrue(result.first_failures)
        _ = json.dumps(result.as_json(), allow_nan=False)

    def test_finite_extreme_relative_error(self) -> None:
        result = compare_workload(
            "sample", {"edm": sys.float_info.max}, {"edm": -sys.float_info.max}, {}
        )[0]
        self.assertIsNone(result.max_abs_err)
        self.assertEqual(result.max_rel_err, 2.0)


class ReportTests(unittest.TestCase):
    def test_report_inputs_manifest_scope_and_reproducibility(self) -> None:
        scratch = ROOT / ".tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            directory = Path(temporary)
            reference, candidate = directory / "ref", directory / "rust"
            reference.mkdir()
            candidate.mkdir()
            payload = '{"edm": 1.0, "nfcn": 10, "valid": true}\n'
            for side in (reference, candidate):
                _ = (side / "sample.json").write_text(payload)
                _ = (side / "ignored.json").write_text("invalid JSON")
            manifest = directory / "workloads.json"
            _ = manifest.write_text(
                json.dumps(
                    {
                        "parity_rules": {"same": {"kind": "exact", "reason": "r"}},
                        "workloads": [
                            {
                                "id": "sample",
                                "parity": dict.fromkeys(
                                    ("edm", "nfcn", "valid"), "same"
                                ),
                            }
                        ],
                    }
                )
            )
            report = build_report(reference, candidate, manifest)
            inputs = cast("dict[str, object]", report["inputs"])
            ref_inputs = cast("list[dict[str, str]]", inputs["reference"])
            self.assertEqual(len(ref_inputs), 1)
            self.assertEqual(
                ref_inputs[0]["sha256"], hashlib.sha256(payload.encode()).hexdigest()
            )
            self.assertFalse(Path(ref_inputs[0]["path"]).is_absolute())
            stats = cast("dict[str, object]", report["summary"])
            self.assertEqual(stats["fields"], 3)
            self.assertEqual(stats["values"], 3)
            output = directory / "report.json"
            arguments = [
                "--ref-dir",
                str(reference),
                "--rust-dir",
                str(candidate),
                "--workloads",
                str(manifest),
                "--report",
                str(output),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(arguments), 0)
                first = output.read_bytes()
                self.assertEqual(main(arguments), 0)
            self.assertEqual(first, output.read_bytes())
            _ = (candidate / "sample.json").write_text('{"edm": 2.0}')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(arguments), 1)
            _ = (candidate / "sample.json").write_text("invalid JSON")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(arguments), 2)


class RuleCoverageTests(unittest.TestCase):
    def report(self, entry: dict[str, object]) -> dict[str, object]:
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            directory = Path(temporary)
            _ = (directory / "sample.json").write_text('{"edm": 1.0}')
            manifest = directory / "workloads.json"
            _ = manifest.write_text(
                json.dumps({"workloads": [{"id": "sample", **entry}]})
            )
            return build_report(directory, directory, manifest)

    def test_an_output_without_a_rule_fails_the_report(self) -> None:
        self.assertFalse(self.report({})["pass"])

    def test_an_unknown_rule_name_is_a_configuration_error(self) -> None:
        with self.assertRaises(ValueError):
            _ = self.report({"parity": {"edm": "absent"}})

    def spread(self, spec: dict[str, object]) -> int:
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            manifest = Path(temporary) / "workloads.json"
            _ = manifest.write_text(json.dumps(spec))
            with contextlib.redirect_stderr(io.StringIO()):
                return main(["--workloads", str(manifest), "--write-spread"])

    def test_a_missing_manifest_key_is_a_configuration_error(self) -> None:
        self.assertEqual(self.spread({"workloads": []}), 2)

    def test_the_spread_rejects_an_empty_workload_list(self) -> None:
        config = {"reference_dir": "absent", "second_dir": "absent", "builds": {}}
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            manifest = Path(temporary) / "workloads.json"
            spec: dict[str, object] = {"root_spread": config, "workloads": []}
            _ = manifest.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "nonempty workload list"):
                _ = build_spread(manifest)

    def test_the_spread_rejects_a_workload_id_with_a_path(self) -> None:
        config = {"reference_dir": "absent", "second_dir": "absent", "file": "absent"}
        with self.assertRaisesRegex(ValueError, "without path components"):
            _ = self.report({"id": "../sample"})
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            manifest = Path(temporary) / "workloads.json"
            spec = {"root_spread": config, "workloads": [{"id": "../sample"}]}
            _ = manifest.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "without path components"):
                _ = build_spread(manifest)


class CommittedFileTests(unittest.TestCase):
    def committed(self, name: str) -> dict[str, object]:
        return cast("dict[str, object]", json.loads((ROOT / name).read_text()))

    def test_every_committed_field_has_a_tolerance_and_a_reason(self) -> None:
        report = self.committed("parity/parity_ulp.json")
        self.assertEqual(incomplete_fields(report), [])
        entry = cast("list[dict[str, object]]", report["fields"])[0]
        for key, value in (("tolerance", None), ("reason", "")):
            with self.subTest(missing=key):
                broken: dict[str, object] = {"fields": [{**entry, key: value}]}
                self.assertEqual(incomplete_fields(broken), [entry["name"]])

    def test_committed_report_matches_its_inputs(self) -> None:
        report = self.committed("parity/parity_ulp.json")
        self.assertEqual(
            report,
            build_report(
                ROOT / "reports/verification/raw/ref",
                ROOT / "reports/verification/raw/rust",
                MANIFEST,
            ),
        )

    def test_one_point_is_left_out_of_each_scan(self) -> None:
        report = self.committed("parity/parity_ulp.json")
        left_out = {
            entry["id"]: entry["start_points_left_out"]
            for entry in cast("list[dict[str, object]]", report["workloads"])
            if entry["start_points_left_out"]
        }
        self.assertEqual(
            left_out, {"quadratic2_scan_p0": 1, "quadratic2_scan_p1_limited": 1}
        )

    def test_the_two_root_builds_pass_the_rules(self) -> None:
        report = build_report(
            ROOT / "reports/verification/raw/ref",
            ROOT / "reports/verification/raw/ref_native",
            MANIFEST,
        )
        failed = [
            entry["name"]
            for entry in cast("list[dict[str, object]]", report["fields"])
            if entry["first_failures"]
        ]
        self.assertEqual(failed, [])

    def test_tolerances_are_wider_than_the_measured_root_spread(self) -> None:
        spread = self.committed("verification/workloads/root_spread.json")
        self.assertEqual(spread, build_spread(MANIFEST))
        manifest = self.committed("verification/workloads/root_minuit2_v6_36_08.json")
        rules = cast("dict[str, dict[str, object]]", manifest["parity_rules"])
        measured_spread = cast(
            "dict[str, dict[str, dict[str, float]]]", spread["workloads"]
        )
        for workload in cast("list[dict[str, object]]", manifest["workloads"]):
            name = cast("str", workload["id"])
            for output, rule_name in cast("dict[str, str]", workload["parity"]).items():
                rule = rules[rule_name]
                worst = measured_spread[name][output]
                with self.subTest(workload=name, output=output):
                    if rule["kind"] == "exact":
                        self.assertEqual(worst["abs"], 0.0)
                    elif "rtol" in rule:
                        self.assertGreater(cast("float", rule["rtol"]), worst["rel"])
                    elif "atol" in rule:
                        self.assertGreater(cast("float", rule["atol"]), worst["abs"])
                    else:
                        self.assertGreater(cast("float", rule["bound"]), worst["abs"])


if __name__ == "__main__":
    _ = unittest.main()
