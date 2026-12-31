"""Regression checks for physical units in the reduced astronomy tables."""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.astro import reduce


class TransitReductionTest(unittest.TestCase):
    def test_reference_fit_matches_published_transit(self) -> None:
        reference = json.loads((reduce.ROOT / "transit/reference.json").read_text())
        values = {
            parameter["name"]: parameter["value"]
            for parameter in reference["parameters"]
        }
        # The limits are the errors that Shporer et al. 2019 give in Table 2.
        depth_ppm = values["radius_ratio"] ** 2 * 1e6
        self.assertLessEqual(abs(depth_ppm - 9439), 27)
        self.assertLessEqual(abs(values["a_over_r"] - 3.562), 0.023)
        self.assertLessEqual(abs(values["impact_parameter"] - 0.318), 0.019)

    def test_a_changed_table_is_reported(self) -> None:
        reduce.check_pins()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "astro"
            root.mkdir()
            (root / "data.csv").write_text("changed")
            (Path(directory) / "SHA256SUMS").write_text(f"{'0' * 64}  astro/data.csv\n")
            with patch.object(reduce, "ROOT", root), self.assertRaises(ValueError):
                reduce.check_pins()

    def test_phase_in_days_becomes_orbital_cycles(self) -> None:
        points: list[dict[str, float | None]] = [
            {"PHASE": phase * reduce.WASP18_PERIOD_DAYS, "LC_DETREND": 0.99}
            for phase in (-0.08, 0.08)
            for _ in range(5)
        ]
        # None of these may reach the tables: no flux, a flux that is not
        # finite, a phase outside the window, and a bin with only four points.
        period = reduce.WASP18_PERIOD_DAYS
        points += [
            {"PHASE": -0.08 * period, "LC_DETREND": None},
            {"PHASE": -0.08 * period, "LC_DETREND": float("nan")},
        ]
        points += [{"PHASE": 0.2 * period, "LC_DETREND": 0.99}] * 5
        points += [{"PHASE": 0.0, "LC_DETREND": 0.99}] * 4
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(reduce, "ROOT", Path(directory)),
        ):
            reduce.transit(json.dumps({"data": points}).encode())
            rows = list(
                csv.DictReader(
                    io.StringIO((Path(directory) / "transit/data.csv").read_text())
                )
            )
            samples = list(
                csv.reader(
                    io.StringIO((Path(directory) / "transit/samples.csv").read_text())
                )
            )
        self.assertEqual(2, len(rows))
        # Days to cycles and back, with the wrap, rounds a few times near 1: below 1e-15 each.
        tolerance = 1e-12
        self.assertAlmostEqual(-0.08, float(rows[0]["phase"]), delta=tolerance)
        self.assertAlmostEqual(0.08, float(rows[1]["phase"]), delta=tolerance)
        self.assertEqual([5, 5], [len(row) for row in samples])
        for expected, row in zip((-0.08, 0.08), samples):
            for phase in row:
                self.assertAlmostEqual(expected, float(phase), delta=tolerance)


if __name__ == "__main__":
    unittest.main()
