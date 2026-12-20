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
    def test_phase_in_days_becomes_orbital_cycles(self) -> None:
        points = [
            {"PHASE": phase * reduce.WASP18_PERIOD_DAYS, "LC_DETREND": 0.99}
            for phase in (-0.08, 0.08)
            for _ in range(5)
        ]
        with tempfile.TemporaryDirectory() as directory, patch.object(reduce, "ROOT", Path(directory)):
            reduce.transit(json.dumps({"data": points}).encode())
            rows = list(csv.DictReader(io.StringIO((Path(directory) / "transit/data.csv").read_text())))
        self.assertEqual(2, len(rows))
        self.assertAlmostEqual(-0.08, float(rows[0]["phase"]))
        self.assertAlmostEqual(0.08, float(rows[1]["phase"]))


if __name__ == "__main__":
    unittest.main()
