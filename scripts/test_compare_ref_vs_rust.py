"""Check that the differential CLI supports reports inside and outside the checkout."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

# Isolated mode leaves the repository root off the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import compare_ref_vs_rust as comparison


class ReportDirectoryTests(unittest.TestCase):
    def test_write_reports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            scratch = Path(directory).resolve()
            checkout = scratch / "checkout"
            checkout.mkdir()
            ref_bin = checkout / "ref_runner"
            ref_bin.touch()
            workloads = checkout / "workloads.json"
            workloads.write_text(json.dumps({
                "reference": {"repo": "ROOT", "subdir": "Minuit2", "tag": "tag", "commit": "commit"},
                "workloads": [{"id": "test"}],
            }))
            payload = json.dumps({"valid": True, "fval": 0.0, "edm": 0.0})

            for report_dir, displayed_path in (
                (checkout / "reports", Path("reports")),
                (scratch / "reports", scratch / "reports"),
            ):
                with self.subTest(report_dir=report_dir):
                    args = [
                        "compare_ref_vs_rust.py",
                        "--workloads", str(workloads),
                        "--ref-bin", str(ref_bin),
                        "--report-dir", str(report_dir),
                    ]
                    output = io.StringIO()
                    with (
                        mock.patch.object(comparison, "REPO_ROOT", checkout),
                        mock.patch.object(comparison, "run_cmd", return_value=payload),
                        mock.patch.object(sys, "argv", args),
                        contextlib.redirect_stdout(output),
                    ):
                        self.assertEqual(comparison.main(), 0)
                    for name in ("diff_results.csv", "diff_summary.md"):
                        self.assertTrue((report_dir / name).is_file())
                        self.assertIn(f"Wrote {displayed_path / name}\n", output.getvalue())


if __name__ == "__main__":
    unittest.main()
