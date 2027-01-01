"""Check the differential runner's output paths without building either solver."""

import json
import shutil
import subprocess
import sys
from pathlib import Path


def test_report_directory(tmp_path: Path) -> None:
    repo = tmp_path / "checkout"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    script = Path(__file__).with_name("compare_ref_vs_rust.py")
    cli = shutil.copy(script, scripts)
    # No workloads, so neither the reference runner nor Rust needs to run.
    spec = tmp_path / "empty.json"
    reference = {"repo": "ROOT", "subdir": "Minuit2", "tag": "tag", "commit": "commit"}
    spec.write_text(json.dumps({"reference": reference, "workloads": []}))

    for root in (repo, tmp_path):
        reports = root / "reports"
        output = subprocess.check_output(
            [
                sys.executable,
                "-I",
                cli,
                "--workloads",
                spec,
                "--ref-bin",
                sys.executable,
                "--report-dir",
                reports,
            ],
            text=True,
        )
        expected = Path("reports") if root == repo else reports
        for name in ("diff_results.csv", "diff_summary.md"):
            assert (reports / name).is_file()
            assert f"Wrote {expected / name}" in output.splitlines()
        # The summary names the files of this run, not those of the default directory.
        summary = (reports / "diff_summary.md").read_text().splitlines()
        for name in ("diff_results.csv", "raw/ref/*.json", "raw/rust/*.json"):
            assert f"- `{expected}/{name}`" in summary
