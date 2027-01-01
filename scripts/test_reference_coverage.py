"""Regression checks for the pinned ROOT source mapping and prebuilt runner."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_executed_surface_mapping as mapping
import generate_reference_coverage as coverage


class CoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def test_reject_invalid_runner_before_writing_reports(self) -> None:
        report = self.root / "out"
        (self.root / "directory").mkdir()
        for runner in (
            self.root / "missing",
            self.root / "directory",
            Path(sys.executable),
        ):
            with (
                self.subTest(runner=runner),
                patch.object(coverage, "REPO_ROOT", self.root),
            ):
                args = [
                    "coverage",
                    "--ref-bin",
                    str(runner),
                    "--report-dir",
                    str(report),
                ]
                with patch.object(sys, "argv", args), self.assertRaises(SystemExit):
                    coverage.main()
                self.assertFalse(report.exists())

    def test_exact_overload_only_and_no_replacement_of_waivers(self) -> None:
        # Use a C++ accessor missed by the declaration parser. The overload
        # and the same signature on another file must stay visible as gaps.
        executed = self.root / "executed.csv"
        header = "inc/Minuit2/FunctionGradient.h"
        symbol = "_ZNK4ROOT7Minuit216FunctionGradient5GstepE"
        executed.write_text(
            f"function,file,count\n{symbol}v,{header},1\n"
            f"{symbol}i,{header},1\n{symbol}v,src/Other.cxx,1\n"
        )
        trace = self.root / "trace.csv"
        manifest = self.root / "manifest.json"
        outputs = [
            "--out-md",
            "report",
            "--out-gaps-csv",
            "gaps",
            "--out-manifest",
            "result",
        ]
        args = [
            "mapping",
            "--traceability-csv",
            str(trace),
            "--executed-csv",
            str(executed),
            "--reference-manifest",
            str(manifest),
            "--waiver-rules-csv",
            str(self.root / "none"),
            *(
                str(self.root / part) if not part.startswith("--") else part
                for part in outputs
            ),
        ]
        links = mapping.executed_symbols(mapping.EXECUTED_SYMBOLS)
        names = {
            symbol + "v": "ROOT::Minuit2::FunctionGradient::Gstep() const",
            symbol + "i": "ROOT::Minuit2::FunctionGradient::Gstep(int) const",
        }
        for tag, status, linked in [
            (mapping.SYMBOLS_TAG, "", 1),
            ("another-tag", "", 0),
            (mapping.SYMBOLS_TAG, "waived", 0),
            (mapping.SYMBOLS_TAG, "unresolved", 0),
        ]:
            with self.subTest(tag=tag, status=status):
                manifest.write_text(json.dumps({"reference_tag": tag}))
                trace.write_text(
                    "upstream_file,upstream_symbol,effective_status\n"
                    + (f"{header},Gstep,{status}\n" if status else "")
                )
                with (
                    patch.object(mapping, "REPO_ROOT", self.root),
                    patch.object(mapping, "executed_symbols", return_value=links),
                    patch.object(mapping, "demangle_cpp_symbols", return_value=names),
                    patch.object(sys, "argv", args),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(mapping.main(), 0)
                result = json.loads((self.root / "result").read_text())
                self.assertEqual(result["mapped_by_exact_signature"], linked)
                self.assertEqual(result["unmapped_total"], 3 - linked)
                self.assertFalse(result["gate"]["pass"])

    def test_missing_test_or_implementation_is_an_error(self) -> None:
        source = mapping.read_csv(mapping.EXECUTED_SYMBOLS)[0]
        csv_path = self.root / "links.csv"
        for field in ("rust_symbol", "test_symbol"):
            for name, error in (
                ("not_a_definition", "missing definition"),
                ("", "incomplete executed symbol"),
                (" ", "incomplete executed symbol"),
            ):
                with self.subTest(field=field, name=name):
                    with csv_path.open("w", newline="") as output:
                        writer = csv.DictWriter(output, fieldnames=list(source))
                        writer.writeheader()
                        writer.writerow({**source, field: name})
                    with self.assertRaisesRegex(ValueError, error):
                        mapping.executed_symbols(csv_path)

    def test_only_code_and_tests_that_run_count_as_definitions(self) -> None:
        source = mapping.read_csv(mapping.EXECUTED_SYMBOLS)[0]
        csv_path = self.root / "links.csv"
        with csv_path.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(source))
            writer.writeheader()
            names = {"rust_symbol": "work", "test_symbol": "works"}
            files = {"rust_file": "src/a.rs", "test_file": "src/a.rs"}
            writer.writerow({**source, **names, **files})
        (self.root / "src").mkdir()
        work = "pub(crate) fn work() {}\n"
        accepted = (
            work + "#[test]\nfn works() {}",
            work + '#[test]\n#[should_panic(expected = "ignore")]\nfn works() {}',
            "#[must_use]\n" + work + "/// \u00c9tat\n#[cfg(a)]\n#[test]\nfn works() {}",
        )
        rejected = (
            "// " + work + "#[test]\nfn works() {}",
            "/*\n" + work + "*/\n#[test]\nfn works() {}",
            'const A: &str = "\n' + work + '";\n#[test]\nfn works() {}',
            work + "fn works() {}",
            work + "/*\n#[test]\nfn works() {}\n*/",
            work + "// #[test]\nfn works() {}",
            work + "#[test]\n#[ignore]\nfn works() {}",
            work + "#[ignore]\n#[test]\nfn works() {}",
            work + '#[test]\n#[cfg(a)]\n#[ignore = "slow"]\nfn works() {}',
        )
        with patch.object(mapping, "REPO_ROOT", self.root):
            for text in accepted + rejected:
                (self.root / "src/a.rs").write_text(text, encoding="utf-8")
                with self.subTest(text=text):
                    if text in accepted:
                        self.assertEqual(len(mapping.executed_symbols(csv_path)), 1)
                    else:
                        with self.assertRaisesRegex(ValueError, "missing definition"):
                            mapping.executed_symbols(csv_path)


if __name__ == "__main__":
    unittest.main()
