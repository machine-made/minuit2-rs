"""Test the rules of check_rules.py on small source trees."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from check_rules import check

PRINTS = "library must not print"
UNSAFE = "unsafe outside audited boundary"


def problems(code: str, name: str = "src/part.rs") -> list[str]:
    """Check a crate with one source file, and return its problems without the file name."""
    with tempfile.TemporaryDirectory() as root:
        source = Path(root) / name
        source.parent.mkdir(parents=True)
        source.write_text(code, encoding="utf-8")
        return [
            problem.removeprefix(f"{Path(name)}: ") for problem in check(Path(root))
        ]


class Rules(unittest.TestCase):
    def test_each_print_is_found(self) -> None:
        for code in (
            'println!("x");',
            'println!["x"];',
            'println!{"x"}',
            "dbg !(x);",
            """let quote = '"'; println!("x");""",
            r"""let quote = '\''; println!("x");""",
            """fn f<'a>(x: &'a str) { println!("x") }""",
            '/* a /* b */ c */ println!("x");',
            r'let path = r"C:\"; println!("x");',
        ):
            with self.subTest(code):
                self.assertEqual(problems(code), [PRINTS])

    def test_comments_and_text_are_not_code(self) -> None:
        for code in (
            '// println!("x")',
            'let x = "println!(1)";',
            "writeln!(out)?;",
            "/* outer /* inner */ unsafe */",
            """let x = r#"say "unsafe" here"#;""",
            """const S: &str = r#""println![]""#;""",
        ):
            with self.subTest(code):
                self.assertEqual(problems(code), [])

    def test_unsafe_code_is_found(self) -> None:
        self.assertEqual(problems("unsafe { f() }"), [UNSAFE])

    def test_tools_may_print(self) -> None:
        self.assertEqual(problems('println!("x");', "bins/tool/src/helper.rs"), [])

    def test_a_library_next_to_a_tool_may_not_print(self) -> None:
        code = '#![forbid(unsafe_code)]\nprintln!("x");'
        self.assertEqual(problems(code, "bins/tool/src/lib.rs"), [PRINTS])

    def test_a_library_module_named_bins_may_not_print(self) -> None:
        self.assertEqual(problems('println!("x");', "src/bins/mod.rs"), [PRINTS])

    def test_only_an_active_attribute_forbids_unsafe_code(self) -> None:
        for code in (
            "#![forbid(unsafe_code)]",
            "//! Text; {more}\n#![no_std]\n#![forbid(unused_imports, unsafe_code)]",
            '#![doc = concat! { "a", "b" }]\n#![forbid(unsafe_code)]',
            "#![doc = stringify!(let a = [1; 2]; fn f() {})]\n# ! [ forbid ( unsafe_code ) ]",
        ):
            with self.subTest(code):
                self.assertEqual(problems(code, "src/lib.rs"), [])
        for code in (
            "",
            "// #![forbid(unsafe_code)]",
            'const X: &str = "#![forbid(unsafe_code)]";',
            "pub mod child { #![forbid(unsafe_code, unused_imports)] }",
            "#![no_std]\npub mod child { #![forbid(unsafe_code)] }",
            "#![doc = stringify!(#![forbid(unsafe_code)])]",
            "#![cfg_attr(test, forbid(unsafe_code))]",
            "#![deny(unsafe_code)]",
            "#![doc = concat!{",
        ):
            with self.subTest(code):
                self.assertEqual(
                    problems(code, "src/lib.rs"), ["core crate must forbid unsafe code"]
                )

    def test_new_files_are_checked_before_git_knows_them(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            subprocess.run(["git", "init", "-q", name], check=True)
            (root / ".gitignore").write_text("ignored.rs\n", encoding="utf-8")
            for file in ("solver_old.rs", "ignored.rs"):
                (root / file).write_text("unsafe {}", encoding="utf-8")
            self.assertEqual(
                check(root),
                ["solver_old.rs: file proliferation name", f"solver_old.rs: {UNSAFE}"],
            )


if __name__ == "__main__":
    unittest.main()
