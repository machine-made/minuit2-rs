# SPDX-License-Identifier: LGPL-2.1-or-later
"""Checks that the iminuit comparison refuses missing HESSE errors."""

from __future__ import annotations

import math
import unittest

from scripts.astro.check_iminuit import compare_errors

FIXED = {"a": False, "b": False, "c": True}
ERRORS = {"a": 2.0, "b": 4.0, "c": 0.0}


def parameters(
    a: float | None, b: float | None, c: float | None
) -> list[dict[str, str | float | None]]:
    return [
        {"name": name, "hesse_fresh": error}
        for name, error in (("a", a), ("b", b), ("c", c))
    ]


class CompareErrorsTest(unittest.TestCase):
    def test_the_largest_difference_is_returned(self) -> None:
        # Exact binary fractions, so no tolerance.
        self.assertEqual(
            (0.0, ""), compare_errors(parameters(2.0, 4.0, None), ERRORS, FIXED)
        )
        self.assertEqual(
            (1.0, "b"), compare_errors(parameters(2.0, 2.0, None), ERRORS, FIXED)
        )

    def test_a_missing_error_of_a_free_parameter_fails(self) -> None:
        self.assertEqual(
            (math.inf, "b"), compare_errors(parameters(2.0, None, None), ERRORS, FIXED)
        )
        self.assertEqual(
            (math.inf, "a"), compare_errors(parameters(None, None, None), ERRORS, FIXED)
        )
        self.assertEqual(
            (math.inf, "a"),
            compare_errors(parameters(math.nan, 4.0, None), ERRORS, FIXED),
        )
        broken = ERRORS | {"a": math.nan}
        self.assertEqual(
            (math.inf, "a"), compare_errors(parameters(2.0, 4.0, None), broken, FIXED)
        )

    def test_an_error_of_a_fixed_parameter_fails(self) -> None:
        self.assertEqual(
            (math.inf, "c"), compare_errors(parameters(2.0, 4.0, 1.0), ERRORS, FIXED)
        )


if __name__ == "__main__":
    unittest.main()
