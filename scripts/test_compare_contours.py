"""Check that the ROOT comparison can fail on contour points."""

import math
import sys
from pathlib import Path

import pytest

# `pytest` and `python3 -I` leave the repository root off the import path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_ref_vs_rust import compare, contour_distance, level_miss

CIRCLE = [[math.cos(0.5 * math.pi * k), math.sin(0.5 * math.pi * k)] for k in range(4)]


def run(points, valid=True):
    contour = (
        points
        if points is None
        else {"points": points, "xMinosValid": valid, "yMinosValid": True}
    )
    workload = "curved2_contours_01"
    return {
        "workload": workload,
        "valid": True,
        "fval": 0.0,
        "edm": 0.0,
        "nfcn": 9,
        "contour": contour,
    }


def outcome(points, reference=CIRCLE, tolerance=1e-8, level=1e3, valid=True, count=4):
    # The circle is not a contour of the workload, so most tests give the level a lot of room.
    tolerances = {
        "contour_abs": tolerance,
        "contour_level_abs": level,
        "contour_points": count,
    }
    return compare(run(reference), run(points, valid), tolerances)


def test_the_start_point_does_not_matter():
    assert contour_distance(CIRCLE, CIRCLE[1:] + CIRCLE[:1]) == 0.0
    assert outcome(CIRCLE[2:] + CIRCLE[:2]).status == "pass"


def test_a_moved_point_fails():
    moved = [[1.0, 0.25], *CIRCLE[1:]]
    assert contour_distance(CIRCLE, moved) == 0.25
    assert outcome(moved).status == "fail"
    assert outcome(moved, tolerance=0.3).status == "pass"


def test_a_lost_point_an_invalid_side_or_no_contour_fails():
    assert outcome(CIRCLE[1:]).status == "fail"
    assert outcome(CIRCLE, valid=False).status == "fail"
    assert outcome(None).status == "fail"


def test_two_equal_contours_with_the_wrong_number_of_points_fail():
    assert outcome(CIRCLE, count=4).status == "pass"
    assert outcome(CIRCLE, count=5).issues == [
        "ref contour has 4 points, not 5",
        "rust contour has 4 points, not 5",
    ]
    assert outcome([], reference=[]).status == "fail"


def test_an_invalid_side_fails_even_if_both_programs_agree():
    tolerances = {"contour_abs": 1e-8, "contour_level_abs": 1e3, "contour_points": 4}
    invalid = run(CIRCLE, valid=False)
    assert compare(invalid, invalid, tolerances).issues == [
        "ref contour xMinosValid is false",
        "rust contour xMinosValid is false",
    ]


@pytest.mark.parametrize("value", [math.nan, math.inf])
@pytest.mark.parametrize("index", range(4))
def test_a_coordinate_that_is_not_finite_fails(value, index):
    broken = [list(point) for point in CIRCLE]
    broken[index][1] = value
    assert "rust contour has a coordinate that is not finite" in outcome(broken).issues
    assert outcome(broken, reference=broken).status == "fail"


def test_a_point_off_the_level_fails_even_if_both_programs_agree():
    # At x = 1 and y = -1.9 the objective is 0.01 / 0.0975, and the level is 1.
    point = [[1.0, -1.9]]
    assert math.isclose(level_miss(run(point)), 1.0 - 0.01 / 0.0975, rel_tol=1e-9)
    assert outcome(point, reference=point, count=1, level=0.9).status == "pass"
    assert outcome(point, reference=point, count=1, level=1e-5).status == "fail"
