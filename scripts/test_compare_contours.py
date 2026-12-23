"""Check that the ROOT comparison can fail on contour points."""

import math

from scripts.compare_ref_vs_rust import compare, contour_distance

CIRCLE = [[math.cos(0.5 * math.pi * k), math.sin(0.5 * math.pi * k)] for k in range(4)]


def outcome(points, tolerance=1e-8, valid=True):
    def run(contour):
        return {"valid": True, "fval": 0.0, "edm": 0.0, "nfcn": 9, "contour": contour}

    reference = {"points": CIRCLE, "xMinosValid": True, "yMinosValid": True}
    candidate = points and {"points": points, "xMinosValid": valid, "yMinosValid": True}
    return compare(run(reference), run(candidate), {"contour_abs": tolerance})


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
