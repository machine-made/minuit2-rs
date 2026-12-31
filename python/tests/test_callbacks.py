"""Opt-in analytical derivatives keep the original fit-parameter namespace."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from minuit2 import Minuit


def test_unknown_data_count_does_not_prevent_a_fit():
    cost = Quadratic()
    cost.ndata = None
    fit = Minuit(cost, 1, 2).migrad()
    assert fit.fmin is not None
    assert fit.valid and np.isnan(fit.fmin.reduced_chi2)


def test_derivative_names_are_still_parameters():
    def cost(grad, g2, hessian):
        return (grad - 1) ** 2 + (g2 - 2) ** 2 + (hessian - 3) ** 2

    for fcn in (cost, lambda *p: cost(*p)):
        m = Minuit(fcn, grad=4, g2=5, hessian=6)
        assert list(m.values) == [4, 5, 6]
        m.migrad()
        assert m.valid and m.ngrad == m.ng2 == m.nhessian == 0
        np.testing.assert_allclose(m.values, [1, 2, 3], atol=1e-6)


class Quadratic:
    ndata: int | None = 12
    has_grad: bool

    def __init__(self):
        self.calls = {"grad": 0, "g2": 0, "hessian": 0}

    def __call__(self, x, y):
        return x * x + x * y + 2 * y * y + 5

    def grad(self, x, y):
        self.calls["grad"] += 1
        return np.array([2 * x + y, x + 4 * y])

    def g2(self, x, y):
        self.calls["g2"] += 1
        return 2, 4

    def hessian(self, x, y):
        self.calls["hessian"] += 1
        return np.array([[2, 1], [1, 4]])


@pytest.mark.parametrize("which", ("grad", "g2", "hessian"))
def test_explicit_callbacks_run_and_counts_reset(which):
    cost = Quadratic()
    callbacks: dict[str, Any] = {"grad": cost.grad, which: getattr(cost, which)}
    m = Minuit(cost, 1, 2, **callbacks)
    assert m.migrad(iterate=1, use_simplex=False) is m
    assert m.valid
    assert cost.calls[which] > 0
    for key, value in cost.calls.items():
        assert getattr(m, "n" + key) == getattr(m.fmin, "n" + key) == value
    assert m.ndof == 10
    assert m.fmin is not None and m.fval is not None
    assert m.fmin.reduced_chi2 == pytest.approx(m.fval / 10)
    assert m.reset() is m
    assert m.ngrad == m.ng2 == m.nhessian == 0


def test_discovery_is_explicit_and_respects_availability():
    cost = Quadratic()
    choices: tuple[dict[str, Any], ...] = ({}, {"grad": False})
    for options in choices:
        assert Minuit(cost, 1, 2, **options).migrad().ngrad == 0
    m = Minuit(cost, 1, 2, grad=True, g2=True, hessian=True).migrad()
    assert m.ngrad > 0 and m.nhessian > 0 and m.ng2 == 0
    cost.has_grad = False
    with pytest.raises(ValueError, match="grad"):
        Minuit(cost, 1, 2, grad=True)
    assert Minuit(cost, 1, 2, grad=None).migrad().ngrad == 0
    with pytest.raises(ValueError, match="grad"):
        Minuit(cost, 1, 2, hessian=cost.hessian)


def test_analytical_hesse_at_current_point_does_not_minimize():
    cost = Quadratic()
    m = Minuit(cost, x=1, y=2, grad=True, hessian=True)
    m.hesse()
    assert list(m.values) == [1, 2]
    assert m.fval == cost(1, 2)
    cov = m.covariance
    assert isinstance(cov, list)
    np.testing.assert_allclose(cov, 2 * np.linalg.inv([[2, 1], [1, 4]]))
    assert cov["x", "y"] == cov[0][1] == cov[0, 1]
    assert cov.correlation()["x", "y"] == pytest.approx(-1 / np.sqrt(8))


def test_hesse_preserves_external_indices():
    m = Minuit(Quadratic(), 0, 0, grad=True, hessian=True)
    m.fixed["x"] = True
    m.hesse()
    assert m.accurate
    assert m.covariance is not None
    assert m.covariance["y", "y"] == pytest.approx(0.5)
    assert m.ndof == 11


@pytest.mark.parametrize(
    "name, malformed",
    [("grad", (1,)), ("g2", (1,)), ("hessian", ((1, 2), (3,)))],
)
def test_shape_errors_are_reported(name, malformed):
    cost = Quadratic()
    callbacks: dict[str, Any] = {"grad": cost.grad, name: lambda x, y: malformed}
    m = Minuit(cost, 1, 2, **callbacks)
    with pytest.raises(ValueError, match=name):
        m.migrad()
    assert m.fmin is None


def test_callback_failure_escapes_once():
    def broken(x, y):
        raise ArithmeticError("invalid derivative")

    m = Minuit(Quadratic(), 1, 2, grad=broken)
    with pytest.raises(ArithmeticError, match="invalid derivative"):
        m.migrad()
    assert m.fmin is None and m.ngrad == 1


def test_named_derivative_parameter_does_not_mask_another_callback():
    m = Minuit(lambda g2: g2**2, g2=1, grad=lambda g2: (2 * g2,))
    m.migrad()
    assert m.ngrad > 0 and m.ng2 == 0
    assert m.valid and m.values["g2"] == pytest.approx(0, abs=1e-6)
