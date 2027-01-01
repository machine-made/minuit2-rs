"""Opt-in analytical derivatives keep the original fit-parameter namespace."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from minuit2 import Minuit
from numpy.typing import NDArray


def test_unknown_data_count_does_not_prevent_a_fit() -> None:
    cost = Quadratic()
    cost.ndata = None
    fit = Minuit(cost, 1, 2).migrad()
    assert fit.fmin is not None
    assert fit.valid and np.isnan(fit.fmin.reduced_chi2)


def test_derivative_names_are_still_parameters() -> None:
    def cost(grad: float, g2: float, hessian: float) -> float:
        return (grad - 1) ** 2 + (g2 - 2) ** 2 + (hessian - 3) ** 2

    for fcn in (cost, lambda *p: cost(*p)):
        m = Minuit(fcn, grad=4, g2=5, hessian=6)
        assert list(m.values) == [4, 5, 6]
        m.migrad()
        assert m.valid and m.ngrad == m.ng2 == m.nhessian == 0
        # The numerical gradient limits the accuracy, not the rounding of the values.
        np.testing.assert_allclose(m.values, [1, 2, 3], rtol=0, atol=1e-6)


class Quadratic:
    ndata: int | None = 12
    has_grad: bool

    def __init__(self) -> None:
        self.calls: dict[str, int] = {"grad": 0, "g2": 0, "hessian": 0}

    def __call__(self, x: float, y: float) -> float:
        return x * x + x * y + 2 * y * y + 5

    def grad(self, x: float, y: float) -> NDArray[np.float64]:
        self.calls["grad"] += 1
        return np.array([2 * x + y, x + 4 * y])

    def g2(self, x: float, y: float) -> tuple[float, float]:
        self.calls["g2"] += 1
        return 2, 4

    def hessian(self, x: float, y: float) -> NDArray[np.float64]:
        self.calls["hessian"] += 1
        return np.array([[2.0, 1.0], [1.0, 4.0]])


@pytest.mark.parametrize("which", ("grad", "g2", "hessian"))
def test_explicit_callbacks_run_and_counts_reset(which: str) -> None:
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
    # The same single division in Rust and Python.
    assert m.fmin.reduced_chi2 == pytest.approx(m.fval / 10, rel=1e-15, abs=0)
    assert m.reset() is m
    assert m.ngrad == m.ng2 == m.nhessian == 0


def test_discovery_is_explicit_and_respects_availability() -> None:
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


def test_analytical_hesse_at_current_point_does_not_minimize() -> None:
    cost = Quadratic()
    m = Minuit(cost, x=1, y=2, grad=True, hessian=True)
    m.hesse()
    assert list(m.values) == [1, 2]
    assert m.fval == cost(1, 2)
    cov = m.covariance
    assert isinstance(cov, list)
    # Round-off of inverting a well-conditioned 2 x 2 matrix.
    inverse = 2 * np.linalg.inv([[2, 1], [1, 4]])
    np.testing.assert_allclose(cov, inverse, rtol=1e-12, atol=0)
    assert cov["x", "y"] == cov[0][1] == cov[0, 1]
    correlation = cov.correlation()["x", "y"]
    assert correlation == pytest.approx(-1 / np.sqrt(8), rel=1e-12, abs=0)


def test_hesse_preserves_external_indices() -> None:
    m = Minuit(Quadratic(), 0, 0, grad=True, hessian=True)
    m.fixed["x"] = True
    m.hesse()
    assert m.accurate
    assert m.covariance is not None
    # Round-off of one reciprocal, 2 / 4.
    assert m.covariance["y", "y"] == pytest.approx(0.5, rel=1e-12, abs=0)
    assert m.ndof == 11


def quartic_fit() -> Minuit:
    """Fit x^4 + x^2, whose second derivative 12 x^2 + 2 depends on the point."""
    m = Minuit(
        lambda x: x**4 + x**2,
        x=1,
        grad=lambda x: (4 * x**3 + 2 * x,),
        hessian=lambda x: ((12 * x**2 + 2,),),
    )
    return m.migrad().minos()


def test_hesse_uses_an_edited_point() -> None:
    m = quartic_fit()
    assert m.merrors
    m.values["x"] = 2
    m.hesse()
    assert m.values["x"] == 2 and m.fval == 20
    assert not m.merrors
    assert m.covariance is not None
    # 2 / (12 * 2^2 + 2), up to the round-off of one reciprocal.
    assert m.covariance["x", "x"] == pytest.approx(2 / 50, rel=1e-12, abs=0)


@pytest.mark.parametrize("change", ("errordef", "limits"))
def test_hesse_uses_edited_settings(change: str) -> None:
    m = quartic_fit()
    if change == "errordef":
        m.errordef = 0.5
    else:
        m.limits["x"] = (-3, None)
    m.hesse()
    assert not m.merrors


def test_hesse_without_an_edit_keeps_minos_errors() -> None:
    m = quartic_fit()
    value = m.values["x"]
    m.hesse()
    assert list(m.merrors) == ["x"] and m.values["x"] == value


def test_fmin_keeps_the_statistics_of_its_fit() -> None:
    cost = Quadratic()
    m = Minuit(cost, 1, 2, grad=True, hessian=True).migrad()
    fmin = m.fmin
    assert fmin is not None
    before = (fmin.ndof, fmin.ngrad, fmin.nhessian, fmin.nfcn, fmin.reduced_chi2)
    m.minos()
    m.fixed["x"] = True
    cost.ndata = 20
    fmin = m.fmin
    assert fmin is not None
    after = (fmin.ndof, fmin.ngrad, fmin.nhessian, fmin.nfcn, fmin.reduced_chi2)
    assert after == before
    assert before[0] == 10 and m.ndof == 19


def test_hesse_counts_the_free_parameters_of_its_result() -> None:
    m = Minuit(Quadratic(), 1, 2).migrad()
    m.fixed["x"] = True
    # Numerical Hesse refines the stored fit, in which both parameters are free.
    m.hesse()
    assert m.fmin is not None
    assert m.fmin.ndof == 10 and m.ndof == 11


@pytest.mark.parametrize("value", (np.nan, np.inf))
@pytest.mark.parametrize("migrad_first", (False, True))
def test_hesse_is_not_valid_without_a_finite_value(
    value: float, migrad_first: bool
) -> None:
    m = Minuit(
        lambda x: value,
        x=-1,
        grad=lambda x: (1 / x + 2 * x,),
        hessian=lambda x: ((2 - 1 / x**2,),),
    )
    if migrad_first:
        m.migrad()
    m.hesse()
    assert not m.valid and m.covariance is None


@pytest.mark.parametrize(
    "name, malformed",
    [("grad", (1,)), ("g2", (1,)), ("hessian", ((1, 2), (3,)))],
)
def test_shape_errors_are_reported(name: str, malformed: tuple[object, ...]) -> None:
    cost = Quadratic()
    callbacks: dict[str, Any] = {"grad": cost.grad, name: lambda x, y: malformed}
    m = Minuit(cost, 1, 2, **callbacks)
    with pytest.raises(ValueError, match=name):
        m.migrad()
    assert m.fmin is None


def test_callback_failure_escapes_once() -> None:
    def broken(x: float, y: float) -> tuple[float, float]:
        raise ArithmeticError("invalid derivative")

    m = Minuit(Quadratic(), 1, 2, grad=broken)
    with pytest.raises(ArithmeticError, match="invalid derivative"):
        m.migrad()
    assert m.fmin is None and m.ngrad == 1


def test_named_derivative_parameter_does_not_mask_another_callback() -> None:
    m = Minuit(lambda g2: g2**2, g2=1, grad=lambda g2: (2 * g2,))
    m.migrad()
    assert m.ngrad > 0 and m.ng2 == 0
    # The minimum is zero, so only an absolute limit has a meaning.
    assert m.valid and m.values["g2"] == pytest.approx(0, rel=0, abs=1e-6)
