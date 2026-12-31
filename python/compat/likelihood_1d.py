"""Fit the same 1D normal sample with iminuit and the Rust binding.

Adapted from test_UnbinnedNLL and test_BinnedNLL in iminuit v2.34.0.
Both fits use the original iminuit cost objects. Parameter names, steps
and limits are explicit so this also works with numerical gradients.
"""

from __future__ import annotations

from math import erf

import numpy as np
from iminuit import Minuit as Reference
from iminuit.cost import BinnedNLL, UnbinnedNLL
from minuit2 import Minuit as Rust
from numpy.testing import assert_allclose
from numpy.typing import NDArray


def log_density(x: NDArray[np.float64], mu: float, sigma: float) -> NDArray[np.float64]:
    residual = (x - mu) / sigma
    return -0.5 * (np.log(2 * np.pi) + residual**2) - np.log(sigma)


def density(x: NDArray[np.float64], mu: float, sigma: float) -> NDArray[np.float64]:
    return np.exp(log_density(x, mu, sigma))


def cumulative(x: NDArray[np.float64], mu: float, sigma: float) -> NDArray[np.float64]:
    return 0.5 * (1 + np.vectorize(erf)((x - mu) / (np.sqrt(2) * sigma)))


def compare(
    sample: NDArray[np.float64], cost: BinnedNLL | UnbinnedNLL, label: str
) -> None:
    names = ("mu", "sigma")
    estimate = (sample.mean(), sample.std(ddof=1))
    results = []
    for backend, implementation in ((Reference, "iminuit"), (Rust, "Rust")):
        fit = backend(cost, 0.0, 1.0, name=names)
        fit.errors["mu"] = 0.1
        fit.errors["sigma"] = 0.01
        fit.limits["sigma"] = (0.0, None)
        # These costs use -2 log L, so both fits must use Up = 1.
        # Zero tolerance: Up is stored, not computed.
        assert_allclose(cost.errordef, 1.0, rtol=0, atol=0)
        assert_allclose(fit.errordef, 1.0, rtol=0, atol=0)
        fit.migrad()
        assert fit.valid and fit.covariance is not None and fit.fval is not None
        point = np.array([fit.values[name] for name in names])
        errors = np.array([fit.errors[name] for name in names])
        covariance = np.asarray(fit.covariance)
        # Keep the statistical checks from the tagged tests.
        if isinstance(cost, BinnedNLL):
            assert_allclose(point, estimate, rtol=0.15)
            assert_allclose(fit.fval / (cost.ndata - len(names)), 1, atol=0.15)
        else:
            assert_allclose(point, estimate, atol=1e-3)
        assert_allclose(errors[0], len(sample) ** -0.5, rtol=0.05)
        assert np.linalg.eigvalsh(covariance).min() > 0.0
        results.append((point, errors, covariance, fit.fval, fit.nfcn))
        print(
            f"{label} {implementation} values={point} errors={errors} "
            f"fval={fit.fval:.12g} nfcn={fit.nfcn}\n{covariance}"
        )
    reference, rust = results
    # Round the pre-change absolute maxima up to the next power of ten.
    # The local numerical comparison is stricter than the statistical tests.
    limits = {
        "values": 1e-10,
        "errors": 1e-9,
        "covariance": 1e-10,
        "fval": 1e-12,
        "nfcn": 0,
    }
    for (field, limit), a, b in zip(limits.items(), reference, rust):
        print(f"  {field} maximum absolute difference {np.max(np.abs(a - b)):.10g}")
        assert_allclose(a, b, rtol=0, atol=limit, equal_nan=False, err_msg=field)


def main() -> None:
    sample = np.random.default_rng(1).normal(size=1000)
    counts, edges = np.histogram(sample, bins=50, range=(-3, 3))
    assert (counts == 0).any()
    compare(sample, UnbinnedNLL(sample, density), "density")
    compare(sample, UnbinnedNLL(sample, log_density, log=True), "log density")
    compare(sample, BinnedNLL(counts, edges, cumulative), "histogram")


if __name__ == "__main__":
    main()
