"""Python signature and array conventions used by the extension."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from inspect import Parameter, signature
from typing import Any, Optional, SupportsIndex, Union, overload

_Function = Callable[..., Any]
# True or False asks for the method of the objective or refuses it.
_Request = Union[_Function, bool, None]
_Resolved = tuple[
    Sequence[str],
    dict[str, Any],
    Optional[_Function],
    Optional[_Function],
    Optional[_Function],
]


def _names(fcn: _Function) -> list[str]:
    # iminuit cost objects expose names here because __call__ takes *args.
    parameters: object = getattr(fcn, "_parameters", None)
    if isinstance(parameters, dict) and parameters:
        return list(parameters)
    try:
        params = signature(fcn).parameters.values()
    except (TypeError, ValueError):
        return []
    return [
        p.name
        for p in params
        if p.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
    ]


def _callback(fcn: _Function, key: str, requested: _Request) -> _Function | None:
    if requested is False:
        return None
    if requested is None or requested is True:
        if getattr(fcn, "has_" + key, True):
            callback: object = getattr(fcn, key, None)
            if callable(callback):
                return callback
        if requested is True:
            raise ValueError(f"objective does not provide {key}")
        return None
    if not callable(requested):
        raise TypeError(f"{key} must be callable, True, False or None")
    return requested


def resolve(
    fcn: _Function, name: Sequence[str] | None, kwds: Mapping[str, Any] | None
) -> _Resolved:
    """Separate fit parameters from opt-in derivative keywords."""
    values = dict(kwds or {})
    names = _names(fcn) if name is None else name
    callbacks: list[_Function | None] = []
    for key in ("grad", "g2", "hessian"):
        if key in names or key not in values:
            callbacks.append(None)
            continue
        value = values[key]
        # With an opaque *args function, numeric keywords have always
        # defined the parameter order. Keep that fallback.
        if not names and not (
            value is None or isinstance(value, bool) or callable(value)
        ):
            callbacks.append(None)
            continue
        callbacks.append(_callback(fcn, key, values.pop(key)))
    grad, g2, hessian = callbacks
    if grad is None and (g2 is not None or hessian is not None):
        raise ValueError("g2 and hessian require grad")
    if name is None and not names:
        names = list(values)
    return names, values, grad, g2, hessian


class Covariance(list[list[float]]):
    """Keep nested list access and add named indexing for free parameters."""

    def __init__(self, rows: Iterable[list[float]], names: Iterable[str]) -> None:
        super().__init__(rows)
        self._indices: dict[str, int] = {name: i for i, name in enumerate(names)}

    def _index(self, key: SupportsIndex | str) -> SupportsIndex:
        return self._indices[key] if isinstance(key, str) else key

    @overload
    def __getitem__(self, key: SupportsIndex | str) -> list[float]: ...
    @overload
    def __getitem__(self, key: slice) -> list[list[float]]: ...
    @overload
    def __getitem__(
        self, key: tuple[SupportsIndex | str, SupportsIndex | str]
    ) -> float: ...
    def __getitem__(
        self,
        key: SupportsIndex
        | str
        | slice
        | tuple[SupportsIndex | str, SupportsIndex | str],
    ) -> float | list[float] | list[list[float]]:
        if isinstance(key, tuple):
            row, col = key
            return super().__getitem__(self._index(row))[self._index(col)]
        if isinstance(key, slice):
            return super().__getitem__(key)
        return super().__getitem__(self._index(key))

    def correlation(self) -> Covariance:
        """Divide each entry by the errors of its two parameters."""
        import numpy as np

        covariance = np.asarray(self, dtype=np.float64)
        scale = np.sqrt(np.diag(covariance))
        matrix = covariance / np.outer(scale, scale)
        return Covariance(matrix.tolist(), self._indices)
