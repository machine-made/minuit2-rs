"""Python signature and array conventions used by the extension."""

from inspect import Parameter, signature


def _names(fcn):
    # iminuit cost objects expose names here because __call__ takes *args.
    parameters = getattr(fcn, "_parameters", None)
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


def _callback(fcn, key, requested):
    if requested is False:
        return None
    if requested is None or requested is True:
        if getattr(fcn, "has_" + key, True):
            callback = getattr(fcn, key, None)
            if callable(callback):
                return callback
        if requested is True:
            raise ValueError(f"objective does not provide {key}")
        return None
    if not callable(requested):
        raise TypeError(f"{key} must be callable, True, False or None")
    return requested


def resolve(fcn, name, kwds):
    """Separate fit parameters from opt-in derivative keywords."""
    values = dict(kwds or {})
    names = _names(fcn) if name is None else name
    callbacks = []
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


class Covariance(list):
    """Keep nested list access and add named indexing for free parameters."""

    def __init__(self, rows, names):
        super().__init__(rows)
        self._indices = {name: i for i, name in enumerate(names)}

    def _index(self, key):
        return self._indices[key] if isinstance(key, str) else key

    def __getitem__(self, key):
        if isinstance(key, tuple):
            row, col = key
            return super().__getitem__(self._index(row))[self._index(col)]
        return super().__getitem__(self._index(key))

    def correlation(self):
        import numpy as np

        covariance = np.asarray(self)
        scale = np.sqrt(np.diag(covariance))
        matrix = covariance / np.outer(scale, scale)
        return Covariance(matrix.tolist(), self._indices)
