"""Takens delay embedding of one observed variable.

When only one variable ``x`` of a higher-dimensional system is observed, the delay
vector ``(x(t), x(t - L dt), ..., x(t - (d - 1) L dt))`` can stand in for the unobserved
state (Takens 1981, for generic systems and enough dimensions). The delayed copies
are new "states" named ``<x>_lag<k*L>``; the first ``(d - 1) L`` rows, which have no full
delay vector, are dropped. The grid must be uniform (a delay is a number of rows).
A model found in delay coordinates is a model of these coordinates, not of the
original, unobserved states.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def delay_names(name: str, dimension: int, lag: int) -> list[str]:
    """State names of the embedding: ``name`` and ``name_lag<k*lag>`` for k = 1 .. dimension-1."""
    return [name] + [f"{name}_lag{k * lag}" for k in range(1, dimension)]


def delay_embed(t: FloatArray, x: FloatArray, dimension: int, lag: int) -> tuple[FloatArray, FloatArray]:
    """Times and the ``(n - (d-1) L, d)`` matrix of delay coordinates of ``x``."""
    if dimension < 2 or lag < 1:
        raise ValueError("an embedding needs dimension >= 2 and lag >= 1")
    span = (dimension - 1) * lag
    n = x.size
    if n - span < 10:
        raise ValueError(f"{n} samples are too few for an embedding of dimension {dimension} and lag {lag}")
    cols = [x[span - k * lag: n - k * lag] for k in range(dimension)]
    return t[span:].copy(), np.column_stack(cols)


__all__ = ["delay_embed", "delay_names"]
