"""Analytic results for the self-organizing map of PM-346
(T. Kohonen, Biological Cybernetics 43 (1982) 59-69).

The source proves no formula for the map; what can be written down is
the resonator response its frequency experiment uses, the update of
Eq. 3, and the measures of order the pictures are read by.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Floats = Sequence[float] | NDArray[np.float64]


def resonator_response(frequency: float, resonant: Floats, quality: float) -> NDArray[np.float64]:
    """Amplitude of second-order resonators of quality ``quality`` at ``frequency``.

    Simulation 4 feeds the array from a bank of second-order filters of
    quality factor 2.5 but does not write their response down; this is
    the standard amplitude of a second-order resonator,
    1 / sqrt((1 - (f/f_r)^2)^2 + (f / (Q f_r))^2).
    """
    if quality <= 0:
        raise ValueError("the quality factor must be positive")
    peaks = np.asarray(resonant, dtype=np.float64)
    if np.any(peaks <= 0):
        raise ValueError("the resonant frequencies must be positive")
    ratio = frequency / peaks
    return np.asarray(1.0 / np.sqrt((1.0 - ratio ** 2) ** 2 + (ratio / quality) ** 2),
                      dtype=np.float64)


def som_update(weights: Floats, signal: Floats, gain: float) -> NDArray[np.float64]:
    """One application of Eq. 3: rotate the weights towards the signal.

    The weight vector keeps its length, since the sum is normalised, so
    the update only turns it; a larger gain turns it further.
    """
    if gain < 0:
        raise ValueError("the gain must not be negative")
    w = np.asarray(weights, dtype=np.float64)
    x = np.asarray(signal, dtype=np.float64)
    moved = w + gain * x
    norm = float(np.linalg.norm(moved))
    if norm == 0:
        raise ValueError("the update left the weight vector at the origin")
    return np.asarray(moved / norm, dtype=np.float64)


def som_gain(gain: float, step: int) -> float:
    """The gain at step t, taken proportional to 1/t as Simulation 1 does."""
    if step < 0:
        raise ValueError("the step must not be negative")
    return gain / (1.0 + step)


def monotone_runs(values: Floats) -> int:
    """Number of places where a sequence turns back on itself.

    Zero means the preferences run in order along the array, which is
    what Table 1 shows apart from its one disordered unit.
    """
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 3:
        return 0
    steps = np.sign(np.diff(v))
    steps = steps[steps != 0]
    return int(np.count_nonzero(np.diff(steps) != 0))


def order_measure(values: Floats) -> float:
    """Rank correlation between position in the array and preference.

    A map ordered from one end to the other gives 1 or -1, since the
    source's maps may run either way; a disordered one gives nearly 0.
    """
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n < 2:
        raise ValueError("an order needs at least two units")
    ranks = np.argsort(np.argsort(v)).astype(np.float64)
    positions = np.arange(n, dtype=np.float64)
    return float(np.corrcoef(positions, ranks)[0, 1])
