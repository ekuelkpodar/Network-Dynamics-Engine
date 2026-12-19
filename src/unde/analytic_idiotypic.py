"""Closed forms for the developing idiotypic network of R. J. De Boer
and A. S. Perelson, "Size and connectivity as emergent properties of a
developing immune network", J. theor. Biol. 149 (1991) 381-424.

Equation numbers are the paper's.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def activation(field: NDArray[np.float64] | float, onset: float,
               suppression: float) -> NDArray[np.float64]:
    """Eq. 1, the log bell-shaped dose-response function with a Hill
    coefficient of one:

        f(h) = h / (onset + h) * suppression / (suppression + h).

    It equals one half at either threshold, as the source requires.
    """
    value = np.asarray(field, dtype=np.float64)
    return np.asarray(value / (onset + value) * (suppression / (suppression + value)),
                      dtype=np.float64)


def best_field(onset: float, suppression: float) -> float:
    """The field of greatest stimulation, the geometric mean of the two
    thresholds; the source stimulates its two-clone networks there."""
    return float(np.sqrt(onset * suppression))


def virgin_cells(marrow: float, decay: float) -> float:
    """The virgin state the source gives, B_i = m / d_B, reached when
    there is no idiotypic stimulation at all."""
    if decay <= 0:
        raise ValueError("the cell decay rate must be positive")
    return float(marrow / decay)


def match_probability(length: int, threshold: int, chance: float = 0.5) -> float:
    """P(match): the chance that two random bit strings of ``length``
    have a complementary run of at least ``threshold`` adjacent
    positions, which is the chance of a success run of that length in
    ``length`` Bernoulli trials.

    The source takes this from Feller's approximation; computed here by
    the exact recursion over the length of the current run.
    """
    if threshold < 1 or length < 1:
        raise ValueError("the string length and the threshold are at least one")
    if threshold > length:
        return 0.0
    state = np.zeros(threshold, dtype=np.float64)
    state[0] = 1.0
    found = 0.0
    for _ in range(length):
        nxt = np.zeros(threshold, dtype=np.float64)
        nxt[0] = state.sum() * (1.0 - chance)
        nxt[1:] = state[:-1] * chance
        found += float(state[threshold - 1] * chance)
        state = nxt
    return float(found)


def expected_size(match: float, covered: float = 0.99) -> float:
    """The phenomenological estimate of the source, n = log(1 - S) /
    log(1 - P(match)), the number of clones whose shapes cover a
    fraction ``covered`` of shape space, which for small P(match) is
    about 4.6 / P(match)."""
    if not 0 < match < 1 or not 0 < covered < 1:
        raise ValueError("both the matching probability and the cover lie in (0, 1)")
    return float(np.log1p(-covered) / np.log1p(-match))


def expected_connectivity(size: int, match: float) -> float:
    """The connectivity a network of this size would have if its clones
    were spread at random through shape space: P(match) times the size.
    The source finds the real connectivity always below it."""
    return float(size * match)


def longest_run(left: NDArray[np.int_], right: NDArray[np.int_]) -> int:
    """The longest stretch of adjacent positions over which two aligned
    bit strings are complementary."""
    agree = np.asarray(left) != np.asarray(right)
    best = run = 0
    for bit in agree:
        run = run + 1 if bit else 0
        best = max(best, run)
    return int(best)


def affinity(left: NDArray[np.int_], right: NDArray[np.int_], threshold: int,
             low: float = 0.1, high: float = 1.0) -> float:
    """The matching rule: no interaction below ``threshold`` adjacent
    complementary positions, a low affinity at exactly that many, and a
    high affinity beyond."""
    run = longest_run(left, right)
    if run < threshold:
        return 0.0
    return low if run == threshold else high
