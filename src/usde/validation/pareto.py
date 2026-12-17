"""Pareto front of (error, complexity) pairs.

An equation is on the front if no other equation is at least as accurate *and* at
least as simple, and strictly better in one of the two. The front is what a
modeller chooses from: every point off it is beaten on both counts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def pareto_front(points: Sequence[tuple[float, float]]) -> list[int]:
    """Indices of the non-dominated points, minimising both coordinates.

    Points with a non-finite error are never on the front. Exact duplicates are
    resolved deterministically: of several identical ``(error, complexity)`` pairs only
    the one with the smallest index is kept. The result is sorted by complexity, then
    error, then index.
    """
    items = [(float(e), float(c), i) for i, (e, c) in enumerate(points) if math.isfinite(float(e))]
    items.sort(key=lambda t: (t[1], t[0], t[2]))
    front: list[int] = []
    best_err = math.inf
    for err, _c, i in items:
        # sorted by complexity: a point is kept only if it is strictly more accurate than
        # every simpler-or-equal point already seen
        if err < best_err:
            front.append(i)
            best_err = err
    return front
