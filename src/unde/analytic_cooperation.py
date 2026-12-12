"""Closed-form and exact results for three models: the independent cascade
with negative opinions (PM-102), the local public goods game (PM-305) and
tag-based cooperation (PM-273).  The functions are re-exported by
:mod:`unde.analytic`.

Each function says whether its result is a formula of the source or a
calculation made here.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "public_good_is_equilibrium", "public_good_specialist_order", "public_good_specialists_form_equilibrium",
    "signed_cascade_exact_spread", "signed_cascade_positive_probability",
    "signed_cascade_sure_spread", "tag_uniform_donation_rate",
]


# ------------------------------------------------- cascade with negative opinions
def signed_cascade_positive_probability(distance: float, quality: float) -> float:
    """Probability that a node ``distance`` steps from the nearest starting
    node ends positive when every activation attempt succeeds: q^(distance + 1).

    Source: Chen et al., Lemma 2.1.  A node that cannot be reached
    (``distance`` infinite) is never positive, also for q = 1."""
    if math.isinf(distance):
        return 0.0
    return float(quality ** (distance + 1.0))


def _distances(n: int, edges: Iterable[tuple[int, int]], start: Sequence[int]) -> NDArray[np.float64]:
    """Fewest edges from the nearest node of ``start`` to every node, following the edges' direction."""
    out: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        out[u].append(v)
    dist = np.full(n, math.inf)
    frontier = list(dict.fromkeys(start))
    dist[frontier] = 0.0
    step = 0.0
    while frontier:
        step += 1.0
        nxt = []
        for u in frontier:
            for v in out[u]:
                if math.isinf(dist[v]):
                    dist[v] = step
                    nxt.append(v)
        frontier = nxt
    return dist


def signed_cascade_sure_spread(n: int, edges: Iterable[tuple[int, int]], start: Sequence[int],
                               quality: float) -> dict[str, float]:
    """Expected numbers of positive and of activated nodes when every attempt
    succeeds, for directed ``edges`` (give both directions of an undirected link).

    Source: Chen et al., Lemma 2.1: the positive spread is the sum over the
    distances i of (number of nodes at distance i) x q^(i + 1).  The activated
    nodes are those that can be reached."""
    dist = _distances(n, edges, start)
    reached = np.isfinite(dist)
    return {"positive": float(np.sum(quality ** (dist[reached] + 1.0))), "active": float(reached.sum())}


def signed_cascade_exact_spread(n: int, edges: Sequence[tuple[int, int]], probabilities: Sequence[float],
                                start: Sequence[int], quality: float) -> dict[str, float]:
    """Exact expected numbers of positive and of activated nodes, by
    enumeration of all 2^m sets of edges that carry (m = number of edges).

    Source: Chen et al., Lemma 2.2: the average, over the random subgraphs in
    which each edge is kept with its probability, of the sum over nodes of
    q^(distance in the subgraph + 1).  Feasible for about 20 edges at most."""
    m = len(edges)
    if m > 22:
        raise ValueError("the enumeration is meant for graphs of at most 22 directed edges")
    positive = active = 0.0
    for kept in itertools.product((False, True), repeat=m):
        weight = 1.0
        for on, p in zip(kept, probabilities, strict=True):
            weight *= p if on else 1.0 - p
        if weight == 0.0:
            continue
        dist = _distances(n, [e for e, on in zip(edges, kept, strict=True) if on], start)
        reached = np.isfinite(dist)
        positive += weight * float(np.sum(quality ** (dist[reached] + 1.0)))
        active += weight * float(reached.sum())
    return {"positive": positive, "active": active}


# ------------------------------------------------------- local public goods
def public_good_specialist_order(substitutability: float = 1.0) -> int:
    """How many full contributors every other node needs as neighbours for a
    profile of full contributors and non-contributors to be an equilibrium:
    the smallest whole number that is at least 1 / substitutability.

    Source: Bramoullé and Kranton, Proposition 2 (Theorem 1 for
    substitutability 1, where the number is 1)."""
    if not 0.0 < substitutability <= 1.0:
        raise ValueError("substitutability must be greater than 0 and at most 1")
    return math.ceil(1.0 / substitutability - 1e-12)


def _neighbour_sets(n: int, links: Iterable[tuple[int, int]]) -> list[set[int]]:
    near: list[set[int]] = [set() for _ in range(n)]
    for u, v in links:
        if u != v:
            near[u].add(v)
            near[v].add(u)
    return near


def public_good_specialists_form_equilibrium(n: int, links: Iterable[tuple[int, int]],
                                             specialists: Iterable[int], order: int = 1) -> bool:
    """Whether the profile in which exactly ``specialists`` contribute the
    full amount is an equilibrium: no two of them are linked and every other
    node is linked to at least ``order`` of them (a maximal independent set
    of that order).

    Source: Bramoullé and Kranton, Theorem 1 (order 1) and Proposition 2;
    with order 2 and substitutability 1 the equilibrium is also stable
    (Theorem 2).  A pure graph test: it does not iterate best replies."""
    chosen = set(specialists)
    near = _neighbour_sets(n, links)
    if any(near[i] & chosen for i in chosen):
        return False
    return all(len(near[i] & chosen) >= order for i in range(n) if i not in chosen)


def public_good_is_equilibrium(n: int, links: Iterable[tuple[int, int]], levels: Sequence[float],
                               target: float = 1.0, substitutability: float = 1.0,
                               tolerance: float = 1e-12) -> bool:
    """Whether ``levels`` is a Nash equilibrium: every node with a positive
    level has exactly ``target`` available (its own level plus
    substitutability x its neighbours' total), and every node at 0 gets at
    least ``target`` from its neighbours.

    Source: Bramoullé and Kranton, Sec. 3.1 (and footnote 17 for
    substitutability below 1)."""
    near = _neighbour_sets(n, links)
    for i in range(n):
        got = substitutability * sum(levels[j] for j in near[i])
        if levels[i] < 0.0:
            return False
        if levels[i] > 0.0 and abs(levels[i] + got - target) > tolerance:
            return False
        if levels[i] == 0.0 and got < target - tolerance:
            return False
    return True


# ---------------------------------------------------------- tag-based donation
def tag_uniform_donation_rate(tolerance: float | None = None) -> float:
    """Probability that an agent donates to a random other when tags are
    independent and uniform on [0, 1].

    With a given ``tolerance`` T: the chance that two such tags differ by at
    most T, 1 - (1 - T)^2 for T <= 1 (1 above).  With ``None``: the average
    over a tolerance that is itself uniform on [0, 1], which is 2/3; this is
    the state in which the source's runs start ("the initial average donation
    rate is about 67%").  Own calculation."""
    if tolerance is None:
        return 2.0 / 3.0
    if tolerance < 0.0:
        raise ValueError("a tolerance is not negative")
    return 1.0 if tolerance >= 1.0 else float(1.0 - (1.0 - tolerance) ** 2)
