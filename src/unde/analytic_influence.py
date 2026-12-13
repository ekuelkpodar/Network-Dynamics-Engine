"""Exact results for the general threshold model (PM-017) and the triggering
model (PM-018) of Kempe, Kleinberg and Tardos.

Imported into :mod:`unde.analytic`; kept in a module of its own.  The two
exact distributions enumerate every outcome and are meant for small
networks (they refuse large ones).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "expected_spread",
    "general_cascade_probability",
    "general_threshold_distribution",
    "threshold_from_cascade",
    "threshold_function_value",
    "triggering_distribution",
]

#: largest network of the exact distributions, and the most outcomes they enumerate
EXACT_MAX_NODES = 16
EXACT_MAX_OUTCOMES = 2_000_000


def general_cascade_probability(f_without: float, f_with: float) -> float:
    """p_v(u, S) = (f_v(S + u) - f_v(S)) / (1 - f_v(S)): the probability that
    one more active neighbour u activates v, given that the neighbours in S
    have failed to (Kempe, Kleinberg and Tardos, Sec. 4, the conversion of a
    general threshold model into a general cascade model).  ``f_without`` is
    f_v(S) and ``f_with`` is f_v(S + u)."""
    if not 0.0 <= f_without <= f_with <= 1.0:
        raise ValueError("needs 0 <= f(S) <= f(S + u) <= 1")
    if f_without >= 1.0:
        raise ValueError("f(S) = 1: the node is already active for certain")
    return (f_with - f_without) / (1.0 - f_without)


def threshold_from_cascade(probabilities: Iterable[float]) -> float:
    """f_v(S) = 1 - prod_i (1 - p_v(u_i, S_{i-1})): the threshold function of
    a general cascade model, from the success probabilities of the neighbours
    of S in the order they try (same section, the converse conversion)."""
    miss = 1.0
    for p in probabilities:
        if not 0.0 <= p <= 1.0:
            raise ValueError("probabilities must lie in [0, 1]")
        miss *= 1.0 - p
    return 1.0 - miss


def threshold_function_value(function: str, values: Sequence[float], in_degree: int,
                             level: float = 1.0, levels: Sequence[float] = (0.0, 1.0)) -> float:
    """f_v(S) of the catalogue's general threshold model: ``values`` are the
    link values of the active in-neighbours S of a node with ``in_degree``
    in-neighbours.  ``linear``: their sum (the Linear Threshold Model);
    ``independent``: 1 - prod (1 - value) (the Independent Cascade Model in
    threshold form); ``any-neighbour``: ``level`` if S is not empty;
    ``all-neighbours``: 1 if S is every in-neighbour, else 0; ``by-count``:
    entry |S| of ``levels`` (its last entry for larger S)."""
    k = len(values)
    if k == 0:
        return 0.0
    if function == "linear":
        return min(float(sum(values)), 1.0)
    if function == "independent":
        return threshold_from_cascade(values)
    if function == "any-neighbour":
        return float(level)
    if function == "all-neighbours":
        return 1.0 if k == in_degree else 0.0
    if function == "by-count":
        return float(levels[min(k, len(levels) - 1)])
    raise ValueError(f"unknown threshold function {function!r}")


def _in_links(n: int, sources: Any, targets: Any, values: Any) -> list[list[tuple[int, float]]]:
    if n > EXACT_MAX_NODES:
        raise ValueError(f"the exact distribution enumerates every outcome: at most {EXACT_MAX_NODES} nodes")
    src = np.asarray(sources, np.int64).ravel()
    dst = np.asarray(targets, np.int64).ravel()
    val = np.broadcast_to(np.asarray(values, np.float64), src.shape)
    into: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, x in zip(src.tolist(), dst.tolist(), val.tolist(), strict=True):
        into[v].append((u, x))
    return into


def _per_node(value: Any, n: int) -> NDArray[np.float64]:
    return np.broadcast_to(np.asarray(value, np.float64), (n,))


def general_threshold_distribution(
    n: int, sources: Any, targets: Any, values: Any, function: str, start: Iterable[int],
    level: Any = 1.0, levels: Sequence[float] = (0.0, 1.0),
) -> dict[frozenset[int], float]:
    """The exact distribution of the final active set of the general
    threshold model on a small directed network, by the equivalent general
    cascade process of the source (Sec. 4): if the active set was ``A`` one
    round ago and is ``B`` now, an inactive node v becomes active with
    probability (f_v(B) - f_v(A)) / (1 - f_v(A)), independently of the other
    nodes.

    Links are given as ``sources[i] -> targets[i]`` with value ``values[i]``
    (one number for all links is allowed); ``function``, ``level`` (one
    number or one per node) and ``levels`` are those of
    :func:`threshold_function_value`.  Returns {final active set: probability}.
    """
    into = _in_links(n, sources, targets, values)
    lev = _per_node(level, n)

    def f(v: int, active: frozenset[int]) -> float:
        return threshold_function_value(function, [x for u, x in into[v] if u in active],
                                        len(into[v]), float(lev[v]), levels)

    first = frozenset(int(v) for v in start)
    final: dict[frozenset[int], float] = {}
    # (active one round ago, active now) -> probability
    pending: dict[tuple[frozenset[int], frozenset[int]], float] = {(frozenset(), first): 1.0}
    outcomes = 0
    while pending:
        (before, now), weight = pending.popitem()
        chances: list[tuple[int, float]] = []
        for v in range(n):
            if v in now:
                continue
            old, new = f(v, before), f(v, now)
            if new > old:
                chances.append((v, general_cascade_probability(old, new)))
        if not chances:
            final[now] = final.get(now, 0.0) + weight
            continue
        for picks in itertools.product((False, True), repeat=len(chances)):
            p = weight
            for (_, q), on in zip(chances, picks, strict=True):
                p *= q if on else 1.0 - q
            if p == 0.0:
                continue
            outcomes += 1
            if outcomes > EXACT_MAX_OUTCOMES:
                raise ValueError("too many outcomes to enumerate")
            added = frozenset(v for (v, _), on in zip(chances, picks, strict=True) if on)
            if not added:
                final[now] = final.get(now, 0.0) + p
            else:
                key = (now, now | added)
                pending[key] = pending.get(key, 0.0) + p
    return final


def triggering_distribution(
    n: int, sources: Any, targets: Any, values: Any, function: str, start: Iterable[int],
    level: Any = 1.0,
) -> dict[frozenset[int], float]:
    """The exact distribution of the final active set of the triggering model
    on a small directed network, by enumerating the triggering sets of all
    nodes and following the live links from the initial nodes (the source's
    live-edge view, Sec. 4 and the proofs of Theorems 2.2 and 2.5).

    ``function`` names the distribution of a node's triggering set:
    ``independent`` (each in-neighbour with its link value, independently:
    the Independent Cascade Model), ``at-most-one`` (one in-neighbour with
    its link value, nobody with the rest: the Linear Threshold Model, Claim
    2.6) or ``all-or-none`` (every in-neighbour with probability ``level``,
    else nobody: the Only-Listen-Once Model).  Returns {final active set:
    probability}.
    """
    into = _in_links(n, sources, targets, values)
    lev = _per_node(level, n)
    first = frozenset(int(v) for v in start)
    options: list[list[tuple[float, frozenset[int]]]] = []
    for v in range(n):
        links = into[v]
        if v in first or not links:
            options.append([(1.0, frozenset())])
            continue
        opts: list[tuple[float, frozenset[int]]] = []
        if function == "independent":
            for picks in itertools.product((False, True), repeat=len(links)):
                p = 1.0
                for (_, x), on in zip(links, picks, strict=True):
                    p *= x if on else 1.0 - x
                opts.append((p, frozenset(u for (u, _), on in zip(links, picks, strict=True) if on)))
        elif function == "at-most-one":
            total = sum(x for _, x in links)
            if total > 1.0 + 1e-9:
                raise ValueError("the link values into every node must sum to at most 1")
            opts = [(x, frozenset((u,))) for u, x in links]
            opts.append((max(1.0 - total, 0.0), frozenset()))
        elif function == "all-or-none":
            p = float(lev[v])
            opts = [(p, frozenset(u for u, _ in links)), (1.0 - p, frozenset())]
        else:
            raise ValueError(f"unknown triggering-set distribution {function!r}")
        options.append([o for o in opts if o[0] > 0.0])
    count = 1
    for opts in options:
        count *= len(opts)
        if count > EXACT_MAX_OUTCOMES:
            raise ValueError("too many outcomes to enumerate")
    final: dict[frozenset[int], float] = {}
    for combo in itertools.product(*options):
        p = 1.0
        for q, _ in combo:
            p *= q
        active = set(first)
        grew = True
        while grew:
            grew = False
            for v in range(n):
                if v not in active and not combo[v][1].isdisjoint(active):
                    active.add(v)
                    grew = True
        key = frozenset(active)
        final[key] = final.get(key, 0.0) + p
    return final


def expected_spread(distribution: dict[frozenset[int], float]) -> float:
    """The influence σ(A) of the source: the expected number of active nodes
    at the end, from a distribution over final active sets."""
    return float(sum(p * len(s) for s, p in distribution.items()))
