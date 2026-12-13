"""Closed forms for the power dispatch cascade (PM-081; equation, table and
section numbers of Carreras, Lynch, Dobson, Newman, Chaos 12, 985 (2002)).
:mod:`unde.analytic` re-exports the functions.
"""

from __future__ import annotations

__all__ = ["dispatch_shed_at_generation_limit", "dispatch_tree_line_flow",
           "dispatch_tree_line_flow_as_printed", "dispatch_tree_line_limit_level"]


def dispatch_shed_at_generation_limit(level: float) -> float:
    """Share of the demand that cannot be served when the demand is ``level``
    times the total generation limit and no line limits the dispatch:
    0 up to level 1 and 1 - 1/level above (the source's first transition,
    Sec. IV and Fig. 5)."""
    if not level > 0:
        raise ValueError("the demand level must be greater than 0")
    return max(0.0, 1.0 - 1.0 / level)


def _tree_loads(generations: int) -> int:
    if generations < 4:
        raise ValueError("the source's tree networks have at least 4 generations")
    return 3 * (1 << generations) - 14


def dispatch_tree_line_flow(generations: int, k: int, total_demand: float) -> float:
    """Power flow on a line that joins generation k - 1 to generation k
    (k >= 4, outside the ring of generators) of the source's tree network with
    equal loads, while all demand is served: the demand of the
    2**(generations - k + 1) - 1 load nodes that the line feeds,

        F = (2**(n - k + 1) - 1) / (3 * 2**n - 14) * P_D.

    This is exact (a tree leaves the power no other way).  The source's
    Eq. (4) agrees with it for k = 4 only; see
    :func:`dispatch_tree_line_flow_as_printed`.
    """
    loads = _tree_loads(generations)
    if not 4 <= k <= generations:
        raise ValueError("k must lie between 4 and the number of generations")
    return ((1 << (generations - k + 1)) - 1) / loads * total_demand


def dispatch_tree_line_flow_as_printed(generations: int, k: int, total_demand: float) -> float:
    """The source's Eq. (4) as printed,

        F = 2 (2**(n - 3) - 1) / (2**(k - 3) (3 * 2**n - 14)) * P_D,

    which halves the flow from one generation to the next.  It equals the
    exact flow for k = 4 and exceeds it for k > 4 (by 87.5% on the outermost
    lines of the 382-node network)."""
    loads = _tree_loads(generations)
    if not 4 <= k <= generations:
        raise ValueError("k must lie between 4 and the number of generations")
    return 2.0 * ((1 << (generations - 3)) - 1) / ((1 << (k - 3)) * loads) * total_demand


def dispatch_tree_line_limit_level(generations: int = 7, margin: float = 0.01) -> float:
    """Demand, as a multiple of the total generation limit, at which the first
    line outside the ring of generators of the source's tree network (data of
    Table I, equal loads) counts as overloaded, that is, carries
    (1 - margin) of its limit when the load nodes it feeds are served in
    full.  For the 382-node network: 1.431 with the source's margin of 1%
    and 1.445 with margin 0 (the source reports 1.45).
    """
    from .engines.e7_dispatch import TREE_GENERATOR_LIMIT, TREE_LINE_LIMIT

    loads = _tree_loads(generations)
    if generations > len(TREE_LINE_LIMIT):
        raise ValueError(f"the source's table covers up to {len(TREE_LINE_LIMIT)} generations")
    if not 0.0 <= margin < 1.0:
        raise ValueError("the margin must be at least 0 and below 1")
    per_load = min(TREE_LINE_LIMIT[k - 1] / ((1 << (generations - k + 1)) - 1)
                   for k in range(4, generations + 1))
    return (1.0 - margin) * per_load * loads / (12 * TREE_GENERATOR_LIMIT)
