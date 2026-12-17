"""Exact results for the knowledge barter model (PM-262).  The functions are
re-exported by :mod:`unde.analytic`.

Source: Cowan and Jonard, 'Network structure and the diffusion of knowledge'
(MERIT research memorandum dated 29 July 1999; the working-paper version
of Journal of Economic Dynamics and Control 28, 1557 (2004)).  Each function
names the statement of the source it implements, or says that it is a
consequence of the rule derived here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

__all__ = [
    "barter_activation_probability", "barter_activations_per_link", "barter_dominance_counts",
    "barter_equal_trade", "barter_expert_count", "barter_knowledge_ceiling",
]


def _pair(v_i: Any, v_j: Any) -> tuple[Floats, Floats]:
    a, b = np.asarray(v_i, np.float64), np.asarray(v_j, np.float64)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("the two knowledge vectors must be lists of the same length")
    return a, b


def barter_dominance_counts(v_i: Any, v_j: Any) -> tuple[int, int]:
    """(n(i, j), n(j, i)): the number of categories in which i is strictly ahead
    of j, and j of i (Sec. 3.2).  A trade takes place if and only if the product
    of the two is not 0 (Eq. 3); each side then gains in min(n(i, j), n(j, i))
    categories."""
    a, b = _pair(v_i, v_j)
    return int(np.count_nonzero(a > b)), int(np.count_nonzero(b > a))


def barter_equal_trade(v_i: Any, v_j: Any, alpha: float) -> tuple[Floats, Floats]:
    """The two knowledge vectors after a meeting in which every possible trade is
    made: in each category the agent behind gains the share ``alpha`` of the
    difference, V + alpha (V' - V) (Sec. 3.2).

    Holds when n(i, j) = n(j, i), the case without a random choice of
    categories (the source's footnote 10 is such a case); when the two counts
    are both 0 or one of them is 0 nothing changes.  Raises otherwise.
    """
    a, b = _pair(v_i, v_j)
    n_ij, n_ji = barter_dominance_counts(a, b)
    if n_ij * n_ji == 0:
        return a.copy(), b.copy()
    if n_ij != n_ji:
        raise ValueError("the two agents are ahead in different numbers of categories: which "
                         "categories are traded is then random")
    return (np.where(b > a, a + alpha * (b - a), a), np.where(a > b, b + alpha * (a - b), b))


def barter_activation_probability(degree_i: int, degree_j: int, n_agents: int) -> float:
    """Probability that one meeting activates a given link between agents of
    degrees ``degree_i`` and ``degree_j``: (1/N) (1/k_i + 1/k_j).

    A consequence of the meeting rule of Sec. 4 (a random agent, then a random
    one of its links): the link is reached from either end.  Exact.
    """
    if degree_i < 1 or degree_j < 1 or n_agents < 2:
        raise ValueError("both agents need at least one link")
    return (1.0 / degree_i + 1.0 / degree_j) / n_agents


def barter_activations_per_link(meetings: float, links: int, n_agents: int | None = None,
                                agents_with_links: int | None = None) -> float:
    """Mean number of times a link is activated in ``meetings`` meetings:
    meetings / links when every agent has a link (the source's '20 activations
    per link' for 50,000 meetings and 2,500 links, Sec. 4).

    The sum of :func:`barter_activation_probability` over all links is the
    share of agents that have a link, so with isolated agents the mean is
    smaller by that share.  Exact.
    """
    if links < 1:
        raise ValueError("needs at least one link")
    share = 1.0
    if n_agents is not None and agents_with_links is not None:
        share = agents_with_links / n_agents
    return float(meetings) * share / links


def barter_knowledge_ceiling(initial: Any) -> float:
    """Upper bound of the mean knowledge level at any later time: the mean over
    categories of the highest initial level in the category.

    A consequence of the rule: a gain moves a level part of the way towards a
    higher level of the same category, so no level ever exceeds the category's
    initial maximum, and no level ever falls.  Exact; reached only if every
    agent ends at the maximum of every category.
    """
    v = np.asarray(initial, np.float64)
    if v.ndim != 2 or v.size == 0:
        raise ValueError("initial knowledge must be a table: one row per agent, one column per category")
    return float(v.max(axis=0).mean())


def barter_expert_count(share: float, n_agents: int) -> int:
    """Number of experts among ``n_agents`` agents: the share, rounded to the
    nearest whole number (the source has 25 experts among 500 agents, 5%)."""
    return int(np.floor(share * n_agents + 0.5))
