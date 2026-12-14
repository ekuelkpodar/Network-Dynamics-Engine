"""Results for random access to a shared channel (PM-281), belief
propagation on trees (PM-289) and backpressure scheduling (PM-157).  The
functions are re-exported by :mod:`unde.analytic`.

Each function says whether its result is a formula of the source, an exact
calculation, or a bound derived here from a statement of the source.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]

__all__ = ["aloha_capacity", "aloha_max_users", "aloha_traffic", "aloha_utilization",
           "backpressure_node_load", "belief_marginals_by_enumeration"]


def aloha_utilization(traffic: float) -> float:
    """Channel utilization r tau as a function of the channel traffic R tau:
    r tau = R tau exp(-2 R tau).  Eq. (2) of Abramson (1970); the source derives
    it by treating all packet starts (new and repeated) as a Poisson process,
    which it calls an approximation."""
    return float(traffic) * math.exp(-2.0 * float(traffic))


def aloha_capacity() -> float:
    """The largest channel utilization, 1/(2e) = 0.1839..., reached at channel
    traffic 1/2 (the maximum of Eq. (2) of Abramson 1970; the source prints the
    value as 0.186)."""
    return 1.0 / (2.0 * math.e)


def aloha_max_users(message_rate: float, packet_duration: float) -> float:
    """The largest number of active users the channel supports,
    k_max = 1 / (2 e lambda tau) (Abramson 1970, the formula above its Eq. (3);
    324 for lambda = 1/60 per second and tau = 34 milliseconds)."""
    if not (message_rate > 0.0 and packet_duration > 0.0):
        raise ValueError("message_rate and packet_duration must be greater than 0")
    return 1.0 / (2.0 * math.e * float(message_rate) * float(packet_duration))


def aloha_traffic(utilization: float) -> float:
    """The smaller channel traffic G that solves utilization = G exp(-2 G)
    (the stable branch of Eq. (2) of Abramson 1970), by bisection.  Raises
    ``ValueError`` above the capacity 1/(2e), where no solution exists."""
    s = float(utilization)
    if s < 0.0:
        raise ValueError("utilization must not be negative")
    if s > aloha_capacity():
        raise ValueError("no channel traffic gives a utilization above 1/(2e)")
    lo, hi = 0.0, 0.5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if aloha_utilization(mid) < s:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def belief_marginals_by_enumeration(parent: Any, matrices: Any, prior: Any, evidence: Any) -> Floats:
    """Exact posterior probabilities of every variable of a tree, by summing
    the joint distribution over all combinations of values (the textbook
    definition; cost (values)^(nodes), so for small trees only).

    ``parent[b]`` is the parent of node b (-1 for the root); ``matrices[b]``
    the matrix of the link into b, entry [i, j] = P(b = i | parent = j);
    ``prior`` the probabilities of the root; ``evidence`` one non-negative
    vector per node (all ones for no evidence), the likelihood of what was
    observed given each value of that node.  Returns one row per node.
    """
    par = np.asarray(parent, np.int64)
    m = np.asarray(matrices, np.float64)
    p0 = np.asarray(prior, np.float64)
    ev = np.asarray(evidence, np.float64)
    n, k = par.size, p0.size
    if k**n > 5_000_000:
        raise ValueError("too many combinations to enumerate")
    out = np.zeros((n, k))
    for values in itertools.product(range(k), repeat=n):
        weight = 1.0
        for b in range(n):
            weight *= (p0[values[b]] if par[b] < 0 else m[b, values[b], values[par[b]]]) * ev[b, values[b]]
        for b in range(n):
            out[b, values[b]] += weight
    total = out.sum(axis=1, keepdims=True)
    result: Floats = np.divide(out, total, out=np.zeros_like(out), where=total > 0.0)
    return result


def backpressure_node_load(n_sources: int, arrival_rate: float, service_probability: float) -> float:
    """Share of the slots that the destination node must spend receiving, for
    one destination and the constraint 'matching': (number of source nodes x
    arrival rate) / service probability.

    Derived here from Theorem 3.2 of Tassiulas and Ephremides (1992): arrival
    rates can be handled only if the link flows, divided by the service
    probabilities, lie in the convex hull of the allowed link sets; in a
    matching every node belongs to at most one link, so the flows over the
    links at one node, divided by the service probability, add up to at most
    1.  All packets enter the destination, so a value above 1 means that no
    schedule can keep the queues bounded.  A value below 1 does not prove
    that one can: other nodes may be tighter bottlenecks.
    """
    if not service_probability > 0.0:
        raise ValueError("service_probability must be greater than 0")
    return float(n_sources) * float(arrival_rate) / float(service_probability)
