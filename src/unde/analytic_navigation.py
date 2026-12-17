"""Exact results for greedy navigation (PM-158), headway control of buses
(PM-279) and diffusion with a source and a leak (PM-147).

Greedy navigation (Kleinberg 2000).  Fig. 1b: any decentralised algorithm
needs an expected delivery time of at least c n^b on an n x n lattice, with
b = (2 - a)/3 for a < 2 and b = (a - 2)/(a - 1) for a > 2
(:func:`greedy_lower_bound_exponent`).  On a small lattice the expected
delivery time of the greedy rule follows from the rule itself, node by node
in order of distance to the target (:func:`greedy_delivery_time_exact`).

Headway control (Daganzo 2008/2009).  With kernel f (f_0 the weight a bus
keeps on its own deviation, f_j the weight on the bus j runs ahead) and
f|j its j-fold convolution with itself, noise of variance sigma^2 that is
independent between buses and segments gives, far from the first bus,

    var(deviation after s segments) / sigma^2 = sum_{j<s} sum_m (f_m|j)^2      (Eq. 13)
    var(headway after s segments) / sigma^2 = sum_{j<s} sum_m (f_m|j - f_(m-1)|j)^2   (Eq. 16)

(:func:`headway_deviation_variance`, :func:`headway_variance`).  The second
series converges (Proposition 2).  Its limit is not given in the source; it
follows from the transfer function of the recursion: a disturbance of wave
number t along the line of buses is multiplied by F(t) = sum_j f_j e^(-ijt)
per segment and fed by noise of spectral density |1 - e^(-it)|^2 sigma^2, so

    limit = (1 / 2 pi) * integral of |1 - e^(-it)|^2 / (1 - |F(t)|^2) dt

(:func:`headway_variance_limit`).  For the kernel (1 - a, a) the integrand is
the constant 1 / (a (1 - a)): the limit is exactly the bound that the source
reports from simulations (its second Eq. 17).

Diffusion with a source and a leak (Vandin, Upfal, Raphael 2011, Sec. 2.2).
df/dt = -(L + g I) f + b_s from f = 0 has the steady state (L + g I)^-1 b_s
and, with L = V diag(l) V^T, the time course
f(t) = V diag((1 - e^(-(l + g) t)) / (l + g)) V^T b_s
(:func:`pumped_diffusion_amounts`).  Summing the equation over the nodes gives
d(total)/dt = 1 - g total, so the total is (1 - e^(-g t)) / g on every network
(:func:`pumped_diffusion_total`).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]

__all__ = [
    "greedy_delivery_time_exact",
    "greedy_lower_bound_exponent",
    "headway_deviation_variance",
    "headway_kernel",
    "headway_recommended_slack",
    "headway_sd_fit",
    "headway_variance",
    "headway_variance_limit",
    "pumped_diffusion_amounts",
    "pumped_diffusion_complete_graph",
    "pumped_diffusion_influence",
    "pumped_diffusion_star",
    "pumped_diffusion_total",
    "schedule_deviation_amplification",
]


# ------------------------------------------------------------ greedy navigation
def greedy_lower_bound_exponent(exponent: float) -> float:
    """The exponent b of Kleinberg's lower bound T >= c n^b on the expected
    delivery time of any decentralised algorithm (Fig. 1b): (2 - a)/3 for
    0 <= a < 2, (a - 2)/(a - 1) for a > 2, and 0 at a = 2, where the greedy
    rule delivers in a time proportional to (log n)^2."""
    a = float(exponent)
    if a < 0.0:
        raise ValueError("the clustering exponent is 0 or more")
    if a < 2.0:
        return (2.0 - a) / 3.0
    return (a - 2.0) / (a - 1.0)


def _lattice_tables(shape: tuple[int, int], periodic: bool) -> tuple[NDArray[np.int64], list[list[int]]]:
    """All lattice distances and, per node, the far ends of its lattice links."""
    s0, s1 = int(shape[0]), int(shape[1])
    n = s0 * s1
    x, y = np.arange(n) % s0, np.arange(n) // s0
    dx = np.abs(x[:, None] - x[None, :])
    dy = np.abs(y[:, None] - y[None, :])
    if periodic:
        dx, dy = np.minimum(dx, s0 - dx), np.minimum(dy, s1 - dy)
    dist = (dx + dy).astype(np.int64)
    links = [[int(v) for v in np.flatnonzero(dist[u] == 1)] for u in range(n)]
    return dist, links


def greedy_delivery_time_exact(shape: tuple[int, int], periodic: bool, exponent: float,
                               contacts: int = 1) -> Floats:
    """Expected number of steps of the greedy rule for every (source, target)
    pair of a small lattice: entry [u, t] for a message from u to t.

    Every node has ``contacts`` long-range contacts, each node v != u with
    probability proportional to (lattice distance)^-exponent; the holder passes
    the message across the connection whose far end is closest to the target,
    uniformly among equally close connections (a lattice link and a contact
    that lead to the same node count as two connections).  Computed by going
    through all possible contacts of every node, so only for small lattices
    (the work is (number of nodes)^(contacts + 2))."""
    dist, links = _lattice_tables(shape, periodic)
    n = dist.shape[0]
    q = int(contacts)
    if q < 0 or n ** (q + 2) > 50_000_000:
        raise ValueError("too large to go through all contacts: use a smaller lattice or fewer contacts")
    with np.errstate(divide="ignore"):
        weight = np.where(dist > 0, dist.astype(np.float64) ** (-float(exponent)), 0.0)
    prob = weight / weight.sum(axis=1, keepdims=True)
    out = np.zeros((n, n))
    for t in range(n):
        d = dist[:, t]
        e = np.zeros(n)
        for u in np.argsort(d, kind="stable"):
            if d[u] == 0:
                continue
            others = [v for v in range(n) if v != u]
            total = 0.0
            for drawn in itertools.product(others, repeat=q):
                p = 1.0
                for v in drawn:
                    p *= prob[u, v]
                ends = links[u] + list(drawn)
                best = min(d[v] for v in ends)
                tied = [v for v in ends if d[v] == best]
                total += p * sum(e[v] for v in tied) / len(tied)
            e[u] = 1.0 + total
        out[:, t] = e
    return out


# ------------------------------------------------------------- headway control
def headway_kernel(control: str, gain: float, attraction: float) -> Floats:
    """The kernel (f_0, f_1) of one segment: (1 - a, a) with headway control
    of gain a (Eq. 8 of the source), (1 + b, -b) without control and with the
    attraction parameter b (Eq. 5 written for the deviations)."""
    if control == "headway":
        return np.array([1.0 - float(gain), float(gain)])
    if control == "none":
        return np.array([1.0 + float(attraction), -float(attraction)])
    raise ValueError(f"unknown control {control!r}; one of 'headway', 'none'")


def _powers(kernel: Any, segments: int) -> list[Floats]:
    f = np.asarray(kernel, np.float64)
    out = [np.array([1.0])]
    for _ in range(int(segments) - 1):
        out.append(np.convolve(out[-1], f))
    return out


def headway_deviation_variance(kernel: Any, segments: int, run: int | None = None) -> float:
    """var(deviation from the schedule after ``segments`` segments) / sigma^2
    for independent noise of equal variance (Eq. 13 of the source; its s + 1
    is ``segments``).  ``run``: the bus run n >= 1 (run 0 keeps its schedule,
    so only the noise of runs 1 to n counts); ``None`` for a run far behind
    the first."""
    if segments < 1:
        return 0.0
    stop = None if run is None else int(run)
    return float(sum(float((p[:stop] ** 2).sum()) for p in _powers(kernel, segments)))


def headway_variance(kernel: Any, segments: int, run: int | None = None) -> float:
    """var(headway after ``segments`` segments) / sigma^2 (Eq. 16 of the
    source).  ``run`` as in :func:`headway_deviation_variance`; the headway of
    run 1 is measured against run 0, which keeps its schedule."""
    if segments < 1:
        return 0.0
    stop = None if run is None else int(run)
    total = 0.0
    for p in _powers(kernel, segments):
        diff = np.diff(np.concatenate([[0.0], p, [0.0]]))
        total += float((diff[:stop] ** 2).sum())
    return total


def headway_variance_limit(kernel: Any, points: int = 20001) -> float:
    """The limit of :func:`headway_variance` for many segments, far behind
    the first bus (see the module docstring); 1 / (a (1 - a)) for the kernel
    (1 - a, a).  Needs a kernel of non-negative weights that add up to 1 with
    weight on at least two entries; infinite otherwise."""
    f = np.asarray(kernel, np.float64)
    if f.min() < 0.0 or abs(float(f.sum()) - 1.0) > 1e-12 or np.count_nonzero(f) < 2:
        return float("inf")
    if f.size == 2:
        return float(1.0 / (f[0] * f[1]))
    # midpoints of a uniform grid on (0, 2 pi): the integrand is smooth and periodic
    theta = (np.arange(int(points)) + 0.5) * (2.0 * np.pi / int(points))
    transfer = np.exp(-1j * np.outer(theta, np.arange(f.size))) @ f
    return float(np.mean(np.abs(1.0 - np.exp(-1j * theta)) ** 2 / (1.0 - np.abs(transfer) ** 2)))


def schedule_deviation_amplification(attraction: float, segments: int) -> float:
    """Table I of the source: the root mean square deviation from the schedule
    after ``segments`` uncontrolled segments, divided by what it would be
    without the attraction between buses (sigma * sqrt(segments)), far behind
    the first bus."""
    kernel = headway_kernel("none", 0.0, attraction)
    return float(np.sqrt(headway_deviation_variance(kernel, segments) / segments))


def headway_sd_fit(gain: float, noise: float) -> float:
    """The source's fit to its simulations (first Eq. 17):
    standard deviation of the headways = 0.95 * noise / sqrt(a (1 - a))."""
    return float(0.95 * noise / np.sqrt(gain * (1.0 - gain)))


def headway_recommended_slack(gain: float, attraction: float, headway_sd: float) -> float:
    """The slack per segment the source recommends so that holding times are
    rarely negative: 3 (a + b) x the standard deviation of the headways
    (Sec. 2.2)."""
    return float(3.0 * (gain + attraction) * headway_sd)


# ----------------------------------------------- diffusion with source and leak
def _laplacian(graph: Any) -> Floats:
    a = np.asarray(graph.to_scipy().toarray(), np.float64)
    out: Floats = np.diag(a.sum(axis=1)) - a
    return out


def pumped_diffusion_influence(graph: Any, leak: float) -> Floats:
    """The matrix (L + g I)^-1 of an undirected graph (dense): column s holds
    the steady amounts when node s is the source, entry [i, s] being what the
    source calls the influence of s on i."""
    if graph.directed:
        raise ValueError("defined for undirected graphs")
    if not leak > 0.0:
        raise ValueError("the leak must be positive: without it the amounts grow without limit")
    out: Floats = np.linalg.inv(_laplacian(graph) + float(leak) * np.eye(graph.n_nodes))
    return out


def pumped_diffusion_amounts(graph: Any, leak: float, source: int, time: float) -> Floats:
    """The amounts at all nodes at ``time`` (see the module docstring), from
    the eigenvectors of the Laplacian matrix."""
    if graph.directed:
        raise ValueError("defined for undirected graphs")
    values, vectors = np.linalg.eigh(_laplacian(graph))
    rate = values + float(leak)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(rate > 0.0, -np.expm1(-rate * float(time)) / rate, float(time))
    out: Floats = vectors @ (factor * vectors[int(source)])
    return out


def pumped_diffusion_total(leak: float, time: float) -> float:
    """The total amount on any network at ``time``: (1 - e^(-g t)) / g."""
    return float(-np.expm1(-float(leak) * float(time)) / float(leak))


def pumped_diffusion_complete_graph(n: int, leak: float, time: float = float("inf")) -> tuple[float, float]:
    """On the complete graph of n nodes: (amount at the source, amount at any
    other node) at ``time`` (the steady state by default).  The even spread
    relaxes at rate g, every other pattern at rate g + n."""
    slow = (1.0 / leak if np.isinf(time) else -np.expm1(-leak * time) / leak) / n
    fast = 1.0 / (leak + n) if np.isinf(time) else -np.expm1(-(leak + n) * time) / (leak + n)
    return float(slow + (1.0 - 1.0 / n) * fast), float(slow - fast / n)


def pumped_diffusion_star(leaves: int, leak: float) -> tuple[float, float, float]:
    """Steady amounts on a star of ``leaves`` leaves when one leaf is the
    source: (at the source, at the centre, at any other leaf).  With c the
    centre's amount, (1 + g) x (source) = 1 + c, (1 + g) x (other leaf) = c
    and (leaves + g) c = source + (leaves - 1) x (other leaf), which give
    c = 1 / (g (leaves + g + 1)).  Two leaves make a chain of three nodes."""
    centre = 1.0 / (leak * (leaves + leak + 1.0))
    return float((1.0 + centre) / (1.0 + leak)), float(centre), float(centre / (1.0 + leak))
