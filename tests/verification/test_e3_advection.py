"""Advection on a directed network (PM-034) against the source: Chapman,
Mesbahi, "Advection on graphs", CDC-ECC 2011, pp. 1461-1466.

Every reference value is computed here, independently of the engine, from the
source's equations: the node equation (2) written out link by link, the dense
matrix exponential, and the closed forms of its propositions and examples.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as la
from numpy.typing import NDArray

import unde
from unde import analytic
from unde.substrates.static import StaticGraph

Floats = NDArray[np.float64]
Links = list[tuple[int, int, float]]


def _graph(n: int, links: Links, weighted: bool = True) -> StaticGraph:
    src, dst = [a for a, _, _ in links], [b for _, b, _ in links]
    return StaticGraph.from_edges(n, src, dst, [w for *_, w in links] if weighted else None, directed=True)


def _l_out(n: int, links: Links) -> Floats:
    """Eq. (2) link by link: the link a -> b of weight w takes w x_a from a and gives it to b."""
    gen = np.zeros((n, n))
    for a, b, w in links:
        gen[a, a] += w
        gen[b, a] -= w
    return gen


def _l_in(n: int, links: Links) -> Floats:
    """Consensus, Eq. (4): node b moves towards x_a at rate w for the link a -> b."""
    gen = np.zeros((n, n))
    for a, b, w in links:
        gen[b, b] += w
        gen[b, a] -= w
    return gen


def _run(graph: StaticGraph, x0: Floats, t: float, n_grid: int = 201) -> unde.RunResult:
    return unde.simulate("PM-034", graph, initial={"mode": "values", "values": x0.tolist()},
                         max_time=t, n_grid=n_grid)


def _random_links(n: int, m: int, seed: int) -> Links:
    rng = np.random.default_rng(seed)
    pairs: set[tuple[int, int]] = set()
    while len(pairs) < m:
        a, b = (int(v) for v in rng.integers(0, n, 2))
        if a != b:
            pairs.add((a, b))
    return [(a, b, float(rng.uniform(0.2, 3.0))) for a, b in sorted(pairs)]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_the_matrix_exponential_of_eq_2(seed: int) -> None:
    """x(t) = exp(-L_out t) x(0) (Sec. III), with L_out assembled from Eq. (2), at every recorded time."""
    n = 7
    links = _random_links(n, 16, seed)
    x0 = np.random.default_rng(100 + seed).normal(size=n)
    out = _run(_graph(n, links), x0, 2.5, n_grid=6)
    gen = _l_out(n, links)
    assert np.allclose(analytic.advection_generator(_graph(n, links)), gen, atol=1e-14)
    for t, x in zip(out.t, out.series["x"], strict=True):
        assert np.allclose(x, la.expm(-float(t) * gen) @ x0, rtol=1e-10, atol=1e-12)
    assert np.allclose(out.node["final_value"], la.expm(-2.5 * gen) @ x0, rtol=1e-10, atol=1e-12)
    assert out.stop_reason == "time-limit"


def test_three_node_case_by_hand() -> None:
    """A chain 0 -> 1 -> 2 with weights a and b, solved by hand:
    x0 = e^(-a t), x1 = a (e^(-a t) - e^(-b t)) / (b - a), x2 = 1 - x0 - x1."""
    a, b, t = 1.5, 0.4, 2.0
    out = _run(_graph(3, [(0, 1, a), (1, 2, b)]), np.array([1.0, 0.0, 0.0]), t)
    x0 = np.exp(-a * t)
    x1 = a * (np.exp(-a * t) - np.exp(-b * t)) / (b - a)
    assert np.allclose(out.node["final_value"], [x0, x1, 1.0 - x0 - x1], rtol=1e-11, atol=1e-13)


def test_sum_is_kept_and_values_stay_nonnegative() -> None:
    """Proposition 1 (the sum is constant) and Proposition 8 (x >= 0 is kept), on an unbalanced graph."""
    n = 30
    links = _random_links(n, 90, 7)
    x0 = np.random.default_rng(8).uniform(0.0, 4.0, n)
    x0[::3] = 0.0
    out = _run(_graph(n, links), x0, 40.0)
    assert not analytic.advection_is_balanced(_graph(n, links))
    assert np.allclose(out.series["sum"], x0.sum(), rtol=1e-12)
    assert float(out.series["x"].min()) >= -1e-12
    # consensus on the same graph does not keep the sum (the difference the source stresses)
    drift = float((la.expm(-40.0 * _l_in(n, links)) @ x0).sum() - x0.sum())
    assert abs(drift) > 1e-3


def test_equals_consensus_exactly_when_balanced() -> None:
    """Proposition 2: identical to consensus for every start if and only if the graph is balanced."""
    # balanced but not symmetric: two directed cycles through the same nodes with different weights
    n = 6
    links: Links = [(i, (i + 1) % n, 0.7) for i in range(n)] + [(i, (i + 2) % n, 1.9) for i in range(n)]
    x0 = np.random.default_rng(3).normal(size=n)
    g = _graph(n, links)
    assert analytic.advection_is_balanced(g)
    assert not np.allclose(_l_out(n, links), _l_out(n, links).T)
    out = _run(g, x0, 1.3)
    assert np.allclose(out.node["final_value"], la.expm(-1.3 * _l_in(n, links)) @ x0, rtol=1e-10, atol=1e-12)
    # Proposition 11: balanced and strongly connected, so every node tends to the mean
    assert np.allclose(_run(g, x0, 200.0).node["final_value"], x0.mean(), atol=1e-10)
    # one more link breaks the balance, and the two dynamics part
    more = [*links, (0, 3, 1.0)]
    assert not analytic.advection_is_balanced(_graph(n, more))
    apart = _run(_graph(n, more), x0, 1.3).node["final_value"] - la.expm(-1.3 * _l_in(n, more)) @ x0
    assert float(np.abs(apart).max()) > 1e-2


def test_formation_example_reaches_the_printed_shape() -> None:
    """Sec. IV.A: six vehicles on a directed cycle with the printed x weights (1, 1/2, 1, 1/3, 1/2, 1).

    The source's equilibrium is x_i = α / w_(i,i+1) with α = 1^T x0 / sum(1 / w), which for these
    weights is the printed shape x_s = (1, 2, 1, 3, 2, 1) times 1^T x0 / 10.
    """
    shape = np.array([1.0, 2.0, 1.0, 3.0, 2.0, 1.0])
    w = [1.0, 0.5, 1.0, 1.0 / 3.0, 0.5, 1.0]
    g = _graph(6, [(i, (i + 1) % 6, w[i]) for i in range(6)])
    x0 = np.random.default_rng(11).uniform(0.0, 8.0, 6)  # 'initialized randomly in the first quadrant'
    out = _run(g, x0, 150.0)
    assert np.allclose(out.node["final_value"], shape * x0.sum() / 10.0, rtol=1e-9)
    assert np.allclose(analytic.advection_cycle_equilibrium(w, x0.sum()), shape * x0.sum() / 10.0, rtol=1e-13)
    # the centroid never moves (the remark after the equilibrium, from Proposition 1)
    assert np.allclose(out.series["x"].mean(axis=1), x0.mean(), rtol=1e-12)


@pytest.mark.parametrize("seed", [0, 1])
def test_equilibrium_is_the_null_vector_scaled_to_the_sum(seed: int) -> None:
    """Eq. (6) and Proposition 10 on a strongly connected graph: the limit is positive, satisfies
    d_i x_i = sum of w x over the incoming links, and depends on the start only through its sum."""
    n = 9
    links = [(i, (i + 1) % n, 1.0 + 0.3 * i) for i in range(n)] + _random_links(n, 12, 20 + seed)
    merged: dict[tuple[int, int], float] = {}
    for a, b, w in links:
        merged[a, b] = merged.get((a, b), 0.0) + w
    links = [(a, b, w) for (a, b), w in merged.items()]
    g = _graph(n, links)
    rng = np.random.default_rng(30 + seed)
    x0 = rng.uniform(0.0, 2.0, n)
    other = rng.uniform(0.0, 2.0, n)
    other *= x0.sum() / other.sum()
    end = _run(g, x0, 400.0).node["final_value"]
    assert np.allclose(end, _run(g, other, 400.0).node["final_value"], rtol=1e-9)
    assert float(end.min()) > 0
    inflow = np.zeros(n)
    outflow = np.zeros(n)
    for a, b, w in links:
        inflow[b] += w * end[a]
        outflow[a] += w * end[a]
    assert np.allclose(inflow, outflow, rtol=1e-9)
    assert np.allclose(end, analytic.advection_equilibrium(g, float(x0.sum())), rtol=1e-9)
    # the limit as printed in Proposition 10, (1/sqrt(n)) (1^T x0) v with |v| = 1, has another sum
    v = end / np.linalg.norm(end)
    printed = x0.sum() * v / np.sqrt(n)
    assert not np.isclose(printed.sum(), x0.sum(), rtol=1e-3)


def test_unit_outflow_gives_the_random_walk_ranking() -> None:
    """Sec. III, 'Dynamics and Agreement': with weight 1 / δ_i on each of the δ_i links leaving
    node i, the equilibrium is x_i = sum over links j -> i of x_j / δ_j, the stationary
    distribution of the random walk (the source's PageRank remark).  Reference: power iteration."""
    n = 12
    pairs = sorted({(a, b) for a, b, _ in _random_links(n, 30, 5)} | {(i, (i + 1) % n) for i in range(n)})
    deg = np.bincount([a for a, _ in pairs], minlength=n)
    links = [(a, b, 1.0 / deg[a]) for a, b in pairs]
    end = _run(_graph(n, links), np.full(n, 1.0 / n), 600.0).node["final_value"]
    step = np.zeros((n, n))
    for a, b in pairs:
        step[b, a] = 1.0 / deg[a]
    rank = np.full(n, 1.0 / n)
    for _ in range(20_000):
        rank = 0.5 * (rank + step @ rank)  # the lazy walk has the same stationary distribution
    assert np.allclose(end, rank, rtol=1e-8)
    assert np.allclose(step @ end, end, rtol=1e-8)


def test_sensor_example_equilibrium_condition() -> None:
    """Sec. IV.B: unweighted graph of 40 sensors in a 40 m corridor with range d_c = 1.75 m; a
    link goes from each sensor to every sensor within range to its east, and from the east end
    back to the west end.  The equilibrium satisfies x_i = (1 / δ_i) sum over links k -> i of
    x_k, is positive and sums to 1.

    The source's sensor positions are random and not given; the positions here are this test's
    own (one sensor per metre, shifted by up to 0.75 m, so that no gap exceeds the range).
    The graph is built here, not by a library generator.
    """
    n, d_w, d_c = 40, 40.0, 1.75
    rng = np.random.default_rng(4)
    pos = np.arange(n) + rng.uniform(0.0, 0.75, n)
    links: Links = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if 0 < pos[j] - pos[i] <= d_c:
                links.append((i, j, 1.0))
            elif pos[i] - pos[j] >= d_w - d_c:
                links.append((i, j, 1.0))  # from the east end back to the west end
    g = _graph(n, links, weighted=False)
    delta = np.bincount([a for a, _, _ in links], minlength=n)
    assert int(delta.min()) > 0
    x0 = rng.uniform(0.0, 1.0, n)
    x0 /= x0.sum()
    out = _run(g, x0, 3000.0, n_grid=3)
    end = out.node["final_value"]
    inflow = np.zeros(n)
    for a, b, _ in links:
        inflow[b] += end[a]
    assert np.allclose(end, inflow / delta, rtol=1e-8)
    assert float(end.min()) > 0 and np.isclose(end.sum(), 1.0, rtol=1e-11)
    assert np.allclose(end, analytic.advection_equilibrium(g, 1.0), rtol=1e-8)


def test_negative_weights_are_refused() -> None:
    g = _graph(3, [(0, 1, 1.0), (1, 2, -0.5), (2, 0, 2.0)])
    with pytest.raises(ValueError, match="must not be negative"):
        unde.simulate("PM-034", g, max_time=1.0)
    with pytest.raises(ValueError, match="no single equilibrium"):
        analytic.advection_equilibrium(_graph(4, [(0, 1, 1.0), (2, 3, 1.0)]))
