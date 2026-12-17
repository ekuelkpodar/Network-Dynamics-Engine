"""E3 linear-operator models built on derived weights: communicability,
maximal entropy random walk, Lévy random walk.

Communicability follows Estrada and Hatano, Phys. Rev. E 77, 036111 (2008),
read as arXiv:0707.0756v1; the maximal entropy random walk follows Burda,
Duda, Luck and Waclaw, Phys. Rev. Lett. 102, 160602 (2009), read as
arXiv:0810.4113v2; the Lévy random walk follows Riascos and Mateos,
Phys. Rev. E 86, 056110 (2012), read as arXiv:1206.2898v2.

Every expected value is computed in this file with dense linear algebra or by
hand, not with the engine's own operators.
"""

from __future__ import annotations

import math
from typing import Any

import networkx as nx
import numpy as np
import pytest
from conftest import P_MIN, Z, chi_square_p

import unde
from unde import analytic
from unde.substrates import from_networkx

# a small connected graph that is neither regular nor bipartite (it has a triangle)
_EDGES = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (3, 6), (6, 7), (2, 7), (7, 8)]


def _small() -> unde.StaticGraph:
    src, dst = zip(*_EDGES, strict=True)
    return unde.StaticGraph.from_edges(9, src, dst)


def _adjacency(g: unde.StaticGraph) -> np.ndarray:
    return np.asarray(g.to_scipy().toarray())


def _distances(g: unde.StaticGraph) -> np.ndarray:
    """Shortest-path lengths by breadth-first search in NetworkX."""
    n = g.n_nodes
    d = np.zeros((n, n))
    for i, row in nx.all_pairs_shortest_path_length(nx.from_numpy_array(_adjacency(g))):
        for j, length in row.items():
            d[i, j] = length
    return d


def _one_step_rows(model: str, g: unde.StaticGraph, **params: Any) -> np.ndarray:
    """Transition matrix as the engine applies it: row i is the distribution one
    step after starting on node i."""
    rows = []
    for i in range(g.n_nodes):
        run = unde.simulate(model, g, variant="distribution", initial=[i], max_steps=1, **params)
        rows.append(run.node["final_value"])
    return np.asarray(rows)


def _connected_graph() -> unde.StaticGraph:
    g = unde.graphs.barabasi_albert(300, 3, seed=5)  # connected, broad degrees, not bipartite
    assert unde.substrates.metrics.is_connected(g)
    return g


# ---------------------------------------------------------------- communicability
def test_communicability_is_the_weighted_walk_count() -> None:
    """G_pq = sum_k (A^k)_pq / k! (Estrada & Hatano, Eqs. 1-2) and, with the
    inverse temperature, G_pq(beta) = sum_k beta^k (A^k)_pq / k! (Eq. 10), where
    (A^k)_pq is the number of walks of length k from p to q.  The walks are
    counted here with exact integer matrix powers."""
    g = unde.graphs.erdos_renyi(60, 4.0, seed=2)
    a = _adjacency(g).astype(object)  # Python integers: exact walk counts
    p = 5
    walks = [np.eye(g.n_nodes, dtype=object)[p]]
    for _ in range(80):
        walks.append(walks[-1] @ a)
    for beta in (1.0, 0.4):
        series = sum(float(beta) ** k / math.factorial(k) * walks[k].astype(float)
                     for k in range(len(walks)))
        kwargs = {} if beta == 1.0 else {"beta": beta}  # beta = 1 is the source's default
        run = unde.simulate("Communicability", g, initial=[p], n_grid=5, **kwargs)
        assert run.t[-1] == 1.0
        assert np.allclose(run.node["final_value"], series, rtol=1e-11, atol=1e-13)
        assert np.allclose(analytic.communicability(g, beta)[p], series, rtol=1e-11, atol=1e-13)
        # the state at an intermediate time s is the communicability at s * beta
        half = sum(float(0.5 * beta) ** k / math.factorial(k) * walks[k].astype(float)
                   for k in range(len(walks)))
        assert np.allclose(run.series["x"][2], half, rtol=1e-11, atol=1e-13)
    # G is symmetric: what q receives from p equals what p receives from q
    back = unde.simulate("Communicability", g, initial=[17])
    there = unde.simulate("Communicability", g, initial=[p])
    assert math.isclose(back.node["final_value"][p], there.node["final_value"][17], rel_tol=1e-11)


def test_communicability_closed_forms() -> None:
    """Graphs whose adjacency spectrum is known in closed form, inserted in the
    spectral formula G_pq = sum_j phi_j(p) phi_j(q) exp(beta lambda_j)
    (Estrada & Hatano, Eqs. 3 and 10).

    * Two linked nodes: G = [[cosh b, sinh b], [sinh b, cosh b]].
    * Complete graph K_n (A = J - I): G_pp = e^-b (1 + (e^(n b) - 1) / n) and
      G_pq = e^-b (e^(n b) - 1) / n.
    * Ring of n nodes (eigenvalues 2 cos(2 pi j / n)):
      G_pq = (1 / n) sum_j exp(2 b cos(2 pi j / n)) cos(2 pi j (p - q) / n).
    """
    for b in (1.0, 0.3, 2.5):
        run = unde.simulate("Communicability", unde.graphs.path(2), beta=b, initial=[0])
        assert np.allclose(run.node["final_value"], [math.cosh(b), math.sinh(b)], rtol=1e-12)

        n = 7
        run = unde.simulate("Communicability", unde.graphs.complete(n), beta=b, initial=[3])
        off = math.exp(-b) * (math.exp(n * b) - 1) / n
        expected = np.full(n, off)
        expected[3] += math.exp(-b)
        assert np.allclose(run.node["final_value"], expected, rtol=1e-12)

        n = 11
        run = unde.simulate("Communicability", unde.graphs.ring(n), beta=b, initial=[4])
        j = np.arange(n)
        expected = np.array([(np.exp(2 * b * np.cos(2 * np.pi * j / n))
                              * np.cos(2 * np.pi * j * (4 - q) / n)).sum() / n for q in range(n)])
        assert np.allclose(run.node["final_value"], expected, rtol=1e-12)
    # beta = 0: nothing moves
    run = unde.simulate("Communicability", unde.graphs.ring(5), beta=0.0, initial=[1])
    assert np.array_equal(run.node["final_value"], [0.0, 1.0, 0.0, 0.0, 0.0])


def test_communicability_karate_club_published_values() -> None:
    """Zachary's karate club (34 nodes, 78 links), beta = 1.  Estrada & Hatano
    report, in the paragraph after their Fig. 3, the average over all pairs of
    nodes <G> = 17.52, the average <Delta G> = -0.15 of G without the term of
    the largest eigenvalue (their Eq. 12), and the minimum Delta G = -20.69.
    All three are reproduced to the printed digits; G comes from the engine,
    one run per start node.

    The same paragraph says 87 % of the pairs have -2 <= Delta G <= 2.  That
    figure is not reproduced (39.8 % of the 561 pairs here; 87 % is not reached
    until about +-6) and is not asserted; see docs/REGISTRY_ISSUES.md.
    """
    g = from_networkx(nx.karate_club_graph())
    assert g.n_nodes == 34 and g.n_edges == 78 and g.weights is None
    big = np.array([unde.simulate("Communicability", g, initial=[p]).node["final_value"]
                    for p in range(34)])
    assert np.allclose(big, big.T, rtol=1e-10)
    pairs = np.triu_indices(34, 1)
    assert abs(big[pairs].mean() - 17.52) < 0.005

    vals, vecs = np.linalg.eigh(_adjacency(g))
    delta = big - math.exp(vals[-1]) * np.outer(vecs[:, -1], vecs[:, -1])
    assert np.allclose(delta, analytic.communicability_without_leading_mode(g), atol=1e-9)
    assert abs(delta[pairs].mean() - (-0.15)) < 0.005
    assert abs(delta[pairs].min() - (-20.69)) < 0.005
    # the most negative pair is the instructor (node 1) and the administrator (node 34)
    assert np.unravel_index(np.argmin(delta), delta.shape) in ((0, 33), (33, 0))
    assert not np.any(np.abs(delta[pairs]) < 1e-9)  # "No pair of nodes has Delta G = 0"


def test_communicability_refuses_what_the_source_does_not_define() -> None:
    """The source considers simple graphs; values that would overflow are refused."""
    directed = unde.StaticGraph.from_edges(3, [0, 1, 2], [1, 2, 0], directed=True)
    with pytest.raises(ValueError, match="undirected"):
        unde.simulate("Communicability", directed, initial=[0])
    weighted = unde.StaticGraph.from_edges(3, [0, 1], [1, 2], [2.0, 1.0])
    with pytest.raises(ValueError, match="unweighted"):
        unde.simulate("Communicability", weighted, initial=[0])
    with pytest.raises(ValueError, match="overflow"):
        unde.simulate("Communicability", unde.graphs.complete(50), beta=20.0, initial=[0])


# ---------------------------------------------------------------- maximal entropy walk
def test_maximal_entropy_walk_transition_matrix() -> None:
    """P_ij = (A_ij / lambda) psi_j / psi_i (Burda et al., Eq. 7), with lambda and
    psi from a dense eigendecomposition here.  Consequences stated in the source
    and checked: rows sum to 1; the probability of going from i to j in t steps
    is (A^t)_ij psi_j / (lambda^t psi_i), i.e. each of the (A^t)_ij walks has the
    same probability psi_j / (lambda^t psi_i) (Eq. 8); the stationary density is
    psi_i^2 (Eq. 9) and satisfies detailed balance; on a k-regular graph the
    walk is the ordinary random walk."""
    g = _small()
    a = _adjacency(g)
    vals, vecs = np.linalg.eigh(a)
    lam, psi = vals[-1], np.abs(vecs[:, -1])
    expected = a * psi[None, :] / (lam * psi[:, None])
    p = _one_step_rows("Maximal entropy random walk", g)
    assert np.allclose(p, expected, atol=1e-13)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-13)
    # Eq. (8), through the iterated master equation, Eq. (1)
    run = unde.simulate("Maximal entropy random walk", g, variant="distribution", initial=[4],
                        max_steps=6)
    at = np.eye(g.n_nodes)
    for t in range(1, 7):
        at = at @ a
        assert np.allclose(run.series["x"][t], at[4] * psi / (lam**t * psi[4]), atol=1e-13)
    # Eq. (9) and detailed balance
    run = unde.simulate("Maximal entropy random walk", g, variant="distribution", initial=[4])
    assert run.stop_reason == "absorbed"
    pi = psi**2 / (psi**2).sum()
    assert np.abs(run.node["final_value"] - pi).max() < 1e-11
    assert np.allclose(analytic.maximal_entropy_walk_stationary(g), pi, atol=1e-12)
    flow = pi[:, None] * p
    assert np.allclose(flow, flow.T, atol=1e-13)
    # the ordinary walk has a different stationary density on this graph (Eq. 3)
    assert np.abs(pi - a.sum(axis=1) / a.sum()).max() > 0.02

    regular = unde.graphs.random_regular(40, 3, seed=1)
    for start in (0, 9):
        merw = unde.simulate("Maximal entropy random walk", regular, variant="distribution",
                             initial=[start], max_steps=5)
        grw = unde.simulate("Random walk", regular, variant="distribution", initial=[start],
                            max_steps=5)
        assert np.allclose(merw.series["x"], grw.series["x"], atol=1e-12)


def test_maximal_entropy_walk_entropy_rate() -> None:
    """The entropy rate s = -sum_i pi_i sum_j P_ij ln P_ij (Burda et al., Eq. 11)
    of the walk the engine runs equals ln lambda (text after Eq. 12), the
    maximum for any walk on the graph (Eq. 13), and is at least the rate
    sum k ln k / sum k of the ordinary walk (Eqs. 12 and 14), with equality ln k
    on a k-regular graph and (1/2) ln(k k') on a bipartite graph whose two sides
    have degrees k and k'."""
    def rate(g: unde.StaticGraph) -> float:
        p = _one_step_rows("Maximal entropy random walk", g)
        pi = np.linalg.eigh(_adjacency(g))[1][:, -1] ** 2
        logs = np.log(p, where=p > 0, out=np.zeros_like(p))
        return float(-(pi[:, None] * p * logs).sum())

    g = _small()
    lam = np.linalg.eigvalsh(_adjacency(g))[-1]
    k = _adjacency(g).sum(axis=1)
    generic = float((k * np.log(k)).sum() / k.sum())
    assert math.isclose(rate(g), math.log(lam), rel_tol=1e-12)
    assert math.isclose(analytic.maximal_entropy_walk_entropy_rate(g), math.log(lam), rel_tol=1e-12)
    assert math.isclose(analytic.generic_walk_entropy_rate(g), generic, rel_tol=1e-12)
    assert rate(g) > generic + 1e-3  # irregular graph: strictly more than the ordinary walk

    regular = unde.graphs.random_regular(20, 4, seed=3)
    assert math.isclose(rate(regular), math.log(4), rel_tol=1e-12)
    assert math.isclose(analytic.generic_walk_entropy_rate(regular), math.log(4), rel_tol=1e-12)

    # complete bipartite graph K_{2,5}: degrees 5 and 2
    src = [i for i in range(2) for _ in range(5)]
    dst = [2 + j for _ in range(2) for j in range(5)]
    bipartite = unde.StaticGraph.from_edges(7, src, dst)
    assert math.isclose(rate(bipartite), 0.5 * math.log(10), rel_tol=1e-12)
    assert math.isclose(analytic.generic_walk_entropy_rate(bipartite), 0.5 * math.log(10), rel_tol=1e-12)


def _ladder(length: int, missing: set[int]) -> unde.StaticGraph:
    """A ladder with periodic boundary conditions; node i is on the lower leg at
    position i, node length + i above it; the rungs in ``missing`` are removed."""
    src, dst = [], []
    for i in range(length):
        src += [i, length + i]
        dst += [(i + 1) % length, length + (i + 1) % length]
        if i not in missing:
            src.append(i)
            dst.append(length + i)
    return unde.StaticGraph.from_edges(2 * length, src, dst)


def test_maximal_entropy_walk_localises_in_the_longest_well() -> None:
    """Burda et al. take a periodic ladder with some rungs removed and predict
    that the stationary probability is localised on the longest stretch without
    defects (the longest 'well', of w sites), where psi_i ~ sin(i pi / (w + 1))
    and E0 = 3 - lambda = 2 (1 - cos(pi / (w + 1))) (text after their Eq. 16).

    The source calls this a good approximation, not an identity: the exact
    eigenvector leaks a little into the defective region, which lowers E0.
    Here E0 lies between the predicted values for wells of w and w + 2 sites
    (so within 7 % of the prediction for w = 60), more than 99.9 % of the
    probability is in the well, and the density there is within 2 % (total
    variation) of the predicted sin^2 shape.  The distribution produced by the
    engine is checked to be stationary, and a sampled walker started far from
    the well ends in it."""
    length, w = 201, 60
    well = np.arange(length - w, length)
    # defects every fourth site outside the well, and on both sites next to it
    missing = set(range(0, length - w, 4)) | {length - w - 1}
    g = _ladder(length, missing)
    lam = np.linalg.eigvalsh(_adjacency(g))[-1]
    e0 = 3.0 - lam
    assert 2 * (1 - math.cos(math.pi / (w + 3))) < e0 < 2 * (1 - math.cos(math.pi / (w + 1)))

    pi = analytic.maximal_entropy_walk_stationary(g)
    assert abs(pi.sum() - 1.0) < 1e-12 and np.all(pi > 0)
    by_position = pi[:length] + pi[length:]
    assert by_position[well].sum() > 0.999
    shape = 2 / (w + 1) * np.sin(np.arange(1, w + 1) * math.pi / (w + 1)) ** 2
    assert 0.5 * np.abs(by_position[well] - shape).sum() < 0.02
    # far from the well the density is more than 25 orders of magnitude smaller
    # (beyond the absolute accuracy of a standard eigensolver), and psi is still
    # an eigenvector there: (A psi)_i = lambda psi_i entry by entry
    psi = np.sqrt(pi)
    assert pi.min() < 1e-25 * pi.max()
    assert np.abs(_adjacency(g) @ psi / (lam * psi) - 1.0).max() < 1e-9

    # the engine's walk leaves this density unchanged (Eq. 2)
    run = unde.simulate("Maximal entropy random walk", g, variant="distribution",
                        initial={"mode": "values", "values": pi.tolist()}, max_steps=3)
    assert np.abs(run.series["x"] - pi[None, :]).max() < 1e-13

    # walkers started at position 20, far outside the well, are found inside it
    ens = unde.ensemble("Maximal entropy random walk", g, n=400, initial=[20], seed=8,
                        max_steps=60_000)
    position = ens.scalars["final_node"] % length
    inside = np.isin(position, well).mean()
    assert inside > 0.98


def test_maximal_entropy_walk_sampled_walker() -> None:
    """Sampled walkers are found on node i with probability psi_i^2 (Burda et
    al., Eq. 9): a chi-square test of the positions of independent walkers
    after a burn-in far longer than the mixing time, and the time-averaged
    occupation of one long walk."""
    g = _connected_graph()
    vals, vecs = np.linalg.eigh(_adjacency(g))
    pi = vecs[:, -1] ** 2
    # the transition matrix has eigenvalues lambda_j / lambda_1; after 400 steps
    # the slowest mode has decayed by this factor
    assert (max(abs(vals[0]), vals[-2]) / vals[-1]) ** 400 < 1e-12
    ens = unde.ensemble("Maximal entropy random walk", g, n=60_000, initial=1, seed=3, max_steps=400)
    observed = np.bincount(ens.scalars["final_node"], minlength=g.n_nodes)
    assert chi_square_p(observed, pi) > P_MIN
    # the ordinary walk's density k_i / sum k is rejected by the same data
    k = g.out_degree
    assert chi_square_p(observed, k / k.sum()) < 1e-12
    # one long walk: successive positions are correlated, so compare with a
    # tolerance rather than a chi-square: total-variation distance below 2 %
    run = unde.simulate("Maximal entropy random walk", g, initial=[0], seed=4, max_steps=2_000_000)
    freq = run.node["visit_counts"] / run.node["visit_counts"].sum()
    assert 0.5 * np.abs(freq - pi).sum() < 0.02


def test_maximal_entropy_walk_refuses_what_the_source_does_not_define() -> None:
    """The source takes a connected graph with a symmetric 0/1 adjacency matrix."""
    two_pieces = unde.StaticGraph.from_edges(4, [0, 2], [1, 3])
    with pytest.raises(ValueError, match="connected"):
        unde.simulate("Maximal entropy random walk", two_pieces, initial=[0])
    directed = unde.StaticGraph.from_edges(3, [0, 1, 2], [1, 2, 0], directed=True)
    with pytest.raises(ValueError, match="undirected"):
        unde.simulate("Maximal entropy random walk", directed, initial=[0])
    weighted = unde.StaticGraph.from_edges(3, [0, 1], [1, 2], [2.0, 1.0])
    with pytest.raises(ValueError, match="unweighted"):
        unde.simulate("Maximal entropy random walk", weighted, initial=[0])


# ---------------------------------------------------------------- Lévy walk
def test_levy_walk_transition_matrix_and_limits() -> None:
    """w_(i->j) = d_ij^-alpha / sum_(l != i) d_il^-alpha (Riascos & Mateos,
    Eq. 2), with the distances from a breadth-first search here.  The two
    limits named in the source: alpha = 0 gives (1 - delta_ij) / (N - 1), and
    alpha -> infinity gives the ordinary random walk A_ij / k_i."""
    g = _small()
    n = g.n_nodes
    d = _distances(g)
    np.fill_diagonal(d, np.inf)
    for alpha in (0.5, 1.0, 2.0, 5.0):
        weights = d ** -alpha
        expected = weights / weights.sum(axis=1, keepdims=True)
        w = _one_step_rows("Lévy random walk", g, alpha=alpha)
        assert np.allclose(w, expected, atol=1e-14)
        assert np.all(np.diag(w) == 0.0)  # w_(i->i) = 0
    w = _one_step_rows("Lévy random walk", g, alpha=0.0)
    assert np.allclose(w, (1 - np.eye(n)) / (n - 1), atol=1e-15)
    a = _adjacency(g)
    w = _one_step_rows("Lévy random walk", g, alpha=200.0)
    assert np.allclose(w, a / a.sum(axis=1, keepdims=True), atol=1e-15)
    assert np.allclose(w, _one_step_rows("Random walk", g), atol=1e-15)

    # by hand on a path of three nodes: from an end the other two nodes are at
    # distances 1 and 2; from the middle both ends are at distance 1
    alpha = 1.7
    w = _one_step_rows("Lévy random walk", unde.graphs.path(3), alpha=alpha)
    near = 1 / (1 + 2 ** -alpha)
    assert np.allclose(w, [[0, near, 1 - near], [0.5, 0, 0.5], [1 - near, near, 0]], atol=1e-15)


def test_levy_walk_stationary_is_long_range_degree() -> None:
    """The stationary density is D_i / sum_l D_l (Riascos & Mateos, Eq. 5) with
    the long-range degree D_i = k_i + k_i^(2) / 2^alpha + k_i^(3) / 3^alpha + ...
    (Eq. 6), k_i^(m) being the number of nodes at distance m from i, counted
    here.  The iterated master equation (Eq. 1) converges to it, sampled
    walkers are distributed by it, and it tends to k_i / sum k for large alpha
    and to 1 / N for alpha = 0."""
    g = _connected_graph()
    d = _distances(g)
    n = g.n_nodes
    alpha = 1.5
    counts = np.array([[np.count_nonzero(d[i] == m) for m in range(1, int(d.max()) + 1)]
                       for i in range(n)])
    assert np.array_equal(counts[:, 0], g.out_degree)
    long_degree = (counts / np.arange(1, counts.shape[1] + 1) ** alpha).sum(axis=1)
    pi = long_degree / long_degree.sum()
    assert np.allclose(analytic.long_range_degree(g, alpha), long_degree, rtol=1e-12)
    assert np.allclose(analytic.levy_walk_stationary(g, alpha), pi, rtol=1e-12)

    run = unde.simulate("Lévy random walk", g, alpha=alpha, variant="distribution", initial=[7])
    assert run.stop_reason == "absorbed"
    assert np.allclose(run.series["sum"], 1.0, atol=1e-12)
    assert np.abs(run.node["final_value"] - pi).max() < 1e-12

    # independent walkers after 60 steps: the second-largest eigenvalue modulus
    # of the transition matrix, computed here, makes the start irrelevant
    weights = np.where(d > 0, d, np.inf) ** -alpha
    sym = weights / np.sqrt(np.outer(long_degree, long_degree))
    vals = np.linalg.eigvalsh(sym)
    assert max(abs(vals[0]), vals[-2]) ** 60 < 1e-12
    ens = unde.ensemble("Lévy random walk", g, alpha=alpha, n=60_000, initial=[7], seed=11,
                        max_steps=60)
    observed = np.bincount(ens.scalars["final_node"], minlength=n)
    assert chi_square_p(observed, pi) > P_MIN

    k = g.out_degree
    run = unde.simulate("Lévy random walk", g, alpha=200.0, variant="distribution", initial=[7])
    assert np.abs(run.node["final_value"] - k / k.sum()).max() < 1e-10
    run = unde.simulate("Lévy random walk", g, alpha=0.0, variant="distribution", initial=[7])
    assert np.abs(run.node["final_value"] - 1.0 / n).max() < 1e-12


def _mean_first_passage(w: np.ndarray) -> np.ndarray:
    """T[i, j]: mean number of steps to reach j for the first time from i != j,
    from the linear equations T_ij = 1 + sum_(m != j) w_im T_mj; T[j, j] = 0."""
    n = w.shape[0]
    out = np.zeros((n, n))
    for j in range(n):
        keep = np.arange(n) != j
        out[keep, j] = np.linalg.solve(np.eye(n - 1) - w[np.ix_(keep, keep)], np.ones(n - 1))
    return out


def test_levy_walk_reach_times() -> None:
    """First-passage times (Riascos & Mateos, Eqs. 10, 11, 16 and 18).  The
    mean first-passage times T_ij are obtained here by solving the linear
    first-step equations, without the spectrum.  Checked against them:

    * tau_j of Eq. (16), which by Eq. (10) is sum_(i != j) P_i T_ij;
    * Eq. (11): sum_(j != i) T_ij P_j is the same for every start i, and
      Eq. (18): it equals sum_(l >= 2) 1 / (1 - lambda_l);
    * sampled walkers: the mean step of the first visit to each node from a
      fixed start, within Z standard errors."""
    g = _small()
    n = g.n_nodes
    alpha = 1.5
    d = _distances(g)
    np.fill_diagonal(d, np.inf)
    weights = d ** -alpha
    deg = weights.sum(axis=1)
    w = weights / deg[:, None]
    pi = deg / deg.sum()
    t = _mean_first_passage(w)

    tau = pi @ t
    assert np.allclose(analytic.levy_walk_reach_times(g, alpha), tau, rtol=1e-10)
    kemeny = t @ pi
    assert np.allclose(kemeny, kemeny[0], rtol=1e-10)
    lams = np.sort(np.linalg.eigvals(w).real)
    assert math.isclose(kemeny[0], (1.0 / (1.0 - lams[:-1])).sum(), rel_tol=1e-10)

    start, n_walkers = 0, 40_000
    ens = unde.ensemble("Lévy random walk", g, alpha=alpha, n=n_walkers, initial=[start], seed=21,
                        max_steps=1500, keep_node_times=True)
    first = np.asarray(ens.node["first_visit_step"], np.float64)
    assert not np.any(np.isnan(first))  # every walker reached every node
    for j in range(n):
        if j == start:
            assert np.all(first[:, j] == 0)
            continue
        se = first[:, j].std(ddof=1) / math.sqrt(n_walkers)
        assert abs(first[:, j].mean() - t[start, j]) < Z * se


def test_levy_walk_uniform_hops_global_time() -> None:
    """For alpha = 0 the source gives tau = (N - 1)^2 / N for the average of
    tau_i over the nodes (end of Sec. II; the value the curves of its Fig. 2
    approach for small alpha), on any network.  Checked with Eq. (16), with the
    first-step equations, and with sampled walkers started on a uniformly
    random node (which is the stationary density at alpha = 0): the step of
    the first visit, averaged over walkers and nodes."""
    for g in (_small(), unde.graphs.ring(30), unde.graphs.barabasi_albert(80, 2, seed=1)):
        n = g.n_nodes
        expected = (n - 1) ** 2 / n
        assert analytic.levy_walk_uniform_global_time(n) == expected
        assert np.allclose(analytic.levy_walk_reach_times(g, 0.0), expected, rtol=1e-10)
    g = unde.graphs.ring(30)
    n = g.n_nodes
    expected = (n - 1) ** 2 / n
    w = _one_step_rows("Lévy random walk", g, alpha=0.0)
    assert np.allclose(_mean_first_passage(w).mean(axis=0), expected, rtol=1e-10)

    n_walkers = 20_000
    ens = unde.ensemble("Lévy random walk", g, alpha=0.0, n=n_walkers, initial=1, seed=5,
                        max_steps=1500, keep_node_times=True)
    first = np.asarray(ens.node["first_visit_step"], np.float64)
    assert not np.any(np.isnan(first))
    per_walker = first.mean(axis=1)  # average over target nodes, one value per walker
    se = per_walker.std(ddof=1) / math.sqrt(n_walkers)
    assert abs(per_walker.mean() - expected) < Z * se
    # N = 5000, the size used in the source's figures: tau = 4998.0002
    assert math.isclose(analytic.levy_walk_uniform_global_time(5000), 4998.0002, rel_tol=1e-12)


def test_levy_walk_refuses_what_the_source_does_not_define() -> None:
    """The source takes a connected undirected network with a 0/1 adjacency
    matrix and an exponent alpha >= 0, for which it names no preferred value."""
    g = _small()
    with pytest.raises(ValueError, match="no default"):
        unde.simulate("Lévy random walk", g, initial=[0])
    with pytest.raises(ValueError):
        unde.simulate("Lévy random walk", g, alpha=-1.0, initial=[0])
    two_pieces = unde.StaticGraph.from_edges(4, [0, 2], [1, 3])
    with pytest.raises(ValueError, match="connected"):
        unde.simulate("Lévy random walk", two_pieces, alpha=1.0, initial=[0])
    directed = unde.StaticGraph.from_edges(3, [0, 1, 2], [1, 2, 0], directed=True)
    with pytest.raises(ValueError, match="undirected"):
        unde.simulate("Lévy random walk", directed, alpha=1.0, initial=[0])
