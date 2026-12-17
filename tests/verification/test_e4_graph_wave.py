"""Verification of PM-041 Wave equation on graphs (graph-wave rule of engine E4).

Source: Friedman, Tillich, 'Wave equations for graphs and the edge-based
Laplacian', Pacific J. Math. 216(2), 229-266 (2004).  Vertex-based equation
(Sec. 4): u = cos(t sqrt(Delta_V)) f, with the small-time form
t^(2d) N_(x,v) / (2d)! at distance d from the start v (printed with a factor
(-1)^d, a misprint), so no finite speed.  Edge-based equation: Theorem 4.9, u(v, k) = T_k(A~) g at the vertices
and whole times; Theorem 4.10, a wave through a vertex of degree d is passed
on with 2/d and reflected with 2/d - 1; Proposition 4.3, speed 1; Theorem 3.5,
the frequencies from the eigenvalues of A~.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, simulate
from unde.substrates import erdos_renyi, lattice, path, ring
from unde.substrates.static import StaticGraph

Floats = NDArray[np.float64]


def _petersen() -> StaticGraph:
    outer = [(i, (i + 1) % 5) for i in range(5)]
    inner = [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    spokes = [(i, i + 5) for i in range(5)]
    edges = outer + inner + spokes
    return StaticGraph.from_edges(10, [a for a, _ in edges], [b for _, b in edges])


def _connected_random(n: int, seed: int) -> StaticGraph:
    g = erdos_renyi(n, 4.0, seed=seed)
    # join node i to node i + 1 as well, so that the graph is connected
    src = np.concatenate([np.repeat(np.arange(n), np.diff(g.indptr)), np.arange(n - 1)])
    dst = np.concatenate([np.asarray(g.indices, np.int64), np.arange(1, n)])
    return StaticGraph.from_edges(n, src, dst)


def _weighted() -> StaticGraph:
    edges = [(0, 1, 2.0), (1, 2, 0.5), (2, 3, 1.5), (3, 0, 1.0), (0, 2, 3.0), (3, 4, 0.25), (4, 5, 2.5), (5, 1, 1.0)]
    return StaticGraph.from_edges(6, [a for a, _, _ in edges], [b for _, b, _ in edges], [w for _, _, w in edges])


_GRAPHS = {"ring": lambda: ring(12), "petersen": _petersen, "random": lambda: _connected_random(25, 4),
           "weighted": _weighted}


def _adjacency(g: StaticGraph) -> Floats:
    return np.asarray(g.to_scipy().todense(), np.float64)


def _cosine_of_laplacian(g: StaticGraph, u0: Floats, t: float, c: float = 1.0) -> Floats:
    """cos(c t sqrt(L)) u0 by the power series 1 - (ct)^2 L / 2! + (ct)^4 L^2 / 4! - ...
    of the source (Sec. 4), summed until the terms vanish.  Independent of the
    engine (an integrator) and of the library's closed form (eigenvectors)."""
    adj = _adjacency(g)
    lap = np.diag(adj.sum(axis=1)) - adj
    term = u0.astype(np.longdouble)
    total = term.copy()
    big = lap.astype(np.longdouble)
    for k in range(1, 400):
        term = -(c * t) ** 2 * (big @ term) / ((2 * k - 1) * (2 * k))
        total += term
        if float(np.abs(term).max()) < 1e-25:
            break
    return np.asarray(total, np.float64)


@pytest.mark.parametrize("name", ["ring", "random", "weighted"])
def test_vertex_equation_matches_the_cosine_of_the_laplacian(name: str) -> None:
    g = _GRAPHS[name]()
    rng = np.random.default_rng(7)
    u0 = rng.normal(size=g.n_nodes)
    t_end = 3.0
    run = simulate("PM-041", g, initial=u0, max_time=t_end)
    assert run.stop_reason == "time-limit" and run.t[-1] == t_end
    exact = _cosine_of_laplacian(g, u0, t_end)
    assert np.allclose(run.node["displacement"], exact, atol=1e-9)
    assert np.allclose(analytic.vertex_wave_solution(g, u0, t_end), exact, atol=1e-10)
    # a start on one node: the source's characteristic function
    one = simulate("PM-041", g, initial=[2], max_time=1.7, c=1.3)
    chi = np.zeros(g.n_nodes)
    chi[2] = 1.0
    assert np.allclose(one.node["displacement"], _cosine_of_laplacian(g, chi, 1.7, 1.3), atol=1e-9)


def test_vertex_equation_small_time_form_of_the_source() -> None:
    """u(x, t) = t^(2d) N_(x,v) / (2d)! + O(t^(2d+2)), d the distance of x from
    the start v and N the number of shortest paths (Sec. 4).  The relative
    deviation from the leading term is of order t^2: it falls by a factor 4
    when t is halved.

    The source prints the leading term with a factor (-1)^d.  That is a
    misprint: the term of order t^(2d) of the series is
    (-1)^d t^(2d) (Delta_V^d)_(x,v) / (2d)!, and (Delta_V^d)_(x,v) =
    (-1)^d N_(x,v) at distance d, so the signs cancel.  The source's own next
    sentence ('It follows that u(x, t) > 0 for small t') needs the positive
    sign."""
    g = lattice([4, 4], periodic=False)
    adj = _adjacency(g)
    start = 0
    power = np.eye(16)
    dist = np.full(16, -1)
    paths = np.zeros(16)
    for d in range(7):
        new = (power[start] > 0) & (dist < 0)
        dist[new], paths[new] = d, power[start][new]
        power = power @ adj
    assert paths[15] == 20 and dist[15] == 6  # corner to corner: C(6, 3) shortest paths

    def deviation(t: float) -> Floats:
        run = simulate("PM-041", g, initial=[start], max_time=t)
        lead = np.array([t ** (2 * d) * n / math.factorial(2 * d) for d, n in zip(dist, paths, strict=True)])
        near = (dist >= 1) & (dist <= 3)
        assert np.all(run.node["displacement"][near] > 0)  # also at odd distances
        return np.asarray(run.node["displacement"][near] / lead[near] - 1.0)

    coarse, fine = deviation(0.2), deviation(0.1)
    assert np.all(np.abs(fine) < 0.02)
    assert np.allclose(coarse / fine, 4.0, rtol=0.02)


def test_vertex_equation_keeps_its_energy_and_its_sum() -> None:
    g = _connected_random(40, 9)
    run = simulate("PM-041", g, initial=[0, 5, 6], max_time=25.0, c=0.8)
    energy, total = run.series["energy"], run.series["sum of displacements"]
    # at rest at the start: the energy is c^2 times the sum of squared differences over the links
    adj = _adjacency(g)
    u0 = run.node["initial_displacement"]
    start = 0.8**2 * 0.5 * float((adj * (u0[:, None] - u0[None, :]) ** 2).sum())
    assert energy[0] == pytest.approx(start, rel=1e-12)
    assert np.allclose(energy, start, rtol=1e-9) and np.allclose(total, 3.0, atol=1e-9)
    assert run.scalars["largest_energy_drift"] < 1e-9


def _chebyshev_of_normalised_adjacency(g: StaticGraph, u0: Floats, k: int) -> Floats:
    """T_k(A~) u0 with T_k(x) = cos(k arccos x) evaluated on the eigenvalues of
    A~ = D^-1 A (through the symmetric matrix D^-1/2 A D^-1/2)."""
    adj = _adjacency(g)
    root = np.sqrt(adj.sum(axis=1))
    values, vectors = np.linalg.eigh(adj / np.outer(root, root))
    cheb = np.cos(k * np.arccos(np.clip(values, -1, 1)))
    return np.asarray((vectors @ (cheb * (vectors.T @ (root * u0)))) / root)


@pytest.mark.parametrize("name", ["petersen", "random", "weighted"])
def test_edge_equation_matches_the_chebyshev_polynomials(name: str) -> None:
    """Theorem 4.9 at every whole time up to 60."""
    g = _GRAPHS[name]()
    u0 = np.random.default_rng(3).normal(size=g.n_nodes)
    for k in (1, 2, 3, 7, 30, 60):
        run = simulate("PM-041", g, variant="edge", initial=u0, max_steps=k)
        assert run.stop_reason == "step-limit" and run.t[-1] == k
        exact = _chebyshev_of_normalised_adjacency(g, u0, k)
        assert np.allclose(run.node["displacement"], exact, atol=1e-10)
        assert np.allclose(analytic.edge_wave_solution(g, u0, k), exact, atol=1e-10)
    # the sum weighted by the total link weight of every node does not change
    strength = _adjacency(g).sum(axis=1)
    assert np.allclose(run.series["weighted sum of displacements"], strength @ u0, atol=1e-9)


def test_edge_equation_on_a_path_is_the_solution_of_dalembert() -> None:
    """A path is one string (the equation ignores vertices of degree 2,
    footnote 5 of the source) with free ends.  A hat of height 1 on the middle
    node, at rest, splits into two hats of height 1/2 that move apart one link
    per time unit, are reflected at the ends without change of sign (there the
    two halves of the hat overlap: height 1) and meet again after 2 (n - 1)
    time units."""
    n, mid = 21, 10
    run = simulate("PM-041", path(n), variant="edge", initial=[mid], max_steps=2 * (n - 1))
    assert np.allclose(run.node["displacement"], run.node["initial_displacement"], atol=1e-12)
    for k in range(1, 2 * (n - 1)):
        u = simulate("PM-041", path(n), variant="edge", initial=[mid], max_steps=k).node["displacement"]
        # free ends: the string continued by mirror images of the hat at +-mid + 2 (n - 1) j;
        # every image sends half a hat each way
        exact = np.zeros(n)
        for j in range(-3, 4):
            for image in (mid + 2 * (n - 1) * j, -mid + 2 * (n - 1) * j):
                for position in (image - k, image + k):
                    if 0 <= position < n:
                        exact[position] += 0.5
        assert np.allclose(u, exact, atol=1e-12), k


def _star(arms: int, length: int) -> tuple[StaticGraph, list[list[int]]]:
    """A centre (node 0) with ``arms`` paths of ``length`` nodes; arm i holds
    the nodes at distance 1, 2, ... from the centre."""
    src, dst, layout = [], [], []
    for i in range(arms):
        nodes = [1 + i * length + j for j in range(length)]
        layout.append(nodes)
        src += [0, *nodes[:-1]]
        dst += nodes
    return StaticGraph.from_edges(1 + arms * length, src, dst), layout


@pytest.mark.parametrize("d", [3, 4, 7])
def test_wave_through_a_vertex_of_theorem_4_10(d: int) -> None:
    """A displacement 1 on the node at distance j from the centre of a star
    with d arms splits into two waves of height 1/2.  When the inward one
    reaches the centre, 2/d of it goes on into every other arm and 2/d - 1
    comes back (Theorem 4.10; Sec. 4.6 prints '(2/d) - 2', a misprint)."""
    length, j = 40, 6
    g, arms = _star(d, length)
    for r in (1, 3, 5):  # time units after the wave reached the centre
        u = simulate("PM-041", g, variant="edge", initial=[arms[0][j - 1]], max_steps=j + r).node["displacement"]
        assert u[arms[0][r - 1]] == pytest.approx(0.5 * (2 / d - 1), abs=1e-12)
        assert abs(u[arms[0][r - 1]] - 0.5 * (2 / d - 2)) > 0.4
        for other in arms[1:]:
            assert u[other[r - 1]] == pytest.approx(0.5 * (2 / d), abs=1e-12)
        # the outward wave is untouched, and nothing else has moved
        assert u[arms[0][2 * j + r - 1]] == pytest.approx(0.5, abs=1e-12)
        assert np.count_nonzero(np.abs(u) > 1e-12) == d + 1
    at_centre = simulate("PM-041", g, variant="edge", initial=[arms[0][j - 1]], max_steps=j).node["displacement"]
    assert at_centre[0] == pytest.approx(1 / d, abs=1e-12)  # the common value 2 f / d of the theorem


def test_edge_equation_has_speed_one_and_the_vertex_equation_none() -> None:
    g = ring(40)
    for k in (1, 5, 13, 19):
        run = simulate("PM-041", g, variant="edge", initial=[0], max_steps=k)
        distance = run.node["distance_from_start"]
        assert np.all(run.node["displacement"][distance > k] == 0.0)  # exactly at rest
        assert run.node["displacement"][distance == k].min() > 0
        assert np.array_equal(run.series["farthest moved node"], np.arange(k + 1))
        assert np.array_equal(run.node["final_state"] == 0, run.node["displacement"] == 0.0)
    # vertex-based: at time 1 the node 6 links away has already moved, by t^12 / 12! to leading order
    small = ring(12)
    run = simulate("PM-041", small, initial=[0], max_time=1.0)
    chi = np.zeros(12)
    chi[0] = 1.0
    exact = _cosine_of_laplacian(small, chi, 1.0)
    assert exact[6] > 1e-9 and run.node["displacement"][6] == pytest.approx(exact[6], rel=1e-3)
    assert run.scalars["farthest_moved_node"] == 6
    edge = simulate("PM-041", small, variant="edge", initial=[0], max_time=1.0)
    assert edge.stop_reason == "time-limit" and edge.node["displacement"][6] == 0.0


def test_edge_frequencies_of_theorem_3_5_on_a_ring() -> None:
    """A ring of n links of length 1 is a circle of circumference n, whose
    frequencies are 2 pi m / n.  Theorem 3.5 gives them as arccos of the
    eigenvalues of A~ (and 2 pi minus that, plus multiples of 2 pi).  A start
    in the shape of a mode then oscillates as cos(omega k)."""
    n = 9
    g = ring(n)
    angles = analytic.edge_wave_frequencies(g)
    expected = np.sort([2 * np.pi * min(m, n - m) / n for m in range(n)])
    assert np.allclose(angles, expected, atol=1e-7)
    nodes = np.arange(n)
    for m in (1, 2, 4):
        mode = np.cos(2 * np.pi * m * nodes / n)
        for k in (1, 4, 11):
            u = simulate("PM-041", g, variant="edge", initial=mode, max_steps=k).node["displacement"]
            assert np.allclose(u, np.cos(2 * np.pi * m * k / n) * mode, atol=1e-12)


def test_speed_rescales_time() -> None:
    g = _petersen()
    slow = simulate("PM-041", g, variant="edge", initial=[1], max_steps=12)
    fast = simulate("PM-041", g, variant="edge", initial=[1], max_steps=12, c=4.0)
    assert np.array_equal(slow.node["displacement"], fast.node["displacement"])
    assert np.allclose(fast.t, slow.t / 4.0) and fast.t[-1] == 3.0
    limited = simulate("PM-041", g, variant="edge", initial=[1], c=4.0, max_time=2.0)
    assert limited.stop_reason == "time-limit" and limited.t[-1] == 2.0 and limited.t.size == 9
    a = simulate("PM-041", g, initial=[1], max_time=6.0)
    b = simulate("PM-041", g, initial=[1], max_time=2.0, c=3.0)
    assert np.allclose(a.node["displacement"], b.node["displacement"], atol=1e-9)
