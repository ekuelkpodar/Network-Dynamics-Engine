"""Verification of PM-033 Fractional diffusion (linear rule of engine E3 with
fractional-Laplacian weights).

Source: Riascos, Mateos, 'Fractional dynamics on networks: Emergence of
anomalous diffusion and Levy flights', Phys. Rev. E 90, 032809 (2014), read as
arXiv:1506.06167v1.  The fractional diffusion equation is d psi/dt = -L^g psi
(Eq. 3) and the fractional random walk has the transition probabilities
w_(i->j) = delta_ij - (L^g)_ij / (L^g)_ii (Eq. 6).
"""

from __future__ import annotations

from math import sqrt

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.special import gamma as gamma_fn
from scipy.special import ive, modstruve

from unde import analytic, ensemble, simulate
from unde.engines.walk_weights import fractional_laplacian, fractional_laplacian_weighted
from unde.substrates import barabasi_albert, lattice, ring
from unde.substrates.static import StaticGraph

Floats = NDArray[np.float64]


def _laplacian(g: StaticGraph) -> Floats:
    a = g.to_scipy().toarray()
    return np.asarray(np.diag(a.sum(axis=1)) - a, np.float64)


def _tree(n: int, seed: int) -> StaticGraph:
    """A random tree: node i > 0 is linked to a random earlier node."""
    rng = np.random.default_rng(seed)
    return StaticGraph.from_edges(n, np.arange(1, n), [int(rng.integers(i)) for i in range(1, n)])


def test_fractional_laplacian_is_the_matrix_power() -> None:
    """L^g obeys the algebra of a matrix power: (L^(1/2))^2 = L, (L^(1/3))^3 = L,
    L^a L^b = L^(a+b); it is symmetric with zero row sums, and all its
    off-diagonal entries are negative, so that Eq. 6 defines probabilities."""
    for g in (barabasi_albert(60, 2, seed=1), _tree(40, 2), lattice([5, 6])):
        lap = _laplacian(g)
        half, third = fractional_laplacian(g, 0.5), fractional_laplacian(g, 1 / 3)
        assert np.allclose(half @ half, lap, atol=1e-10)
        assert np.allclose(third @ third @ third, lap, atol=1e-10)
        assert np.allclose(fractional_laplacian(g, 0.25) @ fractional_laplacian(g, 0.45),
                           fractional_laplacian(g, 0.7), atol=1e-10)
        assert np.allclose(fractional_laplacian(g, 1.0), lap, atol=1e-10)
        for gam in (0.1, 0.5, 0.9):
            lg = fractional_laplacian(g, gam)
            assert np.allclose(lg, lg.T, atol=1e-12) and np.abs(lg.sum(axis=1)).max() < 1e-10
            off = lg[~np.eye(g.n_nodes, dtype=bool)]
            assert off.max() < 0
            w = analytic.fractional_transition_matrix(g, gam)
            assert np.allclose(w.sum(axis=1), 1.0) and np.abs(np.diag(w)).max() < 1e-12
            assert w.min() > -1e-15
            # the engine's weighted graph carries exactly these probabilities
            wg = fractional_laplacian_weighted(g, gam).to_scipy().toarray()
            assert np.allclose(wg / wg.sum(axis=1, keepdims=True), w, atol=1e-12)


def _eq_13(n: int, gam: float) -> Floats:
    """Transition probabilities from node 0 of a ring of n nodes, Eq. 13."""
    ls = np.arange(2, n + 1)
    s = np.sin(np.pi * (ls - 1) / n) ** (2 * gam)
    idx = np.arange(n)
    d = np.minimum(idx, n - idx)
    return np.array([(1.0 if j == 0 else 0.0) - float((s * np.cos(2 * np.pi * (ls - 1) * d[j] / n)).sum() / s.sum())
                     for j in range(n)])


def test_ring_transition_probabilities_of_eq_13() -> None:
    """Eq. 13, the source's exact transition probabilities on a ring."""
    for n in (7, 50, 201):
        for gam in (0.25, 0.5, 0.75, 1.0):
            w = analytic.fractional_transition_matrix(ring(n), gam)
            assert np.allclose(w[0], _eq_13(n, gam), atol=1e-12)
            # Eq. 12: the fractional degree of a ring
            ls = np.arange(2, n + 1)
            k = 4 ** gam / n * (np.sin(np.pi * (ls - 1) / n) ** (2 * gam)).sum()
            assert np.allclose(analytic.fractional_degree(ring(n), gam), k, rtol=1e-12)


def test_long_ring_approaches_eq_16_and_power_law_of_eq_17() -> None:
    """Eqs. 15-17, the limit of a very long ring: the transition probability
    over d links is -G(g+1) G(d-g) / (G(-g) G(d+g+1)) and decays as d^-(1+2g).
    The finite ring approaches it as it grows."""
    d = np.arange(1, 6)
    for gam in (0.25, 0.5, 0.75):
        limit = analytic.fractional_ring_transition(d, gam)
        direct = -gamma_fn(gam + 1) * gamma_fn(d - gam) / (gamma_fn(-gam) * gamma_fn(d + gam + 1))
        assert np.allclose(limit, direct, rtol=1e-12)
        errors = []
        for n in (101, 601):
            w = analytic.fractional_transition_matrix(ring(n), gam)[0, 1:6]
            errors.append(float(np.abs(w / limit - 1).max()))
        assert errors[1] < 0.01 and errors[1] < errors[0] / 5, errors
        # Eq. 15: the diagonal of L^g
        k_inf = -gamma_fn(-gam) * gamma_fn(2 * gam + 1) / (np.pi * gamma_fn(1 + gam)) * np.sin(np.pi * gam)
        assert np.isclose(analytic.fractional_degree(ring(601), gam)[0], k_inf, rtol=1e-3)
        # the limit sums to 1 over both directions, and has the tail of Eq. 17
        far = analytic.fractional_ring_transition(np.array([1e3, 1e4]), gam)
        slope = float(np.log(far[1] / far[0]) / np.log(10.0))
        assert abs(slope + (1 + 2 * gam)) < 2e-3
        total = 2 * float(analytic.fractional_ring_transition(np.arange(1, 200_001), gam).sum())
        tail = 2 * float(far[1]) * 1e4 / (2 * gam) * (1e4 / 2e5) ** (2 * gam)  # integral of the power law
        assert abs(total + tail - 1.0) < 1e-3


def test_flow_solves_the_fractional_diffusion_equation() -> None:
    """Eq. 3 with Eqs. 4-5: an eigenvector Psi of L with eigenvalue mu decays
    as exp(-mu^g t) Psi; a general start is the sum of such modes.  Also the
    total is conserved and the values become equal."""
    g = barabasi_albert(80, 2, seed=3)
    mu, psi = np.linalg.eigh(_laplacian(g))
    for gam, t_end in ((0.5, 1.3), (0.25, 4.0), (0.8, 0.6)):
        for mode in (1, 17, 79):
            res = simulate("PM-033", g, {"gamma": gam}, initial=psi[:, mode].copy(), max_time=t_end)
            want = np.exp(-mu[mode] ** gam * t_end) * psi[:, mode]
            assert np.allclose(res.node["final_value"], want, atol=1e-10)
        x0 = np.random.default_rng(5).random(80)
        res = simulate("PM-033", g, {"gamma": gam}, initial=x0, max_time=t_end)
        coeff = psi.T @ x0
        # the constant mode (eigenvalue 0) does not decay: it is the mean
        want = psi[:, 1:] @ (np.exp(-mu[1:] ** gam * t_end) * coeff[1:]) + x0.mean()
        assert np.allclose(res.node["final_value"], want, atol=1e-10)
        assert np.allclose(res.series["sum"], x0.sum(), rtol=1e-12)
        # and directly against the matrix exponential of the fractional Laplacian
        assert np.allclose(res.node["final_value"], expm(-t_end * fractional_laplacian(g, gam)) @ x0,
                           atol=1e-10)
    late = simulate("PM-033", g, {"gamma": 0.5}, initial=[0], max_time=200.0)
    assert np.allclose(late.node["final_value"], 1 / 80, atol=1e-12)


def test_walker_visits_follow_the_fractional_degree_of_eq_7() -> None:
    """Eq. 7: the stationary distribution is the fractional degree, normalised.
    Exactly (it is left unchanged by the transition matrix), and in the
    positions of many independent sampled walkers."""
    g = _tree(30, 7)
    gam = 0.6
    w = analytic.fractional_transition_matrix(g, gam)
    pi = analytic.fractional_walk_stationary(g, gam)
    assert np.isclose(pi.sum(), 1.0) and np.allclose(pi @ w, pi, atol=1e-13)
    assert np.allclose(pi, np.diag(fractional_laplacian(g, gam)) / np.trace(fractional_laplacian(g, gam)))
    # detailed balance, which the source uses to derive Eq. 7
    flux = pi[:, None] * w
    assert np.allclose(flux, flux.T, atol=1e-13)
    steps, n_walkers = 60, 40_000
    e = ensemble("PM-033", g, {"gamma": gam}, variant="walker", n=n_walkers, seed=8, max_steps=steps)
    after = np.full(30, 1 / 30) @ np.linalg.matrix_power(w, steps)  # exact law of the final node
    assert np.abs(after - pi).max() < 1e-7  # far below the sampling error of the counts
    counts = np.bincount(e.scalars["final_node"], minlength=30)
    chi2 = float(((counts - n_walkers * after) ** 2 / (n_walkers * after)).sum())
    assert chi2 < 29 + 5 * sqrt(2 * 29), chi2
    # the 'distribution' variant iterates the master equation to the same law
    it = simulate("PM-033", g, {"gamma": gam}, variant="distribution", initial=[3], max_steps=steps)
    start = np.zeros(30)
    start[3] = 1.0
    assert np.allclose(it.node["final_value"], start @ np.linalg.matrix_power(w, steps), atol=1e-12)


def test_return_probability_closed_forms_below_eq_20() -> None:
    """Eq. 19 on a long ring against the source's closed forms for an infinite
    ring: exp(-t) I0(t) at g = 1, I0(pi t / 2) - L0(pi t / 2) at g = 1/2, and
    the integral of Eq. 20 in between."""
    n = 601
    g = ring(n)
    t = np.array([0.5, 1.0, 2.0, 5.0, 10.0])
    one = analytic.fractional_return_probability(g, 1.0, t)
    assert np.allclose(one, ive(0, t), rtol=1e-6)
    half = analytic.fractional_return_probability(g, 0.5, t)
    x = np.pi * t / 2
    assert np.allclose(half, np.exp(x) * ive(0, x) - modstruve(0, x), rtol=2e-3)
    gam = 0.75
    k = -gamma_fn(-gam) * gamma_fn(2 * gam + 1) / (np.pi * gamma_fn(1 + gam)) * np.sin(np.pi * gam)
    eq20 = [quad(lambda th, tt=tt: np.exp(-(2 - 2 * np.cos(th)) ** gam * tt / k), 0, 2 * np.pi)[0] / (2 * np.pi)
            for tt in t]
    assert np.allclose(analytic.fractional_return_probability(g, gam, t), eq20, rtol=2e-3)
    # at time 0 the walker is at its start; in the end it is anywhere
    ends = analytic.fractional_return_probability(g, 0.5, [0.0, 1e9])
    assert np.allclose(ends, [1.0, 1 / n])
    # smaller exponents leave the start node faster at long times (Fig. 3a)
    assert half[-1] < analytic.fractional_return_probability(g, 0.75, t)[-1] < one[-1]


def test_global_time_is_kemeny_constant_and_falls_with_long_jumps() -> None:
    """Eq. 23 and the text below it: N times the global time is Kemeny's
    constant sum_j pi_j <T_ij> of the walk, computed here from mean
    first-passage times; and it falls as the exponent is lowered, on a ring
    and on a tree (the trend of Fig. 4a; the figure's 5000 nodes are not run)."""
    for g, gam in ((_tree(25, 4), 0.5), (ring(31), 0.3), (barabasi_albert(40, 2, seed=5), 1.0)):
        n = g.n_nodes
        w = analytic.fractional_transition_matrix(g, gam)
        pi = analytic.fractional_walk_stationary(g, gam)
        # mean first-passage times T_ij solve T_ij = 1 + sum_(k != j) w_ik T_kj
        kemeny = []
        for j in range(n):
            keep = np.arange(n) != j
            t_j = np.linalg.solve(np.eye(n - 1) - w[np.ix_(keep, keep)], np.ones(n - 1))
            full = np.zeros(n)
            full[keep] = t_j
            kemeny.append(full * pi[j])
        k_start = np.sum(kemeny, axis=0)                # one value per start node i
        assert np.allclose(k_start, k_start[0], rtol=1e-9)  # the same from every start
        assert np.isclose(n * analytic.fractional_global_time(g, gam), k_start[0], rtol=1e-9)
    # ordinary walk on a ring: sum over j of 1 / (1 - cos(2 pi j / N)) = (N^2 - 1) / 6
    assert np.isclose(analytic.fractional_global_time(ring(301), 1.0), (301 ** 2 - 1) / (6 * 301), rtol=1e-9)
    for g in (ring(301), _tree(300, 9)):
        times = [analytic.fractional_global_time(g, gam) for gam in (1.0, 0.75, 0.5, 0.25)]
        assert times[0] > times[1] > times[2] > times[3]
        # the eigenvalues of I - W add up to N, so the global time cannot fall below (N - 1)^2 / N^2
        assert times[3] >= (g.n_nodes - 1) ** 2 / g.n_nodes ** 2


def test_gamma_one_is_the_ordinary_walk_and_diffusion() -> None:
    """'In the limit gamma -> 1 we recover Eq. (1)' and the normal random walk
    with w_(i->j) = A_ij / k_i."""
    g = barabasi_albert(50, 2, seed=6)
    a = g.to_scipy().toarray()
    assert np.allclose(analytic.fractional_transition_matrix(g, 1.0), a / a.sum(axis=1, keepdims=True),
                       atol=1e-12)
    assert np.allclose(analytic.fractional_walk_stationary(g, 1.0), g.out_degree / g.out_degree.sum())
    x0 = np.random.default_rng(1).random(50)
    res = simulate("PM-033", g, {"gamma": 1.0}, initial=x0, max_time=0.7)
    assert np.allclose(res.node["final_value"], expm(-0.7 * _laplacian(g)) @ x0, atol=1e-10)
    walk = simulate("PM-033", g, {"gamma": 1.0}, variant="walker", initial=[0], max_steps=300, seed=2)
    path = walk.series["position"].astype(int)
    assert np.all(a[path[:-1], path[1:]] == 1)          # every step follows a link
    far = simulate("PM-033", g, {"gamma": 0.3}, variant="walker", initial=[0], max_steps=300, seed=2)
    path = far.series["position"].astype(int)
    assert np.any(a[path[:-1], path[1:]] == 0) and np.all(path[:-1] != path[1:])  # long jumps, never staying
