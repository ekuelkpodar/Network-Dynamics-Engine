"""E3 linear-operator models: random walk, restart walk, Laplacian diffusion,
Friedkin-Johnsen.

Random walk and Laplacian diffusion follow Masuda, Porter and Lambiotte,
Phys. Rep. 716-717, 1 (2017); the restart walk follows Tong, Faloutsos and
Pan, ICDM 2006; Friedkin-Johnsen follows Friedkin and Johnsen,
J. Math. Sociol. 15, 193 (1990).
"""

from __future__ import annotations

import numpy as np
from conftest import P_MIN, Z, chi_square_p

import unde
from unde import analytic
from unde.substrates import metrics


def _connected_graph() -> unde.StaticGraph:
    g = unde.graphs.barabasi_albert(300, 3, seed=5)  # connected, broad degrees, not bipartite
    assert metrics.is_connected(g)
    return g


def test_random_walk_stationary_distribution() -> None:
    """Sampled walkers visit node i with long-run frequency k_i / sum(k)
    (Masuda et al., Eq. 31).  The walk is started from the stationary
    distribution by construction of the check: a chi-square test of the
    positions of independent walkers after a burn-in far longer than the
    mixing time."""
    g = _connected_graph()
    pi = analytic.random_walk_stationary(g)
    assert np.allclose(pi, g.out_degree / g.out_degree.sum())
    # independent walkers: final positions after 400 steps
    ens = unde.ensemble("Random walk", g, n=60_000, initial=1, seed=3, max_steps=400)
    observed = np.bincount(ens.scalars["final_node"], minlength=g.n_nodes)
    assert chi_square_p(observed, pi) > P_MIN
    # one long walk: time-averaged occupation.  Successive positions are
    # correlated, so compare with a tolerance rather than a chi-square:
    # total-variation distance below 2 %.
    run = unde.simulate("Random walk", g, initial=[0], seed=4, max_steps=2_000_000)
    freq = run.node["visit_counts"] / run.node["visit_counts"].sum()
    assert 0.5 * np.abs(freq - pi).sum() < 0.02


def test_random_walk_distribution_converges() -> None:
    """The occupation probability iterated as p(n+1) = p(n) T (Eq. 28)
    converges to s_i / sum(s) (Eq. 31) and conserves total probability; it
    equals the dense matrix power at every recorded step."""
    g = _connected_graph()
    run = unde.simulate("Random walk", g, variant="distribution", initial=[7], seed=0)
    assert run.stop_reason == "absorbed"
    assert np.allclose(run.series["sum"], 1.0, atol=1e-12)
    assert np.abs(run.node["final_value"] - analytic.random_walk_stationary(g)).sum() < 1e-10
    t = metrics.transition_matrix(g).toarray()
    p = np.zeros(g.n_nodes)
    p[7] = 1.0
    for step in range(1, 6):
        p = p @ t
        assert np.allclose(run.series["x"][step], p, atol=1e-14)


def test_restart_walk_matches_closed_form() -> None:
    """The iteration r <- (1 - c) W r + c e converges to
    c (I - (1 - c) W)^-1 e (Tong et al., Eqs. 1-2, with c here the restart
    probability), for both the column-stochastic and the symmetric
    normalisation, checked against a dense solve written here."""
    g = _connected_graph()
    c = 0.15
    e = np.zeros(g.n_nodes)
    e[11] = 1.0
    a = g.to_scipy().toarray()
    deg = a.sum(axis=1)
    for norm, w in (("random-walk", a / deg[None, :]),
                    ("symmetric", a / np.sqrt(np.outer(deg, deg)))):
        exact = c * np.linalg.solve(np.eye(g.n_nodes) - (1 - c) * w, e)
        run = unde.simulate("Random Walk with Restart", g, restart=c, normalization=norm,
                            initial=[11], seed=0)
        assert run.stop_reason == "absorbed"
        assert np.abs(run.node["final_value"] - exact).max() < 1e-11
        assert np.allclose(analytic.restart_walk_closed_form(g, c, e, norm), exact, atol=1e-12)
    # with the random-walk normalisation the scores are a probability distribution
    run = unde.simulate("Random Walk with Restart", g, restart=c, initial=[11], seed=0)
    assert abs(run.node["final_value"].sum() - 1.0) < 1e-11


def test_restart_walk_matches_sampled_walker() -> None:
    """A particle that at each step returns to its start with probability c and
    otherwise moves to a random neighbour spends a fraction r_i of its time at
    node i, where r is the closed form above (the 'steady-state probability'
    reading in Tong et al., Sec. 3)."""
    g = _connected_graph()
    c = 0.2
    e = np.zeros(g.n_nodes)
    e[11] = 1.0
    exact = analytic.restart_walk_closed_form(g, c, e)
    ens = unde.ensemble("Random Walk with Restart", g, variant="walker", restart=c, n=60_000,
                        initial=[11], seed=6, max_steps=200)
    # after 200 steps the start is forgotten up to (1 - c)^200 ~ 4e-20
    observed = np.bincount(ens.scalars["final_node"], minlength=g.n_nodes)
    assert chi_square_p(observed, exact) > P_MIN
    se = np.sqrt(exact[11] * (1 - exact[11]) / ens.n)
    assert abs(observed[11] / ens.n - exact[11]) < Z * se


def test_laplacian_diffusion_ring_modes() -> None:
    """On a ring of N nodes the Laplacian L = D - A has eigenvectors
    cos(2 pi m i / N) with eigenvalues 2 - 2 cos(2 pi m / N), so under
    dx/dt = -D L x (Masuda et al., Eq. 78) each mode decays as
    exp(-D lambda_m t)."""
    n, diff, t_end = 64, 0.7, 3.0
    g = unde.graphs.ring(n)
    i = np.arange(n)
    for m in (1, 3, 10):
        x0 = np.cos(2 * np.pi * m * i / n)
        lam = 2 - 2 * np.cos(2 * np.pi * m / n)
        run = unde.simulate("Graph Laplacian diffusion", g, diffusion=diff, max_time=t_end,
                            initial={"mode": "values", "values": x0.tolist()}, n_grid=31)
        expected = np.exp(-diff * lam * run.t)[:, None] * x0[None, :]
        assert np.abs(run.series["x"] - expected).max() < 1e-10
    assert abs(analytic.laplacian_relaxation(g)["lambda_2"] - (2 - 2 * np.cos(2 * np.pi / n))) < 1e-9


def test_laplacian_diffusion_reaches_uniform() -> None:
    """On a connected undirected graph the flow conserves the total and
    relaxes to the uniform state (Masuda et al., Eq. 80), with the slowest
    mode decaying as exp(-D lambda_2 t); it matches a dense matrix exponential."""
    from scipy.linalg import expm

    g = _connected_graph()
    lam2 = analytic.laplacian_relaxation(g)["lambda_2"]
    t_end = 40.0 / lam2
    run = unde.simulate("Graph Laplacian diffusion", g, max_time=t_end, initial=[0], n_grid=41)
    assert np.allclose(run.series["sum"], 1.0, atol=1e-10)
    assert np.abs(run.node["final_value"] - 1.0 / g.n_nodes).max() < 1e-12
    lap = metrics.laplacian(g).toarray()
    x0 = np.zeros(g.n_nodes)
    x0[0] = 1.0
    k = 3
    assert np.abs(run.series["x"][k] - expm(-lap * run.t[k]) @ x0).max() < 1e-10
    # Distance from uniform against the exact eigen-expansion
    # sum_{m>=2} c_m exp(-lambda_m t) v_m, at every recorded time while it is
    # above rounding error; and the bound |x(t) - uniform| <= exp(-lambda_2 t) |x(0) - uniform|.
    # (This graph's lambda_2..lambda_5 lie within 10 % of each other, so the
    # decay is not a single exponential at these times; an earlier version of
    # this test assumed it was, and failed for that reason.)
    vals, vecs = np.linalg.eigh(lap)
    assert abs(vals[1] - lam2) < 1e-9
    coef = vecs.T @ x0
    dev = np.linalg.norm(run.series["x"] - 1.0 / g.n_nodes, axis=1)
    exact = np.array([np.linalg.norm(coef[1:] * np.exp(-vals[1:] * t)) for t in run.t])
    ok = exact > 1e-9
    assert ok.sum() >= 10
    assert np.allclose(dev[ok], exact[ok], rtol=1e-6)
    assert np.all(dev[ok] <= np.exp(-lam2 * run.t[ok]) * dev[0] * (1 + 1e-9))


def test_friedkin_johnsen_fixed_point() -> None:
    """Y_t = alpha W Y_(t-1) + beta Y_1 converges to (I - alpha W)^-1 beta Y_1
    (Friedkin and Johnsen 1990, Eqs. 4-6), with W row-stochastic.  Checked
    against a dense solve; one step is checked by hand."""
    g = _connected_graph()
    rng = np.random.default_rng(1)
    y1 = rng.uniform(-1, 1, g.n_nodes)
    alpha, beta = 0.6, 0.4
    a = g.to_scipy().toarray()
    w = a / a.sum(axis=1, keepdims=True)
    exact = np.linalg.solve(np.eye(g.n_nodes) - alpha * w, beta * y1)
    run = unde.simulate("PM-047", g, alpha=alpha, beta=beta,
                        initial={"mode": "values", "values": y1.tolist()})
    assert run.stop_reason == "absorbed"
    assert np.allclose(run.series["x"][1], alpha * w @ y1 + beta * y1, atol=1e-14)
    assert np.abs(run.node["final_value"] - exact).max() < 1e-10
    assert np.allclose(analytic.friedkin_johnsen_fixed_point(g, alpha, beta, y1), exact, atol=1e-12)
    # with alpha + beta = 1 final opinions stay inside the range of initial opinions
    assert exact.min() >= y1.min() - 1e-12 and exact.max() <= y1.max() + 1e-12
