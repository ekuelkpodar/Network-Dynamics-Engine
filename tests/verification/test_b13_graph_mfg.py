"""PM-438, the mean field game on a graph with congestion.

Checked against O. Guéant, 'Existence and uniqueness result for mean field
games with congestion effect on graphs' (arXiv:1110.3442v4; Appl. Math.
Optim. 72 (2015) 291-303): the solution solves both halves of the G-MFG
equations (Definition 2, Theorem 1), respects the a priori bound of the
existence proof, is the same from any starting guess (Theorem 2, whose
matrix M is checked to be positive), and no player gains by deviating
(Definition 1).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.analytic_graph_mfg import mfg_a_priori_bound, mfg_deviation_value, mfg_uniqueness_matrix
from unde.engines.e13_graph_mfg import edge_lists, rates
from unde.models.catalogue import SPECS
from unde.substrates import directed_random, erdos_renyi, path

MODEL = next(spec for spec in SPECS if spec.id == "PM-438")


def test_solution_satisfies_both_halves_of_the_equations() -> None:
    """Hamilton-Jacobi residual at rounding level, the distribution reproduced by the transport
    equations under the optimal rates, mass 1 and non-negative throughout."""
    for graph, params in ((erdos_renyi(12, 3, seed=2), {}),
                          (directed_random(10, 3, seed=4), {"kappa": 3.0, "horizon": 2.0}),
                          (path(6), {"aversion": 0.2, "prize": 2.0})):
        run = simulate(MODEL, graph, params, seed=1)
        assert run.scalars["hjb_residual"] < 1e-10
        assert run.scalars["consistency"] < 1e-5
        m = run.events["m"]
        assert np.all(m >= 0) and np.allclose(m.sum(axis=1), 1.0)


def test_value_respects_the_a_priori_bound() -> None:
    """sup |u| <= sup |g| + T sup |H(i, 0, m)| + T sup |f| (proof of Theorem 1)."""
    for params in ({}, {"horizon": 3.0, "aversion": 2.0}, {"prize": 5.0, "terminal_aversion": 0.0},
                   {"kappa": 0.0, "aversion": 0.0, "terminal_aversion": 0.0}):
        run = simulate(MODEL, erdos_renyi(15, 4, seed=3), params, seed=1)
        full = {p.name: float(p.default) for p in MODEL.params} | params  # type: ignore[arg-type]
        bound = mfg_a_priori_bound(full["prize"], full["terminal_aversion"], full["horizon"],
                                   full["aversion"])
        assert run.scalars["a_priori_bound"] == bound
        assert run.scalars["largest_value"] <= bound + 1e-12


def test_equilibrium_is_unique_from_different_guesses() -> None:
    """Starting from 'nobody moves' or 'everybody already at the target' (and with plain
    fictitious play) the iteration reaches the same (u, m)."""
    graph = erdos_renyi(12, 3, seed=2)
    runs = [simulate(MODEL, graph, {"kappa": 2.0}, seed=1),
            simulate(MODEL, graph, {"kappa": 2.0}, seed=1, variant="guess_at_target"),
            simulate(MODEL, graph, {"kappa": 2.0, "damping": 0.0, "iterations": 3000,
                                    "tolerance": 1e-5}, seed=1, variant="guess_at_target")]
    for other, tol in ((runs[1], 2e-5), (runs[2], 1e-3)):  # fictitious play keeps 1/k of its guess
        assert np.abs(other.events["m"] - runs[0].events["m"]).max() < tol
        assert np.abs(other.events["u"] - runs[0].events["u"]).max() < tol


def test_uniqueness_matrix_is_positive() -> None:
    """For H(i, p, m) = sum (p_j^+)^2 / (2 (1 + kappa m_i)) the matrix M of Theorem 2 is
    positive at every point: its smallest eigenvalue is never below rounding level."""
    rng = np.random.default_rng(7)
    for _ in range(300):
        n = int(rng.integers(2, 7))
        mu = rng.dirichlet(np.ones(n))
        q = [rng.normal(0, 2, int(rng.integers(1, 4))) for _ in range(n)]
        kappa = float(rng.exponential(3.0))
        mat = mfg_uniqueness_matrix(q, mu, kappa)
        assert np.allclose(mat, mat.T)
        assert np.linalg.eigvalsh(mat).min() > -1e-12


def test_no_player_gains_by_deviating() -> None:
    """Definition 1: against the equilibrium crowd, the optimal rates earn u(i, 0) and randomly
    perturbed or idle rates earn no more, from every starting node."""
    graph = erdos_renyi(10, 3, seed=5)
    run = simulate(MODEL, graph, {"kappa": 1.5}, seed=1)
    u, m, t = run.events["u"], run.events["m"], run.events["t"]
    src, dst = edge_lists(graph)
    lam = np.array([rates(u[s], m[s], src, dst, 1.5) for s in range(t.size)])
    terminal = np.zeros(10)
    terminal[-1] = 1.0
    args = (1.5, 1.0, terminal, 1.0)
    best = mfg_deviation_value(src, dst, lam, m, t, *args)
    assert np.abs(best - u[0]).max() < 1e-2
    rng = np.random.default_rng(3)
    trials = [np.zeros_like(lam)] + [np.maximum(lam * rng.uniform(0.5, 1.5, lam.shape)
                                                + rng.uniform(0, 0.2, lam.shape), 0)
                                     for _ in range(20)]
    for other in trials:
        assert np.all(mfg_deviation_value(src, dst, other, m, t, *args) <= best + 1e-9)


def test_congestion_and_aversion_spread_the_crowd() -> None:
    """With no congestion and no crowd aversion much of the crowd reaches the prize node; stronger
    aversion at the horizon leaves less of it there, and costlier moves out of crowded nodes slow
    everyone down."""
    graph = path(5)
    share = {}
    for name, params in (("free", {"kappa": 0.0, "aversion": 0.0, "terminal_aversion": 0.0,
                                   "prize": 4.0, "horizon": 3.0}),
                         ("averse", {"kappa": 0.0, "aversion": 0.0, "terminal_aversion": 4.0,
                                     "prize": 4.0, "horizon": 3.0}),
                         ("congested", {"kappa": 20.0, "aversion": 0.0, "terminal_aversion": 0.0,
                                        "prize": 4.0, "horizon": 3.0})):
        run = simulate(MODEL, graph, params, seed=1)
        share[name] = run.node["final share"][-1]
    assert share["free"] > 0.4
    assert share["averse"] < share["free"] - 0.1
    assert share["congested"] < share["free"] - 0.1
