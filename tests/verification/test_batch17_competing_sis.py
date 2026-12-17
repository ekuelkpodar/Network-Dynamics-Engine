"""PM-011 Competitive SIS (Prakash, Beutel, Rosenfeld, Faloutsos, WWW 2012).

Four independent checks:

* the engine against the exact solution of the three-state Markov chain on a
  small graph.  The reference is typed from the paper's Sec. 3.1 and Fig. 2,
  not from the model spec;
* the paper's three scenarios on a clique of 1000 nodes with 30 initial nodes
  per virus (its Sec. 5.1, Figs. 3 and 5b): the end state of the engine's runs
  against the fixed points of its Sec. 4.2;
* the paper's remark (Sec. 5.2) that the stronger virus reaches the level it
  would have had without a competitor, on a random graph: the engine against
  the single-virus SIS model (PM-002) with the same rates;
* the mean-field equations (the paper's Eqs. 3 and 4), integrated here, against
  the fixed points and stability conditions of its Theorem 3 as given by
  ``analytic.competing_sis_outcome``, and its Eq. (2) on a clique.

The paper gives no values of the rates, only the strengths; the tests set the
cure rates to 1, which fixes the unit of time.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import P_MIN, Z, chi_square_p, sem
from scipy.integrate import solve_ivp
from scipy.sparse.linalg import expm_multiply

import unde
from unde import analytic

# a triangle with a tail
EDGES = [(0, 1), (1, 2), (0, 2), (2, 3)]
N = 4
NODE_1, NODE_2 = 1, 3
RATES = {"beta1": 0.9, "beta2": 1.6, "mu1": 0.5, "mu2": 1.1}
T_END = 1.5
N_RUNS = 40_000

#: the paper's scenarios: strengths of virus 1 and virus 2
SCENARIOS = {"BELOW": (0.6, 0.2), "MIXED": (6.0, 0.2), "ABOVE": (6.0, 4.0)}


def exact_distribution(b1: float, b2: float, d1: float, d2: float, t_end: float) -> np.ndarray:
    """Probability of every configuration (3^N; 0 healthy, 1 virus 1, 2 virus 2) at ``t_end``."""
    nbrs: list[list[int]] = [[] for _ in range(N)]
    for a, b in EDGES:
        nbrs[a].append(b)
        nbrs[b].append(a)
    configs = list(itertools.product(range(3), repeat=N))
    index = {c: i for i, c in enumerate(configs)}
    rows, cols, vals = [], [], []
    for c in configs:
        for v in range(N):
            moves: list[tuple[int, float]] = []
            if c[v] == 0:  # a healthy node is attacked by each sick neighbour
                moves.append((1, b1 * sum(1 for u in nbrs[v] if c[u] == 1)))
                moves.append((2, b2 * sum(1 for u in nbrs[v] if c[u] == 2)))
            else:  # a sick node heals on its own
                moves.append((0, d1 if c[v] == 1 else d2))
            for to, rate in moves:
                if rate > 0:
                    d = list(c)
                    d[v] = to
                    rows.append(index[c])
                    cols.append(index[tuple(d)])
                    vals.append(rate)
    q = sp.csr_matrix((vals, (rows, cols)), shape=(len(configs), len(configs)))
    q = q - sp.diags(np.asarray(q.sum(axis=1)).ravel())
    start = [0] * N
    start[NODE_1], start[NODE_2] = 1, 2
    p0 = np.zeros(len(configs))
    p0[index[tuple(start)]] = 1.0
    p = expm_multiply(q.T.tocsc() * t_end, p0)
    assert abs(p.sum() - 1.0) < 1e-9
    return np.asarray(p)


def test_matches_exact_markov_chain() -> None:
    p = exact_distribution(RATES["beta1"], RATES["beta2"], RATES["mu1"], RATES["mu2"], T_END)
    configs = np.array(list(itertools.product(range(3), repeat=N)))
    counts = np.stack([(configs == k).sum(axis=1) for k in range(3)], axis=1)
    mean = p @ counts
    dist: dict[tuple[int, ...], float] = {}
    for row, pc in zip(counts, p, strict=True):
        key = tuple(int(v) for v in row)
        dist[key] = dist.get(key, 0.0) + float(pc)

    src, dst = zip(*EDGES, strict=True)
    graph = unde.StaticGraph.from_edges(N, src, dst)
    ens = unde.ensemble("PM-011", graph, RATES, n=N_RUNS, initial=[NODE_1, NODE_2], seed=2027,
                        max_time=T_END)
    names = ("S", "I1", "I2")
    for i, s in enumerate(names):
        x = ens.scalars[f"final_{s}"].astype(np.float64)
        assert abs(x.mean() - mean[i]) < Z * sem(x), (s, x.mean(), mean[i], sem(x))

    keys = sorted(dist)
    lookup = {key: j for j, key in enumerate(keys)}
    observed = np.zeros(len(keys))
    table = np.stack([ens.scalars[f"final_{s}"] for s in names], axis=1)
    for row in table:
        key = tuple(int(v) for v in row)
        assert dist.get(key, 0.0) > 0.0, f"engine produced counts {key} that cannot occur"
        observed[lookup[key]] += 1
    assert chi_square_p(observed, np.array([dist[key] for key in keys])) > P_MIN


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_clique_scenarios_end_as_in_the_paper(scenario: str) -> None:
    """Sec. 5.1: a clique of 1000 nodes, 30 initial nodes per virus.  Sec. 4.2:
    the system ends at (0, 0) when both strengths are below 1, and otherwise
    with the weaker virus extinct and the stronger at N - delta1/beta1."""
    n, runs = 1000, 24
    s1, s2 = SCENARIOS[scenario]
    params = {"beta1": s1 / n, "beta2": s2 / n, "mu1": 1.0, "mu2": 1.0}
    ens = unde.ensemble("PM-011", unde.graphs.complete(n), params, n=runs, initial=list(range(60)),
                        seed=11, max_time=60.0)
    i1 = ens.scalars["final_I1"].astype(np.float64)
    i2 = ens.scalars["final_I2"].astype(np.float64)
    assert np.all(i2 == 0), i2
    if scenario == "BELOW":
        assert np.all(i1 == 0), i1
        return
    level = analytic.competing_sis_clique_level(n, params["beta1"], params["mu1"])
    assert abs(level - (n - n / s1)) < 1e-9
    # The stochastic level lies below the fixed point of the rate equation by a
    # term of order 1 (for the logistic SIS process about 1 / (strength - 1)
    # nodes, here 0.2), far below the sampling error of the mean of 24 runs.
    assert abs(i1.mean() - level) < Z * sem(i1) + 1.0, (i1.mean(), level, sem(i1))
    # fluctuations of single runs: variance of the logistic process is about N / strength
    assert 0.5 * np.sqrt(n / s1) < i1.std(ddof=1) < 2.0 * np.sqrt(n / s1)


def test_winner_reaches_its_level_without_a_competitor() -> None:
    """Sec. 5.2 and Lemma 7: in scenario ABOVE on an arbitrary graph the weaker
    virus dies out although it could persist alone, and the stronger virus
    reaches the level it has in the single-virus SIS model."""
    g = unde.graphs.erdos_renyi(400, 8.0, seed=5)
    lam = unde.graphs.metrics.spectral_radius(g)
    s1, s2 = SCENARIOS["ABOVE"]
    params = {"beta1": s1 / lam, "beta2": s2 / lam, "mu1": 1.0, "mu2": 1.0}
    got = analytic.competing_sis_strengths(g, **params)
    assert abs(got[0] - s1) < 1e-6 and abs(got[1] - s2) < 1e-6
    assert analytic.competing_sis_outcome(*got) == "first"
    runs, t_end = 40, 80.0
    both = unde.ensemble("PM-011", g, params, n=runs, initial=list(range(60)), seed=3, max_time=t_end)
    assert np.all(both.scalars["final_I2"] == 0)
    with_rival = both.scalars["final_I1"].astype(np.float64)
    alone = unde.ensemble("PM-002", g, {"beta": params["beta1"], "mu": 1.0}, n=runs,
                          initial=list(range(0, 60, 2)), seed=4, max_time=t_end)
    without = alone.scalars["final_I"].astype(np.float64)
    assert without.min() > 100  # the virus persists
    gap = with_rival.mean() - without.mean()
    assert abs(gap) < Z * np.hypot(sem(with_rival), sem(without)), (with_rival.mean(), without.mean())
    # the weaker virus alone persists as well: it loses to the rival, not to the threshold
    weak = unde.ensemble("PM-002", g, {"beta": params["beta2"], "mu": 1.0}, n=runs,
                         initial=list(range(1, 60, 2)), seed=6, max_time=t_end)
    assert weak.scalars["final_I"].min() > 100


def _mean_field(a: np.ndarray, b1: float, b2: float, d1: float, d2: float, p0: np.ndarray,
                t_end: float) -> np.ndarray:
    """The paper's Eqs. (3) and (4), integrated to ``t_end``; returns (p1, p2) stacked."""
    n = a.shape[0]

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        p1, p2 = y[:n], y[n:]
        s = 1.0 - p1 - p2
        return np.concatenate([-d1 * p1 + b1 * s * (a @ p1), -d2 * p2 + b2 * s * (a @ p2)])

    sol = solve_ivp(rhs, (0.0, t_end), p0, method="LSODA", rtol=1e-10, atol=1e-13)
    assert sol.success
    return np.asarray(sol.y[:, -1])


def test_mean_field_equations_have_the_fixed_points_of_theorem_3() -> None:
    g = unde.graphs.erdos_renyi(60, 5.0, seed=9)
    a = g.to_scipy().toarray().astype(np.float64)
    n = a.shape[0]
    lam = float(np.linalg.eigvalsh(a).max())
    rng = np.random.default_rng(1)
    p0 = rng.uniform(0.05, 0.3, size=2 * n)
    cases = [(*v, k) for k, v in SCENARIOS.items()] + [(0.2, 6.0, "MIXED"), (4.0, 6.0, "ABOVE")]
    for s1, s2, _name in cases:
        d1, d2 = 1.0, 0.7
        b1, b2 = s1 * d1 / lam, s2 * d2 / lam
        got = analytic.competing_sis_strengths(g, b1, b2, d1, d2)
        assert abs(got[0] - s1) < 1e-8 and abs(got[1] - s2) < 1e-8
        outcome = analytic.competing_sis_outcome(*got)
        end = _mean_field(a, b1, b2, d1, d2, p0, 400.0)
        p1, p2 = end[:n], end[n:]
        if outcome == "none":
            assert p1.max() < 1e-8 and p2.max() < 1e-8
            continue
        win, lose, bw, dw = (p1, p2, b1, d1) if outcome == "first" else (p2, p1, b2, d2)
        assert outcome == ("first" if s1 > s2 else "second")
        assert lose.max() < 1e-8 and win.min() > 0.01
        # Eq. (7): the survivor is an eigenvector of S A with eigenvalue delta / beta
        s_a = (1.0 - win)[:, None] * a
        assert np.allclose(bw * (s_a @ win), dw * win, atol=1e-8)
        # ... and that eigenvalue is the largest one of S A (Lemma 4 and Theorem 2)
        assert abs(np.linalg.eigvals(s_a).real.max() - dw / bw) < 1e-6
    assert analytic.competing_sis_outcome(3.0, 3.0) == "undetermined"
    assert analytic.competing_sis_outcome(1.0, 0.5) == "undetermined"

    # Sec. 4.2 on a clique, where the equations are for the counts I1 and I2:
    # the fixed point N - delta/beta, and Eq. (2) along the way.
    big, b1, b2, d1, d2 = 1000, 6e-3, 4e-3, 1.0, 1.0
    start = (30.0, 30.0)

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        free = big - y[0] - y[1]
        return np.array([b1 * free * y[0] - d1 * y[0], b2 * free * y[1] - d2 * y[1]])

    for t_end in (2.0, 5.0, 12.0):
        i1, i2 = solve_ivp(rhs, (0.0, t_end), start, method="LSODA", rtol=1e-11, atol=1e-13).y[:, -1]
        left = b2 * np.log(i1 / start[0]) - b1 * np.log(i2 / start[1])
        assert abs(left - b1 * b2 * (d2 / b2 - d1 / b1) * t_end) < 1e-7
    i1, i2 = solve_ivp(rhs, (0.0, 200.0), start, method="LSODA", rtol=1e-11, atol=1e-13).y[:, -1]
    assert abs(i1 - analytic.competing_sis_clique_level(big, b1, d1)) < 1e-5 and i2 < 1e-8
    assert analytic.competing_sis_clique_level(big, 0.6e-3, 1.0) == 0.0
