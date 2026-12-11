"""E1 compartmental models against an exact Markov-chain solution.

The reference is independent of the engine and of the model specs: the
reactions below are typed from Pastor-Satorras, Castellano, Van Mieghem and
Vespignani, Rev. Mod. Phys. 87, 925 (2015), Eqs. 2-5 and Sec. VII.A.3.  For a
small graph the full configuration space (states^nodes) is enumerated, the
generator matrix Q is built, and the distribution at time T is
p(0) expm(Q T).  The engine's ensemble must reproduce

* the mean number of nodes in each state at T (within Z standard errors), and
* the whole distribution of the vector of state counts at T (chi-square).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from conftest import P_MIN, Z, chi_square_p, sem
from scipy.linalg import expm

import unde

# (states, contact reactions (src, dst, by, rate), spontaneous reactions (src, dst, rate))
REACTIONS = {
    "PM-001": ("SI", [("S", "I", "I", "beta")], []),
    "PM-002": ("SI", [("S", "I", "I", "beta")], [("I", "S", "mu")]),
    "PM-003": ("SIR", [("S", "I", "I", "beta")], [("I", "R", "gamma")]),
    "PM-004": ("SIR", [("S", "I", "I", "beta")], [("I", "R", "gamma"), ("R", "S", "omega")]),
    "PM-005": ("SEIR", [("S", "E", "I", "beta")], [("E", "I", "sigma"), ("I", "R", "gamma")]),
    "PM-006": ("SEIR", [("S", "E", "I", "beta")],
               [("E", "I", "sigma"), ("I", "R", "gamma"), ("R", "S", "omega")]),
}
PARAMS = {
    "PM-001": {"beta": 0.7},
    "PM-002": {"beta": 0.9, "mu": 0.6},
    "PM-003": {"beta": 1.3, "gamma": 0.8},
    "PM-004": {"beta": 1.1, "gamma": 0.7, "omega": 0.5},
    "PM-005": {"beta": 1.2, "sigma": 1.5, "gamma": 0.6},
    "PM-006": {"beta": 1.4, "sigma": 0.9, "gamma": 0.7, "omega": 0.4},
}
# an asymmetric 5-node graph: a triangle with a two-node tail
EDGES = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)]
N = 5
SEED_NODE = 1
T_END = 1.7
N_RUNS = 40_000


def exact_count_distribution(model: str) -> tuple[dict[tuple[int, ...], float], np.ndarray]:
    states, contacts, spont = REACTIONS[model]
    par = PARAMS[model]
    k = len(states)
    code = {s: i for i, s in enumerate(states)}
    nbrs: list[list[int]] = [[] for _ in range(N)]
    for a, b in EDGES:
        nbrs[a].append(b)
        nbrs[b].append(a)
    configs = list(itertools.product(range(k), repeat=N))
    index = {c: i for i, c in enumerate(configs)}
    q = np.zeros((len(configs), len(configs)))
    for c in configs:
        i = index[c]
        for v in range(N):
            for src, dst, rate in spont:
                if c[v] == code[src]:
                    d = list(c)
                    d[v] = code[dst]
                    q[i, index[tuple(d)]] += par[rate]
            for src, dst, by, rate in contacts:
                if c[v] == code[src]:
                    m = sum(1 for u in nbrs[v] if c[u] == code[by])
                    if m:
                        d = list(c)
                        d[v] = code[dst]
                        q[i, index[tuple(d)]] += par[rate] * m
        q[i, i] = -q[i].sum()
    start = [code["S"]] * N
    start[SEED_NODE] = code["I"]
    p = expm(q * T_END)[index[tuple(start)]]
    dist: dict[tuple[int, ...], float] = {}
    mean = np.zeros(k)
    for c, pc in zip(configs, p, strict=True):
        counts = tuple(int(x) for x in np.bincount(c, minlength=k))
        dist[counts] = dist.get(counts, 0.0) + float(pc)
        mean += pc * np.asarray(counts)
    return dist, mean


@pytest.mark.parametrize("model", sorted(REACTIONS))
def test_matches_exact_markov_chain(model: str) -> None:
    states = REACTIONS[model][0]
    src, dst = zip(*EDGES, strict=True)
    g = unde.StaticGraph.from_edges(N, src, dst)
    ens = unde.ensemble(model, g, PARAMS[model], n=N_RUNS, initial=[SEED_NODE], seed=2024,
                        max_time=T_END)
    dist, mean = exact_count_distribution(model)
    assert abs(sum(dist.values()) - 1.0) < 1e-9

    for i, s in enumerate(states):
        x = ens.scalars[f"final_{s}"].astype(np.float64)
        err = sem(x)
        if err == 0.0:  # a state that is certain (or impossible) at T
            assert x[0] == pytest.approx(mean[i], abs=1e-9)
        else:
            assert abs(x.mean() - mean[i]) < Z * err, (model, s, x.mean(), mean[i], err)

    keys = sorted(dist)
    lookup = {key: j for j, key in enumerate(keys)}
    observed = np.zeros(len(keys))
    table = np.stack([ens.scalars[f"final_{s}"] for s in states], axis=1)
    for row in table:
        key = tuple(int(v) for v in row)
        assert key in lookup, f"{model}: engine produced counts {key} that cannot occur"
        observed[lookup[key]] += 1
    p = chi_square_p(observed, np.array([dist[key] for key in keys]))
    assert p > P_MIN, (model, p)


def test_si_complete_graph_time_to_full_infection() -> None:
    """SI on a complete graph is a pure-birth chain: with i infected the next
    infection comes at rate beta i (N - i), so the mean time to infect everyone
    is sum_i 1 / (beta i (N - i)) and the variance is sum_i 1 / (beta i (N - i))^2."""
    n, beta, runs = 30, 0.25, 20_000
    g = unde.graphs.complete(n)
    ens = unde.ensemble("SI", g, beta=beta, n=runs, initial=1, seed=7)
    assert np.all(ens.stop_reasons == "absorbed")
    assert np.all(ens.scalars["cascade_size"] == n)
    t = ens.scalars["duration"]
    rates = np.array([beta * i * (n - i) for i in range(1, n)])
    mean, var = float((1 / rates).sum()), float((1 / rates**2).sum())
    assert mean == pytest.approx(unde.analytic.si_complete_graph_mean_time(n, beta))
    assert abs(t.mean() - mean) < Z * np.sqrt(var / runs)
    # the sample variance has relative standard error of about sqrt((kurtosis - 1) / runs);
    # for a sum of exponentials kurtosis <= 9, so 4 standard errors is below 12 %
    assert t.var(ddof=1) == pytest.approx(var, rel=0.12)
