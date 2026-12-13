"""PM-013 Cooperative epidemic (Chen, Ghanbarnejad, Cai, Grassberger 2013).

Four independent checks:

* the engine against the exact solution of the nine-state Markov chain on a
  small graph.  The reference is typed from the paper's Fig. 1 (flow chart
  with rates) and its assumptions (1)-(3), not from the model spec;
* the paper's remark that the diseases evolve independently at cooperativity
  1: the number of nodes that ever had disease A is then distributed as in a
  single SIR epidemic, computed exactly here;
* the rate equations (the paper's Eq. 4, ``analytic.coinfection_final_size``)
  against the statements (a)-(e) of the paper's Numerical Results;
* the engine on a complete graph against those rate equations.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import scipy.sparse as sp
from conftest import P_MIN, Z, chi_square_p, sem
from scipy.sparse.linalg import expm_multiply

import unde
from unde import analytic

STATES = ("S", "A", "B", "AB", "a", "b", "aB", "Ab", "ab")
CODE = {s: i for i, s in enumerate(STATES)}
HAS_A = ("A", "AB", "Ab")  # currently infected with A
HAS_B = ("B", "AB", "aB")
#: Fig. 1: (state, state after catching A, state after catching B, state after recovering from A, from B)
#: None where the event cannot happen.  "first" marks an infection at the base rate alpha.
FLOW = {
    "S": ("A", "B", None, None, "first"),
    "A": (None, "AB", "a", None, "second"),
    "B": ("AB", None, None, "b", "second"),
    "AB": (None, None, "aB", "Ab", None),
    "a": (None, "aB", None, None, "second"),
    "b": ("Ab", None, None, None, "second"),
    "aB": (None, None, None, "ab", None),
    "Ab": (None, None, "ab", None, None),
    "ab": (None, None, None, None, None),
}

# a triangle with a tail
EDGES = [(0, 1), (1, 2), (0, 2), (2, 3)]
N = 4
NODE_A, NODE_B = 1, 3
PARAMS = {"beta": 0.9, "cooperativity": 3.0, "gamma": 0.8}
T_END = 1.5
N_RUNS = 40_000


def _neighbours() -> list[list[int]]:
    nbrs: list[list[int]] = [[] for _ in range(N)]
    for a, b in EDGES:
        nbrs[a].append(b)
        nbrs[b].append(a)
    return nbrs


def exact_distribution(alpha: float, cooperativity: float, recovery: float, t_end: float) -> np.ndarray:
    """Probability of every configuration (9^N of them) at ``t_end``."""
    nbrs = _neighbours()
    configs = list(itertools.product(range(9), repeat=N))
    index = {c: i for i, c in enumerate(configs)}
    rows, cols, vals = [], [], []

    def add(i: int, c: tuple[int, ...], v: int, to: str, rate: float) -> None:
        d = list(c)
        d[v] = CODE[to]
        rows.append(i)
        cols.append(index[tuple(d)])
        vals.append(rate)

    for c in configs:
        i = index[c]
        for v in range(N):
            s = STATES[c[v]]
            get_a, get_b, lose_a, lose_b, which = FLOW[s]
            rate = alpha if which == "first" else alpha * cooperativity
            n_a = sum(1 for u in nbrs[v] if STATES[c[u]] in HAS_A)
            n_b = sum(1 for u in nbrs[v] if STATES[c[u]] in HAS_B)
            if get_a is not None and n_a:
                add(i, c, v, get_a, rate * n_a)
            if get_b is not None and n_b:
                add(i, c, v, get_b, rate * n_b)
            if lose_a is not None:
                add(i, c, v, lose_a, recovery)
            if lose_b is not None:
                add(i, c, v, lose_b, recovery)
    q = sp.csr_matrix((vals, (rows, cols)), shape=(len(configs), len(configs)))
    q = q - sp.diags(np.asarray(q.sum(axis=1)).ravel())
    start = [CODE["S"]] * N
    start[NODE_A], start[NODE_B] = CODE["A"], CODE["B"]
    p0 = np.zeros(len(configs))
    p0[index[tuple(start)]] = 1.0
    p = expm_multiply(q.T.tocsc() * t_end, p0)
    assert abs(p.sum() - 1.0) < 1e-9
    return np.asarray(p)


def _graph() -> unde.StaticGraph:
    src, dst = zip(*EDGES, strict=True)
    return unde.StaticGraph.from_edges(N, src, dst)


def test_matches_exact_markov_chain() -> None:
    p = exact_distribution(PARAMS["beta"], PARAMS["cooperativity"], PARAMS["gamma"], T_END)
    configs = np.array(list(itertools.product(range(9), repeat=N)))
    counts = np.stack([(configs == k).sum(axis=1) for k in range(9)], axis=1)
    mean = p @ counts
    dist: dict[tuple[int, ...], float] = {}
    for row, pc in zip(counts, p, strict=True):
        key = tuple(int(v) for v in row)
        dist[key] = dist.get(key, 0.0) + float(pc)

    ens = unde.ensemble("PM-013", _graph(), PARAMS, n=N_RUNS, initial=[NODE_A, NODE_B], seed=2026,
                        max_time=T_END)
    for i, s in enumerate(STATES):
        x = ens.scalars[f"final_{s}"].astype(np.float64)
        assert abs(x.mean() - mean[i]) < Z * sem(x), (s, x.mean(), mean[i], sem(x))

    keys = sorted(dist)
    lookup = {key: j for j, key in enumerate(keys)}
    observed = np.zeros(len(keys))
    table = np.stack([ens.scalars[f"final_{s}"] for s in STATES], axis=1)
    for row in table:
        key = tuple(int(v) for v in row)
        assert dist.get(key, 0.0) > 0.0, f"engine produced counts {key} that cannot occur"
        observed[lookup[key]] += 1
    assert chi_square_p(observed, np.array([dist[key] for key in keys])) > P_MIN


def _sir_final_size_distribution(beta: float, gamma: float, seed: int) -> np.ndarray:
    """Exact distribution of the number of nodes ever infected in an SIR
    epidemic on the test graph, from the embedded jump chain of the Markov
    process (states: 0 susceptible, 1 infected, 2 removed)."""
    nbrs = _neighbours()
    out = np.zeros(N + 1)

    def walk(c: tuple[int, ...], prob: float) -> None:
        moves: list[tuple[tuple[int, ...], float]] = []
        for v in range(N):
            if c[v] == 1:
                moves.append(((*c[:v], 2, *c[v + 1:]), gamma))
            elif c[v] == 0:
                k = sum(1 for u in nbrs[v] if c[u] == 1)
                if k:
                    moves.append(((*c[:v], 1, *c[v + 1:]), beta * k))
        if not moves:
            out[sum(1 for x in c if x == 2)] += prob
            return
        total = sum(r for _, r in moves)
        for d, r in moves:
            walk(d, prob * r / total)

    start = [0] * N
    start[seed] = 1
    walk(tuple(start), 1.0)
    return out


def test_without_cooperation_each_disease_is_an_sir() -> None:
    """'For C = 1 the two diseases evolve independently' (paper, before
    Numerical Results): each is then an ordinary SIR epidemic."""
    beta, gamma = 1.1, 0.7
    ens = unde.ensemble("PM-013", _graph(), beta=beta, cooperativity=1.0, gamma=gamma, n=N_RUNS,
                        initial=[NODE_A, NODE_B], seed=11)
    assert np.all(ens.stop_reasons == "absorbed")
    sc = ens.scalars
    had_a = sc["final_a"] + sc["final_ab"]  # at the end nobody is infected
    had_b = sc["final_b"] + sc["final_ab"]
    assert np.all(sc["final_A"] + sc["final_B"] + sc["final_AB"] + sc["final_aB"] + sc["final_Ab"] == 0)
    for had, seed in ((had_a, NODE_A), (had_b, NODE_B)):
        exact = _sir_final_size_distribution(beta, gamma, seed)
        assert abs(exact.sum() - 1.0) < 1e-12
        observed = np.bincount(had, minlength=N + 1).astype(float)
        assert chi_square_p(observed, exact) > P_MIN
    # independence: the joint distribution is the product of the two
    joint = np.zeros((N + 1, N + 1))
    np.add.at(joint, (had_a, had_b), 1)
    product = np.outer(_sir_final_size_distribution(beta, gamma, NODE_A),
                       _sir_final_size_distribution(beta, gamma, NODE_B))
    assert chi_square_p(joint.ravel(), product.ravel()) > P_MIN


def test_rate_equations_reproduce_the_papers_statements() -> None:
    """Statements (a)-(e) of the paper's Numerical Results, and its Eq. 5."""
    size = analytic.coinfection_final_size
    # C = 1: independent diseases, each with the classical final size r = 1 - exp(-alpha r),
    # so R = 1 - (1 - r)^2 as the initial share tends to zero
    r = analytic.final_size_mean_field(1.5)
    assert size(1.5, 1.0, 1e-7) == pytest.approx(1.0 - (1.0 - r) ** 2, abs=1e-6)

    # (a) C < 2: continuous transition at alpha = 1 with exponent 1;
    # (b) C = 2: threshold still 1, exponent 1/2.  Slopes of log R against log(alpha - 1)
    # between alpha - 1 = 0.01 and 0.02 for a vanishing initial share; they are asymptotic
    # exponents, so agreement to 0.1 is asked for.
    def slope(c: float) -> float:
        return float(np.log(size(1.02, c, 1e-8) / size(1.01, c, 1e-8)) / np.log(2.0))

    assert slope(1.0) == pytest.approx(1.0, abs=0.1)
    assert slope(2.0) == pytest.approx(0.5, abs=0.1)

    # (c) C > 2: a jump at some alpha between 1/2 and 1; none for C <= 2
    eps = 0.005
    alphas = np.arange(0.5, 1.1001, 0.004)

    def largest_step(c: float, e: float) -> tuple[float, float]:
        v = np.array([size(a, c, e) for a in alphas])
        i = int(np.argmax(np.diff(v)))
        return float(v[i + 1] - v[i]), float(alphas[i])

    for c in (0.1, 1.0, 2.0):
        assert largest_step(c, eps)[0] < 0.03
    where = {}
    for c in (5.0, 15.0, 60.0):
        jump, at = largest_step(c, eps)
        assert jump > 0.3 and 0.5 < at < 1.0, (c, jump, at)
        where[c] = at
    # stronger cooperativity lowers the threshold (Fig. 2a)
    assert where[60.0] < where[15.0] < where[5.0]
    # Eq. 5: the threshold moves up towards 1 as the initial share shrinks (Fig. 2b)
    jump, at = largest_step(5.0, 1e-4)
    assert jump > 0.3 and where[5.0] < at < 1.0

    # (e) no epidemic below alpha = 1/2 for a small initial share, however strong the cooperation
    for c in (160.0, 1e4):
        assert size(0.45, c, 1e-4) < 5e-4


# cooperativity, alpha: independent diseases, weak cooperation, and both sides of the jump at C = 5
CASES = [(1.0, 1.5), (0.1, 1.5), (5.0, 1.0), (5.0, 0.6)]


@pytest.mark.parametrize(("cooperativity", "alpha"), CASES)
def test_complete_graph_follows_rate_equations(cooperativity: float, alpha: float) -> None:
    """On a complete graph of N nodes with beta = alpha / N every carrier
    meets the whole population at total rate alpha, which is the paper's
    well-mixed model; the share that had at least one disease must approach
    1 - S(infinity) of its Eq. 4 with the same initial share.  The cases stay
    away from the jump, where single runs fall on either side of it.  The
    difference between a finite population and the rate equations is of order
    1/N, below the statistical error allowed here."""
    n, eps, runs = 2000, 0.02, 40
    g = unde.graphs.complete(n)
    ens = unde.ensemble("PM-013", g, beta=alpha / n, cooperativity=cooperativity, n=runs,
                        initial=int(eps * n), seed=3)
    assert np.all(ens.stop_reasons == "absorbed")
    had_one = 1.0 - ens.scalars["final_S"] / n
    expected = analytic.coinfection_final_size(alpha, cooperativity, eps)
    assert abs(had_one.mean() - expected) < Z * sem(had_one), (had_one.mean(), expected, sem(had_one))
