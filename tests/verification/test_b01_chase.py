"""Verification of PM-534 Chase-escape (compartmental rule of engine E1).

Source: Kordzakhia, 'The Escape Model on a Homogeneous Tree', Electron.
Commun. Probab. 10 (2005), read as arXiv:math/0412392v1.  A vacant site is
colonised by type 1 at rate 1 per type-1 neighbour; vacant and type-1 sites
flip to type 2 at rate lambda per type-2 neighbour; type 2 stays forever.

The exact references are written from the source's text and share no code
with the engine.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import exp, factorial

import numpy as np
import pytest

from unde import analytic, ensemble
from unde.substrates.static import StaticGraph

# a small tree: 0 - 1, 0 - 2, 1 - 3, 1 - 4, 2 - 5, 5 - 6
_EDGES = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (5, 6)]
_N = 7


def _small() -> StaticGraph:
    return StaticGraph.from_edges(_N, [a for a, _ in _EDGES], [b for _, b in _EDGES])


def _tree(d: int, depth: int) -> tuple[StaticGraph, np.ndarray]:
    """The homogeneous tree of degree d + 1 cut at ``depth``; node 0 is the root."""
    a: list[int] = []
    b: list[int] = []
    level = [0]
    frontier = [0]
    nxt = 1
    for k in range(depth):
        new = []
        for u in frontier:
            for _ in range(d + 1 if u == 0 else d):
                a.append(u)
                b.append(nxt)
                level.append(k + 1)
                new.append(nxt)
                nxt += 1
        frontier = new
    return StaticGraph.from_edges(nxt, a, b), np.array(level)


def _ever_type1(lam: Fraction, start: tuple[int, ...]) -> list[Fraction]:
    """P(node k is ever of type 1), by the embedded jump chain of the rates
    in Sec. 1 (0 vacant, 1 type 1, 2 type 2)."""
    nb: list[list[int]] = [[] for _ in range(_N)]
    for x, y in _EDGES:
        nb[x].append(y)
        nb[y].append(x)

    @lru_cache(maxsize=None)
    def moves(s: tuple[int, ...]) -> tuple[tuple[tuple[int, ...], Fraction], ...]:
        out = []
        for k in range(_N):
            n1 = sum(1 for j in nb[k] if s[j] == 1)
            n2 = sum(1 for j in nb[k] if s[j] == 2)
            if s[k] == 0 and n1:
                out.append((s[:k] + (1,) + s[k + 1:], Fraction(n1)))
            if s[k] in (0, 1) and n2:
                out.append((s[:k] + (2,) + s[k + 1:], lam * n2))
        return tuple(out)

    @lru_cache(maxsize=None)
    def h(s: tuple[int, ...], k: int) -> Fraction:
        if s[k] == 1:
            return Fraction(1)
        if s[k] == 2:
            return Fraction(0)
        mv = moves(s)
        if not mv:
            return Fraction(0)
        total = sum(r for _, r in mv)
        return sum((r / total) * h(t, k) for t, r in mv)

    return [h(start, k) for k in range(_N)]


@pytest.mark.parametrize("lam", [Fraction(3, 2), Fraction(4)])
def test_escape_matches_the_exact_chain_on_a_small_tree(lam: Fraction) -> None:
    """Type 1 starts on node 0 and type 2 on node 1; the share of runs in
    which each node is ever of type 1 against the exact probability."""
    start = (1, 2, 0, 0, 0, 0, 0)
    exact = _ever_type1(lam, start)
    assert exact[0] == 1 and exact[1] == 0 and exact[3] == 0
    n = 40_000
    e = ensemble("PM-534", _small(), n=n, seed=4, initial=[0, 1], params={"lambda": float(lam)},
                 keep_node_times=True)
    assert set(e.stop_reasons.tolist()) == {"absorbed"}
    assert np.all(e.scalars["final_type 2"] == _N)  # type 2 takes every node in the end
    freq = np.isfinite(e.node["first_activation_time"]).mean(axis=0)
    for k in range(_N):
        p = float(exact[k])
        assert abs(freq[k] - p) <= 5 * np.sqrt(p * (1 - p) / n) + 1e-12, (k, freq[k], p)


@pytest.mark.parametrize("d", [2, 3])
def test_richardson_level_counts_match_the_gamma_law_of_section_3(d: int) -> None:
    """With type 1 alone (one initial node) the model is the Richardson model:
    a vertex at distance n is occupied by time t when a sum of n rate-1
    exponentials is at most t, so E N_n(t) = (d + 1) d^(n-1) P(Gamma(n) <= t)."""
    g, level = _tree(d, 5)
    n_runs = 3000
    e = ensemble("PM-534", g, n=n_runs, seed=8, initial=[0], keep_node_times=True)
    ft = e.node["first_activation_time"]
    for n in (1, 3, 5):
        for t in (1.0, 3.0, 6.0):
            counts = (ft[:, level == n] <= t).sum(axis=1)
            erlang = 1 - sum(exp(-t) * t ** k / factorial(k) for k in range(n))
            mean = (d + 1) * d ** (n - 1) * erlang
            assert abs(analytic.richardson_level_mean(n, t, d) - mean) < 1e-9
            se = counts.std() / np.sqrt(n_runs) + 1e-9
            assert abs(counts.mean() - mean) < 5 * se + 1e-6, (n, t, counts.mean(), mean)


def test_escape_survival_changes_at_lambda_c() -> None:
    """Theorem 1 on the tree with d = 2 (lambda_c = 3 + sqrt 8 = 5.83), cut at
    depth 12: from type 1 at the root and type 2 on a neighbour, type 1
    reaches the last level in a share of runs that stays put with the depth
    below lambda_c and falls to zero above."""
    assert abs(analytic.escape_lambda_c(2) - (3 + 8 ** 0.5)) < 1e-12
    g, level = _tree(2, 12)

    def reach(lam: float, depth: int) -> float:
        e = ensemble("PM-534", g, n=600, seed=1, initial=[0, 1], params={"lambda": lam},
                     keep_node_times=True)
        return float(np.any(np.isfinite(e.node["first_activation_time"][:, level == depth]),
                            axis=1).mean())

    low8, low12 = reach(2.0, 8), reach(2.0, 12)
    assert low12 > 0.15 and low12 > 0.7 * low8
    assert reach(9.0, 12) < 0.01 and reach(15.0, 12) == 0.0
    assert reach(9.0, 2) > 0.05  # above lambda_c type 1 still gets some way before it dies out


def test_escape_growth_profile_and_speeds_of_sections_3_and_4() -> None:
    """g has its minimum at (lambda + 1)/2 with value log((lambda + 1)^2 /
    (4 lambda d)), which is negative exactly below lambda_c; the Richardson
    speeds a < 1 < b are the roots of f, with a(d) log d -> 1 and b(d)/d -> e."""
    for d in (2, 3, 5):
        lc = analytic.escape_lambda_c(d)
        for lam in (1.5, 0.9 * lc, 1.1 * lc, 3 * lc):
            c0 = (lam + 1) / 2
            g0 = analytic.escape_growth_profile(c0, lam, d)
            assert abs(g0 - np.log((lam + 1) ** 2 / (4 * lam * d))) < 1e-12
            grid = np.linspace(0.05, 4 * lam, 4001)
            vals = [analytic.escape_growth_profile(c, lam, d) for c in grid]
            assert min(vals) >= g0 - 1e-12
            assert (g0 < 0) == (lam < lc)
        a, b = analytic.richardson_speeds(d)
        assert 0 < a < 1 < b
    gaps = []
    for d in (1e4, 1e8, 1e16, 1e32, 1e64):
        a, b = analytic.richardson_speeds(d)
        gaps.append(abs(a * np.log(d) - 1))
        assert abs(b / d - np.e) < 1e-3
    assert all(x > y for x, y in zip(gaps, gaps[1:], strict=False)) and gaps[-1] < 0.05
