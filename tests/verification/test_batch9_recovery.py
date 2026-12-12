"""Verification of PM-191 spontaneous recovery (engine E1, failure-recovery
rule).

Source: Majdandzic, Podobnik, Buldyrev, Kenett, Havlin, Stanley, 'Spontaneous
recovery in dynamical networks', Nature Physics 10, 34 (2014), with its
Supplementary Information.  Every node suffers an internal failure with
probability p per time step and is internally failed for τ steps after the
most recent one; a node with at most m active neighbours is externally failed
with probability r, for one step (τ' = 1); a node is active when it is failed
in neither way.  p* = 1 − exp(−pτ) is the mean internally failed share.
"""

from __future__ import annotations

import itertools
from math import comb

import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, ensemble, simulate
from unde.engines.e1_recovery import step
from unde.substrates import path, random_regular
from unde.substrates.static import StaticGraph

Floats = NDArray[np.float64]


def _p(share: float, tau: int = 100) -> float:
    return analytic.spontaneous_recovery_internal_probability(share, tau)


# ------------------------------------------------------- one step, by hand
def test_one_step_by_hand() -> None:
    """A path 0-1-2-3 with m = 1 and τ = 3.  Node 1 failed internally one step
    ago; the others are active.  Active neighbours: node 0 has 0, node 1 has
    2, node 2 has 1, node 3 has 1."""
    adjacency = path(4).to_scipy()
    clock = np.array([3, 1, 3, 3], np.int64)
    active = np.array([True, False, True, True])
    draws = np.array([[0.59, 0.0, 0.61, 0.1],     # external failure when below r = 0.6 and at risk
                      [0.5, 0.5, 0.5, 0.19]])     # internal failure when below p = 0.2
    new_clock, outside, now_active = step(clock, active, adjacency, 0.2, 0.6, 1, 3, draws)
    # node 0: at risk (0 active neighbours), 0.59 < r: externally failed
    # node 1: 2 active neighbours > m, so not at risk even with a draw of 0; its clock goes to 2, still failed
    # node 2: at risk (1 active neighbour), 0.61 ≥ r: not failed
    # node 3: at risk and 0.1 < r: externally failed; and 0.19 < p: internally failed anew
    assert new_clock.tolist() == [3, 2, 3, 0]
    assert outside.tolist() == [True, False, False, True]
    assert now_active.tolist() == [False, False, True, False]
    # one more step with no failures: node 1 recovers exactly τ = 3 steps after its failure
    quiet = np.ones((2, 4))
    new_clock, outside, now_active = step(new_clock, now_active, adjacency, 0.2, 0.6, 1, 3, quiet)
    assert new_clock.tolist() == [3, 3, 3, 1] and now_active.tolist() == [True, True, True, False]


def test_a_new_internal_failure_restarts_the_recovery_time() -> None:
    """Supplementary Information A: 'If a node has already failed internally
    and, before it has recovered, a new internal failure hits this node at t,
    then the opportunity for recovery will occur at t + τ'."""
    adjacency = path(2).to_scipy()
    clock, active = np.array([5, 5], np.int64), np.array([True, True])
    hits = {0: (0,), 3: (0,)}   # node 0 is hit at steps 0 and 3; τ = 5, m = 0 never matters (r = 0)
    failed_at = []
    for t in range(12):
        draws = np.ones((2, 2))
        for node in hits.get(t, ()):
            draws[1, node] = 0.0
        clock, _, active = step(clock, active, adjacency, 0.5, 0.0, 0, 5, draws)
        if not active[0]:
            failed_at.append(t)
    assert failed_at == [0, 1, 2, 3, 4, 5, 6, 7]   # recovered at 3 + 5 = 8, not at 0 + 5


# -------------------------------------------- exact chain of a small case
def _exact_distribution(adjacency: Floats, p: float, r: float, m: int, tau: int, failed: tuple[int, ...],
                        steps: int) -> dict[tuple[int, int], float]:
    """Distribution of (internally failed, externally failed only) counts after
    ``steps`` steps, by enumerating every configuration of clocks and external
    failures; written from the source's rules, sharing nothing with the engine."""
    n = adjacency.shape[0]
    node_states = [(c, e) for c in range(tau + 1) for e in (0, 1)]   # clock (τ = not failed), external
    start = tuple((0 if i in failed else tau, 0) for i in range(n))
    dist: dict[tuple[tuple[int, int], ...], float] = {start: 1.0}
    for _ in range(steps):
        new: dict[tuple[tuple[int, int], ...], float] = {}
        for config, w in dist.items():
            active = [c == tau and e == 0 for c, e in config]
            per_node = []
            for i in range(n):
                at_risk = sum(active[j] for j in range(n) if adjacency[i, j]) <= m
                p_ext = r if at_risk else 0.0
                clock = config[i][0]
                options = {}
                for c2, pc in ((0, p), (min(clock + 1, tau), 1 - p)):
                    for e2, pe in ((1, p_ext), (0, 1 - p_ext)):
                        options[(c2, e2)] = options.get((c2, e2), 0.0) + pc * pe
                per_node.append(options)
            for choice in itertools.product(*(o.items() for o in per_node)):
                key = tuple(s for s, _ in choice)
                new[key] = new.get(key, 0.0) + w * float(np.prod([q for _, q in choice]))
        dist = new
    assert all(s in node_states for config in dist for s in config)
    out: dict[tuple[int, int], float] = {}
    for config, w in dist.items():
        key = (sum(c < tau for c, _ in config), sum(c == tau and e == 1 for c, e in config))
        out[key] = out.get(key, 0.0) + w
    return out


@pytest.mark.parametrize(("tau", "m", "steps"), [(2, 1, 4), (3, 0, 5), (1, 2, 3)])
def test_simulated_counts_match_the_exact_markov_chain(tau: int, m: int, steps: int) -> None:
    """A star with a tail (4 nodes), node 3 failed at the start; 30000 runs."""
    g = StaticGraph.from_edges(4, np.array([0, 0, 2]), np.array([1, 2, 3]))
    p, r = 0.25, 0.6
    exact = _exact_distribution(g.to_scipy().toarray(), p, r, m, tau, (3,), steps)
    assert sum(exact.values()) == pytest.approx(1.0)
    runs = 30_000
    out = ensemble("PM-191", g, n=runs, initial=[3], seed=4, max_steps=steps, internal=p, external=r,
                   threshold=m, recovery=tau)
    inside, outside = out.scalars["final_internally_failed"], out.scalars["final_externally_failed"]
    assert np.all(out.scalars["final_active"] + inside + outside == 4)
    for key, q in exact.items():
        seen = float(np.mean((inside == key[0]) & (outside == key[1])))
        assert abs(seen - q) < 5 * np.sqrt(q * (1 - q) / runs) + 1e-9, (key, seen, q)


# ------------------------------------------------ formulas of the source
def test_internally_failed_share_is_p_star() -> None:
    """Supplementary Information B: the mean internally failed share is
    1 − exp(−pτ) (exactly 1 − (1 − p)^τ for whole steps).  Without external
    failures (r = 0) the active share is the rest."""
    g = random_regular(4000, 10, seed=2)
    for share in (0.1, 0.28, 0.6):
        p = _p(share)
        assert analytic.spontaneous_recovery_internal_share(p, 100) == pytest.approx(share, abs=1e-12)
        r = simulate("PM-191", g, initial=1, seed=3, max_steps=3000, internal=p, external=0.0)
        exact = 1 - (1 - p) ** 100
        assert abs(exact - share) < 0.002
        # 1500 late steps of 4000 nodes, correlated over τ = 100 steps: about 15 independent samples,
        # each with standard deviation sqrt(0.25/4000) = 0.008 at most, so 0.008 is about 4 standard errors
        assert r.scalars["late_mean_internally_failed_fraction"] == pytest.approx(exact, abs=0.008)
        assert r.scalars["late_mean_active_fraction"] == pytest.approx(1 - exact, abs=0.008)
        assert r.scalars["final_externally_failed"] == 0


def test_mean_field_solutions_solve_eq_1() -> None:
    """Every returned value satisfies Eq. 1 written out with binomial
    coefficients, for one degree and for a mix of degrees; at point A of the
    source (r = 0.8, p* = 0.28, k = 10, m = 4) the two stable solutions are
    the levels the source reports, <z> about 0.7 and 0.14."""
    def eq_1(a: float, r: float, share: float, degrees: list[int], m: int) -> float:
        total = 0.0
        for k in degrees:
            total += sum(comb(k, k - j) * a ** (k - j) * (1 - a) ** j for j in range(min(m, k) + 1))
        return share + r * (1 - share) * total / len(degrees)

    for r, share, degrees, m in ((0.8, 0.28, [10], 4), (0.9, 0.2, [10], 4), (0.4, 0.5, [10], 4),
                                 (0.7, 0.2, [3, 5, 5, 8, 12], 2)):
        roots = analytic.spontaneous_recovery_mean_field(r, share, degrees, m)
        assert roots
        for a in roots:
            assert eq_1(a, r, share, degrees, m) == pytest.approx(a, abs=1e-10)
    roots = analytic.spontaneous_recovery_mean_field(0.8, 0.28, 10, 4)
    assert len(roots) == 3
    assert 1 - roots[0] == pytest.approx(0.7, abs=0.02) and 1 - roots[2] == pytest.approx(0.14, abs=0.02)
    assert len(analytic.spontaneous_recovery_mean_field(0.4, 0.3, 10, 4)) == 1


# ----------------------------------------------------- figures 1 and 2
@pytest.fixture(scope="module")
def regular() -> StaticGraph:
    return random_regular(20_000, 10, seed=1)


def _level(g: StaticGraph, r: float, share: float, start: str, steps: int = 2000) -> float:
    """Mean active share over the last 300 steps, starting with one node
    failed ('active') or with every node failed ('failed')."""
    n = g.n_nodes
    res = simulate("PM-191", g, initial=(list(range(n)) if start == "failed" else 1), seed=4,
                   max_steps=steps, internal=_p(share), external=r)
    return float(res.series["active"][-300:].mean() / n)


def test_levels_agree_with_the_mean_field_of_eq_1_away_from_the_jumps(regular: StaticGraph) -> None:
    """Fig. 1a (k = 10, m = 4): 'MFT agrees well with simulations, but the
    deviation increases close to discontinuities'.  At points away from the
    jumps the simulated level is within 0.01 of the solution of Eq. 1
    (measured: 0.004 at most), on whichever branch the run starts."""
    for r, share in ((0.4, 0.2), (0.4, 0.7), (0.78, 0.5), (0.9, 0.4)):
        roots = analytic.spontaneous_recovery_mean_field(r, share, 10, 4)
        assert len(roots) == 1
        for start in ("active", "failed"):
            assert _level(regular, r, share, start) == pytest.approx(1 - roots[0], abs=0.01)
    for r, share in ((0.78, 0.2), (0.9, 0.1), (0.9, 0.2)):
        roots = analytic.spontaneous_recovery_mean_field(r, share, 10, 4)
        assert len(roots) == 3
        assert _level(regular, r, share, "active") == pytest.approx(1 - roots[0], abs=0.01)
        assert _level(regular, r, share, "failed") == pytest.approx(1 - roots[2], abs=0.01)


def test_spinodals_of_figure_1b(regular: StaticGraph) -> None:
    """The simulated lines of Fig. 1b (k = 10, m = 4), read from the figure:
    the left one passes r = 0.725 at p* = 0.28 and p* = 0.16 at r = 0.78, the
    right one p* = 0.335 at r = 0.8 and p* = 0.28 at r = 1 (the caption gives
    the last point of the right line; r = 1 also disables recovery).  A run
    started mostly failed recovers on the left of the left line and not on
    its right; a run started active collapses above the right line and not
    below."""
    assert _level(regular, 0.70, 0.28, "failed") > 0.6
    assert _level(regular, 0.75, 0.28, "failed") < 0.3
    assert _level(regular, 0.78, 0.13, "failed") > 0.6
    assert _level(regular, 0.78, 0.19, "failed") < 0.3
    assert _level(regular, 0.80, 0.31, "active") > 0.5
    assert _level(regular, 0.80, 0.36, "active") < 0.2
    assert _level(regular, 1.00, 0.26, "active") > 0.5
    assert _level(regular, 1.00, 0.30, "active") < 0.2


def test_no_hysteresis_below_the_critical_point(regular: StaticGraph) -> None:
    """Critical point at r = 0.637, p* = 0.386 (Fig. 1b caption): for smaller r
    both starts end at the same level; inside the hysteresis region (point A)
    they do not."""
    for share in (0.3, 0.38, 0.45):
        assert _level(regular, 0.55, share, "active") == pytest.approx(_level(regular, 0.55, share, "failed"),
                                                                       abs=0.02)
    assert _level(regular, 0.8, 0.28, "active") - _level(regular, 0.8, 0.28, "failed") > 0.4


def test_a_small_network_flips_between_the_two_levels_of_figure_2a() -> None:
    """N = 100, k = 10, m = 4, r = 0.8, p* = 0.28 (the defaults): 'z flips back
    and forth ... between <z>high ≈ 0.7 in the high-activity phase, and
    <z>low ≈ 0.14 in the low-activity phase', and the distribution of z has
    two peaks.  (How long each phase lasts is not asserted: see the spec.)"""
    g = random_regular(100, 10, seed=1)
    z = simulate("PM-191", g, initial=1, seed=10, max_steps=60_000).series["active"] / 100
    high, low = z[z > 0.45], z[z <= 0.45]
    assert high.size > 500 and low.size > 500
    assert float(high.mean()) == pytest.approx(0.7, abs=0.04)
    assert float(low.mean()) == pytest.approx(0.14, abs=0.03)
    counts, _ = np.histogram(z, bins=np.linspace(0.0, 1.0, 11))
    assert counts[4] < counts[1] and counts[4] < counts[7] and counts[3] < counts[1]  # a dip between two peaks
    # visits to the high level are separate episodes, not one stretch
    ups = int(np.sum((z[1:] > 0.55) & (z[:-1] <= 0.55)))
    assert ups >= 3
