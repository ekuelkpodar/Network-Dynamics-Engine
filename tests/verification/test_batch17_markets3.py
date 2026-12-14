"""Verification of the network coordination game (PM-056) against Morris,
'Contagion', Review of Economic Studies 67, 57-78 (2000), and of liquidity
hoarding (PM-138) against Gai, Haldane and Kapadia, 'Complexity,
concentration and contagion', Journal of Monetary Economics 58, 453-470
(2011), read in the authors' version of 1 August 2011.
"""

from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from unde import analytic, simulate
from unde.substrates import StaticGraph, directed_random, erdos_renyi, ring


# ----------------------------------------------------------------- helpers
def _neighbours(graph: StaticGraph) -> list[list[int]]:
    return [[int(v) for v in graph.indices[graph.indptr[u]:graph.indptr[u + 1]]]
            for u in range(graph.n_nodes)]


def _lenders(graph: StaticGraph) -> list[list[int]]:
    return [[int(v) for v in graph.in_indices[graph.in_indptr[u]:graph.in_indptr[u + 1]]]
            for u in range(graph.n_nodes)]


def _operator(nbrs: list[list[int]], group: frozenset[int], q: Fraction) -> frozenset[int]:
    """Morris's best response operator in exact arithmetic: the players with at
    least the share q of their neighbours in the group (a player without
    neighbours stays where it is)."""
    out = set()
    for x, around in enumerate(nbrs):
        if not around:
            if x in group:
                out.add(x)
        elif Fraction(sum(1 for y in around if y in group), len(around)) >= q:
            out.add(x)
    return frozenset(out)


def _torus(side: int, dims: int, reach: int, nearest_only: bool = False) -> tuple[StaticGraph, NDArray[np.int64]]:
    """A lattice with periodic boundaries in which every site is linked to all
    sites at most ``reach`` steps away in every dimension (Morris's Example 3),
    or to its nearest neighbours only (Example 2).  Returns the graph and the
    coordinates of every node."""
    coords = np.array(list(itertools.product(range(side), repeat=dims)), np.int64)
    index = np.arange(side**dims).reshape((side,) * dims)
    offsets: list[tuple[int, ...]]
    if nearest_only:
        offsets = [tuple(int(i == d) for i in range(dims)) for d in range(dims)]
    else:
        zero = (0,) * dims
        offsets = [o for o in itertools.product(range(-reach, reach + 1), repeat=dims) if o > zero]
    src, dst = [], []
    for o in offsets:
        there = (coords + np.array(o)) % side
        src.append(index.ravel())
        dst.append(index[tuple(there.T)])
    return StaticGraph.from_edges(side**dims, np.concatenate(src), np.concatenate(dst)), coords


def _ball(coords: NDArray[np.int64], side: int, radius: float) -> list[int]:
    centre = side // 2
    return [int(i) for i in np.flatnonzero(((coords - centre) ** 2).sum(axis=1) <= radius**2)]


# ------------------------------------------------- PM-056 coordination game
def test_best_reply_operator_matches_exact_set_calculation() -> None:
    """The run follows the source's operator Pi_q (Sec. 2), and Pi+_q (Sec. 5),
    period by period, on random graphs, with thresholds at which players are
    exactly indifferent (the source's tie rule: action 1)."""
    cases = 0
    for seed, q in itertools.product(range(6), (Fraction(1, 4), Fraction(1, 3), Fraction(1, 2),
                                                Fraction(2, 5), Fraction(3, 10), Fraction(2, 3))):
        graph = erdos_renyi(40, 4.0, seed=seed)
        nbrs = _neighbours(graph)
        start = [int(i) for i in np.random.default_rng(seed).choice(40, size=12, replace=False)]
        for revision in ("best-reply", "keep-action-1"):
            group = frozenset(start)
            sizes = [len(group)]
            seen = [group]
            period = 0
            for _ in range(200):
                new = _operator(nbrs, group, q)
                if revision == "keep-action-1":
                    new = new | group
                if new == group:
                    period = 1
                    break
                sizes.append(len(new))
                group = new
                if len(seen) >= 2 and group == seen[-2]:
                    period = 2
                    break
                seen.append(group)
            run = simulate("PM-056", graph, initial=start, q=float(q), revision=revision)
            assert period in (1, 2) and run.stop_reason == "absorbed"
            assert run.scalars["period"] == period
            # the recorded series repeats its last value once, at the end
            assert [int(x) for x in run.series["action 1"][:len(sizes)]] == sizes
            assert frozenset(int(i) for i in np.flatnonzero(run.node["final_state"])) == group
            ties = any(around and Fraction(sum(1 for y in around if y in g), len(around)) == q
                       for g in seen for around in nbrs)
            cases += int(ties)
    assert cases > 20, "the comparison must include exact ties"


def test_line_examples_of_the_source() -> None:
    """Example 1 and Sec. 7 of the source, on a ring standing in for the line."""
    n = 60
    line = ring(n)
    # 'if two neighbours x and x+1 initially choose action 1, players x-1, x, x+1 and x+2 must all
    # choose action 1 in the next period [...] and so on': two more players per period, q < 1/2
    spread = simulate("PM-056", line, initial=[10, 11], q=0.4)
    assert spread.scalars["contagion"] == 1 and spread.scalars["period"] == 1
    assert [int(x) for x in spread.series["action 1"][:n // 2]] == list(range(2, n + 1, 2))
    # the contagion threshold of the line is 1/2, and at 1/2 exactly the tie goes to action 1
    assert analytic.coordination_threshold_lattice(1, 1) == Fraction(1, 2)
    assert simulate("PM-056", line, initial=[10, 11], q=0.5).scalars["contagion"] == 1
    # 'if q > 1/2, no player switches to action 1 unless both neighbours are already choosing 1'
    for start in ([10, 11], list(range(10, 30)), list(range(0, n, 2))):
        stuck = simulate("PM-056", line, initial=start, q=0.51, revision="keep-action-1")
        two_sided = [x for x in range(n) if x not in start and (x - 1) % n in start and (x + 1) % n in start]
        assert stuck.scalars["n_action_1"] == len(start) + len(two_sided)
    # Sec. 7: 'if players are arranged in a line and odd players choose action 1 and even players
    # choose action 0 [...] best response dynamics will lead to a two cycle'
    odd = list(range(1, n, 2))
    cycle = simulate("PM-056", line, initial=odd, q=0.4)
    assert cycle.stop_reason == "absorbed" and cycle.scalars["period"] == 2
    assert cycle.scalars["equilibrium"] == 0 and cycle.scalars["n_action_1"] == n // 2
    assert np.all(cycle.series["nodes that changed"][1:] == n)


@pytest.mark.parametrize(("dims", "reach", "side", "radius", "expected"), [
    (1, 1, 60, 1.0, Fraction(1, 2)), (1, 2, 60, 2.0, Fraction(1, 2)), (1, 3, 80, 3.0, Fraction(1, 2)),
    (2, 1, 40, 2.0, Fraction(3, 8)), (2, 2, 50, 6.0, Fraction(5, 12)), (2, 3, 60, 12.0, Fraction(7, 16)),
    (3, 1, 16, 4.0, Fraction(9, 26)),
])
def test_contagion_thresholds_of_lattices_table_1(dims: int, reach: int, side: int, radius: float,
                                                  expected: Fraction) -> None:
    """Table 1 of the source: the contagion threshold of the lattice with
    interaction up to n steps in each of m dimensions is n (2n+1)^(m-1) /
    ((2n+1)^m - 1).  At exactly that q action 1 spreads from a small ball to
    every site; just above it, a ball does not spread and not even all sites
    outside a band of n + 1 layers can convert the band (the cohesive group of
    the source's Sec. 4.1 and Corollary 1)."""
    xi = analytic.coordination_threshold_lattice(dims, reach)
    assert xi == expected
    graph, coords = _torus(side, dims, reach)
    assert int(np.diff(graph.indptr).min()) == int(np.diff(graph.indptr).max()) == (2 * reach + 1) ** dims - 1
    start = _ball(coords, side, radius)
    assert len(start) < graph.n_nodes / 6
    at = simulate("PM-056", graph, initial=start, q=float(xi))
    assert at.scalars["contagion"] == 1 and at.scalars["period"] == 1
    # the sequence grows from this ball (Lemma 2, property 4): nobody goes back
    assert np.all(np.diff(at.series["action 1"]) >= 0)
    above = float(xi) + 1e-6
    for revision in ("best-reply", "keep-action-1"):
        held = simulate("PM-056", graph, initial=start, q=above, revision=revision)
        assert held.scalars["contagion"] == 0 and held.scalars["n_action_1"] < graph.n_nodes / 2
    band = coords[:, 0] <= reach
    outside = [int(i) for i in np.flatnonzero(~band)]
    nbrs = _neighbours(graph)
    cohesion = min(Fraction(sum(1 for y in nbrs[x] if band[y]), len(nbrs[x])) for x in np.flatnonzero(band))
    assert cohesion == 1 - xi
    kept = simulate("PM-056", graph, initial=outside, q=above)
    assert kept.stop_reason == "absorbed" and not np.any(kept.node["ever_action_1"][band])
    # at the threshold itself the same band is converted
    assert simulate("PM-056", graph, initial=outside, q=float(xi)).scalars["contagion"] == 1


def test_nearest_neighbour_lattices_example_2() -> None:
    """Example 2: with nearest-neighbour interaction in m dimensions the
    contagion threshold is 1 / (2 m)."""
    for dims, side in ((2, 30), (3, 12)):
        xi = analytic.coordination_threshold_lattice(dims, nearest_only=True)
        assert xi == Fraction(1, 2 * dims)
        graph, coords = _torus(side, dims, 1, nearest_only=True)
        assert set(np.diff(graph.indptr).tolist()) == {2 * dims}
        pair = [0, 1]
        assert simulate("PM-056", graph, initial=pair, q=float(xi)).scalars["contagion"] == 1
        band = coords[:, 0] <= 1
        outside = [int(i) for i in np.flatnonzero(~band)]
        kept = simulate("PM-056", graph, initial=outside, q=float(xi) + 1e-6)
        assert not np.any(kept.node["ever_action_1"][band])
        assert simulate("PM-056", graph, initial=pair, q=float(xi) + 1e-6).scalars["n_action_1"] == 0


def test_contagion_threshold_of_regions() -> None:
    """Example 4: regions of m players on a line, everybody linked to the rest
    of the region and to one player in each neighbouring region; threshold
    1 / (m + 1).  The network is built here from the source's definition."""
    for m in (2, 3, 5):
        regions = 30
        src, dst = [], []
        for r, a in itertools.product(range(regions), range(m)):
            for b in range(a + 1, m):
                src.append(r * m + a)
                dst.append(r * m + b)
            src.append(r * m + a)
            dst.append(((r + 1) % regions) * m + a)
        graph = StaticGraph.from_edges(regions * m, src, dst)
        assert set(np.diff(graph.indptr).tolist()) == {m + 1}
        xi = analytic.coordination_threshold_regions(m)
        assert xi == Fraction(1, m + 1)
        one_region = list(range(m))
        spread = simulate("PM-056", graph, initial=one_region, q=float(xi))
        assert spread.scalars["contagion"] == 1
        assert int(spread.series["action 1"][1]) == 3 * m  # the two neighbouring regions follow at once
        # above the threshold a pair of neighbouring regions is cohesive enough to hold out
        # against everybody else (Sec. 4.1: it is m/(m+1)-cohesive)
        pair = np.arange(regions * m) < 2 * m
        kept = simulate("PM-056", graph, initial=[int(i) for i in np.flatnonzero(~pair)], q=float(xi) + 1e-6)
        assert not np.any(kept.node["ever_action_1"][pair])
        assert kept.scalars["cohesion_action_0"] == pytest.approx(m / (m + 1))
        assert simulate("PM-056", graph, initial=one_region, q=float(xi) + 1e-6).scalars["contagion"] == 0


def test_contagion_threshold_of_hierarchy() -> None:
    """Example 5: every player has m subordinates and one superior; threshold
    1 / (m + 1).  The source's hierarchy is infinite; here it is cut after a
    number of levels, so the players of the last level have their superior as
    only neighbour (they follow it at any q)."""
    for m, levels in ((2, 8), (3, 6)):
        parent = [0]
        for node in range(1, sum(m**k for k in range(levels))):
            parent.append((node - 1) // m)
        n = len(parent)
        graph = StaticGraph.from_edges(n, list(range(1, n)), parent[1:])
        xi = analytic.coordination_threshold_hierarchy(m)
        assert xi == Fraction(1, m + 1)
        # the root and one subordinate: each has the other, which is enough at the threshold
        spread = simulate("PM-056", graph, initial=[0, 1], q=float(xi))
        assert spread.scalars["contagion"] == 1 and spread.scalars["period"] == 1
        # 'any group consisting of all direct or indirect subordinates of some player' (that
        # player included) 'will be m/(m+1)-cohesive': above the threshold it holds out
        below = np.zeros(n, bool)
        below[1] = True
        for node in range(2, n):
            below[node] = below[parent[node]]
        kept = simulate("PM-056", graph, initial=[int(i) for i in np.flatnonzero(~below)], q=float(xi) + 1e-6)
        assert not np.any(kept.node["ever_action_1"][below])
        assert kept.scalars["cohesion_action_0"] == pytest.approx(m / (m + 1))
        assert simulate("PM-056", graph, initial=[0, 1], q=float(xi) + 1e-6).scalars["contagion"] == 0


def test_cohesive_group_never_switches_and_no_contagion_above_one_half() -> None:
    """Two statements of the source that hold on finite networks as they
    stand.  (1) A group on action 0 that is more than (1 - q)-cohesive never
    switches (the argument under Proposition 1).  (2) Lemma 4: for q above
    1/2, the monotone operator started from a group X reaches at most
    (M + 1) #X players, M being the largest number of neighbours; the bound
    1/2 on every contagion threshold (Proposition 3) rests on the same count."""
    rng = np.random.default_rng(5)
    checked = 0
    for seed in range(8):
        graph = erdos_renyi(300, 6.0, seed=seed)
        nbrs = _neighbours(graph)
        most = max(len(a) for a in nbrs)
        for q in (0.51, 0.6, 0.75):
            start = [int(i) for i in rng.choice(300, size=10, replace=False)]
            grown = simulate("PM-056", graph, initial=start, q=q, revision="keep-action-1")
            assert grown.scalars["n_action_1"] <= (most + 1) * len(start)
            assert grown.scalars["contagion"] == 0
        # where a monotone run stops, the group left on action 0 is strictly more than
        # (1 - q)-cohesive (nobody in it wants to switch); it must then hold out in a best-reply
        # run in which every other node starts on action 1
        for num in (7, 9):
            exact = Fraction(num, 20)
            grown = simulate("PM-056", graph, initial=20, seed=seed, q=float(exact), revision="keep-action-1")
            zero = (grown.node["final_state"] == 0) & (np.diff(graph.indptr) > 0)
            if not zero.any():
                continue
            left = grown.node["final_state"] == 0
            cohesion = min(Fraction(sum(1 for y in nbrs[x] if left[y]), len(nbrs[x])) for x in np.flatnonzero(zero))
            assert cohesion > 1 - exact
            again = simulate("PM-056", graph, initial=[int(i) for i in np.flatnonzero(~left)], q=float(exact))
            assert not np.any(again.node["ever_action_1"][left])
            checked += 1
    assert checked >= 8


def test_monotone_operator_spreads_where_best_replies_die_out() -> None:
    """Sec. 5: there are finite groups from which the best response operator
    reaches only finitely many players although the monotone operator reaches
    everybody, and then a larger finite group spreads under best responses
    too (Lemma 2).  Worked here on the line with interaction up to two steps
    (4 neighbours) at q = 1/2: from {x, x+1} best replies alternate between
    {x, x+1} and {x-1, x+2} for ever."""
    graph, _ = _torus(40, 1, 2)
    blink = simulate("PM-056", graph, initial=[20, 21], q=0.5)
    assert blink.scalars["period"] == 2 and blink.scalars["ever_action_1"] == 4
    assert [int(x) for x in blink.series["action 1"]] == [2, 2, 2]
    assert sorted(np.flatnonzero(blink.node["ever_action_1"]).tolist()) == [19, 20, 21, 22]
    kept = simulate("PM-056", graph, initial=[20, 21], q=0.5, revision="keep-action-1")
    assert kept.scalars["contagion"] == 1
    assert [int(x) for x in kept.series["action 1"][:4]] == [2, 4, 6, 8]
    larger = simulate("PM-056", graph, initial=[20, 21, 22], q=0.5)
    assert larger.scalars["contagion"] == 1 and larger.scalars["period"] == 1


# ------------------------------------------------- PM-138 liquidity hoarding
def _reference_hoarding(graph: StaticGraph, start: list[int], *, liquid: Any, collateral: Any, reverse_repo: Any,
                        interbank: Any, h0: Fraction, h: Fraction, own: Any, shock: Any,
                        lam: Fraction) -> list[int | None]:
    """Eq. 1 of the source evaluated literally, in exact arithmetic, for every
    bank in every round.  Returns the round in which each bank began to hoard."""
    n = graph.n_nodes
    lenders = _lenders(graph)

    def per_bank(x: Any) -> list[Fraction]:
        return list(x) if isinstance(x, list) else [x] * n

    a_l, a_c, a_rr, l_ib, h_i, eps = (per_bank(x) for x in (liquid, collateral, reverse_repo, interbank,
                                                           own, shock))
    repo = [(1 - h0) * a_c[i] + a_rr[i] for i in range(n)]  # Eq. 4
    when: list[int | None] = [None] * n
    for i in start:
        when[i] = 0

    def liquid_now(i: int, hoarding: set[int]) -> bool:
        mu = Fraction(sum(1 for j in lenders[i] if j in hoarding), len(lenders[i])) if lenders[i] else Fraction(0)
        left = (a_l[i] + (1 - h - h_i[i]) * a_c[i] + (1 - h - h_i[i]) / (1 - h) * a_rr[i]
                - repo[i] - lam * mu * l_ib[i] - eps[i])
        return bool(left > 0)

    for i in range(n):
        if when[i] is None and not liquid_now(i, set()):
            when[i] = 0
    for step in range(1, n + 2):
        hoarding = {i for i in range(n) if when[i] is not None}
        new = [i for i in range(n) if when[i] is None and not liquid_now(i, hoarding)]
        if not new:
            break
        for i in new:
            when[i] = step
    return when


def test_hoarding_on_hand_worked_networks() -> None:
    """Small networks worked by hand from Eq. 1.  With the baseline values a
    bank can lose 2% of its balance sheet and owes 15% to its lenders, so it
    hoards once 2/15 of its lenders do."""
    # 0 lends to 1, 2, 3; 1 lends to 4; 2 lends to 4; 3 lends to 5; 5 lends to 0; 6 lends to nobody
    # and borrows from nobody
    edges = [(0, 1), (0, 2), (0, 3), (1, 4), (2, 4), (3, 5), (5, 0)]
    graph = StaticGraph.from_edges(7, [u for u, _ in edges], [v for _, v in edges], directed=True)
    run = simulate("PM-138", graph, initial=[0])
    assert run.stop_reason == "absorbed"
    assert run.node["hoarding_round"][:6].tolist() == [0.0, 1.0, 1.0, 1.0, 2.0, 2.0]
    assert np.isnan(run.node["hoarding_round"][6]) and run.scalars["n_hoarding"] == 6
    assert run.series["began this round"][:3].tolist() == [1.0, 3.0, 2.0] and run.scalars["duration"] == 2.0
    assert run.node["liquidity_buffer"] == pytest.approx(0.02, abs=1e-15)
    # a bank at the end of the chain starts nothing: 4 lends to nobody
    assert simulate("PM-138", graph, initial=[4]).scalars["n_hoarding"] == 1
    # with liquid assets of 8% a bank needs 8/15 of its lenders to hoard: bank 4 (two lenders, 1 and
    # 2, both hoarding from round 1) still falls, the single-lender banks fall, nothing else changes
    assert simulate("PM-138", graph, initial=[0], liquid_assets=0.08).scalars["n_hoarding"] == 6
    # bank 4 with one of two lenders hoarding (1/2 < 8/15) holds
    held = simulate("PM-138", graph, initial=[1], liquid_assets=0.08)
    assert held.node["final_state"].tolist() == [0, 1, 0, 0, 0, 0, 0]
    # exactly enough is not enough: with 7.5% liquid assets one of two lenders takes away exactly
    # the buffer, the left-hand side of Eq. 1 is 0, not above 0, and the bank hoards
    tie = simulate("PM-138", graph, initial=[1], liquid_assets=0.075)
    assert tie.node["final_state"].tolist() == [0, 1, 0, 0, 1, 0, 0]
    # withdrawing half of each deposit halves every loss: 0.075 against 2/15 of a lender share
    half = simulate("PM-138", graph, initial=[0], withdrawal=0.5, liquid_assets=0.07)
    # single-lender banks lose 0.075 >= 0.07 and fall; bank 4 loses 0.075 when both lenders hoard
    assert half.scalars["n_hoarding"] == 6
    assert simulate("PM-138", graph, initial=[0], withdrawal=0.5, liquid_assets=0.08).scalars["n_hoarding"] == 1
    # on an undirected network every link is a loan in both directions
    both = simulate("PM-138", ring(12), initial=[0])
    assert both.scalars["n_hoarding"] == 12 and both.scalars["duration"] == 6.0


def test_hoarding_matches_direct_evaluation_of_the_liquidity_condition() -> None:
    """The rounds of a run against Eq. 1 evaluated literally in exact
    arithmetic, with a balance sheet, a haircut and a shock of its own for
    every bank, an aggregate haircut shock and partial withdrawal; the values
    are multiples of 1/200 so that exact ties occur."""
    rng = np.random.default_rng(11)
    ties = 0
    for trial in range(30):
        n = 60
        graph = directed_random(n, float(rng.choice([2.0, 4.0, 8.0])), seed=100 + trial)

        def draw(low: int, high: int, n: int = n) -> list[Fraction]:
            return [Fraction(int(x), 200) for x in rng.integers(low, high + 1, n)]

        liquid, collateral, reverse_repo, interbank = draw(2, 8), draw(10, 30), draw(10, 30), draw(0, 40)
        own = [Fraction(int(x), 20) for x in rng.integers(0, 2, n) * rng.integers(0, 2, n)]
        shock = [Fraction(int(x), 200) for x in rng.integers(0, 3, n) * rng.integers(0, 2, n)]
        h0, h = Fraction(1, 10), Fraction(int(rng.integers(2, 5)), 20)
        lam = Fraction(int(rng.integers(1, 5)), 4)
        if trial % 3 == 0:  # one balance sheet for all banks, no shocks of their own
            liquid, collateral, reverse_repo, interbank = (x[:1] * n for x in (liquid, collateral,
                                                                               reverse_repo, interbank))
            own, shock, h = [Fraction(0)] * n, [Fraction(0)] * n, h0
        start = [int(i) for i in rng.choice(n, size=2, replace=False)]
        want = _reference_hoarding(graph, start, liquid=liquid, collateral=collateral,
                                   reverse_repo=reverse_repo, interbank=interbank, h0=h0, h=h, own=own,
                                   shock=shock, lam=lam)

        def floats(x: list[Fraction]) -> list[float]:
            return [float(v) for v in x]

        run = simulate("PM-138", graph, initial=start, liquid_assets=floats(liquid),
                       collateral_assets=floats(collateral), reverse_repo_assets=floats(reverse_repo),
                       interbank_liabilities=floats(interbank), initial_haircut=float(h0), haircut=float(h),
                       own_haircut=floats(own), liquidity_shock=floats(shock), withdrawal=float(lam))
        got = [None if np.isnan(x) else int(x) for x in run.node["hoarding_round"]]
        assert got == want, trial
        assert run.scalars["n_hoarding"] == sum(w is not None for w in want)
        # count the banks that sat exactly on the boundary at some point
        lenders = _lenders(graph)
        for i in range(n):
            if not lenders[i] or want[i] is None or want[i] == 0:
                continue
            before = {j for j in range(n) if want[j] is not None and want[j] < want[i]}  # type: ignore[operator]
            mu = Fraction(sum(1 for j in lenders[i] if j in before), len(lenders[i]))
            left = (liquid[i] + (1 - h - own[i]) * collateral[i] + (1 - h - own[i]) / (1 - h) * reverse_repo[i]
                    - ((1 - h0) * collateral[i] + reverse_repo[i]) - lam * mu * interbank[i] - shock[i])
            ties += int(left == 0)
    assert ties >= 5, "the comparison must include banks left with exactly nothing"


def _regular(n: int, z: int) -> StaticGraph:
    """Every bank lends to the next z banks round a circle, so it has exactly
    z borrowers and z lenders."""
    src = np.repeat(np.arange(n), z)
    dst = (src + np.tile(np.arange(1, z + 1), n)) % n
    return StaticGraph.from_edges(n, src, dst, directed=True)


def test_tipping_point_of_equation_3_on_regular_networks() -> None:
    """Sec. 3.4: when every bank has exactly z lenders and z borrowers and the
    same balance sheet, 'any liquidity hoarding by a single bank will cause all
    neighbouring banks to become distressed' and 'cascade through the entire
    network' if z < A^IB / (A^L + (1 - h) A^C + A^RR - L^R), and 'will have no
    systemic consequences at all' otherwise.  The source's numbers: 7.5 for
    the baseline (Sec. 4.1), 'around z = 15' when the haircut rises from 0.1
    to 0.2 (Sec. 4.2)."""
    base = dict(liquid=0.02, collateral=0.1, reverse_repo=0.11, interbank=0.15, initial_haircut=0.1)
    assert analytic.hoarding_repo_liabilities(0.1, 0.11, 0.1) == pytest.approx(0.2)
    assert analytic.hoarding_tipping_degree(haircut=0.1, **base) == pytest.approx(7.5)
    assert analytic.hoarding_tipping_degree(haircut=0.2, **base) == pytest.approx(15.0)
    n = 120
    for haircut, tip in ((0.1, 7.5), (0.2, 15.0)):
        for z in (1, 2, 5, 7, 8, 12, 14, 16, 20, 30):
            run = simulate("PM-138", _regular(n, z), initial=[3], haircut=haircut)
            assert run.scalars["n_hoarding"] == (n if z < tip else 1), (haircut, z)
            if z < tip:
                # all z borrowers of the first bank fall in round 1
                assert run.series["began this round"][1] == z
    # other balance sheets: more liquid assets, more interbank borrowing, partial withdrawal
    for liquid, interbank, lam in ((0.035, 0.15, 1.0), (0.02, 0.25, 1.0), (0.02, 0.15, 0.5), (0.03, 0.2, 0.75)):
        tip = analytic.hoarding_tipping_degree(liquid, 0.1, 0.11, interbank, 0.1, 0.1, lam)
        assert tip == pytest.approx(lam * interbank / liquid)
        for z in (int(np.floor(tip)), int(np.floor(tip)) + 1):
            if z == tip:
                continue
            run = simulate("PM-138", _regular(n, z), initial=[0], liquid_assets=liquid,
                           interbank_liabilities=interbank, withdrawal=lam)
            assert run.scalars["n_hoarding"] == (n if z < tip else 1)
    # at z = 15 exactly with the haircut shock a bank that loses one of 15 lenders is left with
    # exactly nothing.  Eq. 1 (liquid only if strictly positive) makes it hoard; Eq. 3, written
    # with '<', would not.  The model follows Eq. 1 (see the spec's notes).
    assert simulate("PM-138", _regular(n, 15), initial=[0], haircut=0.2).scalars["n_hoarding"] == n


#: Fig. 6 of the source read from the page image (average degree, frequency of systemic
#: hoarding); the reading error is about 0.01
FIG_6 = {
    "baseline": {"haircut": 0.1, "points": {2: 0.80, 5: 0.965, 9: 0.78, 10: 0.61, 12: 0.215, 20: 0.0}},
    "aggregate haircut shock": {"haircut": 0.2, "points": {10: 1.0, 20: 0.845, 22: 0.555, 24: 0.275}},
}


@pytest.mark.slow
def test_figure_6_frequency_and_extent_on_poisson_networks() -> None:
    """Fig. 6 of the source (Experiments 1 and 2): 250 banks, every directed
    link present independently, one bank picked at random starts to hoard;
    the frequency of episodes that reach at least 10% of the banks, and their
    mean extent, against the average degree, without and with the haircut
    rising from 0.1 to 0.2.

    The source draws 1000 networks per point; here 600.  The standard error
    of a frequency p is sqrt(p (1 - p) / 600) here and sqrt(p (1 - p) / 1000)
    in the source, at most 0.026 for the difference; the tolerance is three
    of those plus the reading error."""
    runs = 600
    for name, case in FIG_6.items():
        for z, published in case["points"].items():  # type: ignore[attr-defined]
            systemic = np.empty(runs)
            share = np.empty(runs)
            for k in range(runs):
                graph = directed_random(250, float(z), seed=10_000 * z + k)
                out = simulate("PM-138", graph, initial=1, seed=k, haircut=case["haircut"]).scalars
                systemic[k], share[k] = out["systemic"], out["share_hoarding"]
            freq = float(systemic.mean())
            p = max(published, 1.0 / runs)
            tolerance = 3.0 * float(np.sqrt(p * (1.0 - min(p, 0.999)) * (1 / runs + 1 / 1000))) + 0.015
            assert abs(freq - published) <= tolerance, (name, z, freq, published)
            # 'when contagion breaks out, it invariably spreads to the entire network' (Sec. 4.1);
            # at z = 2 the largest connected part is smaller: the figure shows an extent of 0.80
            if freq > 0:
                extent = float(share[systemic == 1].mean())
                if z >= 5:
                    assert extent > 0.99, (name, z, extent)
                else:
                    assert extent == pytest.approx(0.80, abs=0.03), (name, z, extent)


def test_bank_short_before_any_withdrawal_hoards_from_the_start() -> None:
    """Eq. 1 without withdrawals: a haircut shock large enough to use up the
    buffer (A^L - (h - initial h) A^C <= 0, here from h = 0.3) makes every
    bank hoard at once, whether or not it has lenders."""
    graph = directed_random(80, 3.0, seed=4)
    assert analytic.hoarding_liquidity_buffer(0.02, 0.1, 0.11, 0.1, 0.2) == pytest.approx(0.01)
    assert analytic.hoarding_liquidity_buffer(0.02, 0.1, 0.11, 0.1, 0.3) == pytest.approx(0.0, abs=1e-15)
    for haircut in (0.3, 0.35):
        run = simulate("PM-138", graph, initial=[0], haircut=haircut)
        assert run.scalars["n_hoarding"] == 80 and run.scalars["duration"] == 0.0
        assert run.scalars["n_short_at_start"] == 80
    # just below, the buffer is positive and only banks with a hoarding lender can fall
    run = simulate("PM-138", graph, initial=[0], haircut=0.29)
    assert run.scalars["n_short_at_start"] == 0
    assert not np.any(run.node["final_state"][(graph.in_degree == 0) & (np.arange(80) != 0)])
    # a shock or a haircut of one bank's own: only that bank starts, beside the chosen one
    shock = np.zeros(80)
    shock[7] = 0.02
    one = simulate("PM-138", graph, initial=[0], liquidity_shock=shock.tolist())
    assert one.scalars["n_short_at_start"] == 1 and one.node["hoarding_round"][7] == 0.0
    own = np.zeros(80)
    own[9] = 0.1  # loses 0.1 * 0.1 + 0.1 / 0.9 * 0.11 = 0.0222 > 0.02
    assert simulate("PM-138", graph, initial=[0], own_haircut=own.tolist()).node["hoarding_round"][9] == 0.0
    own[9] = 0.05  # loses 0.0111 < 0.02
    assert simulate("PM-138", graph, initial=[0], own_haircut=own.tolist()).scalars["n_short_at_start"] == 0
