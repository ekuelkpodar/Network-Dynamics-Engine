"""Verification of directed percolation (PM-075) against Hinrichsen (2000), Sec. 3."""

from __future__ import annotations

import itertools
import math
import random

import igraph as ig
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path

from unde import analytic, ensemble, simulate
from unde.engines import engine_for
from unde.models import get
from unde.run.config import InitSpec, StopSpec
from unde.substrates import directed_lattice
from unde.substrates.static import StaticGraph


def _variant(element: str) -> str | None:
    return None if element == "bond" else "site"


@pytest.mark.parametrize("element", ["bond", "site"])
def test_cluster_is_what_open_arcs_reach(element: str) -> None:
    """The geometric definition: the cluster is the set of nodes joined to the start by
    a directed path of open elements, and the time a node becomes active is the length
    of the shortest such path.  Recomputed with SciPy from the open/closed states the
    run drew, on a random directed graph with cycles."""
    ig.set_random_number_generator(random.Random(4))
    h = ig.Graph.Erdos_Renyi(n=3000, m=7500, directed=True)
    ig.set_random_number_generator(random)
    edges = np.asarray(h.get_edgelist())
    g = StaticGraph.from_edges(3000, edges[:, 0], edges[:, 1], directed=True)
    spec = get("PM-075")
    rule = spec.rule_for(_variant(element))
    engine = engine_for("E10", rule)
    p = 0.55
    seeds = [5, 900, 2100]
    tested = opened_total = 0
    for seed in range(6):
        compiled = engine.compile(spec, g, {"p": p}, _variant(element))
        state = engine.initialise(compiled, InitSpec(mode="nodes", nodes=seeds), seed)
        assert engine.advance(state, StopSpec()) == "absorbed"
        opened = state.data["opened"]
        rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
        if element == "bond":
            keep = opened == 1
            # an arc that was never examined leaves a node that was never reached
            assert np.all(state.codes[rows[opened < 0]] == 0)
        else:
            is_open = opened == 1
            is_open[seeds] = True
            keep = is_open[g.indices]
        sub = sp.csr_array((np.ones(int(keep.sum())), (rows[keep], g.indices[keep])), shape=(3000, 3000))
        dist = shortest_path(sub, directed=True, unweighted=True, indices=seeds).min(axis=0)
        reached_at = engine.node(state)["reached_at"]  # type: ignore[attr-defined]
        assert np.array_equal(np.isfinite(dist), state.codes != 0)
        assert np.array_equal(dist[np.isfinite(dist)], reached_at[reached_at >= 0])
        sc = engine.scalars(state)  # type: ignore[attr-defined]
        assert sc["cluster_size"] == np.count_nonzero(np.isfinite(dist))
        assert sc["duration"] == dist[np.isfinite(dist)].max()
        tested += int(np.count_nonzero(opened >= 0))
        opened_total += int(np.count_nonzero(opened == 1))
    # the elements examined are open with probability p (binomial, four standard deviations)
    assert abs(opened_total / tested - p) < 4 * math.sqrt(p * (1 - p) / tested)


@pytest.mark.parametrize("element", ["bond", "site"])
def test_one_step_follows_the_domany_kinzel_probabilities(element: str) -> None:
    """Eq. (82) and the text below Eq. (83): a site of the diagonal lattice becomes active
    with probability p1 = p if one of its two predecessors is active and p2 = p(2 - p)
    (bonds) or p2 = p (sites) if both are; never if neither is.  Eq. (80) for bonds."""
    width, p = 40_000, 0.37
    g = directed_lattice(width, 1)
    p1, p2 = analytic.domany_kinzel_probabilities(p, element)
    both = simulate("PM-075", g, p=p, initial=list(range(width)), seed=1, variant=_variant(element))
    assert both.series["active"][0] == width
    n2 = int(both.series["active"][1])
    assert abs(n2 / width - p2) < 4 * math.sqrt(p2 * (1 - p2) / width)
    # every fourth site of row 0: half of row 1 has exactly one active predecessor, half none
    one = simulate("PM-075", g, p=p, initial=list(range(0, width, 4)), seed=2, variant=_variant(element))
    targets = width // 2
    n1 = int(one.series["active"][1])
    assert abs(n1 / targets - p1) < 4 * math.sqrt(p1 * (1 - p1) / targets)
    state = one.node["final_state"][width:]
    assert np.all(state[2::4] == 0) and np.all(state[3::4] == 0)


def _exact_survival(p: float, steps: int, element: str) -> list[float]:
    """P(a cluster grown from one site is still active after t = 1..steps steps) on the
    diagonal square lattice, by summing over every configuration of the bonds (or
    sites) inside the cone of the seed.  Sites are (x, t) with arcs to (x - 1, t + 1)
    and (x + 1, t + 1): written without the library's lattice generator."""
    sites = [(x, t) for t in range(1, steps + 1) for x in range(-t, t + 1, 2)]
    bonds = [((x, t), (x + dx, t + 1)) for t in range(steps) for x in range(-t, t + 1, 2) for dx in (-1, 1)]
    elements: list[object] = list(bonds) if element == "bond" else list(sites)
    alive = [0.0] * steps
    for states in itertools.product((False, True), repeat=len(elements)):
        is_open = dict(zip(elements, states, strict=True))
        weight = math.prod(p if s else 1.0 - p for s in states)
        active = {(0, 0)}
        for t in range(steps):
            active = {b for (a, b) in bonds if a in active and a[1] == t
                      and (is_open[(a, b)] if element == "bond" else is_open[b])}
            if not active:
                break
            alive[t] += weight
    return alive


@pytest.mark.parametrize(("element", "steps"), [("bond", 3), ("site", 4)])
def test_survival_matches_exact_enumeration(element: str, steps: int) -> None:
    """Survival of a single active seed for the first few time steps (the quantity P(t)
    of Eq. 94), against the exact value from all 2^12 bond or 2^14 site configurations."""
    p, n = 0.6, 40_000
    exact = _exact_survival(p, steps, element)
    assert exact[0] == pytest.approx(1 - (1 - p) ** 2)
    g = directed_lattice(11, steps)
    e = ensemble("PM-075", g, p=p, n=n, seed=3, initial=[5], variant=_variant(element))
    for t, want in enumerate(exact, start=1):
        got = float(np.mean(e.scalars["duration"] >= t))
        assert abs(got - want) < 4 * math.sqrt(want * (1 - want) / n), (t, got, want)


@pytest.mark.parametrize("element", ["bond", "site"])
def test_critical_point_and_exponents(element: str) -> None:
    """Table 1: p_c = 0.6447001 (bonds), 0.705489 (sites) on the diagonal square lattice.
    Table 2 and Eq. (128): at p_c a cluster grown from one seed survives t steps with
    probability ~ t^-delta, delta = 0.159464, and the number of active sites averaged
    over all runs grows as t^theta, theta = 0.313686.  Measured between t = 128 and
    t = 512; 0.02 away from p_c on either side the survival curve is far from that
    power law (it falls much faster below, and levels off above).
    Tolerances are four standard errors."""
    t_end, n = 512, 8_000
    g = directed_lattice(t_end + 2, t_end)
    pc = analytic.directed_percolation_critical_points()[element]
    exps = analytic.directed_percolation_exponents()
    start = [t_end // 2]

    def decay(p: float, runs: int) -> tuple[float, float]:
        d = ensemble("PM-075", g, p=p, n=runs, seed=11, initial=start, variant=_variant(element)).scalars["duration"]
        late, early = float(np.mean(d >= t_end)), float(np.mean(d >= t_end // 4))
        # late survivors are a subset of early ones: binomial error of the conditional share
        se = math.sqrt((1 - late / early) / (runs * late)) / math.log(4)
        return -math.log(late / early) / math.log(4), se

    delta, se = decay(pc, n)
    assert abs(delta - exps["delta"]) < 4 * se, (delta, se)
    assert decay(pc - 0.02, 3000)[0] > 0.6
    assert decay(pc + 0.02, 3000)[0] < 0.05

    def active(t: int) -> tuple[float, float]:
        a = ensemble("PM-075", g, p=pc, n=n, seed=12, initial=start, variant=_variant(element),
                     max_steps=t).scalars["n_active"]
        return float(a.mean()), float(a.std(ddof=1) / math.sqrt(n))

    (n1, s1), (n2, s2) = active(t_end // 4), active(t_end)
    theta = math.log(n2 / n1) / math.log(4)
    se_theta = math.hypot(s1 / n1, s2 / n2) / math.log(4)
    assert abs(theta - exps["theta"]) < 4 * se_theta, (theta, se_theta)
