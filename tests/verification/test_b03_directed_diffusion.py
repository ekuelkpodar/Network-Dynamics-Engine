"""Verification of PM-427 Directed diffusion (directed-diffusion rule of
engine E1).

Source: C. Intanagonwiwat, R. Govindan, D. Estrin, J. Heidemann, F. Silva,
'Directed diffusion for wireless sensor networking', IEEE/ACM Trans. Netw.
11, 2-16 (2003).  Costs are one unit per transmission and one per
reception, the source's analytic measure (Section III).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from unde import simulate
from unde.analytic_diffusion import (
    dd_diffusion_cost,
    dd_flooding_cost,
    dd_grid_edges,
    dd_grid_placement,
    dd_omniscient_cost,
)
from unde.substrates import StaticGraph, erdos_renyi


def _grid(side: int) -> Any:
    s, d = dd_grid_edges(side)
    return StaticGraph.from_edges(side * side, s, d)


def test_flooding_cost_matches_equation_1() -> None:
    """Eq. 1: flooding one event from each of n sources over the
    eight-neighbour grid costs n N + 4 n (sqrt N - 1)(2 sqrt N - 1)."""
    for side, n in ((5, 1), (11, 5), (15, 3)):
        r = simulate("PM-427", _grid(side), variant="grid-flooding", sources=n, sinks=2, max_steps=3)
        assert r.scalars["data_cost"] == 3 * dd_flooding_cost(side * side, n)
        assert r.scalars["delivery_ratio"] == 1.0


def test_section_3_costs_flooding_omniscient_diffusion() -> None:
    """Section III-D and Fig. 6: flooding costs orders of magnitude more
    than omniscient multicast, which costs more than diffusion once there is
    more than one source; the saving grows with the numbers of sources and
    sinks; per node, the costs fall with network size (O(n sqrt N) against
    O(n N) for flooding).  Fig. 6 plots the costs per node on axes up to 2.5
    (panels a, b) and 2 (panel c)."""
    side = 20
    co, cd = [], []
    for n in range(1, 7):
        src, snk = dd_grid_placement(side, n, 10, 3, 2)
        co.append(dd_omniscient_cost(side, src, snk))
        cd.append(dd_diffusion_cost(side, src, snk))
    assert co[0] == cd[0] and all(o > d for o, d in zip(co[1:], cd[1:], strict=True))
    assert np.all(np.diff(np.asarray(co) - np.asarray(cd)) > 0)
    assert 2.0 < co[-1] / side**2 < 2.5
    sinks = [dd_grid_placement(side, 6, m, 3, 2) for m in range(1, 11)]
    gap = [dd_omniscient_cost(side, s, k) - dd_diffusion_cost(side, s, k) for s, k in sinks]
    assert np.all(np.diff(gap) > 0)
    per_node = []
    for side in (11, 14, 17, 20):
        src, snk = dd_grid_placement(side, 5, 5, 2, 1)
        big_n = side * side
        assert dd_flooding_cost(big_n, 5) > 20 * dd_omniscient_cost(side, src, snk)
        per_node.append(dd_omniscient_cost(side, src, snk) / big_n)
    assert np.all(np.diff(per_node) < 0) and per_node[0] < 2.0


def test_reinforced_paths_are_the_first_arrival_paths() -> None:
    """Section II-D: each sink reinforces the neighbour that delivered the
    first copy of a new event, and so on back to the source, so data then
    follows the least-delay path: the same delay as flooding, at the cost of
    one message per reinforced link."""
    for seed in range(5):
        g = erdos_renyi(80, 6, seed=seed)
        kw: dict[str, Any] = {"sources": 1, "sinks": 1, "max_steps": 50, "explore": 1000}
        dif = simulate("PM-427", g, seed=seed, **kw)
        fl = simulate("PM-427", g, seed=seed, variant="flooding", **kw)
        sc = dif.scalars
        assert sc["delivery_ratio"] == fl.scalars["delivery_ratio"] == 1.0
        assert abs(sc["mean_delay"] - fl.scalars["mean_delay"]) < 1e-9
        assert sc["data_cost"] == 49 * 2 * sc["reinforced_links"]
        assert sc["reinforcement_cost"] == 2 * sc["reinforced_links"]


def test_diffusion_delivers_more_cheaply_than_omniscient_multicast_and_flooding() -> None:
    """Section IV-B (Fig. 7a): with five sources reporting the same thing and
    duplicate suppression, diffusion delivers every event using fewer
    transmissions and receptions than omniscient multicast, and far fewer
    than flooding.  Without suppression (each source different) the saving
    is gone: reinforced gradients are not tied to a source, so each event
    also travels along links reinforced for other sources, and the data
    cost comes out somewhat above that of omniscient multicast."""
    for n_nodes in (50, 150, 250):
        g = erdos_renyi(n_nodes, 8, seed=1)
        runs = {v: simulate("PM-427", g, seed=2, variant=v, max_steps=200).scalars
                for v in (None, "omniscient-multicast", "flooding", "distinct-events")}
        assert all(r["delivery_ratio"] == 1.0 for r in runs.values())
        assert runs[None]["data_cost"] < 0.6 * runs["omniscient-multicast"]["data_cost"]
        assert runs["omniscient-multicast"]["cost"] < runs["flooding"]["cost"] / 10
        assert runs[None]["cost"] < runs["flooding"]["cost"] / 10
        ratio = runs["distinct-events"]["data_cost"] / runs["omniscient-multicast"]["data_cost"]
        assert runs["distinct-events"]["data_cost"] > 1.5 * runs[None]["data_cost"] and 1.0 < ratio < 2.0


def test_exploratory_events_repair_paths_after_failures() -> None:
    """Section IV-C (Fig. 8): with 10% or 20% of the nodes turned off at a
    time, the periodic exploratory events find new paths, so most distinct
    events still arrive, at a small extra delay (under 20% in the source);
    without exploratory rounds, delivery falls further."""
    g = erdos_renyi(200, 8, seed=3)
    base = [simulate("PM-427", g, seed=s, variant="distinct-events", max_steps=400).scalars for s in range(3)]
    for f in (0.1, 0.2):
        rep = [simulate("PM-427", g, seed=s, variant="distinct-events", max_steps=400, failure=f).scalars
               for s in range(3)]
        none = [simulate("PM-427", g, seed=s, variant="distinct-events", max_steps=400, failure=f,
                         explore=100_000).scalars for s in range(3)]
        dr = np.mean([r["delivery_ratio"] for r in rep])
        assert dr > 0.75 and dr > np.mean([r["delivery_ratio"] for r in none]) + 0.05
        assert all(r["path_changes"] > 1 for r in rep)
        extra = np.mean([r["mean_delay"] for r in rep]) / np.mean([r["mean_delay"] for r in base]) - 1
        assert 0.0 <= extra < 0.2
