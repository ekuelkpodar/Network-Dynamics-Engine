"""Verification of PM-391 Degree-seeking search (search-walk rule of
engine E1).

Source: L. A. Adamic, R. M. Lukose, A. R. Puniyani, B. A. Huberman,
'Search in power-law networks', Phys. Rev. E 64, 046135 (2001)
(arXiv:cs/0103016v1).  The test networks are built as in the source:
degrees from p_k ~ k^-2.1 with an abrupt cutoff at m ~ N^(1/tau), wired at
random, largest connected component.
"""

from __future__ import annotations

import random
from functools import cache
from typing import Any

import igraph as ig
import numpy as np

from unde import simulate
from unde.analytic_searchwalk import search_cutoff, search_degree_pk, search_moments
from unde.substrates.generators import _from_igraph

TAU = 2.1


@cache
def _graph(n: int, seed: int, giant: bool = True) -> Any:
    rng = np.random.default_rng(seed)
    k, p = search_degree_pk(TAU, search_cutoff(n, TAU))
    deg = rng.choice(k.astype(int), size=n, p=p)
    while deg.sum() % 2:
        deg[rng.integers(n)] = rng.choice(k.astype(int), p=p)
    ig.set_random_number_generator(random.Random(seed))
    g = ig.Graph.Degree_Sequence(deg.tolist(), method="edge_switching_simple")
    if giant:
        g = g.connected_components().giant()
    return _from_igraph(g, None)


def _runs(n: int, variant: str | None, seeds: int = 3) -> list[Any]:
    return [simulate("PM-391", _graph(n, s), seed=s, variant=variant) for s in range(seeds)]


def _mean(runs: list[Any], key: str) -> float:
    return float(np.mean([r.scalars[key] for r in runs]))


def test_second_neighbour_counts_follow_the_generating_functions() -> None:
    """Eqs. 4 and 8: the mean degree G0'(1) and the mean number of second
    neighbours z2A = G0'(1) G1'(1) of a random node, with overlaps between
    second neighbours negligible (they go as 1/N)."""
    n = 20_000
    mom = search_moments(TAU, search_cutoff(n, TAU))
    deg_means, z2, distinct = [], [], []
    for seed in range(4):
        g = _graph(n, seed, giant=False)
        ptr, idx = np.asarray(g.indptr), np.asarray(g.indices)
        k = np.diff(ptr)
        deg_means.append(k.mean())
        z2.append((k * (k - 1)).mean())
        for v in np.random.default_rng(seed).integers(0, n, 400):
            first = set(idx[ptr[v]:ptr[v + 1]].tolist())
            second: set[int] = set()
            for u in first:
                second.update(idx[ptr[u]:ptr[u + 1]].tolist())
            distinct.append(len(second - first - {int(v)}))
    assert abs(np.mean(deg_means) / mom["G0p"] - 1) < 0.03
    assert abs(np.mean(z2) / mom["z2A"] - 1) < 0.15
    assert np.mean(distinct) > 0.9 * np.mean(z2)
    assert mom["z2B"] > mom["z2A"]  # Eq. 9: a node reached along an edge sees more


def test_degree_seeking_finds_half_the_network_within_a_few_steps() -> None:
    """Section 3 (Figs. 4 and 6): with first and second neighbours scanned,
    the high-degree strategy finds half of a power-law network within about
    ten steps, several times faster than the random walk."""
    for n in (2000, 8000):
        deg, rnd = _runs(n, None), _runs(n, "random")
        assert _mean(deg, "half_cover_step") <= 20
        assert _mean(rnd, "half_cover_step") > 3 * _mean(deg, "half_cover_step")


def test_degree_seeking_covers_the_network_much_faster_than_a_random_walk() -> None:
    """Section 3: the self-avoiding, high-degree-seeking walk finds nodes
    sooner on average and covers the whole network in fewer steps than the
    random walk (the source reports a factor of about 13 for full cover on
    N = 1000; here it is about 2 to 4, see the registry notes); scanning
    only first neighbours is slower."""
    deg, rnd = _runs(1000, None, 6), _runs(1000, "random", 6)
    assert _mean(rnd, "cover_step") > 1.5 * _mean(deg, "cover_step")
    assert _mean(rnd, "mean_search_time") > 1.8 * _mean(deg, "mean_search_time")
    first = _runs(1000, "first-neighbours", 6)
    assert _mean(first, "half_cover_step") > _mean(deg, "half_cover_step")
    for r in deg + rnd + first:
        assert r.stop_reason == "absorbed" and r.scalars["found"] == r.scalars["component"]


def test_random_walk_visits_turn_from_white_to_gray_and_black() -> None:
    """Fig. 7: a random walk on a 1000-node power-law network first visits
    mostly new (white) nodes, then spends most of its time on gray and black
    ones; the high-degree strategy (Fig. 8) wastes fewer visits."""
    for r in _runs(1000, "random"):
        col = r.events["colour"]
        assert (col[:50] == 0).mean() > 0.6
        assert (col[len(col) // 2:] == 0).mean() < 0.1
    deg, rnd = _runs(1000, None), _runs(1000, "random")
    def waste(runs: list[Any]) -> float:
        return float(np.mean([r.scalars["gray_visits"] + r.scalars["black_visits"] for r in runs]))

    assert waste(deg) < waste(rnd)


def test_search_time_grows_sublinearly() -> None:
    """Figs. 3 and 4: the average search time grows as N^0.79 (random walk)
    and N^0.70 (high degree), and the time to find half the network as
    N^0.37 and N^0.24, on tau = 2.1 networks with the cutoff N^(1/tau)."""
    ns = (500, 1000, 2000, 4000, 8000)
    slopes = {}
    for v in (None, "random"):
        mean = [_mean(_runs(n, v), "mean_search_time") for n in ns]
        half = [_mean(_runs(n, v), "half_cover_step") for n in ns]
        slopes[v] = (np.polyfit(np.log(ns), np.log(mean), 1)[0], np.polyfit(np.log(ns), np.log(half), 1)[0])
    assert 0.65 < slopes["random"][0] < 0.95 and 0.55 < slopes[None][0] < 0.85
    assert slopes[None][0] < slopes["random"][0]
    assert 0.25 < slopes["random"][1] < 0.55 and 0.1 < slopes[None][1] < 0.4
    assert slopes[None][1] < slopes["random"][1]
