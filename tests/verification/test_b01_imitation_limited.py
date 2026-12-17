"""Verification of PM-386 Limited imitation contagion (limited-imitation rule
of engine E1).

Source: Dodds, Harris, Danforth, 'Limited Imitation Contagion on Random
Networks: Chaos, Universality, and Unpredictability', Phys. Rev. Lett. 110,
158701 (2013), read as arXiv:1208.0255v2.  Synchronous updates from the
share phi of neighbours in S1; deterministic on-off responses with on
uniform on [0, 1/2] and off uniform on [1/2, 1] (D-F class), or the tent map
T2 (P-F class).
"""

from __future__ import annotations

import numpy as np
import pytest

from unde import analytic, ensemble, simulate
from unde.substrates import erdos_renyi
from unde.substrates.static import StaticGraph


def _iterate(neighbours: list[np.ndarray], start: np.ndarray, on: np.ndarray, off: np.ndarray,
             steps: int) -> list[np.ndarray]:
    """The D-F rule written from the source: phi_i = share of i's neighbours
    in S1; i is in S1 next exactly when on_i <= phi_i < off_i."""
    out = [start.copy()]
    s = start.copy()
    for _ in range(steps):
        nxt = s.copy()
        for i, nb in enumerate(neighbours):
            if nb.size:
                phi = s[nb].mean()
                nxt[i] = 1 if on[i] <= phi < off[i] else 0
        s = nxt
        out.append(s.copy())
    return out


def test_deterministic_updates_follow_the_on_off_thresholds() -> None:
    g = erdos_renyi(300, 8.0, seed=5)
    nb = [g.indices[g.indptr[u]:g.indptr[u + 1]] for u in range(g.n_nodes)]
    for seed in (1, 2, 3):
        r = simulate("PM-386", g, initial=[7, 8, 9], seed=seed, max_steps=60)
        on, off = r.node["on_threshold"], r.node["off_threshold"]
        assert np.all((on >= 0) & (on <= 0.5) & (off >= 0.5) & (off <= 1))
        start = r.node["initial_state"].astype(int)
        assert set(np.flatnonzero(start).tolist()) == {7, 8, 9}
        path = _iterate(nb, start, on, off, int(r.scalars["steps"]))
        assert np.array_equal(path[-1], r.node["final_state"].astype(int))
        phi = np.array([p.mean() for p in path])
        assert np.allclose(phi, r.series["active fraction"])


@pytest.mark.parametrize("variant", [None, "probabilistic"])
def test_both_responses_average_to_the_tent_map(variant: str | None) -> None:
    """Node 0 has k = 8 neighbours, m of them in S1; after one update it is in
    S1 with probability T2(m / k), for the random on-off thresholds as for
    the tent map (Fig. 1).  Its neighbours see only node 0, which is in S0,
    and switch off, so the active fraction after one step is node 0's state."""
    k = 8
    g = StaticGraph.from_edges(k + 1, [0] * k, list(range(1, k + 1)))
    n = 20_000
    for m in range(1, k + 1):
        expect = analytic.tent_map(m / k)
        e = ensemble("PM-386", g, n=n, seed=100 + m, initial=list(range(1, m + 1)), max_steps=1,
                     variant=variant)
        share = float(np.mean(np.round(e.scalars["final_active_fraction"] * (k + 1)) == 1))
        assert abs(share - expect) <= 5 * np.sqrt(max(expect * (1 - expect), 1e-9) / n) + 1e-9, (m, share)
    assert abs(analytic.tent_map(2 / 3) - 2 / 3) < 1e-15


def test_seeds_that_spread_on_a_network_like_figure_3() -> None:
    """From one seed the seed itself switches off at the first update (it sees
    phi = 0) and each neighbour j switches on with probability min(1, 2 / k_j),
    so the contagion is over after one step with probability, averaged over
    seeds, of the product of (1 - min(1, 2 / k_j)) over the seed's
    neighbours.  On the source's network of Fig. 3 (N = 10^4, k_avg = 30)
    most seeds give lasting spreading (the source: 7515 of 10^4 on its
    network; here about 83%, see REGISTRY_ISSUES 26.B.4)."""
    g = erdos_renyi(10_000, 30.0, seed=1)
    deg = g.out_degree.astype(float)
    p_on = np.minimum(1.0, 2.0 / np.maximum(deg, 1))
    fail = np.array([np.prod(1 - p_on[g.indices[g.indptr[s]:g.indptr[s + 1]]]) for s in range(g.n_nodes)])
    n = 2000
    e = ensemble("PM-386", g, n=n, seed=2, max_steps=1)
    dead = float(np.mean(e.scalars["final_active_fraction"] == 0))
    assert abs(dead - fail.mean()) < 5 * np.sqrt(fail.mean() * (1 - fail.mean()) / n)
    late = ensemble("PM-386", g, n=300, seed=3, max_steps=200)
    alive = float(np.mean(late.scalars["final_active_fraction"] > 0))
    assert 0.7 < alive < 0.9 and alive <= 1 - fail.mean() + 0.05


def test_low_degree_settles_and_higher_degree_oscillates() -> None:
    """Fig. 2: raising k_avg moves the active fraction along the period-
    doubling route: a fixed point at low degree, then a two-cycle."""
    def tail(k: float, variant: str | None) -> np.ndarray:
        g = erdos_renyi(10_000, k, seed=1)
        for seed in range(3, 13):
            r = simulate("PM-386", g, initial=[0], seed=seed, max_steps=500, variant=variant)
            phi = r.series["active fraction"]
            if phi[-1] > 0:
                return phi[300:]
        raise AssertionError("no seed spread")

    for variant in (None, "probabilistic"):
        low = tail(4.0, variant)
        assert low.std() < 0.02 and 0.4 < low.mean() < 0.7
        two = tail(13.0, variant)
        step1 = np.abs(np.diff(two)).mean()
        step2 = np.abs(two[2:] - two[:-2]).mean()
        assert step1 > 0.1 and step2 < 0.3 * step1
