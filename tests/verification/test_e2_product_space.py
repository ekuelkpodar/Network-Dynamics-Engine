"""Verification of PM-226 Product-space diffusion (engine E2).

Source: Hidalgo, Klinger, Barabasi, Hausmann, "The Product Space Conditions
the Development of Nations", arXiv:0708.2090v1.

The paper's product space is built from trade data that are not available
here, so none of its figures can be checked.  The rule itself is
deterministic: a country takes up, round after round, every product whose
proximity to one it holds is greater than the threshold.  The tests are exact.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path

from unde import analytic, simulate
from unde.substrates.static import StaticGraph


def test_hand_computed_diffusion() -> None:
    """Six products.  Proximities: 0-1 0.7, 1-2 0.61, 2-3 0.6, 3-4 0.9, 0-5 0.55, 5-4 0.58.

    From product 0 with threshold 0.6: round 1 reaches 1 (0.7 > 0.6; 0.55 is
    not), round 2 reaches 2 (0.61), and 2-3 at exactly 0.6 does not carry
    ('greater than').  With threshold 0.5 everything is reached: 1 and 5 in
    round 1, 2 and 4 in round 2, 3 in round 3.
    """
    g = StaticGraph.from_edges(6, [0, 1, 2, 3, 0, 5], [1, 2, 3, 4, 5, 4], [0.7, 0.61, 0.6, 0.9, 0.55, 0.58])
    r = simulate("PM-226", g, initial=[0])
    assert r.stop_reason == "absorbed" and r.scalars["cascade_size"] == 3 and r.scalars["duration"] == 2
    assert np.array_equal(r.node["first_activation_time"][:3], [0.0, 1.0, 2.0])
    assert np.isnan(r.node["first_activation_time"][3:]).all()
    # the last row is the round that found nothing new, which ends the run
    assert np.array_equal(r.series["active"], [1, 2, 3, 3])
    r = simulate("PM-226", g, initial=[0], proximity_threshold=0.5)
    assert np.array_equal(r.node["first_activation_time"], [0.0, 1.0, 2.0, 3.0, 2.0, 1.0])
    # two starting products: 3 and 4 hold each other, 2 stays out of reach at 0.6
    r = simulate("PM-226", g, initial=[4], proximity_threshold=0.6)
    assert np.array_equal(np.flatnonzero(~np.isnan(r.node["first_activation_time"])), [3, 4])

    # 20 rounds when no limit is given (the source's number): a chain of 30 products
    chain = StaticGraph.from_edges(30, np.arange(29), np.arange(1, 30), np.full(29, 0.9))
    r = simulate("PM-226", chain, initial=[0])
    assert r.stop_reason == "step-limit" and r.scalars["cascade_size"] == 21
    r = simulate("PM-226", chain, initial=[0], max_steps=100)
    assert r.stop_reason == "absorbed" and r.scalars["cascade_size"] == 30 and r.scalars["duration"] == 29


def _random_space(n: int, seed: int) -> tuple[StaticGraph, sp.csr_array]:
    rng = np.random.default_rng(seed)
    i, j = np.triu_indices(n, 1)
    keep = rng.random(i.size) < 6.0 / n
    w = rng.random(int(keep.sum()))
    g = StaticGraph.from_edges(n, i[keep], j[keep], w)
    a = sp.coo_array((w, (i[keep], j[keep])), shape=(n, n)).tocsr()
    return g, sp.csr_array(a + a.T)


@pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
def test_reached_set_is_the_component_of_the_thresholded_network(threshold: float) -> None:
    """Given enough rounds, the products reached are exactly those connected to
    a starting product by links of proximity above the threshold: the paper's
    point that a disconnected product space cannot be crossed (Fig. 3E, 4)."""
    for seed in range(5):
        g, a = _random_space(400, seed)
        strong = sp.csr_array(a > threshold)
        _, label = connected_components(strong, directed=False)
        start = [int(s) for s in np.random.default_rng(seed).choice(400, size=4, replace=False)]
        r = simulate("PM-226", g, initial=start, proximity_threshold=threshold, max_steps=10_000)
        assert r.stop_reason == "absorbed"
        reached = ~np.isnan(r.node["first_activation_time"])
        assert np.array_equal(reached, np.isin(label, label[start]))
        assert r.scalars["cascade_size"] == reached.sum()


def test_round_of_arrival_is_the_distance_in_the_thresholded_network() -> None:
    """A product is reached in the round equal to its distance, in links above
    the threshold, from the nearest starting product; with the source's 20
    rounds, products farther than 20 links stay out."""
    seen_cut = False
    for seed in range(6):
        g, a = _random_space(1500, seed + 50)
        threshold = 0.72  # leaves a sparse network (mean degree 1.7) with long paths
        strong = sp.csr_array(a > threshold).astype(float)
        start = [int(s) for s in np.random.default_rng(seed).choice(1500, size=2, replace=False)]
        dist = shortest_path(strong, directed=False, unweighted=True, indices=start).min(axis=0)
        r = simulate("PM-226", g, initial=start, proximity_threshold=threshold)
        at = r.node["first_activation_time"]
        near = dist <= 20
        assert np.array_equal(at[near], dist[near]) and np.isnan(at[~near]).all()
        if np.any(np.isfinite(dist) & ~near):
            seen_cut = True
            assert r.stop_reason == "step-limit"
    assert seen_cut, "some trial should have products more than 20 links away"


def test_proximity_and_density_by_hand() -> None:
    """Four countries, three products.  Product 0 is exported by countries
    0, 1, 2; product 1 by 0, 1; product 2 by 2, 3.

    phi_01 = min(2/3, 2/2) = 2/3; phi_02 = min(1/3, 1/2) = 1/3; phi_12 = 0.
    """
    exports = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 1], [0, 0, 1]])
    phi = analytic.product_proximity(exports)
    assert phi == pytest.approx(np.array([[1, 2 / 3, 1 / 3], [2 / 3, 1, 0], [1 / 3, 0, 1]]), rel=1e-15)
    # the definition, pair by pair
    for i in range(3):
        for j in range(3):
            both = np.sum(exports[:, i] & exports[:, j])
            assert phi[i, j] == pytest.approx(min(both / exports[:, i].sum(), both / exports[:, j].sum()))
    # density around each product for a country that exports product 1 only, with the
    # diagonal left out: product 0 has neighbours 1 (2/3, held) and 2 (1/3): 2/3;
    # product 2 has the neighbour 0 only (not held): 0
    off = phi - np.diag(np.diag(phi))
    assert analytic.product_density(off, [0, 1, 0]) == pytest.approx([2 / 3, 0.0, 0.0])
    assert analytic.product_density(off, [1, 1, 1]) == pytest.approx([1.0, 1.0, 1.0])
    # a product nobody exports has proximity 0 to everything, and density 0
    phi4 = analytic.product_proximity(np.c_[exports, np.zeros(4, int)])
    assert np.all(phi4[3] == 0) and analytic.product_density(phi4, [1, 0, 0, 0])[3] == 0.0
    # the proximity network, thresholded, is what the diffusion runs on
    i, j = np.triu_indices(3, 1)
    g = StaticGraph.from_edges(3, i, j, phi[i, j])
    r = simulate("PM-226", g, initial=[1], proximity_threshold=0.5)
    assert np.array_equal(r.node["first_activation_time"][:2], [1.0, 0.0])
    assert np.isnan(r.node["first_activation_time"][2])
