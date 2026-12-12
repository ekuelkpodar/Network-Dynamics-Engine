"""Unit tests for the pieces behind PM-316, PM-278 and PM-291: the random
variates, the reaction-network generator, the pairing of reaction halves and
the input checks of the three engines."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from unde import simulate
from unde.engines.e1_bistable import field_step
from unde.engines.e8_cascade import mirror_pairs
from unde.engines.rng import seed_state
from unde.engines.variates import gamma, normal, poisson
from unde.substrates import barabasi_albert
from unde.substrates.generators import from_spec, reaction_network
from unde.substrates.static import StaticGraph


@pytest.mark.parametrize("mean", [0.3, 4.0, 9.9, 10.0, 37.5, 900.0])
def test_poisson_variates(mean: float) -> None:
    rng = seed_state(np.uint64(3))
    draws = np.array([poisson(rng, mean) for _ in range(100_000)])
    assert abs(draws.mean() - mean) < 5 * math.sqrt(mean / draws.size)
    assert draws.var() == pytest.approx(mean, rel=0.03)
    # the whole distribution, in ten classes of equal probability as far as whole numbers allow
    edges = np.unique(stats.poisson.ppf(np.linspace(0.1, 0.9, 9), mean))
    observed = np.bincount(np.searchsorted(edges, draws, side="left"), minlength=edges.size + 1)
    expected = np.diff(np.concatenate([[0.0], stats.poisson.cdf(edges, mean), [1.0]])) * draws.size
    assert stats.chisquare(observed, expected).pvalue > 1e-4
    assert poisson(rng, 0.0) == 0


@pytest.mark.parametrize("shape", [0.05, 0.5, 1.0, 2.5, 40.0])
def test_gamma_variates(shape: float) -> None:
    rng = seed_state(np.uint64(4))
    draws = np.array([gamma(rng, shape) for _ in range(100_000)])
    assert stats.kstest(draws, stats.gamma(shape).cdf).pvalue > 1e-4
    assert gamma(rng, 0.0) == 0.0
    # a very small shape gives values that underflow to exactly 0, the limit of the distribution
    assert np.mean([gamma(rng, 1e-4) == 0.0 for _ in range(2000)]) > 0.85


def test_normal_variates() -> None:
    rng = seed_state(np.uint64(5))
    draws = np.array([normal(rng) for _ in range(100_000)])
    assert stats.kstest(draws, stats.norm.cdf).pvalue > 1e-4


def test_reaction_network_generator() -> None:
    g = reaction_network(30, 40, 0.5, seed=2)
    assert g.directed and g.n_nodes > 70
    src = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    assert np.all((src < 30) != (g.indices < 30))  # every arrow joins a metabolite and a reaction
    partner = mirror_pairs(g, 30)
    paired = np.flatnonzero(partner >= 0)
    assert paired.size == 2 * (g.n_nodes - 70) and np.all(partner[partner[paired]] == paired)
    assert np.all(partner[:30] == -1)
    again = from_spec(g.spec)
    assert again.fingerprint() == g.fingerprint()
    assert reaction_network(30, 40, 0.0, seed=2).n_nodes == 70
    with pytest.raises(ValueError, match="at least 4 metabolites"):
        reaction_network(3, 5)


def test_mirror_pairs_take_each_node_once() -> None:
    # metabolites 0, 1; reaction nodes 2 and 4 are 0 -> 1, node 3 is 1 -> 0, node 5 is 0 -> 0 (dropped loop)
    g = StaticGraph.from_edges(6, [0, 2, 1, 3, 0, 4], [2, 1, 3, 0, 4, 1], directed=True)
    assert mirror_pairs(g, 2).tolist() == [-1, -1, 3, 2, -1, -1]


def test_flux_cascade_input_checks() -> None:
    g = reaction_network(30, 40, 0.3, seed=1)
    with pytest.raises(ValueError, match="no default"):
        simulate("PM-278", g)
    with pytest.raises(ValueError, match="every arrow must join"):
        simulate("PM-278", g, params={"metabolites": 31})
    with pytest.raises(ValueError, match="leave no reaction"):
        simulate("PM-278", g, params={"metabolites": g.n_nodes})
    with pytest.raises(ValueError, match="reaction nodes"):
        simulate("PM-278", g, params={"metabolites": 30}, initial={"mode": "nodes", "nodes": [3]})
    with pytest.raises(ValueError, match="directed"):
        simulate("PM-278", barabasi_albert(40, 2, seed=1), params={"metabolites": 20})
    with pytest.raises(ValueError, match="-1 alone"):
        simulate("PM-278", g, params={"metabolites": 30, "reservoirs": [-1, 2]})
    # two realisations with one seed remove the same reaction
    a = simulate("PM-278", g, params={"metabolites": 30}, seed=9)
    b = simulate("PM-278", g, params={"metabolites": 30}, seed=9)
    assert a.scalars == b.scalars and a.scalars["damage"] >= 1 and a.scalars["n_removed"] == 1
    np.testing.assert_array_equal(a.node["final_state"], b.node["final_state"])


def test_attention_input_checks() -> None:
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-316", params={"topics": 5})
    with pytest.raises(ValueError, match="whole number"):
        simulate("PM-316", params={"topics": 2.5}, max_time=1.0)
    with pytest.raises(ValueError, match="volumes"):
        simulate("PM-316", params={"topics": 3}, initial={"mode": "values", "values": [0.1, 0.2]},
                 max_time=1.0)
    with pytest.raises(ValueError, match="positive"):
        simulate("PM-316", params={"topics": 2}, initial={"mode": "values", "values": [0.1, 0.0]},
                 max_time=1.0)
    run = simulate("PM-316", params={"topics": 30, "transient": 0.0}, max_time=3.0, seed=1)
    assert set(run.series) == {"total_volume", "largest_volume", "mean_memory"}
    assert run.events["volume"].shape == (30,) and np.all(run.events["volume"] > 0)
    assert run.scalars["n_peaks"] == run.events["peak_height"].size > 0


def test_field_model_input_checks_and_open_boundary() -> None:
    with pytest.raises(ValueError, match="too long"):
        simulate("PM-291", params={"dt": 0.5}, max_time=3)
    with pytest.raises(ValueError, match=">= 2"):
        simulate("PM-291", params={"side": 1}, max_time=3)
    with pytest.raises(ValueError, match="between 2 and"):
        simulate("PM-291", params={"side": 5000}, max_time=3)
    with pytest.raises(ValueError, match="whole number"):
        simulate("PM-291", params={"ensemble": "fixed-energy", "dt": 0.03}, max_time=3)
    a = simulate("PM-291", params={"side": 10}, max_time=200, seed=4)
    b = simulate("PM-291", params={"side": 10}, max_time=200, seed=4)
    np.testing.assert_array_equal(a.events["size"], b.events["size"])
    assert a.scalars["n_avalanches"] == 200 and np.all(a.events["size"] > 0)
    assert np.all(a.events["site_density"] == 0.0)  # every step ends with a quiet lattice
    # energy only enters by the kicks (0.1 each) and only leaves through the edge
    assert a.events["site_energy"].sum() <= 100 * 0.5 + 200 * 0.1 + 1e-9

    # one step without noise on an open 3 x 3 lattice: the corner site keeps
    # e^(-4 D dt) of a pulse when a + omega E = 0 and the nonlinear terms are off, and the
    # energy lost is what diffused over the edge
    rho = np.zeros((3, 3))
    rho[0, 0] = 1.0
    energy = np.zeros((3, 3))
    box = np.array([0, 1, 0, 1], np.int64)
    total = field_step(rho, energy, np.zeros((3, 3)), box, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.01, False,
                       seed_state(np.uint64(1)))
    assert rho[0, 0] == pytest.approx(math.exp(-0.04))
    assert rho[0, 1] == rho[1, 0] == pytest.approx((1 - math.exp(-0.04)) / 4, rel=1e-12)  # (e^x - 1)/beta * alpha
    assert total == pytest.approx(rho.sum()) and box.tolist() == [0, 2, 0, 2]
    assert energy.sum() == pytest.approx(-0.02)  # two of the corner's four links lead outside
    assert energy[0, 0] == pytest.approx(-0.04) and energy[0, 1] == pytest.approx(0.01)
