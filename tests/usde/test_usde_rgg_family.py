"""The random geometric (spatial) generator family of D16."""

from __future__ import annotations

import math

import numpy as np
import pytest

from usde.structure import generators as G
from usde.structure.abc_rf import draw_spec
from usde.structure.selection import n_free_parameters


def test_pair_probability_matches_monte_carlo():
    rng = np.random.default_rng(0)
    a, b = rng.uniform(size=(200_000, 2)), rng.uniform(size=(200_000, 2))
    d = np.linalg.norm(a - b, axis=1)
    for r in (0.05, 0.2, 0.5):
        assert G.rgg_pair_probability(r) == pytest.approx(np.mean(d < r), abs=3e-3)
    assert G.rgg_pair_probability(1.0) == pytest.approx(math.pi - 8 / 3 + 0.5)


def test_radius_estimate_recovers_the_generating_radius():
    est = []
    for s in range(5):
        g = G.random_geometric(400, 0.08, seed=s)
        est.append(G.estimate(g, "random_geometric").args["radius"])
    assert np.mean(est) == pytest.approx(0.08, rel=0.03)


def test_generator_is_seeded_spatially_clustered_and_rebuildable():
    g = G.random_geometric(300, 0.09, seed=4)
    h = G.build_from_spec(g.spec.to_dict())
    assert g.fingerprint() == h.fingerprint()
    assert G.random_geometric(300, 0.09, seed=5).fingerprint() != g.fingerprint()
    from usde.evaluation.generators import clustering
    assert clustering(g) == pytest.approx(1 - 3 * math.sqrt(3) / (4 * math.pi), abs=0.06)


def test_spec_checks_prior_and_parameter_count():
    G.check_spec({"generator": "random_geometric", "args": {"n": 100, "radius": 0.1}, "seed": 1})
    for bad in ({"n": 100, "radius": 0.0}, {"n": 100, "radius": 1.5}, {"n": 100}):
        with pytest.raises(ValueError):
            G.check_spec({"generator": "random_geometric", "args": bad, "seed": 1})
    spec = draw_spec("random_geometric", 200, 6.0, np.random.default_rng(0))
    assert 0 < spec["radius"] < 1
    fit = G.fit_generator(G.random_geometric(200, 0.1, seed=0), "random_geometric", n_boot=3)
    assert fit.status == "fitted" and n_free_parameters(fit) == 1
    assert G.resolve_names(["rgg"]) == ["random_geometric"]


def test_earlier_generators_keep_their_seed_positions():
    assert G.GENERATORS[:7] == ("erdos_renyi", "barabasi_albert", "watts_strogatz", "random_regular",
                                "power_law_configuration_es", "stochastic_block_model", "directed_random")
    assert G.GENERATORS[-1] == "random_geometric"


def test_not_applicable_to_directed_graphs():
    from unde.substrates.generators import directed_random
    assert G.fit_generator(directed_random(50, 3, seed=0), "random_geometric", n_boot=0).status == "not-applicable"
