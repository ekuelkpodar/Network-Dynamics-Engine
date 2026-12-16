"""WP-S2: stochastic block model fitting (likelihood, refinement, ICL, matching)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from unde.substrates.generators import erdos_renyi, stochastic_block_model
from unde.substrates.static import StaticGraph
from usde.structure import sbm
from usde.structure.netlsd import undirected_adjacency


def test_usde_sbm_loglik_hand_computed() -> None:
    a = undirected_adjacency(StaticGraph.from_edges(4, [0, 2, 1], [1, 3, 2]))
    labels = np.array([0, 0, 1, 1])
    # within each block: 1 edge on 1 pair (p = 1); between: 1 edge on 4 pairs; classes 2 and 2 of 4
    expected = math.log(0.25) + 3 * math.log(0.75) + 4 * math.log(0.5)
    assert sbm.loglik(a, labels, 2) == pytest.approx(expected, rel=1e-12)
    e, sizes = sbm.block_counts(a, labels, 2)
    assert e.tolist() == [[1.0, 1.0], [1.0, 1.0]] and sizes.tolist() == [2.0, 2.0]


def test_usde_sbm_refinement_never_lowers_the_likelihood_and_keeps_its_bookkeeping() -> None:
    g = stochastic_block_model([30, 30, 30], [[0.3, 0.02, 0.02], [0.02, 0.3, 0.02], [0.02, 0.02, 0.3]], seed=4)
    a = undirected_adjacency(g)
    for s in range(3):
        start = np.random.default_rng(s).integers(0, 3, 90)
        before = sbm.loglik(a, start, 3)
        labels, ll = sbm.refine(a, start, 3)
        assert ll >= before
        assert ll == pytest.approx(sbm.loglik(a, labels, 3), rel=1e-12)


def test_usde_sbm_icl_picks_one_block_on_erdos_renyi() -> None:
    for s in range(2):
        assert sbm.fit(undirected_adjacency(erdos_renyi(200, 6, seed=s)), seed=s).k == 1


@pytest.mark.parametrize("k", [2, 3])
def test_usde_sbm_recovers_planted_blocks(k: int) -> None:
    sizes = [60] * k
    p = [[0.15 if i == j else 0.01 for j in range(k)] for i in range(k)]
    f = sbm.fit(undirected_adjacency(stochastic_block_model(sizes, p, seed=1)), seed=1)
    assert f.k == k and sorted(f.sizes) == sizes
    agree, _ = sbm.match(np.repeat(np.arange(k), sizes), f.labels)
    assert agree >= 0.95
    assert f.icl == max(f.icl_by_k.values())


def test_usde_sbm_fixed_k_and_matching_up_to_permutation() -> None:
    g = stochastic_block_model([40, 40], [[0.2, 0.01], [0.01, 0.2]], seed=2)
    f = sbm.fit(undirected_adjacency(g), seed=0, k_min=2, k_max=2)
    assert f.k == 2 and list(f.icl_by_k) == [2]
    true = np.repeat([0, 1], 40)
    agree, mapping = sbm.match(true, 1 - true)
    assert agree == 1.0 and mapping.tolist() == [1, 0]
    assert sbm.canonical(np.array([2, 2, 0, 1, 0])).tolist() == [0, 0, 1, 2, 1]


def test_usde_sbm_is_deterministic() -> None:
    a = undirected_adjacency(stochastic_block_model([50, 50, 50], [[0.2, 0.02, 0.02], [0.02, 0.2, 0.02],
                                                                 [0.02, 0.02, 0.2]], seed=3))
    f1, f2 = sbm.fit(a, seed=5), sbm.fit(a, seed=5)
    assert f1.labels.tolist() == f2.labels.tolist() and f1.icl_by_k == f2.icl_by_k


def test_usde_sbm_refuses_tiny_graphs() -> None:
    with pytest.raises(ValueError, match="at least 4 nodes"):
        sbm.fit(undirected_adjacency(StaticGraph.from_edges(3, [0], [1])))
