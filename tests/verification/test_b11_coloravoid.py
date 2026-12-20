"""PM-548, colour-avoiding percolation.

Checked against S. M. Krause, M. M. Danziger and V. Zlatic, 'Optimal
redundancy against disjoint vulnerabilities in networks',
arXiv:1503.04058v1, the preprint of Phys. Rev. X 6 (2016) 041022: the
definition and algorithm of Section II with the S_color^2 pair fraction of
Fig. 1c, Eqs. 4-6 of Section III (Fig. 2a), and the threshold and exponent
of Eq. 8 (Fig. 2c), on Erdos-Renyi graphs.
"""

from __future__ import annotations

import itertools
import math

import networkx as nx
import numpy as np
import scipy.sparse as sp

from unde import simulate
from unde.analytic_coloravoid import (
    color_avoiding_infinite,
    color_avoiding_size,
    color_avoiding_threshold,
    color_avoiding_two,
    er_giant_component,
)
from unde.engines.e10_coloravoid import cac_pair, largest_cac
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-548")


def test_the_largest_component_is_colour_avoiding_connected() -> None:
    """Every pair inside L_color is CAC by the definition, and the fraction of CAC pairs
    is S_color^2 above the threshold (Fig. 1c)."""
    rng = np.random.default_rng(3)
    g = nx.fast_gnp_random_graph(3000, 4.0 / 2999, seed=3)
    adj = nx.to_scipy_sparse_array(g, format="csr")
    adj = sp.csr_matrix(adj)
    color = rng.integers(0, 3, 3000)
    mask, labels = largest_cac(adj, color, 3)
    inside = np.flatnonzero(mask)
    assert inside.size > 1000
    for _ in range(300):
        s, t = (int(x) for x in rng.choice(inside, 2, replace=False))
        assert cac_pair(adj, color, labels, s, t)
    # brute force on a few pairs: delete colour c except the endpoints and look for a path
    for _ in range(40):
        s, t = (int(x) for x in rng.choice(3000, 2, replace=False))
        want = all(
            nx.has_path(g.subgraph([v for v in g if color[v] != c or v in (s, t)]), s, t)
            for c in range(3)
        ) if g.has_node(s) else False
        if g.has_edge(s, t):
            want = True
        assert cac_pair(adj, color, labels, s, t) == want
    run = simulate(MODEL, None, {"nodes": 30000, "min_degree": 3.0, "max_degree": 5.0,
                                 "steps": 3, "pairs": 2000}, seed=1)
    pairs = run.series["colour-avoiding pairs"][-1]
    size = run.series["colour-avoiding component"][-1]
    assert abs(pairs - size**2) < 0.04, (pairs, size**2)


def test_the_component_follows_eq_4() -> None:
    """The simulated L_color follows Eq. 4 across Fig. 2a for C = 3; Eq. 4 is Eq. 5 at C = 2."""
    run = simulate(MODEL, None, {"pairs": 0}, seed=2)
    k = np.asarray(run.t)
    sim = np.asarray(run.series["colour-avoiding component"])
    pred = np.array([color_avoiding_size(x, 3) for x in k])
    assert np.max(np.abs(sim - pred)) < 0.015, np.max(np.abs(sim - pred))
    giant = np.asarray(run.series["giant component"])
    assert np.max(np.abs(giant - [er_giant_component(x) for x in k])) < 0.015
    # the colour-avoiding component never exceeds the giant component
    assert np.all(sim <= giant + 1e-12)
    for x in (1.5, 2.2, 3.0, 4.0, 6.0):
        assert math.isclose(color_avoiding_size(x, 2), color_avoiding_two(x), abs_tol=1e-10)
    run2 = simulate(MODEL, None, {"colors": 2, "pairs": 0, "min_degree": 2.5,
                                  "max_degree": 4.0, "steps": 4}, seed=4)
    for x, s in zip(run2.t, run2.series["colour-avoiding component"], strict=True):
        assert abs(s - color_avoiding_two(x)) < 0.015


def test_the_threshold_and_exponent_of_eq_8() -> None:
    """k_crit = C/(C - 1) and S_color ~ (k - k_crit)^C near it."""
    for c in (2, 3, 4, 6):
        kc = color_avoiding_threshold(c)
        assert kc == c / (c - 1)
        assert color_avoiding_size(kc - 0.02, c) < 1e-12
        assert color_avoiding_size(kc + 0.3, c) > 0
        e1, e2 = 0.01, 0.03
        slope = (math.log(color_avoiding_size(kc + e2, c))
                 - math.log(color_avoiding_size(kc + e1, c))) / math.log(e2 / e1)
        assert abs(slope - c) < 0.25 * c, (c, slope)
    # below k_crit = 1.5 the simulated colour-avoiding component vanishes
    run = simulate(MODEL, None, {"min_degree": 1.0, "max_degree": 1.4, "steps": 5,
                                 "pairs": 0}, seed=5)
    assert max(run.series["colour-avoiding component"]) < 0.01


def test_many_colours_approach_the_two_core() -> None:
    """S_color grows with C towards the giant 2-core of Eq. 6."""
    for k in (2.0, 3.0, 5.0):
        sizes = [color_avoiding_size(k, c) for c in (2, 3, 5, 10, 30, 60)]
        assert all(a <= b + 1e-12 for a, b in itertools.pairwise(sizes))
        assert abs(sizes[-1] - color_avoiding_infinite(k)) < 0.03 * color_avoiding_infinite(k)
    g = nx.fast_gnp_random_graph(50000, 3.0 / 49999, seed=7)
    core = nx.k_core(g, 2)
    giant = max(nx.connected_components(core), key=len)
    assert abs(len(giant) / 50000 - color_avoiding_infinite(3.0)) < 0.01

