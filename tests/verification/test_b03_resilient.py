"""Verification of PM-493 Resilient consensus (resilient-consensus rule of
engine E1).

Source: H. J. LeBlanc, H. Zhang, X. Koutsoukos, S. Sundaram, 'Resilient
asymptotic consensus in robust networks', IEEE J. Sel. Areas Commun. 31,
766-781 (2013).
"""

from __future__ import annotations

from typing import Any

import igraph as ig
import numpy as np

from unde import simulate
from unde.analytic_resilient import (
    rc_is_rs_robust,
    rc_preferential_robust,
    rc_prop1_graph,
    rc_prop2_graph,
)
from unde.engines.e1_resilient import wmsr_value
from unde.substrates import StaticGraph


def _graph(inn: list[set[int]]) -> Any:
    src = [j for i, s in enumerate(inn) for j in s]
    dst = [i for i, s in enumerate(inn) for _ in s]
    return StaticGraph.from_edges(len(inn), np.asarray(src), np.asarray(dst), directed=True)


def _steps_to(series: np.ndarray, tol: float) -> int:
    hit = np.flatnonzero(series < tol)
    return int(hit[0]) if hit.size else -1


def test_connectivity_is_not_enough() -> None:
    """Proposition 1 (Fig. 1): two cliques of four with two links per node
    across are 5-connected, yet with F = 2 and no adversary at all W-MSR
    never mixes the two values; plain averaging does."""
    inn = rc_prop1_graph(4, 2)
    und = ig.Graph(n=8, edges=sorted({(min(i, j), max(i, j)) for i, s in enumerate(inn) for j in s}))
    assert und.vertex_connectivity() == 5
    assert not rc_is_rs_robust(inn, 3, 1)
    g = _graph(inn)
    x0 = [0.0] * 4 + [1.0] * 4
    w = simulate("PM-493", g, initial=x0, F=2, k=0, max_steps=100).scalars
    assert w["normal_spread"] == 1.0
    lcp = simulate("PM-493", g, initial=x0, F=2, k=0, variant="lcp", max_steps=100).scalars
    assert lcp["normal_spread"] < 1e-9


def test_wmsr_resists_malicious_nodes_on_robust_networks() -> None:
    """Theorem 1 (sufficiency) and Theorem 5: networks grown by preferential
    attachment with r + s - 1 = 2F + 1 links per new node are
    (F + 1, F + 1)-robust; with F malicious nodes there W-MSR reaches
    consensus without ever leaving the range of the normal initial values,
    whereas the plain linear protocol is dragged out of it (Section VI,
    Fig. 7)."""
    assert rc_is_rs_robust(rc_preferential_robust(9, 2, 2, seed=1), 2, 2)
    assert rc_is_rs_robust(rc_preferential_robust(8, 3, 3, seed=2), 3, 3)
    for f in (1, 2):
        for seed in range(3):
            g = _graph(rc_preferential_robust(30, f + 1, f + 1, seed=seed))
            for variant in (None, "random-adversaries", "constant-attack"):
                sc = simulate("PM-493", g, seed=seed, variant=variant, F=f, k=f, max_steps=400).scalars
                assert sc["normal_spread"] < 1e-6 and sc["steps_outside_initial_range"] == 0
            lcp = simulate("PM-493", g, seed=seed, variant="lcp", F=f, k=f, max_steps=400).scalars
            assert lcp["normal_max"] > lcp["initial_max"] + 0.5


def test_networks_that_are_not_robust_can_be_blocked() -> None:
    """Theorem 1 (necessity) and Theorem 2 (necessity): the two-clique graph
    with one link per node across is not (2, 2)-robust, nor 2-robust; with
    F = 1 its two halves keep their values apart."""
    inn = rc_prop1_graph(5, 1)
    assert not rc_is_rs_robust(inn, 2, 2) and not rc_is_rs_robust(inn, 2, 1)
    sc = simulate("PM-493", _graph(inn), initial=[0.2] * 5 + [0.8] * 5, F=1, k=0, max_steps=200).scalars
    assert abs(sc["normal_spread"] - 0.6) < 1e-12


def test_2f_robust_is_not_enough_for_f_local() -> None:
    """Proposition 2 (Fig. 5): the construction is 2F-robust, yet F malicious
    nodes in S1 holding m and F in S3 holding M (an F-local set) keep x1 at m
    and x2 at M for ever under W-MSR with parameter F."""
    for f in (1,):
        inn, grp = rc_prop2_graph(f)
        assert rc_is_rs_robust(inn, 2 * f, 1)
        n = len(inn)
        bad = set(grp["S1"][:f]) | set(grp["S3"][:f])
        x = np.full(n, 0.5)
        x[grp["S1"][:f]] = 0.0
        x[grp["S3"][:f]] = 1.0
        x[grp["x1"][0]], x[grp["x2"][0]] = 0.0, 1.0
        for _ in range(200):
            x = np.array([x[i] if i in bad else wmsr_value(float(x[i]), x[sorted(inn[i])], f) for i in range(n)])
        assert x[grp["x1"][0]] == 0.0 and x[grp["x2"][0]] == 1.0


def test_time_varying_network_only_slows_consensus() -> None:
    """Corollary 1 and Fig. 8(b): with about half of the edges missing in 9
    of every 10 steps, W-MSR still reaches consensus within the normal
    initial range, only more slowly."""
    g = _graph(rc_preferential_robust(30, 2, 2, seed=4))
    fixed = simulate("PM-493", g, seed=1, max_steps=400)
    vary = simulate("PM-493", g, seed=1, drop=0.5, max_steps=400)
    for r in (fixed, vary):
        assert r.scalars["normal_spread"] < 1e-6 and r.scalars["steps_outside_initial_range"] == 0
    spread_f = fixed.series["normal max"] - fixed.series["normal min"]
    spread_v = vary.series["normal max"] - vary.series["normal min"]
    assert _steps_to(spread_v, 1e-3) > _steps_to(spread_f, 1e-3) > 0
