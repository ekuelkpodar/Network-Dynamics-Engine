"""Verification of PM-372 Diffusing computation (diffusing-computation rule
of engine E1).

Source: E. W. Dijkstra, C. S. Scholten, 'Termination detection for
diffusing computations', Inf. Process. Lett. 11, 1 (1980) (EWD 687a).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from unde import simulate
from unde.substrates import directed_random, erdos_renyi, watts_strogatz

_GRAPHS = (erdos_renyi(60, 4, seed=1), watts_strogatz(60, 4, 0.1, seed=2), directed_random(60, 3, seed=3))


def _runs(variant: str | None = None, seeds: int = 8) -> list[Any]:
    return [simulate("PM-372", g, seed=s, variant=variant, mu=1.2, cap=600) for g in _GRAPHS for s in range(seeds)]


def test_signals_return_the_environment_to_neutral_after_termination() -> None:
    """Theorem 1: after the computation proper has ended, the signals bring
    the environment back to the neutral state, and in the ultimate state
    C = D at every node.  With cornets every node is neutral and every edge
    has carried as many signals as messages."""
    for variant in (None, "bag"):
        for r in _runs(variant):
            sc = r.scalars
            assert r.stop_reason == "absorbed" and sc["environment_neutral"]
            assert sc["computation_ended_at"] >= 0 and sc["min_deficit"] >= 0
            assert np.array_equal(r.node["C"], r.node["D"])
            if variant is None:
                assert sc["all_neutral"] and sc["balanced_edges"]
                assert sc["messages"] == sc["signals"]
                assert sc["environment_neutral_at"] >= sc["computation_ended_at"]
    g = erdos_renyi(30, 4, seed=4)
    r = simulate("PM-372", g, seed=1, mu=0.0)
    assert r.scalars["messages"] == r.scalars["signals"] == np.diff(np.asarray(g.indptr))[0]


def test_neutral_environment_means_the_computation_has_ended() -> None:
    """Theorem 2: with cornets the environment is never neutral while any
    node can still send a message or is engaged."""
    for r in _runs(None, seeds=15):
        assert r.scalars["neutral_while_running"] == 0


def test_engagement_edges_form_a_tree() -> None:
    """Invariant P4 through the cornets: at every step each engaged node's
    oldest predecessor is engaged, and following oldest predecessors always
    leads back to the environment (the engagement edges form a rooted tree)."""
    for r in _runs(None):
        assert r.scalars["tree_breaks"] == 0


def test_plain_bags_can_report_termination_too_early() -> None:
    """Without cornets (any unanswered predecessor may be signalled) the
    invariants P0 to P3 and Theorem 1 still hold, but P4 does not: the
    environment can turn neutral while the computation is still going on."""
    early = [r.scalars["neutral_while_running"] > 0 for r in _runs("bag")]
    assert sum(early) >= 5
