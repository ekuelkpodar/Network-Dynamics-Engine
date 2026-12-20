"""PM-561, the distributed minimum spanning tree algorithm.

Checked against R. G. Gallager, P. A. Humblet and P. M. Spira, 'A
distributed algorithm for minimum-weight spanning trees', ACM Trans.
Program. Lang. Syst. 5 (1983) 66-77: the appendix's algorithm finds the
minimum spanning tree, and the message, level and time bounds of
Section 6 hold.
"""

from __future__ import annotations

import math

import numpy as np

from unde import simulate
from unde.analytic_ghs import ghs_level_bound, ghs_message_bound, ghs_time_bound, message_bits
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-561")

CASES = [(2, 1.0), (3, 2.0), (8, 7.0), (30, 3.0), (60, 8.0), (150, 4.0), (300, 6.0)]


def test_the_algorithm_finds_the_minimum_spanning_tree() -> None:
    """On graphs from a single link to complete graphs, with random delays, every run
    halts with exactly the minimum spanning tree marked Branch at both ends."""
    for seed, (n, k) in enumerate(CASES * 2):
        run = simulate(MODEL, None, {"nodes": n, "mean_degree": k,
                                     "max_delay": 0.1 + seed % 3}, seed=seed)
        s = run.scalars
        assert s["halted"] and s["is_minimum_spanning_tree"], (n, k, seed)
        assert s["tree_edges"] == n - 1 and s["branch_marks_agree"]
        assert math.isclose(s["tree_weight"], s["minimum_weight"])
        assert run.series["fragments"][-1] == 1
        # the fragment count only falls as fragments merge
        assert np.all(np.diff(run.series["fragments"]) <= 0)


def test_messages_stay_under_5n_log_n_plus_2e() -> None:
    """Section 6: at most 5 N log2 N + 2 E messages, of which at most 2 E are tests or
    rejects that end in a rejection; each carries one weight and log2 8N bits."""
    for seed, (n, k) in enumerate([(50, 4.0), (200, 6.0), (500, 10.0), (100, 99.0)]):
        s = simulate(MODEL, None, {"nodes": n, "mean_degree": k}, seed=seed).scalars
        assert s["messages"] <= ghs_message_bound(n, s["edges"])
        assert s["messages_reject"] <= s["edges"]
        # every node sends at least one connect, and tree links carry the initiates
        assert s["messages_connect"] >= n - 1
    assert math.isclose(message_bits(1024), 13.0)


def test_levels_and_time_stay_within_the_bounds() -> None:
    """A level-L fragment has at least 2^L nodes, so levels stay at or below log2 N;
    with all nodes awake and unit delays the run ends by 5 N log2 N."""
    for seed, n in enumerate((16, 64, 256, 1024)):
        run = simulate(MODEL, None, {"nodes": n}, seed=seed)
        s = run.scalars
        assert s["highest_level"] <= ghs_level_bound(n)
        assert s["completion_time"] <= ghs_time_bound(n)
        assert np.all(run.node["level"] <= ghs_level_bound(n))
        # in fact far faster than the worst case on random graphs
        assert s["completion_time"] < 0.2 * ghs_time_bound(n)
    assert ghs_level_bound(1000) == 9


def test_one_node_can_start_it() -> None:
    """'The algorithm can be initiated spontaneously at any node': with only one node
    awake at the start, the others are woken by its messages and the tree is found."""
    for seed in range(4):
        run = simulate(MODEL, None, {"nodes": 120}, seed=seed, variant="single_start")
        assert run.series["awake nodes"][1] < 0.5
        assert run.series["awake nodes"][-1] == 1.0
        assert run.scalars["is_minimum_spanning_tree"]
