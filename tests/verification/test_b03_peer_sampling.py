"""Verification of PM-492 Gossip-based peer sampling (peer-sampling rule of
engine E1).

Source: M. Jelasity, S. Voulgaris, R. Guerraoui, A.-M. Kermarrec, M. van
Steen, 'Gossip-based peer sampling', ACM Trans. Comput. Syst. 25(3), 8
(2007).  The source uses N = 10^4 and c = 30; the tests use N = 2000 and
c = 30 to keep run times short.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

from unde import simulate

N = 2000


@cache
def _run(variant: str | None, h: int, s: int, seed: int = 1, steps: int = 60, f: float = 0.0,
         t_f: int = 300) -> Any:
    return simulate("PM-492", None, seed=seed, variant=variant, N=N, H=h, S=s, max_steps=steps, f=f, t_f=t_f)


def test_pushpull_converges_to_the_same_overlay_from_any_start() -> None:
    """Section 4.1.1 (Fig. 3, Fig. 8): from random views, a ring lattice or a
    growing overlay, the pushpull protocols reach the same indegree spread,
    clustering and path length; the lattice's high clustering disappears."""
    runs = [_run(v, 1, 14) for v in (None, "lattice", "growing")]
    std = [r.scalars["indegree_std"] for r in runs]
    cc = [r.scalars["clustering"] for r in runs]
    pl = [r.scalars["path_length"] for r in runs]
    assert max(std) / min(std) < 1.1 and max(cc) / min(cc) < 1.15 and max(pl) / min(pl) < 1.02
    assert runs[1].series["indegree std"][0] == 0.0
    assert all(r.scalars["outside_largest_cluster"] == 0 for r in runs)


def test_push_protocols_bootstrap_poorly_when_growing() -> None:
    """Table II and Fig. 2: in the growing scenario the push protocols keep a
    huge indegree at the contact node, and (rand, healer, push) always ends
    partitioned; pushpull balances the indegree within a few cycles of the
    end of growth and never partitions."""
    for s in range(3):
        rhp = _run("growing-rand-push", 15, 0, seed=s, steps=100).scalars
        assert rhp["outside_largest_cluster"] > 0
    push = _run("growing-push", 0, 15, steps=100).scalars
    pull = _run("growing", 0, 15, steps=100)
    assert push["max_indegree"] > 0.5 * N
    assert pull.scalars["max_indegree"] < 0.05 * N
    assert pull.series["max indegree"][30] < 0.5 * pull.series["max indegree"][20]


def test_swapping_is_closest_to_a_random_graph_and_healing_clusters() -> None:
    """Figs. 4 and 9: increasing H or S lowers the indegree spread (blind has
    the largest); clustering is driven by H (healer far above the random
    graph's c-dependent level, swapper close to it); the path length is
    short for all, shortest for large S."""
    blind, healer, swapper = (_run(None, h, s).scalars for h, s in ((0, 0), (15, 0), (0, 15)))
    random_std = np.sqrt(30 * (1 - 30 / N))
    assert blind["indegree_std"] > healer["indegree_std"] > swapper["indegree_std"]
    assert swapper["indegree_std"] < random_std < blind["indegree_std"]
    random_cc = 60 / N  # undirected degree about 2c in a random overlay
    assert healer["clustering"] > 3 * random_cc and abs(swapper["clustering"] / random_cc - 1) < 0.15
    assert swapper["path_length"] <= min(blind["path_length"], healer["path_length"]) < 2.4


def test_overlay_survives_massive_removal() -> None:
    """Section 5.1 (Fig. 10): removing random nodes from a converged overlay
    does not partition it until well beyond half of the nodes are gone."""
    for f in (0.5, 0.6):
        sc = _run(None, 1, 14, steps=41, f=f, t_f=40).scalars
        assert sc["outside_largest_cluster"] == 0 and sc["live_nodes"] == int(N * (1 - f))


def test_healing_removes_dead_links() -> None:
    """Section 5.1 (Fig. 11): after half the nodes fail, about half of each
    view are dead links; with H = 15 they are all gone in about 5 cycles,
    with H = 1 in tens of cycles, and with H = 0 many remain."""
    heal = _run(None, 15, 0, steps=80, f=0.5, t_f=30).series["dead links (%)"]
    one = _run(None, 1, 14, steps=80, f=0.5, t_f=30).series["dead links (%)"]
    none = _run(None, 0, 15, steps=80, f=0.5, t_f=30).series["dead links (%)"]
    assert 40 < heal[31] <= 50 and heal[36] < 0.5
    assert one[40] > 5 and one[60] < 0.5
    assert none[-1] > 20
