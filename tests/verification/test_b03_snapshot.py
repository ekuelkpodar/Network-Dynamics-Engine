"""Verification of PM-529, Chandy and Lamport's distributed snapshot (ACM
TOCS 3(1), 63-75, 1985)."""

from __future__ import annotations

import igraph as ig
import numpy as np

from unde import simulate
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-529")
P: dict[str, float] = {"rate": 1.0, "delay": 1.0, "money": 10, "sends": 20, "interval": 10.0, "initiators": 1}


def _graph(n: int, edges: list[tuple[int, int]]) -> StaticGraph:
    e = np.asarray(edges, np.int64)
    return StaticGraph.from_edges(n, e[:, 0], e[:, 1], directed=True)


def _strong(n: int, m: int, seed: int) -> StaticGraph:
    """A strongly connected random directed network with m arcs."""
    rng = np.random.default_rng(seed)
    while True:
        pairs = [(int(a), int(b)) for a, b in rng.integers(0, n, (4 * m, 2)) if a != b]
        arcs = list(dict.fromkeys(pairs))[:m]
        if ig.Graph(n=n, edges=arcs, directed=True).is_connected(mode="strong"):
            return _graph(n, arcs)


def test_recorded_state_conserves_money() -> None:
    """S* is a global state of the computation: the money recorded in the
    processes and channels is exactly the money in the system, and no
    message is received before its receiver records if it was sent after
    its sender recorded."""
    for seed in range(4):
        r = simulate(M, _strong(15, 40, seed), {**P, "sends": 0, "initiators": 1 + seed}, seed=seed,
                     max_steps=200)
        ev = r.events
        assert r.scalars["snapshots"] >= 10
        assert np.all(ev["snapshot_recorded_total"] == 150) and np.all(ev["snapshot_true_total"] == 150)
        assert r.scalars["orphans"] == 0


def test_channel_states_are_the_messages_in_flight() -> None:
    """Section 3.1: the state recorded for a channel is the messages sent
    before the sender recorded and received after the receiver recorded."""
    for seed in range(3):
        r = simulate(M, _strong(12, 30, 10 + seed), {**P, "sends": 0, "delay": 3.0}, seed=seed, max_steps=150)
        ev = r.events
        assert np.array_equal(ev["snapshot_channel_messages"], ev["snapshot_in_flight"])
        assert ev["snapshot_channel_messages"].sum() > 0


def test_recorded_state_need_not_have_occurred() -> None:
    """Example 2.2: S* need not be any global state the system passed
    through during the snapshot (Theorem 1 only makes it reachable from the
    start state, with the end state reachable from it)."""
    r = simulate(M, _strong(10, 25, 3), {**P, "sends": 0}, seed=5, max_steps=200)
    assert r.scalars["unseen_states"] > 0 and r.scalars["conservation_errors"] == 0


def test_every_process_records_on_strongly_connected_networks() -> None:
    """Termination: if every process can be reached from an initiator,
    every process records and the snapshot ends; a process no marker can
    reach never records."""
    r = simulate(M, _strong(20, 50, 4), {**P, "sends": 0}, seed=1, max_steps=100)
    assert r.scalars["snapshots"] >= 8
    # 0 -> 1 <-> 2 <-> 3: process 0 has no incoming channel
    g = _graph(4, [(0, 1), (1, 2), (2, 1), (2, 3), (3, 2)])
    stuck = 0
    for seed in range(12):
        r = simulate(M, g, {**P, "sends": 0}, seed=seed, max_steps=45)
        if r.scalars["in_progress"]:  # a snapshot that process 0 did not start can never end
            stuck += 1
            assert 0 not in r.events["initiators"] and r.scalars["recorded_now"] == 3
            assert r.scalars["snapshots"] < 4
        else:
            assert r.scalars["snapshots"] == 4
    assert 0 < stuck < 12


def test_stable_property_detection() -> None:
    """Section 5: definite = y(S*) for the stable property 'computation has
    terminated' satisfies y(S_start) => definite and definite => y(S_end);
    termination is detected by the first snapshot that starts after it."""
    for seed in range(6):
        r = simulate(M, _strong(12, 30, 20 + seed), {**P, "sends": 5}, seed=seed, max_steps=2000)
        s, ev = r.scalars, r.events
        assert r.stop_reason == "absorbed" and s["detected"]
        assert s["false_detections"] == 0 and s["missed_detections"] == 0
        assert ev["snapshot_definite"][-1] and not ev["snapshot_definite"][:-1].any()
        assert not ev["snapshot_y_start"][:-2].any()


def test_fifo_channels_are_needed() -> None:
    """Channels are FIFO in the source's model; if messages may overtake the
    marker, recorded states lose or double-count money."""
    r = simulate(M, _strong(15, 40, 6), {**P, "sends": 0, "delay": 2.0}, seed=1, max_steps=200, variant="non-fifo")
    assert r.scalars["conservation_errors"] > 0 and r.scalars["orphans"] > 0
