"""Verification of PM-530, Lamport's logical and physical clocks (CACM
21(7), 558-565, 1978)."""

from __future__ import annotations

from typing import Any

import igraph as ig
import numpy as np

from unde import simulate
from unde.analytic_clocks import lamport_anomaly_free, lamport_skew_bound
from unde.models.catalogue import SPECS
from unde.substrates import StaticGraph

M = next(s for s in SPECS if s.id == "PM-530")
P: dict[str, float] = {"rate": 1.0, "delay": 0.01, "jitter": 0.01, "period": 1.0, "drift": 0.001,
                       "offset": 1.0, "hold": 0.5, "requests": 5}


def _graph(n: int, edges: list[tuple[int, int]], directed: bool = False) -> StaticGraph:
    e = np.asarray(edges, np.int64)
    return StaticGraph.from_edges(n, e[:, 0], e[:, 1], directed=directed)


def _ring(n: int) -> StaticGraph:
    return _graph(n, [(i, (i + 1) % n) for i in range(n)], directed=True)


def _vector_clocks(ev: dict[str, Any], n: int) -> np.ndarray:
    """Vector times of the logged events (in time order): a -> b exactly
    when V(a) <= V(b) componentwise and a != b."""
    local = np.zeros((n, n), np.int64)
    sent: dict[int, np.ndarray] = {}
    out = np.zeros((ev["event_process"].size, n), np.int64)
    for k, (p, kind, m) in enumerate(zip(ev["event_process"], ev["event_kind"], ev["event_message"], strict=True)):
        if kind == 2:
            local[p] = np.maximum(local[p], sent.pop(int(m)))
        local[p, p] += 1
        if kind == 1:
            sent[int(m)] = local[p].copy()
        out[k] = local[p]
    return out


def _logical_run(seed: int) -> tuple[dict[str, Any], np.ndarray]:
    g = ig.Graph.Erdos_Renyi(12, m=30, directed=True)
    r = simulate(M, _graph(12, [tuple(e) for e in g.get_edgelist()], directed=True), {**P, "delay": 0.7},
                 seed=seed, variant="logical", max_steps=25)
    return r.events, _vector_clocks(r.events, 12)


def test_logical_clocks_satisfy_the_clock_condition() -> None:
    """IR1 and IR2 give C1 (clocks rise along a process), C2 (a receipt is
    later than its send) and hence the Clock Condition: a -> b implies
    C(a) < C(b).  The converse fails: some concurrent events have ordered
    clocks."""
    for seed in range(3):
        ev, vc = _logical_run(seed)
        clock, proc = ev["event_clock"], ev["event_process"]
        for p in range(12):
            assert np.all(np.diff(clock[proc == p]) > 0)  # C1
        send = {int(m): int(c) for m, c, k in zip(ev["event_message"], clock, ev["event_kind"], strict=True) if k == 1}
        for m, c, k in zip(ev["event_message"], clock, ev["event_kind"], strict=True):
            if k == 2:
                assert c > send[int(m)]  # C2
        before = np.all(vc[:, None, :] <= vc[None, :, :], axis=2) & ~np.eye(len(vc), dtype=bool)
        a, b = np.nonzero(before)
        assert a.size > 1000 and np.all(clock[a] < clock[b])
        concurrent = ~before & ~before.T & ~np.eye(len(vc), dtype=bool)
        x, y = np.nonzero(concurrent)
        assert np.any(clock[x] < clock[y])


def test_total_order_extends_happened_before() -> None:
    """Ordering events by (C, process) is a total order (no two events
    share both) that extends the happened-before partial order."""
    ev, vc = _logical_run(7)
    keys = list(zip(ev["event_clock"].tolist(), ev["event_process"].tolist(), strict=True))
    assert len(set(keys)) == len(keys)
    rank = {k: i for i, k in enumerate(sorted(keys))}
    r = np.asarray([rank[k] for k in keys])
    before = np.all(vc[:, None, :] <= vc[None, :, :], axis=2) & ~np.eye(len(vc), dtype=bool)
    a, b = np.nonzero(before)
    assert np.all(r[a] < r[b])


def test_mutual_exclusion_conditions() -> None:
    """Rules 1-5 meet conditions I (one holder at a time), II (requests are
    granted in the total order of their timestamps) and III (every request
    is granted), with random delays and FIFO channels."""
    for seed in range(5):
        n = 4 + seed
        r = simulate(M, _graph(n, [(0, 1)]), {**P, "delay": 0.3}, seed=seed, variant="mutual-exclusion",
                     max_steps=10_000)
        assert r.stop_reason == "absorbed"
        ev = r.events
        assert r.scalars["grants"] == 1 + n * 5 and r.scalars["unreleased"] == 0  # III
        start, end = ev["grant_time"], ev["release_time"]
        assert np.all(start[1:] >= end[:-1])  # I: grants are listed in time order and never overlap
        order = list(zip(ev["grant_stamp"][1:].tolist(), ev["grant_process"][1:].tolist(), strict=True))
        assert order == sorted(zip(ev["request_stamp"].tolist(), ev["request_process"].tolist(), strict=True))  # II


def test_physical_clocks_stay_within_the_bound() -> None:
    """Theorem: on a strongly connected network of diameter d, with drift
    below kappa and a message every tau over every arc with unpredictable
    delay below xi, all clocks stay within d (2 kappa tau + xi) after
    t0 + tau d."""
    cases = [_ring(12), _graph(30, [tuple(e) for e in ig.Graph.Barabasi(30, 2).get_edgelist()])]
    for g in cases:
        for seed in range(3):
            r = simulate(M, g, P, seed=seed)
            s = r.scalars
            assert np.isfinite(s["diameter"])
            assert s["skew_bound"] == lamport_skew_bound(int(s["diameter"]), 0.001, 1.0, 0.01)
            assert s["max_skew_after_settling"] < s["skew_bound"]
    eps = lamport_skew_bound(3, 1e-6, 1.0, 0.001)
    assert lamport_anomaly_free(eps, 1e-6, 0.01) and not lamport_anomaly_free(eps, 1e-6, 0.001)


def test_free_running_clocks_drift_apart() -> None:
    """Without IR2' the initial spread stays and drift adds up to 2 kappa t."""
    r = simulate(M, _ring(20), {**P, "offset": 0.0, "drift": 0.01}, seed=2, variant="free-running")
    rate = r.node["rate"]
    assert abs(r.scalars["final_skew"] - (rate.max() - rate.min()) * 200) < 1e-9
    assert r.scalars["final_skew"] > lamport_skew_bound(19, 0.01, 1.0, 0.01) * 0.5


def test_synchronisation_time_and_diameter() -> None:
    """Clocks that start up to one time unit apart come within the bound by
    t0 + tau d; longer rings need longer and allow a larger skew."""
    for n in (5, 10, 20):
        r = simulate(M, _ring(n), P, seed=n)
        skew = r.events["skew_per_step"]
        bound = r.scalars["skew_bound"]
        assert skew[0] > bound
        assert np.all(skew[n:] < bound)
