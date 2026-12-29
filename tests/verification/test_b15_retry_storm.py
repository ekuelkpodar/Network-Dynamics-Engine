"""PM-326, metastable failure under request retries.

Checked against N. Bronson, A. Aghayev, A. Charapko and T. Zhu, 'Metastable
failures in distributed systems', HotOS '21, 221-227: Section 2.1 (a 300 QPS
database, 1 s timeout and one retry at 280 QPS; a 10 s outage leaves the
clients sending 560 QPS with no goodput), Fig. 2 (stable below 150 QPS;
recovery needs the load below 150 QPS or retries below 20 QPS; goodput
equals the load on the healthy branch and is zero on the metastable one)
and Section 4 (a system near its hidden capacity survives larger triggers
than one near its advertised capacity).
"""

from __future__ import annotations

import numpy as np

from unde import simulate
from unde.models.catalogue import SPECS

MODEL = next(spec for spec in SPECS if spec.id == "PM-326")


def _run(seed: int = 1, **params: float) -> dict:
    r = simulate(MODEL, None, params, seed=seed)
    assert r.stop_reason == "absorbed"
    return r.scalars


def test_section_2_1_outage_leaves_the_database_stuck() -> None:
    """280 QPS, 10 s outage: afterwards the database sees twice the user load (every request
    retried), every query times out and goodput is zero, to the end of the run."""
    for seed in range(3):
        s = _run(seed)
        assert s["metastable"] and s["final_goodput"] == 0
        assert abs(s["final_query_rate"] - 560) < 15
        assert s["final_mean_delay"] > 1.0  # every answer comes after the 1 s timeout
    r = simulate(MODEL, None, {}, seed=0)
    good = r.series["goodput"]
    assert good[10:55].mean() > 270  # healthy before the outage at 60 s
    assert good[100:].max() == 0  # and never again, though the outage ended at 70 s


def test_no_trigger_no_failure() -> None:
    """A vulnerable system with no trigger runs healthily: goodput equals the load and no
    query waits anywhere near 100 ms on average."""
    s = _run(2, outage=0.0)
    assert not s["metastable"] and s["retries"] == 0
    assert abs(s["final_success_ratio"] - 1) < 1e-12 and s["final_mean_delay"] < 0.1


def test_stable_below_hidden_capacity() -> None:
    """Below 150 QPS (capacity / (1 + retries)) the same trigger heals by itself: hidden
    capacity is 150 QPS while advertised capacity is 300 QPS."""
    for load in (100.0, 140.0):
        s = _run(3, load=load, new_load=load)
        assert not s["metastable"] and s["final_success_ratio"] > 0.999
        assert s["hidden_capacity"] == 150 and s["advertised_capacity"] == 300


def test_recovery_needs_load_below_150() -> None:
    """Fig. 2: after the failure, lowering the load to 145 QPS heals the system; 155 QPS does
    not (both are far below the 300 QPS the database can serve)."""
    low = _run(4, new_load=145.0, change_at=150.0, horizon=400.0)
    high = _run(4, new_load=155.0, change_at=150.0, horizon=400.0)
    assert not low["metastable"] and low["final_success_ratio"] > 0.999
    assert high["metastable"] and high["final_goodput"] == 0


def test_recovery_needs_retries_below_20() -> None:
    """Section 2.1: at 280 QPS, limiting retries below 20 QPS (300 - 280) lets the backlog drain;
    a budget of 30 QPS keeps the system stuck, and with no retries there is no failure."""
    assert not _run(5, retry_budget=10.0, horizon=400.0)["metastable"]
    assert _run(5, retry_budget=30.0, horizon=400.0)["metastable"]
    assert not _run(5, max_retries=0.0)["metastable"]


def test_figure_2_goodput_branches() -> None:
    """Fig. 2: with no trigger goodput follows the load up to 300 QPS; after a trigger it is zero
    for every load between 150 and 300 QPS and equals the load below 150 QPS."""
    for load in (50.0, 120.0, 200.0, 280.0, 295.0):
        healthy = _run(6, load=load, new_load=load, outage=0.0)
        assert healthy["final_success_ratio"] > 0.99
        hit = _run(6, load=load, new_load=load)
        if load < 150:
            assert not hit["metastable"] and hit["final_success_ratio"] > 0.999
        else:
            assert hit["metastable"] and hit["final_goodput"] == 0


def test_trigger_intensity_section_4() -> None:
    """Section 4: the shortest outage that tips the system grows as the load nears the hidden
    capacity, so near 150 QPS the system survives triggers that sink it near 300 QPS."""

    def tipped(load: float, outage: float) -> float:
        return float(np.mean([_run(seed, load=load, new_load=load, outage=outage)["metastable"]
                              for seed in range(8)]))

    assert tipped(295.0, 1.2) == 1 and tipped(160.0, 1.2) == 0
    assert tipped(160.0, 2.5) == 1  # a longer outage still sinks it
    assert tipped(295.0, 0.5) == 0  # and a very short one sinks neither
