"""Unit tests of engine E9 (queueing): bookkeeping, limits and bad input."""

from __future__ import annotations

import numpy as np
import pytest

import unde
from unde import simulate
from unde.engines import e9_queueing
from unde.substrates import ring

SUPERMARKET = {"servers": 12, "arrival_rate": 0.9, "choices": 2}


def test_supermarket_bookkeeping() -> None:
    r = simulate("PM-283", params=SUPERMARKET, max_time=300.0, seed=1)
    assert r.stop_reason == "time-limit" and r.t[-1] == 300.0 and r.t.size == 201
    s = r.series
    # shares are nested and the busy share bounds the load from below
    assert np.all(s["busy share"] >= s["share with 2 or more"])
    assert np.all(s["share with 2 or more"] >= s["share with 3 or more"])
    assert np.all(s["customers per server"] >= s["busy share"] - 1e-12)
    assert np.all(s["longest queue"] * 12 >= s["customers per server"] * 12 - 1e-9)
    assert s["customers per server"][0] == 0.0  # starts empty
    sc = r.scalars
    assert sc["longest_queue"] >= s["longest queue"].max()
    assert 1.0 >= sc["share_1_or_more"] >= sc["share_2_or_more"] >= sc["share_5_or_more"] >= 0.0
    # arrivals = departures + customers still present: about 0.9 * 12 * 300 arrivals
    present = round(s["customers per server"][-1] * 12)
    assert abs(sc["customers_served"] + present - 0.9 * 12 * 300) < 5 * np.sqrt(0.9 * 12 * 300)
    assert sc["mean_time"] >= 0.5 and sc["variance_time"] > 0


def test_supermarket_warmup_excludes_early_customers() -> None:
    a = simulate("PM-283", params=SUPERMARKET, max_time=200.0, seed=2)
    b = simulate("PM-283", params={**SUPERMARKET, "warmup": 150.0}, max_time=200.0, seed=2)
    # the same sample path (the warm-up only changes what is counted)
    assert np.array_equal(a.series["customers per server"], b.series["customers per server"])
    assert 0 < b.scalars["customers_served"] < 0.4 * a.scalars["customers_served"]
    none = simulate("PM-283", params={**SUPERMARKET, "warmup": 500.0}, max_time=200.0, seed=2)
    assert none.scalars["customers_served"] == 0 and np.isnan(none.scalars["mean_time"])


def test_recording_grid_does_not_change_the_sample_path() -> None:
    short = simulate("PM-283", params=SUPERMARKET, max_time=100.0, seed=3)
    long = simulate("PM-283", params=SUPERMARKET, max_time=200.0, seed=3)
    assert long.t[100] == pytest.approx(100.0)
    for name in short.series:
        assert short.series[name][-1] == long.series[name][100], name
    a = simulate("PM-214", list_length=6, p=0.8, max_time=1_000, seed=3)
    b = simulate("PM-214", list_length=6, p=0.8, max_time=4_000, seed=3)
    assert np.array_equal(a.events["waiting_time"], b.events["waiting_time"][:1_000])


def test_slot_pool_grows_without_changing_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    params = {"servers": 2, "arrival_rate": 0.95, "choices": 1}
    a = simulate("PM-283", params=params, max_time=2_000.0, seed=4)
    monkeypatch.setattr(e9_queueing, "MIN_SLOTS", 2)
    b = simulate("PM-283", params=params, max_time=2_000.0, seed=4)
    assert a.scalars["longest_queue"] > 8  # more customers at once than the small pool held
    assert a.scalars == b.scalars
    for name in a.series:
        assert np.array_equal(a.series[name], b.series[name])


def test_priority_list_bookkeeping() -> None:
    r = simulate("PM-214", list_length=3, p=1.0, max_time=500, seed=5)
    w, added = r.events["waiting_time"], r.events["added"]
    assert w.size == 500 == r.scalars["tasks_done"] and w.min() >= 1
    assert np.array_equal(added + w, np.arange(1, 501))  # one task is executed at every step
    assert r.scalars["mean_wait"] == pytest.approx(w.mean())
    assert r.scalars["share_done_at_once"] == pytest.approx(np.mean(w == 1))
    assert r.scalars["longest_wait"] == w.max()
    assert r.series["oldest task on list"][-1] == r.scalars["oldest_task_on_list"]
    # strict priority: the mean priority left on the list sinks
    assert r.series["mean priority on list"][-1] < 0.5
    one = simulate("PM-214", list_length=1, p=0.3, max_time=50, seed=5)
    assert np.all(one.events["waiting_time"] == 1)  # a list of one: every task is done next step
    odd = simulate("PM-214", list_length=3, p=0.5, max_time=10.7, seed=5)
    assert odd.t[-1] == 10.0 and odd.scalars["tasks_done"] == 10  # whole steps only


def test_bad_input_is_refused() -> None:
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-283", params=SUPERMARKET)
    with pytest.raises(ValueError, match="below 1"):
        simulate("PM-283", servers=5, arrival_rate=1.0, choices=2, max_time=10.0)
    with pytest.raises(ValueError, match="whole number"):
        simulate("PM-283", servers=5, arrival_rate=0.5, choices=1.5, max_time=10.0)
    with pytest.raises(ValueError, match="different servers"):
        simulate("PM-283", servers=2, arrival_rate=0.5, choices=3, sampling="without-replacement",
                 max_time=10.0)
    with pytest.raises(ValueError, match="whole number"):
        simulate("PM-214", list_length=2.5, p=0.5, max_time=10)
    with pytest.raises(ValueError):
        simulate("PM-214", list_length=3, p=1.5, max_time=10)
    with pytest.raises(ValueError, match="static substrates"):
        simulate("PM-283", ring(10), SUPERMARKET, max_time=10.0)


def test_explanations_and_hints() -> None:
    ex = unde.explain("PM-283", servers=100, arrival_rate=0.9, choices=2)
    assert "2.614" in " ".join(ex.thresholds) and "= 10" in " ".join(ex.thresholds)
    assert "1/(1 − λ)" in " ".join(unde.explain("PM-283", servers=9, arrival_rate=0.5, choices=1).thresholds)
    assert "mean 20" in " ".join(unde.explain("PM-214", list_length=20, p=0.0).thresholds)
    assert "1/τ" in " ".join(unde.explain("PM-214", list_length=20, p=0.999).thresholds)
    assert unde.explain("PM-214", list_length=20, p=0.5).thresholds == []
