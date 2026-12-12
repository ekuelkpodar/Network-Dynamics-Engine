"""Unit tests for the local-field rules of engine E1: the field sweep
(random-field Ising avalanches, PM-181) and threshold units (Hopfield network,
PM-120), and the entry that blocks PM-213."""

from __future__ import annotations

import math

import numpy as np
import pytest

import unde
from unde import ensemble, simulate
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_field import FieldSweepEngine, ThresholdUnitEngine, stored_states
from unde.models import BLOCKED
from unde.run.live import LiveRun
from unde.substrates import complete, directed_random, lattice, ring
from unde.substrates.static import StaticGraph


def test_specs_and_engines_are_wired() -> None:
    rfim, hop = unde.models.get("PM-181"), unde.models.get("PM-120")
    sweep, units = engine_for("E1", rfim.rule), engine_for("E1", hop.rule)
    assert isinstance(sweep, FieldSweepEngine) and sweep is RULE_ENGINES[("E1", "field-sweep")]
    assert isinstance(units, ThresholdUnitEngine) and units is RULE_ENGINES[("E1", "threshold-unit")]
    assert sweep.state_names(rfim.rule) == ("down", "up") and sweep.time_label == "Avalanche"
    assert units.state_names(hop.rule) == ("not firing", "firing") and units.allow_directed
    assert sweep.init_modes_for(rfim.rule) == () == units.init_modes_for(hop.rule)
    for spec in (rfim, hop):
        assert spec.substrates == ("static",) and spec.verification
        assert all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert not spec.source.substitute and spec.source.read == "full"
        for p in spec.params:
            assert p.default is not None and p.default_origin in ("source", "chosen") and p.default_reason
    assert rfim.param("coupling").default == 1.0 and rfim.param("disorder").default == 2.3
    assert hop.param("threshold").default == 0.0 and hop.param("attempt_rate").default_origin == "chosen"
    assert "PM-213" in BLOCKED and "threshold" in BLOCKED["PM-213"]
    with pytest.raises(KeyError):
        unde.models.get("PM-213")


def test_field_sweep_refuses_bad_input() -> None:
    g = ring(10)
    with pytest.raises(ValueError, match=">= 0"):
        simulate("PM-181", g, coupling=-1.0)
    with pytest.raises(ValueError, match=">= 0"):
        simulate("PM-181", g, disorder=-0.1)
    with pytest.raises(ValueError, match="must be one of"):
        simulate("PM-181", g, sweep="down")
    negative = StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, -0.5])
    with pytest.raises(ValueError, match="must not be negative"):
        simulate("PM-181", negative)
    with pytest.raises(ValueError, match="undirected"):
        simulate("PM-181", directed_random(20, 3.0, seed=1))


def test_field_sweep_series_and_scalars_are_consistent() -> None:
    g = lattice([10, 10], periodic=True)
    r = simulate("PM-181", g, sweep="loop", seed=4)
    n = g.n_nodes
    assert r.stop_reason == "absorbed" and list(r.series) == ["down", "up", "external field",
                                                             "magnetization", "avalanche size"]
    assert np.all(r.series["down"] + r.series["up"] == n)
    np.testing.assert_allclose(r.series["magnetization"], (r.series["up"] - r.series["down"]) / n)
    sizes = r.events["size"]
    assert sizes.sum() == 2 * n == r.scalars["spins_flipped"]  # every node flips up and then down
    assert np.array_equal(r.series["avalanche size"][1:], sizes) and r.series["avalanche size"][0] == 0
    assert np.array_equal(np.diff(r.series["up"]), sizes * r.events["direction"])
    rising = r.events["direction"] == 1
    assert np.all(np.diff(r.events["field"][rising]) >= 0) and np.all(np.diff(r.events["field"][~rising]) <= 0)
    assert r.scalars["largest_avalanche"] == sizes.max() and r.scalars["avalanches"] == sizes.size
    assert r.scalars["field_at_largest_avalanche"] == r.events["field"][np.argmax(sizes)]
    assert r.scalars["mean_avalanche_size"] == pytest.approx(sizes.mean())
    assert r.scalars["longest_avalanche"] == r.events["duration"].max()
    assert r.scalars["magnetization"] == -1.0 and r.scalars["final_up"] == 0
    assert not r.node["final_state"].any() and r.node["random_field"].shape == (n,)
    # a path that never reaches the first flip: one step, nothing flips
    low = simulate("PM-181", g, sweep="path", turning_fields=[-50.0], seed=4)
    assert low.scalars["avalanches"] == 0 and low.series["external field"].tolist() == [-50.0, -50.0]
    assert math.isnan(low.scalars["mean_avalanche_size"]) and low.stop_reason == "absorbed"
    # arriving at a turning field is a step with avalanche size 0, at exactly that field
    path = simulate("PM-181", g, sweep="path", turning_fields=[0.5, -0.5], seed=4)
    turn = np.flatnonzero(path.series["avalanche size"][1:] == 0) + 1
    assert path.series["external field"][turn].tolist() == [0.5, -0.5]
    assert path.scalars["external_field"] == -0.5


def test_field_sweep_ensemble_equals_single_runs_and_respects_limits() -> None:
    g = lattice([9, 9, 9], periodic=True)
    for kwargs in ({"sweep": "up"}, {"sweep": "loop", "disorder": 3.5},
                   {"sweep": "path", "turning_fields": [1.5, 0.2, 1.0]}):
        e = ensemble("PM-181", g, n=5, seed=8, **kwargs)
        for k in range(5):
            r = simulate("PM-181", g, seed=8, realisation=k, **kwargs)
            for name, values in e.scalars.items():
                assert values[k] == r.scalars[name] or (math.isnan(values[k]) and math.isnan(r.scalars[name]))
    cut = ensemble("PM-181", g, n=3, seed=8, max_steps=7)
    assert set(cut.stop_reasons.tolist()) == {"step-limit"} and np.all(cut.scalars["avalanches"] == 7)
    one = simulate("PM-181", g, seed=8, max_steps=7)
    assert one.stop_reason == "step-limit" and one.scalars["largest_avalanche"] == cut.scalars["largest_avalanche"][0]
    # the same seed gives the same run; another seed draws other random fields
    a, b = simulate("PM-181", g, seed=8), simulate("PM-181", g, seed=8)
    assert np.array_equal(a.events["field"], b.events["field"])
    assert not np.array_equal(a.node["random_field"], simulate("PM-181", g, seed=9).node["random_field"])


def test_field_sweep_live_run_shows_the_same_states() -> None:
    g = lattice([8, 8], periodic=True)
    live = LiveRun("PM-181", g, {"sweep": "loop"}, seed=2, n_frames=20)
    shown = np.zeros(g.n_nodes, np.int8)
    frame = live.first()
    assert frame.kind == "states" and live.states == ("down", "up")
    frames = 0
    while (frame := live.step()) is not None:
        shown[frame.nodes] = frame.codes
        assert int(shown.sum()) == int(frame.counts[1])
        frames += 1
    assert live.stop_reason == "absorbed" and frames > 5 and not shown.any()


def test_threshold_units_refuse_bad_input() -> None:
    g = complete(12)
    with pytest.raises(ValueError, match="whole number"):
        simulate("PM-120", g, memories=2.5)
    with pytest.raises(ValueError, match="positive"):
        simulate("PM-120", g, attempt_rate=0.0)
    with pytest.raises(ValueError, match="at least one stored state"):
        simulate("PM-120", g, memories=0)
    with pytest.raises(ValueError, match="cannot exceed"):
        simulate("PM-120", g, start_errors=13)
    weighted = StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, -0.5])
    with pytest.raises(ValueError, match="must not have link weights"):
        simulate("PM-120", weighted, memories=2)


def test_stored_states_are_fixed_by_the_memory_seed() -> None:
    a = stored_states(40, 6, 3)
    assert np.array_equal(a, stored_states(40, 6, 3)) and not np.array_equal(a, stored_states(40, 6, 4))
    g = complete(40)
    runs = [simulate("PM-120", g, memories=6, memory_seed=3, start_errors=4, seed=1, realisation=k)
            for k in range(8)]
    for r in runs:
        ref = a[r.scalars["reference_memory"]]
        assert np.count_nonzero(r.node["initial_state"] != ref) == 4 == r.scalars["initial_distance"]
        assert r.series["errors"][0] == 4 and r.series["errors"][-1] == r.scalars["errors"]
        assert r.scalars["errors"] == np.count_nonzero(r.node["final_state"] != ref)
        distances = (a != r.node["final_state"]).sum(axis=1)
        assert r.scalars["nearest_distance"] == distances.min()
        assert r.scalars["nearest_distance_or_inverse"] == min(distances.min(), (40 - distances).min())
    assert len({r.scalars["reference_memory"] for r in runs}) > 1  # the start is drawn afresh in each run


def test_threshold_units_time_and_counters() -> None:
    g = complete(50)
    r = simulate("PM-120", g, memories=4, start_errors=10, seed=6)
    assert r.stop_reason == "absorbed" and r.scalars["stable"] == 1
    assert list(r.series) == ["not firing", "firing", "energy", "errors"]
    assert np.all(r.series["not firing"] + r.series["firing"] == 50)
    assert r.t[-1] == r.scalars["time_to_stable"] > 0 and np.all(np.diff(r.t) > 0)
    assert np.all(np.diff(r.t)[:-1] == 1.0) and np.diff(r.t)[-1] <= 1.0
    assert r.scalars["changes"] >= r.scalars["changed_from_start"] > 0
    assert r.scalars["attempts"] >= r.scalars["changes"]
    fast = simulate("PM-120", g, memories=4, start_errors=10, seed=6, attempt_rate=4.0)
    assert fast.scalars["time_to_stable"] == pytest.approx(r.scalars["time_to_stable"] / 4.0)
    assert np.array_equal(fast.node["final_state"], r.node["final_state"])
    # a run that cannot settle stops at the step limit: three units in a directed ring, each
    # switched on exactly when the one before it is off, have no stable state
    odd_ring = StaticGraph.from_edges(3, [0, 1, 2], [1, 2, 0], [-1.0, -1.0, -1.0], directed=True)
    loop = simulate("PM-120", odd_ring, memories=0, start="random", threshold=-0.5, seed=1, max_steps=50)
    assert loop.stop_reason == "step-limit" and loop.scalars["stable"] == 0
    assert math.isnan(loop.scalars["time_to_stable"]) and loop.scalars["changes"] > 10


def test_threshold_units_ensemble_equals_single_runs() -> None:
    g = complete(30)
    e = ensemble("PM-120", g, memories=6, start="random", n=6, seed=3)
    for k in range(6):
        r = simulate("PM-120", g, memories=6, start="random", seed=3, realisation=k)
        for name, values in e.scalars.items():
            assert values[k] == r.scalars[name]
    live = LiveRun("PM-120", g, {"memories": 6, "start": "random"}, seed=3, n_frames=10)
    shown = np.zeros(30, np.int8)
    first = live.first()
    shown[first.nodes] = first.codes
    while (frame := live.step()) is not None:
        shown[frame.nodes] = frame.codes
    assert live.stop_reason == "absorbed"
    assert np.array_equal(shown, simulate("PM-120", g, memories=6, start="random", seed=3).node["final_state"])
