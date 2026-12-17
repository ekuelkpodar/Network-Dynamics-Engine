"""Unit tests of the transport engine of E9: bookkeeping, routes, limits and bad input."""

from __future__ import annotations

import numpy as np
import pytest

import unde
from unde import simulate
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e9_transport import TransportEngine, hop_weights, links_of, loss_network_layout
from unde.models import get
from unde.substrates import StaticGraph, complete, path, ring, star

LOSS = {"circuits": [3], "arrival_rate": [1.0]}


def test_engine_is_found_from_the_rule() -> None:
    for model in ("PM-040", "PM-039", "PM-282"):
        spec = get(model)
        engine = engine_for(spec.engine, spec.rule)
        assert isinstance(engine, TransportEngine) and engine is RULE_ENGINES["E9", "transport"]
        assert engine.requires_max_time(spec.rule) and engine.init_modes_for(spec.rule) == ()
    assert not isinstance(engine_for("E9", get("PM-283").rule), TransportEngine)


def test_exclusion_bookkeeping() -> None:
    r = simulate("PM-040", params={"sites": 20, "alpha": 0.3, "beta": 0.6}, max_time=500.0, seed=1)
    assert r.stop_reason == "time-limit" and r.t[-1] == 500.0 and r.t.size == 201
    sc = r.scalars
    assert r.series["density"][0] == 0.0  # starts empty
    # particles on the line = entered - left, and the series agrees with the count
    assert sc["n_particles"] == sc["entered"] - sc["left"]
    assert r.series["density"][-1] == pytest.approx(sc["n_particles"] / 20)
    profile = r.events["mean_occupation"]
    assert profile.shape == (20,) and np.all((profile >= 0) & (profile <= 1))
    assert sc["mean_density"] == pytest.approx(profile.mean())
    assert r.events["site"].tolist() == list(range(1, 21))
    assert sc["current"] == pytest.approx(sc["moves"] / (21 * 500.0))
    ring_run = simulate("PM-040", params={"sites": 9, "boundary": "ring", "particles": 9}, max_time=50.0)
    assert ring_run.scalars["moves"] == 0 and np.all(ring_run.series["density"] == 1.0)  # full: nothing moves
    one = simulate("PM-040", params={"sites": 1, "alpha": 1.0, "beta": 1.0}, max_time=2_000.0, seed=2)
    assert abs(one.scalars["mean_density"] - 0.5) < 0.05  # one site: full half of the time


def test_warmup_changes_only_what_is_counted() -> None:
    cases = [("PM-040", None, {"sites": 15, "alpha": 0.5, "beta": 0.5}),
             ("PM-039", ring(12), {"density": 2.0, "b": 3.0}), ("PM-282", path(4), LOSS)]
    for model, graph, params in cases:
        a = simulate(model, graph, params, max_time=200.0, seed=3)
        b = simulate(model, graph, {**params, "warmup": 150.0}, max_time=200.0, seed=3)
        for name in a.series:
            assert np.array_equal(a.series[name], b.series[name]), (model, name)
        late = simulate(model, graph, {**params, "warmup": 500.0}, max_time=200.0, seed=3)
        key = {"PM-040": "mean_density", "PM-039": "mean_hop_rate", "PM-282": "mean_calls_in_progress"}[model]
        assert np.isnan(late.scalars[key]) and np.isfinite(b.scalars[key])
    counted = simulate("PM-282", path(4), {**LOSS, "warmup": 150.0}, max_time=200.0, seed=3)
    whole = simulate("PM-282", path(4), LOSS, max_time=200.0, seed=3)
    assert 0 < counted.scalars["calls_offered"] < 0.4 * whole.scalars["calls_offered"]


def test_recording_grid_does_not_change_the_sample_path() -> None:
    cases = [("PM-040", None, {"sites": 15, "alpha": 0.5, "beta": 0.5}),
             ("PM-040", None, {"sites": 15, "boundary": "ring", "particles": 6}),
             ("PM-039", ring(12), {"density": 2.0, "b": 3.0}), ("PM-282", path(4), LOSS)]
    for model, graph, params in cases:
        short = simulate(model, graph, params, max_time=100.0, seed=4)
        long = simulate(model, graph, params, max_time=200.0, seed=4)
        assert long.t[100] == pytest.approx(100.0)
        for name in short.series:
            if name != "current":  # a rate over the last recording interval, which differs
                assert short.series[name][-1] == long.series[name][100], (model, name)
        again = simulate(model, graph, params, max_time=100.0, seed=4)
        assert all(np.array_equal(short.series[k], again.series[k]) for k in short.series)
        other = simulate(model, graph, params, max_time=100.0, seed=5)
        assert any(not np.array_equal(short.series[k], other.series[k]) for k in short.series)


def test_zero_range_bookkeeping() -> None:
    g = ring(40)
    r = simulate("PM-039", g, {"density": 1.5, "b": 2.0}, max_time=300.0, seed=6)
    assert r.scalars["n_particles"] == 60 and r.node["final_occupation"].sum() == 60
    assert r.node["mean_occupation"].sum() == pytest.approx(60.0)
    shares = r.events["share_of_nodes"]
    assert shares.sum() == pytest.approx(1.0)
    assert shares @ r.events["occupation"] == pytest.approx(1.5)  # mean occupation is the density
    assert r.scalars["share_of_empty_nodes"] == pytest.approx(shares[0])
    assert r.series["share of empty nodes"][-1] == np.mean(r.node["final_occupation"] == 0)
    assert r.scalars["largest_occupation"] == r.node["final_occupation"].max()
    # b = 0: every occupied node sends at rate 1, so the mean hop rate is the occupied share
    flat = simulate("PM-039", g, {"density": 1.5, "b": 0.0}, max_time=300.0, seed=6)
    assert flat.scalars["mean_hop_rate"] == pytest.approx(1 - flat.scalars["share_of_empty_nodes"])


def test_hop_weights() -> None:
    assert np.allclose(hop_weights(star(5)), np.array([4, 1, 1, 1, 1]) / 1.6)
    directed = StaticGraph.from_edges(3, [0, 1, 2, 0], [1, 2, 0, 2], directed=True)
    s = hop_weights(directed)
    # a walker leaves node 0 for 1 or 2 with equal chance: s = W s, mean 1
    w = np.array([[0, 0, 1.0], [0.5, 0, 0], [0.5, 1.0, 0]])
    assert np.allclose(w @ s, s) and s.mean() == pytest.approx(1.0)


def test_loss_network_routes() -> None:
    spec = get("PM-282")
    a, b, link_of = links_of(complete(4))
    assert list(zip(a.tolist(), b.tolist(), strict=True)) == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    assert link_of.tolist() == [0, 1, 2, 0, 3, 4, 1, 3, 5, 2, 4, 5]
    # a ring of 5: one route per pair, along the shorter way round
    net = loss_network_layout(spec, ring(5), spec.resolve_params(LOSS))
    assert net["nu"].size == 10 and np.diff(net["rptr"]).tolist() == [1, 2, 2, 1, 1, 2, 2, 1, 2, 1]
    assert net["ends"].tolist()[:4] == [[0, 1], [0, 2], [0, 3], [0, 4]]
    ends = list(zip(net["node_a"].tolist(), net["node_b"].tolist(), strict=True))
    first = [ends[j] for j in net["rlinks"][net["rptr"][1]:net["rptr"][2]]]
    assert first == [(0, 1), (1, 2)]  # the route 0 -> 2, links in order
    # two components: no route between them
    two = StaticGraph.from_edges(4, [0, 2], [1, 3])
    assert loss_network_layout(spec, two, spec.resolve_params(LOSS))["nu"].size == 2
    listed = spec.resolve_params({**LOSS, "routes": "listed", "route_nodes": [0, 1, 2, -1, -1, 4, 3]})
    net = loss_network_layout(spec, ring(5), listed)
    assert net["ends"].tolist() == [[0, 2], [4, 3]] and np.diff(net["rptr"]).tolist() == [2, 1]
    per_link = loss_network_layout(spec, path(3), spec.resolve_params({"circuits": [2, 5], "arrival_rate": [1, 2, 3]}))
    assert per_link["cap"].tolist() == [2, 5] and per_link["nu"].tolist() == [1.0, 2.0, 3.0]


def test_loss_network_bookkeeping() -> None:
    r = simulate("PM-282", path(4), LOSS, max_time=400.0, seed=7)
    sc, ev = r.scalars, r.events
    assert sc["n_links"] == 3 and sc["n_routes"] == 6
    assert ev["route_offered"].sum() == sc["calls_offered"] and ev["route_lost"].sum() == sc["calls_lost"]
    assert np.all(ev["route_lost"] <= ev["route_offered"]) and np.all(ev["link_mean_busy"] <= 3)
    assert r.series["calls in progress"][0] == 0.0 and r.series["share of circuits busy"].max() <= 1.0
    assert sc["mean_share_of_circuits_busy"] == pytest.approx(ev["link_mean_busy"].sum() / 9)
    # no circuits: every call is lost; ample circuits: none
    none = simulate("PM-282", path(3), {"circuits": [0], "arrival_rate": [1.0]}, max_time=50.0)
    assert none.scalars["loss_probability"] == 1.0 and none.scalars["mean_calls_in_progress"] == 0.0
    ample = simulate("PM-282", path(3), {"circuits": [200], "arrival_rate": [1.0]}, max_time=200.0)
    assert ample.scalars["calls_lost"] == 0
    # with ample circuits the calls in progress are Poisson with mean (sum of rates) = 3
    assert abs(ample.scalars["mean_calls_in_progress"] - 3.0) < 1.0


@pytest.mark.parametrize(("model", "graph", "params", "message"), [
    ("PM-040", None, {"sites": 5.5}, "whole number"),
    ("PM-040", None, {"boundary": "ring", "particles": 0}, "between 1 and"),
    ("PM-040", None, {"boundary": "ring", "sites": 1, "particles": 1}, "at least 2"),
    ("PM-040", None, {"alpha": 0.0}, "above 0"),
    ("PM-039", StaticGraph.from_edges(3, [0], [1]), {}, "at least one link"),
    ("PM-039", StaticGraph.from_edges(3, [0, 1], [1, 2], directed=True), {}, "outgoing link"),
    ("PM-039", ring(10), {"density": 0.01}, "no particle"),
    ("PM-282", StaticGraph.from_edges(3, [0, 1], [1, 2], directed=True), LOSS, "undirected"),
    ("PM-282", path(3), {"circuits": [2.5], "arrival_rate": [1.0]}, "whole numbers"),
    ("PM-282", path(3), {"circuits": [2, 2, 2], "arrival_rate": [1.0]}, "one per link"),
    ("PM-282", path(3), {"circuits": [2], "arrival_rate": [1.0, 2.0]}, "one per"),
    ("PM-282", path(3), {"circuits": [2], "arrival_rate": [0.0]}, "above 0"),
    ("PM-282", path(3), {**LOSS, "routes": "listed"}, "lists no route"),
    ("PM-282", path(3), {**LOSS, "routes": "listed", "route_nodes": [0, 2]}, "not linked"),
    ("PM-282", path(3), {**LOSS, "routes": "listed", "route_nodes": [0, 1, 0]}, "only once"),
    ("PM-282", path(3), {**LOSS, "routes": "listed", "route_nodes": [0, 7]}, "not in the network"),
    ("PM-282", path(3), {**LOSS, "routes": "listed", "route_nodes": [1]}, "at least two nodes"),
])
def test_bad_input_is_refused(model: str, graph: object, params: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        simulate(model, graph, params, max_time=10.0)


def test_substrates_and_time_limit() -> None:
    with pytest.raises(ValueError, match="not verified on static"):
        simulate("PM-040", ring(5), max_time=10.0)
    with pytest.raises(ValueError, match="not verified on none"):
        simulate("PM-039", max_time=10.0)
    with pytest.raises(ValueError, match="max_time"):
        simulate("PM-040")
    e = unde.ensemble("PM-282", path(3), LOSS, n=3, max_time=30.0, seed=8)
    assert set(e.stop_reasons) == {"time-limit"} and e.scalars["loss_probability"].shape == (3,)
