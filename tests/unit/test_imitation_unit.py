"""Unit tests for the E1 imitation engine (voter-type models): input checks,
bookkeeping and plumbing.  The comparisons with the sources are in
``tests/verification/test_e1_imitation.py``."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

import unde
from unde import LiveRun, ensemble, rerun, simulate
from unde.engines import RULE_ENGINES, engine_for
from unde.engines.e1_imitation import ImitationEngine, flip_probability
from unde.spec import ImitationRule
from unde.substrates import StaticGraph, complete, erdos_renyi, lattice, ring

MODELS = ("PM-105", "PM-109", "PM-174")
PARAMS = {"PM-105": {"q": 3, "epsilon": 0.2}, "PM-109": {"noise_rate": 0.05},
          "PM-174": {"zealot_rate": 1.5, "zealots": [0, 7]}}


def test_the_three_models_share_one_rule_kind_and_engine() -> None:
    for model in MODELS:
        spec = unde.models.get(model)
        assert spec.engine == "E1" and isinstance(spec.rule, ImitationRule)
        engine = engine_for(spec.engine, spec.rule)
        assert isinstance(engine, ImitationEngine) and engine is RULE_ENGINES["E1", "imitation"]
        assert engine.state_names(spec.rule) == spec.rule.states
    assert engine.requires_max_time(unde.models.get("PM-109").rule)
    assert not engine.requires_max_time(unde.models.get("PM-105").rule)
    assert not engine.requires_max_time(unde.models.get("PM-174").rule)


def test_rule_validation() -> None:
    with pytest.raises(ValidationError, match="two different states"):
        ImitationRule(states=("a", "a"), clock="continuous")
    with pytest.raises(ValidationError, match="go together"):
        ImitationRule(states=("a", "b"), clock="continuous", biased_nodes="z")
    with pytest.raises(ValidationError, match="needs panel"):
        ImitationRule(states=("a", "b"), clock="continuous", flip_on_split="e")
    with pytest.raises(ValidationError, match="continuous clock"):
        ImitationRule(states=("a", "b"), clock="random-sequential", noise="a")


def test_bad_input_is_refused() -> None:
    g = ring(12)
    with pytest.raises(ValueError, match="no default"):
        simulate("PM-105", g, q=2, initial=3)
    with pytest.raises(ValueError, match="greater than 0"):
        simulate("PM-105", g, q=0, epsilon=0.1, initial=3)
    with pytest.raises(ValueError, match="<= 1"):
        simulate("PM-105", g, q=2, epsilon=1.5, initial=3)
    with pytest.raises(ValueError, match="whole node numbers"):
        simulate("PM-174", g, zealot_rate=1.0, zealots=[0.5], initial=3)
    with pytest.raises(ValueError, match="not in the network"):
        simulate("PM-174", g, zealot_rate=1.0, zealots=[12], initial=3)
    with pytest.raises(ValueError, match="twice"):
        simulate("PM-174", g, zealot_rate=1.0, zealots=[1, 1], initial=3)
    with pytest.raises(ValueError, match="more initial nodes"):
        simulate("PM-105", g, q=2, epsilon=0.1, initial=13)
    weighted = StaticGraph.from_edges(3, [0, 1], [1, 2], [1.0, 2.0])
    with pytest.raises(ValueError, match="without link weights"):
        simulate("PM-105", weighted, q=2, epsilon=0.1, initial=1)
    directed = StaticGraph.from_edges(3, [0, 1], [1, 2], directed=True)
    with pytest.raises(ValueError, match="undirected"):
        simulate("PM-105", directed, q=2, epsilon=0.1, initial=1)
    with pytest.raises(ValueError, match="max_time"):
        LiveRun("PM-109", g, {"noise_rate": 0.1}, initial=3)


def test_flip_probability_limits() -> None:
    assert flip_probability(0.0, 3.0, 0.9) == 0.0 and flip_probability(1.0, 3.0, 0.0) == 1.0
    assert flip_probability(0.37, 1.0, 0.9) == 0.37
    assert flip_probability(0.5, 2.0, 0.0) == 0.25 and flip_probability(0.5, 2.0, 1.0) == 0.75
    for q in (0.3, 1.7, 6.0):
        for e in (0.0, 0.5, 1.0):
            p = [flip_probability(x, q, e) for x in np.linspace(0, 1, 41)]
            assert min(p) >= 0.0 and max(p) <= 1.0


@pytest.mark.parametrize("model", MODELS)
def test_counters_agree_with_the_node_states(model: str) -> None:
    """The series (counts of each opinion, active links) are kept incrementally;
    at the end they must equal what the final node states give."""
    g = erdos_renyi(150, 5, seed=2)
    r = simulate(model, g, PARAMS[model], initial=60, seed=3, max_time=7.5)
    final = r.node["final_state"]
    a, b = unde.models.get(model).rule.states
    assert r.node["initial_state"].sum() == 60
    assert r.series[b][0] == 60 and r.series[a][0] == 90
    assert np.all(r.series[a] + r.series[b] == 150)
    assert r.series[b][-1] == final.sum() == r.scalars[f"final_{b}"]
    adj = g.to_scipy().toarray()
    active = int((adj * (final[:, None] != final[None, :])).sum()) // 2
    assert r.series["active links"][-1] == active == r.scalars["active_links"]
    assert r.scalars["magnetization"] == pytest.approx((2 * final.sum() - 150) / 150)
    if r.stop_reason == "time-limit":
        assert r.t[-1] == 7.5 and r.scalars["duration"] == 7.5 and np.isnan(r.scalars["absorbed_time"])
        assert np.allclose(r.t[:-1], np.arange(r.t.size - 1))  # one record per unit of time


def test_time_limit_on_the_random_sequential_clock_counts_whole_updates() -> None:
    g = ring(10)
    spec = unde.models.get("PM-105")
    engine = engine_for(spec.engine, spec.rule)
    compiled = engine.compile(spec, g, spec.resolve_params({"q": 2, "epsilon": 1.0}))
    from unde.run.config import InitSpec, StopSpec
    state = engine.initialise(compiled, InitSpec(mode="nodes", nodes=[0, 2, 4, 6, 8]), 1)
    assert engine.advance(state, StopSpec(max_time=2.55)) == "time-limit"
    assert int(state.data["ic"][3]) == 25  # 25 updates fit into 2.55 units of time on 10 nodes
    assert engine.advance(state, StopSpec(max_time=4.0)) in ("time-limit", "absorbed")
    assert int(state.data["ic"][3]) <= 40


def test_runs_end_when_nothing_can_change() -> None:
    # two separate triangles that each agree: no active link, nothing can change
    g = StaticGraph.from_edges(6, [0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3])
    r = simulate("PM-105", g, q=2, epsilon=0.3, initial=[0, 1, 2], seed=1)
    assert r.stop_reason == "absorbed" and r.scalars["absorbed_time"] == 0.0
    assert r.scalars["all_+1"] == 0 and r.scalars["all_-1"] == 0 and r.scalars["changes"] == 0
    # the zealot model: everyone at -1 is not an end state, everyone at +1 is
    r = simulate("PM-174", complete(8), zealot_rate=2.0, initial=[1], seed=1)
    assert r.stop_reason == "absorbed" and r.scalars["all_+1"] == 1 and r.scalars["absorbed_time"] > 0
    r = simulate("PM-174", complete(8), zealot_rate=0.0, initial=[1], seed=1)
    assert r.stop_reason == "absorbed" and r.scalars["all_+1"] + r.scalars["all_-1"] == 1
    # a zealot with no neighbours still converts itself, and then nothing else can happen
    lonely = StaticGraph.from_edges(3, [1], [2])
    r = simulate("PM-174", lonely, zealot_rate=3.0, initial=[1, 2], seed=4)
    assert r.stop_reason == "absorbed" and r.node["final_state"].tolist() == [1, 1, 1]
    # the noisy voter with no noise is the voter model and ends in consensus
    r = simulate("PM-109", ring(9), noise_rate=0.0, initial=4, seed=2, max_time=10_000)
    assert r.stop_reason == "absorbed" and r.scalars["active_links"] == 0
    # with noise there is no end state: without a time limit the run stops at the step limit
    r = simulate("PM-109", ring(9), noise_rate=0.1, initial=4, seed=2, max_steps=50)
    assert r.stop_reason == "step-limit" and r.t[-1] == 50.0


@pytest.mark.parametrize("model", MODELS)
def test_ensemble_member_equals_single_run_and_rerun(model: str) -> None:
    g = lattice([8, 8])
    ens = ensemble(model, g, PARAMS[model], n=6, initial=30, seed=9, max_time=6.0)
    for k in (0, 5):
        one = simulate(model, g, PARAMS[model], initial=30, seed=9, realisation=k, max_time=6.0)
        for key in ens.scalars:
            assert ens.scalars[key][k] == pytest.approx(one.scalars[key], nan_ok=True)
        again = rerun(one.config)
        assert np.array_equal(again.node["final_state"], one.node["final_state"])


@pytest.mark.parametrize("model", MODELS)
def test_live_run_ends_where_simulate_does(model: str) -> None:
    g = lattice([8, 8])
    ref = simulate(model, g, PARAMS[model], initial=30, seed=4, max_time=9.5)
    live = LiveRun(model, g, PARAMS[model], initial=30, seed=4, max_time=9.5)
    shown = np.zeros(g.n_nodes, np.int8)
    frame = live.first()
    while frame is not None:
        assert frame.nodes is not None and frame.codes is not None
        shown[frame.nodes] = frame.codes
        frame = live.step()
    assert live.stop_reason == ref.stop_reason
    assert np.array_equal(shown, ref.node["final_state"])
    for key, value in live.scalars().items():
        assert value == pytest.approx(ref.scalars[key], nan_ok=True)


def test_explanations_name_the_parameters() -> None:
    for model, words in (("PM-105", ("asks q", "probability ε")), ("PM-109", ("rate ε", "rate h")),
                         ("PM-174", ("rate γ", "zealots"))):
        text = " ".join(unde.explain(model).steps)
        for w in words:
            assert w in text, (model, w)
    hints = unde.explain("PM-105", complete(50), q=4, epsilon=0.22).thresholds
    assert any("0.214" in h and "0.25" in h and "between them" in h for h in hints)
    hints = unde.explain("PM-109", complete(500), noise_rate=1 / 2000).thresholds
    assert any("0.25" in h and "below 1" in h for h in hints)
