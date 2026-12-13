"""Unit tests for the pair-at-a-time opinion models: Deffuant-Weisbuch and the
naming game (engine E12) and Sznajd (engine E1, pair influence)."""

from __future__ import annotations

import numpy as np
import pytest

import unde
from unde import ensemble, simulate
from unde.engines import ENGINES, RULE_ENGINES, engine_for
from unde.engines.e1_pair import PairInfluenceEngine
from unde.engines.e12_pairwise import opinion_clusters
from unde.run.config import InitSpec
from unde.run.live import LiveRun
from unde.spec import PairInfluenceRule
from unde.substrates import erdos_renyi, lattice, path, ring, star


def test_specs_and_engines_are_wired() -> None:
    dw, ng, sz = (unde.models.get(k) for k in ("PM-048", "PM-111", "PM-106"))
    assert dw.substrates == ("none", "static") and ng.substrates == ("none",) and sz.substrates == ("static",)
    assert engine_for("E12", dw.rule) is ENGINES["E12"] is engine_for("E12", ng.rule)
    engine = engine_for("E1", sz.rule)
    assert isinstance(engine, PairInfluenceEngine) and engine is RULE_ENGINES[("E1", "pair-influence")]
    assert engine.state_names(sz.rule) == ("A", "B") and engine.time_label == "Monte Carlo step"
    assert sz.rule_for("agreement-only") == PairInfluenceRule(states=("A", "B"), disagreement="nothing")
    with pytest.raises(ValueError, match="two different states"):
        PairInfluenceRule(states=("A", "A"), disagreement="oppose")
    for spec in (dw, ng, sz):
        assert spec.verification and all(hasattr(unde.analytic, name) for name in spec.analytic)
        assert not spec.source.substitute and spec.source.read == "full"
    assert dw.param("mu").default == 0.5 and dw.param("mu").default_origin == "source"
    assert dw.param("epsilon").default is None and dw.param("epsilon").source_symbol == "d"


def test_bad_input_is_refused() -> None:
    with pytest.raises(ValueError, match="no default"):
        simulate("PM-048", initial=10)
    with pytest.raises(ValueError, match=r"<= 0\.5"):
        simulate("PM-048", epsilon=0.2, mu=0.6, initial=10)
    with pytest.raises(ValueError, match="above 0"):
        simulate("PM-048", epsilon=0.2, mu=0.0, initial=10)
    with pytest.raises(ValueError, match="positive"):
        simulate("PM-048", epsilon=0.0, initial=10)
    with pytest.raises(ValueError, match="at least two agents"):
        simulate("PM-048", epsilon=0.2, initial=1)
    with pytest.raises(ValueError, match="list of opinions"):
        simulate("PM-048", epsilon=0.2, initial=InitSpec(mode="nodes", nodes=[1, 2]))
    with pytest.raises(ValueError, match="finite"):
        simulate("PM-048", epsilon=0.2, initial=InitSpec(mode="values", values=[0.1, float("inf")]))
    with pytest.raises(ValueError, match="undirected"):
        simulate("PM-048", erdos_renyi(20, 3.0, seed=1).__class__.from_edges(3, [0, 1], [1, 2], directed=True),
                 epsilon=0.2)
    with pytest.raises(ValueError, match="no links"):
        simulate("PM-048", path(1), epsilon=0.2)
    with pytest.raises(ValueError, match="not verified on static"):
        simulate("PM-111", path(5), initial=5)
    with pytest.raises(ValueError, match="at least two agents"):
        simulate("PM-111", initial=1)
    with pytest.raises(ValueError, match="init mode 'random'"):
        simulate("PM-111", initial=[0.1, 0.2])
    with pytest.raises(ValueError, match="unknown parameter"):
        simulate("PM-111", initial=5, p=0.1)
    for bad in (ring(10), star(6), lattice([4, 4], periodic=False), path(2), erdos_renyi(30, 2.0, seed=2)):
        with pytest.raises(ValueError, match="chain"):
            simulate("PM-106", bad, initial=1)
    with pytest.raises(ValueError, match="not verified on none"):
        simulate("PM-106", initial=3)
    with pytest.raises(ValueError, match="more initial nodes"):
        simulate("PM-106", path(5), initial=6)
    with pytest.raises(KeyError, match="no variant"):
        simulate("PM-106", path(5), initial=2, variant="noise")


def test_a_chain_is_recognised_however_its_nodes_are_numbered() -> None:
    order = np.random.default_rng(3).permutation(9)
    shuffled = path(3).__class__.from_edges(9, order[:-1], order[1:])
    r = simulate("PM-106", shuffled, initial=4, seed=1)
    assert r.stop_reason == "absorbed"
    one_d = simulate("PM-106", lattice([9], periodic=False), initial=4, seed=1)
    assert one_d.stop_reason == "absorbed"
    # a ring plus a separate chain has the right degrees only if the chain is all there is
    two = path(3).__class__.from_edges(7, [0, 1, 2, 4, 5], [1, 2, 0, 5, 6])
    with pytest.raises(ValueError, match="chain"):
        simulate("PM-106", two, initial=2)


def test_runs_are_reproducible_and_seeds_differ() -> None:
    for model, graph, kwargs, series in (
            ("PM-048", None, {"epsilon": 0.2, "initial": 80, "max_steps": 50}, "opinion variance"),
            ("PM-048", lattice([6, 6], periodic=False), {"epsilon": 0.3, "max_steps": 50}, "opinion variance"),
            ("PM-111", None, {"initial": 80}, "total words"),
            ("PM-106", path(40), {"initial": 20}, "B")):
        a = simulate(model, graph, seed=7, **kwargs)
        b = simulate(model, graph, seed=7, **kwargs)
        c = simulate(model, graph, seed=8, **kwargs)
        assert np.array_equal(a.series[series], b.series[series]) and a.scalars == b.scalars
        assert not np.array_equal(a.series[series], c.series[series])
        e = ensemble(model, graph, seed=7, n=3, **kwargs)
        key = next(k for k in ("opinion_variance", "convergence_time", "steps_to_end") if k in e.scalars)
        assert e.scalars[key][0] == a.scalars[key]


def test_results_have_the_documented_shape() -> None:
    r = simulate("PM-048", epsilon=0.5, initial=100, seed=1)
    assert r.stop_reason == "absorbed" and set(r.series) == {"opinion groups", "opinion variance", "mean opinion"}
    assert r.series["opinion groups"][-1] == 1 and r.scalars["settled"] == 1 and r.scalars["largest_group"] == 1.0
    assert r.t[-1] == r.scalars["meetings"] and r.scalars["meetings"] % 100 == 0
    assert r.node["initial_opinion"].shape == r.node["final_opinion"].shape == (100,)
    limited = simulate("PM-048", epsilon=0.05, initial=200, seed=1, max_steps=5)
    assert limited.stop_reason == "step-limit" and limited.scalars["settled"] == 0 and limited.t[-1] == 1000
    assert limited.scalars["n_groups"] == limited.series["opinion groups"][-1] >= 1

    r = simulate("PM-111", initial=50, seed=1)
    assert r.stop_reason == "absorbed" and set(r.series) == {"total words", "different words", "success rate"}
    s = r.scalars
    assert s["agreed"] == 1 and s["total_words"] == 50 and s["different_words"] == 1
    assert s["games"] == s["convergence_time"] == r.t[-1] and 0 < s["time_of_max"] <= s["games"]
    assert s["max_total_words"] == r.series["total words"].max() or s["max_total_words"] > r.series["total words"].max()
    assert np.all(r.node["inventory_size"] == 1) and np.unique(r.node["only_word"]).size == 1
    assert np.all((r.series["success rate"] >= 0) & (r.series["success rate"] <= 1))
    cut = simulate("PM-111", initial=500, seed=1, max_steps=3)
    assert cut.stop_reason == "step-limit" and cut.scalars["agreed"] == 0
    assert np.isnan(cut.scalars["convergence_time"]) and cut.scalars["games"] == 1500
    assert cut.node["inventory_size"].sum() == cut.scalars["total_words"]

    r = simulate("PM-106", path(30), initial=15, seed=1)
    assert r.stop_reason == "absorbed" and set(r.series) == {"A", "B", "mean opinion"}
    s = r.scalars
    assert s["all_A"] + s["all_B"] + s["alternating"] == 1 and s["steps_to_end"] == r.t[-1]
    assert np.all(r.series["A"] + r.series["B"] == 30)
    assert np.allclose(r.series["mean opinion"], (r.series["A"] - r.series["B"]) / 30)
    assert r.node["initial_state"].sum() == 15 and r.node["final_state"].sum() == s["final_B"]
    # a start that is already a final state ends at once
    for start, key in ((list(range(0, 30, 2)), "alternating"), (list(range(30)), "all_B")):
        done = simulate("PM-106", path(30), initial=start, seed=1)
        assert done.stop_reason == "absorbed" and done.scalars[key] == 1 and done.scalars["steps_to_end"] == 0
    frozen = simulate("PM-106", path(30), initial=list(range(0, 30, 2)), seed=1, variant="agreement-only")
    assert frozen.stop_reason == "absorbed" and frozen.scalars["alternating"] == 1


def test_opinion_clusters() -> None:
    x = np.array([0.5, 0.1, 0.12, 0.9, 0.52, 0.3])
    assert opinion_clusters(x, 0.1).tolist() == [2, 1, 2, 1]
    assert opinion_clusters(x, 0.2).tolist() == [3, 2, 1] and opinion_clusters(x, 1.0).tolist() == [6]
    assert opinion_clusters(np.array([0.0, 0.25, 0.5]), 0.25).tolist() == [1, 1, 1]  # a gap of exactly d separates


def test_naming_game_inventories_can_grow_past_the_first_allocation() -> None:
    r = simulate("PM-111", initial=400, seed=3, max_steps=10)
    assert r.node["inventory_size"].max() > 4 and r.node["inventory_size"].sum() == r.scalars["total_words"]


def test_live_runs_and_explanations() -> None:
    live = LiveRun("PM-106", path(30), initial=15, seed=5)
    first = live.first()
    assert first.kind == "states" and live.states == ("A", "B") and live.time_label == "Monte Carlo step"
    assert LiveRun("PM-048", None, {"epsilon": 0.3}, initial=50, seed=5).first().kind == "series"
    assert LiveRun("PM-111", None, initial=50, seed=5).series_labels == ("total words", "different words",
                                                                         "success rate")
    told = unde.explain("PM-048", epsilon=0.2)
    assert any("1/(2ε) = 2.5" in t for t in told.thresholds) and len(told.steps) == 6
    assert any("linked agents" in t for t in unde.explain("PM-048", path(5), epsilon=0.2).thresholds)
    assert any("N^1.5" in t for t in unde.explain("PM-111").thresholds)
    main, variant = unde.explain("PM-106", path(5)), unde.explain("PM-106", path(5), variant="agreement-only")
    assert any("stalemate" in t for t in main.thresholds)
    assert "nothing happens" in " ".join(variant.steps) and "nothing happens" not in " ".join(main.steps)
