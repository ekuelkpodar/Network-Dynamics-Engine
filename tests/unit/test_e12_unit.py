"""Unit tests for engine E12 (agent simulation): input checks and plumbing."""

from __future__ import annotations

from typing import get_args

import numpy as np
import pytest

import unde
from unde import ensemble, rerun, simulate
from unde.engines import ENGINES
from unde.engines.e12_agent import MODELS, opinion_groups, order_parameter
from unde.run.config import InitSpec
from unde.spec import AgentRule
from unde.substrates import erdos_renyi


def test_every_agent_rule_has_rule_functions() -> None:
    names = set(get_args(AgentRule.model_fields["model"].annotation))
    assert names == set(MODELS)
    for spec in unde.models.implemented():
        if spec.engine == "E12" and spec.rule.kind not in ("catalytic-network", "tangled-nature",
                                                           "relocation", "adaptive-walk",
                                                           "fashion-preference", "model-collapse",
                                                           "network-exploration",
                                                           "issue-polarization", "garbage-can",
                                                           "run-and-tumble", "recommender-loop",
                                                           "technology-evolution"):
            # the named kinds have engines of their own under the same code
            assert isinstance(spec.rule, AgentRule)
            # the catalogue offers exactly the substrates the rule functions accept
            assert set(spec.substrates) == set(MODELS[spec.rule.model].substrates)
            assert ENGINES["E12"].state_names(spec.rule) == ()


def test_bad_input_is_refused() -> None:
    with pytest.raises(ValueError, match="no default"):
        simulate("PM-064", L=5.0, initial=10)
    with pytest.raises(ValueError, match=r"<= 6\.28"):
        simulate("PM-064", eta=7.0, L=5.0, initial=10)
    with pytest.raises(ValueError, match="positive"):
        simulate("PM-064", eta=1.0, L=0.0, initial=10)
    with pytest.raises(ValueError, match="init mode 'random'"):
        simulate("PM-064", eta=1.0, L=5.0, initial=[0.1, 0.2])
    with pytest.raises(ValueError, match="positive"):
        simulate("PM-049", epsilon=0.0, initial=10)
    with pytest.raises(ValueError, match="list of opinions"):
        simulate("PM-049", epsilon=0.1, initial=InitSpec(mode="nodes", nodes=[1, 2]))
    with pytest.raises(ValueError, match="finite"):
        simulate("PM-049", epsilon=0.1, initial=InitSpec(mode="values", values=[0.1, float("nan")]))
    with pytest.raises(ValueError, match="not verified on static"):
        simulate("PM-049", erdos_renyi(50, 3.0, seed=1), epsilon=0.1, initial=10)


def test_runs_are_reproducible_and_seeds_differ() -> None:
    a = simulate("PM-064", eta=1.5, L=6.0, initial=150, seed=7, max_steps=100)
    b = simulate("PM-064", eta=1.5, L=6.0, initial=150, seed=7, max_steps=100)
    c = simulate("PM-064", eta=1.5, L=6.0, initial=150, seed=8, max_steps=100)
    assert np.array_equal(a.series["order parameter"], b.series["order parameter"])
    assert np.array_equal(a.node["heading"], b.node["heading"])
    assert not np.array_equal(a.series["order parameter"], c.series["order parameter"])
    assert a.stop_reason == "step-limit" and a.scalars["n_particles"] == 150 and a.scalars["steps"] == 100
    assert np.all((a.node["x"] >= 0) & (a.node["x"] < 6.0) & (a.node["y"] >= 0) & (a.node["y"] < 6.0))
    e = ensemble("PM-064", eta=1.5, L=6.0, initial=150, seed=7, n=5, max_steps=100)
    assert e.scalars["order_parameter"][0] == a.scalars["order_parameter"]


def test_explicit_start_profile_is_stored_and_rerun() -> None:
    r = simulate("PM-049", epsilon=0.2, initial=np.linspace(0, 1, 50))
    assert r.config.init.mode == "values" and r.scalars["n_agents"] == 50
    again = rerun(r.config)
    assert np.array_equal(again.node["final_opinion"], r.node["final_opinion"])
    assert np.array_equal(r.node["initial_opinion"], np.linspace(0, 1, 50))
    # the order of the agents in the start list does not matter
    perm = np.random.default_rng(0).permutation(50)
    shuffled = simulate("PM-049", epsilon=0.2, initial=np.linspace(0, 1, 50)[perm])
    assert np.allclose(shuffled.node["final_opinion"], r.node["final_opinion"][perm], atol=1e-12)


def test_summary_functions() -> None:
    assert order_parameter(np.array([0.3, 0.3, 0.3])) == pytest.approx(1.0)
    assert order_parameter(np.array([0.0, np.pi])) == pytest.approx(0.0, abs=1e-15)
    assert order_parameter(np.array([0.0, np.pi / 2])) == pytest.approx(np.sqrt(0.5))
    assert opinion_groups(np.array([0.0, 0.1, 0.5, 0.55, 0.9]), 0.2) == 3
    assert opinion_groups(np.array([0.4]), 0.2) == 1


def test_explain_covers_agent_models() -> None:
    v = unde.explain("PM-064", eta=2 * np.pi, L=5.0)
    assert len(v.steps) >= 4 and len(v.watch) >= 2 and "1/√N" in " ".join(v.thresholds)
    h = unde.explain("PM-049", epsilon=0.2)
    assert len(h.steps) >= 4 and len(h.watch) >= 2 and "0.2" in " ".join(h.thresholds)
