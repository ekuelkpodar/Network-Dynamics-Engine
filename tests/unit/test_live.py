"""Live (stepped) execution ends in the same state as one-shot execution."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import unde

CASES: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
    ("SIR", {"beta": 0.5}, {"initial": 3}),
    ("SIS", {"beta": 0.4}, {"initial": 3, "max_time": 6.0}),
    ("SEIRS", {"beta": 0.6, "sigma": 1.0, "omega": 0.3}, {"initial": 3, "max_steps": 700}),
    ("Independent Cascade", {"p": 0.3}, {"initial": 2}),
    ("Linear Threshold", {}, {"initial": 5}),
    ("Watts Cascade", {"phi": 0.2}, {"initial": 2}),
    ("Random walk", {}, {"max_steps": 500}),
    ("Random Walk with Restart", {"restart": 0.2}, {"initial": [4]}),
    ("PM-047", {"alpha": 0.5, "beta": 0.5}, {"initial": {"mode": "random-values"}}),
    ("Graph Laplacian diffusion", {}, {"initial": [0], "max_time": 4.0}),
]


@pytest.mark.parametrize(("model", "params", "kw"), CASES)
def test_live_run_matches_simulate(model: str, params: dict[str, Any], kw: dict[str, Any]) -> None:
    g = unde.graphs.watts_strogatz(400, 6, 0.2, seed=1)
    ref = unde.simulate(model, g, params, seed=21, **kw)
    live = unde.LiveRun(model, g, params, seed=21, **kw)
    first = live.first()
    n = g.n_nodes
    frames = [first]
    while (f := live.step()) is not None:
        frames.append(f)
        assert len(frames) < 100_000
    assert live.finished and live.stop_reason == ref.stop_reason
    assert live.config == ref.config.model_copy(update={"n_grid": live.config.n_grid})

    # replaying the frames reproduces the final per-node state
    if live.kind == "states":
        state = np.zeros(n, np.int8)
        for f in frames:
            assert f.nodes is not None and f.codes is not None and f.counts is not None
            state[f.nodes] = f.codes
            assert np.array_equal(np.bincount(state, minlength=len(live.states)), f.counts)
        assert np.array_equal(state, live.node_values())
        assert np.all(np.diff([f.t for f in frames]) >= 0)
    elif live.kind == "walker":
        path = np.concatenate([f.nodes for f in frames if f.nodes is not None])
        assert np.array_equal(path, ref.series["position"])
    else:
        assert frames[-1].values is not None
        assert np.allclose(frames[-1].values, ref.node["final_value"], atol=1e-6)
        assert np.allclose(live.node_values(), ref.node["final_value"], atol=1e-10)

    s = live.scalars()
    for key, value in s.items():
        if key in ref.scalars and key != "duration":
            assert value == pytest.approx(ref.scalars[key], rel=1e-12, abs=1e-12), key
    if "duration" in s and model != "Graph Laplacian diffusion":
        assert s["duration"] == pytest.approx(ref.scalars["duration"])


def test_live_ensemble_matches_ensemble() -> None:
    g = unde.graphs.erdos_renyi(2000, 6, seed=2)
    ref = unde.ensemble("SIR", g, beta=0.4, n=50, initial=2, seed=9)
    live = unde.LiveEnsemble("SIR", g, {"beta": 0.4}, n=50, initial=2, seed=9, batch=7)
    seen = 0
    while (part := live.step()) is not None:
        seen += part["cascade_size"].size
        assert live.done == seen
    res = live.result()
    assert res.n == 50 and live.finished
    for k in ref.scalars:
        assert np.array_equal(res.scalars[k], ref.scalars[k]), k
    assert np.array_equal(res.stop_reasons, ref.stop_reasons)
    assert res.config == ref.config
