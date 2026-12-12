"""Unit tests for engines E8 and E13: the run plumbing, not the science
(see ``tests/verification/test_e8.py`` and ``test_e13.py`` for that)."""

from __future__ import annotations

import numpy as np
import pytest

import unde
from unde import ensemble, rerun, simulate
from unde.run import LiveEnsemble, LiveRun
from unde.run.results import EnsembleResult, RunResult
from unde.substrates import StaticGraph, lattice, path, ring


def _bars(rows: int, cols: int) -> dict[str, list[int]]:
    return {"positive": list(range(cols)), "negative": list(range((rows - 1) * cols, rows * cols))}


def _assignment() -> StaticGraph:
    """5 persons (nodes 0-4) and 5 objects (nodes 5-9), whole-number values."""
    rng = np.random.default_rng(0)
    return StaticGraph.from_edges(10, np.repeat(np.arange(5), 5), np.tile(np.arange(5), 5) + 5,
                                  rng.integers(1, 20, 25).astype(float))


#: (model, graph factory, parameters)
CASES = [
    ("PM-149", lambda: ring(12), {"injections": [3.0, -1.0, 0.0, -2.0] * 3}),
    ("PM-188", lambda: lattice([9, 10], periodic=False), {"p": 0.8, **_bars(10, 9)}),
    ("PM-296", _assignment, {"epsilon": 0.1}),
]
IDS = [c[0] for c in CASES]


@pytest.mark.parametrize(("model", "make", "params"), CASES, ids=IDS)
def test_ensemble_member_equals_single_run(model, make, params) -> None:  # type: ignore[no-untyped-def]
    g = make()
    e = ensemble(model, g, params, n=5, seed=11)
    for k in (0, 2, 4):
        r = simulate(model, g, params, seed=11, realisation=k)
        for name, values in e.scalars.items():
            a, b = values[k], r.scalars[name]
            assert (np.isnan(a) and np.isnan(b)) or a == b, (name, k)
        assert e.stop_reasons[k] == r.stop_reason


@pytest.mark.parametrize(("model", "make", "params"), CASES, ids=IDS)
def test_save_load_and_rerun(model, make, params, tmp_path) -> None:  # type: ignore[no-untyped-def]
    g = make()
    r = simulate(model, g, params, seed=3)
    back = RunResult.load(r.save(tmp_path / "run"))
    for name, v in r.scalars.items():
        if isinstance(v, float) and np.isnan(v):
            assert back.scalars[name] is None or np.isnan(back.scalars[name])
        else:
            assert back.scalars[name] == v
    for name in r.events:
        assert np.array_equal(back.events[name], r.events[name])
    again = rerun(back.config, g)
    assert isinstance(again, RunResult)
    assert np.array_equal(again.t, r.t)
    for name in r.series:
        assert np.array_equal(again.series[name], r.series[name], equal_nan=True)
    e = ensemble(model, g, params, n=3, seed=3)
    eb = EnsembleResult.load(e.save(tmp_path / "ens"))
    for name in e.scalars:
        assert np.array_equal(eb.scalars[name], e.scalars[name], equal_nan=True)


@pytest.mark.parametrize(("model", "make", "params"), CASES, ids=IDS)
def test_live_run_ends_like_simulate(model, make, params) -> None:  # type: ignore[no-untyped-def]
    g = make()
    live = LiveRun(model, g, params, seed=5)
    first = live.first()
    shown = np.zeros(g.n_nodes, np.int8)
    shown[first.nodes] = first.codes
    while not live.finished:
        f = live.step()
        assert f is not None and f.counts is not None and f.counts.sum() == g.n_nodes
        shown[f.nodes] = f.codes
    r = simulate(model, g, params, seed=5)
    assert live.stop_reason == r.stop_reason
    got = live.scalars()
    for name, v in r.scalars.items():
        if name != "states":
            assert got[name] == pytest.approx(v, nan_ok=True), name
    assert np.array_equal(shown, r.node["final_state"])
    le = LiveEnsemble(model, g, params, n=4, seed=5, batch=2)
    while not le.finished:
        le.step()
    e = ensemble(model, g, params, n=4, seed=5)
    for name in e.scalars:
        assert np.array_equal(le.result().scalars[name], e.scalars[name], equal_nan=True)


def test_fuse_realisations_differ_and_repeat() -> None:
    g = lattice([9, 10], periodic=False)
    params = {"p": 0.8, **_bars(10, 9)}
    a = simulate("PM-188", g, params, seed=1)
    b = simulate("PM-188", g, params, seed=1)
    c = simulate("PM-188", g, params, seed=2)
    assert np.array_equal(a.events["burnt_from"], b.events["burnt_from"])
    assert a.scalars["n_fuses"] != c.scalars["n_fuses"]
    # stopping early and the step limit
    r = simulate("PM-188", g, {"p": 1.0, **_bars(10, 9)}, max_steps=3)
    assert r.stop_reason == "step-limit" and r.scalars["n_burnt"] == 3
    assert np.isnan(r.scalars["voltage_last"])  # the network is not broken yet


def test_bad_input_is_refused() -> None:
    g = lattice([4, 4], periodic=False)
    with pytest.raises(ValueError, match="both bars"):
        simulate("PM-188", g, p=1.0, positive=[0, 1], negative=[1, 15])
    with pytest.raises(ValueError, match="node numbers"):
        simulate("PM-188", g, p=1.0, positive=[0.5], negative=[15])
    with pytest.raises(ValueError, match="node numbers"):
        simulate("PM-188", g, p=1.0, positive=[0], negative=[16])
    with pytest.raises(ValueError, match="twice"):
        simulate("PM-188", g, p=1.0, positive=[0, 0], negative=[15])
    with pytest.raises(ValueError, match="not connected"):
        simulate("PM-188", StaticGraph.from_edges(4, [0, 2], [1, 3]), p=1.0, positive=[0], negative=[3])
    with pytest.raises(ValueError, match="identical fuses"):
        simulate("PM-188", StaticGraph.from_edges(2, [0], [1], [2.0]), p=1.0, positive=[0], negative=[1])
    with pytest.raises(ValueError, match="no default"):
        simulate("PM-188", g, positive=[0], negative=[15])
    with pytest.raises(ValueError, match="undirected"):
        simulate("PM-149", StaticGraph.from_edges(2, [0], [1], directed=True), injections=[1.0, -1.0])
    with pytest.raises(ValueError, match="no default"):
        simulate("PM-296", path(2))
    with pytest.raises(ValueError, match="scalars only"):
        ensemble("PM-149", path(2), injections=[1.0, -1.0], n=2, keep_series=True)


def test_explain_covers_new_engines() -> None:
    for model, make, params in CASES:
        ex = unde.explain(model, make(), params)
        assert len(ex.steps) >= 3 and len(ex.watch) >= 3 and str(ex)
    g = _assignment()
    assert "best one" in " ".join(unde.explain("PM-296", g, epsilon=0.1).thresholds)
    assert "within N × ε = 2.5" in " ".join(unde.explain("PM-296", g, epsilon=0.5).thresholds)
    assert unde.models.get("PM-149").engine == "E13" and unde.models.get("PM-296").engine == "E8"
