"""Unit tests for engine E11 (fixed-point clearing): plumbing, not model results."""

from __future__ import annotations

import numpy as np
import pytest

import unde
from unde import ensemble, explain, rerun, simulate
from unde.api import checks
from unde.engines import ENGINES
from unde.run import LiveRun
from unde.run.results import RunResult
from unde.substrates import erdos_renyi, ring
from unde.substrates.static import StaticGraph

#: (model, parameters, extra keyword arguments), all on the same undirected random graph,
#: where every link is a pair of debts of 1
CASES = [
    ("PM-088", {"external_assets": 0.0}, {}),
    ("PM-134", {"external_assets": 0.3, "alpha": 0.5, "beta": 0.8}, {}),
    ("PM-089", {"equity": 3.0}, {"initial": 2}),
]
IDS = [c[0] for c in CASES]


def _directed() -> StaticGraph:
    rng = np.random.default_rng(0)
    n, m = 60, 240
    return StaticGraph.from_edges(n, rng.integers(0, n, m), rng.integers(0, n, m),
                                  rng.uniform(0.5, 3.0, m), directed=True)


@pytest.mark.parametrize(("model", "params", "kw"), CASES, ids=IDS)
def test_ensemble_member_equals_single_run(model, params, kw) -> None:  # type: ignore[no-untyped-def]
    g = erdos_renyi(200, 3.0, seed=1)
    e = ensemble(model, g, params, n=5, seed=11, **kw)
    for k in (0, 4):
        r = simulate(model, g, params, seed=11, realisation=k, **kw)
        for name, values in e.scalars.items():
            assert values[k] == r.scalars[name], (name, k)
        assert e.stop_reasons[k] == r.stop_reason == "absorbed"
    if model == "PM-089":  # the starting nodes differ between realisations
        assert np.unique(e.scalars["debtrank"]).size > 1
    else:  # no randomness at all
        assert np.unique(e.scalars["total_payments"]).size == 1


@pytest.mark.parametrize(("model", "params", "kw"), CASES, ids=IDS)
def test_save_load_and_rerun(model, params, kw, tmp_path) -> None:  # type: ignore[no-untyped-def]
    g = erdos_renyi(200, 3.0, seed=1)
    r = simulate(model, g, params, seed=3, **kw)
    back = RunResult.load(r.save(tmp_path / "run"))
    assert {k: v for k, v in back.scalars.items()} == {k: v for k, v in r.scalars.items()}
    again = rerun(back.config)
    assert isinstance(again, RunResult)
    assert np.array_equal(again.t, r.t)
    for name in r.series:
        assert np.array_equal(again.series[name], r.series[name])
    for name in r.node:
        assert np.array_equal(again.node[name], r.node[name], equal_nan=True)


@pytest.mark.parametrize(("model", "params", "kw"), CASES, ids=IDS)
def test_live_run_ends_like_simulate(model, params, kw) -> None:  # type: ignore[no-untyped-def]
    g = erdos_renyi(200, 3.0, seed=1)
    live = LiveRun(model, g, params, seed=5, **kw)
    first = live.first()
    shown = np.zeros(g.n_nodes, np.int8)
    shown[first.nodes] = first.codes
    t, rows = [first.t], [live.series_row(first)]
    while not live.finished:
        f = live.step()
        assert f is not None
        t.append(f.t)
        rows.append(live.series_row(f))
        shown[f.nodes] = f.codes
        assert f.counts is not None and f.counts.sum() == g.n_nodes
    r = simulate(model, g, params, seed=5, **kw)
    assert live.stop_reason == r.stop_reason
    assert np.array_equal(shown, r.node["final_state"])
    got = live.scalars()
    for name, v in r.scalars.items():
        if name != "states":
            assert got[name] == v, name
    res = live.result(t, rows)
    for name in r.series:
        assert np.array_equal(res.series[name], r.series[name])


def test_directed_weighted_graphs_and_node_vectors() -> None:
    g = _directed()
    n = g.n_nodes
    e = np.linspace(0.0, 2.0, n)
    r = simulate("PM-088", g, external_assets=e)
    assert r.scalars["states"] == ["solvent", "in default"]
    assert set(r.series) == {"solvent", "in default", "total payments", "shortfall"}
    assert r.series["solvent"][-1] + r.series["in default"][-1] == n
    assert r.scalars["total_obligations"] == pytest.approx(g.to_scipy().sum())
    assert r.scalars["shortfall"] == pytest.approx(r.series["shortfall"][-1])
    assert r.scalars["default_fraction"] == r.scalars["n_default"] / n
    # a scalar is the same as a constant vector
    a = simulate("PM-134", g, external_assets=0.4, alpha=0.6, beta=0.9)
    b = simulate("PM-134", g, external_assets=np.full(n, 0.4), alpha=0.6, beta=0.9)
    assert np.array_equal(a.node["payment"], b.node["payment"])
    d = simulate("PM-089", g, equity=np.linspace(1.0, 5.0, n), initial=[0, 7])
    assert d.scalars["states"] == ["undistressed", "distressed", "inactive"]
    assert 0.0 <= d.scalars["debtrank"] <= 1.0
    assert d.node["economic_value"].sum() == pytest.approx(1.0)
    # the other stepped engines still refuse directed graphs
    with pytest.raises(ValueError, match="undirected"):
        simulate("PM-073", g, occupation=0.5)
    assert not ENGINES["E10"].allow_directed and ENGINES["E11"].allow_directed  # type: ignore[attr-defined]


def test_bad_input_is_refused() -> None:
    g = ring(6)
    with pytest.raises(ValueError, match="no default"):
        simulate("PM-088", g)
    with pytest.raises(ValueError, match="one number per node"):
        simulate("PM-088", g, external_assets=[1.0, 2.0])
    with pytest.raises(ValueError, match=">= 0"):
        simulate("PM-088", g, external_assets=-1.0)
    with pytest.raises(ValueError, match="above 0"):
        simulate("PM-134", g, external_assets=1.0, alpha=0.0, beta=0.5)
    with pytest.raises(ValueError, match="<= 1"):
        simulate("PM-134", g, external_assets=1.0, alpha=0.5, beta=1.5)
    with pytest.raises(ValueError, match="positive"):
        simulate("PM-089", g, equity=0.0)
    with pytest.raises(ValueError, match="one number per node"):
        simulate("PM-089", g, equity=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="must be one of"):
        simulate("PM-089", g, equity=1.0, economic_value="size")
    with pytest.raises(ValueError, match="no obligations"):
        simulate("PM-089", StaticGraph.from_edges(3, [], []), equity=1.0)
    negative = StaticGraph.from_edges(2, [0], [1], [-1.0], directed=True)
    with pytest.raises(ValueError, match="negative"):
        simulate("PM-088", negative, external_assets=1.0)
    with pytest.raises(ValueError, match="not verified on none"):
        simulate("PM-088", external_assets=1.0)


def test_step_limit_and_continuation() -> None:
    """A run stopped by the round limit reports it; nothing is lost by stopping early."""
    chain = StaticGraph.from_edges(5, [0, 1, 2, 3], [1, 2, 3, 4], [5.0, 5.0, 5.0, 5.0], directed=True)
    full = simulate("PM-088", chain, external_assets=[1.0, 1.0, 1.0, 1.0, 0.0])
    assert full.scalars["n_rounds"] == 4 and full.stop_reason == "absorbed"
    assert np.array_equal(full.node["default_round"], [1, 2, 3, 4, np.nan], equal_nan=True)
    cut = simulate("PM-088", chain, external_assets=[1.0, 1.0, 1.0, 1.0, 0.0], max_steps=2)
    assert cut.stop_reason == "step-limit" and cut.scalars["n_default"] == 2
    assert np.array_equal(cut.series["in default"], full.series["in default"][:3])


def test_iterative_and_direct_solves_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    """Systems with many defaulting nodes are solved iteratively; forcing the
    exact factorisation on the same system gives the same default sets and the
    same payments to 1e-10 (the iterative residual is 1e-13)."""
    from unde.engines import e11_clearing

    rng = np.random.default_rng(4)
    n, m = 3000, 24000
    g = StaticGraph.from_edges(n, rng.integers(0, n, m), rng.integers(0, n, m),
                               rng.uniform(0.5, 5.0, m), directed=True)
    need = unde.analytic.minimum_outside_assets(g)
    e = need * rng.uniform(0.6, 1.5, n)
    for model, params in (("PM-088", {}), ("PM-134", {"alpha": 0.7, "beta": 1.0})):
        fast = simulate(model, g, external_assets=e, **params)
        assert fast.scalars["n_default"] > e11_clearing.DIRECT_LIMIT  # the iterative path was taken
        monkeypatch.setattr(e11_clearing, "DIRECT_LIMIT", 10**9)
        exact = simulate(model, g, external_assets=e, **params)
        monkeypatch.undo()
        assert np.array_equal(fast.node["final_state"], exact.node["final_state"])
        assert np.array_equal(fast.node["default_round"], exact.node["default_round"], equal_nan=True)
        assert fast.node["payment"] == pytest.approx(exact.node["payment"], rel=1e-10)


def test_service_checks_and_explanations() -> None:
    g = _directed()
    ok = checks.check("PM-088", g, {"external_assets": 1.0}, None, None, None)
    assert ok["ok"], ok
    assert any("could not pay" in h["text"] for h in ok["hints"])
    bad = checks.check("PM-134", g, {"external_assets": 1.0, "alpha": 0.0, "beta": 1.0}, None, None, None)
    assert not bad["ok"] and "above 0" in bad["errors"][0].lower()
    refused = checks.check("PM-073", g, {"occupation": 0.5}, None, None, None)
    assert not refused["ok"] and "undirected" in refused["errors"][0]
    for model in ("PM-088", "PM-134", "PM-089"):
        text = str(explain(model))
        assert "owes" in text and "How it works" in text
        spec = unde.models.get(model)
        assert spec.engine == "E11" and spec.verification
        assert unde.load_registry().get(model).engine == "E11"
    assert ENGINES["E11"].init_modes_for(unde.models.get("PM-088").rule) == ()  # type: ignore[attr-defined]
    assert ENGINES["E11"].init_modes_for(unde.models.get("PM-089").rule) == ("random", "nodes")  # type: ignore[attr-defined]
