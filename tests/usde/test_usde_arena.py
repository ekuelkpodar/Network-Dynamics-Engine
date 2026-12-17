"""D27 model arena: one blocked split, one metric, failures listed, no composite score."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from usde.arena import RANKING_RULE, TIE, ModelArenaEngine, _split_time
from usde.discovery.base import Cancelled, RunContext
from usde.experiments import ExperimentStore
from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

CAL = {"observed": {"cases": "incidence", "I": "prevalence"}, "population": 400, "noise": "poisson",
       "network": "mean-field", "n_realisations": 5, "profiles": False}


def _cfg(options: dict[str, Any], target: str | None = "I") -> DiscoveryConfiguration:
    return DiscoveryConfiguration(engine_id="D27", dataset=DatasetRef(dataset_id="arena-sir"),
                                  objective=DiscoveryObjective(task="model-selection", time_column="t", target=target),
                                  seed=0, time_limit_s=600, options=options)


@pytest.fixture(scope="module")
def arena(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    from usde.inference.demos import network_epidemic

    root = tmp_path_factory.mktemp("arena")
    network_epidemic(0, n_nodes=400, root=root, dataset_id="arena-sir")
    store = ExperimentStore(root)
    exp = store.create(_cfg({"calibration": CAL,
                             "contestants": ["d11", "d12", "reference:km-sir", "unde:PM-003", "candidate:cand-0000"]}))
    exp = store.execute(exp.id)
    assert exp.status == "succeeded", exp.error
    return {"root": root, "store": store, "result": store.result(exp.id)}


def test_usde_arena_ranks_by_held_out_rmse(arena: dict[str, Any]) -> None:
    res = arena["result"]
    a = res.details["arena"]
    ok = [r for r in a["rows"] if r["status"] == "ok"]
    # D12 may fail here (its model can diverge before the held-out block); it is then listed, not ranked
    assert {"d11", "reference:km-sir", "unde:PM-003"} <= {r["contestant"] for r in ok}
    assert {r["contestant"] for r in a["rows"]} == {"d11", "d12", "reference:km-sir", "unde:PM-003", "candidate:cand-0000"}
    ranked = sorted(ok, key=lambda r: r["rank"])
    assert [r["rmse_held_out"] for r in ranked] == sorted(r["rmse_held_out"] for r in ok)
    assert a["winner"] == ranked[0]["contestant"]
    assert res.ranking_rule == RANKING_RULE and "no composite score" in RANKING_RULE
    # no composite score anywhere in a row
    assert all("score" not in k for r in a["rows"] for k in r)


def test_usde_arena_one_split_for_all(arena: dict[str, Any]) -> None:
    res = arena["result"]
    a = res.details["arena"]
    ds = arena["store"].datasets.load("arena-sir")
    t = ds.frame["t"].to_numpy(dtype=float)
    assert a["t_split"] == _split_time(t, 0.75) == res.split_summary["t_split"]
    held = [r for r in a["rows"] if r["status"] == "ok"]
    assert all(r["t"] == a["observed"]["t"] for r in held)
    assert all(min(r["t"]) > a["t_split"] for r in held)


def test_usde_arena_failures_are_listed_not_ranked(arena: dict[str, Any]) -> None:
    a = arena["result"].details["arena"]
    bad = next(r for r in a["rows"] if r["contestant"] == "candidate:cand-0000")
    assert bad["status"] == "failed" and bad["error"] and "rank" not in bad
    assert all(("rank" in r) == (r["status"] == "ok") for r in a["rows"])
    codes = {w.code for w in arena["result"].warnings}
    assert {"contestant-failed", "one-dataset"} <= codes


def test_usde_arena_ties_reported() -> None:
    assert 0 < TIE < 0.5


@pytest.mark.parametrize("options,target,needle", [
    ({"contestants": ["magic"]}, "I", "unknown contestant"),
    ({"calibration": {"split": 0.5}}, "I", "split once"),
    ({"colour": 1}, "I", "unknown option"),
    ({}, None, "target"),
    ({"split": 0.99}, "I", "split"),
])
def test_usde_arena_refusals(arena: dict[str, Any], options: dict[str, Any], target: str | None, needle: str) -> None:
    data = arena["store"].datasets.load("arena-sir")
    comp = ModelArenaEngine().check_compatibility(data, _cfg(options, target))
    assert not comp.compatible and any(needle in r for r in comp.reasons), comp.reasons


def test_usde_arena_cancellation(arena: dict[str, Any]) -> None:
    data = arena["store"].datasets.load("arena-sir")
    with pytest.raises(Cancelled):
        ModelArenaEngine().run(data, _cfg({"calibration": CAL}), RunContext(cancelled=lambda: True))


def test_usde_arena_needs_held_out_points(tmp_path: Path) -> None:
    from usde.datasets import DatasetStore

    ds = DatasetStore(tmp_path / "datasets")
    rows = "".join(f"{i},{np.exp(0.1 * i):.4f}\n" for i in range(6))
    ds.import_bytes(("t,I\n" + rows).encode(), "s.csv", dataset_id="arena-sir")
    comp = ModelArenaEngine().check_compatibility(ds.load("arena-sir"), _cfg({}))
    assert not comp.compatible and any("held-out" in r for r in comp.reasons)


SBI = {"n_simulations": 300, "accept_fraction": 0.1, "n_predictive": 20,
       "prior": {"beta": {"low": 0.05, "high": 2.0}, "gamma": {"low": 0.02, "high": 1.0},
                 "i0": {"dist": "log-uniform", "low": 1e-4, "high": 0.1}}}


def test_usde_arena_sbi_contestant_and_pattern_scores(arena: dict[str, Any]) -> None:
    cal = {k: v for k, v in CAL.items() if k != "network"}
    store = arena["store"]
    exp = store.create(_cfg({"calibration": cal, "network": "mean-field", "sbi": SBI,
                             "contestants": ["reference:km-sir", "sbi:reference:km-sir", "unde:PM-003"]}))
    exp = store.execute(exp.id)
    assert exp.status == "succeeded", exp.error
    a = store.result(exp.id).details["arena"]
    rows = {r["contestant"]: r for r in a["rows"]}
    sbi_row = rows["sbi:reference:km-sir"]
    assert sbi_row["status"] == "ok", sbi_row.get("error")
    assert sbi_row["model"].startswith("sbi:reference:km-sir: posterior median") and "rank" in sbi_row
    assert rows["unde:PM-003"]["note"] == "mean-field"  # the arena's network option reached D22
    ps = a["pattern_scores"]
    assert ps["patterns"] == ["peak_time", "peak_value", "final_size", "growth_rate"]
    assert set(ps["ranks"]) == set(ps["patterns"]) and "never combined" in ps["rule"]
    for k in ps["patterns"]:
        assert set(ps["ranks"][k]) <= set(rows)
    pats = sbi_row["patterns"]
    assert {"predicted", "error", "abs_error", "inside_band", "band"} <= set(pats["peak_value"])
    d22_pats = rows["reference:km-sir"]["patterns"]
    assert "inside_band" not in d22_pats["peak_value"]  # bands only for D24 contestants
    assert all("pattern_bands" not in r for r in a["rows"])
    assert all("score" not in k for r in a["rows"] for k in r)


@pytest.mark.parametrize("options,needle", [
    ({"network": "mean-field", "calibration": {"network": "mean-field"}}, "network once"),
    ({"sbi": {"model": "unde:PM-003"}}, "set by the arena"),
    ({"sbi": []}, "option 'sbi'"),
    ({"contestants": ["sbi:magic"]}, "unknown contestant"),
])
def test_usde_arena_sbi_refusals(arena: dict[str, Any], options: dict[str, Any], needle: str) -> None:
    data = arena["store"].datasets.load("arena-sir")
    comp = ModelArenaEngine().check_compatibility(data, _cfg(options))
    assert not comp.compatible and any(needle in r for r in comp.reasons), comp.reasons
