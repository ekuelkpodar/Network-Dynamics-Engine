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
    ({"windows": 0}, "I", "windows"),
    ({"windows": 50}, "I", "windows"),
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


def test_usde_arena_single_split_is_still_the_default(arena: dict[str, Any]) -> None:
    a = arena["result"].details["arena"]
    assert "windows" not in a
    assert "windows-not-ranked" not in {w.code for w in arena["result"].warnings}


def test_usde_arena_expanding_windows(arena: dict[str, Any]) -> None:
    data = arena["store"].datasets.load("arena-sir")
    t = data.frame["t"].to_numpy(dtype=float)
    opts = {"calibration": CAL, "contestants": ["d11", "reference:km-sir"], "windows": 3}
    res = ModelArenaEngine().run(data, _cfg(opts), RunContext())
    a = res.details["arena"]
    ws = a["windows"]
    assert [w["window"] for w in ws] == [1, 2, 3]
    # the last window is the single split, and the ranking is made there
    assert ws[-1]["t_fit_end"] == a["t_split"] == _split_time(t, 0.75)
    assert [r["contestant"] for r in ws[-1]["rows"]] == ["d11", "reference:km-sir"]
    # test blocks are contiguous and of equal length in distinct times
    assert ws[0]["t_test_end"] == ws[1]["t_fit_end"] and ws[1]["t_test_end"] == ws[2]["t_fit_end"]
    tu = np.unique(t)
    lens = [int(np.sum((tu > w["t_fit_end"]) & (tu <= w["t_test_end"]))) for w in ws]
    assert len(set(lens)) == 1
    # a contestant that cannot fit a short early window is listed with its reason, not dropped
    first = {r["contestant"]: r for r in ws[0]["rows"]}
    assert first["d11"]["status"] == "failed" and "rows" in first["d11"]["error"]
    assert first["reference:km-sir"]["status"] == "ok"
    assert all(r["status"] == "ok" for r in ws[1]["rows"])
    assert "windows-not-ranked" in {w.code for w in res.warnings}


def test_usde_arena_earlier_windows_never_see_later_values(arena: dict[str, Any]) -> None:
    data = arena["store"].datasets.load("arena-sir")
    opts = {"contestants": ["d11"], "windows": 3}
    base = ModelArenaEngine().run(data, _cfg(opts), RunContext()).details["arena"]["windows"]
    frame = data.frame.copy()
    later = frame["t"] > base[1]["t_test_end"]
    frame.loc[later, "I"] = frame.loc[later, "I"] * 3 + 50
    moved_data = type(data)(kind=data.kind, frame=frame, schema=data.schema)
    moved = ModelArenaEngine().run(moved_data, _cfg(opts), RunContext()).details["arena"]["windows"]
    assert base[1]["rows"][0]["status"] == "ok"
    assert moved[:2] == base[:2]                      # windows 1 and 2 end before the change
    assert moved[-1]["rows"] != base[-1]["rows"]
