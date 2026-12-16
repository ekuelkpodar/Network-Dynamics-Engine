"""Engines that read other stored records use the experiment store's data root, never a caller's path."""

from __future__ import annotations

from pathlib import Path

import pytest

from usde.discovery.base import RunContext
from usde.inference.compatibility import data_root_option


def test_usde_context_data_root_wins(tmp_path: Path) -> None:
    ctx = RunContext(data_root=tmp_path)
    assert data_root_option({}, ctx) == tmp_path
    assert data_root_option({"data_root": str(tmp_path)}, ctx) == tmp_path


def test_usde_option_data_root_elsewhere_is_refused(tmp_path: Path) -> None:
    ctx = RunContext(data_root=tmp_path / "store")
    with pytest.raises(ValueError, match="differs"):
        data_root_option({"data_root": "/etc"}, ctx)


def test_usde_experiment_store_passes_its_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from usde import experiments

    seen: list[Path | None] = []

    class Engine:
        def check_compatibility(self, data: object, cfg: object) -> object:
            from usde.schemas import Compatibility

            return Compatibility(engine_id="D11", compatible=True)

        def run(self, data: object, cfg: object, ctx: RunContext) -> object:
            seen.append(ctx.data_root)
            raise RuntimeError("stop here")

    from usde.datasets import DatasetStore
    from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    ds = DatasetStore(tmp_path / "datasets")
    d, _ = ds.import_bytes(b"x,y\n1,2\n2,3\n3,4\n", "t.csv", dataset_id="tiny")
    store = experiments.ExperimentStore(tmp_path)
    monkeypatch.setattr(experiments, "get_engine", lambda engine_id: Engine())
    cfg = DiscoveryConfiguration(engine_id="D11", dataset=DatasetRef(dataset_id=d.id),
                                 objective=DiscoveryObjective(task="symbolic-regression", target="y", inputs=["x"]))
    exp = store.create(cfg)
    out = store.execute(exp.id)
    assert out.status == "failed" and seen == [tmp_path]
