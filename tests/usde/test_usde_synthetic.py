"""Synthetic data factory: degradations, storage, and the hidden ground truth."""

from __future__ import annotations

import ast
import builtins
import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import usde
from usde.datasets import DatasetStore
from usde.synthetic import GraphRecipe, SyntheticSpec, generate, manifest_dir, read_manifest


def test_usde_synthetic_clean_data_and_manifest(tmp_path: Path) -> None:
    ds, man = generate(SyntheticSpec(system="lotka-volterra", n_samples=101, seed=1), dataset_id="lv-clean",
                       root=tmp_path)
    store = DatasetStore(tmp_path / "datasets")
    frame = store.load(ds.id).frame
    assert frame is not None and list(frame.columns) == ["t", "x", "y"]
    assert man.true_params["alpha"] == 1.0 and man.equations["rhs"]["x"] == "alpha*x - beta*x*y"
    assert (manifest_dir(tmp_path) / "lv-clean.json").exists()
    assert not any("manifest" in str(p) for p in (tmp_path / "datasets").rglob("*"))
    assert read_manifest("lv-clean", tmp_path).dataset_version == man.dataset_version


def test_usde_synthetic_degradations(tmp_path: Path) -> None:
    clean, _ = generate(SyntheticSpec(system="km-sir", n_samples=201, seed=3), dataset_id="sir-clean", root=tmp_path)
    spec = SyntheticSpec(system="km-sir", n_samples=201, seed=3, noise=0.05, irregular=True, missing=0.1,
                         observe=["I", "R"])
    noisy, man = generate(spec, dataset_id="sir-noisy", root=tmp_path)
    store = DatasetStore(tmp_path / "datasets")
    f = store.load(noisy.id).frame
    assert f is not None
    assert list(f.columns) == ["t", "I", "R"] and man.observed == ["I", "R"] and man.states == ["S", "I", "R"]
    t = f["t"].to_numpy()
    assert np.all(np.diff(t) > 0) and np.std(np.diff(t)) > 1e-3
    share = float(f[["I", "R"]].isna().to_numpy().mean())
    assert 0.05 < share < 0.15
    assert f["t"].isna().sum() == 0
    mult, _ = generate(spec.model_copy(update={"noise_kind": "multiplicative", "missing": 0.0, "irregular": False}),
                       dataset_id="sir-mult", root=tmp_path)
    fm = store.load(mult.id).frame
    fc = store.load(clean.id).frame
    assert fm is not None and fc is not None
    rel = (fm["I"] / fc["I"] - 1).to_numpy()
    assert 0.03 < float(np.std(rel[fc["I"].to_numpy() > 1e-6])) < 0.07


def test_usde_synthetic_is_deterministic(tmp_path: Path) -> None:
    spec = SyntheticSpec(system="van-der-pol", n_samples=51, noise=0.1, seed=7)
    a, _ = generate(spec, dataset_id="vdp-a", root=tmp_path)
    b, _ = generate(spec, dataset_id="vdp-b", root=tmp_path)
    assert a.versions[-1].version == b.versions[-1].version


def test_usde_synthetic_network_system_stores_graph_separately(tmp_path: Path) -> None:
    spec = SyntheticSpec(system="graph-diffusion", n_samples=41, graph=GraphRecipe(generator="erdos_renyi", n=15,
                                                                                    args={"mean_degree": 4}, seed=2))
    ds, man = generate(spec, dataset_id="diff-er", root=tmp_path)
    store = DatasetStore(tmp_path / "datasets")
    f = store.load(ds.id).frame
    assert f is not None and f.shape[1] == 16
    assert man.graph_dataset == "diff-er-graph"
    g = store.load("diff-er-graph")
    assert g.kind == "network" and g.graph is not None and man.edges is not None
    assert g.graph.n_edges == len(man.edges)


def test_usde_synthetic_unde_backed_systems(tmp_path: Path) -> None:
    _, man = generate(SyntheticSpec(system="unde-sir", n_samples=101, t_end=60.0, seed=2,
                                    params={"n_nodes": 300, "beta": 0.002, "gamma": 0.1, "initial": 5}),
                      dataset_id="unde-sir-1", root=tmp_path)
    assert man.source == "unde:PM-003"
    _, man = generate(SyntheticSpec(system="unde-lorenz96", n_samples=51, t_end=1.0, params={"sites": 5}),
                      dataset_id="l96-1", root=tmp_path)
    assert man.source == "unde:PM-275" and man.observed == [f"X{k}" for k in range(5)]
    with pytest.raises(ValueError):
        generate(SyntheticSpec(system="no-such-system"), dataset_id="nothing-1", root=tmp_path)


def test_usde_synthetic_discovery_code_never_imports_the_factory() -> None:
    """No module under usde.discovery or usde.structure (nor the experiment runner) imports usde.synthetic."""
    base = Path(usde.__file__).parent
    files = [*sorted((base / "discovery").rglob("*.py")), *sorted((base / "structure").rglob("*.py")),
             base / "experiments.py", base / "jobs.py"]
    assert any(p.parent.name == "structure" for p in files)
    for path in files:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = ("." * node.level) + (node.module or "")
                assert "synthetic" not in mod, f"{path} imports {mod}"
            elif isinstance(node, ast.Import):
                assert not any("synthetic" in a.name for a in node.names), path


def test_usde_synthetic_engines_never_open_the_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run D11 on a synthetic dataset while any access to the manifest directory raises."""
    from usde.experiments import ExperimentStore
    from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    generate(SyntheticSpec(system="logistic", n_samples=80, noise=0.01, seed=1), dataset_id="logi-1", root=tmp_path)
    secret = str(manifest_dir(tmp_path).resolve())
    real_open = builtins.open
    real_read = Path.read_bytes

    def guarded_open(file: Any, *a: Any, **k: Any) -> Any:
        if secret in str(Path(str(file)).resolve()):
            raise AssertionError(f"manifest opened: {file}")
        return real_open(file, *a, **k)

    def guarded_read(self: Path) -> bytes:
        if secret in str(self.resolve()):
            raise AssertionError(f"manifest read: {self}")
        return real_read(self)

    real_path_open = Path.open

    def guarded_path_open(self: Path, *a: Any, **k: Any) -> Any:
        if secret in str(self.resolve()):
            raise AssertionError(f"manifest opened: {self}")
        return real_path_open(self, *a, **k)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    with pytest.raises(AssertionError, match="manifest"):  # the guard does fire on the manifest
        read_manifest("logi-1", tmp_path)
    store = ExperimentStore(tmp_path)
    cfg = DiscoveryConfiguration(engine_id="D11", dataset=DatasetRef(dataset_id="logi-1"),
                                 objective=DiscoveryObjective(task="symbolic-regression", target="x", inputs=["t"]),
                                 backends=["templates"], time_limit_s=120)
    exp = store.execute(store.create(cfg).id)
    assert exp.status == "succeeded", exp.error
