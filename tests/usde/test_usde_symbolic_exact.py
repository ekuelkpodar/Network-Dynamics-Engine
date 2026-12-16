"""D11 on exact (noise-free) data: no warnings about residual patterns of rounding error."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from usde.datasets import DatasetStore
from usde.experiments import ExperimentStore
from usde.schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective


def test_usde_symbolic_exact_fit_has_no_residual_pattern_warnings(tmp_path: Path) -> None:
    x = np.linspace(-2, 2, 150)
    csv = "x,y\n" + "".join(f"{a},{2.5 * a * a - 1}\n" for a in x)
    DatasetStore(tmp_path / "datasets").import_bytes(csv.encode(), "q.csv", dataset_id="quad-data")
    store = ExperimentStore(tmp_path)
    cfg = DiscoveryConfiguration(engine_id="D11", dataset=DatasetRef(dataset_id="quad-data"),
                                 objective=DiscoveryObjective(task="symbolic-regression", target="y", inputs=["x"]),
                                 backends=["templates", "sparse"])
    exp = store.execute(store.create(cfg).id)
    codes = {w.code for w in store.result(exp.id).warnings}
    assert not codes & {"heteroscedasticity", "autocorrelated-residuals"}
