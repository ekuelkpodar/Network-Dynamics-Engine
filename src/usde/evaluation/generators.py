"""A1 graph generators: random against spatial connectivity, judged by D16 on held-out seeds.

Truth graphs come from two families: Erdős–Rényi (inside D16's candidate set) and the random
geometric graph (points uniform in the unit square, edges within radius ``rho``), which is
*outside* it. The RGG has high clustering that none of D16's generators reproduces at the
same density, so the correct D16 outcome for it is *no recommendation* (rejection). Each case
reports the giant component fraction and clustering of the observed graph, and the D16
outcome; :func:`confusion` tabulates truth against recommendation with ``none`` as a column.

Fitting and evaluation seeds are separate: D16 fits with its own ``seed`` option while the
truth graphs use ``held_out_seeds`` that the generators never saw. This does not add a new
family to D16 and does not change D16's benchmark numbers.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from scipy.sparse import csgraph

from unde.substrates import erdos_renyi, from_networkx
from unde.substrates.static import StaticGraph

QUICK = {"n_members": 12, "n_boot": 2, "abc_reference": 40}


def random_geometric(n: int, mean_degree: float, seed: int) -> StaticGraph:
    rho = math.sqrt(mean_degree / (math.pi * (n - 1)))
    return from_networkx(nx.random_geometric_graph(n, rho, seed=seed))


def giant_fraction(g: StaticGraph) -> float:
    if g.n_nodes == 0:
        return 0.0
    _, lab = csgraph.connected_components(g.to_scipy(), directed=False)
    return float(np.bincount(lab).max() / g.n_nodes)


def clustering(g: StaticGraph) -> float:
    return float(nx.transitivity(nx.Graph(g.to_scipy())))


def make(truth: str, n: int, mean_degree: float, seed: int) -> StaticGraph:
    if truth == "erdos_renyi":
        return erdos_renyi(n, mean_degree, seed=seed)
    if truth == "random_geometric":
        return random_geometric(n, mean_degree, seed)
    raise ValueError(f"unknown truth family {truth!r}")


def run_case(truth: str, seed: int, *, n: int = 200, mean_degree: float = 6.0, fit_seed: int = 0,
             options: dict[str, Any] | None = None, root: Path | None = None) -> dict[str, Any]:
    from ..discovery.base import RunContext
    from ..discovery.structure.engine import StructureSelectionEngine
    from ..ingestion.readers import LoadedData
    from ..schemas import DataSchema, DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    g = make(truth, n, mean_degree, seed)
    cfg = DiscoveryConfiguration(engine_id="D16", dataset=DatasetRef(dataset_id="a1-graph"),
                                 objective=DiscoveryObjective(task="structure-selection"), seed=fit_seed,
                                 options=dict(QUICK if options is None else options))
    data = LoadedData(kind="network", schema=DataSchema(kind="network"), graph=g)
    with tempfile.TemporaryDirectory(prefix="usde-a1-") as tmp:
        res = StructureSelectionEngine().run(data, cfg, RunContext(data_root=root or Path(tmp)))
    accepted = [r["generator"] for r in res.details["acceptance"] if r["accepted"]]
    return {"truth": truth, "seed": seed, "giant_fraction": giant_fraction(g), "clustering": clustering(g),
            "recommended": res.recommended_id, "accepted": accepted}


def confusion(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        col = r["recommended"] or "none"
        out.setdefault(r["truth"], {}).setdefault(col, 0)
        out[r["truth"]][col] += 1
    return out


def rejection_rate(rows: Sequence[dict[str, Any]], truth: str) -> float:
    sel = [r for r in rows if r["truth"] == truth]
    return sum(r["recommended"] is None for r in sel) / len(sel) if sel else float("nan")
