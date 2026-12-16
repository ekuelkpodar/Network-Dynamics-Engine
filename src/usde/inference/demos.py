"""Calibration demos with known answers (used by the tests and the documentation).

The demos generate synthetic data with a known truth, store it like an upload, and run
the D22 engine on it through its public interface. The engines never see the truth:
it is returned by the demo next to the engine's result, for checking.

* :func:`demo_known_network` — a UNDE PM-003 (SIR) epidemic on an Erdős–Rényi graph
  built with :func:`usde.synthetic.build_graph`, observed as daily incidence and daily
  prevalence with Poisson noise (reporting fraction 1); D22 calibrates PM-003 on the
  known network (stored as a graph dataset).
* :func:`demo_unknown_network` — the same data without the network: a mean-field fit
  (and optionally a graph-family fit), with the identifiability report.
* :func:`demo_early_identifiability` — a km-sir epidemic observed only in its early
  phase: beta and gamma are not separately identified, the growth rate is.

The synthetic factory (:mod:`usde.synthetic`) simulates SIR only on a complete graph, so
the epidemic on the ER graph is simulated here with ``unde.ensemble`` (one seeded
realisation) on the graph the factory builds.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..datasets import DatasetStore
from ..discovery.base import RunContext
from ..observation import ObservationModel, observe
from ..schemas import (
    DatasetRef,
    DiscoveryConfiguration,
    DiscoveryObjective,
    DiscoveryResult,
    ReaderConfig,
)
from .calibration.engine import CalibrationEngine

FloatArray = NDArray[np.float64]


def _store(root: Path | None) -> tuple[Path, DatasetStore]:
    base = Path(tempfile.mkdtemp(prefix="usde-demo-")) if root is None else Path(root)
    return base, DatasetStore(base / "datasets")


def _csv(t: FloatArray, cols: dict[str, FloatArray]) -> bytes:
    from ..synthetic.generator import to_csv

    return to_csv(t, cols)


def network_epidemic(seed: int = 0, *, n_nodes: int = 1000, mean_degree: float = 8.0, beta: float = 0.06,
                     gamma: float = 0.2, initial: int = 10, t_end: int = 60, root: Path | None = None,
                     dataset_id: str = "demo-sir-network") -> dict[str, Any]:
    """Simulate and store the PM-003 demo data; return the truth, the dataset ids and the data root."""
    import unde

    from ..synthetic.generator import GraphRecipe, build_graph

    base, store = _store(root)
    recipe = GraphRecipe(generator="erdos_renyi", n=n_nodes, args={"mean_degree": mean_degree}, seed=seed)
    graph = build_graph(recipe)
    ens = unde.ensemble("PM-003", graph, {"beta": beta, "gamma": gamma}, n=1, initial=initial, seed=seed + 1,
                        max_time=float(t_end), n_grid=t_end + 1, keep_series=True)
    grid = np.asarray(ens.t, np.float64)
    latent = {s: np.asarray(ens.series[s], np.float64)[0] / n_nodes for s in ("S", "I", "R")}
    rng = np.random.default_rng([seed, 2])
    t = grid[1:]
    inc = ObservationModel(quantity="incidence", population=n_nodes, noise="poisson")
    prev = ObservationModel(quantity="prevalence", population=n_nodes, noise="poisson")
    cols = {"cases": observe(latent, grid, inc, rng, t_obs=t), "I": observe(latent, grid, prev, rng, t_obs=t)}
    src = np.repeat(np.arange(graph.n_nodes), np.diff(graph.indptr))
    dst = np.asarray(graph.indices)
    mask = src < dst
    # GML keeps isolated nodes (an edge list cannot) and the node order
    gml = ["graph [", "  directed 0"] + [f'  node [ id {k} label "{k}" ]' for k in range(graph.n_nodes)]
    gml += [f"  edge [ source {int(a)} target {int(b)} ]" for a, b in zip(src[mask], dst[mask], strict=True)]
    gid = f"{dataset_id}-graph"
    store.import_bytes(("\n".join([*gml, "]"]) + "\n").encode(), f"{gid}.gml", name="demo contact network",
                       dataset_id=gid,
                       provenance={"synthetic": "true", "generator": recipe.model_dump_json()})
    store.import_bytes(_csv(t, cols), f"{dataset_id}.csv", name="demo SIR epidemic on a network",
                       dataset_id=dataset_id, reader=ReaderConfig(time_column="t"),
                       provenance={"synthetic": "true", "note": "truth kept by the demo, not in the dataset"})
    kap = float(np.mean(np.diff(graph.indptr) ** 2) / np.mean(np.diff(graph.indptr)))
    truth = {"beta": beta, "gamma": gamma, "n_nodes": n_nodes, "mean_degree_target": mean_degree,
             "mean_degree": float(np.mean(np.diff(graph.indptr))), "kappa": kap,
             "growth_rate": beta * (kap - 2.0) - gamma, "initial": initial, "graph": recipe.model_dump(),
             "epidemic_seed": seed + 1, "final_removed_fraction": float(latent["R"][-1])}
    return {"root": base, "dataset": dataset_id, "graph_dataset": gid, "truth": truth, "t": t, "data": cols}


def _run(root: Path, dataset: str, options: dict[str, Any], seed: int,
         ctx: RunContext | None = None) -> tuple[DiscoveryResult, float]:
    store = DatasetStore(root / "datasets")
    data = store.load(dataset)
    cfg = DiscoveryConfiguration(engine_id="D22", dataset=DatasetRef(dataset_id=dataset),
                                 objective=DiscoveryObjective(task="calibration", time_column="t"), seed=seed,
                                 options={**options, "data_root": str(root)})
    eng = CalibrationEngine()
    comp = eng.check_compatibility(data, cfg)
    if not comp.compatible:
        raise ValueError("; ".join(comp.reasons))
    started = time.monotonic()
    res = eng.run(data, cfg, ctx or RunContext())
    return res, time.monotonic() - started


def demo_known_network(seed: int = 0, *, n_nodes: int = 1000, n_realisations: int = 20, profiles: bool = True,
                       n_search: int = 64, n_draws: int = 40, root: Path | None = None,
                       ctx: RunContext | None = None) -> dict[str, Any]:
    """PM-003 calibrated on the known network that generated the data (daily incidence + prevalence)."""
    data = network_epidemic(seed, n_nodes=n_nodes, root=root)
    opts = {"model": "unde:PM-003", "network": f"known:{data['graph_dataset']}",
            "observed": {"cases": "incidence", "I": "prevalence"}, "noise": "poisson",
            "initial": data["truth"]["initial"], "n_realisations": n_realisations, "n_search": n_search,
            "n_draws": n_draws, "profiles": profiles}
    res, secs = _run(data["root"], data["dataset"], opts, seed, ctx)
    cal = res.details["calibration"]
    est = {p["name"]: p["value"] for p in cal["parameters"] + cal["derived"]}
    truth = data["truth"]
    rel = {k: abs(est[k] - truth[k]) / abs(truth[k]) for k in ("beta", "gamma", "growth_rate") if k in est}
    return {"truth": truth, "estimates": est, "relative_error": rel, "result": res, "runtime_s": secs,
            "options": opts, "root": data["root"]}


def demo_unknown_network(seed: int = 0, *, n_nodes: int = 1000, graph_family: bool = False,
                         n_realisations: int = 10, root: Path | None = None,
                         ctx: RunContext | None = None) -> dict[str, Any]:
    """The same data without the network: mean-field fit (and optionally an ER graph-family fit)."""
    data = network_epidemic(seed, n_nodes=n_nodes, root=root)
    base = {"model": "unde:PM-003", "observed": {"cases": "incidence", "I": "prevalence"}, "noise": "poisson",
            "initial": data["truth"]["initial"], "n_nodes": n_nodes}
    out: dict[str, Any] = {"truth": data["truth"], "root": data["root"]}
    mf, secs = _run(data["root"], data["dataset"], {**base, "network": "mean-field"}, seed, ctx)
    out["mean_field"] = {"result": mf, "runtime_s": secs, "identifiability": mf.details["identifiability"],
                         "network_approach": mf.details["network_approach"]}
    if graph_family:
        gf, secs = _run(data["root"], data["dataset"],
                        {**base, "network": "graph-family:erdos_renyi", "graph_args": {"mean_degree": [4.0, 12.0]},
                         "n_realisations": n_realisations, "profiles": False, "n_draws": 20}, seed, ctx)
        out["graph_family"] = {"result": gf, "runtime_s": secs, "identifiability": gf.details["identifiability"],
                               "network_approach": gf.details["network_approach"]}
    return out


def early_epidemic(seed: int = 0, *, beta: float = 0.5, gamma: float = 0.25, i0: float = 1e-4,
                   population: float = 1e5, max_infected: float = 0.01, root: Path | None = None,
                   dataset_id: str = "demo-sir-early") -> dict[str, Any]:
    """km-sir daily incidence (Poisson) up to the day cumulative infections reach ``max_infected``."""
    from .calibration.models import ReferenceODE

    base, store = _store(root)
    m = ReferenceODE("km-sir")
    grid = np.linspace(0.0, 200.0, 2001)
    lat = m.simulate({"beta": beta, "gamma": gamma, "i0": i0}, grid, 0)
    cum = lat["S"][0] - lat["S"]
    t_stop = float(grid[int(np.argmax(cum >= max_infected))])
    t = np.arange(1.0, np.floor(t_stop) + 1.0)
    om = ObservationModel(quantity="incidence", population=population, noise="poisson")
    y = observe(lat, grid, om, np.random.default_rng([seed, 3]), t_obs=t)
    store.import_bytes(_csv(t, {"cases": y}), f"{dataset_id}.csv", name="demo early SIR epidemic",
                       dataset_id=dataset_id, reader=ReaderConfig(time_column="t"),
                       provenance={"synthetic": "true"})
    s0 = 1.0 - i0
    truth = {"beta": beta, "gamma": gamma, "i0": i0, "growth_rate": beta * s0 - gamma, "population": population,
             "max_infected": max_infected, "t_stop": t_stop}
    return {"root": base, "dataset": dataset_id, "truth": truth, "t": t, "cases": y}


def demo_early_identifiability(seed: int = 0, *, root: Path | None = None, max_infected: float = 0.01,
                               ctx: RunContext | None = None) -> dict[str, Any]:
    """km-sir fitted to the early phase only: beta and gamma flat, the growth rate identified."""
    data = early_epidemic(seed, max_infected=max_infected, root=root)
    opts = {"model": "reference:km-sir", "observed": {"cases": "incidence"}, "noise": "poisson",
            "population": data["truth"]["population"], "split": 1.0, "n_draws": 50}
    res, secs = _run(data["root"], data["dataset"], opts, seed, ctx)
    return {"truth": data["truth"], "result": res, "runtime_s": secs,
            "identifiability": res.details["identifiability"], "root": data["root"]}


__all__ = [
    "demo_early_identifiability", "demo_known_network", "demo_unknown_network", "early_epidemic",
    "network_epidemic",
]
