"""The UNDE web service.

JSON over HTTP for the catalogue, networks and run set-up; a WebSocket per
run for live frames.  Networks and running jobs are held in memory, bounded,
and lost on restart.  Every run that finishes is written to the result store
on disk (see :mod:`unde.run.store`), which is what the Results and Compare
views read.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from .. import __version__, extremes, models
from ..engines import ENGINES, engine_for
from ..engines.stepped import SteppedEngine
from ..explain import explain
from ..models.catalogue import BLOCKED, SPECS
from ..registry import load_registry
from ..run import InitSpec, LiveEnsemble, LiveRun, to_json, to_python
from ..run.live import Frame
from ..run.results import EnsembleResult, RunResult
from ..run.store import ResultStore
from ..spec import ActivationRule, CompartmentalRule, LinearRule, ModelSpec
from ..status import model_states, stored_outcomes
from ..substrates import NoGraph, StaticGraph
from . import checks, networks

MAX_NETWORKS = 12
MAX_RUNS = 40
MAX_ENSEMBLE = 100_000


class _Store[T]:
    """A small thread-safe least-recently-used store."""

    def __init__(self, limit: int) -> None:
        self._items: OrderedDict[str, T] = OrderedDict()
        self._limit = limit
        self._lock = threading.Lock()

    def add(self, item: T) -> str:
        key = uuid.uuid4().hex[:12]
        with self._lock:
            self._items[key] = item
            while len(self._items) > self._limit:
                self._items.popitem(last=False)
        return key

    def get(self, key: str) -> T:
        with self._lock:
            if key not in self._items:
                raise HTTPException(404, "not found (it may have expired; build or run it again)")
            self._items.move_to_end(key)
            return self._items[key]


class _Network:
    def __init__(self, graph: Any, name: str, labels: list[str] | None = None) -> None:
        self.graph = graph
        #: what is measured and drawn: the graph itself, layer A of a multilayer graph, the
        #: nodes alone of an adaptive graph, or the links between nodes that share a group
        #: of a hypergraph
        self.display: StaticGraph = (graph.layers[0] if graph.kind == "multilayer"
                                     else graph.nodes_only() if graph.kind == "adaptive"
                                     else graph.projection() if graph.kind == "higher-order" else graph)
        self.name = name
        self.labels = labels
        self.stats: dict[str, Any] | None = None
        self.layout: dict[str, Any] | None = None
        self.lock = threading.Lock()


class _Job:
    """A run and what has been streamed so far."""

    def __init__(self, kind: str, run: LiveRun | LiveEnsemble, network_id: str | None) -> None:
        self.kind = kind
        self.run = run
        self.network_id = network_id
        self.history_t: list[float] = []
        self.history: list[list[float]] = []
        self.lock = threading.Lock()
        self.stopped = False
        self.result_id: str | None = None


# ------------------------------------------------------------------ bodies
class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NetworkRequest(_Body):
    generator: str
    args: dict[str, Any] = Field(default_factory=dict)
    seed: int | None = None


class UploadRequest(_Body):
    text: str = Field(max_length=200_000_000)
    name: str = "uploaded network"
    directed: bool = False
    weighted: bool = False


class ExperimentRequest(_Body):
    #: omitted for models that have no network
    network_id: str | None = None
    model: str
    variant: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    initial: InitSpec = Field(default_factory=InitSpec)
    seed: int = Field(default=0, ge=0, lt=2**63)
    max_time: float | None = Field(default=None, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    kind: Literal["single", "ensemble"] = "single"
    n: int = Field(default=100, ge=1, le=MAX_ENSEMBLE)


# ------------------------------------------------------------------ helpers
def _rule_info(spec: ModelSpec, r: Any) -> dict[str, Any]:
    engine = engine_for(spec.engine, r)
    if isinstance(engine, SteppedEngine):
        return {"kind": r.kind, "mode": None, "needs_max_time": engine.requires_max_time(r),
                "single_start": engine.single_start, "init_modes": list(engine.init_modes_for(r)),
                "states": list(engine.state_names(r)), "time_label": engine.time_label}
    mode = r.mode if isinstance(r, LinearRule) else None
    if isinstance(r, CompartmentalRule):
        states, label = list(r.states), "Time"
    elif isinstance(r, ActivationRule):
        states, label = ["inactive", "active"], "Round"
    else:
        states, label = [], {"walker": "Step", "flow": "Time", "iterate": "Iteration"}[r.mode]
    return {"kind": r.kind, "mode": mode,
            "needs_max_time": mode == "flow" and getattr(r, "horizon", None) is None,
            "single_start": mode == "walker" or getattr(r, "coherent", False),
            "init_modes": (["random", "nodes"] if mode == "walker" or not isinstance(r, LinearRule)
                           or r.coherent
                           else ["random", "nodes", "random-values"]),
            "states": states, "time_label": label}


def _spec_json(spec: ModelSpec, outcomes: dict[str, str]) -> dict[str, Any]:
    info = _rule_info(spec, spec.rule)
    return {
        "id": spec.id, "name": spec.name, "engine": spec.engine, "summary": spec.summary,
        "notes": spec.notes, "states": info["states"], "init_modes": info["init_modes"],
        "substrates": list(spec.substrates),
        "rule": info,
        "variants": {k: _rule_info(spec, v) for k, v in spec.variants.items()},
        "params": [p.model_dump() for p in spec.params],
        "source": spec.source.model_dump(),
        "verification": [{"test": t.split("::")[1], "file": t.split("::")[0],
                          "outcome": outcomes.get(t, "not run")} for t in spec.verification],
        "definition": json.loads(spec.rule.model_dump_json()),
    }


def _frame_json(f: Frame) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "frame", "kind": f.kind, "index": f.index, "t": f.t}
    if f.counts is not None:
        out["counts"] = f.counts.tolist()
    if f.nodes is not None:
        out["nodes"] = networks.b64(f.nodes, "int32")
    if f.codes is not None:
        out["codes"] = networks.b64(f.codes, "int8")
    if f.values is not None:
        out["values"] = networks.b64(f.values, "float32")
    if f.stats:
        out["stats"] = f.stats
    return out


def _clean(v: Any) -> Any:
    """Make scalars JSON-safe (NaN and infinity become null)."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_clean(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


def _clean_dict(v: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = _clean(v)
    return out


class RenameRequest(_Body):
    name: str = Field(max_length=200)


class ExtremesRequest(_Body):
    scalar: str
    xmin: float | None = Field(default=None, gt=0)
    quantile: float = Field(default=0.9, gt=0, lt=1)
    n_boot: int = Field(default=0, ge=0, le=500)
    exceed: float | None = None


class EarlyWarningRequest(_Body):
    series: str
    window: float = Field(default=0.5, gt=0, lt=1)
    bandwidth: float | None = Field(default=0.1, gt=0, lt=1)
    n_surrogates: int = Field(default=200, ge=0, le=1000)
    until: float | None = None
    n_points: int = Field(default=400, ge=50, le=5000)


class ExplainRequest(_Body):
    model: str
    network_id: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    variant: str | None = None


RETURN_PERIODS = (10, 100, 1_000, 10_000, 100_000, 1_000_000)


def _extremes(x: np.ndarray, req: ExtremesRequest) -> dict[str, Any]:
    """Distribution, tail fit and return levels of one scalar of an ensemble."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    n = int(x.size)
    vals, p = extremes.ccdf(x)
    out: dict[str, Any] = {"scalar": req.scalar, "n": n, "ccdf": {"x": vals.tolist(), "p": p.tolist()},
                           "min": float(x.min()), "max": float(x.max())}
    try:
        fit = extremes.fit_power_law(x, xmin=req.xmin, n_boot=req.n_boot, seed=0)
        xs = np.geomspace(fit.xmin, float(x.max()), 40)
        if fit.discrete:
            xs = np.unique(np.round(xs))
        tail = fit.to_dict()
        tail["line"] = {"x": xs.tolist(), "p": fit.ccdf(xs).tolist()}
        tail["comparisons"] = []
        for alt in ("lognormal", "exponential"):
            try:
                tail["comparisons"].append(extremes.compare(x, fit, alt).to_dict())
            except ValueError:
                continue
        out["tail"] = tail
    except ValueError as exc:
        out["tail"] = {"error": str(exc)}
    out["empirical_levels"] = [{"m": m, "value": float(np.quantile(x, 1 - 1 / m))}
                               for m in RETURN_PERIODS if m * 10 <= n]
    try:
        gpd = extremes.fit_gpd(x, quantile=req.quantile)
        levels = []
        for m in RETURN_PERIODS:
            if m * gpd.rate > 1:
                est, lo, hi = gpd.return_level(m, method="bootstrap", n_boot=200, seed=0)
                levels.append({"m": m, "estimate": est, "low": lo, "high": hi,
                               "extrapolated": m > n})
        g = gpd.to_dict()
        g["levels"] = levels
        out["gpd"] = g
    except ValueError as exc:
        out["gpd"] = {"error": str(exc)}
    if req.exceed is not None:
        b = extremes.proportion(x >= req.exceed)
        out["exceed"] = {"threshold": req.exceed, **b.to_dict()}
    return out


def create_app(web_dist: str | Path | None = None, data_dir: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="UNDE", version=__version__, docs_url="/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None)
    nets: _Store[_Network] = _Store(MAX_NETWORKS)
    jobs: _Store[_Job] = _Store(MAX_RUNS)
    store = ResultStore(Path(data_dir) / "results" if data_dir is not None else None)
    reg = load_registry()
    outcomes = stored_outcomes()
    states = model_states(outcomes)
    specs = {s.id: s for s in SPECS}

    # -------------------------------------------------------------- catalogue
    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        counts: dict[str, int] = {}
        for state, _ in states.values():
            counts[state] = counts.get(state, 0) + 1
        return {
            "version": __version__, "registry_sha256": reg.sha256, "n_models": len(reg.models),
            "state_counts": counts, "verification_known": bool(outcomes),
            "engines": [{"code": e["Code"], "name": e["Engine"], "method": e["Method"],
                         "models": e["Models"], "implemented": e["Code"] in ENGINES}
                        for e in reg.engines],
            "families": [f["Family"] for f in reg.families],
            "domains": sorted({d for m in reg.models for d in m.domains}),
            "substrates": ["static", "temporal", "multilayer", "higher-order", "adaptive"],
            "limits": {"max_draw_nodes": networks.MAX_DRAW_NODES, "max_nodes": networks.MAX_NODES,
                       "max_ensemble": MAX_ENSEMBLE},
        }

    @app.get("/api/models")
    def list_models() -> list[dict[str, Any]]:
        return [{
            "id": m.id, "name": m.name, "family": m.family, "engine": m.engine,
            "mechanism": m.mechanism, "domains": list(m.domains),
            "substrates": list(m.claimed_substrates), "state": states[m.id][0],
            "time": m.time, "randomness": m.randomness, "state_type": m.state_type,
        } for m in reg.models]

    @app.get("/api/models/{model_id}")
    def get_model(model_id: str) -> dict[str, Any]:
        try:
            row = reg.get(model_id)
        except KeyError:
            raise HTTPException(404, f"no model {model_id}") from None
        state, note = states[row.id]
        names = {m.id: m.name for m in reg.models}
        relations = []
        for r in reg.relations:
            if row.id in (r["From"], r["To"]):
                other = r["To"] if r["From"] == row.id else r["From"]
                relations.append({"from": r["From"], "to": r["To"], "relation": r["Relation"],
                                  "note": r["Note"], "other": other,
                                  "other_name": names.get(other, "")})
        return _clean_dict({
            "row": row.model_dump(), "state": state, "state_note": note,
            "blocked_reason": BLOCKED.get(row.id),
            "spec": _spec_json(specs[row.id], outcomes) if row.id in specs else None,
            "relations": relations,
            "aliases": [a for a in reg.aliases if a["Registry ID"] == row.id],
            "concepts": [c for c in reg.concepts
                         if row.id in str(c.get("Related registry entries") or "")],
        })

    @app.get("/api/glossary")
    def glossary() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = _clean(list(reg.concepts))
        return out

    # -------------------------------------------------------------- networks
    @app.get("/api/generators")
    def generators() -> list[dict[str, Any]]:
        return networks.GENERATOR_INFO

    def _net_json(key: str, net: _Network) -> dict[str, Any]:
        with net.lock:
            if net.stats is None:
                net.stats = networks.stats(net.display)
                net.stats["fingerprint"] = net.graph.fingerprint()
                net.stats["kind"] = net.graph.kind
                if net.graph.kind == "adaptive":
                    a = net.graph.activity
                    net.stats["activity"] = {"mean": float(a.mean()), "min": float(a.min()),
                                             "max": float(a.max()), "contacts_per_activation": net.graph.m}
                if net.graph.kind == "higher-order":
                    sizes, counts = np.unique(net.graph.sizes, return_counts=True)
                    net.stats["groups"] = {"n_groups": net.graph.n_edges, "sizes": sizes.tolist(),
                                           "counts": counts.tolist(),
                                           "partition": net.graph.is_partition()}
                if net.graph.kind == "multilayer":
                    net.stats["layers"] = [
                        {"name": name, "n_edges": g.n_edges,
                         "mean_degree": 2 * g.n_edges / max(1, g.n_nodes)}
                        for name, g in zip(net.graph.names, net.graph.layers, strict=True)]
        return _clean_dict({"id": key, "name": net.name,
                       "spec": net.graph.spec.to_dict() if net.graph.spec else None,
                       "reproducible": net.graph.spec is not None, **net.stats})

    @app.post("/api/networks")
    def create_network(req: NetworkRequest) -> dict[str, Any]:
        try:
            g = networks.build(req.generator, req.args, req.seed)
        except (ValueError, TypeError, MemoryError) as exc:
            raise HTTPException(422, str(exc)) from None
        except Exception as exc:  # igraph raises its own error types for impossible graphs
            raise HTTPException(422, f"could not build this network: {exc}") from None
        net = _Network(g, req.generator)
        key = nets.add(net)
        return _net_json(key, net)

    @app.post("/api/networks/upload")
    def upload_network(req: UploadRequest) -> dict[str, Any]:
        try:
            g, labels = networks.parse_edgelist(req.text, req.directed, req.weighted)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        net = _Network(g, req.name, labels)
        key = nets.add(net)
        return _net_json(key, net)

    @app.get("/api/networks/{key}")
    def get_network(key: str) -> dict[str, Any]:
        return _net_json(key, nets.get(key))

    @app.get("/api/networks/{key}/layout")
    def get_layout(key: str) -> dict[str, Any]:
        net = nets.get(key)
        with net.lock:
            if net.layout is None:
                try:
                    net.layout = networks.layout(net.display)
                except ValueError as exc:
                    raise HTTPException(413, str(exc)) from None
            return net.layout

    # -------------------------------------------------------------- experiments
    def _graph_of(req: ExperimentRequest) -> Any:
        return NoGraph() if req.network_id is None else nets.get(req.network_id).graph

    @app.post("/api/experiments/check")
    def check_experiment(req: ExperimentRequest) -> dict[str, Any]:
        return checks.check(req.model, _graph_of(req), req.params, req.variant, req.max_time,
                            req.max_steps)

    @app.post("/api/runs")
    def create_run(req: ExperimentRequest) -> dict[str, Any]:
        graph = _graph_of(req)
        try:
            spec = models.get(req.model)
        except KeyError as exc:
            raise HTTPException(422, str(exc).strip("'\"")) from None
        common: dict[str, Any] = dict(initial=req.initial, seed=req.seed, max_time=req.max_time,
                                      max_steps=req.max_steps, variant=req.variant)
        try:
            run: LiveRun | LiveEnsemble
            if req.kind == "single":
                run = LiveRun(spec, graph, req.params, **common)
            else:
                run = LiveEnsemble(spec, graph, req.params, n=req.n, **common)
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, str(exc).strip("'\"")) from None
        job = _Job(req.kind, run, req.network_id)
        key = jobs.add(job)
        return _job_json(key, job)

    def _job_json(key: str, job: _Job) -> dict[str, Any]:
        run = job.run
        out: dict[str, Any] = {
            "id": key, "kind": job.kind, "network_id": job.network_id,
            "model": {"id": run.spec.id, "name": run.spec.name},
            "config": json.loads(to_json(run.config)), "finished": run.finished,
            "result_id": job.result_id,
        }
        if isinstance(run, LiveRun):
            out.update(frame_kind=run.kind, states=list(run.states), time_label=run.time_label,
                       event_driven=isinstance(run.rule, CompartmentalRule),
                       stop_reason=run.stop_reason, scalars=_clean(run.scalars()),
                       series_labels=list(run.series_labels))
        else:
            out.update(n=run.n, done=run.done)
            if run.done:
                out["summary"] = _clean(run.result().summary())
        return out

    @app.get("/api/runs/{key}")
    def get_run(key: str) -> dict[str, Any]:
        return _job_json(key, jobs.get(key))

    @app.get("/api/runs/{key}/export", response_class=PlainTextResponse)
    def export_run(key: str, format: Literal["json", "python"] = "json") -> str:
        cfg = jobs.get(key).run.config
        return to_json(cfg) if format == "json" else to_python(cfg)

    @app.get("/api/runs/{key}/scalars")
    def run_scalars(key: str) -> dict[str, Any]:
        """Per-realisation scalars of an ensemble (so far)."""
        job = jobs.get(key)
        if not isinstance(job.run, LiveEnsemble):
            raise HTTPException(400, "not an ensemble")
        with job.lock:
            res = job.run.result()
        return _clean_dict({"done": job.run.done, "n": job.run.n,
                       "scalars": {k: v.tolist() for k, v in res.scalars.items()},
                       "stop_reasons": res.stop_reasons.tolist(), "summary": res.summary()})

    # -------------------------------------------------------------- stored results
    def _store_job(job: _Job) -> None:
        """Write a finished run to the result store (once).  Caller holds job.lock."""
        if job.result_id is not None or not job.run.finished:
            return
        run = job.run
        result: RunResult | EnsembleResult
        if isinstance(run, LiveRun):
            result = run.result(job.history_t, job.history)
        else:
            result = run.result()
        try:
            net_name = nets.get(job.network_id).name if job.network_id else "no network"
        except HTTPException:
            net_name = ""
        try:
            meta = store.save(result, model_name=run.spec.name, network=net_name,
                              n_nodes=run.compiled.graph.n_nodes)
        except OSError:
            return  # the run is still usable live; it just is not kept
        job.result_id = meta["id"]

    def _stored(key: str) -> tuple[dict[str, Any], RunResult | EnsembleResult]:
        try:
            return store.meta(key), store.load(key)
        except (KeyError, OSError):
            raise HTTPException(404, "no such saved result") from None

    @app.get("/api/results")
    def list_results() -> dict[str, Any]:
        return {"location": str(store.root), "results": store.list()}

    @app.get("/api/results/{key}")
    def get_result(key: str) -> dict[str, Any]:
        meta, res = _stored(key)
        out: dict[str, Any] = {**meta, "config": res.config.model_dump(),
                               "provenance": res.provenance}
        if isinstance(res, RunResult):
            spec = specs.get(res.config.model)
            time_label = (_rule_info(spec, spec.rule_for(res.config.variant))["time_label"]
                          if spec else "Time")
            out.update(stop_reason=res.stop_reason, scalars=res.scalars, t=res.t.tolist(),
                       series={k: v.tolist() for k, v in res.series.items() if v.ndim == 1},
                       time_label=time_label)
        else:
            reasons, counts = np.unique(res.stop_reasons, return_counts=True)
            out.update(scalars={k: np.asarray(v).tolist() for k, v in res.scalars.items()},
                       summary=res.summary(),
                       stop_reasons=dict(zip(reasons.tolist(), counts.tolist(), strict=True)))
        return _clean_dict(out)

    @app.patch("/api/results/{key}")
    def rename_result(key: str, req: RenameRequest) -> dict[str, Any]:
        try:
            return store.rename(key, req.name.strip())
        except KeyError:
            raise HTTPException(404, "no such saved result") from None

    @app.delete("/api/results/{key}")
    def delete_result(key: str) -> dict[str, Any]:
        try:
            store.delete(key)
        except KeyError:
            raise HTTPException(404, "no such saved result") from None
        return {"deleted": key}

    @app.get("/api/results/{key}/export", response_class=PlainTextResponse)
    def export_result(key: str, format: Literal["json", "python"] = "json") -> str:
        _, res = _stored(key)
        return to_json(res.config) if format == "json" else to_python(res.config)

    @app.post("/api/results/{key}/extremes")
    def result_extremes(key: str, req: ExtremesRequest) -> dict[str, Any]:
        _, res = _stored(key)
        if not isinstance(res, EnsembleResult):
            raise HTTPException(400, "tail and return-level analysis needs an ensemble")
        if req.scalar not in res.scalars:
            raise HTTPException(422, f"no scalar {req.scalar!r}")
        return _clean_dict(_extremes(np.asarray(res.scalars[req.scalar]), req))

    @app.post("/api/results/{key}/early-warning")
    def result_early_warning(key: str, req: EarlyWarningRequest) -> dict[str, Any]:
        _, res = _stored(key)
        if not isinstance(res, RunResult):
            raise HTTPException(400, "early-warning indicators need a single run")
        if req.series not in res.series or res.series[req.series].ndim != 1:
            raise HTTPException(422, f"no series {req.series!r}")
        t, y = res.t, np.asarray(res.series[req.series], np.float64)
        end = float(t[-1]) if req.until is None else min(float(req.until), float(t[-1]))
        if end <= float(t[0]):
            raise HTTPException(422, "the chosen end is before the start of the run")
        # indicators need equal time steps: hold the last recorded value
        grid = np.linspace(float(t[0]), end, req.n_points)
        x = y[np.clip(np.searchsorted(t, grid, side="right") - 1, 0, y.size - 1)]
        if np.ptp(x) == 0:
            raise HTTPException(422, "the series is constant over this period")
        try:
            ew = extremes.early_warning(x, window=req.window, bandwidth=req.bandwidth,
                                        n_surrogates=req.n_surrogates, seed=0)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        return _clean_dict({
            **ew.to_dict(), "t": grid.tolist(), "x": x.tolist(),
            "t_indicator": grid[ew.index].tolist(),
            "indicators": {k: v.tolist() for k, v in ew.indicators.items()},
        })

    # -------------------------------------------------------------- lab (expansion toolkit)
    from .lab import router as lab_router

    app.include_router(lab_router)

    # -------------------------------------------------------------- explain
    @app.post("/api/explain")
    def explain_model(req: ExplainRequest) -> dict[str, Any]:
        try:
            spec = models.get(req.model)
        except KeyError:
            raise HTTPException(404, f"{req.model} is not implemented") from None
        graph = nets.get(req.network_id).graph if req.network_id else None
        try:
            return _clean_dict(explain(spec, graph, req.params, req.variant).to_dict())
        except (KeyError, ValueError) as exc:
            raise HTTPException(422, str(exc).strip("'\"")) from None

    # -------------------------------------------------------------- live stream
    @app.websocket("/api/runs/{key}/stream")
    async def stream(ws: WebSocket, key: str) -> None:
        await ws.accept()
        try:
            job = jobs.get(key)
        except HTTPException:
            await ws.send_json({"type": "error", "message": "run not found"})
            await ws.close()
            return
        ctl = {"playing": True, "delay": 0.05, "step": False, "stop": False}
        wake = asyncio.Event()
        wake.set()

        async def reader() -> None:
            with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                while True:
                    msg = await ws.receive_json()
                    cmd = msg.get("cmd")
                    if cmd == "pause":
                        ctl["playing"] = False
                    elif cmd == "resume":
                        ctl["playing"] = True
                    elif cmd == "step":
                        ctl["step"] = True
                    elif cmd == "stop":
                        ctl["stop"] = True
                    elif cmd == "speed":
                        ctl["delay"] = min(2.0, max(0.0, float(msg.get("delay", 0.05))))
                    wake.set()
            ctl["stop"] = True
            ctl["gone"] = True
            wake.set()

        task = asyncio.create_task(reader())
        run = job.run
        try:
            if isinstance(run, LiveRun):
                with job.lock:
                    if not job.history:
                        first = run.first()
                        job.history_t.append(first.t)
                        job.history.append(run.series_row(first))
                    values = run.node_values()
                init: dict[str, Any] = {
                    "type": "init", "kind": run.kind, "states": list(run.states),
                    "history_t": job.history_t, "history": job.history,
                    "node": networks.b64(values, "int8" if run.kind != "values" else "float32"),
                }
                await ws.send_text(json.dumps(_clean(init)))
            else:
                await ws.send_json({"type": "init", "kind": "ensemble", "n": run.n,
                                    "done": run.done})

            def advance() -> dict[str, Any] | None:
                with job.lock:
                    if isinstance(run, LiveRun):
                        f = run.step()
                        if f is None:
                            return None
                        job.history_t.append(f.t)
                        job.history.append(run.series_row(f))
                        out = _frame_json(f)
                        if run.finished:
                            _store_job(job)
                        return out
                    part = run.step()
                    if part is None:
                        return None
                    if run.finished:
                        _store_job(job)
                    return {"type": "batch", "done": run.done, "n": run.n,
                            "scalars": {k: v.tolist() for k, v in part.items()}}

            while not run.finished and not ctl["stop"] and not job.stopped:
                if not ctl["playing"] and not ctl["step"]:
                    wake.clear()
                    await wake.wait()
                    continue
                ctl["step"] = False
                payload = await run_in_threadpool(advance)
                if payload is None:
                    break
                await ws.send_text(json.dumps(_clean(payload)))
                if ctl["delay"] > 0 and isinstance(run, LiveRun):
                    await asyncio.sleep(ctl["delay"])
                else:
                    await asyncio.sleep(0)
            if ctl["stop"] and not ctl.get("gone"):
                job.stopped = True
            if not ctl.get("gone"):
                done: dict[str, Any] = {"type": "done", "finished": run.finished,
                                        "stopped": job.stopped and not run.finished,
                                        "result_id": job.result_id}
                if isinstance(run, LiveRun):
                    done.update(stop_reason=run.stop_reason, scalars=run.scalars())
                else:
                    with job.lock:
                        res = run.result()
                    reasons, counts = np.unique(res.stop_reasons, return_counts=True)
                    done.update(done=run.done, n=run.n, summary=res.summary(),
                                stop_reasons=dict(zip(reasons.tolist(), counts.tolist(), strict=True)),
                                wall_seconds=res.provenance["wall_seconds"],
                                threads=res.provenance["threads"])
                await ws.send_text(json.dumps(_clean(done)))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            task.cancel()
            with contextlib.suppress(Exception):
                await ws.close()

    # ------------------------------------------------- USDE discovery layer
    # Mounted only when the optional ``usde`` package and its dependencies import;
    # UNDE itself works without it. Registered before the front-end catch-all.
    try:
        from usde.api import create_router as _usde_router
    except ImportError:
        pass
    else:
        app.include_router(_usde_router(Path(data_dir) / "usde" if data_dir is not None else None))

    # -------------------------------------------------------------- front end
    dist = Path(web_dist or os.environ.get("UNDE_WEB_DIST", "")
                or Path(__file__).resolve().parents[3] / "web" / "dist")
    if (dist / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def front(path: str) -> FileResponse:
            if path.startswith("api/"):
                raise HTTPException(404)
            file = dist / path
            if path and file.is_file() and dist in file.resolve().parents:
                return FileResponse(file)
            return FileResponse(dist / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def no_front() -> PlainTextResponse:
            return PlainTextResponse(
                "UNDE API is running. The web interface has not been built: run "
                "'npm install && npm run build' in web/, or see /api/docs.")

    return app
