"""The UNDE web service.

JSON over HTTP for the catalogue, networks and run set-up; a WebSocket per
run for live frames.  State (networks, runs) is held in memory, bounded, and
lost on restart: anything worth keeping is reproducible from a run's
configuration, which every run exposes.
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

from .. import __version__, models
from ..models.catalogue import BLOCKED, SPECS
from ..registry import load_registry
from ..run import InitSpec, LiveEnsemble, LiveRun, to_json, to_python
from ..run.live import Frame
from ..spec import ActivationRule, CompartmentalRule, LinearRule, ModelSpec
from ..status import model_states, stored_outcomes
from ..substrates import StaticGraph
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
    def __init__(self, graph: StaticGraph, name: str, labels: list[str] | None = None) -> None:
        self.graph = graph
        self.name = name
        self.labels = labels
        self.stats: dict[str, Any] | None = None
        self.layout: dict[str, Any] | None = None
        self.lock = threading.Lock()


class _Job:
    """A run and what has been streamed so far."""

    def __init__(self, kind: str, run: LiveRun | LiveEnsemble, network_id: str) -> None:
        self.kind = kind
        self.run = run
        self.network_id = network_id
        self.history_t: list[float] = []
        self.history: list[list[float]] = []
        self.lock = threading.Lock()
        self.stopped = False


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
    network_id: str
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
def _spec_json(spec: ModelSpec, outcomes: dict[str, str]) -> dict[str, Any]:
    rule = spec.rule
    if isinstance(rule, CompartmentalRule):
        states, init = list(rule.states), ["random", "nodes"]
    elif isinstance(rule, ActivationRule):
        states, init = ["inactive", "active"], ["random", "nodes"]
    else:
        states = []
        init = ["random", "nodes"] if rule.mode == "walker" else ["random", "nodes", "random-values"]

    def rule_info(r: CompartmentalRule | ActivationRule | LinearRule) -> dict[str, Any]:
        mode = r.mode if isinstance(r, LinearRule) else None
        return {"kind": r.kind, "mode": mode,
                "needs_max_time": mode == "flow",
                "single_start": mode == "walker",
                "init_modes": (["random", "nodes"] if mode == "walker" or not isinstance(r, LinearRule)
                               else ["random", "nodes", "random-values"])}

    return {
        "id": spec.id, "name": spec.name, "engine": spec.engine, "summary": spec.summary,
        "notes": spec.notes, "states": states, "init_modes": init,
        "rule": rule_info(rule),
        "variants": {k: rule_info(v) for k, v in spec.variants.items()},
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


def _series_row(run: LiveRun, f: Frame) -> list[float]:
    if f.counts is not None:
        return [float(c) for c in f.counts]
    return [f.stats.get(k, float("nan")) for k in ("min", "max", "std", "sum")]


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


def create_app(web_dist: str | Path | None = None) -> FastAPI:
    app = FastAPI(title="UNDE", version=__version__, docs_url="/api/docs",
                  openapi_url="/api/openapi.json", redoc_url=None)
    nets: _Store[_Network] = _Store(MAX_NETWORKS)
    jobs: _Store[_Job] = _Store(MAX_RUNS)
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
                         "models": e["Models"], "implemented": e["Code"] in {"E1", "E2", "E3"}}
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
                net.stats = networks.stats(net.graph)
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
                    net.layout = networks.layout(net.graph)
                except ValueError as exc:
                    raise HTTPException(413, str(exc)) from None
            return net.layout

    # -------------------------------------------------------------- experiments
    @app.post("/api/experiments/check")
    def check_experiment(req: ExperimentRequest) -> dict[str, Any]:
        net = nets.get(req.network_id)
        return checks.check(req.model, net.graph, req.params, req.variant, req.max_time,
                            req.max_steps)

    @app.post("/api/runs")
    def create_run(req: ExperimentRequest) -> dict[str, Any]:
        net = nets.get(req.network_id)
        try:
            spec = models.get(req.model)
        except KeyError as exc:
            raise HTTPException(422, str(exc).strip("'\"")) from None
        common: dict[str, Any] = dict(initial=req.initial, seed=req.seed, max_time=req.max_time,
                                      max_steps=req.max_steps, variant=req.variant)
        try:
            run: LiveRun | LiveEnsemble
            if req.kind == "single":
                run = LiveRun(spec, net.graph, req.params, **common)
            else:
                run = LiveEnsemble(spec, net.graph, req.params, n=req.n, **common)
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
        }
        if isinstance(run, LiveRun):
            rule = run.rule
            if isinstance(rule, CompartmentalRule):
                time_label = "Time"
            elif isinstance(rule, ActivationRule):
                time_label = "Round"
            else:
                time_label = {"walker": "Step", "flow": "Time", "iterate": "Iteration"}[rule.mode]
            out.update(frame_kind=run.kind, states=list(run.states), time_label=time_label,
                       event_driven=isinstance(rule, CompartmentalRule),
                       stop_reason=run.stop_reason, scalars=_clean(run.scalars()),
                       series_labels=list(run.states) if run.states else ["min", "max", "std", "sum"])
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
                        job.history.append(_series_row(run, first))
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
                        job.history.append(_series_row(run, f))
                        return _frame_json(f)
                    part = run.step()
                    if part is None:
                        return None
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
                                        "stopped": job.stopped and not run.finished}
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
