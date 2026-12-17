"""HTTP routes of USDE, mounted by ``unde.api.create_app`` at ``/api/usde``.

The router is built per application so tests can point it at a temporary data root.
Uploads are the raw request body with the file name in ``?filename=``; the size limit
is enforced while the body streams in, so an oversized upload is refused before it is
held in memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from . import storage
from .candidates import CandidateNotFound, CandidateStore
from .datasets import DatasetStore
from .discovery.catalogue import NotImplementedEngine, catalogue, get_engine
from .experiments import ExperimentNotFound, ExperimentStore, TamperedError
from .ingestion.readers import MAX_BYTES, IngestionError
from .jobs import JobManager
from .reports import render_html, render_json, render_markdown
from .schemas import DiscoveryConfiguration, ReaderConfig


class _SimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t_end: float = Field(10.0, gt=0, le=1e9)
    n_points: int = Field(201, ge=2, le=20_000)
    y0: dict[str, float | list[float]] | None = None
    params: dict[str, float | list[float]] = Field(default_factory=dict)
    #: algebraic candidates: input values, or a range for the first input
    inputs: dict[str, list[float]] | None = None
    #: network-ode candidates: a dataset holding the graph
    graph_dataset: str | None = None
    #: graph-generator candidates: the seed of the generated graph
    seed: int = Field(0, ge=0, le=2**32 - 1)


class _FromExperiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment_id: str
    candidate_id: str | None = None
    name: str = ""


class _DocumentFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(..., min_length=1, max_length=255)
    #: the file's bytes, base64-encoded
    content_base64: str


class _FromDocuments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    files: list[_DocumentFile] = Field(..., min_length=1, max_length=200)
    method: str = "terms"
    terms: list[str] = Field(default_factory=list, max_length=5000)
    window: int = Field(1, ge=1, le=10)
    min_weight: int = Field(1, ge=1, le=1_000_000)
    spacy_model: str = Field("en_core_web_sm", max_length=100)
    name: str = Field("", max_length=200)
    dataset_id: str | None = None


class _JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    configuration: DiscoveryConfiguration
    name: str = ""


def create_router(root: Path | None = None) -> APIRouter:
    """Build the ``/api/usde`` router over the data root ``root`` (default :func:`storage.data_root`)."""
    base = storage.data_root(root)
    datasets = DatasetStore(base / "datasets")
    experiments = ExperimentStore(base, datasets)
    jobs_box: dict[str, JobManager] = {}

    def jobs() -> JobManager:  # started lazily: no worker thread unless a job is submitted
        if "m" not in jobs_box:
            jobs_box["m"] = JobManager(base)
        return jobs_box["m"]

    r = APIRouter(prefix="/api/usde", tags=["usde"])

    def _404(what: str) -> HTTPException:
        return HTTPException(404, f"{what} not found")

    def _dataset(dataset_id: str) -> Any:
        try:
            return datasets.get(dataset_id)
        except (KeyError, ValueError) as e:
            raise _404(f"dataset {dataset_id!r}") from e

    # ----------------------------------------------------------- datasets
    @r.get("/datasets")
    def list_datasets() -> list[dict[str, Any]]:
        return [d.model_dump(mode="json") for d in datasets.list()]

    @r.post("/datasets")
    async def upload(request: Request, filename: str = Query(..., max_length=255),
                     name: str = Query("", max_length=200), dataset_id: str | None = Query(None),
                     time_column: str | None = Query(None), no_time_column: bool = Query(False),
                     directed: bool = Query(False), delimiter: str | None = Query(None, max_length=1),
                     sheet: str | None = Query(None, max_length=100)) -> dict[str, Any]:
        chunks: list[bytes] = []
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_BYTES:
                raise HTTPException(413, f"upload larger than {MAX_BYTES // 1024**2} MB")
            chunks.append(chunk)
        data = b"".join(chunks)
        reader = ReaderConfig(time_column=time_column, no_time_column=no_time_column, directed=directed,
                              delimiter=delimiter, sheet=sheet)
        try:
            ds, ver = datasets.import_bytes(data, filename, name=name or filename, dataset_id=dataset_id,
                                            reader=reader)
        except (IngestionError, ValueError) as e:
            raise HTTPException(422, str(e)) from e
        return {"dataset": ds.model_dump(mode="json"), "version": ver.model_dump(mode="json")}

    @r.post("/datasets/from-documents")
    async def from_documents(request: Request) -> dict[str, Any]:
        import base64
        import binascii

        from .ingestion.documents import MAX_TOTAL_BYTES, extract, import_extraction

        limit = MAX_TOTAL_BYTES * 4 // 3 + 1024 * 1024  # base64 and the JSON around it
        chunks: list[bytes] = []
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, f"documents larger than {MAX_TOTAL_BYTES // 1024**2} MB together")
            chunks.append(chunk)
        try:
            req = _FromDocuments.model_validate_json(b"".join(chunks))
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        try:
            files = [(f.name, base64.b64decode(f.content_base64, validate=True)) for f in req.files]
        except (binascii.Error, ValueError) as e:
            raise HTTPException(422, f"a file's content_base64 is not valid base64 ({e})") from e
        try:
            ext = extract(files, method=req.method, terms=req.terms, window=req.window,  # type: ignore[arg-type]
                          min_weight=req.min_weight, spacy_model=req.spacy_model)
            ds, ver = import_extraction(datasets, base, ext, name=req.name or "documents",
                                        dataset_id=req.dataset_id)
        except (IngestionError, ValueError) as e:
            raise HTTPException(422, str(e)) from e
        rec = ext.as_dict()
        return {"dataset": ds.model_dump(mode="json"), "version": ver.model_dump(mode="json"),
                "extraction": {k: rec[k] for k in ("evidence_status", "method", "settings", "files", "warnings",
                                                   "isolated_entities", "assumptions")}
                | {"n_entities": ver.data_schema.n_nodes, "n_links": ver.data_schema.n_edges,
                   "top_links": rec["edges"][:20]}}

    @r.get("/datasets/{dataset_id}/extraction")
    def get_extraction(dataset_id: str, version: str | None = None) -> dict[str, Any]:
        from .ingestion.documents import load_extraction

        _dataset(dataset_id)
        try:
            ver = datasets.resolve_version(dataset_id, version)
        except (KeyError, ValueError) as e:
            raise HTTPException(422, str(e)) from e
        rec = load_extraction(base, ver.version)
        if rec is None:
            raise HTTPException(404, f"{dataset_id} version {ver.version[:12]} was not extracted from documents")
        return rec

    @r.get("/datasets/{dataset_id}")
    def get_dataset(dataset_id: str) -> dict[str, Any]:
        out: dict[str, Any] = _dataset(dataset_id).model_dump(mode="json")
        return out

    @r.get("/datasets/{dataset_id}/preview")
    def preview(dataset_id: str, version: str | None = None, n: int = Query(20, ge=1, le=200)) -> dict[str, Any]:
        _dataset(dataset_id)
        try:
            return datasets.preview(dataset_id, version, n=n)
        except (KeyError, ValueError) as e:
            raise HTTPException(422, str(e)) from e

    @r.get("/datasets/{dataset_id}/profile")
    def profile_dataset(dataset_id: str, version: str | None = None) -> dict[str, Any]:
        from .profiling import profile

        _dataset(dataset_id)
        try:
            data = datasets.load(dataset_id, version)
        except (KeyError, ValueError) as e:
            raise HTTPException(422, str(e)) from e
        prof = profile(data, seed=0)
        out: dict[str, Any] = prof.model_dump(mode="json")
        out["markdown"] = prof.to_markdown()
        return out

    @r.get("/datasets/{dataset_id}/fingerprint")
    def fingerprint_dataset(dataset_id: str, version: str | None = None,
                            seed: int = Query(0, ge=0, le=2**31 - 1),
                            n_null: int = Query(20, ge=0, le=200)) -> dict[str, Any]:
        from .structure.store import dataset_fingerprint

        _dataset(dataset_id)
        try:
            fp, ver, cached = dataset_fingerprint(datasets, base, dataset_id, version, seed=seed, n_null=n_null)
        except (KeyError, ValueError) as e:
            raise HTTPException(422, str(e)) from e
        out: dict[str, Any] = fp.model_dump(mode="json")
        out["dataset_version"] = ver
        out["cached"] = cached
        return out

    @r.get("/datasets/{dataset_id}/generator-fits")
    def generator_fits(dataset_id: str, version: str | None = None, generators: str | None = None,
                       n_boot: int = Query(30, ge=0, le=50), seed: int = Query(0, ge=0, le=2**31 - 1)) -> dict[str, Any]:
        from .structure.store import dataset_generator_fits

        _dataset(dataset_id)
        names = [x for x in (generators or "").split(",") if x.strip()] or None
        try:
            fits, ver, cached = dataset_generator_fits(datasets, base, dataset_id, version, generators=names,
                                                       n_boot=n_boot, seed=seed)
        except (KeyError, ValueError) as e:
            raise HTTPException(422, str(e)) from e
        out: dict[str, Any] = fits.model_dump(mode="json")
        out["dataset_version"] = ver
        out["cached"] = cached
        return out

    # ---------------------------------------------------------- discovery
    @r.get("/discovery/engines")
    def engines() -> list[dict[str, Any]]:
        return [e.model_dump(mode="json") for e in catalogue()]

    @r.post("/discovery/compatibility")
    def compatibility(config: DiscoveryConfiguration) -> dict[str, Any]:
        try:
            engine = get_engine(config.engine_id)
        except NotImplementedEngine as e:
            raise HTTPException(422, str(e)) from e
        _dataset(config.dataset.dataset_id)
        try:
            data = datasets.load(config.dataset.dataset_id, config.dataset.version or None)
        except (KeyError, ValueError) as e:
            raise HTTPException(422, str(e)) from e
        out: dict[str, Any] = engine.check_compatibility(data, config).model_dump(mode="json")
        out["estimate"] = engine.estimate_resources(data, config).model_dump(mode="json")
        return out

    @r.post("/discovery/jobs")
    def submit(req: _JobRequest) -> dict[str, Any]:
        _dataset(req.configuration.dataset.dataset_id)
        try:
            exp = jobs().submit(req.configuration, name=req.name)
        except NotImplementedEngine as e:
            raise HTTPException(422, str(e)) from e
        except (KeyError, ValueError) as e:
            raise HTTPException(422, str(e)) from e
        return {"id": exp.id, "status": "queued"}

    @r.post("/model-selection/jobs")
    def submit_arena(req: _JobRequest) -> dict[str, Any]:
        """The model arena (D27) as a job; status, cancel and results as for discovery jobs."""
        cfg = req.configuration
        if cfg.engine_id != "D27" or cfg.objective.task != "model-selection":
            raise HTTPException(422, "model-selection jobs run the arena: engine_id 'D27', task 'model-selection'")
        return submit(req)

    @r.get("/discovery/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, Any]:
        try:
            if "m" in jobs_box:
                return jobs().status(job_id)
            exp = experiments.get(job_id)
            return {"id": exp.id, "status": exp.status, "progress": experiments.progress(job_id),
                    "error": exp.error, "created": exp.created, "started": exp.started,
                    "finished": exp.finished, "killed": None}
        except (ExperimentNotFound, ValueError) as e:
            raise _404(f"job {job_id!r}") from e

    @r.post("/discovery/jobs/{job_id}/cancel")
    def cancel(job_id: str) -> dict[str, Any]:
        try:
            return jobs().cancel(job_id)
        except (ExperimentNotFound, ValueError) as e:
            raise _404(f"job {job_id!r}") from e

    # -------------------------------------------------------- experiments
    @r.get("/experiments")
    def list_experiments() -> list[dict[str, Any]]:
        return [e.model_dump(mode="json") for e in experiments.list()]

    def _exp_and_result(exp_id: str) -> tuple[Any, Any]:
        try:
            exp = experiments.get(exp_id)
        except (ExperimentNotFound, ValueError) as e:
            raise _404(f"experiment {exp_id!r}") from e
        result = None
        if exp.status == "succeeded":
            try:
                result = experiments.result(exp_id)
            except TamperedError as e:
                raise HTTPException(409, str(e)) from e
        return exp, result

    @r.get("/experiments/{exp_id}")
    def get_experiment(exp_id: str) -> dict[str, Any]:
        exp, result = _exp_and_result(exp_id)
        return render_json(exp, result)

    @r.get("/experiments/{exp_id}/report", response_model=None)
    def report(exp_id: str, format: str = Query("md", pattern="^(md|html|json)$")) -> Any:
        exp, result = _exp_and_result(exp_id)
        if format == "json":
            return render_json(exp, result)
        if format == "html":
            return HTMLResponse(render_html(exp, result),
                                headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"})
        return PlainTextResponse(render_markdown(exp, result), media_type="text/markdown; charset=utf-8")

    # --------------------------------------------------------- candidates
    candidates = CandidateStore(base)

    @r.get("/candidates")
    def list_candidates() -> list[dict[str, Any]]:
        return [{**c.model_dump(mode="json"), "equations_text": c.describe()} for c in candidates.list()]

    @r.post("/candidates")
    def candidate_from_experiment(req: _FromExperiment) -> dict[str, Any]:
        try:
            c = candidates.from_experiment(experiments, req.experiment_id, req.candidate_id, req.name)
        except (ExperimentNotFound, CandidateNotFound, ValueError) as e:
            raise HTTPException(422, str(e)) from e
        return {**c.model_dump(mode="json"), "equations_text": c.describe()}

    @r.get("/candidates/{cand_id}")
    def get_candidate(cand_id: str) -> dict[str, Any]:
        try:
            c = candidates.get(cand_id)
        except (CandidateNotFound, ValueError) as e:
            raise _404(f"candidate {cand_id!r}") from e
        return {**c.model_dump(mode="json"), "equations_text": c.describe()}

    @r.post("/candidates/{cand_id}/simulate")
    def simulate(cand_id: str, req: _SimulateRequest) -> dict[str, Any]:
        import numpy as np

        from .simulation.candidate import simulate_candidate

        try:
            c = candidates.get(cand_id)
        except (CandidateNotFound, ValueError) as e:
            raise _404(f"candidate {cand_id!r}") from e
        if c.kind in ("graph-generator", "growth-rule"):
            from .simulation.candidate import simulate_generator

            try:
                return simulate_generator(c, seed=req.seed)
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
        try:
            graph = None
            if c.kind == "network-ode":
                if not req.graph_dataset:
                    raise ValueError("a network-ode candidate needs graph_dataset")
                loaded = datasets.load(req.graph_dataset)
                if loaded.graph is None:
                    raise ValueError(f"dataset {req.graph_dataset!r} is not a network")
                graph = loaded.graph
            if c.kind == "algebraic":
                vals = {k: np.asarray(v, np.float64) for k, v in (req.inputs or {}).items()}
                n = len(next(iter(vals.values()))) if vals else req.n_points
                t = np.arange(n, dtype=np.float64)
                tr = simulate_candidate(c, t, params=req.params, inputs=vals)
            else:
                t = np.linspace(0.0, req.t_end, req.n_points)
                tr = simulate_candidate(c, t, y0=req.y0, params=req.params, graph=graph)
        except (ValueError, KeyError) as e:
            raise HTTPException(422, str(e)) from e

        def clean(a: Any) -> Any:
            arr = np.asarray(a, np.float64)
            return np.where(np.isfinite(arr), arr, np.nan).tolist()

        series = {k: [None if x != x else x for x in clean(v)] if np.ndim(v) == 1
                  else [[None if x != x else x for x in row] for row in clean(v)] for k, v in tr.series.items()}
        return {"candidate": c.id, "label": c.label, "kind": c.kind, "t": tr.t.tolist(), "series": series,
                "success": tr.success, "message": tr.message, "provenance": tr.provenance}

    return r
