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
from pydantic import BaseModel, ConfigDict

from . import storage
from .datasets import DatasetStore
from .discovery.catalogue import NotImplementedEngine, catalogue, get_engine
from .experiments import ExperimentNotFound, ExperimentStore, TamperedError
from .ingestion.readers import MAX_BYTES, IngestionError
from .jobs import JobManager
from .reports import render_html, render_json, render_markdown
from .schemas import DiscoveryConfiguration, ReaderConfig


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

    return r
