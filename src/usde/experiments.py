"""Experiments: one discovery configuration, its run, its result and its provenance.

Layout under ``<data root>/experiments/<id>/``: ``experiment.json`` (the
:class:`~usde.schemas.Experiment` record), ``progress.json`` (fraction and message,
updated while running) and ``result.json`` (the :class:`~usde.schemas.DiscoveryResult`).
The SHA-256 of ``result.json`` is recorded in the experiment and checked every time
the result is read, so an edited result is detected rather than reported.
"""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from . import storage
from .datasets import DatasetStore
from .discovery.base import Cancelled, RunContext
from .discovery.catalogue import get_engine
from .schemas import (
    DiscoveryConfiguration,
    DiscoveryResult,
    Experiment,
    ExperimentProvenance,
    utcnow,
)

_PACKAGES = ("unde", "numpy", "scipy", "pandas", "pydantic", "scikit-learn", "gplearn", "sympy", "pysindy",
             "optuna", "pysr", "pyarrow")


class TamperedError(RuntimeError):
    """A stored file no longer matches the hash recorded when it was written."""


class ExperimentNotFound(KeyError):
    pass


def provenance() -> ExperimentProvenance:
    """Package versions, git commit and platform of the current process."""
    packages: dict[str, str] = {}
    for p in _PACKAGES:
        try:
            packages[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            continue
    commit: str | None = None
    try:
        repo = Path(__file__).resolve().parents[2]
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=5, check=False)
        if out.returncode == 0:
            commit = out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    return ExperimentProvenance(created=utcnow(), python=sys.version.split()[0],
                                platform=platform.platform(), packages=packages, git_commit=commit)


class ExperimentStore:
    """Create, run, read and rerun experiments."""

    def __init__(self, root: Path | None = None, datasets: DatasetStore | None = None) -> None:
        base = storage.data_root() if root is None else Path(root)
        self.base = base
        self.root = base / "experiments"
        self.root.mkdir(parents=True, exist_ok=True)
        self.datasets = datasets if datasets is not None else DatasetStore(base / "datasets")

    # ------------------------------------------------------------- records
    def _dir(self, exp_id: str) -> Path:
        storage.check_id(exp_id, "experiment id")
        return self.root / exp_id

    def get(self, exp_id: str) -> Experiment:
        path = self._dir(exp_id) / "experiment.json"
        if not path.exists():
            raise ExperimentNotFound(exp_id)
        return Experiment.model_validate(storage.read_json(path))

    def _save(self, exp: Experiment) -> None:
        storage.atomic_write_json(self._dir(exp.id) / "experiment.json", exp)

    def list(self) -> list[Experiment]:
        out = []
        for d in sorted(self.root.iterdir()):
            if (d / "experiment.json").exists() and storage.ID_PATTERN.fullmatch(d.name):
                out.append(Experiment.model_validate(storage.read_json(d / "experiment.json")))
        out.sort(key=lambda e: e.created, reverse=True)
        return out

    def create(self, config: DiscoveryConfiguration, name: str = "", rerun_of: str | None = None) -> Experiment:
        """Store a new experiment. Refuses engines that are not built and datasets that do not exist."""
        get_engine(config.engine_id)  # raises NotImplementedEngine
        version = self.datasets.resolve_version(config.dataset.dataset_id, config.dataset.version or None)
        config = config.model_copy(update={"dataset": self.datasets.ref(config.dataset.dataset_id,
                                                                          version.version)})
        exp = Experiment(id="exp-" + uuid.uuid4().hex[:12], name=name, configuration=config, created=utcnow(),
                         provenance=provenance(), rerun_of=rerun_of)
        self._dir(exp.id).mkdir(parents=True, exist_ok=False)
        self._save(exp)
        self.write_progress(exp.id, 0.0, "created")
        return exp

    # ------------------------------------------------------------ progress
    def write_progress(self, exp_id: str, fraction: float, message: str) -> None:
        storage.atomic_write_json(self._dir(exp_id) / "progress.json",
                                  {"fraction": round(float(fraction), 4), "message": message, "time": utcnow()})

    def progress(self, exp_id: str) -> dict[str, Any]:
        path = self._dir(exp_id) / "progress.json"
        if not path.exists():
            return {"fraction": 0.0, "message": "", "time": None}
        data: dict[str, Any] = storage.read_json(path)
        return data

    # ----------------------------------------------------------------- run
    def mark(self, exp_id: str, status: str, error: str | None = None) -> Experiment:
        exp = self.get(exp_id)
        update: dict[str, Any] = {"status": status, "error": error}
        if status in ("succeeded", "failed", "cancelled"):
            update["finished"] = utcnow()
        exp = exp.model_copy(update=update)
        self._save(exp)
        return exp

    def execute(self, exp_id: str, ctx: RunContext | None = None) -> Experiment:
        """Run the experiment in this process and store its result (or its failure)."""
        exp = self.get(exp_id)
        if exp.status != "created":
            raise ValueError(f"experiment {exp_id} has already been run (status {exp.status})")
        exp = exp.model_copy(update={"status": "running", "started": utcnow()})
        self._save(exp)
        last = [0.0]

        def progress(f: float, m: str) -> None:
            now = time.monotonic()
            if now - last[0] > 0.2 or f >= 1.0:
                last[0] = now
                self.write_progress(exp_id, f, m)

        base = ctx or RunContext()

        def both(f: float, m: str) -> None:
            progress(f, m)
            base.progress(f, m)

        run_ctx = RunContext(progress=both,
                             cancelled=base.cancelled,
                             deadline=base.deadline if base.deadline is not None
                             else time.monotonic() + exp.configuration.time_limit_s,
                             data_root=base.data_root or self.base)
        try:
            cfg = exp.configuration
            data = self.datasets.load(cfg.dataset.dataset_id, cfg.dataset.version)
            engine = get_engine(cfg.engine_id)
            compat = engine.check_compatibility(data, cfg)
            if not compat.compatible:
                raise ValueError("the data are not compatible with this engine: " + "; ".join(compat.reasons))
            result = engine.run(data, cfg, run_ctx)
        except Cancelled as e:
            self.write_progress(exp_id, last[0], str(e))
            return self.mark(exp_id, "cancelled", str(e))
        except Exception as e:  # recorded, not swallowed: the error text is kept with the experiment
            tb = traceback.format_exception_only(type(e), e)
            self.write_progress(exp_id, 1.0, "failed")
            return self.mark(exp_id, "failed", "".join(tb).strip()[-2000:])
        digest = storage.atomic_write_json(self._dir(exp_id) / "result.json", result)
        self.write_progress(exp_id, 1.0, "finished")
        exp = self.get(exp_id).model_copy(update={"status": "succeeded", "finished": utcnow(),
                                                  "result_sha256": digest, "error": None})
        self._save(exp)
        return exp

    def result(self, exp_id: str) -> DiscoveryResult:
        """The stored result, after checking it against the recorded hash."""
        exp = self.get(exp_id)
        path = self._dir(exp_id) / "result.json"
        if exp.status != "succeeded" or exp.result_sha256 is None or not path.exists():
            raise ExperimentNotFound(f"experiment {exp_id} has no result (status {exp.status})")
        if storage.sha256_file(path) != exp.result_sha256:
            raise TamperedError(f"result of experiment {exp_id} does not match its recorded hash")
        return DiscoveryResult.model_validate(storage.read_json(path))

    def rerun(self, exp_id: str, ctx: RunContext | None = None) -> tuple[Experiment, dict[str, Any]]:
        """Run the same configuration again as a new experiment; return it and a comparison."""
        old = self.get(exp_id)
        new = self.create(old.configuration, name=old.name, rerun_of=old.id)
        new = self.execute(new.id, ctx)
        comparison: dict[str, Any] = {"comparable": False}
        if old.status == "succeeded" and new.status == "succeeded":
            comparison = compare_results(self.result(old.id), self.result(new.id))
        return new, comparison


def compare_results(a: DiscoveryResult, b: DiscoveryResult) -> dict[str, Any]:
    """Compare two results of the same configuration: same recommendation, same front, metric changes."""
    from .expressions import canonical, from_dict

    def rec(r: DiscoveryResult) -> str | None:
        for c in r.candidates:
            if c.id == r.recommended_id:
                return canonical(from_dict(c.expression)) + (f" [{c.lhs}]" if c.lhs else "")
        return None

    def front(r: DiscoveryResult) -> list[str]:
        return sorted(canonical(from_dict(c.expression)) for c in r.candidates if c.on_pareto_front)

    ra, rb = rec(a), rec(b)
    va = next((c.metrics.rmse_validation for c in a.candidates if c.id == a.recommended_id), None)
    vb = next((c.metrics.rmse_validation for c in b.candidates if c.id == b.recommended_id), None)
    return {
        "comparable": True,
        "same_recommendation": ra == rb,
        "recommended": [ra, rb],
        "same_front": front(a) == front(b),
        "validation_rmse": [va, vb],
        "identical_candidates": [c.model_dump(exclude={"id"}) for c in a.candidates]
        == [c.model_dump(exclude={"id"}) for c in b.candidates],
    }
