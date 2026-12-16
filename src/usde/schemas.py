"""Typed records for USDE: datasets, discovery configurations, results and experiments.

Every record is a Pydantic model with a ``schema_version`` and ``extra="forbid"``, so
that a stored file written by another version, or edited by hand, fails loudly instead
of being half-read. Floats that may be undefined (a metric on an empty split, an
interval that could not be computed) use :data:`Num`: NaN and infinities are stored
as ``null``, because JSON has no representation for them.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

SCHEMA_VERSION = 1


def _finite_or_none(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return float(v)
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v  # let pydantic report the type error
    return f if math.isfinite(f) else None


#: a float that is stored as null when it is not finite
Num = Annotated[float | None, BeforeValidator(_finite_or_none)]


def utcnow() -> str:
    """The current time as an ISO 8601 string in UTC, to the second."""
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class Record(BaseModel):
    """Base of every stored USDE record."""

    model_config = ConfigDict(extra="forbid")
    schema_version: int = SCHEMA_VERSION


# ----------------------------------------------------------------------- data

VariableType = Literal["numeric", "integer", "boolean", "categorical", "datetime", "text"]
VariableRole = Literal["time", "state", "input", "target", "id", "other"]
DataKind = Literal["table", "time-series", "network", "array"]


class Variable(Record):
    name: str
    dtype: VariableType
    unit: str | None = None
    role: VariableRole | None = None
    description: str = ""


class DataSchema(Record):
    kind: DataKind
    variables: list[Variable] = Field(default_factory=list)
    time_column: str | None = None
    n_rows: int = 0
    n_nodes: int | None = None
    n_edges: int | None = None
    directed: bool | None = None
    notes: list[str] = Field(default_factory=list)


class ReaderConfig(Record):
    """How to read uploaded bytes. ``None`` fields are inferred."""

    format: str | None = None
    delimiter: str | None = None
    sheet: str | None = None
    has_header: bool = True
    time_column: str | None = None
    #: turn off time-column auto-detection
    no_time_column: bool = False
    #: for edge lists: treat links as directed
    directed: bool = False
    #: for npz archives: which array to read (default: the only one, or the first)
    array_name: str | None = None


class DatasetVersion(Record):
    version: str  # SHA-256 of the uploaded bytes
    created: str
    filename: str
    format: str
    size_bytes: int
    reader: ReaderConfig
    data_schema: DataSchema


class Dataset(Record):
    id: str
    name: str
    description: str = ""
    created: str
    #: units of named variables; metadata, not part of a version
    units: dict[str, str] = Field(default_factory=dict)
    #: free-text provenance (source, licence, who collected it); metadata, not part of a version
    provenance: dict[str, str] = Field(default_factory=dict)
    versions: list[DatasetVersion] = Field(default_factory=list)


class DatasetRef(Record):
    dataset_id: str
    #: full SHA-256 or a unique prefix; empty means the latest version (resolved when an
    #: experiment is created, so a stored experiment always names a full version)
    version: str = ""


# ------------------------------------------------------------------- engines

EngineStatus = Literal["implemented", "experimental", "proposed", "blocked", "deprecated"]


class DiscoveryEngineSpec(Record):
    id: str
    name: str
    #: the real package this capability belongs to (see docs/DISCOVERY_ENGINES.md)
    package: str
    status: EngineStatus
    summary: str
    data_kinds: list[DataKind] = Field(default_factory=list)
    backends: list[str] = Field(default_factory=list)
    options: dict[str, str] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    status_reason: str = ""


class Compatibility(Record):
    engine_id: str
    compatible: bool
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ResourceEstimate(Record):
    seconds: float
    memory_mb: float
    notes: list[str] = Field(default_factory=list)


Task = Literal["symbolic-regression", "dynamics", "calibration", "model-selection", "network",
               "network-reconstruction", "network-dynamics", "compatibility"]
SplitKind = Literal["random", "blocked", "extrapolate"]


class DiscoveryObjective(Record):
    task: Task
    target: str | None = None
    inputs: list[str] = Field(default_factory=list)
    #: for dynamics: the time column and the state columns
    time_column: str | None = None
    states: list[str] = Field(default_factory=list)


class DiscoveryConfiguration(Record):
    engine_id: str
    dataset: DatasetRef
    objective: DiscoveryObjective
    backends: list[str] = Field(default_factory=list)
    split: SplitKind = "random"
    #: for ``split="extrapolate"``: the input whose top 20 % forms the test set
    split_variable: str | None = None
    seed: int = 0
    time_limit_s: float = 300.0
    options: dict[str, Any] = Field(default_factory=dict)


# ------------------------------------------------------------------- results


class Metrics(Record):
    rmse_train: Num = None
    rmse_validation: Num = None
    rmse_test: Num = None
    r2_validation: Num = None
    r2_test: Num = None
    nrmse_validation: Num = None
    n_train: int = 0
    n_validation: int = 0
    n_test: int = 0
    #: metrics that only some engines report (trajectory error, invariant statistics, ...)
    extra: dict[str, Num] = Field(default_factory=dict)


class ParameterEstimate(Record):
    name: str
    value: Num
    low: Num = None
    high: Num = None
    fixed: bool = False
    #: how the interval was obtained ("bootstrap", "profile", ...)
    method: str = ""


class ResidualDiagnostics(Record):
    shapiro_p: Num = None
    lag1_autocorrelation: Num = None
    heteroscedasticity_rho: Num = None
    heteroscedasticity_p: Num = None
    notes: list[str] = Field(default_factory=list)


EvidenceStatus = Literal["candidate"]


class CandidateEquation(Record):
    id: str
    #: the expression as validated JSON (see usde.expressions.to_dict)
    expression: dict[str, Any]
    infix: str
    latex: str
    #: for dynamics: the state whose derivative this is
    lhs: str | None = None
    complexity: int
    n_constants: int
    parameters: list[ParameterEstimate] = Field(default_factory=list)
    metrics: Metrics = Field(default_factory=Metrics)
    backend: str
    on_pareto_front: bool = False
    recommended: bool = False
    #: share of bootstrap resamples in which this structure was the recommendation
    selection_rate: Num = None
    residuals: ResidualDiagnostics | None = None
    units_consistent: bool | None = None
    units_note: str = ""
    evidence_status: EvidenceStatus = "candidate"


class BackendRun(Record):
    backend: str
    status: Literal["ok", "failed", "unavailable", "skipped", "cancelled"]
    seconds: float = 0.0
    n_candidates: int = 0
    message: str = ""


class DiscoveryWarning(Record):
    code: str
    message: str
    severity: Literal["info", "warning", "serious"] = "warning"


class DiscoveryResult(Record):
    engine_id: str
    configuration: DiscoveryConfiguration
    candidates: list[CandidateEquation] = Field(default_factory=list)
    recommended_id: str | None = None
    ranking_rule: str = ""
    backends: list[BackendRun] = Field(default_factory=list)
    warnings: list[DiscoveryWarning] = Field(default_factory=list)
    split_summary: dict[str, Any] = Field(default_factory=dict)
    extrapolation: dict[str, Any] = Field(default_factory=dict)
    #: engine-specific structured output (candidate models, profiles, ...)
    details: dict[str, Any] = Field(default_factory=dict)
    created: str = Field(default_factory=utcnow)


# --------------------------------------------------------------- experiments

ExperimentStatus = Literal["created", "running", "succeeded", "failed", "cancelled"]


class ExperimentProvenance(Record):
    created: str
    python: str
    platform: str
    packages: dict[str, str] = Field(default_factory=dict)
    git_commit: str | None = None


class Experiment(Record):
    id: str
    name: str = ""
    configuration: DiscoveryConfiguration
    status: ExperimentStatus = "created"
    created: str
    started: str | None = None
    finished: str | None = None
    #: SHA-256 of result.json, checked whenever the result is read
    result_sha256: str | None = None
    error: str | None = None
    provenance: ExperimentProvenance | None = None
    rerun_of: str | None = None


# ------------------------------------------------------------ network inference

EdgeEvidenceStatus = Literal["inferred"]


class InferredEdge(Record):
    """A link inferred from node time series (D15), kept apart from observed edges.

    An inferred edge is a *statement about data under assumptions*, never an observed
    link: ``evidence_status`` is always ``"inferred"`` and ``assumptions`` lists what the
    inference took for granted (the dynamics form, full observation, additive pairwise
    coupling, ...). ``source`` influences ``target``: the edge is the coefficient of
    ``g(x_target, x_source)`` in the equation of ``target``.
    """

    source: str
    target: str
    #: ranking statistic (higher means stronger evidence); see the engine's docs for its definition
    score: Num = None
    #: estimated coupling weight (the regression coefficient of the coupling column)
    weight: Num = None
    directed: bool = True
    evidence_status: EdgeEvidenceStatus = "inferred"
    method: str
    assumptions: list[str] = Field(default_factory=list)
