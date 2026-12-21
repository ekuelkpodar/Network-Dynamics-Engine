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
               "network-reconstruction", "network-dynamics", "compatibility", "structure-selection", "growth-rule-discovery", "laplacian-rg", "temporal-network", "higher-order-network", "hidden-node",
               "simulation-based-inference", "network-and-dynamics"]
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
    #: time interval in which the edge holds (D17 temporal networks); ``None`` for a static network (D15)
    t_from: Num = None
    t_to: Num = None


class InferredHyperedge(Record):
    """A three-body interaction inferred from node time series (D18), kept apart from observed edges.

    ``nodes`` are the three nodes. With ``target`` set the hyperedge is directed: the
    coefficient of ``h(x_target, x_j, x_k)`` in the equation of ``target``, the other two
    nodes acting jointly; with ``target = None`` it is a triangle, the three directed terms
    averaged. ``evidence_status`` is always ``"inferred"``.
    """

    nodes: list[str]
    target: str | None = None
    score: Num = None
    weight: Num = None
    evidence_status: EdgeEvidenceStatus = "inferred"
    method: str
    assumptions: list[str] = Field(default_factory=list)


class InferredHiddenSource(Record):
    """Evidence for something unobserved acting on observed nodes (D20), kept apart from any graph.

    A source is a latent signal shared by the observed nodes it drives. ``kind`` is
    ``"network"`` when it drives two or more observed nodes (a hidden node coupled to
    them) and ``"local"`` when it drives one (a hidden state of that node or a hidden
    neighbour of it alone: the data do not tell them apart). Several hidden nodes with the
    same observed neighbours appear as one source. ``loadings`` are per driven node, in
    the units of the standardised residuals; ``p_value`` is the parallel-analysis p-value
    of the source. ``evidence_status`` is always ``"inferred"``.
    """

    id: str
    kind: Literal["network", "local"]
    driven_nodes: list[str]
    loadings: dict[str, float] = Field(default_factory=dict)
    explained: Num = None
    p_value: Num = None
    evidence_status: EdgeEvidenceStatus = "inferred"
    method: str
    assumptions: list[str] = Field(default_factory=list)


# ------------------------------------------------------------ structure fingerprint

#: version of the structure-fingerprint definition; bump when a pattern's meaning changes
FINGERPRINT_VERSION = 1

TailAlternative = Literal["lognormal", "exponential", "truncated_power_law"]


class TailComparison(Record):
    """A likelihood-ratio test of the power-law tail against one alternative, on the same tail.

    ``loglik_ratio`` is positive when the power law fits better. For non-nested alternatives
    (lognormal, exponential) ``p_value`` is Vuong's two-sided test; for the nested truncated
    power law it is the chi-squared test with one degree of freedom (Clauset et al. 2009,
    Appendix C). ``favours`` is ``"neither"`` when ``p_value >= 0.1``.
    """

    alternative: TailAlternative
    loglik_ratio: Num = None
    p_value: Num = None
    nested: bool = False
    params: dict[str, Num] = Field(default_factory=dict)
    favours: str = "neither"


class DegreeTail(Record):
    """The degree distribution and a tested power-law fit of its tail (never a log-log slope)."""

    degree: Literal["total", "in", "out"] = "total"
    n: int
    mean: Num = None
    sd: Num = None
    cv: Num = None
    max: Num = None
    quantiles: dict[str, Num] = Field(default_factory=dict)
    alpha: Num = None
    alpha_se: Num = None
    xmin: Num = None
    n_tail: int = 0
    ks: Num = None
    #: semi-parametric bootstrap goodness-of-fit p-value (Clauset et al. Sec. 4.1); small rules it out
    p_value: Num = None
    n_boot: int = 0
    comparisons: list[TailComparison] = Field(default_factory=list)
    verdict: str = "inconclusive"
    verdict_rule: str = ""
    cannot_assess: list[str] = Field(default_factory=list)


class SignificanceProfile(Record):
    """Subgraph counts against a degree-preserving null: Z-scores and their unit-norm profile."""

    kind: Literal["directed-triads", "undirected-3", "undirected-4"]
    classes: list[str]
    counts: list[Num]
    null_mean: list[Num]
    null_sd: list[Num]
    #: (count - null mean) / null sd; null when the null sd is 0
    z: list[Num]
    #: z divided by its Euclidean norm over the defined entries (Milo et al. 2004); null where z is
    sp: list[Num]
    n_null: int
    swaps_per_edge: float
    seed: int
    null_model: str = "degree-preserving rewiring"


class HeatTrace(Record):
    """NetLSD heat-trace signature h_t = sum_j exp(-t lambda_j) of the normalized Laplacian."""

    times: list[float]
    trace: list[Num]
    #: h_t divided by the empty graph's trace (paper, Sec. 4.3); see usde.structure.netlsd
    normalised_empty: list[Num]
    normalised_complete: list[Num]
    method: str
    k: int | None = None
    n_zero_deflated: int = 0


class StructureFingerprint(Record):
    """A versioned set of structural patterns of one graph, computed by usde.structure."""

    fingerprint_version: int = FINGERPRINT_VERSION
    graph_hash: str
    n_nodes: int
    n_edges: int
    directed: bool
    weighted: bool
    seed: int
    settings: dict[str, Any] = Field(default_factory=dict)
    degree: DegreeTail | None = None
    in_degree: DegreeTail | None = None
    out_degree: DegreeTail | None = None
    significance: list[SignificanceProfile] = Field(default_factory=list)
    heat_trace: HeatTrace | None = None
    spectral_radius: Num = None
    #: lambda_1 - lambda_2 of the adjacency matrix (undirected view)
    spectral_gap: Num = None
    #: second-smallest eigenvalue of the combinatorial Laplacian (undirected view); 0 if disconnected
    algebraic_connectivity: Num = None
    #: degree k -> mean local clustering of the nodes of degree k (k >= 2)
    clustering_spectrum: dict[str, Num] = Field(default_factory=dict)
    average_clustering: Num = None
    transitivity: Num = None
    degree_assortativity: Num = None
    #: coreness -> number of nodes
    kcore_histogram: dict[str, int] = Field(default_factory=dict)
    max_core: int = 0
    #: degree percentile (p50 ... p99) -> threshold k, rich-club coefficient phi(k) of the nodes of degree > k,
    #: its mean over the rewired nulls and the ratio rho(k) = phi / null phi (Colizza et al. 2006)
    rich_club: dict[str, dict[str, Num]] = Field(default_factory=dict)
    mean_shortest_path: Num = None
    diameter_lower_bound: Num = None
    paths_exact: bool = False
    path_sources: int = 0
    largest_component: int = 0
    n_components: int = 0
    modularity: Num = None
    n_communities: int = 0
    seconds: dict[str, float] = Field(default_factory=dict)
    warnings: list[DiscoveryWarning] = Field(default_factory=list)
    cannot_assess: list[str] = Field(default_factory=list)
    not_run: list[str] = Field(default_factory=list)
    method: dict[str, str] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)


# ------------------------------------------------------------ generator fits (WP-S2)

GeneratorName = Literal["erdos_renyi", "barabasi_albert", "watts_strogatz", "random_regular",
                        "power_law_configuration_es", "stochastic_block_model", "directed_random"]


class FittedParameter(Record):
    """One fitted generator argument with its parametric-bootstrap uncertainty."""

    name: str
    kind: Literal["integer", "real", "matrix", "vector"]
    #: a number, or a list (block sizes) or list of lists (block densities)
    value: Any
    se: Num = None
    ci_low: Num = None
    ci_high: Num = None
    #: mean bootstrap refit minus the fitted value
    bias: Num = None
    #: integer parameters: share of bootstrap refits equal to the fitted value
    recovery_share: Num = None


class GeneratorFit(Record):
    """Parameters of one generator fitted to an observed graph (a candidate, never a UNDE model)."""

    generator: GeneratorName
    status: Literal["fitted", "not-applicable"]
    reason: str = ""
    params: list[FittedParameter] = Field(default_factory=list)
    #: {"generator", "args", "seed"}: rebuilt by usde.structure.generators.build_from_spec
    spec: dict[str, Any] = Field(default_factory=dict)
    loglik: Num = None
    #: stochastic block model: the fitted block of each node
    labels: list[int] | None = None
    n_boot: int = 0
    seed: int = 0
    graph_hash: str = ""
    n_nodes: int = 0
    n_edges: int = 0
    method: str = ""
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[DiscoveryWarning] = Field(default_factory=list)
    evidence_status: EvidenceStatus = "candidate"
    seconds: float = 0.0


class GeneratorFits(Record):
    """All generator fits of one graph (the cached unit of the API and CLI)."""

    graph_hash: str
    seed: int
    n_boot: int
    fits: list[GeneratorFit]


class GeneratorEnsemble(Record):
    """Fingerprints of graphs simulated from a fitted generator, and the observed graph against them."""

    fit_spec: dict[str, Any]
    n_members: int
    seed: int
    fingerprint_settings: dict[str, Any] = Field(default_factory=dict)
    #: the pattern vector of each member
    members: list[dict[str, float]] = Field(default_factory=list)
    mean: dict[str, Num] = Field(default_factory=dict)
    spread: dict[str, Num] = Field(default_factory=dict)
    #: pattern -> {"2.5": q, "50": q, "97.5": q}
    quantiles: dict[str, dict[str, Num]] = Field(default_factory=dict)
    #: share of members with a value below the observed one (ties count half), per pattern
    observed_percentile: dict[str, Num] = Field(default_factory=dict)
    distance: Num = None
    warnings: list[DiscoveryWarning] = Field(default_factory=list)
    seconds: float = 0.0
