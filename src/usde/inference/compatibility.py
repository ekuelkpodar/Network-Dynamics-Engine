"""D21 AutoUNDE model compatibility: which verified UNDE models (and USDE reference systems and stored
candidates) could describe these data, and why not.

Compatibility is a **filter, not evidence of fit**: a compatible model is one whose
recorded properties do not contradict the data's form. Whether it fits is for
calibration (D22) to decide. The rules use only recorded fields — the UNDE registry
row (``time``, ``state_type``, ``randomness``, ``family``, ``domains``,
``claimed_substrates``, ``key_parameters``), the UNDE ``ModelSpec`` (``params``,
``substrates``) — and the data profile (time column, numeric series, their signs and
types, whether a graph dataset is available). No registry row is changed.

Rules, applied in order; the first that fails is the reason a model is not compatible:

* **R1 time** — the model evolves in time (registry ``time`` is Continuous, Discrete or
  Event-driven) and the data have a time column. Static models, and algebraic
  candidates, have no trajectory to compare with a series.
* **R2 series** — the data have at least one numeric column besides the time column.
* **R3 values** — for count-like state types (Binary, Multi-state, Count, Categorical,
  Event) the observable aggregates are numbers or fractions of nodes or events, so
  every series must be non-negative. Continuous, Position and Mixed states may take
  any real value.
* **R4 substrate** — a model whose ``ModelSpec.substrates`` include ``none`` runs
  without a network; one that includes ``static`` runs on a static graph (if no graph
  dataset is given, a graph generator fitted by D16 (option ``graph_candidate``) can stand
  in for it, stated as "a generator fit, not the observed network"; otherwise only a
  mean-field or graph-family assumption is possible); a model that needs only
  multilayer, temporal, adaptive or higher-order substrates is not compatible (USDE
  reads static graphs only). A network-ode candidate needs a graph dataset.

Only UNDE models that are implemented and verified — those with a ``ModelSpec`` in
``unde.models.catalogue.SPECS`` — are considered.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from .. import storage
from ..candidates import CandidateModel, CandidateStore
from ..datasets import DatasetStore
from ..discovery.base import RunContext
from ..expressions import Var, to_dict
from ..ingestion.readers import LoadedData
from ..profiling import DataProfile
from ..profiling import profile as profile_data
from ..schemas import (
    CandidateEquation,
    Compatibility,
    DataSchema,
    DiscoveryConfiguration,
    DiscoveryEngineSpec,
    DiscoveryResult,
    DiscoveryWarning,
    Record,
    ResourceEstimate,
)

EntryKind = Literal["unde", "reference", "candidate"]

COUNT_LIKE = ("Binary", "Multi-state", "Count", "Categorical", "Event")
TIMED = ("Continuous", "Discrete", "Event-driven")
#: reference systems D22 can calibrate, with their state type (population fractions)
REFERENCE_SYSTEMS: dict[str, str] = {"km-sir": "Multi-state", "km-seir": "Multi-state"}
#: UNDE models D22 can calibrate
CALIBRATABLE_UNDE = ("PM-003", "PM-005")

RULES: list[str] = [
    "R1 time: the model evolves in time (registry time Continuous, Discrete or Event-driven) and the data have a "
    "time column; static models and algebraic candidates have no trajectory to compare.",
    "R2 series: the data have at least one numeric column besides the time column.",
    "R3 values: count-like state types (Binary, Multi-state, Count, Categorical, Event) aggregate to numbers or "
    "fractions of nodes or events, so every series must be non-negative; Continuous, Position and Mixed states may "
    "take any real value.",
    "R4 substrate: ModelSpec.substrates containing 'none' run without a network; 'static' runs on a static graph "
    "(without a graph dataset, a D16 fitted generator given as graph_candidate stands in for it, else only a "
    "mean-field or graph-family assumption is possible); models needing only "
    "multilayer, temporal, adaptive or higher-order substrates are not compatible (USDE reads static graphs only); "
    "a network-ode candidate needs a graph.",
]
RANKING_RULE = (
    "Compatible entries are ordered by: (1) D22 can calibrate it now (UNDE PM-003/PM-005, reference systems km-sir "
    "and km-seir, ode candidates) before those it cannot; (2) the data's values match the model's state type "
    "(non-negative integer-valued or fraction data with a count-like state type, or real-valued data with a "
    "continuous state type) before a mismatch; (3) kind (UNDE, reference, candidate); (4) id. The order is a "
    "convenience, not a measure of fit: compatibility is a filter and calibration decides.")
NOTE = ("Compatibility is a filter, not evidence of fit: 'compatible' means the recorded properties of the model do "
        "not contradict the form of the data. Calibration (D22) decides whether a model fits.")


class DataFeatures(Record):
    """What the rules read from the data profile and schema."""

    kind: str
    time_column: str | None = None
    series: list[str] = Field(default_factory=list)
    negative: list[str] = Field(default_factory=list)
    integer_valued: bool = False
    fractions: bool = False
    graph_available: bool = False
    #: a D16 graph-generator candidate standing in for an observed graph
    fitted_graph: str | None = None


class CompatibilityEntry(Record):
    kind: EntryKind
    id: str
    name: str
    compatible: bool
    #: the rules that passed, with what they checked
    reasons: list[str] = Field(default_factory=list)
    #: the first rule that failed (empty when compatible)
    failed_rule: str = ""
    notes: list[str] = Field(default_factory=list)
    calibratable: bool = False
    #: recorded fields used (registry row and spec summary), for the report
    recorded: dict[str, Any] = Field(default_factory=dict)
    rank: int | None = None


class CompatibilityReport(Record):
    data: DataFeatures
    rules: list[str] = Field(default_factory=lambda: list(RULES))
    ranking_rule: str = RANKING_RULE
    note: str = NOTE
    entries: list[CompatibilityEntry] = Field(default_factory=list)

    def compatible(self) -> list[CompatibilityEntry]:
        """Compatible entries in rank order."""
        return sorted((e for e in self.entries if e.compatible), key=lambda e: e.rank or 0)

    def entry(self, entry_id: str) -> CompatibilityEntry:
        for e in self.entries:
            if e.id == entry_id:
                return e
        raise KeyError(entry_id)


def data_features(profile: DataProfile, schema: DataSchema, *, graph_available: bool = False,
                  fitted_graph: str | None = None) -> DataFeatures:
    """The data properties the rules use (from the profile and schema only)."""
    tcol = schema.time_column or (profile.time.column if profile.time is not None else None)
    ids = {v.name for v in schema.variables if v.role == "id"}
    series: list[str] = []
    negative: list[str] = []
    integer = True
    fractions = True
    for c in profile.columns:
        if c.name == tcol or c.name in ids or c.dtype not in ("numeric", "integer"):
            continue
        series.append(c.name)
        if c.min is not None and c.min < 0:
            negative.append(c.name)
        if c.dtype != "integer":
            integer = False
        if c.max is None or c.max > 1.0 or c.min is None or c.min < 0:
            fractions = False
    return DataFeatures(kind=profile.kind, time_column=tcol, series=series, negative=negative,
                        integer_valued=bool(series) and integer, fractions=bool(series) and fractions,
                        graph_available=graph_available or profile.kind == "network", fitted_graph=fitted_graph)


def _r1(time_kind: str, d: DataFeatures) -> tuple[bool, str]:
    if time_kind not in TIMED:
        return False, f"R1 time: the model has no time evolution (registry time = {time_kind})"
    if d.time_column is None:
        return False, (f"R1 time: the data have no time column, and the model ({time_kind} time) describes a "
                       "trajectory in time")
    return True, f"R1 time: {time_kind} time; the data have the time column {d.time_column!r}"


def _r2(d: DataFeatures) -> tuple[bool, str]:
    if not d.series:
        return False, "R2 series: the data have no numeric column besides the time column"
    return True, f"R2 series: {len(d.series)} numeric series ({', '.join(d.series[:5])}{'...' if len(d.series) > 5 else ''})"


def _r3(state_type: str, d: DataFeatures) -> tuple[bool, str]:
    if state_type in COUNT_LIKE:
        if d.negative:
            return False, (f"R3 values: state type {state_type} aggregates to counts or fractions, but "
                           f"{', '.join(d.negative)} take negative values")
        return True, f"R3 values: state type {state_type}; every series is non-negative"
    return True, f"R3 values: state type {state_type} allows any real values"


def _r4(substrates: Sequence[str], d: DataFeatures) -> tuple[bool, str, list[str]]:
    subs = set(substrates)
    if "none" in subs:
        return True, "R4 substrate: runs without a network", []
    if "static" in subs:
        if d.graph_available:
            return True, "R4 substrate: runs on a static graph; a graph dataset is available", []
        if d.fitted_graph:
            return True, (f"R4 substrate: runs on a static graph; fitted graph from candidate {d.fitted_graph} "
                          "(a generator fit, not the observed network)"), [
                f"D22 and D24 can run it on draws from the fitted generator (network fitted:{d.fitted_graph}); the "
                "parameters are then conditional on that fit, and the network is not identified"]
        return True, "R4 substrate: runs on a static graph", [
            "no graph dataset given: D22 can only assume a network (mean-field or a graph family); the network "
            "would not be identified"]
    return False, (f"R4 substrate: needs a {', '.join(sorted(subs))} substrate; USDE reads static graphs only"), []


def _matches(state_type: str, d: DataFeatures) -> bool:
    count_data = not d.negative and (d.integer_valued or d.fractions)
    return (state_type in COUNT_LIKE) == count_data


def compatibility(profile: DataProfile, schema: DataSchema, registry: Any = None, specs: Sequence[Any] | None = None,
                  *, graph_available: bool = False, fitted_graph: str | None = None,
                  candidates: Sequence[CandidateModel] = ()) -> CompatibilityReport:
    """Decide, for every verified UNDE model, reference system and stored candidate, whether it is compatible.

    ``registry`` defaults to ``unde.load_registry()`` and ``specs`` to
    ``unde.models.catalogue.SPECS``; both are only read.
    """
    if registry is None:
        import unde

        registry = unde.load_registry()
    if specs is None:
        from unde.models.catalogue import SPECS

        specs = SPECS
    d = data_features(profile, schema, graph_available=graph_available, fitted_graph=fitted_graph)
    rows = {r.id: r for r in registry.models}
    entries: list[CompatibilityEntry] = []
    match: dict[str, bool] = {}
    for spec in specs:
        row = rows.get(spec.id)
        if row is None:
            continue
        recorded = {"family": row.family, "time": row.time, "state_type": row.state_type,
                    "randomness": row.randomness, "domains": list(row.domains),
                    "claimed_substrates": list(row.claimed_substrates), "key_parameters": row.key_parameters,
                    "spec_substrates": list(spec.substrates), "spec_params": [p.name for p in spec.params]}
        reasons: list[str] = []
        notes: list[str] = []
        failed = ""
        for ok, text in (_r1(row.time, d), _r2(d), _r3(row.state_type, d)):
            if not ok:
                failed = text
                break
            reasons.append(text)
        if not failed:
            ok, text, extra = _r4(spec.substrates, d)
            if ok:
                reasons.append(text)
                notes += extra
            else:
                failed = text
        calib = spec.id in CALIBRATABLE_UNDE
        if row.randomness == "Stochastic":
            notes.append("stochastic model: D22 compares the data with the mean of seeded realisations")
            if calib:
                notes.append("D24 gives a posterior from single seeded realisations (simulation-based inference)")
        notes.append("D22 can calibrate it" if calib else "D22 cannot calibrate it yet")
        match[spec.id] = _matches(row.state_type, d)
        entries.append(CompatibilityEntry(kind="unde", id=spec.id, name=spec.name, compatible=not failed,
                                          reasons=reasons, failed_rule=failed,
                                          notes=notes, calibratable=calib, recorded=recorded))
    from ..reference import systems as ref

    for rid, state_type in REFERENCE_SYSTEMS.items():
        sysm = ref.get(rid)
        reasons, failed = [], ""
        for ok, text in (_r1("Continuous", d), _r2(d), _r3(state_type, d)):
            if not ok:
                failed = text
                break
            reasons.append(text)
        if not failed:
            reasons.append("R4 substrate: well-mixed ODE, no network")
        match[rid] = _matches(state_type, d)
        entries.append(CompatibilityEntry(
            kind="reference", id=rid, name=sysm.name, compatible=not failed, reasons=reasons, failed_rule=failed,
            notes=["USDE reference system (not a UNDE model); states are population fractions",
                   "D22 can calibrate it"], calibratable=True,
            recorded={"time": "Continuous", "state_type": state_type, "states": list(sysm.states),
                      "params": list(sysm.params)}))
    for c in candidates:
        reasons, failed = [], ""
        notes = ["candidate (not a verified UNDE model)"]
        if c.kind == "algebraic":
            failed = "R1 time: an algebraic candidate has no time evolution"
        elif c.kind in ("graph-generator", "growth-rule"):
            failed = f"R1 time: a {c.kind} candidate describes a static network, not a time series"
        else:
            for ok, text in (_r1("Continuous", d), _r2(d)):
                if not ok:
                    failed = text
                    break
                reasons.append(text)
            if not failed:
                if c.kind == "network-ode" and not d.graph_available:
                    failed = "R4 substrate: a network-ode candidate needs a graph dataset"
                else:
                    reasons.append("R3 values: no state type is recorded for a candidate (not checked)")
                    reasons.append("R4 substrate: " + ("graph dataset available" if c.kind == "network-ode"
                                                       else "no network"))
        calib = c.kind == "ode"
        notes.append("D22 can calibrate it" if calib else "D22 cannot calibrate it")
        match[c.id] = True
        entries.append(CompatibilityEntry(kind="candidate", id=c.id, name=c.name or c.id, compatible=not failed,
                                          reasons=reasons, failed_rule=failed, notes=notes, calibratable=calib,
                                          recorded={"kind": c.kind, "states": list(c.states),
                                                    "parameters": [p.name for p in c.parameters]}))
    order = {"unde": 0, "reference": 1, "candidate": 2}
    ranked = sorted((e for e in entries if e.compatible),
                    key=lambda e: (not e.calibratable, not match.get(e.id, True), order[e.kind], e.id))
    for k, e in enumerate(ranked):
        e.rank = k + 1
    return CompatibilityReport(data=d, entries=entries)


def report_markdown(rep: CompatibilityReport, max_rows: int = 40) -> str:
    """A readable summary: rules, compatible entries (in rank order) and the first failing rule of the others."""
    out = ["# Model compatibility (D21)", "", rep.note, "", "## Rules", ""]
    out += [f"- {r}" for r in rep.rules]
    out += ["", f"Ranking: {rep.ranking_rule}", "", "## Compatible", ""]
    for e in rep.compatible()[:max_rows]:
        out.append(f"{e.rank}. **{e.id}** {e.name} ({e.kind}): " + "; ".join(e.reasons + e.notes))
    out += ["", "## Not compatible", ""]
    for e in [x for x in rep.entries if not x.compatible][:max_rows]:
        out.append(f"- **{e.id}** {e.name}: {e.failed_rule}")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------- engine

ENGINE_ID = "D21"
OPTIONS: dict[str, str] = {
    "graph_dataset": "id of a stored graph dataset that goes with these data (makes R4 'graph available')",
    "graph_candidate": "id of a stored graph-generator candidate (from D16) standing in for an observed graph: "
                       "static-network models pass R4 with the reason 'fitted graph from candidate X'",
    "include_candidates": "true (default) to include the stored candidates of the data root",
    "data_root": "the USDE data root holding datasets/ and candidates/ (set by the caller; default: "
                 "$USDE_DATA_DIR, else $UNDE_DATA_DIR/usde, else ~/.unde/usde)",
}
LIMITATIONS = [
    "A filter on recorded properties only: a compatible model may still fit the data badly, and the rules cannot "
    "tell which quantity a column measures.",
    "Only UNDE models with a ModelSpec (implemented and verified) are considered.",
    "USDE reads static graphs only; models needing temporal, multilayer, adaptive or higher-order substrates are "
    "marked not compatible.",
]


def data_root_option(options: dict[str, Any], ctx: RunContext | None = None) -> Path:
    """The data root a D21/D22 run reads datasets and candidates from.

    The run context's ``data_root`` (set by the experiment store) wins; an option
    ``data_root`` that names a different directory is refused, so a caller of the HTTP
    API cannot point an engine at another part of the file system. Without a context
    root: the option, else the default data root.
    """
    v = options.get("data_root")
    if v is not None and not isinstance(v, str):
        raise ValueError("option 'data_root' must be text")
    if ctx is not None and ctx.data_root is not None:
        if v and Path(v).resolve() != Path(ctx.data_root).resolve():
            raise ValueError("option 'data_root' differs from the data root of the experiment store")
        return Path(ctx.data_root)
    return storage.data_root(Path(v) if v else None)


class CompatibilityEngine:
    """D21: which verified UNDE models, reference systems and stored candidates could describe the data."""

    def metadata(self) -> DiscoveryEngineSpec:
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="AutoUNDE model compatibility", package="calibration-and-inference",
            status="implemented",
            summary="Which verified UNDE models (and USDE reference systems and stored candidates) could describe "
                    "the data, with the rule each passes or the first it fails. A filter, not evidence of fit.",
            data_kinds=["table", "time-series"], backends=["rules"], options=dict(OPTIONS),
            limitations=list(LIMITATIONS),
            status_reason="four written rules over registry rows, ModelSpecs and the data profile; tested.")

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        if config.objective.task != "compatibility":
            reasons.append(f"D21 answers task 'compatibility', not {config.objective.task}")
        if data.frame is None:
            reasons.append("D21 needs a table or time series")
        for k in config.options:
            if k not in OPTIONS:
                reasons.append(f"unknown option {k!r}; known: {sorted(OPTIONS)}")
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        n = 0 if data.frame is None else len(data.frame)
        return ResourceEstimate(seconds=round(2.0 + n * 1e-4, 1), memory_mb=100.0,
                                notes=["profiling the data dominates"])

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("D21 cannot run on these data: " + "; ".join(comp.reasons))
        opts = dict(config.options)
        root = data_root_option(opts, ctx)
        ctx.report(0.05, "profiling the data")
        prof = profile_data(data, seed=config.seed)
        graph_ok = False
        warnings: list[DiscoveryWarning] = []
        gid = opts.get("graph_dataset")
        if gid is not None:
            if not isinstance(gid, str):
                raise ValueError("option 'graph_dataset' must be a dataset id")
            g = DatasetStore(root / "datasets").load(gid)
            if g.kind != "network" or g.graph is None:
                raise ValueError(f"dataset {gid!r} is not a graph")
            graph_ok = True
        fitted: str | None = None
        gc = opts.get("graph_candidate")
        if gc is not None:
            if not isinstance(gc, str):
                raise ValueError("option 'graph_candidate' must be a candidate id")
            cm = CandidateStore(root).get(gc)
            if cm.kind != "graph-generator":
                raise ValueError(f"candidate {gc} is {cm.kind}; graph_candidate needs a graph-generator candidate")
            fitted = gc
            warnings.append(DiscoveryWarning(code="fitted-graph", message=(
                f"no observed graph: candidate {gc} (a fitted {cm.generator_spec.get('generator')} generator) stands "
                "in for it; models judged compatible through it run on draws from that fit")))
        cands: list[CandidateModel] = []
        inc = opts.get("include_candidates", True)
        if not isinstance(inc, bool):
            raise ValueError("option 'include_candidates' must be true or false")
        if inc:
            cands = CandidateStore(root).list()
        ctx.report(0.5, "applying the rules")
        rep = compatibility(prof, data.schema, graph_available=graph_ok, fitted_graph=fitted, candidates=cands)
        out: list[CandidateEquation] = []
        for e in rep.compatible():
            name = "".join(ch if ch.isalnum() else "_" for ch in e.id)
            out.append(CandidateEquation(
                id=f"compat-{e.rank:03d}", expression=to_dict(Var(name if name[0].isalpha() else "m_" + name)),
                infix=f"{e.id}: {e.name} ({e.kind})", latex=r"\text{" + e.id + "}", complexity=1, n_constants=0,
                backend="rules", recommended=False, units_note="placeholder expression naming the model; "
                "compatibility makes no equation claim"))
        if not out:
            warnings.append(DiscoveryWarning(code="nothing-compatible", severity="warning",
                                             message="no model passed the rules; see details.report"))
        warnings.append(DiscoveryWarning(code="filter-not-fit", severity="info", message=NOTE))
        ctx.report(1.0, "done")
        return DiscoveryResult(engine_id=ENGINE_ID, configuration=config, candidates=out, recommended_id=None,
                               ranking_rule=RANKING_RULE, warnings=warnings,
                               details={"report": rep.model_dump(mode="json"),
                                        "markdown": report_markdown(rep),
                                        "n_compatible": len(out), "n_entries": len(rep.entries)})


__all__ = [
    "ENGINE_ID",
    "NOTE",
    "OPTIONS",
    "RANKING_RULE",
    "RULES",
    "CompatibilityEngine",
    "CompatibilityEntry",
    "CompatibilityReport",
    "DataFeatures",
    "compatibility",
    "data_features",
    "data_root_option",
    "report_markdown",
]
