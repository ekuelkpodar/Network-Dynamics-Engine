"""Records of a data profile (capability D01): statistics, findings and recommendations.

Floats that can be undefined (the skew of a constant column, a correlation with fewer
than three observations) are :data:`~usde.schemas.Num` and stored as ``null``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..schemas import DataKind, Num, Record, VariableType

Severity = Literal["info", "warning", "serious"]


class ColumnProfile(Record):
    """Statistics of one column. Numeric statistics are ``None`` for non-numeric columns."""

    name: str
    dtype: VariableType
    count: int
    missing: int
    unique: int
    mean: Num = None
    sd: Num = None
    min: Num = None
    q25: Num = None
    median: Num = None
    q75: Num = None
    max: Num = None
    skew: Num = None
    #: values with |x - median| > 3.5 * 1.4826 * MAD (``None`` when the MAD is zero)
    n_outliers: int | None = None
    #: count of +-inf values (excluded from the statistics)
    n_infinite: int = 0
    #: the most frequent values of a categorical or text column, with their counts
    top_values: dict[str, int] = Field(default_factory=dict)


class Finding(Record):
    """Something about the data a user should know before modelling it."""

    code: str
    severity: Severity
    message: str
    columns: list[str] = Field(default_factory=list)


class Recommendation(Record):
    """A next step, and the engine that would take it.

    ``available`` is True when the step can be taken now: the engine's catalogue status
    is ``implemented``, or the step is a manual one (``engine_id`` is ``None``).
    """

    text: str
    engine_id: str | None = None
    available: bool = False


class CorrelationPair(Record):
    """Pearson and Spearman correlation of two numeric columns (pairwise-complete rows).

    ``*_q`` are Benjamini-Hochberg adjusted p-values over all pairs profiled.
    """

    a: str
    b: str
    n: int
    pearson_r: Num = None
    pearson_p: Num = None
    pearson_q: Num = None
    spearman_r: Num = None
    spearman_p: Num = None
    spearman_q: Num = None


class Periodicity(Record):
    """Fisher's g test for one hidden periodic component in a regularly sampled column."""

    column: str
    g: Num = None
    p_value: Num = None
    #: the period of the strongest Fourier frequency, in units of the time column
    #: (seconds for date columns)
    period: Num = None
    significant: bool = False


class TimeProfile(Record):
    """Sampling and temporal structure of a time series."""

    column: str
    n_steps: int
    #: steps in units of the time column (seconds for date columns)
    median_step: Num = None
    #: coefficient of variation (sd / mean) of the steps
    step_cv: Num = None
    regular: bool = False
    sorted: bool = True
    #: steps larger than 3 times the median step
    n_gaps: int = 0
    #: row indices at which the first gaps start (at most 20)
    gap_rows: list[int] = Field(default_factory=list)
    #: lag-1..10 autocorrelation of each numeric column
    autocorrelation: dict[str, list[Num]] = Field(default_factory=dict)
    periodicity: list[Periodicity] = Field(default_factory=list)
    #: (mean of last third - mean of first third) / sd, per numeric column; descriptive only
    drift: dict[str, Num] = Field(default_factory=dict)


class NetworkProfile(Record):
    """Structure of a network."""

    n_nodes: int
    n_edges: int
    directed: bool
    weighted: bool
    density: Num = None
    #: weakly connected components for directed networks
    n_components: int = 0
    largest_component: int = 0
    n_isolated: int = 0
    degree_mean: Num = None
    degree_sd: Num = None
    degree_min: Num = None
    degree_max: Num = None
    #: mean local clustering, nodes of degree < 2 counted as 0 (undirected view)
    average_clustering: Num = None
    degree_assortativity: Num = None
    n_communities: int = 0
    modularity: Num = None
    community_sizes: list[int] = Field(default_factory=list)
    community_method: str = ""


class DataProfile(Record):
    """The profile of a dataset (capability D01)."""

    kind: DataKind
    n_rows: int
    n_columns: int
    columns: list[ColumnProfile] = Field(default_factory=list)
    correlations: list[CorrelationPair] = Field(default_factory=list)
    #: variance inflation factor of each numeric column (``None`` = infinite: perfect collinearity)
    vif: dict[str, Num] = Field(default_factory=dict)
    time: TimeProfile | None = None
    network: NetworkProfile | None = None
    findings: list[Finding] = Field(default_factory=list)
    recommendations: list[Recommendation] = Field(default_factory=list)
    #: analyses that do not apply to this data, with the reason
    cannot_assess: list[str] = Field(default_factory=list)
    #: analyses skipped because of a limit, with what was skipped
    not_run: list[str] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """A human-readable report of the profile."""
        out: list[str] = ["# Data profile", ""]
        out.append(f"Kind: **{self.kind}**; {self.n_rows} rows, {self.n_columns} columns.")
        out.append("")
        if self.findings:
            out += ["## Findings", ""]
            for f in self.findings:
                cols = f" ({', '.join(f.columns)})" if f.columns else ""
                out.append(f"- **{f.severity}** `{f.code}`{cols}: {f.message}")
            out.append("")
        if self.columns:
            out += ["## Columns", "",
                    "| column | type | count | missing | unique | mean | sd | min | median | max | skew | MAD outliers |",
                    "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for c in self.columns:
                out.append(
                    f"| {c.name} | {c.dtype} | {c.count} | {c.missing} | {c.unique} | {_f(c.mean)} | "
                    f"{_f(c.sd)} | {_f(c.min)} | {_f(c.median)} | {_f(c.max)} | {_f(c.skew)} | "
                    f"{'-' if c.n_outliers is None else c.n_outliers} |")
            out.append("")
        if self.correlations:
            top = sorted(self.correlations, key=lambda p: -abs(p.pearson_r or 0.0))[:15]
            out += ["## Strongest correlations", "",
                    "| a | b | n | Pearson r | q (BH) | Spearman rho | q (BH) |",
                    "|---|---|---|---|---|---|---|"]
            for p in top:
                out.append(f"| {p.a} | {p.b} | {p.n} | {_f(p.pearson_r)} | {_f(p.pearson_q)} | "
                           f"{_f(p.spearman_r)} | {_f(p.spearman_q)} |")
            out.append("")
        if self.vif:
            out += ["## Variance inflation factors", ""]
            out += [f"- {k}: {'infinite' if v is None else _f(v)}" for k, v in self.vif.items()]
            out.append("")
        if self.time is not None:
            t = self.time
            out += ["## Time", "",
                    f"Time column `{t.column}`: {t.n_steps} steps, median step {_f(t.median_step)}, "
                    f"cv of steps {_f(t.step_cv)} ({'regular' if t.regular else 'irregular'} sampling), "
                    f"{t.n_gaps} gaps.", ""]
            for per in t.periodicity:
                out.append(f"- Fisher's g for `{per.column}`: g = {_f(per.g)}, p = {_f(per.p_value)}, "
                           f"period {_f(per.period)}{' (significant)' if per.significant else ''}")
            for k, d in t.drift.items():
                out.append(f"- drift of `{k}` (last third minus first third, in sd): {_f(d)}")
            out.append("")
        if self.network is not None:
            n = self.network
            out += ["## Network", "",
                    f"{n.n_nodes} nodes, {n.n_edges} edges ({'directed' if n.directed else 'undirected'}"
                    f"{', weighted' if n.weighted else ''}); density {_f(n.density)}; "
                    f"{n.n_components} components (largest {n.largest_component}); "
                    f"degree mean {_f(n.degree_mean)}, sd {_f(n.degree_sd)}, range "
                    f"{_f(n.degree_min)}-{_f(n.degree_max)}; average clustering "
                    f"{_f(n.average_clustering)}; degree assortativity {_f(n.degree_assortativity)}; "
                    f"{n.n_communities} communities, modularity {_f(n.modularity)} ({n.community_method}).",
                    ""]
        if self.recommendations:
            out += ["## Recommendations", ""]
            for r in self.recommendations:
                tag = "" if r.engine_id is None else (
                    f" [{r.engine_id}: {'available' if r.available else 'not available yet'}]")
                out.append(f"- {r.text}{tag}")
            out.append("")
        if self.cannot_assess:
            out += ["## Cannot assess", ""] + [f"- {x}" for x in self.cannot_assess] + [""]
        if self.not_run:
            out += ["## Not run", ""] + [f"- {x}" for x in self.not_run] + [""]
        return "\n".join(out)


def _f(x: float | None) -> str:
    if x is None:
        return "-"
    return f"{x:.4g}"
