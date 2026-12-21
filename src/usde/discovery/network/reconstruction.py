"""D15 network reconstruction: known dynamics form, unknown network.

The data are node time series (one column per node and state, see :mod:`.common`). The
user states the dynamics form

    d s_i / dt = f(x_i) + sum_{j != i} w_ij g(x_i, x_j)

with ``f`` (the node term, optional) and ``g`` (the coupling term) written as
expressions (:func:`usde.expressions.parse`; ``g`` uses ``<state>_i`` and ``<state>_j``,
the convention of :func:`usde.simulation.ode.network_rhs`), and the parameter values.
The weights ``w_ij`` are unknown: ``w_ij != 0`` is an edge from ``j`` to ``i``.

**Per-node regression (ARNI-like).** For each node ``i``: estimate ``d s_i/dt`` with
:mod:`usde.derivatives`, subtract ``f(x_i)`` (or, with ``fit_node_term``, give
``f(x_i)`` a free per-node coefficient), optionally add a free per-node constant
(``node_intercept``: for instance Kuramoto natural frequencies ``omega_i``), and regress
the rest on the ``n - 1`` candidate columns ``g(x_i, x_j)``, ``j != i``. The free
per-node columns are projected out first (Frisch-Waugh-Lovell), so they are never
thresholded.

**Score.** First every node is fitted on ALL its candidate columns by least squares
(ridge :data:`RIDGE` per row on unit-RMS columns, practically ordinary least squares).
Then sequential thresholding (below) is run from that fit at each of :data:`GRID_SIZE`
thresholds, geometrically spaced from :data:`GRID_SPAN` times to once the largest
all-candidates weight magnitude of the run; ``score_ij`` is the largest grid threshold
at which pair ``(j -> i)`` is still selected (its *survival threshold*; a pair never
selected scores its all-candidates magnitude, which lies below the grid). The score is
in the units of the weight (a coupling strength), comparable across pairs because every
column is the same function ``g``, and it does not depend on the decision threshold, so
it ranks pairs for precision-recall curves. Sequential thresholding is used for the
score because the all-candidates fit alone is unstable when columns are nearly collinear.

**Decision.** The threshold is a number (option ``threshold``) or ``auto``: Otsu's
two-class split of all pooled scores (the cut maximising the between-class variance),
which assumes the scores separate into "no edge" near zero and "edge" around the
coupling strength. Then each node is fitted by sequential thresholding (STLSQ) from its
all-candidates fit: keep the columns whose weight magnitude is at least the threshold,
refit by least squares on them, repeat until the support does not change. (A greedy
forward selection with a BIC stopping rule, ARNI-style, was tried during development
and dropped: on nearly collinear columns it entered wrong columns first.)

**Several trajectories** (option ``trajectory_column``): the rows of all trajectories
are pooled in every node's regression; derivatives are estimated within each trajectory.
A single trajectory of a LINEAR network such as graph diffusion does not identify the
links (its columns are collinear); several runs from different initial states do.

With ``symmetrise`` the two directions of a pair are averaged (scores and weights) and
an undirected edge is kept when the averaged score is at least the threshold.

Every edge found is an :class:`~usde.schemas.InferredEdge` with evidence status
``inferred`` and the assumptions listed; it is reported in the result only and never
written into a graph dataset.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...expressions import Expr, ExpressionError, evaluate, parse, to_infix, variables
from ...ingestion.readers import LoadedData
from ...schemas import (
    BackendRun,
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryEngineSpec,
    DiscoveryResult,
    DiscoveryWarning,
    InferredEdge,
    ResourceEstimate,
)
from ..base import RunContext, opt_float, opt_int, opt_str
from .common import (
    DEFAULT_MAX_NODES,
    MAX_NODES_CEILING,
    NodeSeries,
    node_derivatives,
    opt_bool,
    prepare,
    select,
)

FloatArray = NDArray[np.float64]

ENGINE_ID = "D15"
DERIVATIVES: tuple[str, ...] = ("savgol", "spline", "fd", "tv")
TASKS: tuple[str, ...] = ("network", "network-reconstruction")
#: ridge weight per row on unit-RMS columns for the all-candidates fit
RIDGE = 1e-9
#: largest number of sequential-thresholding rounds
MAX_ROUNDS = 25
#: survival-score grid: number of thresholds and the ratio of the smallest to the largest
GRID_SIZE = 40
GRID_SPAN = 1e-4
#: warnings
HIGH_NOISE = 0.10
POOR_FIT = 0.5
COND_LIMIT = 1e6

OPTIONS: dict[str, str] = {
    "coupling_term": "required: the coupling term g as an expression over <state>_i, <state>_j and parameters, "
                     "e.g. 'x_j - x_i' or 'sin(theta_j - theta_i)'",
    "node_term": "the node term f over the node's own states (plain names) and parameters; default none (f = 0)",
    "params": "values of the parameters used in the terms, e.g. {'D': 1.0}",
    "target_state": "the state whose derivative is regressed (default: the only state)",
    "fit_node_term": "true to give f(x_i) a free coefficient per node instead of subtracting it (default false)",
    "node_intercept": "true to add a free constant per node, e.g. Kuramoto natural frequencies (default false)",
    "threshold": "'auto' (default: Otsu split of the pooled scores) or a positive number in weight units",
    "symmetrise": "true to average the two directions of every pair and report undirected edges (default false)",
    "derivative": "savgol (default), spline, fd or tv",
    "resample": "true to let savgol and tv run on irregular samples by resampling (default false)",
    "trajectory_column": "a column naming the trajectory (run) of each row, for data with several runs; time "
                         "restarts in each (default: one trajectory)",
    "max_nodes": f"refuse more nodes than this (default {DEFAULT_MAX_NODES}, at most {MAX_NODES_CEILING})",
}

LIMITATIONS = [
    "Inferred edges are statements about these data under the stated assumptions, not observed links.",
    "The dynamics form (f, g and their parameters) must be known; a wrong form gives wrong edges.",
    "Every node acting on the observed nodes must be observed: an unobserved node's influence is attributed "
    "to observed nodes that correlate with it (spurious edges); D20 looks for such hidden nodes.",
    "Coupling must be additive and pairwise; three-body terms are D18 (task higher-order-network).",
    "Derivative estimates bias the weights when sampling is coarse or noise is high; a network that "
    "synchronises quickly gives nearly collinear candidate columns and little information about its links.",
    f"At most {DEFAULT_MAX_NODES} nodes by default (option max_nodes): each node's regression has n - 1 "
    "candidate columns.",
]

THRESHOLD_RULE = ("auto: Otsu's two-class split of all pooled pair scores (the cut maximising the between-class "
                  "variance), placed halfway between the two scores it separates")


@dataclass
class _Opts:
    coupling: Expr
    coupling_text: str
    node: Expr | None
    node_text: str | None
    params: dict[str, float]
    target: str
    fit_node_term: bool
    node_intercept: bool
    threshold: float | None
    symmetrise: bool
    derivative: str
    resample: bool
    max_nodes: int
    trajectory_column: str | None


def trajectory_option(o: dict[str, Any]) -> str | None:
    v = o.get("trajectory_column")
    if v is not None and (not isinstance(v, str) or not v):
        raise ValueError("option 'trajectory_column' must be a column name")
    return v


def _max_nodes(o: dict[str, Any]) -> int:
    return opt_int(o, "max_nodes", DEFAULT_MAX_NODES, 2, MAX_NODES_CEILING)


def parse_params(o: dict[str, Any]) -> dict[str, float]:
    raw = o.get("params", {})
    if not isinstance(raw, dict):
        raise ValueError("option 'params' must be an object {name: number}")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.isidentifier() or k == "t" or k.endswith(("_i", "_j")):
            raise ValueError(f"parameter name {k!r} must be an identifier other than 't' not ending in _i or _j")
        if isinstance(v, bool) or not isinstance(v, int | float) or not np.isfinite(float(v)):
            raise ValueError(f"parameter {k!r} must be a finite number")
        out[k] = float(v)
    return out


def _options(config: DiscoveryConfiguration, states: Sequence[str], extra: Collection[str] = (),
             engine: str = ENGINE_ID) -> _Opts:
    """D15's options; ``extra`` names further keys another engine (D17) accepts and reads itself."""
    o = config.options
    unknown = sorted(set(o) - set(OPTIONS) - set(extra))
    if unknown:
        raise ValueError(f"unknown option(s) {unknown}; {engine} options: {sorted(set(OPTIONS) | set(extra))}")
    params = parse_params(o)
    clash = set(params) & set(states)
    if clash:
        raise ValueError(f"names used both as state and parameter: {sorted(clash)}")
    if "target_state" in o:
        target = opt_str(o, "target_state", "", set(states) if states else None)
    elif len(states) == 1:
        target = states[0]
    elif states:
        raise ValueError(f"several states {list(states)}: choose one with option target_state")
    else:
        target = ""
    ctext = o.get("coupling_term")
    if not isinstance(ctext, str) or not ctext.strip():
        raise ValueError("option 'coupling_term' is required: the coupling term g, e.g. 'x_j - x_i'")
    pair_names = {f"{s}_i" for s in states} | {f"{s}_j" for s in states} | set(params) | {"t"}
    node_names = set(states) | set(params) | {"t"}
    coupling = parse(ctext)
    bad = variables(coupling) - pair_names
    if bad:
        raise ValueError(f"coupling_term uses unknown names {sorted(bad)}: use <state>_i, <state>_j and parameters "
                         "given in option params")
    if not variables(coupling) & {f"{s}_j" for s in states}:
        raise ValueError("coupling_term must depend on the neighbour's state (<state>_j)")
    ntext = o.get("node_term")
    node: Expr | None = None
    if ntext is not None:
        if not isinstance(ntext, str) or not ntext.strip():
            raise ValueError("option 'node_term' must be an expression text")
        node = parse(ntext)
        bad = variables(node) - node_names
        if bad:
            raise ValueError(f"node_term uses unknown names {sorted(bad)}: use the state names and parameters "
                             "given in option params")
    fit_node = opt_bool(o, "fit_node_term", False)
    if fit_node and node is None:
        raise ValueError("fit_node_term needs a node_term")
    thr_raw = o.get("threshold", "auto")
    threshold = None if thr_raw == "auto" else opt_float(o, "threshold", 0.5, 1e-12, 1e12)
    return _Opts(coupling=coupling, coupling_text=ctext.strip(), node=node,
                 node_text=None if ntext is None else str(ntext).strip(), params=params, target=target,
                 fit_node_term=fit_node, node_intercept=opt_bool(o, "node_intercept", False),
                 threshold=threshold,
                 symmetrise=opt_bool(o, "symmetrise", False),
                 derivative=opt_str(o, "derivative", "savgol", set(DERIVATIVES)),
                 resample=opt_bool(o, "resample", False), max_nodes=_max_nodes(o),
                 trajectory_column=trajectory_option(o))


# --------------------------------------------------------------- numerics


def otsu_threshold(scores: FloatArray) -> float:
    """Otsu's two-class split of ``scores``: halfway between the two values the best cut separates."""
    v = np.sort(np.asarray(scores, np.float64).ravel())
    v = v[np.isfinite(v)]
    if v.size < 2 or v[-1] == v[0]:
        return float(v[-1]) if v.size else 0.0
    n = v.size
    csum = np.cumsum(v)
    k = np.arange(1, n)  # left class has k values
    m1 = csum[:-1] / k
    m2 = (csum[-1] - csum[:-1]) / (n - k)
    between = k * (n - k) * (m1 - m2) ** 2
    between[v[1:] == v[:-1]] = -1.0  # a cut must fall between different values
    best = int(np.argmax(between))
    return float(0.5 * (v[best] + v[best + 1]))


def _project_out(u: FloatArray | None, *arrays: FloatArray) -> list[FloatArray]:
    """Residuals of each array after least squares on the columns of ``u`` (none: unchanged)."""
    if u is None or u.shape[1] == 0:
        return list(arrays)
    q, _ = np.linalg.qr(u)
    return [a - q @ (q.T @ a) for a in arrays]


def _lstsq(g: FloatArray, y: FloatArray, ridge: float = 0.0) -> FloatArray:
    if g.shape[1] == 0:
        return np.zeros(0)
    rms = np.sqrt(np.mean(g * g, axis=0))
    ok = rms > 0
    out = np.zeros(g.shape[1])
    if not np.any(ok):
        return out
    gn = g[:, ok] / rms[ok]
    if ridge > 0:
        a = gn.T @ gn + ridge * g.shape[0] * np.eye(gn.shape[1])
        b = np.linalg.solve(a, gn.T @ y)
    else:
        b = np.linalg.lstsq(gn, y, rcond=None)[0]
    out[ok] = b / rms[ok]
    return out


def stlsq_support(g: FloatArray, y: FloatArray, start: FloatArray, threshold: float | FloatArray
                  ) -> tuple[FloatArray, int]:
    """Sequential thresholding from the coefficients ``start``: ``(coefficients, rounds)``.

    ``threshold`` is one number or one per column (D18 uses one per interaction order).
    """
    support = np.abs(start) >= threshold
    coef = np.zeros(g.shape[1])
    for r in range(1, MAX_ROUNDS + 1):
        coef = np.zeros(g.shape[1])
        if np.any(support):
            coef[support] = _lstsq(g[:, support], y)
        new = np.abs(coef) >= threshold
        if np.array_equal(new, support):
            coef[~new] = 0.0
            return coef, r
        support = new
    coef[~support] = 0.0
    return coef, MAX_ROUNDS


# ------------------------------------------------------------------ engine


class NetworkReconstructionEngine:
    """D15: infer the links of a network from node time series, given the dynamics form."""

    def metadata(self) -> DiscoveryEngineSpec:
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="Network reconstruction", package="networks", status="implemented",
            summary="Known dynamics form, unknown network: per-node sparse regression of the derivative on the "
                    "candidate coupling columns g(x_i, x_j) gives a score per directed pair and inferred edges "
                    "(evidence status 'inferred').",
            data_kinds=["time-series"], backends=["builtin per-node sequential thresholding (STLSQ)"],
            options=dict(OPTIONS), limitations=list(LIMITATIONS),
            status_reason="tested on graph diffusion and Kuramoto on Erdos-Renyi graphs (see "
                          "docs/NETWORK_DISCOVERY.md)")

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        warnings: list[str] = []
        if data.kind not in ("time-series", "table"):
            reasons.append(f"needs node time series (a table with a time column), got {data.kind}")
        if config.objective.task not in TASKS:
            reasons.append(f"D15 does network reconstruction (task {' or '.join(TASKS)}), not "
                           f"{config.objective.task}")
        states: list[str] = []
        try:
            max_nodes = _max_nodes(config.options)
            traj = trajectory_option(config.options)
        except ValueError as e:
            reasons.append(str(e))
            max_nodes, traj = DEFAULT_MAX_NODES, None
        if data.kind in ("time-series", "table"):
            _, states, _, r = select(data, config, max_nodes, traj)
            reasons += r
        try:
            _options(config, states)
        except (ValueError, ExpressionError) as e:
            reasons.append(str(e))
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons, warnings=warnings)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        n_t = 0 if data.frame is None else len(data.frame)
        try:
            _, _, nodes, _ = select(data, config, MAX_NODES_CEILING)
        except Exception:
            nodes = []
        n = max(2, len(nodes))
        secs = 0.5 + n * (0.02 + n_t * n * n * 2e-9) + n * 0.01
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=round(50 + n_t * n * 8 * 4 / 1e6, 1),
                                notes=["per node: one derivative estimate and least squares on n - 1 columns"])

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("D15 cannot run on these data: " + "; ".join(comp.reasons))
        ctx.report(0.0, "preparing data")
        _, states0, _, _ = select(data, config, _max_nodes(config.options), trajectory_option(config.options))
        opts = _options(config, states0)
        series = prepare(data, config, opts.max_nodes, opts.trajectory_column)
        warnings: list[DiscoveryWarning] = []
        if series.n_dropped:
            warnings.append(DiscoveryWarning(code="rows-dropped", severity="info", message=(
                f"{series.n_dropped} row(s) with a missing value were dropped; derivatives are estimated across "
                "the gaps")))
        ctx.report(0.05, "estimating derivatives")
        xdot, noise, dwarn, dsum = node_derivatives(series.t, series.x, opts.derivative, opts.resample, ctx.check,
                                                  series.segments)
        for w in dwarn[:5]:
            warnings.append(DiscoveryWarning(code="derivative", message=w))
        rec = reconstruct(series, xdot, opts, ctx)
        sd = np.std(series.x, axis=0)
        noise_ratio = float(np.median(noise / np.where(sd > 0, sd, 1.0)))
        assumptions = assumptions_for(opts, noise_ratio)
        edges = [InferredEdge(source=series.node_ids[j], target=series.node_ids[i], score=float(rec.score[i, j]),
                              weight=float(rec.weight[i, j]), directed=not opts.symmetrise,
                              method=rec.method, assumptions=assumptions)
                 for i, j in rec.edges]
        edges.sort(key=lambda e: (-(e.score or 0.0), e.target, e.source))
        warnings += _warnings(series, opts, rec, noise_ratio)
        ids = series.node_ids
        n = len(ids)
        if opts.symmetrise:
            pairs = [[ids[j], ids[i], float(rec.score[i, j])] for i in range(n) for j in range(i + 1, n)]
        else:
            pairs = [[ids[j], ids[i], float(rec.score[i, j])] for i in range(n) for j in range(n) if i != j]
        ctx.report(1.0, "done")
        details: dict[str, Any] = {
            "evidence_status": "inferred",
            "inferred_edges": [e.model_dump() for e in edges],
            "n_inferred_edges": len(edges),
            "threshold": rec.threshold,
            "threshold_rule": THRESHOLD_RULE if opts.threshold is None else "given (option threshold)",
            "method": rec.method,
            "score_definition": "survival threshold of pair j -> i on a grid of sequential-thresholding "
                                "thresholds (weight units; higher is stronger evidence; see the engine docstring)",
            "score_grid": [float(v) for v in rec.grid[[0, -1]]] if rec.grid.size else [],
            "assumptions": assumptions,
            "candidate_scores": pairs,
            "candidate_scores_format": "[source, target, score]" + (" (undirected pairs)" if opts.symmetrise
                                                                    else " (ordered pairs)"),
            "node_ids": ids, "states": series.states, "time_column": series.time_column,
            "target_state": opts.target, "coupling_term": opts.coupling_text, "node_term": opts.node_text,
            "params": opts.params, "fit_node_term": opts.fit_node_term, "node_intercept": opts.node_intercept,
            "symmetrised": opts.symmetrise, "trajectory_column": opts.trajectory_column,
            "trajectories": len(series.segments),
            "node_fit": {ids[i]: {"r2": _num(rec.r2[i]), "n_selected": int(rec.n_selected[i])} for i in range(n)},
            "derivative": dsum, "noise_ratio": noise_ratio,
            "median_condition_number": _num(float(np.median(rec.cond))),
            "observed_graph": "none: D15 reads no graph and writes none; inferred edges exist only in this result",
        }
        if opts.node_intercept:
            details["node_intercepts"] = {ids[i]: _num(rec.intercepts[i]) for i in range(n)}
        if opts.fit_node_term:
            details["node_term_coefficients"] = {ids[i]: _num(rec.node_coef[i]) for i in range(n)}
        return DiscoveryResult(
            engine_id=ENGINE_ID, configuration=config, candidates=[], recommended_id=None,
            ranking_rule=("pairs are ranked by score; " + details["score_definition"] + ". Decision: "
                          + "sequential thresholding at the threshold"
                          + (", then undirected pairs kept when the averaged score reaches the threshold"
                             if opts.symmetrise else "")),
            backends=[BackendRun(backend="builtin-stlsq", status="ok", n_candidates=len(edges))],
            warnings=warnings,
            split_summary={"kind": "none", "rows_used": int(series.t.size), "rows_dropped": series.n_dropped,
                           "note": "D15 fits every node on all rows; edges are evaluated by benchmarks against "
                                   "known graphs (docs/NETWORK_DISCOVERY.md)"},
            details=details)


@dataclass
class Reconstruction:
    """Per-pair scores and weights (row = target, column = source) and the decision."""

    score: FloatArray
    weight: FloatArray
    full_fit: FloatArray
    edges: list[tuple[int, int]]
    threshold: float
    method: str
    r2: FloatArray
    n_selected: NDArray[np.int64]
    intercepts: FloatArray
    node_coef: FloatArray
    cond: FloatArray
    grid: FloatArray


def survival_scores(g: FloatArray, y: FloatArray, start: FloatArray, grid: FloatArray) -> FloatArray:
    """For each column, the largest grid threshold at which sequential thresholding keeps it.

    A column dropped at every grid threshold scores its all-candidates magnitude ``|start|``,
    which is below the smallest grid value, so the order below the grid is kept too.
    """
    out = np.abs(start).copy()
    alive = np.zeros(g.shape[1], dtype=bool)
    for lam in sorted((float(v) for v in grid), reverse=True):
        coef, _ = stlsq_support(g, y, start, lam)
        new = (coef != 0.0) & ~alive
        out[new] = lam
        alive |= coef != 0.0
    return out


def reconstruct(series: NodeSeries, xdot: FloatArray, opts: _Opts, ctx: RunContext,
                extra_free: Sequence[FloatArray | None] | None = None) -> Reconstruction:
    """The per-node regressions, scores and decision of the module docstring.

    ``extra_free`` (D20): per node, further free columns (rows x k, projected out like the
    node intercept and never thresholded), or None; D15 itself passes none.
    """
    t = series.t
    n_t = t.size
    n = series.n_nodes
    a = series.states.index(opts.target)
    full = np.zeros((n, n))
    pieces: list[tuple[FloatArray, FloatArray, FloatArray | None, FloatArray, FloatArray]] = []
    cond = np.zeros(n)
    node_env: dict[str, Any] = {**opts.params, "t": t[:, None]}
    for b, s in enumerate(series.states):
        node_env[s] = series.x[:, b, :]
    fvals = None
    if opts.node is not None:
        fvals = np.broadcast_to(evaluate(opts.node, node_env), (n_t, n)).astype(np.float64)
        if not np.all(np.isfinite(fvals)):
            raise ValueError("the node term is not finite on the data")
    for i in range(n):
        if i % 5 == 0:
            ctx.report(0.1 + 0.3 * i / n, f"regressing node {i + 1}/{n}")
        gm = _raw_columns(series, opts, i)
        if not np.all(np.isfinite(gm)):
            raise ValueError(f"the coupling term is not finite on the data of node {series.node_ids[i]!r}")
        others = [j for j in range(n) if j != i]
        g = gm[:, others]
        y = xdot[:, a, i].copy()
        ucols: list[FloatArray] = []
        if opts.node_intercept:
            ucols.append(np.ones(n_t))
        if fvals is not None:
            if opts.fit_node_term:
                ucols.append(fvals[:, i])
            else:
                y = y - fvals[:, i]
        if extra_free is not None and extra_free[i] is not None:
            ucols.extend(np.asarray(extra_free[i], np.float64).T)
        u = np.column_stack(ucols) if ucols else None
        g_r, y_r = _project_out(u, g, y)
        coef = _lstsq(g_r, y_r, RIDGE)
        full[i, others] = coef
        rms = np.sqrt(np.mean(g_r * g_r, axis=0))
        sv = np.linalg.svd(g_r / np.where(rms > 0, rms, 1.0), compute_uv=False) if g_r.size else np.ones(1)
        cond[i] = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
        pieces.append((g_r, y_r, u, y, g))
    off = ~np.eye(n, dtype=bool)
    top = float(np.max(np.abs(full[off]))) if n > 1 else 0.0
    grid = np.geomspace(top * GRID_SPAN, top, GRID_SIZE) if top > 0 else np.zeros(0)
    score = np.zeros((n, n))
    for i in range(n):
        if i % 5 == 0:
            ctx.report(0.4 + 0.3 * i / n, f"thresholding path of node {i + 1}/{n}")
        others = [j for j in range(n) if j != i]
        g_r, y_r = pieces[i][0], pieces[i][1]
        score[i, others] = survival_scores(g_r, y_r, full[i, others], grid) if grid.size else 0.0
    if opts.symmetrise:
        score = 0.5 * (score + score.T)
    threshold = opts.threshold if opts.threshold is not None else otsu_threshold(score[off])
    weight = np.zeros((n, n))
    r2 = np.zeros(n)
    n_sel = np.zeros(n, np.int64)
    intercepts = np.full(n, np.nan)
    node_coef = np.full(n, np.nan)
    for i in range(n):
        ctx.check()
        others = [j for j in range(n) if j != i]
        g_r, y_r, u, y, g = pieces[i]
        c, _ = stlsq_support(g_r, y_r, full[i, others], threshold)
        weight[i, others] = c
        n_sel[i] = int(np.count_nonzero(c))
        resid = y_r - g_r @ c
        tot = float(np.sum((y_r - y_r.mean()) ** 2)) if u is None else float(np.sum(y_r ** 2))
        # share of the derivative variance (after the free per-node columns) explained by the couplings
        r2[i] = 1.0 - float(resid @ resid) / tot if tot > 0 else float("nan")
        if u is not None:
            beta = np.linalg.lstsq(u, y - g @ c, rcond=None)[0]
            k = 0
            if opts.node_intercept:
                intercepts[i] = float(beta[k])
                k += 1
            if opts.fit_node_term:
                node_coef[i] = float(beta[k])
    if opts.symmetrise:
        weight = 0.5 * (weight + weight.T)
        edges = [(i, j) for i in range(n) for j in range(i + 1, n) if score[i, j] >= threshold]
    else:
        edges = [(i, j) for i in range(n) for j in range(n) if i != j and weight[i, j] != 0.0]
    return Reconstruction(score=score, weight=weight, full_fit=full, edges=edges,
                          threshold=float(threshold),
                          method="D15 per-node STLSQ" + (" (symmetrised)" if opts.symmetrise else ""),
                          r2=r2, n_selected=n_sel, intercepts=intercepts, node_coef=node_coef, cond=cond,
                          grid=grid)


def _raw_columns(series: NodeSeries, opts: _Opts, i: int) -> FloatArray:
    env: dict[str, Any] = {**opts.params, "t": series.t[:, None]}
    for b, s in enumerate(series.states):
        env[f"{s}_i"] = series.x[:, b, i][:, None]
        env[f"{s}_j"] = series.x[:, b, :]
    return np.broadcast_to(evaluate(opts.coupling, env), (series.t.size, series.n_nodes)).astype(np.float64)


def assumptions_for(opts: _Opts, noise_ratio: float) -> list[str]:
    """The assumptions every inferred edge of a run depends on."""
    node = opts.node_text or "0"
    out = [
        f"dynamics form known: d{opts.target}_i/dt = {node}"
        + (" (coefficient fitted per node)" if opts.fit_node_term else "")
        + (" + c_i" if opts.node_intercept else "")
        + f" + sum_j w_ij * ({to_infix(opts.coupling)})",
        "parameters as given: " + (", ".join(f"{k} = {v:g}" for k, v in opts.params.items()) or "none"),
        "all nodes that act on the observed nodes are observed",
        "coupling is additive and pairwise",
        f"measurement noise small relative to the signal (estimated median noise sd / signal sd = "
        f"{noise_ratio:.3g})",
    ]
    return out


def _warnings(series: NodeSeries, opts: _Opts, rec: Reconstruction, noise_ratio: float) -> list[DiscoveryWarning]:
    w = [DiscoveryWarning(code="inferred-not-observed", severity="info", message=(
        "the edges are inferred from the node time series under the stated assumptions (evidence status "
        "'inferred'); they are not observed links and are kept apart from any observed graph"))]
    n, n_t = series.n_nodes, series.t.size
    k_free = int(opts.node_intercept) + int(opts.fit_node_term)
    if n_t < 2 * (n - 1 + k_free):
        w.append(DiscoveryWarning(code="few-samples", severity="serious", message=(
            f"{n_t} samples for {n - 1} candidate columns per node (fewer than two per column): the per-node "
            "regressions are poorly determined; record longer or more varied trajectories")))
    if noise_ratio > HIGH_NOISE:
        w.append(DiscoveryWarning(code="high-noise", message=(
            f"estimated noise is {noise_ratio:.1%} of the signal's standard deviation (warning above "
            f"{HIGH_NOISE:.0%}): derivative estimates, and hence the scores, are unreliable")))
    med_r2 = float(np.nanmedian(rec.r2)) if np.any(np.isfinite(rec.r2)) else float("nan")
    if np.isfinite(med_r2) and med_r2 < POOR_FIT:
        w.append(DiscoveryWarning(code="poor-fit", severity="serious", message=(
            f"the selected couplings explain little of the derivatives (median R^2 {med_r2:.3g}, warning below "
            f"{POOR_FIT}): the stated dynamics form, its parameters, or full observation may be wrong")))
    med_cond = float(np.median(rec.cond))
    if med_cond > COND_LIMIT:
        w.append(DiscoveryWarning(code="non-identifiable", message=(
            f"the candidate coupling columns are nearly collinear (median condition number {med_cond:.3g}, "
            f"warning above {COND_LIMIT:g}); this happens when nodes synchronise or settle early: the links are "
            "poorly determined by these data")))
    w.append(DiscoveryWarning(code="partial-observation", severity="info", message=(
        "D15 assumes every node acting on the observed nodes is observed; an unobserved node's influence is "
        "attributed to observed nodes and appears as spurious edges (D20 looks for such hidden nodes)")))
    return w


def _num(v: float) -> float | None:
    return float(v) if np.isfinite(v) else None


__all__ = [
    "ENGINE_ID",
    "LIMITATIONS",
    "OPTIONS",
    "NetworkReconstructionEngine",
    "Reconstruction",
    "assumptions_for",
    "otsu_threshold",
    "parse_params",
    "reconstruct",
    "stlsq_support",
    "survival_scores",
    "trajectory_option",
]
