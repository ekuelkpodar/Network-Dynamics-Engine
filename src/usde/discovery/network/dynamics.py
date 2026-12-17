"""D14 network dynamics discovery: known network, unknown node term ``f`` and coupling term ``g``.

The data are node time series (one column per node and state, see :mod:`.common`) and
a KNOWN graph (a stored graph dataset, option ``graph_dataset``, or an inline edge list,
option ``edges``). The engine looks for

    d s_i / dt = f_s(x_i) + sum_j w_ij g_s(x_i, x_j)

with ``f`` and ``g`` SHARED by all nodes (the convention of
:func:`usde.simulation.ode.network_rhs` and of :class:`~usde.candidates.CandidateModel`
kind ``network-ode``).

**Library.** Node terms: a constant and the monomials of the node's own states up to
``node_degree`` (``node_library`` may add ``fourier``: ``sin`` and ``cos`` of each
state). Coupling terms: by default, for every state ``s``, ``s_j - s_i``, ``s_j``,
``s_i*s_j``, ``sin(s_j - s_i)`` and ``s_j**2``, or the user's ``coupling_terms``.
Each coupling column is summed over the neighbours: the column of term ``g_k`` at
node ``i`` and time ``t`` is ``sum_j w_ij g_k(x_i(t), x_j(t))``. A coupling term that
does not depend on the neighbour (``s_i`` alone) is refused: summed over neighbours it
is ``degree_i * s_i``, a node term scaled by the degree, and would be confused with one.

**Per-node constants.** With ``node_intercepts = "per-node"`` the constant node term is
replaced by one free constant per node (for instance the natural frequencies ``omega_i``
of Kuramoto oscillators). They are projected out of the regression (each node's rows
are centred on the training block, Frisch-Waugh-Lovell), so they are never thresholded,
and recovered afterwards as each node's mean residual. In the candidate model they are
one parameter with a value per node.

**Fitting** reuses D12 (:mod:`usde.discovery.dynamics.builtin`): rows of all nodes and
training times are pooled, columns are scaled to unit RMS, an STLSQ path over
:data:`~usde.discovery.dynamics.engine.THRESHOLDS` and the best-subset refinement give
candidate systems, each refitted by least squares.

**Ranking.** Every candidate system is simulated on the known graph with
:func:`usde.simulation.ode.network_rhs` from the observed state at the first validation
sample (of each trajectory) and compared with the observed validation block (the next
20 % of each trajectory after the first 60 %): the error is the mean over states of
RMSE(simulated - observed, over times and nodes) / sd(state on the training block). The
Pareto front is taken over (validation error, active terms); the recommendation is chosen
by D12's rule (:func:`usde.discovery.dynamics.engine.recommend`). The test block (the
last 20 %) is scored once, for the recommendation only.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...candidates import CandidateModel, CandidateParameter
from ...expressions import (
    Binary,
    Const,
    Expr,
    ExpressionError,
    Var,
    complexity,
    free_constants,
    parse,
    sum_of,
    to_dict,
    to_infix,
    to_latex,
    variables,
)
from ...ingestion.readers import LoadedData
from ...schemas import (
    BackendRun,
    CandidateEquation,
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryEngineSpec,
    DiscoveryResult,
    DiscoveryWarning,
    Metrics,
    ParameterEstimate,
    ResourceEstimate,
)
from ...simulation.ode import NetworkTerms, integrate, network_rhs
from ...validation import pareto_front
from ..base import RunContext, opt_float, opt_int, opt_list, opt_str
from ..dynamics import builtin
from ..dynamics.engine import ABS_TOL, REL_TOL, THRESHOLDS, SystemIdentificationEngine, recommend
from ..dynamics.library import Term, fourier_term, monomial, polynomial_powers
from . import gnn_sr
from .common import (
    DEFAULT_MAX_NODES,
    MAX_NODES_CEILING,
    NodeGraph,
    NodeSeries,
    graph_from_edges,
    graph_from_loaded,
    node_derivatives,
    opt_bool,
    pair_sum,
    prepare,
    select,
)
from .joint import LIMITATIONS as JOINT_LIMITATIONS
from .joint import OPTIONS as JOINT_OPTIONS
from .joint import TASK as JOINT_TASK
from .joint import JointNetworkDynamicsEngine
from .nd2 import ND2Adapter
from .reconstruction import trajectory_option

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

ENGINE_ID = "D14"
TASKS: tuple[str, ...] = ("network", "network-dynamics", "network-and-dynamics")
DERIVATIVES: tuple[str, ...] = ("savgol", "spline", "fd", "tv")
NODE_LIBRARIES: tuple[str, ...] = ("constant", "polynomial", "fourier")
BACKENDS: tuple[str, ...] = ("builtin-stlsq", "nd2", "gnn-sr")
#: warnings
FEW_NODES = 5
SAMPLES_PER_TERM = 10
HIGH_NOISE = 0.10
POOR_FIT = 0.5
#: a simulation stops (as failed) when a state leaves the training range by this many ranges
BLOWUP_RANGES = 10.0
#: a simulation stops (as failed) after this many right-hand-side evaluations
MAX_RHS_CALLS = 20_000

RANKING_RULE = (
    "Every candidate system is simulated on the known graph from the observed state at the first validation "
    "sample of each trajectory and compared with the observed validation block: the validation error is the "
    "mean over states of RMSE(simulated - observed, over times and nodes) / sd(state on the training block); a "
    "failed or diverging simulation has infinite error. The Pareto front is taken over (validation error, "
    "number of active terms). The recommendation is the front member with the fewest active terms whose "
    f"validation error is at most (1 + {REL_TOL}) x the best validation error + {ABS_TOL}; ties go to the lower "
    "validation error. The test block is scored once, for the recommendation only, after this ranking."
)

OPTIONS: dict[str, str] = {
    "graph_dataset": "id of a stored graph dataset (kind network) holding the known graph; node labels must match "
                     "the node part of the column names (x_<node>)",
    "graph_dataset_version": "version (or unique prefix) of graph_dataset; default the latest",
    "edges": "the known graph inline: [[source, target], ...] or [[source, target, weight], ...] (instead of "
             "graph_dataset)",
    "directed": "for inline edges: true if they are directed source -> target (default false)",
    "node_library": "list from constant, polynomial, fourier (default ['constant', 'polynomial'])",
    "node_degree": "largest degree of the node polynomial, 1 to 3 (default 2)",
    "node_intercepts": "shared (default: one constant term for all nodes) or per-node (one free constant per node, "
                       "e.g. Kuramoto natural frequencies)",
    "coupling_terms": "list of coupling terms over <state>_i and <state>_j; default per state s: s_j - s_i, s_j, "
                      "s_i*s_j, sin(s_j - s_i), s_j**2",
    "derivative": "savgol (default), spline, fd or tv: how dx/dt is estimated on the training block",
    "resample": "true to let savgol and tv run on irregular samples by resampling (default false)",
    "threshold": "one sparsity threshold (scaled units, as D12); default the D12 grid, chosen by validation",
    "refine": "true (default) to add D12's best-subset refinement candidates",
    "trajectory_column": "a column naming the trajectory (run) of each row, for data with several runs",
    "max_nodes": f"refuse more nodes than this (default {DEFAULT_MAX_NODES}, at most {MAX_NODES_CEILING})",
    "nd2_checkpoint": "path of an ND2 checkpoint for backend nd2 (interface only; never downloaded)",
}

LIMITATIONS = [
    "Finds candidate dynamics consistent with these data on the given graph; the graph is taken as correct "
    "and complete.",
    "f and g are shared by all nodes (except per-node constants); heterogeneous node dynamics are not modelled.",
    "Coupling is additive and pairwise; terms outside the library are never found.",
    "Unobserved nodes (graph nodes without a time series) make the coupling sums incomplete.",
    "Derivative estimates bias coefficients when sampling is coarse or noise high.",
    "The ND2 foundation-model backend is an interface only and is reported as unavailable.",
]


@dataclass
class _Opts:
    graph_dataset: str | None
    graph_version: str | None
    edges: Any
    directed: bool
    node_library: list[str]
    node_degree: int
    per_node: bool
    coupling_texts: list[str] | None
    derivative: str
    resample: bool
    threshold: float | None
    refine: bool
    trajectory_column: str | None
    max_nodes: int
    backends: list[str]
    nd2_checkpoint: str | None


@dataclass(eq=False)
class _System:
    support: BoolArray  # (n_terms, n_states)
    coef: FloatArray
    origin: str
    n_active: int = 0
    error: float = float("inf")
    intercepts: FloatArray | None = None  # (n_states, n_nodes) for per-node constants
    details: dict[str, Any] = field(default_factory=dict)


def _options(config: DiscoveryConfiguration) -> _Opts:
    o = config.options
    unknown = sorted(set(o) - set(OPTIONS))
    if unknown:
        raise ValueError(f"unknown option(s) {unknown}; D14 options: {sorted(OPTIONS)}")
    gds = o.get("graph_dataset")
    if gds is not None and (not isinstance(gds, str) or not gds):
        raise ValueError("option 'graph_dataset' must be a dataset id")
    gver = o.get("graph_dataset_version")
    if gver is not None and not isinstance(gver, str):
        raise ValueError("option 'graph_dataset_version' must be text")
    edges = o.get("edges")
    if gds is not None and edges is not None:
        raise ValueError("give the graph either as graph_dataset or as edges, not both")
    coupling = o.get("coupling_terms")
    if coupling is not None and (not isinstance(coupling, list) or not coupling
                                 or not all(isinstance(c, str) for c in coupling)):
        raise ValueError("option 'coupling_terms' must be a non-empty list of expression texts")
    thr_raw = o.get("threshold")
    backends = list(config.backends) or ["builtin-stlsq"]
    bad = [b for b in backends if b not in BACKENDS]
    if bad:
        raise ValueError(f"unknown backend(s) {bad}; D14 backends: {list(BACKENDS)}")
    ck = o.get("nd2_checkpoint")
    if ck is not None and not isinstance(ck, str):
        raise ValueError("option 'nd2_checkpoint' must be a path")
    return _Opts(
        graph_dataset=gds, graph_version=gver, edges=edges, directed=opt_bool(o, "directed", False),
        node_library=opt_list(o, "node_library", ["constant", "polynomial"], set(NODE_LIBRARIES)),
        node_degree=opt_int(o, "node_degree", 2, 1, 3),
        per_node=opt_str(o, "node_intercepts", "shared", {"shared", "per-node"}) == "per-node",
        coupling_texts=None if coupling is None else list(coupling),
        derivative=opt_str(o, "derivative", "savgol", set(DERIVATIVES)),
        resample=opt_bool(o, "resample", False),
        threshold=None if thr_raw is None else opt_float(o, "threshold", 0.1, 1e-8, 1e3),
        refine=opt_bool(o, "refine", True), trajectory_column=trajectory_option(o),
        max_nodes=opt_int(o, "max_nodes", DEFAULT_MAX_NODES, 2, MAX_NODES_CEILING),
        backends=backends, nd2_checkpoint=ck)


def default_coupling_terms(states: Sequence[str]) -> list[str]:
    """The default coupling library (module docstring)."""
    out: list[str] = []
    for s in states:
        out += [f"{s}_j - {s}_i", f"{s}_j", f"{s}_i*{s}_j", f"sin({s}_j - {s}_i)", f"{s}_j**2"]
    return out


def build_libraries(states: Sequence[str], opts: _Opts) -> tuple[list[Term], list[Term]]:
    """Node terms (over plain state names) and coupling terms (over ``<s>_i``, ``<s>_j``)."""
    node: list[Term] = []
    if "constant" in opts.node_library and not opts.per_node:
        node.append(Term("1", Const(1.0, True), "bias"))
    if "polynomial" in opts.node_library:
        for p in polynomial_powers(len(states), opts.node_degree)[1:]:
            label, expr = monomial(states, p)
            assert expr is not None
            node.append(Term(label, expr, "node"))
    if "fourier" in opts.node_library:
        for s in states:
            for kind in ("sin", "cos"):
                tm = fourier_term(s, 1, kind)
                node.append(Term(tm.label, tm.expr, "node"))
    texts = opts.coupling_texts if opts.coupling_texts is not None else default_coupling_terms(states)
    pair = {f"{s}_i" for s in states} | {f"{s}_j" for s in states}
    neighbours = {f"{s}_j" for s in states}
    coupling: list[Term] = []
    seen: set[str] = set()
    for text in texts:
        expr = parse(text, variables=pair)
        if not variables(expr) & neighbours:
            raise ValueError(f"coupling term {text!r} does not depend on the neighbour (<state>_j); summed over "
                             "neighbours it would be a node term scaled by the degree")
        key = to_infix(expr)
        if key in seen:
            raise ValueError(f"coupling term {text!r} is listed twice")
        seen.add(key)
        coupling.append(Term(text.strip(), expr, "coupling"))
    return node, coupling


class NetworkDynamicsEngine:
    """D14: sparse discovery of shared node and coupling terms on a known graph.

    ``graph`` (a :class:`~.common.NodeGraph` in the series' node order, or a loaded graph
    dataset) and ``datasets`` (a :class:`~usde.datasets.DatasetStore` used to resolve option
    ``graph_dataset``; default the store at the USDE data root) may be given for direct use.
    """

    def __init__(self, graph: NodeGraph | LoadedData | None = None, datasets: Any = None) -> None:
        self._graph = graph
        self._datasets = datasets

    def metadata(self) -> DiscoveryEngineSpec:
        ok, why = ND2Adapter().available()
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="Network dynamics discovery", package="networks", status="implemented",
            summary="Known network, unknown dynamics: sparse candidate node terms f(x_i) and coupling terms "
                    "g(x_i, x_j) shared by all nodes, ranked by forward simulation on the graph.",
            data_kinds=["network", "time-series"],
            backends=["builtin-stlsq", "nd2 (available)" if ok else f"nd2 (unavailable: {why})",
                      "gnn-sr (available)" if gnn_sr.available()[0] else f"gnn-sr (unavailable: {gnn_sr.available()[1]})"],
            options={**OPTIONS, **{k: v for k, v in JOINT_OPTIONS.items() if k not in OPTIONS}},
            limitations=list(LIMITATIONS) + [f"network-and-dynamics: {x}" for x in JOINT_LIMITATIONS],
            status_reason="tested on graph diffusion and Kuramoto on Erdos-Renyi graphs (see "
                          "docs/NETWORK_DISCOVERY.md); task network-and-dynamics (unknown graph and dynamics, "
                          "alternating D15 and D14) is checked by usde bench --task4")

    # ----------------------------------------------------------- compatibility

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        if config.objective.task == JOINT_TASK:
            return JointNetworkDynamicsEngine().check_compatibility(data, config)
        reasons: list[str] = []
        warnings: list[str] = []
        if data.kind not in ("time-series", "table"):
            reasons.append(f"needs node time series (a table with a time column), got {data.kind}"
                           + ("; give the graph as option graph_dataset and the node time series as the dataset"
                              if data.kind == "network" else ""))
        if config.objective.task not in TASKS:
            reasons.append(f"D14 does network dynamics discovery (task {' or '.join(TASKS)}), not "
                           f"{config.objective.task}")
        try:
            opts = _options(config)
        except (ValueError, ExpressionError) as e:
            return Compatibility(engine_id=ENGINE_ID, compatible=False, reasons=[*reasons, str(e)])
        if self._graph is None and opts.graph_dataset is None and opts.edges is None:
            reasons.append("D14 needs the known graph: give option graph_dataset (a stored graph dataset) or edges")
        if "nd2" in opts.backends and not ({"builtin-stlsq", "gnn-sr"} & set(opts.backends)):
            ok, why = ND2Adapter(opts.nd2_checkpoint).available()
            if not ok:
                reasons.append(f"backend nd2 is unavailable: {why}")
        if "gnn-sr" in opts.backends and "builtin-stlsq" not in opts.backends:
            ok, why = gnn_sr.available()
            if not ok:
                reasons.append(f"backend gnn-sr is unavailable: {why}")
        if data.kind in ("time-series", "table"):
            _, states, nodes, r = select(data, config, opts.max_nodes, opts.trajectory_column)
            reasons += r
            if states and "gnn-sr" in opts.backends and len(states) > 1:
                reasons.append("backend gnn-sr models one state only")
            if states:
                try:
                    build_libraries(states, opts)
                except (ValueError, ExpressionError) as e:
                    reasons.append(str(e))
            if nodes and len(nodes) < FEW_NODES:
                warnings.append(f"only {len(nodes)} nodes: coupling terms are poorly determined")
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons, warnings=warnings)

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        if config.objective.task == JOINT_TASK:
            return JointNetworkDynamicsEngine().estimate_resources(data, config)
        n_t = 0 if data.frame is None else len(data.frame)
        try:
            nodes = select(data, config, MAX_NODES_CEILING)[2]
        except Exception:
            nodes = []
        n = max(1, len(nodes))
        secs = 2.0 + 40 * (0.05 + n_t * n * 2e-6) + n * 0.02
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=round(60 + n_t * n * 12 * 8 * 4 / 1e6, 1),
                                notes=["forward simulation of each candidate on the graph dominates"])

    # ------------------------------------------------------------------- run

    def _resolve_graph(self, opts: _Opts, series: NodeSeries,
                       data_root: Path | None = None) -> tuple[NodeGraph, list[str], dict[str, Any]]:
        if self._graph is not None:
            if isinstance(self._graph, NodeGraph):
                if self._graph.n_nodes != series.n_nodes:
                    raise ValueError("the given graph has a different number of nodes than the data")
                return self._graph, [], {"source": "given to the engine"}
            g, w, f = graph_from_loaded(self._graph, series.node_ids)
            return g, w, {"source": "given to the engine", **f}
        if opts.edges is not None:
            g, w, f = graph_from_edges(opts.edges, series.node_ids, opts.directed)
            return g, w, {"source": "option edges", **f}
        assert opts.graph_dataset is not None
        store = self._datasets
        if store is None:
            from ...datasets import DatasetStore

            store = DatasetStore(data_root / "datasets") if data_root is not None else DatasetStore()
        loaded = store.load(opts.graph_dataset, opts.graph_version)
        version = store.resolve_version(opts.graph_dataset, opts.graph_version).version
        g, w, f = graph_from_loaded(loaded, series.node_ids)
        return g, w, {"source": "graph dataset", "dataset_id": opts.graph_dataset, "version": version, **f}

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        if config.objective.task == JOINT_TASK:
            return JointNetworkDynamicsEngine().run(data, config, ctx)
        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("D14 cannot run on these data: " + "; ".join(comp.reasons))
        opts = _options(config)
        ctx.report(0.0, "preparing data")
        warnings: list[DiscoveryWarning] = []
        runs: list[BackendRun] = []
        if "nd2" in opts.backends:
            runs.append(ND2Adapter(opts.nd2_checkpoint).status())
        series = prepare(data, config, opts.max_nodes, opts.trajectory_column)
        graph, gwarn, ginfo = self._resolve_graph(opts, series, ctx.data_root)
        for w in gwarn:
            warnings.append(DiscoveryWarning(code="partial-observation", severity="serious", message=w))
        if ginfo.get("n_isolated_series_nodes"):
            warnings.append(DiscoveryWarning(code="isolated-nodes", severity="info", message=(
                f"{ginfo['n_isolated_series_nodes']} node(s) with a time series have no edge in the graph; they "
                "only inform the node term")))
        if series.n_dropped:
            warnings.append(DiscoveryWarning(code="rows-dropped", severity="info", message=(
                f"{series.n_dropped} row(s) with a missing value were dropped")))
        states = series.states
        m, n = len(states), series.n_nodes
        tr, va, te = _blocks(series.segments)
        if any(len(v) < 2 for v in va) or any(len(v) < 2 for v in te):
            raise ValueError("every trajectory needs enough rows for a validation and a test block")
        tr_all = np.concatenate(tr)
        split_summary: dict[str, Any] = {
            "kind": "blocked within each trajectory (60 % train, 20 % validation, 20 % test)",
            "trajectories": len(series.segments), "n_train": int(tr_all.size),
            "n_validation": int(sum(len(v) for v in va)), "n_test": int(sum(len(v) for v in te)),
            "rows_used": int(series.t.size), "rows_dropped": series.n_dropped, "time_column": series.time_column}

        # ------------------------------------------- derivatives (train only)
        ctx.report(0.05, "estimating derivatives on the training blocks")
        segs_tr: list[tuple[int, int]] = []
        k0 = 0
        for idx in tr:
            segs_tr.append((k0, k0 + len(idx)))
            k0 += len(idx)
        t_tr = series.t[tr_all]
        x_tr = series.x[tr_all]
        xdot, noise, dwarn, dsum = node_derivatives(t_tr, x_tr, opts.derivative, opts.resample, ctx.check, segs_tr)
        for w in dwarn[:5]:
            warnings.append(DiscoveryWarning(code="derivative", message=w))
        sd_state = np.array([float(np.std(x_tr[:, a, :])) for a in range(m)])
        sd_state = np.where(sd_state > 0, sd_state, 1.0)
        noise_ratio = {s: float(np.median(noise[a]) / sd_state[a]) for a, s in enumerate(states)}

        # ------------------------------------------------------------ library
        node_terms, coup_terms = build_libraries(states, opts)
        gnn_details: dict[str, Any] | None = None
        if "gnn-sr" in opts.backends:
            ok, why = gnn_sr.available()
            t_g = time.monotonic()
            if not ok:
                runs.append(BackendRun(backend="gnn-sr", status="unavailable", message=why))
                gnn_details = {"status": "unavailable", "reason": why}
            else:
                ctx.report(0.1, "training the graph network (gnn-sr)")
                gres = gnn_sr.propose(x_tr[:, 0, :], xdot[:, 0, :], graph, states[0], per_node=opts.per_node,
                                      seed=config.seed, check=ctx.check)
                gnn_details = {"status": "ok", **gres.as_dict()}
                for code, msg in gres.warnings:
                    warnings.append(DiscoveryWarning(code=code, message=f"gnn-sr: {msg}"))
                proposed: list[Term] = []
                if gres.proposal is not None and gres.proposal_expr is not None:
                    pexpr = parse(gres.proposal, variables={f"{states[0]}_i", f"{states[0]}_j"})
                    if to_infix(pexpr) not in {to_infix(tm.expr) for tm in coup_terms}:
                        proposed = [Term(gres.proposal, pexpr, "coupling")]
                    gnn_details["in_library_already"] = not proposed
                coup_terms = (coup_terms if "builtin-stlsq" in opts.backends else []) + proposed
                if not coup_terms and gres.proposal is not None:  # gnn-sr alone, proposal already standard
                    pexpr = parse(gres.proposal, variables={f"{states[0]}_i", f"{states[0]}_j"})
                    coup_terms = [Term(gres.proposal, pexpr, "coupling")]
                runs.append(BackendRun(backend="gnn-sr", status="ok", seconds=time.monotonic() - t_g,
                                       n_candidates=1 if gres.proposal else 0,
                                       message=f"proposed coupling term {gres.proposal!r}" if gres.proposal
                                       else "no proposal"))
        terms = node_terms + coup_terms
        theta = self._theta(node_terms, coup_terms, states, x_tr, t_tr, graph)
        if not np.all(np.isfinite(theta)):
            raise ValueError("a library term is not finite on the training data")
        y = np.column_stack([xdot[:, a, :].reshape(-1) for a in range(m)])
        node_of_row = np.tile(np.arange(n), t_tr.size)
        if opts.per_node:
            theta_fit, y_fit = _centre_by_node(theta, node_of_row, n), _centre_by_node(y, node_of_row, n)
        else:
            theta_fit, y_fit = theta, y
        warnings += SystemIdentificationEngine._identifiability(theta_fit, terms, theta_fit.shape[0])

        # ------------------------------------------- candidate systems (train only)
        ctx.report(0.2, "fitting sparse models (builtin STLSQ)")
        t0 = time.monotonic()
        thresholds = [opts.threshold] if opts.threshold is not None else [float(v) for v in THRESHOLDS]
        theta_n, y_n, _, _ = builtin.scale(theta_fit, y_fit)
        systems: list[_System] = []
        seen: set[bytes] = set()
        path = builtin.stlsq_path(theta_n, y_n, thresholds, ctx.check)
        for lam, sup in path:
            if sup.tobytes() in seen:
                continue
            seen.add(sup.tobytes())
            systems.append(_System(sup, builtin.refit(theta_fit, y_fit, sup), f"STLSQ threshold {lam:.4g}"))
        refine = opts.refine and opts.threshold is None
        if refine:
            ctx.report(0.3, "refining supports")
            per_state = []
            for a in range(m):
                seeds = {tuple(int(i) for i in np.flatnonzero(s[:, a])) for _, s in path}
                per_state.append(builtin.best_subsets(theta_n, y_n[:, a], seeds, ctx.check))
            for tau, sup in builtin.tolerance_supports(per_state, len(terms)):
                if sup.tobytes() in seen:
                    continue
                seen.add(sup.tobytes())
                systems.append(_System(sup, builtin.refit(theta_fit, y_fit, sup), f"refinement tolerance {tau:g}"))
        for sy in systems:
            sy.n_active = int(sy.support.sum())
            if opts.per_node:
                resid = y - theta @ sy.coef
                sy.intercepts = np.stack([np.bincount(node_of_row, weights=resid[:, a], minlength=n)
                                          / np.bincount(node_of_row, minlength=n) for a in range(m)])
        runs.insert(0, BackendRun(backend="builtin-stlsq", status="ok", seconds=round(time.monotonic() - t0, 3),
                                  n_candidates=len(systems)))

        # ------------------------------------------------ ranking (validation)
        lo = np.array([float(np.min(x_tr[:, a, :])) for a in range(m)])
        hi = np.array([float(np.max(x_tr[:, a, :])) for a in range(m)])
        span = np.where(hi - lo > 0, hi - lo, np.abs(hi) + 1.0)
        bounds = (lo - BLOWUP_RANGES * span, hi + BLOWUP_RANGES * span)
        for k, sy in enumerate(systems):
            ctx.report(0.35 + 0.4 * k / max(1, len(systems)), f"simulating candidate {k + 1}/{len(systems)}")
            sy.error = self._block_error(sy, terms, states, series, va, graph, bounds, sd_state, ctx)[0]
        finite = [i for i, sy in enumerate(systems) if np.isfinite(sy.error)]
        if not finite:
            warnings.append(DiscoveryWarning(code="no-candidates", severity="serious", message=(
                "no candidate system could be simulated over the validation block")))
            return DiscoveryResult(engine_id=ENGINE_ID, configuration=config, ranking_rule=RANKING_RULE,
                                   backends=runs, warnings=warnings, split_summary=split_summary,
                                   details={"graph": ginfo, "derivative": dsum})
        front = pareto_front([(sy.error, float(sy.n_active)) for sy in systems])
        rec_f = recommend([systems[i].error for i in front], [systems[i].n_active for i in front])
        assert rec_f is not None
        rec_index = front[rec_f]
        rec = systems[rec_index]

        ctx.report(0.8, "scoring the recommendation on the test block")
        test_err, test_per = self._block_error(rec, terms, states, series, te, graph, bounds, sd_state, ctx)
        val_err, val_per = self._block_error(rec, terms, states, series, va, graph, bounds, sd_state, ctx)

        # ------------------------------------------------------- the output
        model = self._candidate_model(rec, node_terms, coup_terms, states, series, opts, config, ginfo)
        out: list[CandidateEquation] = []
        rec_ids: list[str] = []
        rows: list[dict[str, Any]] = []
        for k in front:
            sy = systems[k]
            sid = f"sys-{k + 1:03d}"
            ids: list[str] = []
            for a, s in enumerate(states):
                expr = _display_equation(sy, terms, a, opts.per_node)
                params = [ParameterEstimate(name=f"{terms[int(i)].origin}:{terms[int(i)].label}",
                                            value=float(sy.coef[i, a])) for i in np.flatnonzero(sy.support[:, a])]
                mt = Metrics(n_train=int(tr_all.size), n_validation=split_summary["n_validation"],
                             n_test=split_summary["n_test"], extra={"system_validation_error": float(sy.error)})
                if k == rec_index:
                    mt.nrmse_validation = val_per.get(s)
                    mt.extra["nrmse_test"] = test_per.get(s)
                eid = f"{sid}-{s}"
                out.append(CandidateEquation(
                    id=eid, expression=to_dict(expr), infix=to_infix(expr), latex=to_latex(expr),
                    lhs=f"d{s}_i/dt", complexity=complexity(expr), n_constants=len(free_constants(expr)),
                    parameters=params, metrics=mt, backend="builtin-stlsq", on_pareto_front=True,
                    recommended=k == rec_index))
                ids.append(eid)
            if k == rec_index:
                rec_ids = ids
            rows.append({"id": sid, "origin": sy.origin, "n_active": sy.n_active,
                         "validation_error": float(sy.error), "equations": ids, "recommended": k == rec_index})
        warnings += self._quality(series, rec, noise_ratio, tr_all.size * n, val_err)
        # holding every node at its first validation value as a yardstick (as D12): if it is within the
        # recommendation tolerance, the validation block cannot tell candidates apart
        sq = np.zeros(m)
        cnt = 0
        for idx in va:
            obs = series.x[idx]
            sq += np.sum((obs - obs[0]) ** 2, axis=(0, 2))
            cnt += obs.shape[0] * n
        const_err = float(np.mean(np.sqrt(sq / cnt) / sd_state))
        best_err = min(systems[i].error for i in finite)
        if const_err <= (1.0 + REL_TOL) * best_err + ABS_TOL:
            warnings.append(DiscoveryWarning(code="uninformative-validation", severity="serious", message=(
                f"holding every node at its first validation value (error {const_err:.3g}) is within the "
                f"recommendation tolerance of the best candidate ({best_err:.3g}): the validation block hardly "
                "changes (for example a network that has reached consensus or synchrony), so the ranking cannot "
                "tell candidates apart. Use data that still change after the first 60 % of the samples, or "
                "several runs (option trajectory_column).")))
        ctx.report(1.0, "done")
        rec_terms = {s: {"node": {terms[int(i)].label: float(rec.coef[i, a]) for i in np.flatnonzero(rec.support[:, a])
                                  if terms[int(i)].origin != "coupling"},
                         "coupling": {terms[int(i)].label: float(rec.coef[i, a])
                                      for i in np.flatnonzero(rec.support[:, a])
                                      if terms[int(i)].origin == "coupling"}}
                     for a, s in enumerate(states)}
        details: dict[str, Any] = {
            "states": states, "node_ids": series.node_ids, "time_column": series.time_column,
            "candidate_model": model.model_dump(),
            "recommended_system": f"sys-{rec_index + 1:03d}", "recommended_equations": rec_ids,
            "recommended_terms": rec_terms,
            "pareto": [{"system": f"sys-{k + 1:03d}", "validation_error": float(systems[k].error),
                        "n_active": systems[k].n_active} for k in front],
            "systems": rows,
            "all_systems": [{"id": f"sys-{k + 1:03d}", "origin": sy.origin, "n_active": sy.n_active,
                             "validation_error": _num(sy.error), "on_front": k in set(front)}
                            for k, sy in enumerate(systems)],
            "graph": ginfo,
            "library": {"node": [tm.label for tm in node_terms], "coupling": [tm.label for tm in coup_terms],
                        "node_degree": opts.node_degree, "node_library": opts.node_library,
                        "node_intercepts": "per-node" if opts.per_node else "shared"},
            "derivative": dsum, "noise_ratio": noise_ratio, "thresholds": thresholds, "refinement": refine,
            "validation": {"error": _num(val_err), "per_state_nrmse": val_per},
            "test": {"error": _num(test_err), "per_state_nrmse": test_per,
                     "policy": "test block scored once, recommendation only, after ranking"},
            "ranking_metric": "forward-simulation normalised RMSE on the validation block (all nodes)",
        }
        if gnn_details is not None:
            rec_coup = rec_terms[states[0]]["coupling"]
            gnn_details["proposal_selected"] = gnn_details.get("proposal") in rec_coup
            details["gnn_sr"] = gnn_details
        if opts.per_node and rec.intercepts is not None:
            details["per_node_constants"] = {s: {series.node_ids[i]: float(rec.intercepts[a, i]) for i in range(n)}
                                             for a, s in enumerate(states)}
        return DiscoveryResult(engine_id=ENGINE_ID, configuration=config, candidates=out,
                               recommended_id=rec_ids[0] if rec_ids else None, ranking_rule=RANKING_RULE,
                               backends=runs, warnings=warnings, split_summary=split_summary, details=details)

    # ------------------------------------------------------------ stages

    @staticmethod
    def _theta(node_terms: Sequence[Term], coup_terms: Sequence[Term], states: Sequence[str], x: FloatArray,
               t: FloatArray, graph: NodeGraph) -> FloatArray:
        """Library matrix, rows ordered (time, node): node terms, then neighbour sums of coupling terms."""
        from ...expressions import evaluate

        n_t, _, n = x.shape
        env: dict[str, Any] = {"t": t[:, None]}
        for a, s in enumerate(states):
            env[s] = x[:, a, :]
        cols: list[FloatArray] = []
        for tm in node_terms:
            cols.append(np.broadcast_to(evaluate(tm.expr, env), (n_t, n)).reshape(-1).astype(np.float64))
        rows, nb = graph.rows, graph.indices
        pair_env: dict[str, Any] = {"t": t[:, None]}
        for a, s in enumerate(states):
            pair_env[f"{s}_i"] = x[:, a, :][:, rows]
            pair_env[f"{s}_j"] = x[:, a, :][:, nb]
        for tm in coup_terms:
            vals = np.broadcast_to(evaluate(tm.expr, pair_env), (n_t, graph.n_edges)).astype(np.float64)
            cols.append(pair_sum(vals, graph).reshape(-1))
        return np.column_stack(cols) if cols else np.zeros((n_t * n, 0))

    @staticmethod
    def _network_terms(sy: _System, terms: Sequence[Term], states: Sequence[str]) -> dict[str, NetworkTerms]:
        out: dict[str, NetworkTerms] = {}
        for a, s in enumerate(states):
            node_parts: list[Expr] = []
            coup_parts: list[Expr] = []
            for i in np.flatnonzero(sy.support[:, a]):
                tm = terms[int(i)]
                c = Const(float(sy.coef[i, a]), False)
                part: Expr = c if tm.origin == "bias" else Binary("mul", c, tm.expr)
                (coup_parts if tm.origin == "coupling" else node_parts).append(part)
            if sy.intercepts is not None:
                node_parts.append(Var(f"w__{s}"))
            out[s] = NetworkTerms(sum_of(node_parts) if node_parts else None,
                                  sum_of(coup_parts) if coup_parts else None)
        return out

    def _block_error(self, sy: _System, terms: Sequence[Term], states: Sequence[str], series: NodeSeries,
                     blocks: Sequence[NDArray[np.int64]], graph: NodeGraph, bounds: tuple[FloatArray, FloatArray],
                     sd: FloatArray, ctx: RunContext) -> tuple[float, dict[str, float | None]]:
        """Mean normalised simulation error over the blocks, and per state."""
        nt = self._network_terms(sy, terms, states)
        params: dict[str, Any] = {}
        if sy.intercepts is not None:
            params = {f"w__{s}": sy.intercepts[a] for a, s in enumerate(states)}
        try:
            f = network_rhs(nt, list(states), params, graph)
        except ExpressionError:
            return float("inf"), {s: None for s in states}
        m, n = len(states), series.n_nodes
        lo = np.repeat(bounds[0], n)
        hi = np.repeat(bounds[1], n)
        sq = np.zeros(m)
        count = 0
        calls = [0]

        def guarded(t: float, yv: FloatArray) -> FloatArray:
            calls[0] += 1
            if calls[0] % 500 == 0:
                ctx.check()
            if calls[0] > MAX_RHS_CALLS:
                raise FloatingPointError("too many right-hand-side evaluations")
            if np.any(yv < lo) or np.any(yv > hi):
                raise FloatingPointError("the simulation left the range of the data")
            return f(t, yv)

        for idx in blocks:
            calls[0] = 0
            obs = series.x[idx]  # (len, m, n)
            y0 = obs[0].reshape(-1)  # state-major
            traj = integrate(guarded, y0, series.t[idx], list(states), n_nodes=n, method="LSODA", rtol=1e-6,
                             atol=1e-9 * float(np.max(sd)))
            if not traj.success:
                return float("inf"), {s: None for s in states}
            for a, s in enumerate(states):
                sq[a] += float(np.sum((traj.series[s] - obs[:, a, :]) ** 2))
            count += obs.shape[0] * n
        per = np.sqrt(sq / count) / sd
        err = float(np.mean(per))
        return (err if np.isfinite(err) else float("inf"),
                {s: _num(float(per[a])) for a, s in enumerate(states)})

    @staticmethod
    def _candidate_model(rec: _System, node_terms: Sequence[Term], coup_terms: Sequence[Term],
                         states: Sequence[str], series: NodeSeries, opts: _Opts, config: DiscoveryConfiguration,
                         ginfo: dict[str, Any]) -> CandidateModel:
        terms = list(node_terms) + list(coup_terms)
        params: list[CandidateParameter] = []
        node_eq: dict[str, dict[str, Any]] = {}
        coup_eq: dict[str, dict[str, Any]] = {}
        used = set(states)
        for a, s in enumerate(states):
            node_parts: list[Expr] = []
            coup_parts: list[Expr] = []
            for i in np.flatnonzero(rec.support[:, a]):
                tm = terms[int(i)]
                prefix = "b" if tm.origin == "coupling" else "a"
                name = _unique(f"{prefix}_{s}_{int(i)}", used)
                params.append(CandidateParameter(name=name, value=float(rec.coef[i, a]),
                                                 note=f"coefficient of {'coupling' if prefix == 'b' else 'node'} "
                                                      f"term {tm.label} in d{s}_i/dt"))
                part: Expr = Var(name) if tm.origin == "bias" else Binary("mul", Var(name), tm.expr)
                (coup_parts if prefix == "b" else node_parts).append(part)
            if rec.intercepts is not None:
                name = _unique(f"w_{s}", used)
                params.append(CandidateParameter(name=name, value=[float(v) for v in rec.intercepts[a]],
                                                 note=f"per-node constant of d{s}_i/dt, in node order "
                                                      f"{series.node_ids[:5]}..."))
                node_parts.append(Var(name))
            if node_parts:
                node_eq[s] = to_dict(sum_of(node_parts))
            if coup_parts:
                coup_eq[s] = to_dict(sum_of(coup_parts))
        if not node_eq and not coup_eq:
            node_eq[states[0]] = to_dict(Const(0.0, True))
        return CandidateModel(
            id="cand-d14-recommended", name="D14 recommended network dynamics: "
            + ", ".join(f"d{s}_i/dt" for s in states), kind="network-ode", states=list(states),
            node_terms=node_eq, coupling_terms=coup_eq, parameters=params,
            provenance={"engine": ENGINE_ID, "backend": "builtin-stlsq", "derivative": opts.derivative,
                        "node_ids": series.node_ids, "graph": ginfo, "dataset": config.dataset.model_dump(),
                        "time_column": series.time_column})

    @staticmethod
    def _quality(series: NodeSeries, rec: _System, noise_ratio: dict[str, float], n_rows: int,
                 val_err: float) -> list[DiscoveryWarning]:
        w: list[DiscoveryWarning] = []
        if series.n_nodes < FEW_NODES:
            w.append(DiscoveryWarning(code="few-nodes", message=(
                f"only {series.n_nodes} nodes (warning below {FEW_NODES}): node and coupling terms are poorly "
                "separated")))
        if rec.n_active and n_rows / rec.n_active < SAMPLES_PER_TERM:
            w.append(DiscoveryWarning(code="few-samples-per-term", message=(
                f"{n_rows} pooled training rows for {rec.n_active} active terms: coefficients are poorly "
                "determined")))
        noisy = {s: r for s, r in noise_ratio.items() if r > HIGH_NOISE}
        if noisy:
            w.append(DiscoveryWarning(code="high-noise", message=(
                "estimated noise relative to the state's spread is above "
                f"{HIGH_NOISE:.0%} for " + ", ".join(f"{s} ({r:.1%})" for s, r in noisy.items()))))
        if np.isfinite(val_err) and val_err > POOR_FIT:
            w.append(DiscoveryWarning(code="partial-observation", message=(
                f"the recommended system's forward simulation is poor (validation error {val_err:.3g}, warning "
                f"above {POOR_FIT}): nodes or states may be unobserved, the graph incomplete, or the library may "
                "lack the right terms")))
        return w


def _blocks(segments: Sequence[tuple[int, int]]) -> tuple[list[NDArray[np.int64]], list[NDArray[np.int64]],
                                                         list[NDArray[np.int64]]]:
    """Row indices of the 60/20/20 blocks of every trajectory."""
    from ...validation import split_indices

    tr, va, te = [], [], []
    for lo, hi in segments:
        a, b, c = split_indices(hi - lo, "blocked")
        tr.append(a + lo)
        va.append(b + lo)
        te.append(c + lo)
    return tr, va, te


def _centre_by_node(a: FloatArray, node_of_row: NDArray[np.int64], n: int) -> FloatArray:
    counts = np.bincount(node_of_row, minlength=n).astype(float)
    out = a.copy()
    for j in range(a.shape[1]):
        means = np.bincount(node_of_row, weights=a[:, j], minlength=n) / np.where(counts > 0, counts, 1.0)
        out[:, j] -= means[node_of_row]
    return out


def _display_equation(sy: _System, terms: Sequence[Term], a: int, per_node: bool) -> Expr:
    parts: list[Expr] = []
    for i in np.flatnonzero(sy.support[:, a]):
        tm = terms[int(i)]
        c = Const(float(sy.coef[i, a]), False)
        parts.append(c if tm.origin == "bias" else Binary("mul", c, tm.expr))
    if per_node:
        parts.append(Var("c_node"))
    return sum_of(parts) if parts else Const(0.0, True)


def _unique(name: str, used: set[str]) -> str:
    out, k = name, 2
    while out in used or out.endswith(("_i", "_j")):
        out, k = f"{name}_{k}", k + 1
    used.add(out)
    return out


def _num(v: float) -> float | None:
    return float(v) if np.isfinite(v) else None


__all__ = ["ENGINE_ID", "LIMITATIONS", "OPTIONS", "RANKING_RULE", "NetworkDynamicsEngine", "build_libraries",
           "default_coupling_terms"]
