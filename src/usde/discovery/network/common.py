"""Shared pieces of the network engines (D14, D15): node time series, derivatives and graphs.

**Node columns.** Network data arrive as one table with a time column and one column
per node and state, named ``<state>_<node>`` (``x_0, x_1, ...`` or ``theta_0, ...``;
the convention of :mod:`usde.synthetic`). The column name is split at its LAST
underscore: ``my_x_12`` is state ``my_x`` at node ``12``. Every state must have a
column for exactly the same nodes. Nodes are ordered numerically when every label is
an integer, else lexicographically.

**Graphs.** A known graph (D14) comes from a stored graph dataset (a
:class:`~usde.ingestion.readers.LoadedData` of kind ``network`` holding a UNDE
``StaticGraph`` and its ``node_labels``) or from an inline edge list. It is converted
to :class:`NodeGraph`, a compressed-row structure in the TIME-SERIES node order whose
row ``i`` lists the nodes ``j`` that act on ``i`` (the neighbours of an undirected
graph; the in-neighbours of a directed one), so that

    d x_i / dt = f(x_i) + sum_j w_ij g(x_i, x_j)

sums over row ``i``. :class:`NodeGraph` has the attributes
:func:`usde.simulation.ode.network_rhs` reads (``n_nodes``, ``indptr``, ``indices``,
``weights``), so candidates are simulated on exactly the graph they were fitted on.
Graph labels are matched to series node labels as text; graph nodes without a series
are reported (partial observation), series nodes without a graph entry are isolated.

**Several trajectories.** One trajectory of a linear network (graph diffusion) only
explores a few directions of state space, so its links are not identifiable from it
(the candidate columns are exactly or nearly collinear). Data may therefore hold several
trajectories, for instance runs from different initial states, told apart by a
trajectory column (option ``trajectory_column``); time restarts in each. Derivatives are
estimated within each trajectory, never across two.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ...derivatives import DerivativeError, estimate_derivative
from ...ingestion.readers import LoadedData
from ...schemas import DiscoveryConfiguration

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: fewest complete rows a network engine accepts
MIN_ROWS = 30
#: default largest number of nodes (option ``max_nodes``); the regression for one node has n - 1
#: candidate columns (D15) and the pooled regression has n_nodes x n_samples rows (D14)
DEFAULT_MAX_NODES = 200
#: hard ceiling of the ``max_nodes`` option
MAX_NODES_CEILING = 2000
#: fewest rows of one trajectory
MIN_SEGMENT = 10


@dataclass
class NodeSeries:
    """Node time series in a fixed node order."""

    time_column: str
    states: list[str]
    node_ids: list[str]
    t: FloatArray
    #: values, shape (n_times, n_states, n_nodes)
    x: FloatArray
    n_dropped: int = 0
    #: row ranges of the trajectories (one range covering every row when there is one trajectory)
    segments: list[tuple[int, int]] = field(default_factory=list)
    #: the trajectory labels, in the order of ``segments``
    segment_ids: list[str] = field(default_factory=list)

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    def column(self, state: str, node: str) -> str:
        return f"{state}_{node}"


@dataclass(frozen=True)
class NodeGraph:
    """A weighted graph in compressed-row form, rows in the time-series node order.

    Row ``i`` holds the nodes ``j`` acting on ``i`` and the weights ``w_ij``. Duck-compatible
    with what :func:`usde.simulation.ode.network_rhs` reads from a UNDE ``StaticGraph``.
    """

    n_nodes: int
    indptr: IntArray
    indices: IntArray
    weights: FloatArray | None

    @property
    def rows(self) -> IntArray:
        """Target node of every stored edge."""
        return np.repeat(np.arange(self.n_nodes, dtype=np.int64), np.diff(self.indptr))

    @property
    def n_edges(self) -> int:
        return int(self.indices.size)

    def weight_array(self) -> FloatArray:
        return np.ones(self.indices.size) if self.weights is None else self.weights

    def degrees(self) -> IntArray:
        return np.diff(self.indptr).astype(np.int64)


def opt_bool(options: dict[str, Any], key: str, default: bool) -> bool:
    v = options.get(key, default)
    if not isinstance(v, bool):
        raise ValueError(f"option {key!r} must be true or false")
    return v


def _is_numeric(s: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))


def _node_key(label: str) -> tuple[int, int, str]:
    return (0, int(label), "") if label.isdigit() else (1, 0, label)


def split_node_columns(columns: Sequence[str], states: Sequence[str] | None = None
                       ) -> tuple[list[str], list[str], list[str]]:
    """``(states, node_ids, reasons)`` from column names ``<state>_<node>`` (see the module docstring)."""
    reasons: list[str] = []
    by_state: dict[str, set[str]] = {}
    for c in columns:
        if "_" not in c:
            continue
        s, _, node = c.rpartition("_")
        if not s or not node:
            continue
        if states is not None and s not in states:
            continue
        by_state.setdefault(s, set()).add(node)
    if states is not None:
        for s in states:
            if s not in by_state:
                reasons.append(f"no node columns '{s}_<node>' for state {s!r}")
        chosen = [s for s in states if s in by_state]
    else:
        chosen = sorted(by_state)
    if not chosen:
        reasons.append("no node columns named <state>_<node> (for example x_0, x_1, ...)")
        return [], [], reasons
    nodes0 = by_state[chosen[0]]
    for s in chosen[1:]:
        if by_state[s] != nodes0:
            reasons.append(f"states {chosen[0]!r} and {s!r} have columns for different nodes")
    for s in chosen:
        if not s.isidentifier() or s == "t" or s.endswith(("_i", "_j")):
            reasons.append(f"state name {s!r} must be an identifier other than 't' not ending in _i or _j")
    return chosen, sorted(nodes0, key=_node_key), reasons


def select(data: LoadedData, config: DiscoveryConfiguration, max_nodes: int, trajectory_column: str | None = None
           ) -> tuple[str | None, list[str], list[str], list[str]]:
    """``(time column, states, node ids, reasons)`` for the network engines' compatibility checks."""
    frame = data.frame
    if frame is None:
        return None, [], [], ["the data have no table"]
    reasons: list[str] = []
    if trajectory_column is not None and trajectory_column not in frame.columns:
        reasons.append(f"trajectory column {trajectory_column!r} is not in the data")
    tcol = config.objective.time_column or data.schema.time_column
    if not tcol:
        reasons.append("no time column: network engines need node time series with a time column")
    elif tcol not in frame.columns:
        reasons.append(f"time column {tcol!r} is not in the data")
    elif not _is_numeric(frame[tcol]):
        reasons.append(f"time column {tcol!r} is not numeric")
    cols = [str(c) for c in frame.columns if c != tcol and c != trajectory_column]
    states, nodes, r = split_node_columns(cols, config.objective.states or None)
    reasons += r
    for s in states:
        for nd in nodes:
            c = f"{s}_{nd}"
            if not _is_numeric(frame[c]):
                reasons.append(f"node column {c!r} is not numeric")
    if len(nodes) > max_nodes:
        reasons.append(f"{len(nodes)} nodes is more than max_nodes = {max_nodes} (raise the option, up to "
                       f"{MAX_NODES_CEILING}, if the run time allows)")
    if states and len(nodes) < 2:
        reasons.append("needs at least two nodes")
    return tcol, states, nodes, reasons


def prepare(data: LoadedData, config: DiscoveryConfiguration, max_nodes: int,
            trajectory_column: str | None = None) -> NodeSeries:
    """The node time series: numeric, sorted by time within each trajectory, rows with a missing value dropped."""
    tcol, states, nodes, reasons = select(data, config, max_nodes, trajectory_column)
    if reasons or tcol is None or data.frame is None:
        raise ValueError("; ".join(reasons) or "no time column")
    cols = [f"{s}_{nd}" for s in states for nd in nodes]
    frame = data.frame[[tcol, *cols]].apply(pd.to_numeric, errors="coerce").astype(float)
    if trajectory_column is not None:
        labels = data.frame[trajectory_column].astype(str)
        groups = list(dict.fromkeys(labels.tolist()))  # order of first appearance
    else:
        labels = pd.Series(["all"] * len(frame), index=frame.index)
        groups = ["all"]
    parts: list[FloatArray] = []
    segments: list[tuple[int, int]] = []
    n_drop = 0
    start = 0
    for gid in groups:
        sub = frame[labels == gid].sort_values(tcol, kind="stable").to_numpy()
        ok = np.all(np.isfinite(sub), axis=1)
        n_drop += int((~ok).sum())
        sub = sub[ok]
        if sub.shape[0] < MIN_SEGMENT:
            raise ValueError(f"trajectory {gid!r} has {sub.shape[0]} complete rows; at least {MIN_SEGMENT} are "
                             "needed per trajectory")
        if np.any(np.diff(sub[:, 0]) <= 0):
            raise ValueError("the time column has repeated values"
                             + (f" in trajectory {gid!r}" if trajectory_column else "")
                             + "; one row per time is needed (several runs need option trajectory_column)")
        parts.append(sub)
        segments.append((start, start + sub.shape[0]))
        start += sub.shape[0]
    arr = np.vstack(parts)
    t = arr[:, 0].copy()
    if t.size < MIN_ROWS:
        raise ValueError(f"needs at least {MIN_ROWS} complete rows, found {t.size}")
    x = arr[:, 1:].reshape(t.size, len(states), len(nodes))
    return NodeSeries(tcol, states, nodes, t, np.ascontiguousarray(x), n_drop, segments, groups)


def node_derivatives(t: FloatArray, x: FloatArray, method: str, resample: bool,
                     check: Callable[[], None] = lambda: None, segments: Sequence[tuple[int, int]] | None = None
                     ) -> tuple[FloatArray, FloatArray, list[str], dict[str, Any]]:
    """``dx/dt`` of every node and state (shape of ``x``), noise sd per column, warnings, a summary.

    Uses :func:`usde.derivatives.estimate_derivative` column by column and trajectory by
    trajectory; the noise is the mean over trajectories. The summary records the method
    and the median chosen smoothing parameter.
    """
    _, m, n = x.shape
    segs = list(segments) if segments else [(0, t.size)]
    out = np.zeros_like(x)
    noise = np.zeros((m, n))
    warns: list[str] = []
    params: list[float] = []
    for a in range(m):
        for i in range(n):
            check()
            for lo, hi in segs:
                try:
                    est = estimate_derivative(t[lo:hi], x[lo:hi, a, i], method, resample=resample)
                except DerivativeError as e:
                    raise ValueError(f"derivative of column {a},{i}: {e}") from e
                out[lo:hi, a, i] = est.values
                noise[a, i] += est.noise_sd / len(segs)
                for w in est.warnings:
                    if w not in warns:
                        warns.append(w)
                ep = est.parameters
                p = ep.get("window", ep.get("lam", ep.get("alpha")))
                if isinstance(p, int | float) and np.isfinite(p):
                    params.append(float(p))
    summary: dict[str, Any] = {"method": method, "columns": m * n, "trajectories": len(segs)}
    if params:
        summary["median_parameter"] = float(np.median(params))
    return out, noise, warns, summary


def graph_from_loaded(loaded: LoadedData, node_ids: Sequence[str]) -> tuple[NodeGraph, list[str], dict[str, Any]]:
    """A stored graph dataset as a :class:`NodeGraph` in the series' node order (see the module docstring).

    Returns the graph, warnings, and facts about the matching (for the result's details).
    """
    g = loaded.graph
    if loaded.kind != "network" or g is None:
        raise ValueError(f"the graph dataset is not a network (kind {loaded.kind!r})")
    labels = list(loaded.node_labels) or [str(k) for k in range(int(g.n_nodes))]
    directed = bool(getattr(g, "directed", False))
    if directed:
        indptr = np.asarray(g.in_indptr, np.int64)
        indices = np.asarray(g.in_indices, np.int64)
        w = None if g.in_weights is None else np.asarray(g.in_weights, np.float64)
    else:
        indptr = np.asarray(g.indptr, np.int64)
        indices = np.asarray(g.indices, np.int64)
        w = None if g.weights is None else np.asarray(g.weights, np.float64)
    rows = np.repeat(np.arange(int(g.n_nodes)), np.diff(indptr))
    triples = [(labels[int(r)], labels[int(c)], 1.0 if w is None else float(w[k]))
               for k, (r, c) in enumerate(zip(rows, indices, strict=True))]
    graph, warns, facts = _build(triples, node_ids, directed=True)
    facts["directed"] = directed
    facts["graph_nodes"] = len(labels)
    return graph, warns, facts


def graph_from_edges(edges: Any, node_ids: Sequence[str], directed: bool) -> tuple[NodeGraph, list[str],
                                                                                      dict[str, Any]]:
    """An inline edge list ``[[source, target], ...]`` or ``[[source, target, weight], ...]``."""
    if not isinstance(edges, list) or not edges:
        raise ValueError("option 'edges' must be a non-empty list of [source, target] or [source, target, weight]")
    triples: list[tuple[str, str, float]] = []
    for e in edges:
        if not isinstance(e, list | tuple) or len(e) not in (2, 3):
            raise ValueError(f"edge {e!r} must be [source, target] or [source, target, weight]")
        a, b = e[0], e[1]
        for v in (a, b):
            if isinstance(v, bool) or not isinstance(v, int | str):
                raise ValueError(f"edge {e!r}: node labels must be integers or text")
        wv = 1.0
        if len(e) == 3:
            if isinstance(e[2], bool) or not isinstance(e[2], int | float) or not np.isfinite(float(e[2])):
                raise ValueError(f"edge {e!r}: the weight must be a finite number")
            wv = float(e[2])
        triples.append((str(b), str(a), wv))  # row = target, entry = source
        if not directed:
            triples.append((str(a), str(b), wv))
    graph, warns, facts = _build(triples, node_ids, directed=True)
    facts["directed"] = directed
    facts["graph_nodes"] = len({t[0] for t in triples} | {t[1] for t in triples})
    return graph, warns, facts


def _build(triples: Sequence[tuple[str, str, float]], node_ids: Sequence[str], directed: bool
           ) -> tuple[NodeGraph, list[str], dict[str, Any]]:
    """Rows from ``(target, source, weight)`` triples, keeping only edges between series nodes."""
    del directed
    index = {nd: k for k, nd in enumerate(node_ids)}
    unknown: set[str] = set()
    acc: dict[tuple[int, int], float] = {}
    self_loops = 0
    for tgt, src, wv in triples:
        if tgt not in index or src not in index:
            unknown.update(x for x in (tgt, src) if x not in index)
            continue
        i, j = index[tgt], index[src]
        if i == j:
            self_loops += 1
            continue
        acc[(i, j)] = acc.get((i, j), 0.0) + wv
    n = len(node_ids)
    keys = sorted(acc)
    counts = np.bincount(np.array([k[0] for k in keys], np.int64), minlength=n) if keys else np.zeros(n, np.int64)
    indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    indices = np.array([k[1] for k in keys], np.int64)
    wts = np.array([acc[k] for k in keys], np.float64)
    weights = None if np.all(wts == 1.0) else wts
    warns: list[str] = []
    if unknown:
        shown = sorted(unknown, key=_node_key)[:10]
        warns.append(f"{len(unknown)} graph node(s) have no time series (e.g. {shown}): their influence on "
                     "observed nodes is unknown and the edges to them are ignored; this is partial observation")
    present = set(np.repeat(np.arange(n), np.diff(indptr)).tolist()) | set(indices.tolist())
    isolated = [node_ids[k] for k in range(n) if k not in present]
    facts: dict[str, Any] = {"n_edges_used": int(indices.size), "unmatched_graph_nodes": len(unknown),
                             "isolated_series_nodes": isolated[:50], "n_isolated_series_nodes": len(isolated),
                             "self_loops_ignored": self_loops}
    return NodeGraph(n, indptr, indices, weights), warns, facts


def pair_sum(values: FloatArray, graph: NodeGraph) -> FloatArray:
    """``out[:, i] = sum over stored edges (i, j) of w_ij * values[:, edge]``; ``values`` is (n_times, n_edges)."""
    from scipy.sparse import csr_matrix

    n_e = graph.n_edges
    if n_e == 0:
        return np.zeros((values.shape[0], graph.n_nodes))
    inc = csr_matrix((graph.weight_array(), (np.arange(n_e), graph.rows)), shape=(n_e, graph.n_nodes))
    return np.asarray(inc.T.dot(values.T).T, np.float64)


__all__ = ["DEFAULT_MAX_NODES", "MAX_NODES_CEILING", "MIN_ROWS", "NodeGraph", "NodeSeries", "graph_from_edges",
           "graph_from_loaded", "node_derivatives", "opt_bool", "pair_sum", "prepare", "select",
           "split_node_columns"]
