"""D18 higher-order interaction inference: known dynamics form with three-body terms.

The data are D15's (:mod:`.reconstruction`): node time series, one column per node and
state. The user states the dynamics form

    d s_i/dt = f(x_i) + sum_j w_ij g(x_i, x_j) + sum_{j<k} w_ijk h(x_i, x_j, x_k)

with ``g`` written over ``<state>_i`` and ``<state>_j`` and ``h`` over ``<state>_i``,
``<state>_j`` and ``<state>_k`` (:func:`usde.expressions.parse`). ``h`` must be symmetric
in ``j`` and ``k`` (checked on the data), so one coefficient per unordered pair ``{j, k}``
is well defined. ``w_ijk != 0`` is a three-body interaction: ``j`` and ``k`` acting jointly
on ``i``. Only orders 2 and 3 are represented.

**Design.** For each node ``i`` the candidate columns are the ``n - 1`` pairwise columns
``g(x_i, x_j)`` and the ``C(n - 1, 2)`` triadic columns ``h(x_i, x_j, x_k)``; D15's free
per-node columns (``node_intercept``, ``fit_node_term``) are projected out first. Two
forms (option ``form``):

* ``integral`` (default): as D17, each row covers two consecutive sampling steps of one
  trajectory; the response is the increment of the target state and each column is its
  three-point Simpson integral. No derivative smoothing is needed.
* ``derivative``: D15's form, derivatives estimated with :mod:`usde.derivatives`.

**Scores.** Every node is fitted on all its columns (D15's ridge on unit-RMS columns).
Pairwise and triadic weights are in different units, so each order has its own scale: the
largest all-candidates weight magnitude of that order over all nodes (``top_2``,
``top_3``). Sequential thresholding is run at :data:`~.reconstruction.GRID_SIZE` relative
levels ``lam`` from ``GRID_SPAN`` to 1, with threshold ``lam * top_order`` for each column;
a column's score is ``lam * top_order`` at the largest level at which it survives (D15's
survival score, per order).

**Decision.** With ``symmetrise`` (default true) a pair's score is the mean of its two
directions and a triangle's the mean of its three directed terms (``i <- {j, k}``,
``j <- {i, k}``, ``k <- {i, j}``); the threshold of each order is a number
(``threshold_pair``, ``threshold_triple``) or ``auto``: Otsu's split of that order's pooled
scores. Each node is then refitted by least squares on the kept pairs and triangles that
contain it. Without ``symmetrise`` each node is fitted by sequential thresholding with the
two thresholds and directed hyperedges ``i <- {j, k}`` are reported.

**Is higher order needed?** Otsu always splits, so the triadic order is tested as a
whole. The pairwise-only model is fitted the same way (all-candidates fit on the pairwise
columns, survival scores, its own Otsu threshold, refit) and compared with the selected
model by

    delta_bic = sum_i (RSS_i(pairwise) - RSS_i(selected)) / (sigma_i^2 phi_i) - delta_k log M

with ``sigma_i^2`` the selected model's residual variance (floored at ``(precision * RMS of
the response)^2``, option ``precision``), ``phi_i = (1 + rho_i)/(1 - rho_i)`` from the lag-1
autocorrelation ``rho_i`` of its residuals within trajectories (clipped to ``[1, PHI_MAX]``),
``delta_k`` the number of extra coefficients and ``M`` the rows per node. When
``delta_bic <= min_delta_bic`` (default :data:`DEFAULT_MIN_DELTA_BIC`) every triad is dropped
and the pairwise-only model is reported (info warning ``pairwise-suffices``).

A three-body term projects partly onto pairwise columns, so a pairwise edge between two
nodes of a found triangle may be a shadow of it (warning ``inside-triangle``).

Every edge is an :class:`~usde.schemas.InferredEdge` and every hyperedge an
:class:`~usde.schemas.InferredHyperedge`, evidence status ``inferred``; they are reported in
the result only. The engine never imports :mod:`usde.synthetic`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from itertools import combinations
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
    InferredHyperedge,
    ResourceEstimate,
)
from ..base import RunContext, opt_float, opt_int, opt_str
from . import reconstruction as rec
from .common import NodeSeries, node_derivatives, opt_bool, prepare, select

FloatArray = NDArray[np.float64]

ENGINE_ID = "D18"
TASKS: tuple[str, ...] = ("higher-order-network",)
FORMS = ("integral", "derivative")
DEFAULT_MAX_NODES = 30
MAX_NODES = 40
DEFAULT_MIN_DELTA_BIC = 10.0
DEFAULT_PRECISION = 1e-6
DEFAULT_STEPS = 2
MAX_STEPS = 200
PHI_MAX = 100.0
#: rows per candidate column below which the run is refused / warned about
MIN_ROWS_PER_COLUMN = 2
FEW_ROWS_PER_COLUMN = 5
#: a triadic column whose residual after the pairwise columns is below this share of its norm is collinear
COLLINEAR_REL = 0.01
#: relative tolerance of the j <-> k symmetry check of the triadic term
SYMMETRY_TOL = 1e-9

EXTRA_OPTIONS: dict[str, str] = {
    "triadic_term": "required: the three-body term h over <state>_i, <state>_j, <state>_k and parameters, symmetric "
                    "in j and k, e.g. 'sin(theta_j + theta_k - 2*theta_i)'",
    "form": "derivative (default: D15's form, smoothed derivative estimates) or integral (increments against "
            "Simpson integrals of the columns); the order test always uses the integral form",
    "steps": f"integral form and order test: sampling steps per row, even (default {DEFAULT_STEPS}); longer rows average measurement "
             "noise down",
    "threshold_pair": "'auto' (default: Otsu split of the pooled pairwise scores) or a positive number in weight units",
    "threshold_triple": "'auto' (default: Otsu split of the pooled triadic scores) or a positive number in weight "
                        "units",
    "min_delta_bic": f"the three-body terms are kept only when they lower the BIC by more than this (default "
                     f"{DEFAULT_MIN_DELTA_BIC:g})",
    "precision": f"relative precision of the data (default {DEFAULT_PRECISION:g}): the noise sd in the order test is "
                 "at least this fraction of the RMS of each node's response",
}
OPTIONS: dict[str, str] = {
    **{k: v for k, v in rec.OPTIONS.items() if k not in ("max_nodes", "threshold", "symmetrise")},
    "symmetrise": "true (default) to report undirected pairs and triangles (scores averaged over directions); false "
                  "for directed edges and directed hyperedges i <- {j, k}",
    "max_nodes": f"refuse more nodes than this (default {DEFAULT_MAX_NODES}, at most {MAX_NODES}): each node has "
                 "(n - 1)(n - 2)/2 triadic columns",
    **EXTRA_OPTIONS,
}

LIMITATIONS = [
    "Inferred edges and hyperedges are statements about these data under the stated assumptions, not observed "
    "interactions.",
    "The dynamics form (f, g, h and their parameters) must be known; a wrong form gives wrong interactions.",
    "Only pairwise and three-body terms; four-body and higher interactions are not represented.",
    "A three-body term projects partly onto pairwise columns: pairwise edges inside a found triangle may be "
    "shadows of it, and a weak triangle may appear as pairwise edges instead.",
    "Every node acting on the observed nodes must be observed.",
    "The number of triadic columns grows as n^2 per node: the data need many rows (several runs) and at most "
    f"{DEFAULT_MAX_NODES} nodes by default (option max_nodes, up to {MAX_NODES}).",
    "The order test takes Gaussian residuals with one variance per node and AR(1) autocorrelation.",
]

METHOD = ("per-node sparse regression on pairwise and triadic candidate columns (D15 survival scores per order, "
          "Otsu threshold per order, refit on the kept interactions), then a BIC comparison against the "
          "pairwise-only model")
NULL_MODEL = ("the pairwise-only model of the same form: the three-body terms are kept only when they lower the BIC "
              "by more than min_delta_bic; no resampling null")


@dataclass
class _HOpts:
    base: rec._Opts
    triadic: Expr
    triadic_text: str
    form: str
    steps: int
    threshold_pair: float | None
    threshold_triple: float | None
    min_delta_bic: float
    precision: float
    symmetrise: bool
    max_nodes: int


def _max_nodes(o: dict[str, Any]) -> int:
    return opt_int(o, "max_nodes", DEFAULT_MAX_NODES, 3, MAX_NODES)


def _steps(o: dict[str, Any]) -> int:
    v = opt_int(o, "steps", DEFAULT_STEPS, 2, MAX_STEPS)
    if v % 2:
        raise ValueError("option 'steps' must be even (composite Simpson over pairs of steps)")
    return v


def _threshold(o: dict[str, Any], key: str) -> float | None:
    raw = o.get(key, "auto")
    return None if raw == "auto" else opt_float(o, key, 0.5, 1e-12, 1e12)


def _options(config: DiscoveryConfiguration, states: list[str]) -> _HOpts:
    o = config.options
    if "threshold" in o:
        raise ValueError("D18 has one threshold per order: use threshold_pair and threshold_triple")
    unknown = sorted(set(o) - set(OPTIONS))
    if unknown:
        raise ValueError(f"unknown option(s) {unknown}; D18 options: {sorted(OPTIONS)}")
    base = rec._options(config, states, extra=EXTRA_OPTIONS, engine=ENGINE_ID)
    for k in base.params:
        if k.endswith("_k"):
            raise ValueError(f"parameter name {k!r} must not end in _k")
    ttext = o.get("triadic_term")
    if not isinstance(ttext, str) or not ttext.strip():
        raise ValueError("option 'triadic_term' is required: the three-body term h, e.g. "
                         "'sin(theta_j + theta_k - 2*theta_i)'")
    names = {f"{s}_{r}" for s in states for r in "ijk"} | set(base.params) | {"t"}
    triadic = parse(ttext)
    bad = variables(triadic) - names
    if bad:
        raise ValueError(f"triadic_term uses unknown names {sorted(bad)}: use <state>_i, <state>_j, <state>_k and "
                         "parameters given in option params")
    v = variables(triadic)
    if states and (not v & {f"{s}_j" for s in states} or not v & {f"{s}_k" for s in states}):
        raise ValueError("triadic_term must depend on both other nodes' states (<state>_j and <state>_k)")
    return _HOpts(base=base, triadic=triadic, triadic_text=ttext.strip(),
                  form=opt_str(o, "form", "derivative", set(FORMS)), steps=_steps(o),
                  threshold_pair=_threshold(o, "threshold_pair"), threshold_triple=_threshold(o, "threshold_triple"),
                  min_delta_bic=opt_float(o, "min_delta_bic", DEFAULT_MIN_DELTA_BIC, -1e12, 1e12),
                  precision=opt_float(o, "precision", DEFAULT_PRECISION, 0.0, 0.1),
                  symmetrise=opt_bool(o, "symmetrise", True), max_nodes=_max_nodes(o))


# ------------------------------------------------------------------ design


@dataclass
class NodeDesign:
    """Node ``i``'s columns after the free per-node columns are projected out.

    ``g[:, :n_pair]`` are the pairwise columns of ``pair_nodes``; ``g[:, n_pair:]`` the
    triadic columns of ``triads`` (node index pairs ``(j, k)``, ``j < k``).
    """

    g: FloatArray
    y: FloatArray
    pair_nodes: list[int]
    triads: list[tuple[int, int]]

    @property
    def n_pair(self) -> int:
        return len(self.pair_nodes)


@dataclass
class Rows:
    """How design rows map onto the data: trajectory of every row (for the lag-1 autocorrelation)."""

    traj: NDArray[np.int64]
    m: int


def _simpson(series: NodeSeries, steps: int = 2) -> tuple[NDArray[np.int64], NDArray[np.int64], Any]:
    """Row starts ``k0`` (non-overlapping runs of ``steps`` sampling steps per trajectory), trajectories, and the
    integrator (composite three-point Simpson over the row's ``steps / 2`` pairs of steps, uneven spacing allowed)."""
    segs = series.segments or [(0, series.t.size)]
    k0 = np.concatenate([np.arange(lo, hi - steps, steps) for lo, hi in segs])
    traj = np.concatenate([np.full(len(range(lo, hi - steps, steps)), k, np.int64)
                           for k, (lo, hi) in enumerate(segs)])
    if k0.size == 0:
        raise ValueError(f"every trajectory needs more than {steps} samples")
    t = series.t
    parts = []
    for q in range(0, steps, 2):
        a = k0 + q
        h1 = (t[a + 1] - t[a])[:, None]
        h2 = (t[a + 2] - t[a + 1])[:, None]
        parts.append((a, (h1 + h2) / 6 * (2 - h2 / h1), (h1 + h2) / 6 * (h1 + h2) ** 2 / (h1 * h2),
                      (h1 + h2) / 6 * (2 - h1 / h2)))

    def integ(v: FloatArray) -> FloatArray:
        out = np.zeros((k0.size, v.shape[1]))
        for a, w0, w1, w2 in parts:
            out += w0 * v[a] + w1 * v[a + 1] + w2 * v[a + 2]
        return out

    return k0, traj, integ


def triadic_columns(series: NodeSeries, ho: _HOpts, i: int, triads: list[tuple[int, int]],
                    swap: bool = False) -> FloatArray:
    """``h(x_i, x_j, x_k)`` for every ``(j, k)`` in ``triads`` (``swap``: with ``j`` and ``k`` exchanged)."""
    jj = np.array([a for a, _ in triads], np.int64)
    kk = np.array([b for _, b in triads], np.int64)
    if swap:
        jj, kk = kk, jj
    env: dict[str, Any] = {**ho.base.params, "t": series.t[:, None]}
    for b, s in enumerate(series.states):
        env[f"{s}_i"] = series.x[:, b, i][:, None]
        env[f"{s}_j"] = series.x[:, b, :][:, jj]
        env[f"{s}_k"] = series.x[:, b, :][:, kk]
    return np.broadcast_to(evaluate(ho.triadic, env), (series.t.size, len(triads))).astype(np.float64)


def build_designs(series: NodeSeries, xdot: FloatArray | None, ho: _HOpts,
                  check: Any = lambda: None) -> tuple[list[NodeDesign], Rows]:
    """Every node's projected design in the chosen form (module docstring)."""
    opts = ho.base
    n = series.n_nodes
    a = series.states.index(opts.target)
    t = series.t
    fvals = None
    if opts.node is not None:
        env: dict[str, Any] = {**opts.params, "t": t[:, None]}
        for b, st in enumerate(series.states):
            env[st] = series.x[:, b, :]
        fvals = np.broadcast_to(evaluate(opts.node, env), (t.size, n)).astype(np.float64)
        if not np.all(np.isfinite(fvals)):
            raise ValueError("the node term is not finite on the data")
    if ho.form == "integral":
        k0, traj, integ = _simpson(series, ho.steps)
        rows = Rows(traj=traj, m=int(k0.size))
    else:
        if xdot is None:
            raise ValueError("the derivative form needs derivative estimates")
        traj = np.zeros(t.size, np.int64)
        for k, (lo, hi) in enumerate(series.segments or [(0, t.size)]):
            traj[lo:hi] = k
        rows = Rows(traj=traj, m=int(t.size))
    designs: list[NodeDesign] = []
    for i in range(n):
        check()
        others = [j for j in range(n) if j != i]
        triads = list(combinations(others, 2))
        gm = rec._raw_columns(series, opts, i)[:, others]
        if not np.all(np.isfinite(gm)):
            raise ValueError(f"the coupling term is not finite on the data of node {series.node_ids[i]!r}")
        hm = triadic_columns(series, ho, i, triads)
        if not np.all(np.isfinite(hm)):
            raise ValueError(f"the triadic term is not finite on the data of node {series.node_ids[i]!r}")
        if triads:
            hs = triadic_columns(series, ho, i, triads, swap=True)
            scale = max(1.0, float(np.max(np.abs(hm))))
            if float(np.max(np.abs(hm - hs))) > SYMMETRY_TOL * scale:
                raise ValueError("triadic_term is not symmetric in j and k on the data (swapping <state>_j and "
                                 "<state>_k changes it): write it symmetrically, e.g. as the average of both orders")
        xi = series.x[:, a, i]
        cols = np.hstack([gm, hm])
        ucols: list[FloatArray] = []
        if ho.form == "integral":
            cols = integ(cols)
            y = xi[k0 + ho.steps] - xi[k0]
            if opts.node_intercept:
                ucols.append(t[k0 + ho.steps] - t[k0])
            if fvals is not None:
                fi = integ(fvals[:, i:i + 1])[:, 0]
                if opts.fit_node_term:
                    ucols.append(fi)
                else:
                    y = y - fi
        else:
            assert xdot is not None
            y = xdot[:, a, i].copy()
            if opts.node_intercept:
                ucols.append(np.ones(t.size))
            if fvals is not None:
                if opts.fit_node_term:
                    ucols.append(fvals[:, i])
                else:
                    y = y - fvals[:, i]
        u = np.column_stack(ucols) if ucols else None
        g_r, y_r = rec._project_out(u, cols, y)
        designs.append(NodeDesign(g=np.ascontiguousarray(g_r), y=y_r, pair_nodes=others, triads=triads))
    return designs, rows


# ------------------------------------------------------------------ fit


@dataclass
class Fit:
    """Scores, decision and refit of one model (with or without the triadic columns)."""

    pair_score: FloatArray  # (n, n): [target, source]
    triad_score: dict[tuple[int, int, int], float]  # (target, j, k) with j < k
    threshold_pair: float
    threshold_triple: float | None
    edges: list[tuple[int, int]]  # symmetrised: (a, b), a < b; directed: (target, source)
    hyper: list[tuple[int, ...]]  # symmetrised: (a, b, c) sorted; directed: (target, j, k)
    coef: list[FloatArray]
    rss: FloatArray
    resid: list[FloatArray]
    k: NDArray[np.int64]
    r2: FloatArray
    cond: FloatArray
    tops: tuple[float, float]


def _survival(g: FloatArray, y: FloatArray, start: FloatArray, scale: FloatArray, grid: FloatArray) -> FloatArray:
    out = np.abs(start).copy()
    alive = np.zeros(g.shape[1], dtype=bool)
    for lam in sorted((float(v) for v in grid), reverse=True):
        coef, _ = rec.stlsq_support(g, y, start, lam * scale)
        new = (coef != 0.0) & ~alive
        out[new] = lam * scale[new]
        alive |= coef != 0.0
    return out


def _triangle(i: int, j: int, k: int) -> tuple[int, int, int]:
    a, b, c = sorted((i, j, k))
    return a, b, c


def fit_model(designs: list[NodeDesign], n: int, triads: bool, symmetrise: bool, thr_pair: float | None,
              thr_triple: float | None, check: Any = lambda: None) -> Fit:
    """Scores, thresholds, decision and per-node refit (module docstring)."""
    starts: list[FloatArray] = []
    cols: list[FloatArray] = []
    for d in designs:
        check()
        g = d.g if triads else d.g[:, :d.n_pair]
        cols.append(g)
        starts.append(rec._lstsq(g, d.y, rec.RIDGE))
    top_p = max((float(np.max(np.abs(s[:d.n_pair]))) for s, d in zip(starts, designs, strict=True)
                 if d.n_pair), default=0.0)
    top_t = max((float(np.max(np.abs(s[d.n_pair:]))) for s, d in zip(starts, designs, strict=True)
                 if s.size > d.n_pair), default=0.0) if triads else 0.0
    grid = np.geomspace(rec.GRID_SPAN, 1.0, rec.GRID_SIZE)
    pair_score = np.zeros((n, n))
    triad_score: dict[tuple[int, int, int], float] = {}
    for i, d in enumerate(designs):
        check()
        g = cols[i]
        scale = np.concatenate([np.full(d.n_pair, top_p), np.full(g.shape[1] - d.n_pair, top_t)])
        sc = _survival(g, d.y, starts[i], scale, grid) if (top_p > 0 or top_t > 0) else np.zeros(g.shape[1])
        pair_score[i, d.pair_nodes] = sc[:d.n_pair]
        for (j, k), v in zip(d.triads if triads else [], sc[d.n_pair:], strict=False):
            triad_score[(i, j, k)] = float(v)
    off = ~np.eye(n, dtype=bool)
    if symmetrise:
        ps = 0.5 * (pair_score + pair_score.T)
        iu = np.triu_indices(n, 1)
        tp = thr_pair if thr_pair is not None else rec.otsu_threshold(ps[iu])
        edges = [(int(a), int(b)) for a, b in zip(*iu, strict=True) if ps[a, b] >= tp]
        tri_sym: dict[tuple[int, int, int], float] = {}
        for (i, j, k), v in triad_score.items():
            tri_sym[_triangle(i, j, k)] = tri_sym.get(_triangle(i, j, k), 0.0) + v / 3.0
        tt = (thr_triple if thr_triple is not None else rec.otsu_threshold(np.array(list(tri_sym.values())))
              ) if triads and tri_sym else None
        hyper: list[tuple[int, ...]] = sorted(tr for tr, v in tri_sym.items() if tt is not None and v >= tt)
        edge_set = {(a, b) for a, b in edges}
        tri_set = set(hyper)
        coef, supports = [], []
        for i, d in enumerate(designs):
            keep = [c for c, j in enumerate(d.pair_nodes) if (min(i, j), max(i, j)) in edge_set]
            if triads:
                keep += [d.n_pair + c for c, (j, k) in enumerate(d.triads) if _triangle(i, j, k) in tri_set]
            c = np.zeros(cols[i].shape[1])
            if keep:
                c[keep] = rec._lstsq(cols[i][:, keep], d.y)
            coef.append(c)
            supports.append(len(keep))
    else:
        tp = thr_pair if thr_pair is not None else rec.otsu_threshold(pair_score[off])
        tt = (thr_triple if thr_triple is not None else rec.otsu_threshold(np.array(list(triad_score.values())))
              ) if triads and triad_score else None
        coef, supports, edges, hyper = [], [], [], []
        for i, d in enumerate(designs):
            thr = np.concatenate([np.full(d.n_pair, tp), np.full(cols[i].shape[1] - d.n_pair,
                                                                 tt if tt is not None else np.inf)])
            c, _ = rec.stlsq_support(cols[i], d.y, starts[i], thr)
            coef.append(c)
            supports.append(int(np.count_nonzero(c)))
            edges += [(i, j) for c_, j in zip(c[:d.n_pair], d.pair_nodes, strict=True) if c_ != 0.0]
            if triads:
                hyper += [(i, j, k) for c_, (j, k) in zip(c[d.n_pair:], d.triads, strict=True) if c_ != 0.0]
    rss = np.zeros(n)
    r2 = np.zeros(n)
    cond = np.zeros(n)
    resid = []
    for i, d in enumerate(designs):
        r = d.y - cols[i] @ coef[i]
        resid.append(r)
        rss[i] = float(r @ r)
        tot = float(d.y @ d.y)
        r2[i] = 1.0 - rss[i] / tot if tot > 0 else float("nan")
        g = cols[i]
        rms = np.sqrt(np.mean(g * g, axis=0))
        sv = np.linalg.svd(g / np.where(rms > 0, rms, 1.0), compute_uv=False) if g.size else np.ones(1)
        cond[i] = float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf")
    return Fit(pair_score=pair_score, triad_score=triad_score, threshold_pair=float(tp),
               threshold_triple=None if tt is None else float(tt), edges=edges, hyper=hyper, coef=coef, rss=rss,
               resid=resid, k=np.array(supports, np.int64), r2=r2, cond=cond, tops=(top_p, top_t))


@dataclass
class Refit:
    """Least-squares refit of every node on a fixed support: residuals, RSS and number of terms."""

    rss: FloatArray
    resid: list[FloatArray]
    k: NDArray[np.int64]


def refit(designs: list[NodeDesign], coefs: list[FloatArray]) -> Refit:
    """Refit each node on the columns where ``coefs[i]`` is non-zero (pairwise columns come first in both models)."""
    rss = np.zeros(len(designs))
    resid: list[FloatArray] = []
    k = np.zeros(len(designs), np.int64)
    for i, (d, c) in enumerate(zip(designs, coefs, strict=True)):
        keep = np.flatnonzero(c)
        r = d.y.copy()
        if keep.size:
            r = d.y - d.g[:, keep] @ rec._lstsq(d.g[:, keep], d.y)
        resid.append(r)
        rss[i] = float(r @ r)
        k[i] = keep.size
    return Refit(rss=rss, resid=resid, k=k)


def noise_scale(designs: list[NodeDesign], fit: Refit, rows: Rows, precision: float) -> tuple[FloatArray, FloatArray]:
    """Per node ``(sigma^2, phi)`` from the selected model's residuals (module docstring)."""
    n = len(designs)
    sigma2 = np.zeros(n)
    phi = np.ones(n)
    same = rows.traj[1:] == rows.traj[:-1]
    for i, d in enumerate(designs):
        r = fit.resid[i]
        dof = max(1, r.size - int(fit.k[i]))
        floor = (precision * float(np.sqrt(np.mean(d.y * d.y)))) ** 2
        sigma2[i] = max(float(r @ r) / dof, floor, 1e-300)
        r0, r1 = r[:-1][same], r[1:][same]
        den = float(np.sqrt((r0 @ r0) * (r1 @ r1)))
        rho = min(max(float(r0 @ r1) / den if den > 0 else 0.0, 0.0), 0.999)
        phi[i] = float(np.clip((1 + rho) / (1 - rho), 1.0, PHI_MAX))
    return sigma2, phi


def order_test(full: Refit, pair: Refit, sigma2: FloatArray, phi: FloatArray, m: int) -> float:
    """``delta_bic`` of the selected model against the pairwise-only model (positive favours triads)."""
    gain = float(np.sum((pair.rss - full.rss) / (sigma2 * phi)))
    return gain - float(np.sum(full.k) - np.sum(pair.k)) * math.log(max(m, 2))


def collinear_nodes(designs: list[NodeDesign]) -> list[int]:
    """Nodes where more than a tenth of the triadic columns lie nearly in the span of the pairwise ones."""
    out = []
    for i, d in enumerate(designs):
        if d.g.shape[1] == d.n_pair:
            continue
        p = d.g[:, :d.n_pair]
        h = d.g[:, d.n_pair:]
        q, _ = np.linalg.qr(p)
        res = h - q @ (q.T @ h)
        nh = np.linalg.norm(h, axis=0)
        rel = np.linalg.norm(res, axis=0) / np.where(nh > 0, nh, 1.0)
        if np.mean(rel < COLLINEAR_REL) > 0.1:
            out.append(i)
    return out


# ------------------------------------------------------------------ engine


@dataclass
class _Outcome:
    fit: Fit
    full: Fit
    pairwise: Fit
    delta_bic: float
    kept_triads: bool
    sigma2: FloatArray
    phi: FloatArray
    extra: dict[str, Any] = field(default_factory=dict)


def infer(designs: list[NodeDesign], rows: Rows, n: int, ho: _HOpts, check: Any = lambda: None,
          test: tuple[list[NodeDesign], Rows] | None = None) -> _Outcome:
    """Both models, the order test, and the one to report.

    ``test``: the integral-form designs on which the two supports are refitted for the
    order test (default: the designs the supports were selected on).
    """
    full = fit_model(designs, n, True, ho.symmetrise, ho.threshold_pair, ho.threshold_triple, check)
    pair = fit_model(designs, n, False, ho.symmetrise, ho.threshold_pair, None, check)
    t_designs, t_rows = test if test is not None else (designs, rows)
    full_r = refit(t_designs, full.coef)
    pair_r = refit(t_designs, pair.coef)
    sigma2, phi = noise_scale(t_designs, full_r, t_rows, ho.precision)
    dbic = order_test(full_r, pair_r, sigma2, phi, t_rows.m) if full.hyper else 0.0
    keep = bool(full.hyper) and dbic > ho.min_delta_bic
    return _Outcome(fit=full if keep else pair, full=full, pairwise=pair, delta_bic=dbic, kept_triads=keep, sigma2=sigma2,
                    phi=phi)


def assumptions_for(ho: _HOpts, noise_ratio: float) -> list[str]:
    opts = ho.base
    node = opts.node_text or "0"
    return [
        f"dynamics form known: d{opts.target}_i/dt = {node}"
        + (" (coefficient fitted per node)" if opts.fit_node_term else "")
        + (" + c_i" if opts.node_intercept else "")
        + f" + sum_j w_ij * ({to_infix(opts.coupling)}) + sum_(j<k) w_ijk * ({to_infix(ho.triadic)})",
        "parameters as given: " + (", ".join(f"{k} = {v:g}" for k, v in opts.params.items()) or "none"),
        "all nodes that act on the observed nodes are observed",
        "interactions are additive, of order two and three only",
        "the triadic term is symmetric in j and k (checked on the data)",
        "order test: Gaussian residuals with one variance per node and AR(1) autocorrelation",
        f"measurement noise small relative to the signal (estimated median noise sd / signal sd = "
        f"{noise_ratio:.3g})",
    ]


class HigherOrderInteractionEngine:
    """D18: infer pairwise and three-body interactions from node time series, given the dynamics form."""

    def metadata(self) -> DiscoveryEngineSpec:
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="Higher-order interaction inference", package="networks", status="implemented",
            summary="Known dynamics form with pairwise and three-body terms: per-node sparse regression on pairwise "
                    "and triadic candidate columns (survival scores and an Otsu threshold per order), and a BIC test "
                    "of the three-body terms against the pairwise-only model; edges and triangles have evidence "
                    "status 'inferred'.",
            data_kinds=["time-series"], backends=["builtin per-order STLSQ + BIC order test"],
            options=dict(OPTIONS), limitations=list(LIMITATIONS), status_reason=STATUS_REASON)

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        if data.kind not in ("time-series", "table"):
            reasons.append(f"needs node time series (a table with a time column), got {data.kind}")
        if config.objective.task not in TASKS:
            reasons.append(f"D18 does higher-order interaction inference (task higher-order-network), not "
                           f"{config.objective.task}")
        states: list[str] = []
        try:
            max_nodes = _max_nodes(config.options)
            traj = rec.trajectory_option(config.options)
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
        return Compatibility(engine_id=ENGINE_ID, compatible=not reasons, reasons=reasons, warnings=[])

    def estimate_resources(self, data: LoadedData, config: DiscoveryConfiguration) -> ResourceEstimate:
        n_t = 0 if data.frame is None else len(data.frame)
        try:
            _, _, nodes, _ = select(data, config, MAX_NODES)
        except Exception:
            nodes = []
        n = max(3, len(nodes))
        p = (n - 1) + (n - 1) * (n - 2) // 2
        secs = 1.0 + 2 * n * rec.GRID_SIZE * 3 * n_t * p * p * 1e-9
        mem = 50 + n * n_t * p * 8 / 1e6
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=round(mem, 1),
                                notes=[f"{p} candidate columns per node; sequential thresholding at "
                                       f"{rec.GRID_SIZE} levels per node, for two models"])

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("D18 cannot run on these data: " + "; ".join(comp.reasons))
        t0 = time.monotonic()
        ctx.report(0.0, "preparing data")
        _, states0, _, _ = select(data, config, _max_nodes(config.options), rec.trajectory_option(config.options))
        ho = _options(config, states0)
        opts = ho.base
        series = prepare(data, config, ho.max_nodes, opts.trajectory_column)
        n = series.n_nodes
        if n < 3:
            raise ValueError("D18 cannot run on these data: three-body terms need at least 3 nodes")
        p = (n - 1) + (n - 1) * (n - 2) // 2
        n_rows = (sum(len(range(lo, hi - ho.steps, ho.steps)) for lo, hi in (series.segments or [(0, series.t.size)]))
                  if ho.form == "integral" else series.t.size)
        if n_rows < MIN_ROWS_PER_COLUMN * p:
            raise ValueError(f"D18 cannot run on these data: {n_rows} rows per node for {p} candidate columns "
                             f"({n - 1} pairwise, {p - n + 1} triadic); at least {MIN_ROWS_PER_COLUMN} rows per "
                             "column are needed: record more or longer runs, or use fewer nodes")
        warnings: list[DiscoveryWarning] = []
        if series.n_dropped:
            warnings.append(DiscoveryWarning(code="rows-dropped", severity="info", message=(
                f"{series.n_dropped} row(s) with a missing value were dropped")))
        ctx.report(0.03, "estimating derivatives")
        xdot, noise, dwarn, dsum = node_derivatives(series.t, series.x, opts.derivative, opts.resample, ctx.check,
                                                  series.segments)
        if ho.form == "derivative":
            for w in dwarn[:5]:
                warnings.append(DiscoveryWarning(code="derivative", message=w))
        sd = np.std(series.x, axis=0)
        noise_ratio = float(np.median(noise / np.where(sd > 0, sd, 1.0)))
        ctx.report(0.1, f"building {p} candidate columns per node")
        designs, rows = build_designs(series, xdot if ho.form == "derivative" else None, ho, ctx.check)
        ctx.report(0.3, "scores and decision (with and without three-body terms)")
        test = None
        if ho.form == "derivative":
            ctx.report(0.25, "integral-form designs for the order test")
            test = build_designs(series, None, replace(ho, form="integral"), ctx.check)
        out = infer(designs, rows, n, ho, ctx.check, test)
        fit = out.fit
        ids = series.node_ids
        assumptions = assumptions_for(ho, noise_ratio)
        method = "D18 per-order STLSQ" + (" (symmetrised)" if ho.symmetrise else "")
        edges: list[InferredEdge] = []
        hyper: list[InferredHyperedge] = []
        index = {i: {j: c for c, j in enumerate(d.pair_nodes)} for i, d in enumerate(designs)}
        tindex = {i: {jk: d.n_pair + c for c, jk in enumerate(d.triads)} for i, d in enumerate(designs)}
        if ho.symmetrise:
            for a, b in fit.edges:
                wt = 0.5 * (fit.coef[a][index[a][b]] + fit.coef[b][index[b][a]])
                sc = 0.5 * (fit.pair_score[a, b] + fit.pair_score[b, a])
                edges.append(InferredEdge(source=ids[a], target=ids[b], score=float(sc), weight=float(wt),
                                          directed=False, method=method, assumptions=assumptions))
            for tri in fit.hyper:
                a, b, c = tri
                terms = [(a, b, c), (b, a, c), (c, a, b)]
                tw = float(np.mean([fit.coef[i][tindex[i][(j, k)]] for i, j, k in terms]))
                ts = float(np.mean([fit.triad_score[(i, j, k)] for i, j, k in terms]))
                hyper.append(InferredHyperedge(nodes=[ids[a], ids[b], ids[c]], score=ts, weight=tw, method=method,
                                               assumptions=assumptions))
        else:
            for i, j in fit.edges:
                edges.append(InferredEdge(source=ids[j], target=ids[i], score=float(fit.pair_score[i, j]),
                                          weight=float(fit.coef[i][index[i][j]]), directed=True, method=method,
                                          assumptions=assumptions))
            for i, j, k in fit.hyper:
                hyper.append(InferredHyperedge(nodes=[ids[i], ids[j], ids[k]], target=ids[i],
                                               score=float(fit.triad_score[(i, j, k)]),
                                               weight=float(fit.coef[i][tindex[i][(j, k)]]), method=method,
                                               assumptions=assumptions))
        edges.sort(key=lambda e: (-(e.score or 0.0), e.target, e.source))
        hyper.sort(key=lambda h: (-(h.score or 0.0), h.nodes))
        warnings += self._warnings(series, ho, out, designs, n_rows, p, noise_ratio, edges, hyper)
        ctx.report(1.0, "done")
        details: dict[str, Any] = {
            "task": "higher-order-network", "evidence_status": "inferred", "method": METHOD,
            "null_model": NULL_MODEL, "seed": config.seed, "assumptions": assumptions,
            "options": {"form": ho.form, "symmetrise": ho.symmetrise,
                        "threshold_pair": "auto" if ho.threshold_pair is None else ho.threshold_pair,
                        "threshold_triple": "auto" if ho.threshold_triple is None else ho.threshold_triple,
                        "min_delta_bic": ho.min_delta_bic, "precision": ho.precision,
                        "derivative": opts.derivative},
            "node_ids": ids, "states": series.states, "time_column": series.time_column,
            "target_state": opts.target, "coupling_term": opts.coupling_text, "triadic_term": ho.triadic_text,
            "node_term": opts.node_text, "params": opts.params, "node_intercept": opts.node_intercept,
            "fit_node_term": opts.fit_node_term, "trajectory_column": opts.trajectory_column,
            "trajectories": len(series.segments), "rows_per_node": n_rows, "columns_per_node": p,
            "derivative": dsum, "noise_ratio": noise_ratio,
            "higher_order_kept": out.kept_triads,
            "delta_bic_higher_order": rec._num(out.delta_bic),
            "n_triads_before_test": len(out.full.hyper),
            "threshold_pair": fit.threshold_pair, "threshold_triple": fit.threshold_triple,
            "scales": {"top_pair_weight": fit.tops[0], "top_triadic_weight": out.full.tops[1]},
            "per_node": {ids[i]: {"r2": rec._num(float(fit.r2[i])), "condition_number": rec._num(float(fit.cond[i])),
                                  "sigma2": float(out.sigma2[i]), "phi": float(out.phi[i]),
                                  "n_terms": int(fit.k[i])} for i in range(n)},
            "inferred_edges": [e.model_dump() for e in edges],
            "n_inferred_edges": len(edges),
            "inferred_hyperedges": [h.model_dump() for h in hyper],
            "n_inferred_hyperedges": len(hyper),
            "candidate_triangles": n * (n - 1) * (n - 2) // 6,
            "observed_graph": "none: D18 reads no graph and writes none; inferred interactions exist only in this "
                              "result",
            "seconds": round(time.monotonic() - t0, 3),
        }
        return DiscoveryResult(
            engine_id=ENGINE_ID, configuration=config, candidates=[], recommended_id=None,
            ranking_rule="edges and hyperedges ranked by their per-order survival score",
            backends=[BackendRun(backend="builtin-per-order-stlsq+bic", status="ok",
                                 n_candidates=len(edges) + len(hyper))],
            warnings=warnings,
            split_summary={"kind": "none", "rows_used": int(series.t.size), "rows_dropped": series.n_dropped,
                           "note": "D18 fits every node on all rows; interactions are evaluated by benchmarks "
                                   "against known hypergraphs (docs/NETWORK_DISCOVERY.md)"},
            details=details)

    def _warnings(self, series: NodeSeries, ho: _HOpts, out: _Outcome, designs: list[NodeDesign], n_rows: int,
                  p: int, noise_ratio: float, edges: list[InferredEdge], hyper: list[InferredHyperedge]
                  ) -> list[DiscoveryWarning]:
        fit = out.fit
        w: list[DiscoveryWarning] = []
        if n_rows < FEW_ROWS_PER_COLUMN * p:
            w.append(DiscoveryWarning(code="few-samples", message=(
                f"{n_rows} rows per node for {p} candidate columns (fewer than {FEW_ROWS_PER_COLUMN} per column): "
                "the three-body terms are poorly determined; record more runs")))
        if noise_ratio > rec.HIGH_NOISE:
            w.append(DiscoveryWarning(code="high-noise", message=(
                f"estimated noise is {noise_ratio:.1%} of the signal's standard deviation (warning above "
                f"{rec.HIGH_NOISE:.0%}): the scores are unreliable")))
        med_r2 = float(np.nanmedian(fit.r2)) if np.any(np.isfinite(fit.r2)) else float("nan")
        if np.isfinite(med_r2) and med_r2 < rec.POOR_FIT:
            w.append(DiscoveryWarning(code="poor-fit", severity="serious", message=(
                f"the selected interactions explain little of the response (median R^2 {med_r2:.3g}, warning below "
                f"{rec.POOR_FIT}): the stated form, its parameters, or full observation may be wrong")))
        med_cond = float(np.median(out.full.cond))
        if med_cond > rec.COND_LIMIT:
            w.append(DiscoveryWarning(code="non-identifiable", message=(
                f"the candidate columns are nearly collinear (median condition number {med_cond:.3g}"
                f", warning above {rec.COND_LIMIT:g}): the interactions are poorly determined by these data")))
        col = collinear_nodes(designs)
        if col:
            w.append(DiscoveryWarning(code="collinear-orders", message=(
                f"at {len(col)} node(s) many triadic columns lie almost in the span of the pairwise ones "
                f"(residual below {COLLINEAR_REL:.0%} of their norm): pairwise and three-body terms cannot be told "
                "apart there")))
        if not out.kept_triads:
            w.append(DiscoveryWarning(code="pairwise-suffices", severity="info", message=(
                f"the three-body terms do not improve the fit enough (delta BIC {out.delta_bic:.3g}, needed more than "
                f"{ho.min_delta_bic:g}): the pairwise-only model is reported (D15's question)")))
        if hyper and edges:
            inside = set()
            for h in hyper:
                inside |= {frozenset(x) for x in combinations(h.nodes, 2)}
            shadow = [e for e in edges if frozenset((e.source, e.target)) in inside]
            if shadow:
                w.append(DiscoveryWarning(code="inside-triangle", message=(
                    f"{len(shadow)} pairwise edge(s) join two nodes of a found triangle; a three-body term projects "
                    "partly onto pairwise columns, so they may be shadows of it: "
                    + ", ".join(f"{e.source}-{e.target}" for e in shadow[:10]))))
        w.append(DiscoveryWarning(code="inferred-not-observed", severity="info", message=(
            "the edges and hyperedges are inferred from the node time series under the stated assumptions (evidence "
            "status 'inferred'); they are not observed interactions and are kept apart from any observed graph")))
        w.append(DiscoveryWarning(code="partial-observation", severity="info", message=(
            "D18 assumes every node acting on the observed nodes is observed; an unobserved node's influence is "
            "attributed to observed nodes and can appear as spurious edges or triangles")))
        return w


STATUS_REASON = ("every triangle found with pairwise edge F1 >= 0.9 on 5 of 5 seeds for higher-order Kuramoto and "
                 "simplicial contagion (15 nodes, Erdos-Renyi plus 8 random triangles, noise 0 and 1 %), and "
                 "pairwise-suffices with no triangle on 5 of 5 controls each; gate passed (docs/BENCHMARKS_DISCOVERY.md, "
                 "higher-order interaction inference)")

__all__ = [
    "ENGINE_ID",
    "LIMITATIONS",
    "OPTIONS",
    "HigherOrderInteractionEngine",
    "build_designs",
    "fit_model",
    "infer",
    "order_test",
    "triadic_columns",
]
