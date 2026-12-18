"""D17 temporal network inference: known dynamics form, a network that switches at unknown times.

The data and the dynamics form are those of D15 (:mod:`.reconstruction`): node time series
and a stated ``d s_i/dt = f(x_i) + sum_j w_ij(t) g(x_i, x_j)``. D17 drops D15's assumption
that the weights are the same over the whole record: they are **piecewise constant**, and
the times at which they switch are unknown.

**Blocks.** The time range is cut into ``blocks`` equal intervals; the rows of every
trajectory (option ``trajectory_column``) whose time falls in a block belong to it. Switches
are placed on block boundaries and are shared by all trajectories, so the trajectories must
share the time axis (refused otherwise).

**Segment cost (integral form).** For node ``i`` each row covers two consecutive sampling
steps of one trajectory (``k0 -> k0 + 2``, non-overlapping): the response is the increment
of the target state, and the columns are three-point Simpson integrals of the ``n - 1``
coupling columns ``g(x_i, x_j)`` and of the free per-node columns of D15 (``node_intercept``,
``fit_node_term``). The integral form needs no derivative smoothing, so a switch spoils only
the one row that straddles it, and noise stays local (derivative estimates smooth across a
switch and over fast transients; in development they produced spurious extra switches; the
trapezoid rule's truncation error did too on noise-free Kuramoto data, Simpson's is about
600 times smaller). The sums ``Z^T Z``, ``Z^T y`` and ``y^T y`` are additive over rows, so
their prefix sums over blocks give the residual sum of squares ``RSS_i`` of the
all-candidates least-squares fit (D15's ridge on unit-RMS columns) of any run of blocks
exactly. The cost of a segment is

    sum_i RSS_i(segment) / (sigma_i^2 * phi_i)

with a per-node noise variance ``sigma_i^2`` and an autocorrelation inflation ``phi_i``
estimated once, before the search, from **local fits**: the record is cut into chunks of at
least ``2 p_i`` rows (``p_i`` free coefficients of node ``i``), each chunk is fitted on its
own, ``sigma_i^2`` is the pooled residual sum of squares over ``M - n_chunks p_i`` degrees of
freedom, floored at ``(precision * RMS of the increments)^2`` (option ``precision``, default
:data:`DEFAULT_PRECISION`: residual variation below the data's precision is not evidence),
and ``phi_i = (1 + rho_i) / (1 - rho_i)`` (clipped to ``[1, PHI_MAX]``) from the lag-1
autocorrelation ``rho_i`` of the chunk residuals within each trajectory. The variance is
shared by all segments, so a change of noise level alone does not create a switch; only a
change of coefficients lowers the cost.

**Search.** Each segment adds a penalty: ``bic`` (default) = ``sum_i p_i * log(M)`` with
``M`` rows in all, or a number (option ``penalty``). An exact dynamic programme over block
boundaries minimises the total cost plus penalties with at most ``max_changes`` switches;
every segment must hold at least ``min_rows`` rows (default ``3 max_i p_i``). For each switch
the result gives ``delta_bic`` (cost of removing it: the merged segment's cost minus the two
segments' costs minus one penalty; positive means the switch is supported) and a
**localisation interval**: the boundaries where the switch could sit, the others fixed, at a
total cost at most :data:`LOCALISATION` above the best (a heuristic, labelled so).

**Networks.** Each segment's rows go through D15's :func:`.reconstruction.reconstruct`
unchanged (survival scores, threshold ``auto`` = Otsu per segment, sequential thresholding).
Its edges are :class:`~usde.schemas.InferredEdge` with ``t_from``/``t_to``; consecutive
segments are compared (added, removed, kept edges).

**Windows mode** (``mode = windows``): D15 in sliding windows of ``window`` blocks every
``step`` blocks, for slow drift; it reports each pair's score and weight per window and
claims no switch.

The engine reads no graph and writes none; it never imports :mod:`usde.synthetic`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...expressions import ExpressionError, evaluate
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
from . import reconstruction as rec
from .common import NodeSeries, node_derivatives, prepare, select

FloatArray = NDArray[np.float64]

ENGINE_ID = "D17"
TASKS: tuple[str, ...] = ("temporal-network",)
MODES = ("segments", "windows")
DEFAULT_BLOCKS = 40
MIN_BLOCKS = 4
MAX_BLOCKS = 200
DEFAULT_MAX_CHANGES = 5
MAX_CHANGES = 20
DEFAULT_MAX_NODES = 50
MAX_NODES = 100
#: autocorrelation inflation ceiling
PHI_MAX = 100.0
#: cost units above the best for the localisation interval
LOCALISATION = 2.0
#: a localisation interval wider than this many blocks is warned about
WIDE_BLOCKS = 3
#: memory ceiling of the prefix Gram sums, bytes
MEMORY_LIMIT = 1.5e9
#: default relative precision of the data: residual sd below this fraction of the response's RMS is no evidence
DEFAULT_PRECISION = 1e-6
DEFAULT_WINDOW = 8
DEFAULT_STEP = 2

EXTRA_OPTIONS: dict[str, str] = {
    "mode": "segments (default: piecewise-constant network with switches) or windows (sliding-window D15)",
    "blocks": f"number of equal time blocks switches are placed between (default {DEFAULT_BLOCKS}, "
              f"{MIN_BLOCKS}-{MAX_BLOCKS})",
    "max_changes": f"most switches (default {DEFAULT_MAX_CHANGES}, at most {MAX_CHANGES})",
    "min_rows": "fewest rows in a segment (default 3 times the largest number of free coefficients of a node)",
    "penalty": "'bic' (default: sum of free coefficients times log of the number of rows) or a positive number, "
               "the cost of one more segment",
    "precision": f"relative precision of the data (default {DEFAULT_PRECISION:g}): the noise sd used in switch "
                 "costs is at least this fraction of the RMS of each node's increments",
    "window": f"windows mode: window length in blocks (default {DEFAULT_WINDOW})",
    "step": f"windows mode: step between windows in blocks (default {DEFAULT_STEP})",
}
OPTIONS: dict[str, str] = {
    **{k: v for k, v in rec.OPTIONS.items() if k != "max_nodes"},
    "max_nodes": f"refuse more nodes than this (default {DEFAULT_MAX_NODES}, at most {MAX_NODES})",
    **EXTRA_OPTIONS,
}

LIMITATIONS = [
    "Inferred edges are statements about these data under the stated assumptions, not observed links.",
    "The dynamics form (f, g and their parameters) must be known, as for D15.",
    "The network is piecewise constant; slow drift is only described by windows mode, which claims no switch.",
    "Switches are shared by all trajectories and placed on block boundaries (resolution: one block).",
    "Switch costs take Gaussian residuals with one variance per node and an AR(1) autocorrelation inflation; "
    "strongly non-Gaussian or non-stationary errors can create or hide switches.",
    "Every segment needs several rows per candidate column; short segments and quick synchronisation make "
    "the per-segment networks poorly determined.",
    f"At most {DEFAULT_MAX_NODES} nodes by default (option max_nodes, up to {MAX_NODES}).",
]

METHOD = ("optimal partitioning of time blocks (exact dynamic programme, BIC-type penalty per segment) on the "
          "residuals of all-candidates per-node regressions, then D15 (per-node sequential thresholding with "
          "survival scores) in each segment")
NULL_MODEL = ("none: a switch is kept when it lowers the total cost by more than one segment penalty (the "
              "no-switch model is the comparison); no resampling null")


@dataclass
class _TOpts:
    base: rec._Opts
    mode: str
    blocks: int
    max_changes: int
    min_rows: int | None
    penalty: float | None
    precision: float
    window: int
    step: int
    max_nodes: int


def _max_nodes(o: dict[str, Any]) -> int:
    return opt_int(o, "max_nodes", DEFAULT_MAX_NODES, 2, MAX_NODES)


def _options(config: DiscoveryConfiguration, states: list[str]) -> _TOpts:
    o = config.options
    base = rec._options(config, states, extra=EXTRA_OPTIONS, engine=ENGINE_ID)
    pen_raw = o.get("penalty", "bic")
    penalty = None if pen_raw == "bic" else opt_float(o, "penalty", 1.0, 1e-9, 1e12)
    min_rows_raw = o.get("min_rows")
    return _TOpts(base=base, mode=opt_str(o, "mode", "segments", set(MODES)),
                  blocks=opt_int(o, "blocks", DEFAULT_BLOCKS, MIN_BLOCKS, MAX_BLOCKS),
                  max_changes=opt_int(o, "max_changes", DEFAULT_MAX_CHANGES, 0, MAX_CHANGES),
                  min_rows=None if min_rows_raw is None else opt_int(o, "min_rows", 10, 2, 10_000_000),
                  penalty=penalty, precision=opt_float(o, "precision", DEFAULT_PRECISION, 0.0, 0.1),
                  window=opt_int(o, "window", DEFAULT_WINDOW, 2, MAX_BLOCKS),
                  step=opt_int(o, "step", DEFAULT_STEP, 1, MAX_BLOCKS), max_nodes=_max_nodes(o))


# ------------------------------------------------------------------ numerics


@dataclass
class Design:
    """Per-node designs over all rows: ``z[i]`` (rows, p_i) and ``y[i]`` (rows,)."""

    z: list[FloatArray]
    y: list[FloatArray]

    @property
    def p(self) -> list[int]:
        return [zi.shape[1] for zi in self.z]


def build_increments(series: NodeSeries, opts: rec._Opts) -> tuple[Design, FloatArray, NDArray[np.int64]]:
    """The integral-form design of every node over non-overlapping pairs of steps within each trajectory.

    Row ``k`` covers samples ``k0, k0 + 1, k0 + 2``: the response is the increment of the
    target state from ``k0`` to ``k0 + 2`` (minus the integral of ``f`` unless ``f`` is fitted);
    each column is the three-point Simpson integral (uneven spacing allowed) of a candidate
    column (``g(x_i, x_j)``, ``j != i``; the intercept integrates to the time span). A last
    single step of a trajectory is left out. Returns the design, the midpoint time of every
    row and its trajectory index.
    """
    n = series.n_nodes
    a = series.states.index(opts.target)
    segs = series.segments or [(0, series.t.size)]
    k0 = np.concatenate([np.arange(lo, hi - 2, 2) for lo, hi in segs])
    traj = np.concatenate([np.full(len(range(lo, hi - 2, 2)), k, np.int64) for k, (lo, hi) in enumerate(segs)])
    if k0.size == 0:
        raise ValueError("every trajectory needs at least three samples")
    t = series.t
    h1 = (t[k0 + 1] - t[k0])[:, None]
    h2 = (t[k0 + 2] - t[k0 + 1])[:, None]
    w0 = (h1 + h2) / 6 * (2 - h2 / h1)
    w1 = (h1 + h2) / 6 * (h1 + h2) ** 2 / (h1 * h2)
    w2 = (h1 + h2) / 6 * (2 - h1 / h2)

    def simpson(v: FloatArray) -> FloatArray:
        return np.asarray(w0 * v[k0] + w1 * v[k0 + 1] + w2 * v[k0 + 2], np.float64)

    fvals = None
    if opts.node is not None:
        env: dict[str, Any] = {**opts.params, "t": t[:, None]}
        for b, st in enumerate(series.states):
            env[st] = series.x[:, b, :]
        fvals = np.broadcast_to(evaluate(opts.node, env), (t.size, n)).astype(np.float64)
        if not np.all(np.isfinite(fvals)):
            raise ValueError("the node term is not finite on the data")
    zs: list[FloatArray] = []
    ys: list[FloatArray] = []
    for i in range(n):
        gm = rec._raw_columns(series, opts, i)
        if not np.all(np.isfinite(gm)):
            raise ValueError(f"the coupling term is not finite on the data of node {series.node_ids[i]!r}")
        cols = [simpson(gm[:, [j for j in range(n) if j != i]])]
        xi = series.x[:, a, i]
        y = xi[k0 + 2] - xi[k0]
        if opts.node_intercept:
            cols.append(h1 + h2)
        if fvals is not None:
            fi = simpson(fvals[:, i:i + 1])
            if opts.fit_node_term:
                cols.append(fi)
            else:
                y = y - fi[:, 0]
        zs.append(np.ascontiguousarray(np.hstack(cols)))
        ys.append(y)
    return Design(zs, ys), t[k0 + 1].copy(), traj


@dataclass
class Grams:
    """Prefix sums over blocks: ``a[i][b]`` = sum of Z^T Z over blocks < b, likewise ``c`` (Z^T y), ``s`` (y^T y)."""

    a: list[FloatArray]
    c: list[FloatArray]
    s: list[FloatArray]
    m: NDArray[np.int64]


def block_grams(design: Design, block: NDArray[np.int64], n_blocks: int) -> Grams:
    m = np.zeros(n_blocks + 1, np.int64)
    m[1:] = np.cumsum(np.bincount(block, minlength=n_blocks))
    order = np.argsort(block, kind="stable")
    bounds = np.searchsorted(block[order], np.arange(n_blocks + 1))
    aa, cc, ss = [], [], []
    for z, y in zip(design.z, design.y, strict=True):
        p = z.shape[1]
        a = np.zeros((n_blocks + 1, p, p))
        c = np.zeros((n_blocks + 1, p))
        s = np.zeros(n_blocks + 1)
        zo, yo = z[order], y[order]
        for b in range(n_blocks):
            lo, hi = bounds[b], bounds[b + 1]
            zb, yb = zo[lo:hi], yo[lo:hi]
            a[b + 1] = a[b] + zb.T @ zb
            c[b + 1] = c[b] + zb.T @ yb
            s[b + 1] = s[b] + yb @ yb
        aa.append(a)
        cc.append(c)
        ss.append(s)
    return Grams(aa, cc, ss, m)


def rss_from_sums(a: FloatArray, c: FloatArray, s: float, m: int) -> float:
    """Residual sum of squares of D15's all-candidates fit (ridge on unit-RMS columns) from the sums."""
    if m <= 0:
        return 0.0
    d = np.diag(a)
    rms = np.sqrt(np.maximum(d, 0.0) / m)
    ok = rms > 0
    if not np.any(ok):
        return max(float(s), 0.0)
    an = a[np.ix_(ok, ok)] / np.outer(rms[ok], rms[ok])
    cn = c[ok] / rms[ok]
    gam = np.linalg.solve(an + rec.RIDGE * m * np.eye(an.shape[0]), cn)
    rss = float(s - 2.0 * gam @ cn + gam @ an @ gam)
    return max(rss, 1e-12 * max(float(s), 1e-300))


def segment_rss(g: Grams, i: int, lo: int, hi: int) -> float:
    """RSS of node ``i`` on blocks ``[lo, hi)``."""
    return rss_from_sums(g.a[i][hi] - g.a[i][lo], g.c[i][hi] - g.c[i][lo], float(g.s[i][hi] - g.s[i][lo]),
                         int(g.m[hi] - g.m[lo]))


def noise_scale(design: Design, block: NDArray[np.int64], n_blocks: int, traj: NDArray[np.int64],
                precision: float = 0.0) -> tuple[FloatArray, FloatArray, int]:
    """``(sigma^2, phi, n_chunks)`` per node from local fits on chunks of whole blocks (module docstring)."""
    n = len(design.z)
    p_max = max(design.p)
    counts = np.bincount(block, minlength=n_blocks)
    chunk_of_block = np.zeros(n_blocks, np.int64)
    k, rows = 0, 0
    for b in range(n_blocks):
        if rows >= 2 * p_max and counts[b:].sum() >= 2 * p_max:
            k, rows = k + 1, 0
        chunk_of_block[b] = k
        rows += int(counts[b])
    chunk = chunk_of_block[block]
    n_chunks = int(chunk.max()) + 1
    sigma2 = np.zeros(n)
    phi = np.ones(n)
    for i in range(n):
        z, y = design.z[i], design.y[i]
        resid = np.zeros_like(y)
        for c in range(n_chunks):
            sel = chunk == c
            coef = rec._lstsq(z[sel], y[sel], rec.RIDGE)
            resid[sel] = y[sel] - z[sel] @ coef
        dof = max(1, y.size - n_chunks * z.shape[1])
        floor = (precision * float(np.sqrt(np.mean(y * y)))) ** 2
        sigma2[i] = max(float(resid @ resid) / dof, floor, 1e-300)
        same = (traj[1:] == traj[:-1]) & (chunk[1:] == chunk[:-1])
        r0, r1 = resid[:-1][same], resid[1:][same]
        den = float(np.sqrt((r0 @ r0) * (r1 @ r1)))
        rho = float(r0 @ r1) / den if den > 0 else 0.0
        rho = min(max(rho, 0.0), 0.999)
        phi[i] = float(np.clip((1 + rho) / (1 - rho), 1.0, PHI_MAX))
    return sigma2, phi, n_chunks


def cost_matrix(g: Grams, scale: FloatArray, min_rows: int, check: Any = lambda: None) -> FloatArray:
    """``C[lo, hi]`` = sum_i RSS_i / scale_i on blocks ``[lo, hi)``; ``inf`` when the segment is too short."""
    nb = g.m.size - 1
    c = np.full((nb + 1, nb + 1), np.inf)
    for lo in range(nb):
        check()
        for hi in range(lo + 1, nb + 1):
            if g.m[hi] - g.m[lo] < min_rows:
                continue
            c[lo, hi] = sum(segment_rss(g, i, lo, hi) / scale[i] for i in range(len(g.a)))
    return c


def partition(cost: FloatArray, penalty: float, max_changes: int) -> tuple[list[int], list[float]]:
    """Optimal boundaries ``[0, b1, ..., nb]`` and the best total (cost + penalties) for each number of switches."""
    nb = cost.shape[0] - 1
    k_max = max_changes + 1
    f = np.full((k_max + 1, nb + 1), np.inf)
    arg = np.zeros((k_max + 1, nb + 1), np.int64)
    f[0, 0] = 0.0
    for k in range(1, k_max + 1):
        for e in range(1, nb + 1):
            cand = f[k - 1, :e] + cost[:e, e]
            j = int(np.argmin(cand))
            f[k, e] = cand[j] + penalty
            arg[k, e] = j
    totals = [float(f[k, nb]) for k in range(1, k_max + 1)]
    finite = [k for k in range(1, k_max + 1) if np.isfinite(f[k, nb])]
    if not finite:
        raise ValueError("no segmentation satisfies min_rows")
    best_k = min(finite, key=lambda k: (f[k, nb], k))
    bounds = [nb]
    e = nb
    for k in range(best_k, 0, -1):
        e = int(arg[k, e])
        bounds.append(e)
    return bounds[::-1], totals


def switch_report(cost: FloatArray, penalty: float, bounds: list[int]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for k in range(1, len(bounds) - 1):
        lo, b, hi = bounds[k - 1], bounds[k], bounds[k + 1]
        delta = float(cost[lo, hi] - cost[lo, b] - cost[b, hi] - penalty)
        tot = np.array([cost[lo, x] + cost[x, hi] for x in range(lo + 1, hi)])
        best = float(np.min(tot))
        near = [lo + 1 + int(x) for x in np.flatnonzero(tot <= best + LOCALISATION)]
        out.append({"block": b, "delta_bic": delta, "interval_blocks": [min(near), max(near)]})
    return out


# ------------------------------------------------------------------ engine


def _sub(series: NodeSeries, mask: NDArray[np.bool_]) -> NodeSeries:
    return NodeSeries(series.time_column, series.states, series.node_ids, series.t[mask], series.x[mask])


def _sub_ctx(ctx: RunContext, lo: float, hi: float, label: str) -> RunContext:
    return RunContext(progress=lambda f, m: ctx.progress(lo + (hi - lo) * f, f"{label}: {m}"),
                      cancelled=ctx.cancelled, deadline=ctx.deadline, data_root=ctx.data_root)


def _blocks(series: NodeSeries, n_blocks: int) -> tuple[NDArray[np.int64], FloatArray, NDArray[np.int64]]:
    t = series.t
    lo, hi = float(t.min()), float(t.max())
    edges = np.linspace(lo, hi, n_blocks + 1)
    block = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_blocks - 1).astype(np.int64)
    traj = np.zeros(t.size, np.int64)
    for k, (a, b) in enumerate(series.segments or [(0, t.size)]):
        traj[a:b] = k
    return block, edges, traj


def _shared_axis_reason(series: NodeSeries, n_blocks: int) -> str | None:
    t = series.t
    lo, hi = float(t.min()), float(t.max())
    width = (hi - lo) / n_blocks
    for k, (a, b) in enumerate(series.segments or [(0, t.size)]):
        if t[a:b].min() - lo > width or hi - t[a:b].max() > width:
            label = series.segment_ids[k] if series.segment_ids else str(k)
            return (f"trajectory {label!r} covers t in [{t[a:b].min():g}, {t[a:b].max():g}], not the shared range "
                    f"[{lo:g}, {hi:g}]: D17 places switches on one time axis shared by all trajectories")
    return None


class TemporalNetworkEngine:
    """D17: infer a network that switches at unknown times from node time series, given the dynamics form."""

    def metadata(self) -> DiscoveryEngineSpec:
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="Temporal network inference", package="networks", status="implemented",
            summary="Known dynamics form, a network that switches at unknown times: optimal partitioning of the "
                    "record into segments (cost of per-node regressions plus a BIC-type penalty), then D15 "
                    "reconstruction in each segment; edges carry the interval in which they hold (evidence status "
                    "'inferred'). Windows mode follows slow drift with sliding-window D15.",
            data_kinds=["time-series"], backends=["builtin BIC partition + D15 STLSQ"],
            options=dict(OPTIONS), limitations=list(LIMITATIONS),
            status_reason=STATUS_REASON)

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        if data.kind not in ("time-series", "table"):
            reasons.append(f"needs node time series (a table with a time column), got {data.kind}")
        if config.objective.task not in TASKS:
            reasons.append(f"D17 does temporal network inference (task temporal-network), not "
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
        n = max(2, len(nodes))
        try:
            nb = opt_int(config.options, "blocks", DEFAULT_BLOCKS, MIN_BLOCKS, MAX_BLOCKS)
        except ValueError:
            nb = DEFAULT_BLOCKS
        secs = 1.0 + n * n_t * n * n * 4e-9 + nb * nb / 2 * n * (n ** 3) * 2e-9 + 3 * n * (0.02 + n_t * n * n * 2e-9)
        mem = 50 + (nb + 1) * n * n * n * 8 / 1e6 + n_t * n * n * 8 / 1e6
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=round(mem, 1),
                                notes=["prefix Gram sums per node and block; one small solve per node and pair of "
                                       "block boundaries; D15 once per segment"])

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("D17 cannot run on these data: " + "; ".join(comp.reasons))
        t0 = time.monotonic()
        ctx.report(0.0, "preparing data")
        _, states0, _, _ = select(data, config, _max_nodes(config.options),
                                  rec.trajectory_option(config.options))
        to = _options(config, states0)
        opts = to.base
        series = prepare(data, config, to.max_nodes, opts.trajectory_column)
        n = series.n_nodes
        reason = _shared_axis_reason(series, to.blocks)
        if reason:
            raise ValueError("D17 cannot run on these data: " + reason)
        p_node = n - 1 + int(opts.node_intercept) + int(opts.fit_node_term)
        if (to.blocks + 1) * n * p_node * p_node * 8 > MEMORY_LIMIT:
            raise ValueError(f"D17 cannot run on these data: {n} nodes and {to.blocks} blocks need more than "
                             f"{MEMORY_LIMIT / 1e9:g} GB of Gram sums; use fewer blocks or nodes")
        min_rows = to.min_rows if to.min_rows is not None else 3 * p_node
        if series.t.size < min_rows:
            raise ValueError(f"D17 cannot run on these data: {series.t.size} rows is fewer than min_rows = "
                             f"{min_rows} needed for one segment")
        warnings: list[DiscoveryWarning] = []
        if series.n_dropped:
            warnings.append(DiscoveryWarning(code="rows-dropped", severity="info", message=(
                f"{series.n_dropped} row(s) with a missing value were dropped; derivatives are estimated across "
                "the gaps")))
        ctx.report(0.03, "estimating derivatives")
        xdot, noise, dwarn, dsum = node_derivatives(series.t, series.x, opts.derivative, opts.resample, ctx.check,
                                                  series.segments)
        for w in dwarn[:5]:
            warnings.append(DiscoveryWarning(code="derivative", message=w))
        sd = np.std(series.x, axis=0)
        noise_ratio = float(np.median(noise / np.where(sd > 0, sd, 1.0)))
        block, edges_t, _ = _blocks(series, to.blocks)
        assumptions = [
            *rec.assumptions_for(opts, noise_ratio),
            "the network is piecewise constant in time" if to.mode == "segments"
            else "the network changes slowly compared with the window length",
            "switches are shared by all trajectories (one time axis)",
            "residuals are Gaussian with one variance per node and AR(1) autocorrelation" if to.mode == "segments"
            else "each window is long enough for D15",
        ]
        if to.mode == "windows":
            return self._windows(series, xdot, to, block, edges_t, warnings, assumptions, noise_ratio, dsum,
                                 config, ctx, t0)
        ctx.report(0.1, "building per-node designs")
        design, mid, step_traj = build_increments(series, opts)
        step_block = np.clip(np.searchsorted(edges_t, mid, side="right") - 1, 0, to.blocks - 1).astype(np.int64)
        grams = block_grams(design, step_block, to.blocks)
        sigma2, phi, n_chunks = noise_scale(design, step_block, to.blocks, step_traj, to.precision)
        scale = sigma2 * phi
        m_total = int(mid.size)
        penalty = (float(sum(design.p)) * math.log(m_total)) if to.penalty is None else to.penalty
        ctx.report(0.15, "segment costs")
        cost = cost_matrix(grams, scale, min_rows, ctx.check)
        bounds, totals = partition(cost, penalty, to.max_changes)
        switches = switch_report(cost, penalty, bounds)
        ctx.report(0.4, f"{len(bounds) - 2} switch(es); reconstructing segments")
        segs: list[dict[str, Any]] = []
        all_edges: list[InferredEdge] = []
        seg_edges: list[dict[tuple[str, str], float]] = []
        ids = series.node_ids
        k_seg = len(bounds) - 1
        for k in range(k_seg):
            lo_b, hi_b = bounds[k], bounds[k + 1]
            mask = (block >= lo_b) & (block < hi_b)
            sub = _sub(series, mask)
            r = rec.reconstruct(sub, xdot[mask], opts, _sub_ctx(ctx, 0.4 + 0.55 * k / k_seg,
                                                               0.4 + 0.55 * (k + 1) / k_seg, f"segment {k + 1}"))
            t_from, t_to = float(edges_t[lo_b]), float(edges_t[hi_b])
            edges = [InferredEdge(source=ids[j], target=ids[i], score=float(r.score[i, j]),
                                  weight=float(r.weight[i, j]), directed=not opts.symmetrise, method=r.method,
                                  assumptions=assumptions, t_from=t_from, t_to=t_to) for i, j in r.edges]
            edges.sort(key=lambda e: (-(e.score or 0.0), e.target, e.source))
            all_edges += edges
            seg_edges.append({(e.source, e.target): float(e.weight or 0.0) for e in edges})
            for wn in rec._warnings(sub, opts, r, noise_ratio):
                if wn.code in ("inferred-not-observed", "partial-observation"):
                    continue
                warnings.append(wn.model_copy(update={"message": f"segment {k + 1} (t {t_from:g} to {t_to:g}): "
                                                                 + wn.message}))
            if opts.symmetrise:
                pairs = [[ids[j], ids[i], float(r.score[i, j])] for i in range(n) for j in range(i + 1, n)]
            else:
                pairs = [[ids[j], ids[i], float(r.score[i, j])] for i in range(n) for j in range(n) if i != j]
            segs.append({"t_from": t_from, "t_to": t_to, "blocks": [lo_b, hi_b], "rows": int(mask.sum()),
                         "n_edges": len(edges), "threshold": r.threshold,
                         "median_r2": rec._num(float(np.nanmedian(r.r2))) if np.any(np.isfinite(r.r2)) else None,
                         "median_condition_number": rec._num(float(np.median(r.cond))),
                         "candidate_scores": pairs})
            if int(mask.sum()) < 1.5 * min_rows:
                warnings.append(DiscoveryWarning(code="few-samples", message=(
                    f"segment {k + 1} (t {t_from:g} to {t_to:g}) has {int(mask.sum())} rows, close to min_rows = "
                    f"{min_rows}: its network is poorly determined")))
        changes = []
        for k, sw in enumerate(switches):
            a, b = seg_edges[k], seg_edges[k + 1]
            sw["t"] = float(edges_t[sw["block"]])
            sw["interval"] = [float(edges_t[sw["interval_blocks"][0]]), float(edges_t[sw["interval_blocks"][1]])]
            changes.append({"t": sw["t"], "added": sorted([s, t] for s, t in set(b) - set(a)),
                            "removed": sorted([s, t] for s, t in set(a) - set(b)),
                            "kept": len(set(a) & set(b))})
            if sw["block"] in (1, to.blocks - 1):
                warnings.append(DiscoveryWarning(code="change-near-boundary", message=(
                    f"the switch at t = {sw['t']:g} is one block from the end of the record: it may be an edge "
                    "effect of the derivative estimates")))
            if sw["interval_blocks"][1] - sw["interval_blocks"][0] > WIDE_BLOCKS:
                warnings.append(DiscoveryWarning(code="wide-localisation", message=(
                    f"the switch at t = {sw['t']:g} could sit anywhere in t {sw['interval'][0]:g} to "
                    f"{sw['interval'][1]:g} within {LOCALISATION:g} cost units: its time is poorly determined")))
        if not switches:
            warnings.append(DiscoveryWarning(code="no-change-found", severity="info", message=(
                "no switch lowers the cost by more than one segment penalty: the data are consistent with one "
                "network over the whole record (D15's answer)")))
        if len(switches) == to.max_changes and to.max_changes > 0:
            warnings.append(DiscoveryWarning(code="max-changes-reached", message=(
                f"the best segmentation uses all max_changes = {to.max_changes} switches: there may be more, or "
                "the network drifts rather than switches (try mode windows)")))
        warnings += [DiscoveryWarning(code="inferred-not-observed", severity="info", message=(
            "the edges are inferred from the node time series under the stated assumptions (evidence status "
            "'inferred'); they are not observed links and are kept apart from any observed graph")),
            DiscoveryWarning(code="partial-observation", severity="info", message=(
                "D17 assumes every node acting on the observed nodes is observed; an unobserved node's influence "
                "is attributed to observed nodes and can appear as spurious edges or switches"))]
        ctx.report(1.0, "done")
        details: dict[str, Any] = {
            **self._common(series, to, assumptions, noise_ratio, dsum, config, min_rows),
            "change_points": switches,
            "n_change_points": len(switches),
            "segments": segs,
            "changes": changes,
            "inferred_edges": [e.model_dump() for e in all_edges],
            "n_inferred_edges": len(all_edges),
            "penalty": penalty,
            "penalty_rule": "bic: sum over nodes of free coefficients times log(rows)" if to.penalty is None
                            else "given (option penalty)",
            "best_total_by_switches": [rec._num(v) for v in totals],
            "noise_scale": {"sigma2": {ids[i]: float(sigma2[i]) for i in range(n)},
                            "phi": {ids[i]: float(phi[i]) for i in range(n)}, "chunks": n_chunks},
            "localisation_rule": f"heuristic: boundaries within {LOCALISATION:g} cost units of the best position, "
                                 "the other switches fixed",
            "seconds": round(time.monotonic() - t0, 3),
        }
        return self._result(config, all_edges, warnings, details, series,
                            "switches by optimal partitioning; edges per segment ranked by D15 score")

    def _common(self, series: NodeSeries, to: _TOpts, assumptions: list[str], noise_ratio: float,
                dsum: dict[str, Any], config: DiscoveryConfiguration, min_rows: int) -> dict[str, Any]:
        opts = to.base
        return {
            "task": "temporal-network", "mode": to.mode, "evidence_status": "inferred", "method": METHOD,
            "null_model": NULL_MODEL, "seed": config.seed, "assumptions": assumptions,
            "options": {"blocks": to.blocks, "max_changes": to.max_changes, "min_rows": min_rows,
                        "penalty": "bic" if to.penalty is None else to.penalty, "precision": to.precision,
                        "window": to.window,
                        "step": to.step, "threshold": "auto" if opts.threshold is None else opts.threshold,
                        "derivative": opts.derivative, "symmetrise": opts.symmetrise},
            "node_ids": series.node_ids, "states": series.states, "time_column": series.time_column,
            "target_state": opts.target, "coupling_term": opts.coupling_text, "node_term": opts.node_text,
            "params": opts.params, "node_intercept": opts.node_intercept, "fit_node_term": opts.fit_node_term,
            "trajectory_column": opts.trajectory_column, "trajectories": len(series.segments),
            "derivative": dsum, "noise_ratio": noise_ratio,
            "observed_graph": "none: D17 reads no graph and writes none; inferred edges exist only in this result",
        }

    def _result(self, config: DiscoveryConfiguration, edges: list[InferredEdge], warnings: list[DiscoveryWarning],
                details: dict[str, Any], series: NodeSeries, rule: str) -> DiscoveryResult:
        return DiscoveryResult(
            engine_id=ENGINE_ID, configuration=config, candidates=[], recommended_id=None, ranking_rule=rule,
            backends=[BackendRun(backend="builtin-bic-partition+stlsq", status="ok", n_candidates=len(edges))],
            warnings=warnings,
            split_summary={"kind": "none", "rows_used": int(series.t.size), "rows_dropped": series.n_dropped,
                           "note": "D17 fits every segment on its rows; switches and edges are evaluated by "
                                   "benchmarks against known switching networks (docs/NETWORK_DISCOVERY.md)"},
            details=details)

    def _windows(self, series: NodeSeries, xdot: FloatArray, to: _TOpts, block: NDArray[np.int64],
                 edges_t: FloatArray, warnings: list[DiscoveryWarning], assumptions: list[str], noise_ratio: float,
                 dsum: dict[str, Any], config: DiscoveryConfiguration, ctx: RunContext, t0: float
                 ) -> DiscoveryResult:
        opts = to.base
        ids = series.node_ids
        n = len(ids)
        if to.window > to.blocks:
            raise ValueError(f"D17 cannot run on these data: window = {to.window} blocks is longer than blocks = "
                             f"{to.blocks}")
        starts = list(range(0, to.blocks - to.window + 1, to.step))
        wins: list[dict[str, Any]] = []
        sel: list[set[tuple[int, int]]] = []
        score_ts: dict[tuple[int, int], list[float]] = {}
        weight_ts: dict[tuple[int, int], list[float]] = {}
        p_node = n - 1 + int(opts.node_intercept) + int(opts.fit_node_term)
        for w, s in enumerate(starts):
            mask = (block >= s) & (block < s + to.window)
            sub = _sub(series, mask)
            if sub.t.size < 2 * p_node:
                raise ValueError(f"D17 cannot run on these data: window {w + 1} has {sub.t.size} rows, fewer than "
                                 f"two per candidate column ({2 * p_node}); use longer windows")
            r = rec.reconstruct(sub, xdot[mask], opts, _sub_ctx(ctx, 0.1 + 0.85 * w / len(starts),
                                                               0.1 + 0.85 * (w + 1) / len(starts),
                                                               f"window {w + 1}"))
            sel.append(set(r.edges))
            for i in range(n):
                for j in range(n):
                    if i != j:
                        score_ts.setdefault((i, j), []).append(float(r.score[i, j]))
                        weight_ts.setdefault((i, j), []).append(float(r.weight[i, j]))
            wins.append({"t_from": float(edges_t[s]), "t_to": float(edges_t[s + to.window]),
                         "rows": int(mask.sum()), "n_edges": len(r.edges), "threshold": r.threshold})
        all_edges: list[InferredEdge] = []
        active = sorted(set().union(*sel)) if sel else []
        for i, j in active:
            w = 0
            while w < len(sel):
                if (i, j) not in sel[w]:
                    w += 1
                    continue
                v = w
                while v + 1 < len(sel) and (i, j) in sel[v + 1]:
                    v += 1
                sc = score_ts[(i, j)][w:v + 1]
                wt = weight_ts[(i, j)][w:v + 1]
                all_edges.append(InferredEdge(source=ids[j], target=ids[i], score=float(np.median(sc)),
                                              weight=float(np.median(wt)), directed=not opts.symmetrise,
                                              method="D15 per-node STLSQ in sliding windows", assumptions=assumptions,
                                              t_from=wins[w]["t_from"], t_to=wins[v]["t_to"]))
                w = v + 1
        all_edges.sort(key=lambda e: (e.t_from or 0.0, -(e.score or 0.0), e.target, e.source))
        warnings.append(DiscoveryWarning(code="windows-not-switches", severity="info", message=(
            "windows mode describes how scores and weights change between overlapping windows; it claims no "
            "switch times (an edge's t_from/t_to span the windows in which it was selected)")))
        warnings.append(DiscoveryWarning(code="inferred-not-observed", severity="info", message=(
            "the edges are inferred from the node time series under the stated assumptions (evidence status "
            "'inferred'); they are not observed links")))
        ctx.report(1.0, "done")
        details = {
            **self._common(series, to, assumptions, noise_ratio, dsum, config, 0),
            "windows": wins,
            "pair_series": {f"{ids[j]}->{ids[i]}": {"score": score_ts[(i, j)], "weight": weight_ts[(i, j)]}
                            for i, j in active},
            "inferred_edges": [e.model_dump() for e in all_edges],
            "n_inferred_edges": len(all_edges),
            "seconds": round(time.monotonic() - t0, 3),
        }
        return self._result(config, all_edges, warnings, details, series,
                            "edges per sliding window ranked by D15 score")


STATUS_REASON = ("one switch found within 5 % of the record and edge F1 >= 0.9 in both segments on 5 of 5 "
                 "seeds for graph diffusion and Kuramoto (20 nodes, Erdos-Renyi, noise 0 and 1 %), and no "
                 "switch on 5 of 5 controls each; gate passed (docs/BENCHMARKS_DISCOVERY.md, temporal network "
                 "inference)")

__all__ = [
    "ENGINE_ID",
    "LIMITATIONS",
    "OPTIONS",
    "TemporalNetworkEngine",
    "block_grams",
    "build_increments",
    "cost_matrix",
    "noise_scale",
    "partition",
    "rss_from_sums",
    "segment_rss",
    "switch_report",
]
