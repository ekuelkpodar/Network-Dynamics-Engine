"""D20 hidden-node inference: evidence for unobserved nodes or states acting on observed nodes.

The data are D15's (:mod:`.reconstruction`): node time series of the OBSERVED nodes, one
column per node and state, several runs. The user states D15's dynamics form

    d s_i / dt = f(x_i) + sum_{j observed} w_ij g(x_i, x_j)  [+ sum_h v_ih g(x_i, s_h)]

where the bracketed terms come from nodes ``h`` that are not in the data, with unknown
states ``s_h(t)``. D20 asks whether such terms are needed, how many separate hidden
sources there are, which observed nodes each one drives, and which of D15's edges may be
proxies for a hidden node. It does not reconstruct a hidden node's equation, and its
estimate of a hidden state is a diagnostic, not a trajectory; no symbolic output.

**1. Observed fit.** D15 runs unchanged on the observed nodes (its derivative-form
selection and threshold). Every node's selected support is then refitted in the integral
form (increments over ``steps`` sampling steps against composite-Simpson integrals of the
columns, as D18's order test), where noise-free data leave residuals near the integration
error instead of the derivative-estimation error.

**2. Hidden-state model of the residuals.** A hidden source is a hidden node's state
``s(t)`` entering through the user's coupling term: over a window of length ``h`` it
adds ``v_i h g(xbar_i, s(tau))`` to node ``i``'s increment (``xbar_i`` the window mean of
the node's state, ``tau`` the window's mid time, ``<state>_j`` of the coupling term
replaced by ``s``). A hidden node's state is smooth, so ``s`` is a polynomial of degree
``latent_degree`` (Legendre basis, default 8) within each run; measurement noise cannot
imitate it. D15's selected columns have already absorbed part of a hidden node's
influence (that is how proxy edges arise), so the model is compared with each node's
residual after projecting that node's selected and free columns out of it as well. The
residuals are standardised per node by their first-round RMS, with a floor: relative to
the RMS of the node's increments, the scale is at least ``precision`` and at least a tenth
of the largest relative residual of any node (:data:`RELATIVE_FLOOR`). Residuals at the
level of integration error then stay near zero, and nodes with only a small misfit
count in proportion to it instead of weighing as much as the nodes a hidden node drives. ``v`` is fitted by least squares and ``s`` by damped Gauss-Newton
on the polynomial coefficients, alternately; a new source starts from the best of a few
deterministic guesses (the mean state of the nodes loading most on the leading singular
vector of what is left, and each of those nodes' own states).

**3. How many sources: parallel analysis.** ``lambda_m``, the residual sum of squares the
m-th source removes per row (in units of one node's standardised residual variance), is
compared with its distribution when the residuals carry no shared signal: every node's
residuals are re-ordered by run independently of the other nodes (runs of equal length
are permuted; a run of unique length is shifted circularly), multiplied by a random sign
per run and projected again, which keeps every node's autocorrelation and breaks any
signal shared across nodes, also one whose shape repeats from run to run (residual noise
is taken as symmetric). Sources are added while ``lambda_m`` exceeds the null's ``1 -
alpha`` quantile and is at least ``min_effect`` (default 0.25 node residual variances;
with noise-free data without hidden nodes every residual is below the precision floor,
so no source reaches it). Scrambling a strong first source gives the null many
independent node signals that a later source fits easily, so weaker later sources are
missed (two hidden nodes often appear as one). Option ``pa_null = revised`` (Green et
al. 2012) keeps the fit with the sources already found in the null data and permutes
only its residuals; it finds later sources but also reads the misfit a first source
leaves as further sources, so it is not the default (USDE decision D-30).

**4. Joint refit.** D15's selection runs again with the columns ``g(x_i, 0)`` and
``g(x_i, s_c) - g(x_i, 0)`` (the fitted hidden states, at every sample) free in every
node's design, at the threshold of the first D15 run. Steps 2-4 repeat (at most
``refit_rounds`` more times) on supports that only grow: D15's plus every edge a rerun
added (edges a hidden node had masked, whose residual would otherwise look like further
sources); an edge a rerun drops stays projected out, so it cannot turn into residual
structure either. The loop ends when no rerun adds an edge. D15 edges dropped by the last
rerun are reported as **proxy edges**. A hidden state is poorly identified within a run
when it is close to its neighbours' states (diffusion), and its free column can then also
explain true edges into the driven nodes: proxy edges are candidates.

**5. Driven nodes.** Node ``i`` is driven by source ``c`` when adding that source's
column to the node's final model without it lowers the residual sum of squares by more
than the same hidden state taken from other runs does (a run-permutation test with
:data:`DRIVEN_PERMUTATIONS` permutations, which keeps the state's shape and breaks its
alignment with the node; Holm-corrected over the nodes at ``alpha``). A source driving one node is ``local``: a hidden
state of that node or a hidden neighbour of it alone (the data do not tell them apart).
A source driving none is dropped.

Several hidden nodes with the same observed neighbours appear as one source, so counts
are lower bounds. Every source is an :class:`~usde.schemas.InferredHiddenSource` and every
edge an :class:`~usde.schemas.InferredEdge`, both with evidence status ``inferred``;
nothing is written into any graph or dataset.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...expressions import Expr, ExpressionError, evaluate, variables
from ...ingestion.readers import LoadedData
from ...schemas import (
    BackendRun,
    Compatibility,
    DiscoveryConfiguration,
    DiscoveryEngineSpec,
    DiscoveryResult,
    DiscoveryWarning,
    InferredEdge,
    InferredHiddenSource,
    ResourceEstimate,
)
from ..base import RunContext, opt_float, opt_int
from . import reconstruction as rec
from .common import (
    DEFAULT_MAX_NODES,
    MAX_NODES_CEILING,
    NodeSeries,
    node_derivatives,
    prepare,
    select,
)
from .higher_order import _simpson

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

ENGINE_ID = "D20"
TASKS: tuple[str, ...] = ("hidden-node",)
DEFAULT_STEPS = 2
MAX_STEPS = 200
DEFAULT_PRECISION = 1e-3
DEFAULT_ALPHA = 0.05
DEFAULT_N_NULL = 100
DEFAULT_MAX_HIDDEN = 3
MAX_HIDDEN = 10
DEFAULT_REFIT_ROUNDS = 3
DEFAULT_MIN_RUNS = 8
DEFAULT_MIN_EFFECT = 0.25
DEFAULT_LATENT_DEGREE = 8
#: alternating fit of a source: most sweeps, Gauss-Newton steps per sweep, relative tolerance
SWEEPS = 15
GN_STEPS = 3
FIT_TOL = 1e-7
#: driven-node test: run permutations, and the smallest gain (relative RMS of the node's increments) that counts
DRIVEN_PERMUTATIONS = 999
DRIVEN_MIN_GAIN = 1e-3
#: rows per column below which the data are refused, and below which few-samples is given
MIN_ROWS_PER_COLUMN = 2
FEW_ROWS_PER_COLUMN = 5
#: residual scale floor relative to the largest relative residual of any node
RELATIVE_FLOOR = 0.1
#: form-mismatch: share of a driven node's excess residual the sources leave unexplained
MISMATCH_SHARE = 0.5

EXTRA_OPTIONS: dict[str, str] = {
    "max_hidden": f"largest number of hidden sources tested (default {DEFAULT_MAX_HIDDEN}, at most {MAX_HIDDEN})",
    "alpha": f"significance level of the parallel analysis and of the driven-node tests (default {DEFAULT_ALPHA})",
    "n_null": f"run permutations of the parallel-analysis null (default {DEFAULT_N_NULL})",
    "min_effect": f"a source must remove at least this many node residual variances per row (default "
                  f"{DEFAULT_MIN_EFFECT:g})",
    "refit_rounds": f"most rounds of joint refit (default {DEFAULT_REFIT_ROUNDS})",
    "min_runs": f"refuse data with fewer runs (default {DEFAULT_MIN_RUNS}; the null permutes runs)",
    "steps": f"sampling steps per integration window, even (default {DEFAULT_STEPS}); longer windows average "
             "measurement noise down",
    "latent_degree": f"a hidden state is a polynomial of this degree in time within each run (default "
                     f"{DEFAULT_LATENT_DEGREE})",
    "pa_null": "null of the parallel analysis: 'plain' (default; every residual permuted) or 'revised' (the fit "
               "with the sources already found kept; more sensitive to weaker later sources and to misfit)",
    "precision": f"relative precision of the data (default {DEFAULT_PRECISION:g}): residuals below this fraction of "
                 "the RMS of a node's increments count as zero",
}
OPTIONS: dict[str, str] = {
    **{k: v for k, v in rec.OPTIONS.items() if k != "symmetrise"},
    **EXTRA_OPTIONS,
}

LIMITATIONS = [
    "Hidden sources are evidence that something unobserved acts on the observed nodes, under the stated "
    "assumptions; they are not observed nodes, and their estimated states are not trajectories of any node.",
    "The dynamics form (f, g and their parameters) must be known, hidden nodes must act through the same coupling "
    "term, and the coupling term may use only the target state; a wrong form gives residual structure that is "
    "reported as hidden sources or as form-mismatch.",
    "Several hidden nodes with the same observed neighbours appear as one source: the count is a lower bound.",
    "A source driving one node (kind 'local') may be a hidden state of that node or a hidden neighbour of it alone.",
    "A hidden node that quickly follows its observed neighbours is partly explained by proxy edges among them and "
    "leaves little residual; a hidden node with few observed neighbours gives little shared signal.",
    "The joint refit can drop true edges into a driven node as well as proxies: the fitted hidden state is poorly "
    "identified within a run when it is close to the driven nodes' neighbours' states (diffusion), and its free "
    "column then also explains those edges; proxy edges are candidates, and the benchmark reports missed edges.",
    "The null permutes runs: at least min_runs runs (default 8), of equal length where possible.",
]

METHOD = ("D15 reconstruction, integral-form refit, hidden-state model of the standardised residuals (smooth state per "
          "run through the coupling term, D15's columns projected out), parallel analysis against run-permuted and "
          "sign-flipped residuals, joint refit (D15 rerun), and run-permutation tests for the driven nodes")
NULL_MODEL = ("no signal shared across observed nodes: every node's residuals re-ordered by run and sign-flipped per run "
              "independently of the other nodes (parallel analysis; with pa_null = 'revised', to test source k the fit "
              "with k - 1 sources is kept and only its residuals are permuted)")


@dataclass
class _DOpts:
    base: rec._Opts
    max_hidden: int
    alpha: float
    n_null: int
    min_effect: float
    refit_rounds: int
    min_runs: int
    steps: int
    precision: float
    latent_degree: int
    max_nodes: int
    pa_null: str


def _max_nodes(o: dict[str, Any]) -> int:
    return opt_int(o, "max_nodes", DEFAULT_MAX_NODES, 3, MAX_NODES_CEILING)


def _options(config: DiscoveryConfiguration, states: list[str]) -> _DOpts:
    o = config.options
    if "symmetrise" in o:
        raise ValueError("D20 works on directed per-node fits: option 'symmetrise' is not accepted")
    unknown = sorted(set(o) - set(OPTIONS))
    if unknown:
        raise ValueError(f"unknown option(s) {unknown}; D20 options: {sorted(OPTIONS)}")
    base = rec._options(config, states, extra=EXTRA_OPTIONS, engine=ENGINE_ID)
    if states:
        other = {f"{s}_{r}" for s in states for r in "ij"} - {f"{base.target}_i", f"{base.target}_j"}
        used = variables(base.coupling) & other
        if used:
            raise ValueError(f"D20 needs a coupling term in the target state {base.target!r} only (a hidden node's "
                             f"state enters as <target>_j); it uses {sorted(used)}")
    pa_null = str(o.get("pa_null", "plain"))
    if pa_null not in ("plain", "revised"):
        raise ValueError(f"option 'pa_null' must be 'plain' or 'revised', got {pa_null!r}")
    steps = opt_int(o, "steps", DEFAULT_STEPS, 2, MAX_STEPS)
    if steps % 2:
        raise ValueError("option 'steps' must be even (composite Simpson over pairs of steps)")
    return _DOpts(base=base, max_hidden=opt_int(o, "max_hidden", DEFAULT_MAX_HIDDEN, 1, MAX_HIDDEN),
                  alpha=opt_float(o, "alpha", DEFAULT_ALPHA, 1e-6, 0.5),
                  n_null=opt_int(o, "n_null", DEFAULT_N_NULL, 19, 10_000),
                  min_effect=opt_float(o, "min_effect", DEFAULT_MIN_EFFECT, 0.0, 1e6),
                  refit_rounds=opt_int(o, "refit_rounds", DEFAULT_REFIT_ROUNDS, 0, 20),
                  min_runs=opt_int(o, "min_runs", DEFAULT_MIN_RUNS, 2, 100_000), steps=steps,
                  precision=opt_float(o, "precision", DEFAULT_PRECISION, 0.0, 0.1),
                  latent_degree=opt_int(o, "latent_degree", DEFAULT_LATENT_DEGREE, 0, 30), max_nodes=_max_nodes(o),
                  pa_null=pa_null)


# ------------------------------------------------------------------ design


@dataclass
class Design:
    """Node ``i``'s integral-form design: pairwise columns of ``others``, free columns, response."""

    g: FloatArray
    u: FloatArray | None
    y: FloatArray
    others: list[int]


@dataclass
class Designs:
    nodes: list[Design]
    run: IntArray  # trajectory of every row
    noise: FloatArray  # noise scale of every node's increments (sqrt(2) times D15's noise estimate)
    rms_y: FloatArray  # RMS of every node's increments
    tau: FloatArray  # mid time of every row's integration window
    h: FloatArray  # length of every row's integration window
    xbar: FloatArray  # window mean of every node's target state (rows x n)

    @property
    def m(self) -> int:
        return int(self.run.size)


def build_designs(series: NodeSeries, d: _DOpts, noise: FloatArray, check: Any = lambda: None) -> Designs:
    """Every node's integral-form design (see the module docstring)."""
    opts = d.base
    n = series.n_nodes
    a = series.states.index(opts.target)
    k0, traj, integ = _simpson(series, d.steps)
    h = (series.t[k0 + d.steps] - series.t[k0])[:, None]
    node_env: dict[str, Any] = {**opts.params, "t": series.t[:, None]}
    for b, s in enumerate(series.states):
        node_env[s] = series.x[:, b, :]
    fint = None
    if opts.node is not None:
        fvals = np.broadcast_to(evaluate(opts.node, node_env), (series.t.size, n)).astype(np.float64)
        if not np.all(np.isfinite(fvals)):
            raise ValueError("the node term is not finite on the data")
        fint = integ(fvals)
    out: list[Design] = []
    noise_scale = np.zeros(n)
    rms_y = np.zeros(n)
    for i in range(n):
        check()
        gm = rec._raw_columns(series, opts, i)
        if not np.all(np.isfinite(gm)):
            raise ValueError(f"the coupling term is not finite on the data of node {series.node_ids[i]!r}")
        others = [j for j in range(n) if j != i]
        g = integ(gm[:, others])
        y = series.x[k0 + d.steps, a, i] - series.x[k0, a, i]
        ucols: list[FloatArray] = []
        if opts.node_intercept:
            ucols.append(h[:, 0])
        if fint is not None:
            if opts.fit_node_term:
                ucols.append(fint[:, i])
            else:
                y = y - fint[:, i]
        u = np.column_stack(ucols) if ucols else None
        rms_y[i] = float(np.sqrt(np.mean(y * y))) if y.size else 0.0
        noise_scale[i] = float(np.sqrt(2.0)) * float(noise[a, i])
        out.append(Design(g=g, u=u, y=y, others=others))
    tau = 0.5 * (series.t[k0] + series.t[k0 + d.steps])
    xbar = integ(series.x[:, a, :]) / h
    return Designs(nodes=out, run=np.asarray(traj, np.int64), noise=noise_scale, rms_y=rms_y, tau=tau, h=h[:, 0],
                   xbar=xbar)


# ------------------------------------------------------------------ node fits


def _lsq(cols: FloatArray, y: FloatArray) -> FloatArray:
    if cols.shape[1] == 0:
        return np.zeros(0)
    return rec._lstsq(cols, y)


@dataclass
class NodeFit:
    coef: FloatArray  # pairwise weights (length n - 1, zeros outside the support)
    r_pair: FloatArray  # residual of the pairwise part and the free columns (hidden part still in it)
    r_full: FloatArray  # residual of the whole model


def fit_node(dn: Design, support: NDArray[np.bool_], latent: FloatArray | None) -> NodeFit:
    """Least squares on the supported pairwise columns, the free columns and the hidden-source columns."""
    parts = [dn.g[:, support]]
    nu = 0 if dn.u is None else dn.u.shape[1]
    if dn.u is not None:
        parts.append(dn.u)
    nl = 0 if latent is None else latent.shape[1]
    if latent is not None:
        parts.append(latent)
    cols = np.hstack(parts)
    beta = _lsq(cols, dn.y)
    ns = int(np.count_nonzero(support))
    coef = np.zeros(dn.g.shape[1])
    coef[support] = beta[:ns]
    r_full = dn.y - cols @ beta
    r_pair = r_full + latent @ beta[ns + nu:ns + nu + nl] if latent is not None else r_full.copy()
    return NodeFit(coef=coef, r_pair=r_pair, r_full=r_full)


def node_basis(dn: Design, support: NDArray[np.bool_], extra: FloatArray | None = None) -> FloatArray:
    """Orthonormal basis of node ``i``'s selected pairwise and free columns and ``extra`` (rows x k)."""
    parts = [dn.g[:, support]]
    if dn.u is not None:
        parts.append(dn.u)
    if extra is not None:
        parts.append(extra[:, None])
    cols = np.hstack(parts)
    if cols.shape[1] == 0:
        return np.zeros((dn.y.size, 0))
    rms = np.sqrt(np.mean(cols * cols, axis=0))
    cols = cols[:, rms > 0] / rms[rms > 0]
    u, s, _ = np.linalg.svd(cols, full_matrices=False)
    keep = s > 1e-10 * (float(s[0]) if s.size else 1.0)
    return np.asarray(u[:, keep], np.float64)


# ------------------------------------------------------------------ hidden-state model


@dataclass
class Smooth:
    """A hidden state is smooth within a run: ``s(t) = sum_l P_l(t) beta_l`` per run (Legendre polynomials)."""

    rows: list[IntArray]  # rows of every run
    polys: list[FloatArray]  # Legendre values at those rows (rows of the run x L)
    basis: FloatArray  # all rows x (runs * L), block diagonal
    spans: list[tuple[float, float]]  # first and last window mid time of every run
    degree: int

    def at_times(self, values: FloatArray, segments: list[tuple[int, int]], t: FloatArray) -> FloatArray:
        """The polynomial of every run (fitted to ``values`` at its rows) evaluated at that run's samples."""
        out = np.zeros(t.size)
        for (idx, pl, (lo, hi)), (a, b) in zip(zip(self.rows, self.polys, self.spans, strict=True), segments,
                                               strict=True):
            beta = np.linalg.lstsq(pl, values[idx], rcond=None)[0]
            u = 2.0 * (t[a:b] - lo) / (hi - lo) - 1.0 if hi > lo else np.zeros(b - a)
            out[a:b] = np.polynomial.legendre.legvander(u, self.degree) @ beta
        return out

    def project(self, values: FloatArray) -> FloatArray:
        """Least-squares smooth of a per-row series, run by run."""
        out = np.zeros_like(values)
        for idx, pl in zip(self.rows, self.polys, strict=True):
            out[idx] = pl @ np.linalg.lstsq(pl, values[idx], rcond=None)[0]
        return out


def make_smooth(run: IntArray, tau: FloatArray, degree: int) -> Smooth:
    rows: list[IntArray] = []
    polys: list[FloatArray] = []
    spans: list[tuple[float, float]] = []
    for k in np.unique(run):
        idx = np.flatnonzero(run == k)
        t = tau[idx]
        lo, hi = float(t.min()), float(t.max())
        spans.append((lo, hi))
        u = 2.0 * (t - lo) / (hi - lo) - 1.0 if hi > lo else np.zeros_like(t)
        rows.append(idx)
        polys.append(np.asarray(np.polynomial.legendre.legvander(u, degree), np.float64))
    width = degree + 1
    basis = np.zeros((run.size, len(rows) * width))
    for q, (idx, pl) in enumerate(zip(rows, polys, strict=True)):
        basis[idx, q * width:(q + 1) * width] = pl
    return Smooth(rows=rows, polys=polys, basis=basis, spans=spans, degree=degree)


def pad_bases(q: list[FloatArray]) -> FloatArray:
    """The nodes' bases as one array n x rows x k (zero columns pad the narrower ones)."""
    k = max([qi.shape[1] for qi in q] + [1])
    out = np.zeros((len(q), q[0].shape[0] if q else 0, k))
    for i, qi in enumerate(q):
        out[i, :, : qi.shape[1]] = qi
    return out


@dataclass
class Latent:
    v: FloatArray  # weights, n x m (in standardised residual units)
    s: FloatArray  # hidden states, rows x m
    rss: float


class StateModel:
    """``r_ti ~ sum_c v_ic P_i h_t g(xbar_ti, s_tc)``: ``P_i`` removes node ``i``'s selected columns."""

    def __init__(self, coupling: Expr, target: str, params: dict[str, float], h: FloatArray, tau: FloatArray,
                 sm: Smooth):
        self.coupling = coupling
        self.target = target
        self.params = params
        self.h = h
        self.tau = tau
        self.sm = sm

    def g(self, xbar: FloatArray, s: FloatArray) -> FloatArray:
        """``h g(xbar, s)`` for every row and node (``s`` one value per row)."""
        env: dict[str, Any] = {**self.params, "t": self.tau[:, None], f"{self.target}_i": xbar,
                               f"{self.target}_j": s[:, None]}
        val = np.broadcast_to(evaluate(self.coupling, env), xbar.shape).astype(np.float64)
        return np.asarray(self.h[:, None] * val, np.float64)

    @staticmethod
    def _proj(q: FloatArray, m: FloatArray) -> FloatArray:
        """Remove each node's basis (``q``: n x rows x k) from its column of ``m`` (rows x n)."""
        return np.asarray(m - np.einsum("itk,ik->ti", q, np.einsum("itk,ti->ik", q, m)), np.float64)

    def columns(self, xbar: FloatArray, s: FloatArray, q: FloatArray | None) -> FloatArray:
        """Per source, the (projected) column of every node: rows x n x m."""
        out = np.zeros((xbar.shape[0], xbar.shape[1], s.shape[1]))
        for c in range(s.shape[1]):
            col = self.g(xbar, s[:, c])
            out[:, :, c] = col if q is None else self._proj(q, col)
        return out

    @staticmethod
    def _v_step(r: FloatArray, cols: FloatArray) -> FloatArray:
        m = cols.shape[2]
        la = np.einsum("tic,tid->icd", cols, cols)
        la += 1e-12 * np.maximum(np.trace(la, axis1=1, axis2=2), 1e-300)[:, None, None] * np.eye(m)
        return np.asarray(np.linalg.solve(la, np.einsum("tic,ti->ic", cols, r)[:, :, None])[:, :, 0], np.float64)

    def _s_step(self, e: FloatArray, xbar: FloatArray, s: FloatArray, v: FloatArray, q: FloatArray
                ) -> FloatArray:
        """Damped Gauss-Newton for one source's polynomial coefficients on the residual ``e`` it should explain."""
        b = self.sm.basis
        for _ in range(GN_STEPS):
            cur = self._proj(q, self.g(xbar, s))
            res = e - cur * v[None, :]
            old = float(np.sum(res * res))
            step = 1e-6 * (1.0 + np.abs(s))
            gs = (self.g(xbar, s + step) - self.g(xbar, s - step)) / (2 * step)[:, None]
            w = gs * v[None, :]  # rows x n: d(model)/d s, before projection
            # J_i = P_i diag(w_i) B;  J^T J = sum_i B^T diag(w_i^2) B - (Q_i^T diag(w_i) B)^T (Q_i^T diag(w_i) B)
            jtj = b.T @ (np.sum(w * w, axis=1)[:, None] * b)
            jtr = b.T @ np.sum(w * res, axis=1)
            a = np.matmul(np.transpose(q * w.T[:, :, None], (0, 2, 1)), b)  # n x k x (runs * L)
            jtj -= np.tensordot(a, a, axes=([0, 1], [0, 1]))
            damp = 1e-6 * max(float(np.trace(jtj)) / max(jtj.shape[0], 1), 1e-300)
            delta = np.linalg.solve(jtj + damp * np.eye(jtj.shape[0]), jtr)
            new = s + b @ delta
            res_new = e - self._proj(q, self.g(xbar, new)) * v[None, :]
            if float(np.sum(res_new * res_new)) < old:
                s = new
            else:
                half = 0.5 * (s + new)
                res_half = e - self._proj(q, self.g(xbar, half)) * v[None, :]
                if float(np.sum(res_half * res_half)) < old:
                    s = half
                else:
                    break
        return s

    def _refine(self, r: FloatArray, xbar: FloatArray, s: FloatArray, q: FloatArray, sweeps: int
                ) -> Latent:
        m = s.shape[1]
        rss0 = float(np.sum(r * r))
        prev = np.inf
        rss = rss0
        cols = self.columns(xbar, s, q)
        v = self._v_step(r, cols)
        for _ in range(sweeps):
            for c in range(m):
                others = [k for k in range(m) if k != c]
                e = r - (np.einsum("tic,ic->ti", cols[:, :, others], v[:, others]) if others else 0.0)
                s[:, c] = self._s_step(e, xbar, s[:, c], v[:, c], q)
                cols[:, :, c] = self._proj(q, self.g(xbar, s[:, c]))
                v = self._v_step(r, cols)
            rss = float(np.sum((r - np.einsum("tic,ic->ti", cols, v)) ** 2))
            if prev - rss <= FIT_TOL * rss0:
                break
            prev = rss
        return Latent(v=v, s=s, rss=rss)

    def fit(self, r: FloatArray, xbar: FloatArray, q: FloatArray, m: int, start: Latent | None = None
            ) -> Latent:
        """``m`` sources (warm start: the first sources of ``start``)."""
        rows, n = r.shape
        rss0 = float(np.sum(r * r))
        if m == 0 or rss0 == 0.0:
            return Latent(v=np.zeros((n, m)), s=np.zeros((rows, m)), rss=rss0)
        s = np.zeros((rows, 0)) if start is None else start.s[:, :m].copy()
        while s.shape[1] < m:
            if s.shape[1]:
                cols = self.columns(xbar, s, q)
                left = r - np.einsum("tic,ic->ti", cols, self._v_step(r, cols))
            else:
                left = r
            _, _, vt = np.linalg.svd(left, full_matrices=False)
            u = np.abs(vt[0])
            top = int(np.argmax(u))
            pick = u >= 0.5 * float(u.max())
            guesses = [self.sm.project(np.mean(xbar[:, pick], axis=1)), self.sm.project(xbar[:, top])]
            best: Latent | None = None
            for gs in guesses:
                trial = self._refine(r, xbar, np.column_stack([s, gs]), q, 2)
                if best is None or trial.rss < best.rss:
                    best = trial
            assert best is not None
            s = best.s
        return self._refine(r, xbar, s, q, SWEEPS)


def explained(r: FloatArray, xbar: FloatArray, q: FloatArray, m_max: int, model: StateModel) -> FloatArray:
    """``lambda_m``: residual sum of squares the m-th source removes, per row (m = 1..m_max; warm starts)."""
    rows = r.shape[0]
    prev = float(np.sum(r * r))
    out = np.zeros(m_max)
    start: Latent | None = None
    for m in range(1, m_max + 1):
        lat = model.fit(r, xbar, q, m, start)
        start = lat
        rss = min(lat.rss, prev)
        out[m - 1] = (prev - rss) / rows
        prev = rss
    return out


def null_orders(run: IntArray, n: int, rng: np.random.Generator) -> list[tuple[IntArray, FloatArray]]:
    """Per node, a re-ordering of the rows by run and a random sign per run (see the module docstring)."""
    ids = np.unique(run)
    blocks = {int(k): np.flatnonzero(run == k) for k in ids}
    by_len: dict[int, list[int]] = {}
    for k, b in blocks.items():
        by_len.setdefault(int(b.size), []).append(k)
    out: list[tuple[IntArray, FloatArray]] = []
    for _ in range(n):
        idx = np.empty(run.size, np.int64)
        sign = np.empty(run.size)
        for length, members in sorted(by_len.items()):
            if len(members) >= 2:
                perm = rng.permutation(len(members))
                for dst, src in zip(members, perm, strict=True):
                    idx[blocks[dst]] = blocks[members[int(src)]]
            else:
                b = blocks[members[0]]
                shift = int(rng.integers(max(1, length // 4), max(2, 3 * length // 4 + 1)))
                idx[b] = np.roll(b, shift)
        for b in blocks.values():
            sign[b] = 1.0 if rng.random() < 0.5 else -1.0
        out.append((idx, sign))
    return out


@dataclass
class Parallel:
    m: int
    lam: FloatArray
    quantile: FloatArray
    p_value: FloatArray


def parallel_analysis(r: FloatArray, xbar: FloatArray, q: FloatArray, run: IntArray, model: StateModel,
                      m_max: int, n_null: int, alpha: float, min_effect: float, rng: np.random.Generator,
                      check: Any = lambda: None, revised: bool = False) -> Parallel:
    """Number of sources: parallel analysis against run-permuted, sign-flipped residuals.

    Plain (default): every node's residuals are re-ordered by run and sign-flipped per run
    independently of the other nodes (and projected again), and ``lambda_k`` of these null
    data is computed with the same sequential fit as the observed ``lambda_k``.
    ``revised`` (Green et al. 2012): source ``k`` is tested against the observed fit with
    ``k - 1`` sources plus that fit's residuals, permuted in the same way; more sensitive to
    weaker later sources, and also to the misfit a first source leaves. The permutations are
    drawn up front (the random stream does not depend on the data); sources are tested only
    while the test goes on.
    """
    rows, n = r.shape
    orders = [null_orders(run, n, rng) for _ in range(n_null)]

    def permuted(e: FloatArray, b: int) -> FloatArray:
        eb = np.column_stack([orders[b][i][1] * e[orders[b][i][0], i] for i in range(n)])
        return StateModel._proj(q, eb)

    lam = np.full(m_max, np.nan)
    qn = np.full(m_max, np.nan)
    p = np.full(m_max, np.nan)
    m = 0
    prev: Latent | None = None
    prev_rss = float(np.sum(r * r))
    plain = [permuted(r, b) for b in range(n_null)] if not revised else []
    plain_fit: list[Latent | None] = [None] * len(plain)
    plain_rss = [float(np.sum(x * x)) for x in plain]
    for k in range(1, m_max + 1):
        check()
        lat = model.fit(r, xbar, q, k, prev)
        rss = min(lat.rss, prev_rss)
        lam[k - 1] = (prev_rss - rss) / rows
        null = np.zeros(n_null)
        if revised:
            fitted = (np.zeros_like(r) if prev is None
                      else np.einsum("tic,ic->ti", model.columns(xbar, prev.s, q), prev.v))
            e = r - fitted
            for b in range(n_null):
                check()
                rb = fitted + permuted(e, b)
                base = None if prev is None else model.fit(rb, xbar, q, k - 1, prev)
                base_rss = float(np.sum(rb * rb)) if base is None else base.rss
                nb = model.fit(rb, xbar, q, k, base)
                null[b] = (base_rss - min(nb.rss, base_rss)) / rows
        else:
            for b in range(n_null):
                check()
                nb = model.fit(plain[b], xbar, q, k, plain_fit[b])
                new_rss = min(nb.rss, plain_rss[b])
                null[b] = (plain_rss[b] - new_rss) / rows
                plain_fit[b], plain_rss[b] = nb, new_rss
        qn[k - 1] = float(np.quantile(null, 1.0 - alpha))
        p[k - 1] = (1.0 + float(np.sum(null >= lam[k - 1]))) / (1.0 + n_null)
        if lam[k - 1] > qn[k - 1] and lam[k - 1] >= min_effect:
            m = k
            prev, prev_rss = lat, rss
        else:
            break
    return Parallel(m=m, lam=lam, quantile=qn, p_value=p)


# ------------------------------------------------------------------ inference


def driven_test(ds: Designs, supports: list[NDArray[np.bool_]], cols: list[FloatArray | None], latent: Latent,
                offset: FloatArray, model: StateModel, rng: np.random.Generator, check: Any = lambda: None
                ) -> FloatArray:
    """Run-permutation p-values (n x m) that node ``i`` is driven by source ``c``.

    The statistic is the drop in node ``i``'s residual sum of squares when source ``c``'s
    column is added to its final model without it; under the null the same hidden state
    is taken from other runs (runs of equal length permuted, a run of unique length
    shifted circularly), which keeps its shape and breaks its alignment with the node.
    """
    n = len(ds.nodes)
    m = latent.v.shape[1]
    out = np.ones((n, m))
    for c in range(m):
        check()
        bases: list[FloatArray] = []
        resid = np.zeros((ds.m, n))
        for i in range(n):
            ci = cols[i]
            assert ci is not None
            keep = [0] + [k + 1 for k in range(m) if k != c]
            u_i = ds.nodes[i].u
            parts = [ds.nodes[i].g[:, supports[i]], ci[:, keep]] + ([] if u_i is None else [u_i])
            x = np.hstack(parts)
            rms = np.sqrt(np.mean(x * x, axis=0))
            x = x[:, rms > 0] / rms[rms > 0]
            u, sv, _ = np.linalg.svd(x, full_matrices=False)
            qi = u[:, sv > 1e-10 * (float(sv[0]) if sv.size else 1.0)]
            bases.append(qi)
            resid[:, i] = ds.nodes[i].y - qi @ (qi.T @ ds.nodes[i].y)
        q = pad_bases(bases)

        def gain(col: FloatArray, q: FloatArray = q, resid: FloatArray = resid) -> FloatArray:
            ct = StateModel._proj(q, col)
            num = np.sum(ct * resid, axis=0) ** 2
            den = np.sum(ct * ct, axis=0)
            return np.asarray(np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0), np.float64)

        obs = gain(model.g(ds.xbar, latent.s[:, c]) - offset)
        exceed = np.zeros(n)
        for _ in range(DRIVEN_PERMUTATIONS):
            idx = null_orders(ds.run, 1, rng)[0][0]
            exceed += gain(model.g(ds.xbar, latent.s[idx, c]) - offset) >= obs
        floor = (DRIVEN_MIN_GAIN * ds.rms_y) ** 2 * ds.m
        out[:, c] = np.where(obs > floor, (1.0 + exceed) / (1.0 + DRIVEN_PERMUTATIONS), 1.0)
    return out


def holm(p: FloatArray, alpha: float) -> NDArray[np.bool_]:
    """Holm's step-down rejections at family-wise level ``alpha``."""
    order = np.argsort(p, kind="stable")
    rej = np.zeros(p.size, dtype=bool)
    for rank, idx in enumerate(order):
        if p[idx] <= alpha / (p.size - rank):
            rej[idx] = True
        else:
            break
    return rej


@dataclass
class Outcome:
    supports0: list[NDArray[np.bool_]]
    supports: list[NDArray[np.bool_]]
    fits: list[NodeFit]
    pa: Parallel
    latent: Latent | None
    driven: NDArray[np.bool_]  # n x m
    p_driven: FloatArray  # n x m
    rounds: int
    excess: FloatArray  # per node: RMS of the pairwise-part residual over the noise scale
    unexplained_share: FloatArray  # per driven node: excess residual the sources leave
    m_tested: int
    scale: FloatArray  # per node: the standardising scale of its residuals
    final: rec.Reconstruction  # the last D15 selection (with the hidden-state columns, if any)


def _sample_columns(series: NodeSeries, d: _DOpts, sm: Smooth, s: FloatArray) -> list[FloatArray]:
    """Per node, the D15 design's free columns at every sample: ``g(x_i, 0)`` and, per source,
    ``g(x_i, s_c) - g(x_i, 0)`` (the fitted state's scale is free, so the two parts get separate coefficients)."""
    opts = d.base
    a = series.states.index(opts.target)
    segs = series.segments or [(0, series.t.size)]

    def g(sv: FloatArray) -> FloatArray:
        env: dict[str, Any] = {**opts.params, "t": series.t[:, None], f"{opts.target}_i": series.x[:, a, :],
                               f"{opts.target}_j": sv[:, None]}
        return np.broadcast_to(evaluate(opts.coupling, env), (series.t.size, series.n_nodes)).astype(np.float64)

    base = g(np.zeros(series.t.size))
    per = [base] + [g(sm.at_times(s[:, c], segs, series.t)) - base for c in range(s.shape[1])]
    return [np.column_stack([p[:, i] for p in per]) for i in range(series.n_nodes)]


def infer(series: NodeSeries, xdot: FloatArray, ds: Designs, recon: rec.Reconstruction, d: _DOpts,
          rng: np.random.Generator, ctx: RunContext) -> Outcome:
    """Steps 1-5 of the module docstring from D15's reconstruction."""
    check = ctx.check
    n = len(ds.nodes)
    weight = recon.weight
    fixed = replace(d.base, threshold=recon.threshold)
    supports0 = [weight[i, ds.nodes[i].others] != 0.0 for i in range(n)]
    supports = [s.copy() for s in supports0]
    fit_support = [s.copy() for s in supports0]
    sm = make_smooth(ds.run, ds.tau, d.latent_degree)
    model = StateModel(d.base.coupling, d.base.target, d.base.params, ds.h, ds.tau, sm)
    # the part of a hidden node's term that does not depend on its state (g at s = 0) is a per-node column
    offset = model.g(ds.xbar, np.zeros(ds.m))
    latent: Latent | None = None
    cols: list[FloatArray | None] = [None] * n
    pa = Parallel(m=0, lam=np.zeros(0), quantile=np.zeros(0), p_value=np.zeros(0))
    rounds = 0
    scale = np.ones(n)
    final = recon
    m_max = min(d.max_hidden, max(1, n - 1))
    for rnd in range(d.refit_rounds + 1):
        rounds = rnd + 1
        check()
        fits = [fit_node(ds.nodes[i], fit_support[i], cols[i]) for i in range(n)]
        r = np.column_stack([f.r_pair for f in fits])
        if rnd == 0:
            rel = np.sqrt(np.mean(r * r, axis=0)) / np.maximum(ds.rms_y, 1e-300)
            floor = max(d.precision, RELATIVE_FLOOR * float(np.max(rel)))
            scale = np.maximum(rel, floor) * np.maximum(ds.rms_y, 1e-300)
        r = r / scale[None, :]
        q = pad_bases([node_basis(ds.nodes[i], fit_support[i], offset[:, i]) for i in range(n)])
        r = StateModel._proj(q, r)
        ctx.report(0.4 + 0.5 * rnd / (d.refit_rounds + 1), f"parallel analysis and joint refit, round {rnd + 1}")
        pa = parallel_analysis(r, ds.xbar, q, ds.run, model, m_max, d.n_null, d.alpha, d.min_effect, rng, check,
                               d.pa_null == "revised")
        if pa.m == 0:
            latent = None
            cols = [None] * n
            supports = [x.copy() for x in supports0]
            final = recon
            break
        latent = model.fit(r, ds.xbar, q, pa.m)
        raw = model.columns(ds.xbar, latent.s, None) - offset[:, :, None]
        # column 0: the state-independent part g(x_i, 0); then one column per source
        cols = [np.column_stack([offset[:, i], raw[:, i, :]]) for i in range(n)]
        # D15's selection again, with the hidden-state columns free in every node's design
        final = rec.reconstruct(series, xdot, fixed, ctx, _sample_columns(series, d, sm, latent.s))
        supports = [final.weight[i, ds.nodes[i].others] != 0.0 for i in range(n)]
        # the states and the count are refitted on supports that only grow (D15's plus every edge a rerun added):
        # an edge the rerun drops stays projected out, so a true edge dropped with the proxies cannot turn into
        # residual structure that the next round reads as another source
        grown = [a | b for a, b in zip(fit_support, supports, strict=True)]
        if all(np.array_equal(a, b) for a, b in zip(grown, fit_support, strict=True)):
            break
        fit_support = grown
    fits = [fit_node(ds.nodes[i], supports[i], cols[i]) for i in range(n)]
    m = 0 if latent is None else latent.v.shape[1]
    driven = np.zeros((n, m), dtype=bool)
    p_driven = np.ones((n, m))
    share = np.full(n, np.nan)
    rows = ds.m
    if latent is not None:
        p_driven = driven_test(ds, supports, cols, latent, offset, model, rng, check)
        for c in range(m):
            driven[:, c] = holm(p_driven[:, c], d.alpha)
    noise = np.maximum(ds.noise, np.maximum(d.precision * ds.rms_y, 1e-300))
    excess = np.array([float(np.sqrt(np.mean(f.r_pair ** 2))) for f in fits]) / noise
    if m:
        for i in (int(v) for v in np.flatnonzero(driven.any(axis=1))):
            noise_ss = rows * noise[i] ** 2
            before = float(fits[i].r_pair @ fits[i].r_pair) - noise_ss
            after = float(fits[i].r_full @ fits[i].r_full) - noise_ss
            share[i] = max(after, 0.0) / before if before > 0 else 0.0
    return Outcome(supports0=supports0, supports=supports, fits=fits, pa=pa, latent=latent, driven=driven,
                   p_driven=p_driven, rounds=rounds, excess=excess, unexplained_share=share, m_tested=m_max,
                   scale=scale, final=final)


def assumptions_for(d: _DOpts, noise_ratio: float) -> list[str]:
    opts = d.base
    out = [a for a in rec.assumptions_for(opts, noise_ratio) if not a.startswith("all nodes that act")]
    out.append(f"unobserved nodes act through the same coupling term, their state entering as {opts.target}_j, and "
               f"their state is smooth (a polynomial of degree {d.latent_degree} in time within each run)")
    out.append("measurement noise independent across nodes and symmetric (the parallel-analysis null)")
    out.append("hidden nodes with the same observed neighbours are not told apart")
    return out


# ------------------------------------------------------------------ engine


class HiddenNodeEngine:
    """D20: evidence for unobserved nodes or states acting on the observed nodes, given the dynamics form."""

    def metadata(self) -> DiscoveryEngineSpec:
        return DiscoveryEngineSpec(
            id=ENGINE_ID, name="Hidden-node inference", package="networks", status="implemented",
            summary="Known dynamics form, possibly unobserved nodes: D15 reconstruction, then a hidden-state model "
                    "of the residuals tested by parallel analysis against run-permuted residuals, a joint refit "
                    "that flags proxy edges, and run-permutation tests for the nodes each hidden source drives; sources "
                    "and edges have evidence status 'inferred'.",
            data_kinds=["time-series"], backends=["builtin hidden-state model + parallel analysis"],
            options=dict(OPTIONS), limitations=list(LIMITATIONS), status_reason=STATUS_REASON)

    def check_compatibility(self, data: LoadedData, config: DiscoveryConfiguration) -> Compatibility:
        reasons: list[str] = []
        if data.kind not in ("time-series", "table"):
            reasons.append(f"needs node time series (a table with a time column), got {data.kind}")
        if config.objective.task not in TASKS:
            reasons.append(f"D20 does hidden-node inference (task hidden-node), not {config.objective.task}")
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
            _, _, nodes, _ = select(data, config, MAX_NODES_CEILING)
        except Exception:
            nodes = []
        n = max(3, len(nodes))
        n_null = DEFAULT_N_NULL
        try:
            n_null = int(config.options.get("n_null", DEFAULT_N_NULL))
        except (TypeError, ValueError):
            pass
        secs = 1.0 + n * (0.02 + n_t * n * n * 2e-9) + (DEFAULT_REFIT_ROUNDS + 1) * n_null * n_t * n * 2e-6
        return ResourceEstimate(seconds=round(secs, 1), memory_mb=round(50 + n_t * n * 8 * 6 / 1e6, 1),
                                notes=["D15 once, then per refit round a parallel analysis with n_null run "
                                       "permutations of the residuals"])

    def run(self, data: LoadedData, config: DiscoveryConfiguration, ctx: RunContext) -> DiscoveryResult:
        comp = self.check_compatibility(data, config)
        if not comp.compatible:
            raise ValueError("D20 cannot run on these data: " + "; ".join(comp.reasons))
        t0 = time.monotonic()
        ctx.report(0.0, "preparing data")
        _, states0, _, _ = select(data, config, _max_nodes(config.options), rec.trajectory_option(config.options))
        d = _options(config, states0)
        opts = d.base
        series = prepare(data, config, d.max_nodes, opts.trajectory_column)
        n = series.n_nodes
        if n < 3:
            raise ValueError("D20 cannot run on these data: at least 3 observed nodes are needed")
        segs = series.segments or [(0, series.t.size)]
        if len(segs) < d.min_runs:
            raise ValueError(f"D20 cannot run on these data: {len(segs)} run(s), at least {d.min_runs} are needed "
                             "(option min_runs; the null permutes runs): record more runs and name the run column "
                             "with option trajectory_column")
        n_rows = sum(len(range(lo, hi - d.steps, d.steps)) for lo, hi in segs)
        per_run = min(len(range(lo, hi - d.steps, d.steps)) for lo, hi in segs)
        if per_run <= d.latent_degree + 1:
            raise ValueError(f"D20 cannot run on these data: the shortest run has {per_run} integration windows; more "
                             f"than latent_degree + 1 = {d.latent_degree + 1} are needed: record longer runs, use a "
                             "smaller option steps or latent_degree")
        n_free = int(opts.node_intercept) + int(opts.fit_node_term)
        p = n - 1 + n_free + d.max_hidden
        if n_rows < MIN_ROWS_PER_COLUMN * p:
            raise ValueError(f"D20 cannot run on these data: {n_rows} integration windows per node for {p} columns "
                             f"({n - 1} pairwise, {n_free} free, up to {d.max_hidden} latent); at least "
                             f"{MIN_ROWS_PER_COLUMN} rows per column are needed: record more or longer runs")
        warnings: list[DiscoveryWarning] = []
        if series.n_dropped:
            warnings.append(DiscoveryWarning(code="rows-dropped", severity="info", message=(
                f"{series.n_dropped} row(s) with a missing value were dropped")))
        ctx.report(0.03, "estimating derivatives")
        xdot, noise, dwarn, dsum = node_derivatives(series.t, series.x, opts.derivative, opts.resample, ctx.check,
                                                  series.segments)
        for w in dwarn[:5]:
            warnings.append(DiscoveryWarning(code="derivative", message=w))
        sd = np.std(series.x, axis=0)
        noise_ratio = float(np.median(noise / np.where(sd > 0, sd, 1.0)))
        ctx.report(0.1, "D15 reconstruction of the observed nodes")
        recon = rec.reconstruct(series, xdot, opts, ctx)
        ctx.report(0.35, "integral-form designs")
        ds = build_designs(series, d, noise, ctx.check)
        rng = np.random.default_rng([config.seed, 20])
        out = infer(series, xdot, ds, recon, d, rng, ctx)
        ids = series.node_ids
        assumptions = assumptions_for(d, noise_ratio)
        method = "D20 hidden-state model"
        sources: list[InferredHiddenSource] = []
        dropped = 0
        m = out.driven.shape[1]
        for c in range(m):
            nodes = [i for i in range(n) if out.driven[i, c]]
            if not nodes:
                dropped += 1
                continue
            assert out.latent is not None
            sources.append(InferredHiddenSource(
                id=f"H{len(sources) + 1}", kind="network" if len(nodes) >= 2 else "local",
                driven_nodes=[ids[i] for i in nodes],
                loadings={ids[i]: float(out.latent.v[i, c]) for i in nodes},
                explained=float(out.pa.lam[c]) if c < out.pa.lam.size else None,
                p_value=float(out.pa.p_value[c]) if c < out.pa.p_value.size else None,
                method=method, assumptions=assumptions))
        edges: list[InferredEdge] = []
        proxies: list[InferredEdge] = []
        for i in range(n):
            others = ds.nodes[i].others
            for q, j in enumerate(others):
                if out.supports[i][q]:
                    edges.append(InferredEdge(source=ids[j], target=ids[i], score=float(out.final.score[i, j]),
                                              weight=float(out.fits[i].coef[q]), directed=True, method=method,
                                              assumptions=assumptions))
                elif out.supports0[i][q]:
                    proxies.append(InferredEdge(source=ids[j], target=ids[i], score=float(recon.score[i, j]),
                                                weight=float(recon.weight[i, j]), directed=True,
                                                method="D15 per-node STLSQ (dropped by the D20 joint refit)",
                                                assumptions=assumptions))
        edges.sort(key=lambda e: (-(e.score or 0.0), e.target, e.source))
        proxies.sort(key=lambda e: (-(e.score or 0.0), e.target, e.source))
        warnings += self._warnings(series, d, out, recon, n_rows, p, noise_ratio, sources, proxies, dropped)
        ctx.report(1.0, "done")
        details: dict[str, Any] = {
            "task": "hidden-node", "evidence_status": "inferred", "method": METHOD, "null_model": NULL_MODEL,
            "seed": config.seed, "assumptions": assumptions,
            "options": {"max_hidden": d.max_hidden, "latent_degree": d.latent_degree,
                        "alpha": d.alpha, "n_null": d.n_null, "min_effect": d.min_effect,
                        "refit_rounds": d.refit_rounds, "min_runs": d.min_runs, "steps": d.steps,
                        "precision": d.precision, "pa_null": d.pa_null, "derivative": opts.derivative,
                        "threshold": "auto" if opts.threshold is None else opts.threshold},
            "node_ids": ids, "states": series.states, "time_column": series.time_column,
            "target_state": opts.target, "coupling_term": opts.coupling_text, "node_term": opts.node_text,
            "params": opts.params, "node_intercept": opts.node_intercept, "fit_node_term": opts.fit_node_term,
            "trajectory_column": opts.trajectory_column, "trajectories": len(segs), "rows_per_node": n_rows,
            "derivative": dsum, "noise_ratio": noise_ratio,
            "n_hidden_sources": len(sources),
            "hidden_sources": [s.model_dump() for s in sources],
            "sources_without_driven_node": dropped,
            "parallel_analysis": {"lambda": [rec._num(float(v)) for v in out.pa.lam],
                                  "null_quantile": [rec._num(float(v)) for v in out.pa.quantile],
                                  "p_value": [rec._num(float(v)) for v in out.pa.p_value],
                                  "note": "computed only up to the first source count that fails the test (null: "
                                          "missing)",
                                  "m_selected": out.pa.m, "m_tested": out.m_tested,
                                  "units": "residual sum of squares removed per row, in units of one node's standardised residual variance"},
            "refit_rounds_used": out.rounds,
            "d15_threshold": recon.threshold,
            "inferred_edges": [e.model_dump() for e in edges],
            "n_inferred_edges": len(edges),
            "proxy_edges": [e.model_dump() for e in proxies],
            "n_proxy_edges": len(proxies),
            "n_d15_edges": len(recon.edges),
            "d15_edges": [[ids[j], ids[i]] for i, j in recon.edges],
            "d15_edges_format": "[source, target] of D15's reconstruction before D20's refit",
            "n_added_edges": int(sum(int(np.count_nonzero(out.supports[i] & ~out.supports0[i])) for i in range(n))),
            "per_node": {ids[i]: {"noise_scale": float(ds.noise[i]), "scale": float(out.scale[i]), "residual_excess": rec._num(float(out.excess[i])),
                                  "driven_by": [sources_id for sources_id, s in
                                                ((s.id, s) for s in sources) if ids[i] in s.driven_nodes],
                                  "n_edges_d15": int(np.count_nonzero(out.supports0[i])),
                                  "n_edges": int(np.count_nonzero(out.supports[i]))} for i in range(n)},
            "driven_p_values": {ids[i]: [float(v) for v in out.p_driven[i]] for i in range(n)},
            "hidden_states": None if out.latent is None else {
                "shape": list(out.latent.s.shape),
                "note": "a fitted smooth state per source and run, a diagnostic only: not a trajectory of any node (a "
                        "hidden node acting through a non-invertible coupling term is identified only up to it)",
                "rms": [float(np.sqrt(np.mean(out.latent.s[:, c] ** 2))) for c in range(m)]},
            "observed_graph": "none: D20 reads no graph and writes none; inferred sources and edges exist only in "
                              "this result",
            "seconds": round(time.monotonic() - t0, 3),
        }
        return DiscoveryResult(
            engine_id=ENGINE_ID, configuration=config, candidates=[], recommended_id=None,
            ranking_rule="hidden sources in the order of parallel analysis (largest explained residual first); edges "
                         "ranked by their D15 score",
            backends=[BackendRun(backend="builtin-hidden-state+parallel-analysis", status="ok",
                                 n_candidates=len(sources))],
            warnings=warnings,
            split_summary={"kind": "none", "rows_used": int(series.t.size), "rows_dropped": series.n_dropped,
                           "note": "D20 fits every node on all rows; sources are evaluated by benchmarks against "
                                   "known hidden nodes (docs/NETWORK_DISCOVERY.md)"},
            details=details)

    def _warnings(self, series: NodeSeries, d: _DOpts, out: Outcome, recon: rec.Reconstruction, n_rows: int, p: int,
                  noise_ratio: float, sources: list[InferredHiddenSource], proxies: list[InferredEdge],
                  dropped: int) -> list[DiscoveryWarning]:
        w: list[DiscoveryWarning] = []
        if not sources:
            w.append(DiscoveryWarning(code="no-hidden-evidence", severity="info", message=(
                "the residuals of the observed fit show no signal shared across nodes beyond the run-permutation "
                f"null (alpha {d.alpha:g}) and min_effect {d.min_effect:g}: no evidence for hidden nodes in these "
                "data (absence of evidence: a hidden node that follows its neighbours closely can be missed)")))
        else:
            w.append(DiscoveryWarning(code="merged-sources", severity="info", message=(
                "hidden nodes with the same observed neighbours appear as one source: the number of sources is a "
                "lower bound on the number of hidden nodes")))
        local = [s for s in sources if s.kind == "local"]
        if local:
            w.append(DiscoveryWarning(code="local-source", message=(
                f"{len(local)} source(s) drive a single node ({', '.join(s.driven_nodes[0] for s in local)}): a "
                "hidden state of that node or a hidden neighbour of it alone; the data do not tell them apart")))
        if proxies:
            w.append(DiscoveryWarning(code="proxy-edges", message=(
                f"{len(proxies)} D15 edge(s) are dropped once the hidden sources are in the model: proxies for a "
                "hidden node, or true edges whose effect the fitted hidden state also explains (when a hidden "
                "node's state is close to its neighbours' states the data do not tell them apart): " + ", ".join(f"{e.source}->{e.target}" for e in proxies[:10]))))
        if dropped:
            w.append(DiscoveryWarning(code="weak-source", severity="info", message=(
                f"{dropped} source(s) passed the parallel analysis but drive no node significantly after Holm "
                "correction; they are not reported")))
        if n_rows < FEW_ROWS_PER_COLUMN * p:
            w.append(DiscoveryWarning(code="few-samples", message=(
                f"{n_rows} integration windows per node for {p} columns (fewer than {FEW_ROWS_PER_COLUMN} per "
                "column): the fits and tests are poorly determined; record more runs")))
        if noise_ratio > rec.HIGH_NOISE:
            w.append(DiscoveryWarning(code="high-noise", message=(
                f"estimated noise is {noise_ratio:.1%} of the signal's standard deviation (warning above "
                f"{rec.HIGH_NOISE:.0%}): weak hidden sources are lost in the noise")))
        med_cond = float(np.median(recon.cond))
        if med_cond > rec.COND_LIMIT:
            w.append(DiscoveryWarning(code="non-identifiable", message=(
                f"the candidate coupling columns are nearly collinear (median condition number {med_cond:.3g}, "
                f"warning above {rec.COND_LIMIT:g}): edges and proxies are poorly determined by these data")))
        share = out.unexplained_share[np.isfinite(out.unexplained_share)]
        if share.size and float(np.median(share)) > MISMATCH_SHARE:
            w.append(DiscoveryWarning(code="form-mismatch", message=(
                f"the sources leave a median {float(np.median(share)):.0%} of the driven nodes' excess residual "
                f"unexplained (warning above {MISMATCH_SHARE:.0%}): "
                "the coupling term may not describe how the hidden nodes act, their state may not be smooth at "
                "latent_degree, or there are more sources than max_hidden")))
        med_r2 = float(np.nanmedian(recon.r2)) if np.any(np.isfinite(recon.r2)) else float("nan")
        if np.isfinite(med_r2) and med_r2 < rec.POOR_FIT:
            w.append(DiscoveryWarning(code="poor-fit", severity="serious", message=(
                f"D15's couplings explain little of the derivatives (median R^2 {med_r2:.3g}, warning below "
                f"{rec.POOR_FIT}): the stated dynamics form or its parameters may be wrong, which D20 cannot "
                "separate from hidden nodes")))
        if out.pa.m == out.m_tested and out.pa.m > 0:
            w.append(DiscoveryWarning(code="max-hidden", message=(
                f"every tested source count up to max_hidden = {out.m_tested} was significant: there may be more")))
        w.append(DiscoveryWarning(code="inferred-not-observed", severity="info", message=(
            "the hidden sources and edges are inferred from the node time series under the stated assumptions "
            "(evidence status 'inferred'); they are not observed nodes or links and are kept apart from any graph")))
        return w


STATUS_REASON = ("gate not passed (D-30): one hidden node found in 4-5 of 5 seeds and no false source on controls; two "
                 "hidden nodes in 0-2 of 5 (merged into one source or driven nodes mixed)")

__all__ = [
    "ENGINE_ID",
    "LIMITATIONS",
    "OPTIONS",
    "HiddenNodeEngine",
    "StateModel",
    "build_designs",
    "explained",
    "holm",
    "infer",
    "null_orders",
    "parallel_analysis",
]
