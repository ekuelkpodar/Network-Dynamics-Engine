"""Laplacian renormalization group (LRG) of a network (WP-S7, decision D-27).

After Villegas, Gili, Caldarelli & Gabrielli, *Laplacian renormalization group for
heterogeneous networks*, Nature Physics 19, 445 (2023), arXiv 2203.07230 (CC BY):

* combinatorial Laplacian ``L = D - A`` of the undirected, unweighted graph;
* network density matrix ``rho(tau) = exp(-tau L) / Tr exp(-tau L)``;
* entropy ``S(tau) = -Tr rho log rho`` (reported also divided by ``log N``, in [0, 1]);
* specific heat ``C(tau) = -dS/dlog tau = tau^2 Var_rho(lambda)`` (the paper's Methods
  Eq. 5, unnormalised). A stretch where ``C`` is constant, ``C = C1``, is the paper's
  Laplacian scale invariance; ``C1 = gamma + 1`` for a spectral density ``P(lambda) ~
  lambda^gamma``, which is ``d / 2`` for a ``d``-dimensional lattice;
* Kadanoff supernodes from ``rho'_ij = rho_ij / min(rho_ii, rho_jj)``: nodes ``i, j`` with
  ``rho'_ij >= 1`` may share a block, and a block becomes one node that keeps every link
  of its members (self-loops dropped).

The paper says there is "no unique way" to form the blocks. Here each node joins only its
single strongest partner (the largest ``rho'_ij >= 1``), and the blocks are the connected
components of those choices; connected components of all pairs with ``rho' >= 1`` chain
into giant blocks (D-27). The scale ``tau`` of a step is, by default, the smallest value on
a grid that at least halves the number of nodes (``rule="halve"``); the paper's choice,
the first peak of ``C`` (``rule="peak"``), is an option.

The spectrum is exact (dense ``eigh``): O(N^3) time and N^2 memory, so graphs above
:data:`MAX_NODES` nodes are refused. Everything is deterministic: ``rho'`` is rounded to
:data:`TIE_DECIMALS` decimals before the strongest partner is chosen, and ties go to the
lowest node index.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
from numpy.typing import NDArray

from unde.substrates.static import StaticGraph

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: graphs above this many nodes are refused (dense eigendecomposition)
MAX_NODES = 5000
#: the flow stops below this many nodes
MIN_FLOW_NODES = 32
#: points of the tau grid of the specific-heat curve
N_TAUS = 200
#: points of the tau grid searched for a coarse-graining step
N_STEP_TAUS = 80
#: decimals to which rho' is rounded before the strongest partner is chosen
TIE_DECIMALS = 9
#: a plateau: C within this relative band of its median ...
PLATEAU_BAND = 0.10
#: ... over at least this many decades of tau (reported as a scale-invariant range)
PLATEAU_DECADES = 1.0
#: ... with a median of at least this (C near zero at both ends is not a plateau)
PLATEAU_MIN_C = 0.1
#: a block holding more than this share of the nodes raises ``giant-supernode``
GIANT_SHARE = 0.25
RULES = ("halve", "peak")


# ------------------------------------------------------------------ graph helpers


def undirected_simple(g: StaticGraph) -> sp.csr_array:
    """Symmetric 0/1 adjacency without self-loops (direction and weights dropped)."""
    m = sp.csr_array(g.to_scipy()).astype(np.float64)
    a = ((m + m.T) > 0).astype(np.float64)
    a.setdiag(0)
    a.eliminate_zeros()
    return sp.csr_array(a)


def largest_component(a: sp.csr_array) -> tuple[sp.csr_array, IntArray, int]:
    """(adjacency of the largest connected component, its node ids, number of components).

    Ties between equally large components go to the one holding the lowest node id.
    """
    n_comp, lab = csgraph.connected_components(a, directed=False)
    if n_comp == 1:
        return a, np.arange(a.shape[0], dtype=np.int64), 1
    sizes = np.bincount(lab)
    big = int(np.flatnonzero(sizes == sizes.max())[0])
    keep = np.flatnonzero(lab == big).astype(np.int64)
    return sp.csr_array(a[keep][:, keep]), keep, int(n_comp)


def laplacian_spectrum(a: sp.csr_array) -> tuple[FloatArray, FloatArray]:
    """Eigenvalues (ascending, clipped at 0) and eigenvectors of ``L = D - A``."""
    n = a.shape[0]
    if n > MAX_NODES:
        raise ValueError(f"the Laplacian renormalization group is limited to {MAX_NODES} nodes ({n} given): it needs "
                         "the full eigendecomposition, O(N^3) time and N^2 memory")
    dense = a.toarray()
    lap = np.diag(dense.sum(axis=1)) - dense
    lam, vec = np.linalg.eigh(lap)
    return np.clip(lam, 0.0, None), vec


def degree_stats(a: sp.csr_array) -> dict[str, float | None]:
    """Mean degree, degree CV, max degree / mean, average local clustering, degree assortativity."""
    k = np.asarray(a.sum(axis=1)).ravel()
    n = k.size
    mean = float(k.mean()) if n else 0.0
    out: dict[str, float | None] = {
        "mean_degree": mean,
        "degree_cv": float(k.std() / mean) if mean > 0 else None,
        "max_degree_ratio": float(k.max() / mean) if mean > 0 else None,
    }
    tri = np.asarray((a @ a).multiply(a).sum(axis=1)).ravel() / 2.0
    pairs = k * (k - 1) / 2.0
    local = np.divide(tri, pairs, out=np.zeros_like(tri), where=pairs > 0)
    out["average_clustering"] = float(local.mean()) if n else None
    coo = sp.triu(a, k=1).tocoo()
    if coo.nnz > 1:
        x = np.concatenate([k[coo.row], k[coo.col]])
        y = np.concatenate([k[coo.col], k[coo.row]])
        sx, sy = x.std(), y.std()
        out["degree_assortativity"] = float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy)) if sx > 0 and sy > 0 \
            else None
    else:
        out["degree_assortativity"] = None
    return out


# ------------------------------------------------------------------ entropy and specific heat


def tau_grid(lam: FloatArray, n: int = N_TAUS) -> FloatArray:
    """Log-spaced taus from ``0.1 / lambda_max`` to ``10 / lambda_2`` (lambda_2: smallest nonzero eigenvalue)."""
    nz = lam[lam > 1e-9 * max(1.0, float(lam[-1]))]
    if nz.size == 0:
        raise ValueError("the graph has no links: the Laplacian is zero")
    return np.logspace(math.log10(0.1 / float(nz[-1])), math.log10(10.0 / float(nz[0])), n)


@dataclass
class HeatCurve:
    taus: FloatArray
    entropy: FloatArray  # -Tr rho log rho
    entropy_norm: FloatArray  # divided by log N, in [0, 1]
    specific_heat: FloatArray  # -dS/dlog tau = tau^2 Var_rho(lambda)
    peaks: list[float]
    plateau: dict[str, Any] | None  # longest stretch within the band; None if shorter than one grid step

    def as_dict(self) -> dict[str, Any]:
        return {"taus": self.taus.tolist(), "entropy": self.entropy.tolist(),
                "entropy_norm": self.entropy_norm.tolist(), "specific_heat": self.specific_heat.tolist(),
                "peaks": self.peaks, "plateau": self.plateau}


def heat_curve(lam: FloatArray, taus: FloatArray | None = None) -> HeatCurve:
    """Entropy and specific heat of ``rho(tau)`` from the Laplacian eigenvalues ``lam``."""
    lam = np.asarray(lam, dtype=np.float64)
    n = lam.size
    if n < 2:
        raise ValueError("the entropy curve needs at least 2 nodes")
    t = tau_grid(lam) if taus is None else np.asarray(taus, dtype=np.float64)
    shifted = lam - lam.min()
    logw = -np.outer(t, shifted)  # (n_tau, N), max 0 per row
    logz = np.log(np.exp(logw).sum(axis=1))
    mu = np.exp(logw - logz[:, None])
    entropy = -(mu * (logw - logz[:, None])).sum(axis=1)
    m1 = mu @ lam
    m2 = mu @ (lam * lam)
    c = t * t * np.clip(m2 - m1 * m1, 0.0, None)
    peaks = [float(t[i]) for i in range(1, t.size - 1)
             if c[i] > c[i - 1] and c[i] >= c[i + 1] and c[i] > 0.05 * c.max()]
    return HeatCurve(taus=t, entropy=entropy, entropy_norm=entropy / math.log(n), specific_heat=c, peaks=peaks,
                     plateau=find_plateau(t, c))


def find_plateau(taus: FloatArray, c: FloatArray, *, band: float = PLATEAU_BAND,
                 min_c: float = PLATEAU_MIN_C) -> dict[str, Any] | None:
    """The longest stretch (in decades of tau) where every C is within ``band`` of the stretch's median.

    Returns ``{"tau_from", "tau_to", "decades", "c1", "gamma", "scale_invariant"}`` or None.
    ``gamma = C1 - 1`` is the implied exponent of ``P(lambda) ~ lambda^gamma``; the stretch counts as a
    scale-invariant range when it covers at least :data:`PLATEAU_DECADES` decades.
    """
    lt = np.log10(taus)
    best: tuple[float, int, int, float] | None = None
    for i in range(c.size):
        for j in range(i + 1, c.size):
            seg = c[i:j + 1]
            med = float(np.median(seg))
            if med < min_c or seg.max() > (1 + band) * med or seg.min() < (1 - band) * med:
                if seg.max() > 3 * max(med, min_c) * (1 + band):
                    break  # the stretch cannot recover from a value this far above
                continue
            dec = float(lt[j] - lt[i])
            if best is None or dec > best[0] + 1e-12:
                best = (dec, i, j, med)
    if best is None:
        return None
    dec, i, j, med = best
    return {"tau_from": float(taus[i]), "tau_to": float(taus[j]), "decades": dec, "c1": med, "gamma": med - 1.0,
            "scale_invariant": dec >= PLATEAU_DECADES}


# ------------------------------------------------------------------ Kadanoff coarse-graining


def blocks_at(lam: FloatArray, vec: FloatArray, tau: float) -> tuple[int, IntArray]:
    """Best-partner Kadanoff blocks at ``tau``: (number of blocks, block label of each node)."""
    n = lam.size
    k = (vec * np.exp(-tau * (lam - lam.min()))) @ vec.T  # proportional to rho(tau)
    d = np.diag(k).copy()
    rp = k / np.minimum.outer(d, d)
    rp = np.round(rp, TIE_DECIMALS)
    np.fill_diagonal(rp, -np.inf)
    partner = np.argmax(rp, axis=1)  # first maximum: the lowest index among ties
    ok = rp[np.arange(n), partner] >= 1.0
    src = np.flatnonzero(ok)
    m = sp.coo_array((np.ones(src.size), (src, partner[ok])), shape=(n, n)).tocsr()
    n_blocks, lab = csgraph.connected_components(m, directed=False)
    return int(n_blocks), lab.astype(np.int64)


def contract(a: sp.csr_array, labels: IntArray, n_blocks: int) -> sp.csr_array:
    """The block graph: one node per block, a link wherever members were linked, no self-loops."""
    coo = sp.triu(a, k=1).tocoo()
    g = StaticGraph.from_edges(n_blocks, labels[coo.row], labels[coo.col])
    return undirected_simple(g)


@dataclass
class Step:
    tau: float
    rule: str
    n_blocks: int
    labels: IntArray
    largest_block: int
    reached_target: bool


def coarse_grain(lam: FloatArray, vec: FloatArray, curve: HeatCurve, *, rule: str = "halve",
                 reduction: float = 2.0, cancelled: Callable[[], bool] | None = None) -> Step | None:
    """Choose the scale of one Kadanoff step and form its blocks; None if no tau merges any nodes."""
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}; use one of {list(RULES)}")
    if not reduction > 1.0:
        raise ValueError("reduction must be greater than 1")
    n = lam.size
    if rule == "peak":
        tau = curve.peaks[0] if curve.peaks else float(curve.taus[int(np.argmax(curve.specific_heat))])
        nb, lab = blocks_at(lam, vec, tau)
        if nb >= n:
            return None
        return Step(tau=tau, rule=rule, n_blocks=nb, labels=lab, largest_block=int(np.bincount(lab).max()),
                    reached_target=True)
    target = n / reduction
    grid = tau_grid(lam, N_STEP_TAUS)
    fewest: Step | None = None
    for tau in grid:
        if cancelled is not None and cancelled():
            raise InterruptedError("cancelled")
        nb, lab = blocks_at(lam, vec, float(tau))
        if nb <= target:
            return Step(tau=float(tau), rule=rule, n_blocks=nb, labels=lab,
                        largest_block=int(np.bincount(lab).max()), reached_target=True)
        if nb < n and (fewest is None or nb < fewest.n_blocks):
            fewest = Step(tau=float(tau), rule=rule, n_blocks=nb, labels=lab,
                          largest_block=int(np.bincount(lab).max()), reached_target=False)
    return fewest


# ------------------------------------------------------------------ the flow


@dataclass
class Scale:
    step: int
    n_nodes: int
    n_edges: int
    stats: dict[str, float | None]
    curve: HeatCurve
    adjacency: sp.csr_array
    coarse: Step | None = None  # the step that produced the next scale
    fingerprint: Any = None
    patterns: dict[str, float] = field(default_factory=dict)

    def as_dict(self, *, curve: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {"step": self.step, "n_nodes": self.n_nodes, "n_edges": self.n_edges, **self.stats}
        if curve:
            out["curve"] = self.curve.as_dict()
        out["plateau"] = self.curve.plateau
        out["peaks"] = self.curve.peaks
        if self.coarse is not None:
            sizes = np.bincount(self.coarse.labels)
            out["next"] = {"tau": self.coarse.tau, "rule": self.coarse.rule, "n_blocks": self.coarse.n_blocks,
                           "largest_block": self.coarse.largest_block, "mean_block": float(sizes.mean()),
                           "reached_target": self.coarse.reached_target}
        out["patterns"] = self.patterns
        return out


@dataclass
class Flow:
    scales: list[Scale]
    n_components: int
    kept_nodes: IntArray  # node ids of the largest component in the input graph
    stopped: str  # why the flow ended
    warnings: list[tuple[str, str]]  # (code, message)


def flow(g: StaticGraph, *, steps: int = 4, rule: str = "halve", reduction: float = 2.0,
         min_nodes: int = MIN_FLOW_NODES, fingerprint: Callable[[StaticGraph, int], Any] | None = None,
         progress: Callable[[float, str], None] | None = None,
         cancelled: Callable[[], bool] | None = None) -> Flow:
    """Run ``steps`` Kadanoff steps from the largest connected component of ``g``.

    ``fingerprint(graph, step)``, if given, is called on every scale and its result stored.
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")
    a0 = undirected_simple(g)
    if a0.nnz == 0:
        raise ValueError("the graph has no links")
    a, kept, n_comp = largest_component(a0)
    if a.shape[0] < 3:
        raise ValueError(f"the largest connected component has {a.shape[0]} nodes; at least 3 are needed")
    if a.shape[0] > MAX_NODES:
        laplacian_spectrum(a)  # raises the size refusal
    warns: list[tuple[str, str]] = []
    scales: list[Scale] = []
    stopped = f"reached {steps} steps"
    for s in range(steps + 1):
        if cancelled is not None and cancelled():
            raise InterruptedError("cancelled")
        if progress is not None:
            progress(s / (steps + 1), f"scale {s}: spectrum of {a.shape[0]} nodes")
        lam, vec = laplacian_spectrum(a)
        curve = heat_curve(lam)
        sc = Scale(step=s, n_nodes=int(a.shape[0]), n_edges=int(a.nnz // 2), stats=degree_stats(a), curve=curve,
                   adjacency=a)
        if fingerprint is not None and sc.n_nodes >= 3 and sc.n_edges > 0:
            sc.fingerprint = fingerprint(StaticGraph.from_scipy(a, directed=False, weighted=False), s)
        scales.append(sc)
        if s == steps:
            break
        if a.shape[0] < min_nodes:
            stopped = f"fewer than {min_nodes} nodes"
            break
        st = coarse_grain(lam, vec, curve, rule=rule, reduction=reduction, cancelled=cancelled)
        if st is None:
            stopped = "no tau merges any nodes"
            warns.append(("no-reduction", f"scale {s}: no scale on the grid merges any nodes; the flow stops"))
            break
        if rule == "peak" and st.n_blocks == 1:
            warns.append(("peak-rule-collapse", f"scale {s}: at the first peak of C (tau = {st.tau:.4g}) every node "
                                                "falls into one block"))
        if not st.reached_target:
            warns.append(("no-reduction", f"scale {s}: no scale on the grid reduces the nodes by {reduction:g}; the "
                                          f"strongest reduction ({sc.n_nodes} to {st.n_blocks}) is used"))
        if st.largest_block > GIANT_SHARE * sc.n_nodes:
            warns.append(("giant-supernode", f"scale {s}: one block holds {st.largest_block} of {sc.n_nodes} nodes"))
        sc.coarse = st
        if st.n_blocks < 2:
            stopped = "one node left"
            break
        a = contract(a, st.labels, st.n_blocks)
    return Flow(scales=scales, n_components=n_comp, kept_nodes=kept, stopped=stopped, warnings=warns)


# ------------------------------------------------------------------ invariance


#: degree invariance: |log(<k>_s / <k>_0)| at most this at every later scale (D-27) ...
MEAN_DEGREE_TOL = 0.2
#: ... and the Wasserstein-1 distance between the distributions of k / <k> at most this
SHAPE_TOL = 0.30
#: scales compared with scale 0 (1 to 3)
COMPARED_STEPS = 3


def degree_shape_distance(a0: sp.csr_array, a1: sp.csr_array) -> float:
    """Wasserstein-1 (earth-mover) distance between the distributions of k / <k> of two graphs.

    (A Kolmogorov-Smirnov distance is not used: dividing integer degrees by two slightly
    different means puts the two distributions on disjoint points.)
    """
    from scipy.stats import wasserstein_distance

    x = np.asarray(a0.sum(axis=1)).ravel()
    y = np.asarray(a1.sum(axis=1)).ravel()
    return float(wasserstein_distance(x / x.mean(), y / y.mean()))


def invariance(fl: Flow) -> dict[str, Any]:
    """The invariance verdict of a flow (see D-27 for the rule and its thresholds)."""
    s0 = fl.scales[0]
    later = fl.scales[1:1 + COMPARED_STEPS]
    k0 = s0.stats["mean_degree"] or 0.0
    rows: list[dict[str, Any]] = []
    for sc in later:
        k = sc.stats["mean_degree"] or 0.0
        rows.append({"step": sc.step, "log_mean_degree_ratio": math.log(k / k0) if k > 0 and k0 > 0 else None,
                     "degree_shape_w1": degree_shape_distance(s0.adjacency, sc.adjacency)})
    reasons: list[str] = []
    if not rows:
        degree_ok: bool | None = None
        reasons.append("no coarse-grained scale to compare with")
    else:
        bad_k = [r for r in rows if r["log_mean_degree_ratio"] is None or abs(r["log_mean_degree_ratio"]) > MEAN_DEGREE_TOL]
        bad_s = [r for r in rows if r["degree_shape_w1"] > SHAPE_TOL]
        degree_ok = not bad_k and not bad_s
        if bad_k:
            r = max(bad_k, key=lambda r: abs(r["log_mean_degree_ratio"] or math.inf))
            reasons.append(f"the mean degree drifts: {k0:.3g} at scale 0, "
                           f"{fl.scales[r['step']].stats['mean_degree']:.3g} at scale {r['step']} "
                           f"(|log ratio| > {MEAN_DEGREE_TOL})")
        if bad_s:
            r = max(bad_s, key=lambda r: r["degree_shape_w1"])
            reasons.append(f"the shape of the degree distribution changes: W1 distance of k/<k> "
                           f"{r['degree_shape_w1']:.3f} at scale {r['step']} (> {SHAPE_TOL})")
        if degree_ok:
            reasons.append(f"mean degree and the shape of k/<k> are kept over {len(rows)} coarse-grained scale(s)")
    pl = s0.curve.plateau
    spectral_ok = bool(pl and pl["scale_invariant"])
    if spectral_ok and pl is not None:
        reasons.append(f"the specific heat is flat (C1 = {pl['c1']:.3g}) over {pl['decades']:.2f} decades of tau")
    else:
        reasons.append("the specific heat has no flat stretch of one decade or more"
                       + (f" (longest {pl['decades']:.2f} decades at C1 = {pl['c1']:.3g})" if pl else ""))
    if degree_ok and spectral_ok:
        label = "invariant under LRG"
    elif degree_ok is False and not spectral_ok:
        label = "not invariant"
    else:
        label = "mixed"
    return {"label": label, "degree_invariant": degree_ok, "spectral_invariant": spectral_ok, "comparisons": rows,
            "reasons": reasons,
            "rule": (f"invariant when, for scales 1-{COMPARED_STEPS}, |log(<k>_s/<k>_0)| <= {MEAN_DEGREE_TOL} and the "
                     f"W1 distance of k/<k> to scale 0 is <= {SHAPE_TOL}, and C is within {PLATEAU_BAND:.0%} of its "
                     f"median over >= {PLATEAU_DECADES:g} decade of tau at scale 0; not invariant when neither holds; "
                     "mixed otherwise")}
