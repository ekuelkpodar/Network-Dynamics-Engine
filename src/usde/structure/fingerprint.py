"""The structure fingerprint of a graph: tested patterns, a pattern vector and a distance.

``compute_fingerprint`` returns a :class:`~usde.schemas.StructureFingerprint`. Every random
step (Louvain's vertex order, the rewired nulls, the shortest-path sources, the tail
bootstrap) takes the one ``seed``; the method of each part and its assumptions are recorded
in the result. Weighted graphs are fingerprinted on their unweighted topology. For directed
graphs the triad profile, the in- and out-degree tails and the assortativity are directed;
everything spectral, the k-core, the rich club, the paths, the clustering and the
communities use the undirected view.
"""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

from unde.substrates import StaticGraph

from ..discovery.base import RunContext
from ..schemas import DiscoveryWarning, StructureFingerprint
from . import motifs, netlsd
from ._graph import seeded_igraph, to_igraph, undirected_view
from .tails import degree_tail

FloatArray = NDArray[np.float64]

#: dense eigen-solvers below this many nodes, sparse above
DENSE_MAX_N = 1500
#: heat-trace times used in the pattern vector (indices into the 250-point grid nearest these)
PATTERN_TIMES = (0.01, 0.1, 1.0, 10.0, 100.0)

ASSUMPTIONS = [
    "the graph is simple: self-loops and repeated edges were removed on import",
    "weights, if any, are ignored: patterns describe the topology",
    "directed graphs: spectral quantities, k-core, rich club, paths, clustering and communities use "
    "the undirected view (an arc in either direction is an edge)",
    "the null model for Z-scores and the rich club is degree-preserving rewiring of the graph",
]


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _adjacency_spectrum(a: sp.csr_array) -> tuple[float, float]:
    """The two largest eigenvalues of a symmetric 0/1 adjacency matrix."""
    n = a.shape[0]
    if n <= DENSE_MAX_N:
        vals = np.linalg.eigvalsh(a.toarray())
        return float(vals[-1]), float(vals[-2])
    vals = spla.eigsh(a, k=2, which="LA", v0=np.ones(n) / math.sqrt(n), return_eigenvectors=False, tol=1e-12)
    vals = np.sort(vals)
    return float(vals[-1]), float(vals[-2])


#: LOBPCG for the algebraic connectivity above the dense limit: block size, tolerance, iterations and
#: the largest accepted residual |L v - lambda v| relative to the largest degree
LOBPCG_BLOCK, LOBPCG_TOL, LOBPCG_MAXITER, LOBPCG_RESIDUAL = 4, 1e-10, 2000, 1e-6


def _algebraic_connectivity(a: sp.csr_array, n_components: int) -> tuple[float | None, str]:
    """Second-smallest eigenvalue of the combinatorial Laplacian (0 for a disconnected graph), and how.

    Above the dense limit: LOBPCG for the smallest eigenvalues orthogonal to the constant vector
    (the Laplacian's null space of a connected graph), Jacobi preconditioner, a start block drawn
    from a fixed generator. Shift-invert ARPACK was dropped: its sparse LU fills in on hub-dominated
    graphs (794 s on a 1e5-edge Barabasi-Albert graph against 3 s here). The residual is checked.
    """
    if n_components > 1:
        return 0.0, "0 (disconnected)"
    n = a.shape[0]
    deg = np.asarray(a.sum(axis=1)).ravel()
    lap = sp.csr_array(sp.diags_array(deg) - a)
    if n <= DENSE_MAX_N:
        return float(np.linalg.eigvalsh(lap.toarray())[1]), "dense"
    x0 = np.random.default_rng(0).standard_normal((n, LOBPCG_BLOCK))
    ones = np.ones((n, 1)) / math.sqrt(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # non-convergence is judged by the residual below
        vals, vecs = spla.lobpcg(lap, x0, M=sp.diags_array(1.0 / np.maximum(deg, 1.0)), Y=ones, largest=False, tol=LOBPCG_TOL,
                                 maxiter=LOBPCG_MAXITER)
    i = int(np.argmin(vals))
    v = vecs[:, i] / np.linalg.norm(vecs[:, i])
    resid = float(np.linalg.norm(lap @ v - vals[i] * v))
    if resid > LOBPCG_RESIDUAL * float(deg.max()):
        return None, f"LOBPCG did not converge (residual {resid:.3g})"
    return float(vals[i]), f"LOBPCG (residual {resid:.2g})"


def _paths(und: Any, n_sources: int, seed: int) -> tuple[float | None, float | None, bool, int, int]:
    """Mean shortest path and largest distance found, on the largest component, from BFS sources."""
    comp = und.connected_components()
    giant = comp.giant()
    n = giant.vcount()
    if n < 2:
        return None, None, True, 0, n
    if n <= n_sources:
        sources = list(range(n))
        exact = True
    else:
        rng = np.random.default_rng(seed)
        sources = sorted(int(s) for s in rng.choice(n, size=n_sources, replace=False))
        exact = False
    total, count, longest = 0.0, 0, 0.0
    for start in range(0, len(sources), 100):
        block = np.asarray(giant.distances(source=sources[start:start + 100]), dtype=np.float64)
        finite = block[np.isfinite(block) & (block > 0)]
        total += float(finite.sum())
        count += finite.size
        longest = max(longest, float(finite.max()) if finite.size else 0.0)
    return (total / count if count else None), longest, exact, len(sources), n


def compute_fingerprint(g: StaticGraph, *, seed: int = 0, n_null: int = 20, swaps_per_edge: float = 10.0,
                        n_boot: int = 100, netlsd_k: int = netlsd.DEFAULT_K,
                        exact_eig_max_n: int = netlsd.EXACT_MAX_N, n_sources: int = 500,
                        graphlet_budget: float = 2e7, backend: str = "builtin",
                        ctx: RunContext | None = None) -> StructureFingerprint:
    """Compute the structure fingerprint of ``g``. See the module docstring and USDE decision D-21."""
    if backend not in ("builtin", "netlsd"):
        raise ValueError(f"unknown heat-trace backend {backend!r}; use 'builtin' or 'netlsd'")
    if g.n_nodes < 3:
        raise ValueError(f"a structure fingerprint needs at least 3 nodes (the graph has {g.n_nodes})")
    if g.n_edges == 0:
        raise ValueError("a structure fingerprint needs at least one edge")
    if n_null < 0 or n_boot < 0 or n_sources < 1 or netlsd_k < 1 or swaps_per_edge <= 0:
        raise ValueError("n_null and n_boot must be >= 0, n_sources and netlsd_k >= 1, swaps_per_edge > 0")
    ctx = ctx or RunContext()
    settings = {"n_null": n_null, "swaps_per_edge": swaps_per_edge, "n_boot": n_boot, "netlsd_k": netlsd_k,
                "exact_eig_max_n": exact_eig_max_n, "n_sources": n_sources, "graphlet_budget": graphlet_budget,
                "backend": backend}
    seconds: dict[str, float] = {}
    warns: list[DiscoveryWarning] = []
    cannot: list[str] = []
    not_run: list[str] = []
    method: dict[str, str] = {}

    t0 = time.perf_counter()
    ctx.check()
    ctx.report(0.0, "preparing the graph")
    graph = to_igraph(g, weights=False)
    und = undirected_view(graph, weighted=False)
    a = netlsd.undirected_adjacency(g)
    n, m = graph.vcount(), graph.ecount()
    if g.weights is not None:
        warns.append(DiscoveryWarning(code="weights-ignored", severity="info",
                                      message="the graph is weighted; the fingerprint describes its topology only."))
    fp = StructureFingerprint(graph_hash=g.fingerprint(), n_nodes=n, n_edges=m, directed=g.directed,
                              weighted=g.weights is not None, seed=seed, settings=settings,
                              assumptions=list(ASSUMPTIONS))

    # ---- degrees and tails
    ctx.check()
    ctx.report(0.02, "degree distribution and tail tests")
    t = time.perf_counter()
    fp.degree = degree_tail(und.degree(), which="total", n_boot=n_boot, seed=seed)
    if g.directed:
        fp.in_degree = degree_tail(graph.degree(mode="in"), which="in", n_boot=n_boot, seed=seed)
        fp.out_degree = degree_tail(graph.degree(mode="out"), which="out", n_boot=n_boot, seed=seed)
    method["degree"] = ("discrete power-law MLE with xmin by minimum KS distance and a semi-parametric bootstrap "
                        f"goodness-of-fit test ({n_boot} resamples; unde.extremes.tails, Clauset et al. 2009); "
                        "Vuong tests against lognormal and exponential; nested LR test against the truncated "
                        "power law")
    seconds["degree"] = time.perf_counter() - t

    # ---- spectral
    ctx.check()
    ctx.report(0.1, "spectrum")
    t = time.perf_counter()
    n_comp, labels = csgraph.connected_components(a, directed=False)
    fp.n_components = int(n_comp)
    fp.largest_component = int(np.bincount(labels).max())
    l1, l2 = _adjacency_spectrum(a)
    fp.spectral_radius, fp.spectral_gap = l1, l1 - l2
    fp.algebraic_connectivity, how = _algebraic_connectivity(a, int(n_comp))
    if fp.algebraic_connectivity is None:
        cannot.append(f"algebraic connectivity: {how}")
    method["spectral"] = ("adjacency eigenvalues of the undirected view (dense below "
                          f"{DENSE_MAX_N} nodes, else ARPACK with a fixed start vector); spectral gap = lambda_1 - "
                          "lambda_2; algebraic connectivity = second-smallest eigenvalue of L = D - A (LOBPCG orthogonal "
                          f"to the constant vector above the dense limit), 0 when the graph is disconnected: {how}")
    if n_comp > 1:
        warns.append(DiscoveryWarning(code="disconnected", severity="info",
                                      message=f"{n_comp} components; algebraic connectivity is 0 and paths use the "
                                              f"largest component ({fp.largest_component} nodes)."))
    seconds["spectral"] = time.perf_counter() - t

    # ---- heat trace
    ctx.check()
    ctx.report(0.2, "heat-trace signature")
    t = time.perf_counter()
    fp.heat_trace = netlsd.heat_trace(g, k=netlsd_k, exact_max_n=exact_eig_max_n, backend=backend)
    method["heat_trace"] = ("NetLSD heat trace of the normalized Laplacian at 250 log-spaced times in [1e-2, 1e2] "
                            f"(Tsitsulin et al. 2018); {fp.heat_trace.method}")
    seconds["heat_trace"] = time.perf_counter() - t

    # ---- local structure
    ctx.check()
    ctx.report(0.35, "clustering, k-core and assortativity")
    t = time.perf_counter()
    deg = np.asarray(und.degree(), dtype=np.int64)
    local = np.asarray(und.transitivity_local_undirected(mode="zero"), dtype=np.float64)
    spectrum_c: dict[str, float | None] = {}
    for k in np.unique(deg[deg >= 2]):
        spectrum_c[str(int(k))] = float(local[deg == k].mean())
    fp.clustering_spectrum = spectrum_c
    fp.average_clustering = _num(und.transitivity_avglocal_undirected(mode="zero"))
    fp.transitivity = _num(und.transitivity_undirected())
    fp.degree_assortativity = _num(graph.assortativity_degree(directed=g.directed))
    if fp.degree_assortativity is None:
        warns.append(DiscoveryWarning(code="constant-degree", severity="info",
                                      message="degree assortativity is undefined: every node has the same degree."))
    core = np.asarray(und.coreness(), dtype=np.int64)
    vals, counts = np.unique(core, return_counts=True)
    fp.kcore_histogram = {str(int(v)): int(c) for v, c in zip(vals, counts, strict=True)}
    fp.max_core = int(core.max())
    method["local"] = ("local clustering with nodes of degree < 2 counted as 0; C(k) = mean local clustering of "
                       "the nodes of degree k; transitivity = 3 x triangles / connected triples; Newman's degree "
                       "assortativity (directed: out-degree of the source against in-degree of the target); "
                       "coreness by igraph")
    seconds["local"] = time.perf_counter() - t

    # ---- paths
    ctx.check()
    ctx.report(0.45, "shortest paths")
    t = time.perf_counter()
    mean_sp, longest, exact, n_src, _ = _paths(und, n_sources, seed)
    fp.mean_shortest_path, fp.diameter_lower_bound = mean_sp, longest
    fp.paths_exact, fp.path_sources = exact, n_src
    method["paths"] = ("breadth-first search on the largest component from " +
                       ("every node (exact)" if exact else f"{n_src} sources drawn without replacement with "
                        f"numpy default_rng({seed}); the mean is over sampled pairs and the diameter is a lower "
                        "bound"))
    seconds["paths"] = time.perf_counter() - t

    # ---- communities
    ctx.check()
    ctx.report(0.5, "communities")
    t = time.perf_counter()
    with seeded_igraph(seed):
        comm = und.community_multilevel()
    fp.modularity, fp.n_communities = _num(comm.modularity), len(comm)
    method["communities"] = (f"Louvain (igraph community_multilevel on the undirected view, vertex order from "
                             f"random.Random({seed}))")
    seconds["communities"] = time.perf_counter() - t

    # ---- nulls: significance profiles and rich club
    ctx.check()
    ctx.report(0.55, "null models")
    t = time.perf_counter()
    with_g4 = False
    if not g.directed:
        work = motifs.graphlet4_work(und)
        with_g4 = work <= graphlet_budget
        if not with_g4:
            not_run.append(f"4-node graphlets: estimated work {work:.3g} subgraphs exceeds the budget "
                           f"{graphlet_budget:.3g} (option graphlet_budget); they are not sampled instead")
    else:
        not_run.append("directed 4-node motifs: not computed (only the 13 connected triads)")

    def check(i: int) -> None:
        ctx.check()
        ctx.report(0.55 + 0.4 * i / max(1, n_null), f"null sample {i + 1} of {n_null}")

    if n_null >= 2:
        fp.significance, fp.rich_club = motifs.null_ensemble(graph, und, n_null=n_null,
                                                             swaps_per_edge=swaps_per_edge, seed=seed,
                                                             with_graphlets4=with_g4, check=check)
    else:
        cannot.append("Z-scores and the rich-club null need n_null >= 2")
    method["nulls"] = (f"{n_null} degree-preserving rewirings ({swaps_per_edge:g} x m swaps, simple graphs; directed: "
                       "in- and out-degrees kept), seeds spawned from numpy SeedSequence(seed); induced subgraph "
                       "counts; significance profile = Z / |Z| (Milo et al. 2004); rich club rho(k) = phi(k) / "
                       "mean null phi(k) at degree percentiles (Colizza et al. 2006)")
    seconds["nulls"] = time.perf_counter() - t

    seconds["total"] = time.perf_counter() - t0
    fp.seconds = {k: round(v, 4) for k, v in seconds.items()}
    fp.warnings, fp.cannot_assess, fp.not_run, fp.method = warns, cannot, not_run, method
    for tail in (fp.degree, fp.in_degree, fp.out_degree):
        if tail is not None:
            fp.cannot_assess += [f"{tail.degree} degree: {c}" for c in tail.cannot_assess]
    ctx.report(1.0, "done")
    return fp


# ------------------------------------------------------------------ patterns and distance


def _nearest(times: Sequence[float], t: float) -> int:
    return int(np.argmin(np.abs(np.log(np.asarray(times)) - math.log(t))))


def pattern_vector(fp: StructureFingerprint) -> dict[str, float]:
    """Named scalar patterns of a fingerprint (only those that are defined)."""
    out: dict[str, float | None] = {}
    d = fp.degree
    mean_k = d.mean if d is not None else None
    out["mean_degree"] = mean_k
    out["degree_cv"] = d.cv if d is not None else None
    out["max_degree_share"] = (d.max / fp.n_nodes) if d is not None and d.max is not None else None
    out["average_clustering"] = fp.average_clustering
    out["transitivity"] = fp.transitivity
    out["degree_assortativity"] = fp.degree_assortativity
    out["spectral_radius_per_mean_degree"] = (fp.spectral_radius / mean_k
                                              if fp.spectral_radius is not None and mean_k else None)
    out["algebraic_connectivity"] = fp.algebraic_connectivity
    out["spectral_gap"] = fp.spectral_gap
    out["mean_shortest_path"] = fp.mean_shortest_path
    out["diameter"] = fp.diameter_lower_bound
    out["max_core_per_mean_degree"] = fp.max_core / mean_k if mean_k else None
    out["modularity"] = fp.modularity
    out["n_communities"] = float(fp.n_communities) if fp.n_communities else None
    rc = fp.rich_club.get("p90")
    out["rich_club_rho_p90"] = rc.get("rho") if rc else None
    for prof in fp.significance:
        for cls, v in zip(prof.classes, prof.sp, strict=True):
            out[f"sp:{prof.kind}:{cls}"] = v
    if fp.heat_trace is not None:
        for t in PATTERN_TIMES:
            i = _nearest(fp.heat_trace.times, t)
            out[f"heat_trace_norm_empty@t={t:g}"] = fp.heat_trace.normalised_empty[i]
    return {k: float(v) for k, v in out.items() if v is not None and math.isfinite(float(v))}


#: relative floor of a pattern's spread, so a pattern constant over the ensemble (the mean degree of
#: fixed-size generators, a core number) does not turn a small difference into an unbounded distance
SPREAD_FLOOR = 0.01


def ensemble_spread(fps: Sequence[StructureFingerprint], *, floor: float = SPREAD_FLOOR) -> dict[str, float]:
    """Per-pattern standard deviation (ddof 1) over an ensemble, floored at ``floor x max(1, |mean|)``."""
    if not floor > 0:
        raise ValueError("the spread floor must be positive")
    if len(fps) < 2:
        raise ValueError("the spread of an ensemble needs at least two fingerprints")
    vecs = [pattern_vector(f) for f in fps]
    keys = set.intersection(*(set(v) for v in vecs))
    out: dict[str, float] = {}
    for k in sorted(keys):
        x = np.array([v[k] for v in vecs])
        out[k] = max(float(x.std(ddof=1)), floor * max(1.0, abs(float(x.mean()))))
    return out


def fingerprint_distance(a: StructureFingerprint | Mapping[str, float], b: StructureFingerprint | Mapping[str, float],
                         spread: Mapping[str, float], weights: Mapping[str, float] | None = None, *,
                         details: bool = False) -> Any:
    """Root mean square of ``w_k (a_k - b_k) / spread_k`` over the patterns defined in a, b and spread.

    With ``details=True`` returns ``(distance, used keys, skipped keys)``.
    """
    va = pattern_vector(a) if isinstance(a, StructureFingerprint) else dict(a)
    vb = pattern_vector(b) if isinstance(b, StructureFingerprint) else dict(b)
    keys = sorted(set(va) | set(vb) | set(spread))
    used = [k for k in keys if k in va and k in vb and k in spread and spread[k] > 0
            and (weights is None or weights.get(k, 1.0) > 0)]
    skipped = [k for k in keys if k not in used]
    if not used:
        raise ValueError("the two fingerprints and the spread share no defined pattern")
    w = weights or {}
    terms = [(w.get(k, 1.0) * (va[k] - vb[k]) / spread[k]) ** 2 for k in used]
    dist = math.sqrt(sum(terms) / len(terms))
    return (dist, used, skipped) if details else dist


def _fmt(x: Any, digits: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{float(x):.{digits}g}"


def to_markdown(fp: StructureFingerprint) -> str:
    """A readable summary of a fingerprint (the JSON record holds everything)."""
    lines = [f"## Structure fingerprint (v{fp.fingerprint_version}, seed {fp.seed})", "",
             f"{fp.n_nodes} nodes, {fp.n_edges} edges, {'directed' if fp.directed else 'undirected'}"
             f"{', weighted (weights ignored)' if fp.weighted else ''}; graph hash `{fp.graph_hash[:12]}`.", ""]
    for t in (fp.degree, fp.in_degree, fp.out_degree):
        if t is None:
            continue
        lines.append(f"**{t.degree} degree**: mean {_fmt(t.mean)}, cv {_fmt(t.cv)}, max {_fmt(t.max)}. "
                     + (f"Power-law tail alpha {_fmt(t.alpha)} ± {_fmt(t.alpha_se, 2)} from xmin {_fmt(t.xmin)} "
                        f"({t.n_tail} values), bootstrap p {_fmt(t.p_value, 2)} ({t.n_boot} samples): "
                        f"{t.verdict}." if t.alpha is not None else
                        "Tail not assessed: " + "; ".join(t.cannot_assess) + "."))
        for c in t.comparisons:
            lines.append(f"- vs {c.alternative}: LR {_fmt(c.loglik_ratio)}, p {_fmt(c.p_value, 2)}, "
                         f"favours {c.favours}")
        lines.append("")
    lines += ["| pattern | value |", "|---|---|"]
    for name, val in (("spectral radius", fp.spectral_radius), ("spectral gap", fp.spectral_gap),
                      ("algebraic connectivity", fp.algebraic_connectivity),
                      ("average clustering", fp.average_clustering), ("transitivity", fp.transitivity),
                      ("degree assortativity", fp.degree_assortativity), ("max core", fp.max_core),
                      ("mean shortest path" + ("" if fp.paths_exact else f" ({fp.path_sources} sources)"),
                       fp.mean_shortest_path),
                      ("diameter" + ("" if fp.paths_exact else " (lower bound)"), fp.diameter_lower_bound),
                      ("components", fp.n_components), ("modularity (Louvain)", fp.modularity),
                      ("communities", fp.n_communities)):
        lines.append(f"| {name} | {_fmt(val)} |")
    for key, rc in fp.rich_club.items():
        lines.append(f"| rich club rho at {key} (k > {_fmt(rc.get('k'))}) | {_fmt(rc.get('rho'))} |")
    lines.append("")
    for s in fp.significance:
        lines += [f"**{s.kind}** against {s.n_null} {s.null_model} nulls (seed {s.seed}):", "",
                  "| class | count | null mean | z | SP |", "|---|---|---|---|---|"]
        for i, cls in enumerate(s.classes):
            lines.append(f"| {cls} | {_fmt(s.counts[i])} | {_fmt(s.null_mean[i])} | {_fmt(s.z[i], 3)} | "
                         f"{_fmt(s.sp[i], 3)} |")
        lines.append("")
    if fp.heat_trace is not None:
        h = fp.heat_trace
        pts = ", ".join(f"h({_fmt(h.times[_nearest(h.times, t)], 2)})/n = {_fmt(h.normalised_empty[_nearest(h.times, t)], 3)}"
                        for t in PATTERN_TIMES)
        lines += [f"**NetLSD heat trace** ({h.method}): {pts}.", ""]
    for w in fp.warnings:
        lines.append(f"- warning `{w.code}`: {w.message}")
    for x in fp.not_run:
        lines.append(f"- not run: {x}")
    for x in fp.cannot_assess:
        lines.append(f"- cannot assess: {x}")
    lines.append(f"\nComputed in {fp.seconds.get('total', 0.0):.1f} s.")
    return "\n".join(lines) + "\n"
