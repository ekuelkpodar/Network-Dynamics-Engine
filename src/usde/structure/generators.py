"""Fit graph generators to an observed graph (WP-S2, USDE decision D-22).

Every fit estimates the arguments of one generator (UNDE's ``unde.substrates.generators``,
plus the USDE generator :func:`power_law_configuration_es`) and measures their uncertainty
with a seeded parametric bootstrap: graphs are simulated from the fitted arguments, refitted,
and the spread of the refits gives the standard error, a 2.5-97.5 % percentile interval and
the bias. A fit is a candidate (``evidence_status = "candidate"``); nothing is added to UNDE.

Estimators (closed forms where the generator has them):

* ``erdos_renyi``: mean degree 2m/n (the generator is G(n, m), so this is exact).
* ``barabasi_albert``: igraph's ``Barabasi(n, m)`` has exactly m(n - m) + m(m - 1)/2 edges;
  m is the integer solving it (warning ``not-exact`` when none does).
* ``watts_strogatz``: k = 2 round(mean degree / 2). igraph rewires each edge *endpoint*
  with probability p, so a triangle of the ring survives with probability about (1 - p)^6;
  the start value is p0 = 1 - (C / C0)^(1/6), C0 = 3(k - 2) / (4(k - 1)), C the
  transitivity. It is refined by simulation calibration: the mean transitivity of seeded
  ``watts_strogatz`` graphs on a grid around p0 is interpolated at the observed C.
* ``random_regular``: k, the common degree (not applicable unless all degrees are equal).
* ``power_law_configuration_es``: k_min = smallest degree; gamma by discrete maximum
  likelihood with xmin = k_min (Hurwitz zeta normaliser).
* ``stochastic_block_model``: :mod:`usde.structure.sbm` (spectral start, refinement, ICL).
* ``directed_random``: mean degree m/n (binomial maximum likelihood).
* ``random_geometric``: n points uniform in the unit square, an edge between two points
  closer than ``radius`` (no wrap-around). The expected degree of a point is
  (n - 1) A(r) with A(r) = pi r^2 - 8 r^3 / 3 + r^4 / 2, the probability that two uniform
  points of the unit square lie within r (r <= 1); the estimate solves (n - 1) A(r) = 2m/n.
  The family is spatial: its clustering stays near 1 - 3 sqrt(3) / (4 pi) = 0.587 at any
  density, which none of the other generators reproduces at low mean degree.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import igraph as ig
import numpy as np
import scipy.sparse.csgraph as csgraph
from scipy import optimize, special

from unde.substrates import generators as unde_gen
from unde.substrates.static import GraphSpec, StaticGraph

from ..discovery.base import RunContext
from ..schemas import DiscoveryWarning, FittedParameter, GeneratorFit, GeneratorFits
from . import sbm
from ._graph import seeded_igraph, to_igraph
from .netlsd import undirected_adjacency

# appended at the end: the position of each name seeds its bootstrap and ABC streams, so the
# earlier generators keep their seeds
GENERATORS: tuple[str, ...] = ("erdos_renyi", "barabasi_albert", "watts_strogatz", "random_regular",
                               "power_law_configuration_es", "stochastic_block_model", "directed_random",
                               "random_geometric")
#: short names accepted by the CLI and API
ALIASES = {"er": "erdos_renyi", "ba": "barabasi_albert", "ws": "watts_strogatz", "rr": "random_regular",
           "pl": "power_law_configuration_es", "sbm": "stochastic_block_model", "dr": "directed_random",
           "rgg": "random_geometric"}
N_BOOT = 30
FEW_NODES = 50
#: WS calibration grid: half-width, points and graphs per point
WS_HALF_WIDTH, WS_POINTS, WS_REPS = 0.1, 11, 6
PL_MAX_REDRAWS = 100


class NotApplicable(ValueError):
    """The generator cannot have produced this graph (the reason is the message)."""


# ------------------------------------------------------------------ the USDE power-law generator
def power_law_configuration_es(n: int, gamma: float, k_min: int = 1, giant_only: bool = True,
                               seed: int | None = None) -> StaticGraph:
    """Random simple graph with degrees drawn from P(k) ~ k^-gamma, k_min <= k < n, wired by edge switching.

    Degrees are drawn exactly as ``unde.substrates.generators.power_law_configuration`` draws
    them, but a sequence that is not graphical (Erdos-Gallai, ``igraph.is_graphical``) is
    redrawn (at most 100 times), and the graph is realised by igraph's
    ``edge_switching_simple`` sampler, which always terminates. UNDE's version uses the
    rejection sampler ``configuration_simple``, which does not terminate on some sequences
    (USDE decision D-22).
    """
    if n < 3 or k_min < 1 or k_min >= n or gamma <= 1:
        raise ValueError("power_law_configuration_es needs n >= 3, 1 <= k_min < n and gamma > 1")
    rng = np.random.default_rng(seed)
    ks = np.arange(k_min, n)
    pk = ks.astype(float) ** -gamma
    pk /= pk.sum()
    for _ in range(PL_MAX_REDRAWS):
        deg = rng.choice(ks, size=n, p=pk)
        while deg.sum() % 2:
            deg[rng.integers(n)] = rng.choice(ks, p=pk)
        if ig.is_graphical(deg.tolist()):
            break
    else:
        raise ValueError(f"no graphical degree sequence in {PL_MAX_REDRAWS} draws (n={n}, gamma={gamma})")
    with seeded_igraph(0 if seed is None else int(seed)):
        g = ig.Graph.Degree_Sequence(deg.tolist(), method="edge_switching_simple")
    if giant_only:
        g = g.connected_components().giant()
    edges = np.asarray(g.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    spec = GraphSpec("power_law_configuration_es", {"n": n, "gamma": gamma, "k_min": k_min, "giant_only": giant_only},
                     seed)
    return StaticGraph.from_edges(g.vcount(), edges[:, 0], edges[:, 1], spec=spec)


# ------------------------------------------------------------------ the USDE spatial generator
def rgg_pair_probability(r: float) -> float:
    """P(two independent uniform points of the unit square are within distance r), 0 <= r <= 1."""
    if not 0.0 <= r <= 1.0:
        raise ValueError("radius must be in [0, 1]")
    return math.pi * r * r - 8.0 * r ** 3 / 3.0 + r ** 4 / 2.0


def random_geometric(n: int, radius: float, seed: int | None = None) -> StaticGraph:
    """Random geometric graph: n uniform points in [0, 1]^2, edges between points closer than ``radius``."""
    from scipy.spatial import cKDTree

    if n < 3 or not 0.0 < radius <= 1.0:
        raise ValueError("random_geometric needs n >= 3 and 0 < radius <= 1")
    pts = np.random.default_rng(seed).uniform(0.0, 1.0, size=(n, 2))
    pairs = cKDTree(pts).query_pairs(radius, output_type="ndarray")
    pairs = pairs.reshape(-1, 2).astype(np.int64)
    spec = GraphSpec("random_geometric", {"n": n, "radius": radius}, seed)
    return StaticGraph.from_edges(n, pairs[:, 0], pairs[:, 1], spec=spec)


def rgg_radius(n: int, mean_degree: float) -> float:
    """The radius whose expected mean degree on the unit square is ``mean_degree``."""
    if n < 3 or not 0.0 <= mean_degree <= n - 1:
        raise ValueError("need n >= 3 and 0 <= mean_degree <= n - 1")
    if mean_degree == 0:
        return 1e-12
    target = mean_degree / (n - 1)
    if target >= rgg_pair_probability(1.0):
        return 1.0
    return float(optimize.brentq(lambda r: rgg_pair_probability(r) - target, 1e-12, 1.0, xtol=1e-14))


def build_from_spec(spec: dict[str, Any]) -> StaticGraph:
    """Rebuild a graph from a fit's ``spec`` (USDE generator, else UNDE's ``from_spec``)."""
    if spec.get("generator") == "power_law_configuration_es":
        return power_law_configuration_es(**dict(spec.get("args", {})), seed=spec.get("seed"))
    if spec.get("generator") == "random_geometric":
        return random_geometric(**dict(spec.get("args", {})), seed=spec.get("seed"))
    g = unde_gen.from_spec(spec)
    if not isinstance(g, StaticGraph):
        raise ValueError(f"generator {spec.get('generator')!r} does not produce a single graph")
    return g


#: the arguments of each generator's spec (giant_only is optional)
SPEC_ARGS: dict[str, tuple[str, ...]] = {
    "erdos_renyi": ("n", "mean_degree"), "barabasi_albert": ("n", "m"), "watts_strogatz": ("n", "k", "p"),
    "random_regular": ("n", "k"), "power_law_configuration_es": ("n", "gamma", "k_min"),
    "stochastic_block_model": ("sizes", "p"), "directed_random": ("n", "mean_degree"),
    "random_geometric": ("n", "radius")}
MAX_SPEC_NODES = 1_000_000


def check_spec(spec: Any) -> None:
    """Check a generator spec without building the graph; raises ``ValueError`` with the reason."""
    if not isinstance(spec, dict) or set(spec) - {"generator", "args", "seed"}:
        raise ValueError("a generator spec is {'generator', 'args', 'seed'}")
    name = spec.get("generator")
    if name not in SPEC_ARGS:
        raise ValueError(f"unknown generator {name!r}; choose from {list(GENERATORS)}")
    args = spec.get("args")
    if not isinstance(args, dict):
        raise ValueError("the spec's args must be a mapping")
    seed = spec.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("the spec's seed must be an integer or null")
    need = set(SPEC_ARGS[name])
    allowed = need | ({"giant_only"} if name == "power_law_configuration_es" else set())
    if need - set(args) or set(args) - allowed:
        raise ValueError(f"{name} takes the arguments {sorted(allowed)}; got {sorted(args)}")

    def num(key: str, lo: float, hi: float, integer: bool = False) -> float:
        v = args[key]
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(float(v)):
            raise ValueError(f"{name}: {key} must be a number")
        if integer and float(v) != int(v):
            raise ValueError(f"{name}: {key} must be an integer")
        if not lo <= float(v) <= hi:
            raise ValueError(f"{name}: {key} must be between {lo:g} and {hi:g}")
        return float(v)

    if name == "stochastic_block_model":
        sizes, p = args["sizes"], args["p"]
        if (not isinstance(sizes, list) or not sizes
                or not all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in sizes)):
            raise ValueError("stochastic_block_model: sizes must be a list of positive integers")
        if sum(sizes) > MAX_SPEC_NODES:
            raise ValueError(f"stochastic_block_model: at most {MAX_SPEC_NODES} nodes")
        k = len(sizes)
        if (not isinstance(p, list) or len(p) != k
                or not all(isinstance(r, list) and len(r) == k for r in p)
                or not all(isinstance(x, int | float) and not isinstance(x, bool) and 0.0 <= x <= 1.0
                           for r in p for x in r)):
            raise ValueError("stochastic_block_model: p must be a K x K matrix of probabilities")
        if any(p[i][j] != p[j][i] for i in range(k) for j in range(k)):
            raise ValueError("stochastic_block_model: p must be symmetric")
        return
    n = num("n", 3, MAX_SPEC_NODES, integer=True)
    if name in ("erdos_renyi", "directed_random"):
        num("mean_degree", 0, n - 1)
    elif name == "barabasi_albert":
        num("m", 1, n - 1, integer=True)
    elif name == "watts_strogatz":
        num("k", 2, n - 1, integer=True)
        num("p", 0, 1)
    elif name == "random_geometric":
        r = num("radius", 0, 1)
        if r <= 0:
            raise ValueError("random_geometric: radius must be > 0")
    elif name == "random_regular":
        kk = num("k", 1, n - 1, integer=True)
        if (n * kk) % 2:
            raise ValueError("random_regular: n k must be even")
    else:
        num("gamma", 1 + 1e-9, 100)
        num("k_min", 1, n - 1, integer=True)
        if "giant_only" in args and not isinstance(args["giant_only"], bool):
            raise ValueError("power_law_configuration_es: giant_only must be true or false")


# ------------------------------------------------------------------ point estimates
@dataclass
class Estimate:
    args: dict[str, Any]
    #: scalar parameters reported with uncertainty, and their kind
    scalars: dict[str, tuple[float, str]]
    loglik: float | None = None
    method: str = ""
    assumptions: list[str] = field(default_factory=list)
    warnings: list[DiscoveryWarning] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


def _warn(code: str, message: str, severity: str = "warning") -> DiscoveryWarning:
    return DiscoveryWarning(code=code, message=message, severity=severity)


def _ba_edges(n: int, m: int) -> int:
    return m * (n - m) + m * (m - 1) // 2


def _est_er(g: StaticGraph, seed: int) -> Estimate:
    n, m = g.n_nodes, g.n_edges
    pairs = n * (n - 1) // 2
    ll = -float(special.gammaln(pairs + 1) - special.gammaln(m + 1) - special.gammaln(pairs - m + 1))
    return Estimate({"n": n, "mean_degree": 2 * m / n}, {"mean_degree": (2 * m / n, "real")}, ll,
                    "mean degree 2m/n; the generator is G(n, m), so it is reproduced exactly; log-likelihood "
                    "-log C(n(n-1)/2, m)")


def _est_ba(g: StaticGraph, seed: int) -> Estimate:
    n, e = g.n_nodes, g.n_edges
    best = min(range(1, n), key=lambda m: (abs(_ba_edges(n, m) - e), m))
    warns = []
    if _ba_edges(n, best) != e:
        warns.append(_warn("not-exact", f"no integer m gives {e} edges on {n} nodes (m = {best} gives "
                                        f"{_ba_edges(n, best)}); the nearest is used"))
    return Estimate({"n": n, "m": best}, {"m": (float(best), "integer")}, None,
                    "m solves m(n - m) + m(m - 1)/2 = edges (igraph Barabasi edge count)", [], warns)


def _transitivity(g: StaticGraph) -> float:
    c = to_igraph(g, weights=False).transitivity_undirected()
    return 0.0 if c is None or not math.isfinite(c) else float(c)


def _est_ws(g: StaticGraph, seed: int) -> Estimate:
    n = g.n_nodes
    k = 2 * round(g.n_edges / n)  # mean degree 2m/n, rounded to an even number
    if k < 4:
        raise NotApplicable(f"Watts-Strogatz with k = {k} has no triangles, so p cannot be estimated from "
                            "clustering (needs mean degree >= 3)")
    if k >= n:
        raise NotApplicable(f"Watts-Strogatz needs k < n (k = {k}, n = {n})")
    c_obs = _transitivity(g)
    c0 = 3 * (k - 2) / (4 * (k - 1))
    p0 = float(np.clip(1 - (min(c_obs / c0, 1.0)) ** (1 / 6), 0.0, 1.0))
    grid = np.linspace(max(0.0, p0 - WS_HALF_WIDTH), min(1.0, p0 + WS_HALF_WIDTH), WS_POINTS)
    seeds = np.random.SeedSequence([seed, 7]).generate_state(WS_POINTS * WS_REPS)
    means = np.array([np.mean([_transitivity(unde_gen.watts_strogatz(n, k, float(p), seed=int(seeds[i * WS_REPS + r])))
                               for r in range(WS_REPS)]) for i, p in enumerate(grid)])
    # mean transitivity falls with p; make it non-increasing before inverting
    means = np.minimum.accumulate(means)
    p = float(np.interp(c_obs, means[::-1], grid[::-1]))
    warns = []
    if (p <= grid[0] and grid[0] == 0.0) or (p >= grid[-1] and grid[-1] == 1.0):
        warns.append(_warn("boundary-estimate", f"p = {p:.3g} is at the edge of [0, 1]"))
    elif p <= grid[0] or p >= grid[-1]:
        warns.append(_warn("boundary-estimate", f"the observed transitivity {c_obs:.3g} lies outside the "
                                                f"calibration grid [{grid[0]:.3g}, {grid[-1]:.3g}]; p is clamped"))
    return Estimate({"n": n, "k": k, "p": p}, {"k": (float(k), "integer"), "p": (p, "real")}, None,
                    f"k = 2 round(m/n); p0 = 1 - (C/C0)^(1/6) = {p0:.4g} (igraph rewires each endpoint), refined "
                    f"by interpolating the mean transitivity of {WS_REPS} seeded graphs at {WS_POINTS} values of p "
                    "around p0", [], warns, {"p0": p0})


def _est_rr(g: StaticGraph, seed: int) -> Estimate:
    deg = np.diff(g.indptr) if not g.directed else None
    assert deg is not None
    if deg.min() != deg.max():
        raise NotApplicable(f"random_regular needs equal degrees (observed {int(deg.min())} to {int(deg.max())})")
    k = int(deg[0])
    return Estimate({"n": g.n_nodes, "k": k}, {"k": (float(k), "integer")}, None, "k = the common degree")


def _pl_nll(gamma: float, s_log: float, n: int, k_min: int) -> float:
    return float(gamma * s_log + n * math.log(special.zeta(gamma, k_min)))


def _est_pl(g: StaticGraph, seed: int) -> Estimate:
    a = undirected_adjacency(g)
    n_comp, labels = csgraph.connected_components(a, directed=False)
    deg = np.asarray(a.sum(axis=1)).ravel()
    warns = []
    if n_comp > 1:
        giant = np.bincount(labels).argmax()
        deg = deg[labels == giant]
        warns.append(_warn("disconnected", f"{n_comp} components; the generator keeps the giant component, so "
                                           f"the fit uses the largest one ({deg.size} nodes)"))
    k_min = int(deg.min())
    if k_min < 1 or deg.size < 3:
        raise NotApplicable("power-law configuration needs a component of at least 3 nodes")
    if deg.max() == deg.min():
        raise NotApplicable("all degrees are equal: no power-law exponent can be estimated")
    s_log = float(np.log(deg).sum())
    res = optimize.minimize_scalar(_pl_nll, bounds=(1.0 + 1e-6, 10.0), args=(s_log, deg.size, k_min),
                                   method="bounded", options={"xatol": 1e-9})
    gamma = float(res.x)
    if gamma >= 10.0 - 1e-3:
        warns.append(_warn("boundary-estimate", "gamma reached the upper search bound 10"))
    return Estimate({"n": int(deg.size), "gamma": gamma, "k_min": k_min, "giant_only": True},
                    {"gamma": (gamma, "real"), "k_min": (float(k_min), "integer")}, -float(res.fun),
                    "k_min = smallest degree; gamma by discrete maximum likelihood with xmin = k_min (Hurwitz zeta); "
                    "the cap k < n and the giant component are ignored by the estimator, and their bias is "
                    "measured by the bootstrap",
                    ["n is set to the observed node count; the generator then keeps its giant component, so "
                     "simulated graphs can be slightly smaller"], warns)


def _est_sbm(g: StaticGraph, seed: int, *, k_min: int = 1, k_max: int = sbm.K_MAX,
             n_init: int = sbm.N_INIT) -> Estimate:
    a = undirected_adjacency(g)
    f = sbm.fit(a, seed=seed, k_min=k_min, k_max=k_max, n_init=n_init)
    scalars: dict[str, tuple[float, str]] = {"K": (float(f.k), "integer")}
    for r in range(f.k):
        for s in range(r, f.k):
            scalars[f"p[{r},{s}]"] = (float(f.p[r, s]), "real")
    warns = []
    if f.k == k_max and k_max > 1:
        warns.append(_warn("boundary-estimate", f"K = {f.k} is the largest number of blocks searched"))
    return Estimate({"sizes": f.sizes, "p": f.p.tolist()}, scalars, f.loglik,
                    f"spectral start, seeded k-means ({n_init} starts), greedy node moves, K by ICL over "
                    f"{k_min}..{k_max} (Daudin et al. 2008); ICL by K: "
                    + ", ".join(f"{k}: {v:.1f}" for k, v in sorted(f.icl_by_k.items())),
                    ["blocks are relabelled in order of first appearance (node 0 is in block 0)"], warns,
                    {"labels": f.labels})


def _est_dr(g: StaticGraph, seed: int) -> Estimate:
    n, m = g.n_nodes, g.n_edges
    pairs = n * (n - 1)
    p = m / pairs
    ll = (m * math.log(p) if m else 0.0) + ((pairs - m) * math.log1p(-p) if pairs > m else 0.0)
    return Estimate({"n": n, "mean_degree": m / n}, {"mean_degree": (m / n, "real")}, ll,
                    "mean degree m/n (binomial maximum likelihood of the arc probability m / (n(n-1)))")


def _est_rgg(g: StaticGraph, seed: int) -> Estimate:
    n, m = g.n_nodes, g.n_edges
    k = 2 * m / n
    r = rgg_radius(n, k)
    warns = []
    if r >= 1.0:
        warns.append(_warn("not-exact", "the graph is too dense for a radius <= 1 in the unit square"))
    return Estimate({"n": n, "radius": r}, {"radius": (r, "real")}, None,
                    "radius solving (n - 1) A(r) = 2m/n, A(r) = pi r^2 - 8 r^3/3 + r^4/2 the chance that two "
                    "uniform points of the unit square are within r", ["points uniform in the unit square, no "
                    "wrap-around; positions are not observed, only the graph"], warns)


ESTIMATORS: dict[str, Callable[[StaticGraph, int], Estimate]] = {
    "erdos_renyi": _est_er, "barabasi_albert": _est_ba, "watts_strogatz": _est_ws, "random_regular": _est_rr,
    "power_law_configuration_es": _est_pl, "stochastic_block_model": _est_sbm, "directed_random": _est_dr,
    "random_geometric": _est_rgg}


def estimate(g: StaticGraph, name: str, seed: int = 0) -> Estimate:
    """Point estimate of one generator's arguments; raises :class:`NotApplicable`."""
    if name not in ESTIMATORS:
        raise ValueError(f"unknown generator {name!r}; choose from {list(GENERATORS)}")
    if g.directed and name != "directed_random":
        raise NotApplicable(f"{name} produces undirected graphs and the graph is directed")
    if not g.directed and name == "directed_random":
        raise NotApplicable("directed_random produces directed graphs and the graph is undirected")
    return ESTIMATORS[name](g, seed)


def _simulate(name: str, args: dict[str, Any], seed: int) -> StaticGraph:
    return build_from_spec({"generator": name, "args": args, "seed": seed})


# ------------------------------------------------------------------ fit with bootstrap
def fit_generator(g: StaticGraph, name: str, *, n_boot: int = N_BOOT, seed: int = 0,
                  ctx: RunContext | None = None) -> GeneratorFit:
    """Fit one generator and bootstrap its parameters. ``status`` is ``not-applicable`` with a reason
    when the generator cannot have produced the graph."""
    if n_boot < 0:
        raise ValueError("n_boot must be >= 0")
    ctx = ctx or RunContext()
    t0 = time.perf_counter()
    base = {"generator": name, "seed": seed, "n_boot": n_boot, "graph_hash": g.fingerprint(),
            "n_nodes": g.n_nodes, "n_edges": g.n_edges}
    try:
        est = estimate(g, name, seed)
    except NotApplicable as e:
        return GeneratorFit(status="not-applicable", reason=str(e), seconds=time.perf_counter() - t0,
                            warnings=[_warn("not-applicable", str(e), "info")], **base)
    warns = list(est.warnings)
    if g.n_nodes < FEW_NODES:
        warns.append(_warn("few-samples", f"{g.n_nodes} nodes: estimates and the bootstrap are rough"))
    if g.weights is not None:
        warns.append(_warn("weights-ignored", "the graph is weighted; generators are fitted to its topology", "info"))
    if name == "barabasi_albert":
        n_comp = int(csgraph.connected_components(undirected_adjacency(g), directed=False)[0])
        if n_comp > 1:
            warns.append(_warn("disconnected", f"the graph has {n_comp} components; {name} graphs are connected"))

    # parametric bootstrap
    boots: dict[str, list[float]] = {k: [] for k in est.scalars}
    seeds = np.random.SeedSequence([seed, GENERATORS.index(name)]).generate_state(max(n_boot, 1))
    failures = 0
    for b in range(n_boot):
        ctx.check()
        ctx.report(b / max(1, n_boot), f"{name}: bootstrap {b + 1} of {n_boot}")
        s = int(seeds[b])
        try:
            sim = _simulate(name, est.args, s)
            if name == "stochastic_block_model":
                k = int(est.scalars["K"][0])
                re = _est_sbm(sim, s, k_min=max(1, k - 1), k_max=k + 1, n_init=2)
            else:
                re = estimate(sim, name, s)
        except (NotApplicable, ValueError):
            failures += 1
            continue
        if name == "stochastic_block_model":
            _collect_sbm(est, re, boots)
        else:
            for key in est.scalars:
                boots[key].append(re.scalars[key][0])
    if failures:
        warns.append(_warn("bootstrap-failures", f"{failures} of {n_boot} bootstrap refits failed and were skipped"))

    params: list[FittedParameter] = []
    for key, (value, kind) in est.scalars.items():
        vals = np.asarray(boots[key], dtype=np.float64)
        fp = FittedParameter(name=key, kind=kind,
                             value=int(value) if kind == "integer" else value)
        if vals.size >= 2:
            fp.se = float(vals.std(ddof=1))
            fp.ci_low, fp.ci_high = (float(q) for q in np.quantile(vals, [0.025, 0.975]))
            fp.bias = float(vals.mean() - value)
            if kind == "integer":
                fp.recovery_share = float((vals == value).mean())
            elif fp.se > 0 and abs(fp.bias) > max(0.5 * fp.se, 3 * fp.se / math.sqrt(vals.size)):
                # the second bound keeps bootstrap noise in the bias (sd se / sqrt(B)) from raising it
                warns.append(_warn("biased-estimator", f"{key}: bootstrap bias {fp.bias:.3g} exceeds half its "
                                                       f"standard error {fp.se:.3g} and 3 standard errors of "
                                                       "the bootstrap mean"))
        params.append(fp)
    if name == "stochastic_block_model":
        params.append(FittedParameter(name="sizes", kind="vector", value=est.args["sizes"]))
        params.append(FittedParameter(name="p", kind="matrix", value=est.args["p"]))
    ctx.report(1.0, f"{name}: done")
    labels = [int(x) for x in est.extra["labels"]] if "labels" in est.extra else None
    return GeneratorFit(status="fitted", params=params, spec={"generator": name, "args": est.args, "seed": None},
                        loglik=est.loglik, labels=labels, method=est.method + f"; parametric bootstrap with {n_boot} graphs "
                        "simulated from the fit and refitted (seeds from SeedSequence([seed, generator index]))"
                        + ("; SBM refits search K within 1 of the fit with 2 k-means starts"
                           if name == "stochastic_block_model" else ""),
                        assumptions=est.assumptions, warnings=warns, seconds=time.perf_counter() - t0, **base)


def _collect_sbm(est: Estimate, re: Estimate, boots: dict[str, list[float]]) -> None:
    """Record a bootstrap SBM refit: K always, block densities only when K matches, in the fit's block order."""
    k = int(est.scalars["K"][0])
    boots["K"].append(re.scalars["K"][0])
    if int(re.scalars["K"][0]) != k:
        return
    true = np.repeat(np.arange(k), est.args["sizes"])
    _, mapping = sbm.match(true, re.extra["labels"])
    p_re = np.asarray(re.args["p"])
    p_true_order = np.zeros((k, k))
    for a_ in range(k):
        for b_ in range(k):
            p_true_order[mapping[a_], mapping[b_]] = p_re[a_, b_]
    for r in range(k):
        for s in range(r, k):
            boots[f"p[{r},{s}]"].append(float(p_true_order[r, s]))


def resolve_names(names: Sequence[str] | None) -> list[str]:
    if not names:
        return list(GENERATORS)
    out = []
    for raw in names:
        nm = ALIASES.get(raw.strip(), raw.strip())
        if nm not in GENERATORS:
            raise ValueError(f"unknown generator {raw!r}; choose from {list(GENERATORS)} or {list(ALIASES)}")
        if nm not in out:
            out.append(nm)
    return out


def fit_all(g: StaticGraph, generators: Sequence[str] | None = None, *, n_boot: int = N_BOOT, seed: int = 0,
            ctx: RunContext | None = None) -> GeneratorFits:
    """Fit every requested generator (all by default) to ``g``."""
    if g.n_nodes < 3:
        raise ValueError(f"fitting generators needs at least 3 nodes (the graph has {g.n_nodes})")
    if g.n_edges == 0:
        raise ValueError("fitting generators needs at least one edge")
    names = resolve_names(generators)
    ctx = ctx or RunContext()
    fits = []
    def scaled(i: int) -> Callable[[float, str], None]:
        return lambda f, m: ctx.report((i + f) / len(names), m)

    for i, name in enumerate(names):
        sub = RunContext(progress=scaled(i), cancelled=ctx.cancelled, deadline=ctx.deadline, data_root=ctx.data_root)
        fits.append(fit_generator(g, name, n_boot=n_boot, seed=seed, ctx=sub))
    return GeneratorFits(graph_hash=g.fingerprint(), seed=seed, n_boot=n_boot, fits=fits)
