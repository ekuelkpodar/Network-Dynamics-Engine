"""Genetic programming of growth rules (Menezes & Roth 2014; WP-S5, USDE decision D-25).

The search is a plain tree GP in numpy. Its fitness needs a simulator, so gplearn and PySR
(which fit y = f(x) to rows) do not apply. Trees are :mod:`usde.expressions` trees: they are
generated, varied, evaluated and stored as data, never as code.

**Fitness.** A rule is simulated ``realisations`` times (common seeds for every rule, so
rules are compared on the same random numbers) and each graph is compared with the observed
one on four distributions: degree, local clustering, shortest-path distance (from 50 seeded
sources) and the average neighbour degree (relative to the mean degree). Each comparison is
the earth-mover distance divided by the observed distribution's standard deviation, and
the fitness is the mean over distributions and realisations (lower is better).

**Search.** Ramped half-and-half initial population, tournament selection with size as the
tie-break, subtree crossover, subtree mutation and constant mutation, elitism; trees are
limited in depth and size. Fitness is cached by the tree's canonical form with its
constants, so an equal tree is never simulated twice. Evaluations can run in spawned worker
processes; the result does not depend on their number.

**Choice.** Among every evaluated rule within 2 % of the best fitness, the one with the
fewest nodes (the paper's bloat control), then the better fitness.
"""

from __future__ import annotations

import itertools
import math
import multiprocessing
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse.csgraph as csgraph
from scipy import stats

from unde.substrates.static import StaticGraph

from ..discovery.base import RunContext
from ..expressions import Binary, Const, Expr, Unary, Var, from_dict, to_dict, to_infix
from ..expressions.nodes import complexity, depth
from .growth import PROCESSES, GrowthRule, simulate

STAT_NAMES = ("degree", "clustering", "distance", "neighbour_degree")
N_DIST_SOURCES = 50
UNARY = ("exp", "log", "abs")
BINARY = ("add", "sub", "mul", "div", "pow")
CONST_RANGE = (0.0, 2.0)
#: rules within this relative fitness of the best are "as good" (parsimony)
PARSIMONY = 0.02


@dataclass(frozen=True)
class GPSettings:
    population: int = 150
    generations: int = 30
    patience: int = 8
    max_depth: int = 5
    max_nodes: int = 25
    tournament: int = 5
    p_crossover: float = 0.7
    p_subtree: float = 0.2
    elitism: int = 2
    realisations: int = 2
    variables: tuple[str, ...] | None = None


# ----------------------------------------------------------------------------------- statistics
def graph_stats(g: StaticGraph, seed: int) -> dict[str, np.ndarray]:
    """The four distributions fitness compares (degree, clustering, distance, neighbour degree)."""
    from ._graph import to_igraph

    a = g.to_scipy()
    a = ((a + a.T) > 0).astype(np.float64)
    deg = np.asarray(a.sum(axis=1)).ravel()
    ig = to_igraph(g, weights=False)
    clus = np.nan_to_num(np.asarray(ig.as_undirected().transitivity_local_undirected(mode="zero"), float))
    n = deg.size
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 3]))
    sources = rng.choice(n, size=min(N_DIST_SOURCES, n), replace=False)
    d = csgraph.shortest_path(a.tocsr(), unweighted=True, directed=False, indices=sources)
    d = d[np.isfinite(d) & (d > 0)]
    mean_k = float(deg.mean()) if deg.size else 1.0
    with np.errstate(all="ignore"):
        knn = np.asarray(a @ deg).ravel() / deg
    knn = knn[deg > 0] / max(mean_k, 1e-12)
    return {"degree": deg, "clustering": clus, "distance": d if d.size else np.zeros(1),
            "neighbour_degree": knn if knn.size else np.zeros(1)}


def stat_distances(observed: dict[str, np.ndarray], sim: dict[str, np.ndarray]) -> dict[str, float]:
    """Earth-mover distance per distribution, divided by the observed standard deviation."""
    out = {}
    for k in STAT_NAMES:
        scale = max(float(np.std(observed[k])), 1e-3)
        out[k] = float(stats.wasserstein_distance(observed[k], sim[k])) / scale
    return out


# --------------------------------------------------------------------------------------- fitness
@dataclass
class _Problem:
    process: str
    n: int
    size: int
    observed: dict[str, np.ndarray]
    seeds: list[int]


def _fitness(problem: _Problem, weight: Expr) -> tuple[float, dict[str, float]]:
    per: dict[str, list[float]] = {k: [] for k in STAT_NAMES}
    try:
        rule = GrowthRule(problem.process, weight, problem.n, problem.size)
        for s in problem.seeds:
            g = simulate(rule, s)
            for k, v in stat_distances(problem.observed, graph_stats(g, s)).items():
                per[k].append(v)
    except (ValueError, FloatingPointError, MemoryError, OverflowError):
        return math.inf, {}
    parts = {k: float(np.mean(v)) for k, v in per.items()}
    total = float(np.mean(list(parts.values())))
    return (total if math.isfinite(total) else math.inf), parts


_WORKER: _Problem | None = None


def _init_worker(problem: _Problem) -> None:
    global _WORKER
    _WORKER = problem


def _work(trees: list[dict[str, Any]]) -> list[tuple[float, dict[str, float]]]:
    assert _WORKER is not None
    return [_fitness(_WORKER, from_dict(t)) for t in trees]


# ------------------------------------------------------------------------------------ tree tools
def tree_key(e: Expr) -> str:
    """Canonical structure with constant values: equal keys mean equal functions."""
    if isinstance(e, Var):
        return e.name
    if isinstance(e, Const):
        return f"{e.value:.6g}"
    if isinstance(e, Unary):
        return f"{e.op}({tree_key(e.arg)})"
    if e.op in ("add", "mul"):
        items: list[Expr] = []

        def flat(x: Expr) -> None:
            if isinstance(x, Binary) and x.op == e.op:
                flat(x.left)
                flat(x.right)
            else:
                items.append(x)

        flat(e)
        return f"{e.op}(" + ",".join(sorted(tree_key(t) for t in items)) + ")"
    return f"{e.op}({tree_key(e.left)},{tree_key(e.right)})"


def _paths(e: Expr, prefix: tuple[int, ...] = ()) -> list[tuple[int, ...]]:
    out = [prefix]
    if isinstance(e, Unary):
        out += _paths(e.arg, (*prefix, 0))
    elif isinstance(e, Binary):
        out += _paths(e.left, (*prefix, 0)) + _paths(e.right, (*prefix, 1))
    return out


def _get(e: Expr, path: tuple[int, ...]) -> Expr:
    for i in path:
        if isinstance(e, Unary):
            e = e.arg
        else:
            assert isinstance(e, Binary)
            e = e.left if i == 0 else e.right
    return e


def _replace(e: Expr, path: tuple[int, ...], new: Expr) -> Expr:
    if not path:
        return new
    if isinstance(e, Unary):
        return Unary(e.op, _replace(e.arg, path[1:], new))
    assert isinstance(e, Binary)
    if path[0] == 0:
        return Binary(e.op, _replace(e.left, path[1:], new), e.right)
    return Binary(e.op, e.left, _replace(e.right, path[1:], new))


class _Builder:
    def __init__(self, names: Sequence[str], rng: np.random.Generator) -> None:
        self.names = list(names)
        self.rng = rng

    def const(self) -> Const:
        return Const(round(float(self.rng.uniform(*CONST_RANGE)), 3))

    def terminal(self) -> Expr:
        if self.rng.random() < 0.6:
            return Var(self.names[int(self.rng.integers(len(self.names)))])
        return self.const()

    def tree(self, d: int, full: bool) -> Expr:
        if d <= 0 or (not full and self.rng.random() < 0.4):
            return self.terminal()
        if self.rng.random() < 0.25:
            return Unary(UNARY[int(self.rng.integers(len(UNARY)))], self.tree(d - 1, full))
        return Binary(BINARY[int(self.rng.integers(len(BINARY)))], self.tree(d - 1, full), self.tree(d - 1, full))


def _ok(e: Expr, s: GPSettings) -> bool:
    return depth(e) <= s.max_depth and complexity(e) <= s.max_nodes


# ---------------------------------------------------------------------------------------- result
@dataclass
class Evaluated:
    tree: Expr
    fitness: float
    parts: dict[str, float]
    size: int

    def as_dict(self) -> dict[str, Any]:
        return {"rule": to_infix(self.tree), "tree": to_dict(self.tree), "fitness": self.fitness,
                "parts": self.parts, "size": self.size}


@dataclass
class GPResult:
    process: str
    n: int
    size: int
    best: Evaluated
    lowest: Evaluated
    front: list[Evaluated]
    near: list[Evaluated]
    history: list[float]
    generations: int
    converged: bool
    n_evaluations: int
    n_simulations: int
    seconds: float
    settings: dict[str, Any] = field(default_factory=dict)

    def rule(self) -> GrowthRule:
        return GrowthRule(self.process, self.best.tree, self.n, self.size)


def _front(entries: Sequence[Evaluated]) -> list[Evaluated]:
    out: list[Evaluated] = []
    for e in sorted(entries, key=lambda x: (x.size, x.fitness)):
        if math.isfinite(e.fitness) and (not out or e.fitness < out[-1].fitness):
            out.append(e)
    return out


def search(observed: StaticGraph, process: str, *, settings: GPSettings | None = None, seed: int = 0,
           jobs: int = 1, size: int | None = None, ctx: RunContext | None = None,
           observed_stats: dict[str, np.ndarray] | None = None) -> GPResult:
    """Search for the rule of ``process`` whose graphs best match ``observed``."""
    from .growth import size_from_graph

    s = settings or GPSettings()
    ctx = ctx or RunContext()
    if process not in PROCESSES:
        raise ValueError(f"unknown growth process {process!r}")
    names = [v for v in PROCESSES[process] if s.variables is None or v in s.variables]
    if not names:
        raise ValueError(f"none of the chosen variables belongs to the {process} process {list(PROCESSES[process])}")
    t0 = time.perf_counter()
    n = observed.n_nodes
    m = size if size is not None else size_from_graph(process, n, observed.n_edges)
    obs = observed_stats if observed_stats is not None else graph_stats(observed, seed)
    sim_seeds = [int(x) for x in np.random.SeedSequence([int(seed), 708]).generate_state(s.realisations)]
    problem = _Problem(process, n, m, obs, sim_seeds)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 707, list(PROCESSES).index(process)]))
    build = _Builder(names, rng)
    cache: dict[str, Evaluated] = {}

    pool: ProcessPoolExecutor | None = None
    if jobs > 1:
        from ..inference.likelihood_free.abc import single_threaded_children

        with single_threaded_children():
            pool = ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=_init_worker, initargs=(problem,))

    def evaluate_all(pop: list[Expr]) -> None:
        todo: dict[str, Expr] = {}
        for t in pop:
            k = tree_key(t)
            if k not in cache and k not in todo:
                todo[k] = t
        if not todo:
            return
        keys = list(todo)
        if pool is None:
            res = []
            for k in keys:
                ctx.check()
                res.append(_fitness(problem, todo[k]))
        else:
            dicts = [to_dict(todo[k]) for k in keys]
            n_chunks = min(len(dicts), 4 * jobs)
            bounds = np.linspace(0, len(dicts), n_chunks + 1).astype(int)
            futs = [pool.submit(_work, dicts[lo:hi]) for lo, hi in itertools.pairwise(bounds)]
            res = []
            for f in futs:
                ctx.check()
                res.extend(f.result())
        for k, (fit, parts) in zip(keys, res, strict=True):
            cache[k] = Evaluated(todo[k], fit, parts, complexity(todo[k]))

    def fit_of(t: Expr) -> tuple[float, int]:
        e = cache[tree_key(t)]
        return (e.fitness, e.size)

    def pick(pop: list[Expr]) -> Expr:
        idx = rng.choice(len(pop), size=min(s.tournament, len(pop)), replace=False)
        return min((pop[int(i)] for i in idx), key=fit_of)

    def vary(pop: list[Expr]) -> Expr:
        for _ in range(5):
            u = rng.random()
            a = pick(pop)
            if u < s.p_crossover:
                b = pick(pop)
                pa, pb = _paths(a), _paths(b)
                child = _replace(a, pa[int(rng.integers(len(pa)))], _get(b, pb[int(rng.integers(len(pb)))]))
            elif u < s.p_crossover + s.p_subtree:
                pa = _paths(a)
                child = _replace(a, pa[int(rng.integers(len(pa)))], build.tree(int(rng.integers(0, 3)), False))
            else:
                consts = [p for p in _paths(a) if isinstance(_get(a, p), Const)]
                if not consts:
                    child = _replace(a, _paths(a)[int(rng.integers(len(_paths(a))))], build.terminal())
                else:
                    p = consts[int(rng.integers(len(consts)))]
                    c = _get(a, p)
                    assert isinstance(c, Const)
                    v = c.value * float(np.exp(rng.normal(0.0, 0.3))) + float(rng.normal(0.0, 0.05))
                    child = _replace(a, p, Const(round(v, 4)))
            if _ok(child, s):
                return child
        return pick(pop)

    try:
        # ramped half-and-half over depths 0..max_depth
        pop: list[Expr] = []
        depths = list(range(0, s.max_depth + 1))
        attempt = 0
        while len(pop) < s.population:
            d = depths[attempt % len(depths)]
            t = build.tree(d, full=bool((attempt // len(depths)) % 2))
            attempt += 1
            if _ok(t, s):
                pop.append(t)
            elif attempt > 100 * s.population:
                raise ValueError("could not build an initial population within the depth and size limits")
        history: list[float] = []
        best_so_far, stale, gen, improved_at = math.inf, 0, 0, 0
        for gen in range(1, s.generations + 1):
            ctx.check()
            evaluate_all(pop)
            best_now = min(cache.values(), key=lambda e: (e.fitness, e.size)).fitness
            history.append(best_now)
            if best_now < best_so_far * (1 - 1e-4) or not math.isfinite(best_so_far):
                best_so_far, stale, improved_at = best_now, 0, gen
            else:
                stale += 1
            ctx.report(gen / s.generations, f"{process}: generation {gen}, best fitness {best_now:.4g}")
            if stale >= s.patience or gen == s.generations:
                break
            ranked = sorted(pop, key=fit_of)
            elites = []
            seen: set[str] = set()
            for t in ranked:
                if tree_key(t) not in seen:
                    elites.append(t)
                    seen.add(tree_key(t))
                if len(elites) >= s.elitism:
                    break
            pop = elites + [vary(pop) for _ in range(s.population - len(elites))]
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    entries = [e for e in cache.values() if math.isfinite(e.fitness)]
    if not entries:
        raise ValueError(f"no {process} rule could be simulated")
    lowest = min(entries, key=lambda e: (e.fitness, e.size, tree_key(e.tree)))
    near = sorted((e for e in entries if e.fitness <= lowest.fitness * (1 + PARSIMONY)),
                  key=lambda e: (e.size, e.fitness, tree_key(e.tree)))
    converged = stale >= s.patience or (gen - improved_at) >= 3
    return GPResult(process=process, n=n, size=m, best=near[0], lowest=lowest, front=_front(entries), near=near,
                    history=history, generations=gen, converged=converged, n_evaluations=len(cache),
                    n_simulations=len(cache) * s.realisations, seconds=time.perf_counter() - t0,
                    settings={**s.__dict__, "variables": names, "seed": seed, "simulation_seeds": sim_seeds})


ProgressFn = Callable[[float, str], None]
