"""Growth rules: graphs grown edge by edge with a choice probability given by an expression tree.

A *growth rule* (WP-S5, USDE decision D-25) is a weight w >= 0 written as an expression tree
(:mod:`usde.expressions`) over a few named variables. It is evaluated on arrays with the safe
evaluator; nothing is ever executed from text. Two processes use it, both seeded:

``growth`` (node arrival, as ``igraph.Graph.Barabasi``)
    Node 0 starts alone. Node k = 1, ..., n - 1 arrives and adds min(k, m) edges, one at a
    time, each to an existing node chosen with probability proportional to w. Variables:

    * ``deg``: the existing node's current degree;
    * ``age``: its arrival rank scaled to (0, 1], (k - i) / k, so the oldest node has 1;
    * ``dist``: the shortest-path distance from the arriving node to it, capped at
      :data:`DIST_CAP` (computed only when the rule uses it).

    The graph has exactly m(n - m) + m(m - 1)/2 edges. w = deg is preferential attachment
    (igraph's Barabasi uses deg + 1); w = 1 is uniform attachment.

``edge`` (fixed node set, the form of Menezes & Roth 2014)
    n isolated nodes; M edges are added one at a time. Each step picks an origin a
    uniformly at random, then a partner b with probability proportional to w. Variables:
    ``deg_a``, ``deg_b`` and ``dist`` (from a to b). w = 1 is exactly G(n, M).

In both processes negative, NaN and infinite weights count as 0, and when every allowed
weight is 0 the choice is uniform (as in the paper). Self-loops and multi-edges are never
created.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from unde.substrates.static import StaticGraph

from ..expressions import (
    Expr,
    ExpressionError,
    check_limits,
    evaluate,
    from_dict,
    to_dict,
    to_infix,
    variables,
)

PROCESSES: dict[str, tuple[str, ...]] = {"growth": ("deg", "age", "dist"), "edge": ("deg_a", "deg_b", "dist")}
DIST_CAP = 6
MIN_NODES = 3
MAX_NODES = 20_000
#: how many choice states a simulation records for the behavioural comparison of rules
N_PROBE = 60


@dataclass(frozen=True)
class GrowthRule:
    """A rule (``weight``) and the process it drives; ``size`` is m (growth) or M (edge)."""

    process: str
    weight: Expr
    n: int
    size: int

    def __post_init__(self) -> None:
        check_rule(self.process, self.weight, self.n, self.size)

    def spec(self) -> dict[str, Any]:
        key = "m" if self.process == "growth" else "n_edges"
        return {"process": self.process, "n": self.n, key: self.size, "weight": to_dict(self.weight),
                "variables": list(PROCESSES[self.process])}

    def infix(self) -> str:
        return to_infix(self.weight)

    @property
    def n_edges(self) -> int:
        return growth_edge_count(self.n, self.size) if self.process == "growth" else self.size


def growth_edge_count(n: int, m: int) -> int:
    return m * (n - m) + m * (m - 1) // 2


def check_rule(process: str, weight: Expr, n: int, size: int) -> None:
    """Refuse an unknown process, unknown variables, an oversized tree or impossible sizes."""
    if process not in PROCESSES:
        raise ValueError(f"unknown growth process {process!r}; choose from {list(PROCESSES)}")
    try:
        check_limits(weight)
    except ExpressionError as e:
        raise ValueError(f"growth rule: {e}") from e
    bad = variables(weight) - set(PROCESSES[process])
    if bad:
        raise ValueError(f"the {process} process has the variables {list(PROCESSES[process])}; the rule uses "
                         f"{sorted(bad)}")
    for name, v in (("n", n), ("size", size)):
        if isinstance(v, bool) or not isinstance(v, int | np.integer):
            raise ValueError(f"growth rule: {name} must be an integer")
    if not MIN_NODES <= n <= MAX_NODES:
        raise ValueError(f"growth rule: n must be between {MIN_NODES} and {MAX_NODES}")
    if process == "growth" and not 1 <= size < n:
        raise ValueError("growth rule: m must be between 1 and n - 1")
    if process == "edge" and not 1 <= size <= n * (n - 1) // 2:
        raise ValueError("growth rule: the edge count must be between 1 and n(n - 1)/2")


def rule_from_spec(spec: Any) -> GrowthRule:
    """Rebuild a rule from :meth:`GrowthRule.spec` (validated; the tree is parsed by ``from_dict``)."""
    if not isinstance(spec, dict):
        raise ValueError("a growth-rule spec is a mapping")
    process = spec.get("process")
    key = "m" if process == "growth" else "n_edges"
    allowed = {"process", "n", key, "weight", "variables", "seed"}
    if set(spec) - allowed or {"process", "n", key, "weight"} - set(spec):
        raise ValueError(f"a {process} growth-rule spec has the keys {sorted(allowed)}; got {sorted(spec)}")
    if "variables" in spec and list(spec["variables"]) != list(PROCESSES.get(str(process), ())):
        raise ValueError("the spec's variables do not match its process")
    try:
        tree = from_dict(spec["weight"])
    except ExpressionError as e:
        raise ValueError(f"growth rule: {e}") from e
    return GrowthRule(str(process), tree, int(spec["n"]), int(spec[key]))


def _bfs(adj: list[list[int]], source: int, n: int) -> np.ndarray:
    """Distances from ``source`` to nodes 0..n-1, capped at DIST_CAP."""
    d = np.full(n, float(DIST_CAP))
    if source < n:
        d[source] = 0.0
    seen = {source}
    q = deque([(source, 0)])
    while q:
        u, du = q.popleft()
        if du >= DIST_CAP - 1:
            continue
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                if v < n:
                    d[v] = du + 1
                q.append((v, du + 1))
    return d


def _choose(w: np.ndarray, allowed: np.ndarray, rng: np.random.Generator) -> int:
    """Index in ``allowed`` drawn with probability proportional to the sanitised weights ``w``."""
    with np.errstate(over="ignore", invalid="ignore"):
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        total = float(w.sum())
        if total <= 0.0 or not math.isfinite(total):
            # every allowed weight is zero, or they overflow: rescale the largest, else choose uniformly
            top = float(w.max()) if w.size else 0.0
            if top <= 0.0:
                return int(rng.integers(allowed.size))
            w = w / top
            total = float(w.sum())
        cum = np.cumsum(w)
    u = rng.random() * total
    k = int(np.searchsorted(cum, u, side="right"))
    return min(k, allowed.size - 1)


def _weights(rule: GrowthRule, env: dict[str, Any], size: int) -> np.ndarray:
    return np.broadcast_to(evaluate(rule.weight, env), (size,)).astype(np.float64, copy=True)


def simulate(rule: GrowthRule, seed: int, probe: list[dict[str, np.ndarray]] | None = None,
             check: Callable[[], None] | None = None) -> StaticGraph:
    """One seeded graph from ``rule``. With ``probe``, up to :data:`N_PROBE` choice states are recorded.

    A recorded state holds every variable of the process for the allowed choices of one step,
    so another rule can be evaluated on exactly the same choices (:func:`choice_probabilities`).
    """
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]))
    n = rule.n
    adj: list[list[int]] = [[] for _ in range(n)]
    deg = np.zeros(n)
    uses_dist = "dist" in variables(rule.weight)
    total = rule.n_edges
    probe_steps = set()
    if probe is not None:
        prng = np.random.default_rng(np.random.SeedSequence([int(seed), 2]))
        probe_steps = set(prng.choice(total, size=min(N_PROBE, total), replace=False).tolist())
    src: list[int] = []
    dst: list[int] = []
    step = 0

    def link(a: int, b: int) -> None:
        adj[a].append(b)
        adj[b].append(a)
        deg[a] += 1
        deg[b] += 1
        src.append(a)
        dst.append(b)

    if rule.process == "growth":
        m = rule.size
        for k in range(1, n):
            if check is not None and k % 64 == 0:
                check()
            age = (k - np.arange(k)) / k
            for _ in range(min(k, m)):
                allowed = np.setdiff1d(np.arange(k), np.asarray(adj[k], dtype=np.int64), assume_unique=True)
                need_probe = step in probe_steps
                dist = (_bfs(adj, k, k) if adj[k] else np.full(k, float(DIST_CAP))) \
                    if (uses_dist or need_probe) else None
                env: dict[str, Any] = {"deg": deg[allowed], "age": age[allowed]}
                if dist is not None:
                    env["dist"] = dist[allowed]
                if need_probe and probe is not None:
                    probe.append({key: np.asarray(v, float).copy() for key, v in env.items()})
                t = int(allowed[_choose(_weights(rule, env, allowed.size), allowed, rng)])
                link(k, t)
                step += 1
    else:
        all_nodes = np.arange(n)
        while step < total:
            if check is not None and step % 256 == 0:
                check()
            a = int(rng.integers(n))
            if deg[a] >= n - 1:
                continue
            mask = np.ones(n, bool)
            mask[a] = False
            mask[adj[a]] = False
            allowed = all_nodes[mask]
            need_probe = step in probe_steps
            dist = _bfs(adj, a, n) if (uses_dist or need_probe) else None
            env = {"deg_a": float(deg[a]), "deg_b": deg[allowed]}
            if dist is not None:
                env["dist"] = dist[allowed]
            if need_probe and probe is not None:
                probe.append({"deg_a": np.full(allowed.size, float(deg[a])), "deg_b": deg[allowed].copy(),
                              "dist": np.asarray(env["dist"], float).copy()})
            b = int(allowed[_choose(_weights(rule, env, allowed.size), allowed, rng)])
            link(a, b)
            step += 1
    return StaticGraph.from_edges(n, np.asarray(src, np.int64), np.asarray(dst, np.int64), directed=False)


def choice_probabilities(weight: Expr, state: dict[str, np.ndarray]) -> np.ndarray:
    """The normalised choice probabilities of ``weight`` on one recorded state (uniform if all zero)."""
    size = next(iter(state.values())).size
    w = np.broadcast_to(evaluate(weight, state), (size,)).astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        top = float(w.max()) if w.size else 0.0
        if top <= 0.0:
            return np.full(size, 1.0 / size)
        w = w / top
        return np.asarray(w / float(w.sum()), dtype=np.float64)


def mean_total_variation(a: Expr, b: Expr, states: list[dict[str, np.ndarray]]) -> float:
    """Mean total-variation distance between the choices of two rules over recorded states."""
    if not states:
        raise ValueError("no recorded states to compare rules on")
    tv = [0.5 * float(np.abs(choice_probabilities(a, s) - choice_probabilities(b, s)).sum()) for s in states]
    return float(np.mean(tv))


def size_from_graph(process: str, n: int, n_edges: int) -> int:
    """m (growth) or M (edge) for a graph with ``n`` nodes and ``n_edges`` edges."""
    if process == "edge":
        return int(n_edges)
    return int(min(n - 1, max(1, round(n_edges / n))))


__all__ = ["DIST_CAP", "N_PROBE", "PROCESSES", "GrowthRule", "check_rule", "choice_probabilities",
           "growth_edge_count", "mean_total_variation", "rule_from_spec", "simulate", "size_from_graph"]


def describe_spec(spec: dict[str, Any]) -> str:
    """Display text for a growth-rule spec."""
    r = rule_from_spec(spec)
    size = f"m={r.size}" if r.process == "growth" else f"M={r.size}"
    return f"{r.process} process (n={r.n}, {size}), w = {r.infix()}"
