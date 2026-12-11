"""Graph generators.  igraph does the work; results are converted to CSR.

Every generator records a :class:`GraphSpec` so the graph can be rebuilt from a
saved run configuration.  igraph draws from the ``random.Random`` instance we
hand it, so a given (generator, arguments, seed, igraph version) is reproducible.
"""

from __future__ import annotations

import random
import threading
from collections.abc import Callable, Sequence
from typing import Any

import igraph as ig
import numpy as np

from .static import GraphSpec, StaticGraph

_LOCK = threading.Lock()
GENERATORS: dict[str, Callable[..., StaticGraph]] = {}


def _register(fn: Callable[..., StaticGraph]) -> Callable[..., StaticGraph]:
    GENERATORS[fn.__name__] = fn
    return fn


def _from_igraph(g: Any, spec: GraphSpec | None) -> StaticGraph:
    edges = np.asarray(g.get_edgelist(), dtype=np.int64).reshape(-1, 2)
    return StaticGraph.from_edges(
        g.vcount(), edges[:, 0], edges[:, 1], directed=g.is_directed(), spec=spec
    )


def _seeded(seed: int | None, build: Callable[[], Any]) -> Any:
    with _LOCK:
        ig.set_random_number_generator(random.Random(seed))
        try:
            return build()
        finally:
            ig.set_random_number_generator(random)


@_register
def erdos_renyi(n: int, mean_degree: float, seed: int | None = None) -> StaticGraph:
    """G(n, m) random graph with m = round(n * mean_degree / 2) edges."""
    m = round(n * mean_degree / 2)
    g = _seeded(seed, lambda: ig.Graph.Erdos_Renyi(n=n, m=m))
    return _from_igraph(g, GraphSpec("erdos_renyi", {"n": n, "mean_degree": mean_degree}, seed))


@_register
def barabasi_albert(n: int, m: int, seed: int | None = None) -> StaticGraph:
    """Preferential attachment: each new node attaches to ``m`` existing nodes."""
    g = _seeded(seed, lambda: ig.Graph.Barabasi(n=n, m=m, directed=False))
    return _from_igraph(g, GraphSpec("barabasi_albert", {"n": n, "m": m}, seed))


@_register
def watts_strogatz(n: int, k: int, p: float, seed: int | None = None) -> StaticGraph:
    """Ring of ``n`` nodes, each linked to ``k`` nearest neighbours, rewired with prob ``p``."""
    if k % 2:
        raise ValueError("k must be even")
    g = _seeded(seed, lambda: ig.Graph.Watts_Strogatz(1, n, k // 2, p))
    return _from_igraph(g, GraphSpec("watts_strogatz", {"n": n, "k": k, "p": p}, seed))


@_register
def random_regular(n: int, k: int, seed: int | None = None) -> StaticGraph:
    """Random simple graph in which every node has degree ``k``."""
    g = _seeded(seed, lambda: ig.Graph.K_Regular(n, k))
    return _from_igraph(g, GraphSpec("random_regular", {"n": n, "k": k}, seed))


@_register
def stochastic_block_model(
    sizes: Sequence[int], p: Sequence[Sequence[float]], seed: int | None = None
) -> StaticGraph:
    """Block model: ``p[a][b]`` is the edge probability between blocks a and b."""
    pm = [list(map(float, row)) for row in p]
    g = _seeded(seed, lambda: ig.Graph.SBM(pref_matrix=pm, block_sizes=list(sizes)))
    spec = GraphSpec("stochastic_block_model", {"sizes": list(sizes), "p": pm}, seed)
    return _from_igraph(g, spec)


@_register
def lattice(shape: Sequence[int], periodic: bool = True) -> StaticGraph:
    """Hypercubic lattice with the given side lengths."""
    g = ig.Graph.Lattice(list(shape), circular=periodic)
    return _from_igraph(g, GraphSpec("lattice", {"shape": list(shape), "periodic": periodic}))


@_register
def ring(n: int) -> StaticGraph:
    """Cycle graph on ``n`` nodes."""
    i = np.arange(n)
    return StaticGraph.from_edges(n, i, (i + 1) % n, spec=GraphSpec("ring", {"n": n}))


@_register
def path(n: int) -> StaticGraph:
    """Path graph on ``n`` nodes."""
    i = np.arange(n - 1)
    return StaticGraph.from_edges(n, i, i + 1, spec=GraphSpec("path", {"n": n}))


@_register
def complete(n: int) -> StaticGraph:
    """Complete graph on ``n`` nodes."""
    i, j = np.triu_indices(n, 1)
    return StaticGraph.from_edges(n, i, j, spec=GraphSpec("complete", {"n": n}))


@_register
def star(n: int) -> StaticGraph:
    """Star: node 0 linked to nodes 1..n-1."""
    j = np.arange(1, n)
    return StaticGraph.from_edges(n, np.zeros(n - 1, dtype=np.int64), j, spec=GraphSpec("star", {"n": n}))


def from_spec(spec: GraphSpec | dict[str, Any]) -> StaticGraph:
    """Rebuild a graph from its recorded specification."""
    if isinstance(spec, dict):
        spec = GraphSpec(spec["generator"], dict(spec.get("args", {})), spec.get("seed"))
    if spec.generator not in GENERATORS:
        raise KeyError(f"unknown generator {spec.generator!r}")
    fn = GENERATORS[spec.generator]
    kwargs = dict(spec.args)
    if spec.seed is not None:
        kwargs["seed"] = spec.seed
    return fn(**kwargs)
