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

from .adaptive import activity_driven
from .multilayer import MultilayerGraph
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
def directed_lattice(width: int, steps: int) -> StaticGraph:
    """Diagonal square lattice with all arcs pointing forward in time.

    ``steps + 1`` rows of ``width`` sites; site j of row t is node ``t * width + j``
    and row 0 is the initial time.  Each site has arcs to two sites of the next
    row: sites j and j + 1 from an even row, j - 1 and j from an odd row (the
    rows of a diagonal lattice are shifted by half a spacing against each other).
    The rows are closed into rings.
    """
    if width < 2 or steps < 1:
        raise ValueError("needs width >= 2 and steps >= 1")
    t, j = np.divmod(np.arange(steps * width), width)
    here = t * width + j
    below = (t + 1) * width
    other = (j + np.where(t % 2 == 0, 1, -1)) % width
    return StaticGraph.from_edges(
        (steps + 1) * width, np.concatenate([here, here]), np.concatenate([below + j, below + other]),
        directed=True, spec=GraphSpec("directed_lattice", {"width": width, "steps": steps}))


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


@_register
def assignment_problem(n: int, max_value: int = 100, seed: int | None = None) -> StaticGraph:
    """A dense assignment problem for the auction algorithm (PM-296): persons
    0..n-1, objects n..2n-1, every person linked to every object, and the weight
    of a link is what the object is worth to the person: a whole number drawn
    uniformly from 1..``max_value``, independently for every pair.

    The layout is a convenience of this library, not taken from a source; whole
    numbers are used because the algorithm's optimality guarantee (Bertsekas
    1988, Proposition 1) is stated for them.
    """
    if n < 1 or max_value < 1:
        raise ValueError("needs at least one person and a largest value of at least 1")
    rng = np.random.default_rng(seed)
    persons = np.repeat(np.arange(n), n)
    objects = n + np.tile(np.arange(n), n)
    values = rng.integers(1, max_value + 1, size=n * n).astype(np.float64)
    return StaticGraph.from_edges(2 * n, persons, objects, values,
                                  spec=GraphSpec("assignment_problem", {"n": n, "max_value": max_value}, seed))


@_register
def power_law_configuration(n: int, gamma: float, k_min: int = 1, giant_only: bool = True,
                            seed: int | None = None) -> StaticGraph:
    """Random simple graph with degrees drawn from P(k) ~ k^-gamma, k_min <= k < n.

    Degrees are sampled independently (the total is made even by redrawing one
    node), then wired at random with self-loops and repeated edges forbidden.
    With ``giant_only`` the largest connected component is returned, relabelled
    0..N'-1, so the graph has fewer than ``n`` nodes.
    """
    rng = np.random.default_rng(seed)
    ks = np.arange(k_min, n)
    pk = ks.astype(float) ** -gamma
    pk /= pk.sum()
    deg = rng.choice(ks, size=n, p=pk)
    while deg.sum() % 2:
        deg[rng.integers(n)] = rng.choice(ks, p=pk)
    g = _seeded(seed, lambda: ig.Graph.Degree_Sequence(deg.tolist(), method="configuration_simple"))
    if giant_only:
        g = g.connected_components().giant()
    spec = GraphSpec("power_law_configuration",
                     {"n": n, "gamma": gamma, "k_min": k_min, "giant_only": giant_only}, seed)
    return _from_igraph(g, spec)


def interdependent(n: int, mean_degree_a: float, mean_degree_b: float | None = None,
                   seed: int | None = None) -> MultilayerGraph:
    """Two independent G(n, m) random graphs, A and B, on the same ``n`` nodes.

    Node ``i`` of A and node ``i`` of B depend on each other.  ``mean_degree_b``
    defaults to ``mean_degree_a``.  Layer B is drawn with ``seed + 1``.
    """
    kb = mean_degree_a if mean_degree_b is None else mean_degree_b
    a = erdos_renyi(n, mean_degree_a, seed)
    b = erdos_renyi(n, kb, None if seed is None else seed + 1)
    spec = GraphSpec("interdependent", {"n": n, "mean_degree_a": mean_degree_a, "mean_degree_b": kb}, seed)
    return MultilayerGraph((a, b), ("A", "B"), spec)


@_register
def directed_random(n: int, mean_degree: float, seed: int | None = None) -> StaticGraph:
    """Directed random graph: each of the n (n - 1) possible directed links is
    present independently with probability ``mean_degree / (n - 1)``, so in- and
    out-degrees are close to Poisson with that mean and a pair of nodes can be
    linked in both directions."""
    if n < 2:
        raise ValueError("a directed random graph needs at least 2 nodes")
    p = mean_degree / (n - 1)
    if not 0.0 <= p <= 1.0:
        raise ValueError("mean_degree must lie between 0 and n - 1")
    rng = np.random.default_rng(seed)
    possible = n * (n - 1)
    m = int(rng.binomial(possible, p))
    # m distinct ordered pairs (u, v), u != v, numbered u * (n - 1) + (v, skipping u)
    code = rng.choice(possible, size=m, replace=False)
    src = code // (n - 1)
    dst = code % (n - 1)
    dst = dst + (dst >= src)
    return StaticGraph.from_edges(n, src, dst, directed=True,
                                  spec=GraphSpec("directed_random", {"n": n, "mean_degree": mean_degree}, seed))


GENERATORS["interdependent"] = interdependent  # type: ignore[assignment]
GENERATORS["activity_driven"] = activity_driven  # type: ignore[assignment]


def from_spec(spec: GraphSpec | dict[str, Any]) -> Any:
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


@_register
def reaction_network(metabolites: int, reactions: int, reversible: float = 0.3,
                     seed: int | None = None) -> StaticGraph:
    """A random two-sided network of metabolites and reactions for the flux
    cascade (PM-278).  Nodes 0..metabolites-1 are metabolites, the rest are
    reaction nodes; an arrow metabolite -> reaction means the reaction consumes
    the metabolite, reaction -> metabolite that it produces it.

    Every reaction consumes one or two metabolites and produces one or two
    others, all drawn uniformly without repetition.  With probability
    ``reversible`` a reaction is reversible: it then takes two consecutive
    reaction nodes, a forward half and a reverse half with every arrow turned
    round.  The layout and the random recipe are conveniences of this library,
    not taken from a source.
    """
    if metabolites < 4 or reactions < 1 or not 0.0 <= reversible <= 1.0:
        raise ValueError("needs at least 4 metabolites, at least 1 reaction and a share of reversible "
                         "reactions between 0 and 1")
    rng = np.random.default_rng(seed)
    src: list[int] = []
    dst: list[int] = []
    node = metabolites
    for _ in range(reactions):
        n_in, n_out = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        chosen = rng.choice(metabolites, size=n_in + n_out, replace=False)
        consumed, produced = chosen[:n_in], chosen[n_in:]
        halves = [(consumed, produced)]
        if rng.random() < reversible:
            halves.append((produced, consumed))
        for used, made in halves:
            src.extend(int(m) for m in used)
            dst.extend([node] * len(used))
            src.extend([node] * len(made))
            dst.extend(int(m) for m in made)
            node += 1
    spec = GraphSpec("reaction_network", {"metabolites": metabolites, "reactions": reactions,
                                          "reversible": reversible}, seed)
    return StaticGraph.from_edges(node, src, dst, directed=True, spec=spec)


@_register
def bank_asset_random(banks: int, assets: int, mean_bank_degree: float,
                      seed: int | None = None) -> StaticGraph:
    """Random two-sided network of banks and the assets they hold (PM-136).

    Nodes 0..banks-1 are banks, the rest are assets; an arrow bank -> asset
    means that the bank holds the asset.  Each of the banks x assets possible
    links is present independently with probability ``mean_bank_degree /
    assets``, so a bank holds ``mean_bank_degree`` assets on average and an
    asset is held by ``mean_bank_degree * banks / assets`` banks on average,
    both close to Poisson (Caccioli, Shrestha, Moore, Farmer, Sec. 3.3).  The
    links carry no weights.
    """
    if banks < 1 or assets < 1:
        raise ValueError("needs at least one bank and one asset")
    p = mean_bank_degree / assets
    if not 0.0 <= p <= 1.0:
        raise ValueError("mean_bank_degree must lie between 0 and the number of assets")
    rng = np.random.default_rng(seed)
    possible = banks * assets
    code = rng.choice(possible, size=int(rng.binomial(possible, p)), replace=False)
    spec = GraphSpec("bank_asset_random", {"banks": banks, "assets": assets,
                                           "mean_bank_degree": mean_bank_degree}, seed)
    return StaticGraph.from_edges(banks + assets, code // assets, banks + code % assets,
                                  directed=True, spec=spec)
