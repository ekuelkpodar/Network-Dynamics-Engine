"""Network Builder back end: generator catalogue, upload parsing, statistics, layout."""

from __future__ import annotations

import base64
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..substrates import GENERATORS, StaticGraph, metrics

#: refuse to build graphs beyond this from the web interface
MAX_NODES = 2_000_000
MAX_EDGES = 20_000_000
#: the browser draws at most this many nodes and edges
MAX_DRAW_NODES = 50_000
MAX_DRAW_EDGES = 60_000


def _f(name: str, label: str, kind: str, default: Any, help_: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "label": label, "kind": kind, "default": default, "help": help_, **extra}


_N = _f("n", "Nodes", "int", 10_000, "Number of nodes.", min=2, max=MAX_NODES)

#: what the Network Builder offers; defaults are starting values for the form, chosen by us
GENERATOR_INFO: list[dict[str, Any]] = [
    {"name": "erdos_renyi", "label": "Random graph (Erdős–Rényi)", "seeded": True,
     "summary": "Edges placed uniformly at random. Degrees are close to Poisson.",
     "fields": [_N, _f("mean_degree", "Mean degree", "float", 8.0,
                       "Average number of neighbours per node.", min=0)]},
    {"name": "barabasi_albert", "label": "Scale-free (Barabási–Albert)", "seeded": True,
     "summary": "Grown by preferential attachment. A few hubs, many low-degree nodes.",
     "fields": [_N, _f("m", "Links per new node", "int", 4,
                       "Each new node attaches to this many existing nodes.", min=1)]},
    {"name": "watts_strogatz", "label": "Small world (Watts–Strogatz)", "seeded": True,
     "summary": "A ring with local links, a fraction of them rewired at random.",
     "fields": [_N, _f("k", "Neighbours on the ring", "int", 6,
                       "Each node starts linked to its k nearest neighbours (even).", min=2),
                _f("p", "Rewiring probability", "float", 0.1,
                   "Chance that each link is rewired to a random node.", min=0, max=1)]},
    {"name": "random_regular", "label": "Random regular", "seeded": True,
     "summary": "Every node has exactly the same degree; otherwise random.",
     "fields": [_N, _f("k", "Degree", "int", 4, "Degree of every node (n × k must be even).",
                       min=1)]},
    {"name": "power_law_configuration", "label": "Scale-free (random, power-law degrees)", "seeded": True,
     "summary": "Degrees drawn from a power law and wired at random, with no self-loops or repeated "
                "links. With the largest connected part kept, the result has fewer nodes than asked for.",
     "fields": [_f("n", "Nodes drawn", "int", 30_000, "Number of nodes before any are dropped.",
                   min=10, max=MAX_NODES),
                _f("gamma", "Degree exponent γ", "float", 3.0,
                   "Degrees follow P(k) ∝ k^−γ. Smaller values mean bigger hubs.", min=1.5, max=10),
                _f("k_min", "Smallest degree", "int", 1, "No node has fewer links than this.", min=1),
                _f("giant_only", "Keep only the largest connected part", "bool", True,
                   "Drop everything not connected to the largest part.")]},
    {"name": "interdependent", "label": "Two interdependent random graphs", "seeded": True,
     "summary": "Two random graphs, A and B, on the same nodes. Node i in A and node i in B depend "
                "on each other. Layer A is the one drawn.",
     "fields": [_N, _f("mean_degree_a", "Mean degree of A", "float", 4.0,
                       "Average number of neighbours per node in network A.", min=0),
                _f("mean_degree_b", "Mean degree of B", "float", 4.0,
                   "Average number of neighbours per node in network B.", min=0)]},
    {"name": "activity_driven", "label": "Activity-driven network (changes during a run)", "seeded": True,
     "summary": "No permanent links. In every time step each node becomes active with its own "
                "probability (its activity) and contacts a few others for that step only; the model "
                "decides whom. Only the nodes are drawn. The starting values are those of Baumann et "
                "al. (2020).",
     "fields": [_f("n", "Nodes", "int", 1000, "Number of nodes. The cost of a run grows with the square of "
                   "this number.", min=2, max=5000),
                _f("m", "Contacts per activation", "int", 10,
                   "An active node contacts this many others in a step.", min=1),
                _f("gamma", "Activity exponent γ", "float", 2.1,
                   "Activities follow a power law F(a) ∝ a^−γ. Larger values mean fewer very active nodes.",
                   min=0, max=10),
                _f("epsilon", "Smallest activity ε", "float", 0.01,
                   "Activities lie between this value and 1.", min=1e-6, max=0.999999)]},
    {"name": "gatherings", "label": "Gatherings (groups of mixed sizes)", "seeded": True,
     "summary": "A network of groups: every node sits in exactly one group. Links are drawn "
                "between nodes of the same group.",
     "fields": [_f("n", "Nodes", "int", 12_000, "Number of nodes.", min=2, max=MAX_NODES),
                _f("shares", "Share of nodes by group size", "json", [0.2, 0.2, 0.2, 0.2, 0.1, 0.1],
                   "List: the fraction of nodes in groups of 1, of 2, of 3, ... members. Must sum "
                   "to 1. The starting values are the first example of Galam (2002), Fig. 1.")]},
    {"name": "equal_groups", "label": "Groups of equal size", "seeded": True,
     "summary": "A network of groups: every node sits in exactly one group and all groups have "
                "the same number of members.",
     "fields": [_f("n", "Nodes", "int", 12_000, "Number of nodes (a multiple of the group size).",
                   min=2, max=MAX_NODES),
                _f("size", "Group size", "int", 3, "Members per group.", min=1)]},
    {"name": "random_groups", "label": "Random overlapping groups", "seeded": True,
     "summary": "Groups of a fixed size whose members are picked at random, so a node can be in "
                "several groups or in none.",
     "fields": [_N, _f("n_groups", "Groups", "int", 5000, "Number of groups.", min=0),
                _f("size", "Group size", "int", 3, "Members per group.", min=1)]},
    {"name": "stochastic_block_model", "label": "Communities (block model)", "seeded": True,
     "summary": "Groups of nodes with dense links inside groups and sparse links between them.",
     "fields": [_f("sizes", "Group sizes", "json", [2500, 2500, 2500, 2500],
                   "List of group sizes, e.g. [500, 500]."),
                _f("p", "Link probabilities", "json",
                   [[0.003, 0.0002, 0.0002, 0.0002], [0.0002, 0.003, 0.0002, 0.0002],
                    [0.0002, 0.0002, 0.003, 0.0002], [0.0002, 0.0002, 0.0002, 0.003]],
                   "Square matrix: entry [a][b] is the link probability between groups a and b.")]},
    {"name": "lattice", "label": "Lattice", "seeded": False,
     "summary": "Regular grid. Each node is linked to its nearest neighbours.",
     "fields": [_f("shape", "Side lengths", "json", [100, 100],
                   "List of side lengths, e.g. [100, 100] for a square grid."),
                _f("periodic", "Wrap around edges", "bool", True,
                   "Join opposite edges so that no node is on a boundary.")]},
    {"name": "directed_lattice", "label": "Directed lattice (space and time)", "seeded": False,
     "summary": "For directed percolation. Rows of sites; every site has two arrows to its two "
                "nearest sites in the next row, so the rows are successive time steps. Row 0 is "
                "nodes 0 to width − 1. The rows are closed into rings.",
     "fields": [_f("width", "Sites per row", "int", 201, "Number of sites in each row.", min=2),
                _f("steps", "Time steps", "int", 100, "Number of rows after the first.", min=1)]},
    {"name": "ring", "label": "Ring", "seeded": False, "summary": "A single cycle.",
     "fields": [_f("n", "Nodes", "int", 200, "Number of nodes.", min=3, max=MAX_NODES)]},
    {"name": "path", "label": "Path", "seeded": False, "summary": "A line of nodes.",
     "fields": [_f("n", "Nodes", "int", 200, "Number of nodes.", min=2, max=MAX_NODES)]},
    {"name": "assignment_problem", "label": "Assignment problem (persons and objects)", "seeded": True,
     "summary": "For the auction algorithm. The first half of the nodes are persons, the second half "
                "objects; every person is linked to every object and the weight of the link is what "
                "the object is worth to that person, a random whole number.",
     "fields": [_f("n", "Persons", "int", 30, "Number of persons; there are as many objects, so the "
                   "network has twice this many nodes.", min=1, max=1000),
                _f("max_value", "Largest value", "int", 100,
                   "Values are whole numbers from 1 to this number.", min=1)]},
    {"name": "complete", "label": "Complete graph", "seeded": False,
     "summary": "Every pair of nodes is linked: the fully mixed limit.",
     "fields": [_f("n", "Nodes", "int", 300, "Number of nodes.", min=2, max=5000)]},
    {"name": "star", "label": "Star", "seeded": False, "summary": "One hub linked to all others.",
     "fields": [_f("n", "Nodes", "int", 200, "Number of nodes.", min=2, max=MAX_NODES)]},
    {"name": "directed_random", "label": "Directed random graph", "seeded": True,
     "summary": "Every possible one-way link is present independently with the same probability, "
                "so two nodes can be linked in one direction, in both or not at all. In- and "
                "out-degrees are close to Poisson. The starting values are the benchmark of Gai "
                "and Kapadia (2010): 1,000 banks, where a link from u to v means that u owes v.",
     "fields": [_f("n", "Nodes", "int", 1000, "Number of nodes.", min=2, max=MAX_NODES),
                _f("mean_degree", "Mean degree", "float", 3.0,
                   "Average number of links leaving a node (and, equally, arriving at one).", min=0)]},
]
GENERATOR_INFO.append(
    {"name": "reaction_network", "label": "Reaction network (metabolites and reactions)", "seeded": True,
     "summary": "For the flux cascade. The first nodes are metabolites, the rest reactions; an arrow "
                "from a metabolite to a reaction means the reaction consumes it, an arrow from a "
                "reaction to a metabolite that it produces it. Every reaction consumes one or two "
                "random metabolites and produces one or two others. A reversible reaction takes two "
                "nodes, one per direction.",
     "fields": [_f("metabolites", "Metabolites", "int", 150, "Number of metabolite nodes (numbered "
                   "from 0).", min=4, max=20000),
                _f("reactions", "Reactions", "int", 200, "Number of reactions.", min=1, max=20000),
                _f("reversible", "Share reversible", "float", 0.3,
                   "Probability that a reaction is reversible.", min=0, max=1)]})
GENERATOR_INFO.append(
    {"name": "bank_asset_random", "label": "Banks and assets (random holdings)", "seeded": True,
     "summary": "For contagion through overlapping portfolios. The first nodes are banks, the rest "
                "assets; an arrow from a bank to an asset means the bank holds it. Every possible "
                "holding is present with the same probability, as in Caccioli et al. (2014).",
     "fields": [_f("banks", "Banks", "int", 1000, "Number of bank nodes (numbered from 0).",
                   min=1, max=1000000),
                _f("assets", "Assets", "int", 1000, "Number of asset nodes.", min=1, max=1000000),
                _f("mean_bank_degree", "Assets per bank", "float", 4.0,
                   "Average number of assets a bank holds.", min=0)]})
_INFO = {g["name"]: g for g in GENERATOR_INFO}
assert set(_INFO) == set(GENERATORS)


def b64(a: NDArray[Any], dtype: str) -> dict[str, Any]:
    """A typed array for JSON transport (little-endian)."""
    arr = np.ascontiguousarray(a, dtype=np.dtype(dtype).newbyteorder("<"))
    return {"dtype": dtype, "n": int(arr.size), "b64": base64.b64encode(arr.tobytes()).decode()}


def build(generator: str, args: dict[str, Any], seed: int | None) -> Any:
    if generator not in _INFO:
        raise ValueError(f"unknown generator {generator!r}")
    info = _INFO[generator]
    known = {f["name"] for f in info["fields"]}
    unknown = set(args) - known
    if unknown:
        raise ValueError(f"unknown argument(s) for {generator}: {sorted(unknown)}")
    missing = known - set(args)
    if missing:
        raise ValueError(f"missing argument(s) for {generator}: {sorted(missing)}")
    n = args.get("n")
    if generator == "stochastic_block_model":
        n = int(np.sum(args["sizes"]))
    elif generator == "lattice":
        n = int(np.prod(args["shape"]))
    elif generator == "directed_lattice":
        n = (int(args["steps"]) + 1) * int(args["width"])
    elif generator == "reaction_network":
        n = int(args["metabolites"]) + 2 * int(args["reactions"])
    elif generator == "bank_asset_random":
        n = int(args["banks"]) + int(args["assets"])
        if int(args["banks"]) * float(args["mean_bank_degree"]) > MAX_EDGES:
            raise ValueError(f"too many edges (limit {MAX_EDGES:,})")
    if n is None or n < 1 or n > MAX_NODES:
        raise ValueError(f"number of nodes must be between 1 and {MAX_NODES:,}")
    if generator == "complete" and n > 5000:
        raise ValueError("a complete graph is limited to 5,000 nodes here")
    if generator == "interdependent" and n * max(float(args["mean_degree_a"]),
                                                float(args["mean_degree_b"])) / 2 > MAX_EDGES:
        raise ValueError(f"too many edges (limit {MAX_EDGES:,})")
    if generator == "activity_driven" and n > 5000:
        raise ValueError("an activity-driven network is limited to 5,000 nodes here")
    if generator == "directed_random" and n * float(args["mean_degree"]) > MAX_EDGES:
        raise ValueError(f"too many edges (limit {MAX_EDGES:,})")
    if generator == "erdos_renyi" and n * float(args["mean_degree"]) / 2 > MAX_EDGES:
        raise ValueError(f"too many edges (limit {MAX_EDGES:,})")
    pairs = 0.0  # links drawn between nodes that share a group
    if generator == "gatherings":
        pairs = n * (len(args["shares"]) - 1) / 2
    elif generator == "equal_groups":
        pairs = n * (int(args["size"]) - 1) / 2
    elif generator == "random_groups":
        pairs = int(args["n_groups"]) * int(args["size"]) * (int(args["size"]) - 1) / 2
    if pairs > MAX_EDGES:
        raise ValueError(f"too many pairs of nodes sharing a group (limit {MAX_EDGES:,})")
    kwargs = dict(args)
    if info["seeded"]:
        kwargs["seed"] = 0 if seed is None else seed
    return GENERATORS[generator](**kwargs)


def parse_edgelist(text: str, directed: bool, weighted: bool) -> tuple[StaticGraph, list[str]]:
    """Parse ``source target [weight]`` lines.  Lines starting with ``#`` or
    ``%`` and blank lines are skipped.

    Node names may be any tokens.  If they are exactly the whole numbers 0 to
    N-1, each node keeps its own number (so that parameters given per node, or
    as lists of node numbers, refer to the numbers in the file); otherwise the
    nodes are numbered in order of first appearance."""
    ids: dict[str, int] = {}
    src: list[int] = []
    dst: list[int] = []
    wts: list[float] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line[0] in "#%":
            continue
        parts = line.replace(",", " ").replace(";", " ").split()
        if len(parts) < 2:
            raise ValueError(f"line {lineno}: expected 'source target', got {raw!r}")
        if weighted:
            if len(parts) < 3:
                raise ValueError(f"line {lineno}: no weight column")
            try:
                wts.append(float(parts[2]))
            except ValueError:
                raise ValueError(f"line {lineno}: weight {parts[2]!r} is not a number") from None
        for tok, out in ((parts[0], src), (parts[1], dst)):
            if tok not in ids:
                ids[tok] = len(ids)
            out.append(ids[tok])
        if len(ids) > MAX_NODES or len(src) > MAX_EDGES:
            raise ValueError("graph too large")
    if not src:
        raise ValueError("no edges found")
    names = list(ids)
    if all(t.isascii() and t.isdigit() and str(int(t)) == t for t in names) and \
            sorted(int(t) for t in names) == list(range(len(names))):
        own = np.array([int(t) for t in names], dtype=np.int64)
        src, dst = own[src].tolist(), own[dst].tolist()
        names = [str(i) for i in range(len(names))]
    g = StaticGraph.from_edges(len(ids), src, dst, wts if weighted else None, directed=directed)
    return g, names


def stats(g: StaticGraph) -> dict[str, Any]:
    """Summary numbers and the degree distribution."""
    out: dict[str, Any] = metrics.summary(g) if g.n_edges <= 5_000_000 else {
        "n_nodes": g.n_nodes, "n_edges": g.n_edges, "directed": g.directed,
        "weighted": g.weights is not None,
        "mean_degree": float(g.out_degree.mean()),
        "max_degree": int(g.out_degree.max()),
    }
    k, pk = metrics.degree_distribution(g)
    out["degree_distribution"] = {"k": k.tolist(), "p": pk.tolist()}
    out["isolated_nodes"] = int(np.count_nonzero((g.out_degree == 0) & (g.in_degree == 0)))
    out["fingerprint"] = g.fingerprint()
    out["drawable"] = g.n_nodes <= MAX_DRAW_NODES
    return out


def layout(g: StaticGraph) -> dict[str, Any]:
    """Node positions and a drawable set of edges.

    Rings, paths, stars and 2-D lattices get their natural layout; everything
    else a force-directed layout (igraph Fruchterman-Reingold, grid variant
    for large graphs).  Positions are for display only.
    """
    import random

    import igraph as ig

    n = g.n_nodes
    if n > MAX_DRAW_NODES:
        raise ValueError(f"networks above {MAX_DRAW_NODES:,} nodes are not drawn")
    src = np.repeat(np.arange(n, dtype=np.int64), np.diff(g.indptr))
    dst = g.indices.astype(np.int64)
    if not g.directed:
        keep = src < dst
        src, dst = src[keep], dst[keep]
    gen = g.spec.generator if g.spec is not None else ""
    args = g.spec.args if g.spec is not None else {}
    if gen in ("ring", "watts_strogatz"):
        a = 2 * np.pi * np.arange(n) / n
        xy = np.stack([np.cos(a), np.sin(a)], axis=1)
    elif gen == "path":
        xy = np.stack([np.linspace(-1, 1, n), np.zeros(n)], axis=1)
    elif gen == "lattice" and len(args.get("shape", [])) == 2:
        cols = int(args["shape"][1])
        idx = np.arange(n)
        xy = np.stack([(idx % cols).astype(float), (idx // cols).astype(float)], axis=1)
    else:
        graph = ig.Graph(n=n, edges=np.stack([src, dst], axis=1).tolist(), directed=False)
        ig.set_random_number_generator(random.Random(0))
        try:
            lay = graph.layout_fruchterman_reingold(niter=300 if n <= 2000 else 80,
                                                    grid=n > 2000)
        finally:
            ig.set_random_number_generator(random)
        xy = np.asarray(lay.coords, dtype=np.float64).reshape(n, 2)
    # Centre and scale on the largest connected part, so that small detached parts (which a
    # force layout flings far away) do not shrink it to a dot; they are pulled in to the rim.
    from scipy.sparse.csgraph import connected_components

    _, labels = connected_components(g.to_scipy(), directed=False)
    main = labels == np.bincount(labels).argmax()
    xy = xy - np.median(xy[main], axis=0)
    radius = np.hypot(xy[:, 0], xy[:, 1])
    scale = float(np.percentile(radius[main], 99)) or float(radius.max()) or 1.0
    xy = xy / scale
    radius = radius / scale
    far = radius > 1.15
    xy[far] *= (1.15 / radius[far])[:, None]
    xy = xy / 1.15
    total = int(src.size)
    if total > MAX_DRAW_EDGES:
        pick = np.random.default_rng(0).choice(total, MAX_DRAW_EDGES, replace=False)
        pick.sort()
        src, dst = src[pick], dst[pick]
    return {
        "n": n, "x": b64(xy[:, 0], "float32"), "y": b64(xy[:, 1], "float32"),
        "degree": b64(g.out_degree, "int32"),
        "edges": b64(np.stack([src, dst], axis=1).ravel(), "int32"),
        "edges_total": total, "edges_shown": int(src.size),
    }
