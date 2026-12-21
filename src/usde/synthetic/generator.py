"""Synthetic datasets with known answers.

A synthetic dataset is simulated from a USDE reference system or a UNDE model, then
degraded in stated ways: measurement noise (additive or multiplicative, as a fraction
of each column's standard deviation), irregular sampling, missing values and partial
observation (states left out). The data go into the :class:`~usde.datasets.DatasetStore`
as CSV bytes like any upload. The **ground truth** (system, equations, parameters,
initial values, the clean trajectory's hash, the graph) goes into a separate manifest
under ``<data root>/synthetic/manifests/``, which no discovery engine reads (a test
checks this).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from .. import storage
from ..schemas import Record, utcnow
from ..simulation.ode import Trajectory

FloatArray = NDArray[np.float64]

#: network systems with three-body terms (D18 benchmarks); see :data:`HIGHER_ORDER`
HIGHER_ORDER_SYSTEMS = ("higher-order-kuramoto", "simplicial-contagion")
UNDE_SYSTEMS = ("unde-gompertz", "unde-lorenz96", "unde-kuramoto", "unde-sir", "unde-seir", "unde-sirs")
GRAPH_GENERATORS = ("ring", "complete", "erdos_renyi", "barabasi_albert", "watts_strogatz", "random_regular")


class GraphRecipe(Record):
    """A UNDE graph generator call: ``unde.graphs.<generator>(n, **args, seed=seed)``."""

    generator: Literal["ring", "complete", "erdos_renyi", "barabasi_albert", "watts_strogatz", "random_regular"]
    n: int = Field(ge=2, le=100_000)
    args: dict[str, float] = Field(default_factory=dict)
    seed: int = 0


class GraphSwitch(Record):
    """From time ``t`` on, the network system runs on the graph of ``graph`` (temporal networks, D17)."""

    t: float = Field(gt=0.0)
    graph: GraphRecipe


class TriangleRecipe(Record):
    """``n_triangles`` distinct node triples drawn uniformly at random (seeded) for three-body terms.

    With ``simplicial`` the three pairwise edges of every triangle are added to the graph
    (a random simplicial complex); without, triangles and pairwise edges are independent.
    """

    n_triangles: int = Field(ge=0, le=100_000)
    seed: int = 0
    simplicial: bool = False


class HideRecipe(Record):
    """Leave ``n_hidden`` nodes of a network system out of the data (hidden nodes, D20 benchmarks).

    The full network is simulated; the hidden nodes' columns are then dropped. They are
    drawn uniformly at random (seeded) among nodes with degree at least ``min_degree``, no
    two of them adjacent.
    """

    n_hidden: int = Field(ge=0, le=1000)
    min_degree: int = Field(1, ge=0)
    seed: int = 0
    #: explicit node indices instead of a random draw
    nodes: list[int] | None = None


#: equations of the higher-order network systems (node term f, pairwise g, triadic h) and default parameters
HIGHER_ORDER: dict[str, dict[str, Any]] = {
    "higher-order-kuramoto": {"state": "theta", "node": "omega", "pair": "K1*sin(theta_j - theta_i)",
                              "triad": "K2*sin(theta_j + theta_k - 2*theta_i)", "params": {"K1": 1.0, "K2": 1.0},
                              "source": "Skardal & Arenas (2019) higher-order Kuramoto"},
    "simplicial-contagion": {"state": "x", "node": "-mu*x", "pair": "beta*(1 - x_i)*x_j",
                             "triad": "beta2*(1 - x_i)*x_j*x_k", "params": {"mu": 1.0, "beta": 1.0, "beta2": 2.0},
                             "source": "deterministic mean-field simplicial contagion (Iacopini et al. 2019 style)"},
}


class SyntheticSpec(Record):
    system: str
    params: dict[str, Any] = Field(default_factory=dict)
    y0: dict[str, Any] | None = None
    t_end: float | None = None
    n_samples: int = Field(201, ge=5, le=1_000_000)
    noise: float = Field(0.0, ge=0.0, le=10.0)
    noise_kind: Literal["additive", "multiplicative"] = "additive"
    irregular: bool = False
    missing: float = Field(0.0, ge=0.0, lt=1.0)
    observe: list[str] | None = None
    graph: GraphRecipe | None = None
    #: graph switches of a network system, in increasing time; the state carries over each switch
    switches: list[GraphSwitch] = Field(default_factory=list)
    #: three-body terms of a higher-order system (HIGHER_ORDER_SYSTEMS); none: pairwise only
    triangles: TriangleRecipe | None = None
    #: nodes of a network system left out of the data (D20); none: every node observed
    hide: HideRecipe | None = None
    seed: int = 0


class Manifest(Record):
    """Ground truth of a synthetic dataset. Never read by discovery engines."""

    dataset_id: str
    dataset_version: str
    created: str
    spec: SyntheticSpec
    source: str
    states: list[str]
    observed: list[str]
    equations: dict[str, Any] = Field(default_factory=dict)
    true_params: dict[str, Any] = Field(default_factory=dict)
    clean_sha256: str
    graph_dataset: str | None = None
    edges: list[list[float]] | None = None
    #: with graph switches: ``{"t_from", "t_to", "edges"}`` per piece (``edges`` above is the first piece's)
    segments: list[dict[str, Any]] | None = None
    #: higher-order systems: the triangles ``[a, b, c]`` (``a < b < c``) of the three-body terms
    triangles: list[list[int]] | None = None
    #: hidden nodes (``spec.hide``): their indices and, per hidden node, its observed neighbours
    hidden: list[int] | None = None
    hidden_neighbours: dict[str, list[int]] | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)


def manifest_dir(root: Path | None = None) -> Path:
    return storage.data_root(root) / "synthetic" / "manifests"


def build_graph(recipe: GraphRecipe) -> Any:
    import unde

    fn = getattr(unde.graphs, recipe.generator)
    if recipe.generator in ("ring", "complete"):
        return fn(recipe.n)
    args = dict(recipe.args)
    if recipe.generator == "barabasi_albert":
        return fn(recipe.n, int(args.get("m", 2)), seed=recipe.seed)
    if recipe.generator == "erdos_renyi":
        return fn(recipe.n, float(args.get("mean_degree", 4.0)), seed=recipe.seed)
    return fn(recipe.n, **{k: (int(v) if float(v).is_integer() else v) for k, v in args.items()}, seed=recipe.seed)


def _times(spec: SyntheticSpec, t_end: float, rng: np.random.Generator) -> FloatArray:
    if not spec.irregular:
        return np.linspace(0.0, t_end, spec.n_samples)
    inner = np.sort(rng.uniform(0.0, t_end, spec.n_samples - 2))
    t = np.concatenate([[0.0], inner, [t_end]])
    # strictly increasing (solve_ivp needs it); duplicates have probability zero but are guarded
    return np.asarray(np.maximum.accumulate(t + np.arange(len(t)) * 1e-12), np.float64)


def edge_list(graph: Any) -> list[list[float]]:
    """The undirected edges ``[a, b]`` (``a < b``) of a UNDE graph."""
    src = np.repeat(np.arange(graph.n_nodes), np.diff(graph.indptr))
    dst = np.asarray(graph.indices)
    mask = src < dst
    out: list[list[float]] = np.column_stack([src[mask], dst[mask]]).astype(float).tolist()
    return out


def _simulate_switching(spec: SyntheticSpec, times: FloatArray | None,
                        rng: np.random.Generator) -> tuple[Trajectory, dict[str, Any], Any]:
    """A network system whose graph switches at ``spec.switches``; the state carries over each switch."""
    from ..reference import systems as ref
    from ..reference import unde_systems as us

    is_ref = spec.system in ref.SYSTEMS and ref.get(spec.system).kind == "network-ode"
    if not is_ref and spec.system != "unde-kuramoto":
        raise ValueError(f"graph switches are supported for network ODEs and unde-kuramoto, not {spec.system!r}")
    if spec.graph is None:
        raise ValueError("graph switches need a first graph (give graph=...)")
    if spec.irregular or times is not None:
        raise ValueError("graph switches need the regular time grid")
    recipes = [spec.graph, *(sw.graph for sw in spec.switches)]
    graphs = [build_graph(r) for r in recipes]
    if any(g.n_nodes != graphs[0].n_nodes for g in graphs):
        raise ValueError("every graph of a switching system needs the same number of nodes")
    t_end = float(spec.t_end or (ref.get(spec.system).t_end if is_ref else 10.0))
    t = np.linspace(0.0, t_end, spec.n_samples)
    dt = t_end / (spec.n_samples - 1)
    cuts: list[int] = []
    for sw in spec.switches:
        k = round(sw.t / dt)
        if abs(k * dt - sw.t) > 1e-9 * max(1.0, t_end) or not 0 < k < spec.n_samples - 1:
            raise ValueError(f"switch time {sw.t} must be an inner point of the time grid (step {dt:g})")
        if cuts and k <= cuts[-1]:
            raise ValueError("switch times must increase")
        cuts.append(k)
    bounds = [0, *cuts, spec.n_samples - 1]
    n = graphs[0].n_nodes
    pieces: list[FloatArray] = []
    if is_ref:
        sysm = ref.get(spec.system)
        y = spec.y0 or {s: rng.normal(0.0, 1.0, n) for s in sysm.states}
        states = tuple(sysm.states)
        params: dict[str, Any] = {**sysm.params, **spec.params}
        eq: dict[str, Any] = {"kind": "network-ode", "node": sysm.node, "coupling": sysm.coupling}
        source = "usde-reference"
    else:
        omega = np.asarray(spec.params.get("omega", rng.normal(0.0, 1.0, n)), np.float64)
        theta = np.asarray((spec.y0 or {}).get("theta", rng.uniform(-np.pi, np.pi, n)), np.float64)
        kc = float(spec.params.get("coupling", 1.0))
        states = ("theta",)
        params = {"K": kc, "omega": omega.tolist()}
        eq = {"kind": "network-ode", "node": {"theta": "omega"}, "coupling": {"theta": "K*sin(theta_j - theta_i)"}}
        source = "unde:PM-058"
    for k, g in enumerate(graphs):
        lo, hi = bounds[k], bounds[k + 1]
        if is_ref:
            tr = ref.simulate(spec.system, t[lo:hi + 1], params=spec.params, y0=y, graph=g)
            if not tr.success:
                return tr, {}, graphs[0]
            y = {s: np.asarray(tr.series[s][-1], np.float64) for s in states}
        else:
            tr = us.kuramoto(g, kc, omega, theta, float(t[hi] - t[lo]), hi - lo + 1)
            theta = np.asarray(tr.series["theta"][-1], np.float64)
        block = np.stack([np.asarray(tr.series[s], np.float64) for s in states], axis=1)  # (rows, states, n)
        pieces.append(block if k == 0 else block[1:])
    arr = np.concatenate(pieces, axis=0)
    clean = Trajectory(t=t, series={s: arr[:, b, :] for b, s in enumerate(states)}, states=states,
                       provenance={"switches": [float(t[c]) for c in cuts], "n_nodes": n,
                                   "method": "piecewise simulation, state carried over each switch"})
    segments = [{"t_from": float(t[bounds[k]]), "t_to": float(t[bounds[k + 1]]), "edges": edge_list(g)}
                for k, g in enumerate(graphs)]
    return clean, {"equations": eq, "params": params, "source": source, "segments": segments}, graphs[0]


def draw_triangles(n: int, recipe: TriangleRecipe) -> list[list[int]]:
    """Distinct sorted node triples, drawn uniformly (seeded)."""
    total = n * (n - 1) * (n - 2) // 6
    if recipe.n_triangles > total:
        raise ValueError(f"{recipe.n_triangles} triangles requested but {n} nodes have only {total}")
    rng = np.random.default_rng([recipe.seed, 3])
    out: set[tuple[int, int, int]] = set()
    while len(out) < recipe.n_triangles:
        a, b, c = sorted(int(v) for v in rng.choice(n, 3, replace=False))
        out.add((a, b, c))
    return [list(tr) for tr in sorted(out)]


def _simulate_higher_order(spec: SyntheticSpec, times: FloatArray | None,
                           rng: np.random.Generator) -> tuple[Trajectory, dict[str, Any], Any]:
    """A network system with pairwise and three-body terms (HIGHER_ORDER) on a graph plus triangles."""
    from ..expressions import parse
    from ..simulation.ode import hyper_network_rhs, integrate

    if spec.graph is None:
        raise ValueError(f"{spec.system} needs a graph (give graph=...)")
    if spec.switches:
        raise ValueError("graph switches are not supported for higher-order systems")
    sysd = HIGHER_ORDER[spec.system]
    graph = build_graph(spec.graph)
    n = int(graph.n_nodes)
    tri = draw_triangles(n, spec.triangles) if spec.triangles is not None else []
    pairs = {(int(a), int(b)) for a, b in edge_list(graph)}
    if spec.triangles is not None and spec.triangles.simplicial:
        for a, b, c in tri:
            pairs |= {(a, b), (a, c), (b, c)}
    und = sorted(pairs)
    edges = [(a, b, 1.0) for a, b in und] + [(b, a, 1.0) for a, b in und]
    triads = [row for a, b, c in tri for row in ((a, b, c, 1.0), (b, a, c, 1.0), (c, a, b, 1.0))]
    st = sysd["state"]
    params: dict[str, Any] = {**sysd["params"], **{k: v for k, v in spec.params.items() if k != "omega"}}
    if spec.system == "higher-order-kuramoto":
        params["omega"] = np.asarray(spec.params.get("omega", rng.normal(0.0, 1.0, n)), np.float64)
        y0 = np.asarray((spec.y0 or {}).get(st, rng.uniform(-np.pi, np.pi, n)), np.float64)
    else:
        y0 = np.asarray((spec.y0 or {}).get(st, rng.uniform(0.0, 1.0, n)), np.float64)
    f = hyper_network_rhs({st: (parse(sysd["node"]), parse(sysd["pair"]), parse(sysd["triad"]))}, (st,), params,
                          n, np.array(edges, np.float64).reshape(-1, 3), np.array(triads, np.float64).reshape(-1, 4))
    t_end = float(spec.t_end or 10.0)
    t = _times(spec, t_end, rng) if times is None else times
    tr = integrate(f, y0, t, (st,), n_nodes=n,
                   provenance={"n_nodes": n, "n_triangles": len(tri), "simplicial": bool(
                       spec.triangles is not None and spec.triangles.simplicial)})
    eq = {"kind": "hyper-network-ode", "node": {st: sysd["node"]}, "coupling": {st: sysd["pair"]},
          "triadic": {st: sysd["triad"]}}
    truth = {"equations": eq, "params": params, "source": sysd["source"], "triangles": tri,
             "edges": [[float(a), float(b)] for a, b in und]}
    return tr, truth, graph


def simulate_clean(spec: SyntheticSpec, times: FloatArray | None,
                   rng: np.random.Generator) -> tuple[Trajectory, dict[str, Any], Any]:
    """The noise-free trajectory, the equations/parameters for the manifest, and the graph (if any)."""
    from ..reference import systems as ref
    from ..reference import unde_systems as us

    if spec.system in HIGHER_ORDER:
        return _simulate_higher_order(spec, times, rng)
    if spec.triangles is not None:
        raise ValueError(f"triangles are only supported for {list(HIGHER_ORDER_SYSTEMS)}")
    if spec.switches:
        return _simulate_switching(spec, times, rng)
    graph = build_graph(spec.graph) if spec.graph is not None else None
    if spec.system in ref.SYSTEMS:
        sysm = ref.get(spec.system)
        if sysm.kind == "network-ode" and graph is None:
            raise ValueError(f"{spec.system} needs a graph (give graph=...)")
        t_end = spec.t_end or sysm.t_end
        t = _times(spec, t_end, rng) if times is None else times
        y0 = spec.y0
        if sysm.kind == "network-ode" and y0 is None:
            assert graph is not None
            y0 = {s: rng.normal(0.0, 1.0, graph.n_nodes) for s in sysm.states}
        tr = ref.simulate(spec.system, t, params=spec.params, y0=y0, graph=graph)
        eq = ({"kind": "ode", "rhs": sysm.rhs} if sysm.kind == "ode"
              else {"kind": "network-ode", "node": sysm.node, "coupling": sysm.coupling})
        return tr, {"equations": eq, "params": {**sysm.params, **spec.params}, "source": "usde-reference"}, graph
    if spec.system == "unde-lorenz96":
        sites = int(spec.params.get("sites", 8))
        forcing = float(spec.params.get("forcing", 8.0))
        if spec.irregular:
            raise ValueError("unde-lorenz96 is sampled on a regular grid only")
        tr = us.lorenz96(sites, forcing, spec.t_end or 10.0, spec.n_samples, seed=spec.seed)
        eq = {"kind": "ode", "rhs": {f"X{j}": f"(X{(j + 1) % sites} - X{(j - 2) % sites})*X{(j - 1) % sites} - X{j} + F"
                                     for j in range(sites)}}
        return tr, {"equations": eq, "params": {"F": forcing, "sites": sites}, "source": "unde:PM-275"}, None
    if spec.system == "unde-gompertz":
        if spec.irregular:
            raise ValueError("unde-gompertz is sampled on UNDE's regular grid only")
        tr = us.gompertz(spec.t_end or 60.0, spec.n_samples, **spec.params)
        return tr, {"equations": {"kind": "ode", "rhs": {"L": "-a*q**age*L"}}, "params": dict(spec.params),
                    "source": "unde:PM-026"}, None
    if spec.system == "unde-kuramoto":
        if graph is None:
            raise ValueError("unde-kuramoto needs a graph")
        if spec.irregular:
            raise ValueError("unde-kuramoto is sampled on a regular grid only")
        n = graph.n_nodes
        omega = np.asarray(spec.params.get("omega", rng.normal(0.0, 1.0, n)), np.float64)
        theta0 = np.asarray((spec.y0 or {}).get("theta", rng.uniform(-np.pi, np.pi, n)), np.float64)
        k = float(spec.params.get("coupling", 1.0))
        tr = us.kuramoto(graph, k, omega, theta0, spec.t_end or 10.0, spec.n_samples)
        return tr, {"equations": {"kind": "network-ode", "node": {"theta": "omega"},
                                  "coupling": {"theta": "K*sin(theta_j - theta_i)"}},
                    "params": {"K": k, "omega": omega.tolist()}, "source": "unde:PM-058"}, graph
    if spec.system in ("unde-sir", "unde-seir", "unde-sirs"):
        model = spec.system.removeprefix("unde-")
        n_nodes = int(spec.params.get("n_nodes", 1000))
        p = {k: float(v) for k, v in spec.params.items() if k not in ("n_nodes", "initial", "realisations")}
        tr = us.epidemic(model, n_nodes, p, initial=int(spec.params.get("initial", 10)), seed=spec.seed,
                         n=int(spec.params.get("realisations", 1)), max_time=spec.t_end or 100.0,
                         n_grid=spec.n_samples)
        return tr, {"equations": {"kind": "stochastic-network", "model": us.EPIDEMIC[model]}, "params": p,
                    "source": f"unde:{us.EPIDEMIC[model]}"}, None
    raise ValueError(f"unknown system {spec.system!r}")


def degrade(clean: Trajectory, spec: SyntheticSpec, rng: np.random.Generator) -> dict[str, FloatArray]:
    """Columns after partial observation, noise and missing values (``t`` is never degraded)."""
    names = [s for s in clean.states]
    cols: dict[str, FloatArray] = {}
    for s in names:
        v = clean.series[s]
        if v.ndim == 1:
            cols[s] = v.copy()
        else:
            for j in range(v.shape[1]):
                cols[f"{s}_{j}"] = v[:, j].copy()
    if spec.observe is not None:
        keep = [c for c in cols if c in spec.observe or c.rsplit("_", 1)[0] in spec.observe]
        if not keep:
            raise ValueError(f"observe={spec.observe} keeps no column of {list(cols)}")
        cols = {c: cols[c] for c in keep}
    for v in cols.values():
        if spec.noise > 0:
            eps = rng.normal(0.0, 1.0, v.shape)
            if spec.noise_kind == "additive":
                v += spec.noise * float(np.nanstd(v)) * eps
            else:
                v *= 1.0 + spec.noise * eps
        if spec.missing > 0:
            v[rng.random(v.shape) < spec.missing] = np.nan
    return cols


def draw_hidden(edges: list[list[float]], n: int, recipe: HideRecipe) -> list[int]:
    """The hidden nodes of :class:`HideRecipe` (sorted)."""
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for e in edges:
        a, b = int(e[0]), int(e[1])
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    if recipe.nodes is not None:
        bad = [i for i in recipe.nodes if not 0 <= i < n]
        if bad:
            raise ValueError(f"hidden nodes {bad} are not nodes of the {n}-node graph")
        return sorted(set(recipe.nodes))
    rng = np.random.default_rng([recipe.seed, 5])
    chosen: list[int] = []
    for i in rng.permutation(n):
        i = int(i)
        if len(adj[i]) >= recipe.min_degree and not adj[i] & set(chosen):
            chosen.append(i)
        if len(chosen) == recipe.n_hidden:
            return sorted(chosen)
    raise ValueError(f"asked for {recipe.n_hidden} non-adjacent hidden nodes of degree >= {recipe.min_degree}; the "
                     f"graph has only {len(chosen)}")


def to_csv(t: FloatArray, cols: dict[str, FloatArray]) -> bytes:
    buf = io.StringIO()
    names = ["t", *cols]
    buf.write(",".join(names) + "\n")
    arr = np.column_stack([t, *cols.values()])
    for row in arr:
        buf.write(",".join("" if not np.isfinite(x) else repr(float(x)) for x in row) + "\n")
    return buf.getvalue().encode()


def generate(spec: SyntheticSpec, *, dataset_id: str, name: str = "", root: Path | None = None,
             store: Any = None) -> tuple[Any, Manifest]:
    """Simulate, degrade, store the data as a dataset and the ground truth as a manifest."""
    from ..datasets import DatasetStore
    from ..schemas import ReaderConfig

    storage.check_id(dataset_id, "dataset id")
    store = store or DatasetStore(storage.data_root(root) / "datasets")
    rng = np.random.default_rng(spec.seed)
    clean, truth, graph = simulate_clean(spec, None, rng)
    if not clean.success:
        raise RuntimeError(f"simulation failed: {clean.message}")
    cols = degrade(clean, spec, rng)
    clean_cols = degrade(clean, spec.model_copy(update={"noise": 0.0, "missing": 0.0, "observe": None}), rng)
    graph_ds = None
    edges = None
    if graph is not None:
        edges = truth.get("edges") or edge_list(graph)
    hidden: list[int] | None = None
    hidden_nb: dict[str, list[int]] | None = None
    if spec.hide is not None:
        if graph is None or edges is None:
            raise ValueError("hidden nodes (spec.hide) are only supported for network systems")
        hidden = draw_hidden(edges, graph.n_nodes, spec.hide)
        hs = set(hidden)
        hidden_nb = {str(h): sorted({int(b) for a, b in edges if int(a) == h and int(b) not in hs}
                                    | {int(a) for a, b in edges if int(b) == h and int(a) not in hs})
                     for h in hidden}

        def keep(c: str) -> bool:
            stem, _, idx = c.rpartition("_")
            return not (stem and idx.isdigit() and int(idx) in hs)

        cols = {c: v for c, v in cols.items() if keep(c)}
        clean_cols = {c: v for c, v in clean_cols.items() if keep(c)}
    data = to_csv(clean.t, cols)
    clean_bytes = to_csv(clean.t, clean_cols)
    if graph is not None and edges is not None:
        edge_bytes = (f"# undirected edge list of {graph.n_nodes} nodes (labels are node indices)\n" + "".join(f"{int(a)},{int(b)}\n" for a, b in edges)).encode()
        gds, _ = store.import_bytes(edge_bytes, f"{dataset_id}-graph.edgelist", name=f"{name or dataset_id} (graph)",
                                    dataset_id=f"{dataset_id}-graph",
                                    provenance={"synthetic": "true",
                                                "generator": spec.graph.model_dump_json() if spec.graph else ""})
        graph_ds = gds.id
    ds, ver = store.import_bytes(data, f"{dataset_id}.csv", name=name or dataset_id, dataset_id=dataset_id,
                                 reader=ReaderConfig(time_column="t"),
                                 provenance={"synthetic": "true", "graph_dataset": graph_ds or "",
                                             "note": "synthetic data; ground truth kept in a separate manifest"})
    man = Manifest(dataset_id=ds.id, dataset_version=ver.version, created=utcnow(), spec=spec,
                   source=str(truth["source"]), states=list(clean.states), observed=list(cols),
                   equations=truth["equations"],
                   true_params={k: (v if np.ndim(v) == 0 else list(np.asarray(v).tolist()))
                                for k, v in truth["params"].items()},
                   clean_sha256=storage.sha256_bytes(clean_bytes), graph_dataset=graph_ds,
                   edges=edges, segments=truth.get("segments"), triangles=truth.get("triangles"),
                   hidden=hidden, hidden_neighbours=hidden_nb, provenance=clean.provenance)
    storage.atomic_write_json(Path(store.root).parent / "synthetic" / "manifests" / f"{ds.id}.json", man)
    return ds, man


def read_manifest(dataset_id: str, root: Path | None = None) -> Manifest:
    """For benchmarks and tests only: the ground truth of a synthetic dataset."""
    storage.check_id(dataset_id, "dataset id")
    return Manifest.model_validate(storage.read_json(manifest_dir(root) / f"{dataset_id}.json"))
