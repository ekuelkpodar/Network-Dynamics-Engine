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


def simulate_clean(spec: SyntheticSpec, times: FloatArray | None,
                   rng: np.random.Generator) -> tuple[Trajectory, dict[str, Any], Any]:
    """The noise-free trajectory, the equations/parameters for the manifest, and the graph (if any)."""
    from ..reference import systems as ref
    from ..reference import unde_systems as us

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
    data = to_csv(clean.t, cols)
    clean_bytes = to_csv(clean.t, degrade(clean, spec.model_copy(update={"noise": 0.0, "missing": 0.0,
                                                                       "observe": None}), rng))
    graph_ds = None
    edges = None
    if graph is not None:
        edges = edge_list(graph)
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
                   edges=edges, segments=truth.get("segments"),
                   provenance=clean.provenance)
    storage.atomic_write_json(Path(store.root).parent / "synthetic" / "manifests" / f"{ds.id}.json", man)
    return ds, man


def read_manifest(dataset_id: str, root: Path | None = None) -> Manifest:
    """For benchmarks and tests only: the ground truth of a synthetic dataset."""
    storage.check_id(dataset_id, "dataset id")
    return Manifest.model_validate(storage.read_json(manifest_dir(root) / f"{dataset_id}.json"))
