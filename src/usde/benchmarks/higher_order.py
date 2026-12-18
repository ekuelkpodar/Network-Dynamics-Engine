"""Higher-order interaction inference gate (WP-S9, D18).

Data come from :mod:`usde.synthetic` (systems ``higher-order-kuramoto`` and
``simplicial-contagion``; the ground truth, pairwise edges and triangles, is read from the
manifests by the benchmark only). Nodes: :data:`N_NODES`; pairwise graph: Erdős–Rényi with
mean degree 3, seeded; :data:`N_TRIANGLES` triangles drawn uniformly over node triples
(seeded, independent of the pairwise graph: not simplicial). Noise is additive Gaussian, a
stated fraction of each column's standard deviation.

* ``higher-order-kuramoto`` (Skardal–Arenas: ``dtheta_i/dt = omega_i + K1 sum_j A_ij
  sin(theta_j - theta_i) + K2 sum_triangles sin(theta_j + theta_k - 2 theta_i)``, ``K1 = K2 =
  1``, ``omega_i ~ N(0, 1)`` the same in every run): runs from independent uniform phases,
  ``t`` in ``[0, 2]`` with 101 samples; D18 gets both terms and a free constant per node.
* ``simplicial-contagion`` (``dx_i/dt = -mu x_i + beta sum_j A_ij (1 - x_i) x_j + beta2
  sum_triangles (1 - x_i) x_j x_k``, ``mu = beta = 1``, ``beta2 = 2``): runs from independent
  uniform states in ``[0, 1]``, ``t`` in ``[0, 0.6]`` with 61 samples; D18 gets all three terms.

The number of runs and the record length were set on development seeds 100-102 before this
gate: the contagion system settles near its endemic state by ``t = 1``, where ``(1 - x_i)``
is small and the columns carry little information, so its record is short and it needs
many runs (with 12 runs over ``[0, 2]`` the triangles were not found at 1 % noise). They
are properties of the data. D18 runs with its defaults.

* **Triangle cases** (gated): a seed passes when the pairwise edge F1 (undirected) and the
  triangle F1 are both at least :data:`F1_MIN`.
* **Controls** (gated): the same systems without triangles; a seed passes when D18 reports
  ``pairwise-suffices`` and no triangle.
* **Gate (fixed before the run, USDE decision D-29): at least 4 of 5 seeds pass for every
  system and noise level (0 and 1 %), for triangle cases and controls alike.**
* For information, not gated (seeds 0 and 1, no noise): simplicial triangles (the pairwise
  edges of every triangle added), 25 nodes, and D15 on the triangle data (its pairwise
  edge F1).

Run ``python -m usde.benchmarks.higher_order [--quick]`` to print a Markdown table. No
result in the documentation is typed by hand; they come from this module.
"""

from __future__ import annotations

import io
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEEDS = (0, 1, 2, 3, 4)
GATE = 4
NOISE_LEVELS = (0.0, 0.01)
N_NODES = 15
N_TRIANGLES = 8
F1_MIN = 0.9
SYSTEMS: dict[str, dict[str, Any]] = {
    "higher-order-kuramoto": {"runs": 12, "t_end": 2.0, "samples": 101,
                              "options": {"coupling_term": "K1*sin(theta_j - theta_i)",
                                          "triadic_term": "K2*sin(theta_j + theta_k - 2*theta_i)",
                                          "params": {"K1": 1.0, "K2": 1.0}, "node_intercept": True}},
    "simplicial-contagion": {"runs": 120, "t_end": 0.6, "samples": 61,
                             "options": {"coupling_term": "beta*(1 - x_i)*x_j",
                                         "triadic_term": "beta2*(1 - x_i)*x_j*x_k", "node_term": "-mu*x",
                                         "params": {"mu": 1.0, "beta": 1.0, "beta2": 2.0}}},
}
INFO_KINDS = ("simplicial", "25 nodes", "D15 on triangle data")


@dataclass
class Row:
    system: str
    kind: str  # "triangles", "control", or an INFO_KINDS entry
    noise: float
    seed: int
    gated: bool
    n_nodes: int = N_NODES
    true_triangles: int = 0
    found_triangles: int = 0
    f1_edges: float | None = None
    f1_triangles: float | None = None
    delta_bic: float | None = None
    kept: bool | None = None
    passed: bool = False
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None


def f1(found: set[frozenset[str]], truth: set[frozenset[str]]) -> float:
    if not found and not truth:
        return 1.0
    tp = len(found & truth)
    p = tp / len(found) if found else 0.0
    r = tp / len(truth) if truth else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def make_data(system: str, seed: int, noise: float, n_triangles: int, root: Path, n: int = N_NODES,
              simplicial: bool = False) -> tuple[Any, Any]:
    """Store the node series of every run (column ``run``); return (data, manifest of run 0)."""
    from ..datasets import DatasetStore
    from ..schemas import ReaderConfig
    from ..synthetic.generator import (
        GraphRecipe,
        SyntheticSpec,
        TriangleRecipe,
        generate,
        read_manifest,
    )

    cfg = SYSTEMS[system]
    store = DatasetStore(root / "datasets")
    frames: list[pd.DataFrame] = []
    manifest = None
    tag = f"ho-{system[:4]}-s{seed}-z{round(noise * 1000)}-t{n_triangles}-n{n}-{'s' if simplicial else 'i'}"
    graph = GraphRecipe(generator="erdos_renyi", n=n, args={"mean_degree": 3.0}, seed=seed)
    tri = TriangleRecipe(n_triangles=n_triangles, seed=seed, simplicial=simplicial) if n_triangles else None
    for r in range(cfg["runs"]):
        sid = f"{tag}-r{r}"
        params: dict[str, Any] = {}
        if system == "higher-order-kuramoto":
            params = {"omega": np.random.default_rng([seed, 58]).normal(0.0, 1.0, n).tolist()}
        spec = SyntheticSpec(system=system, graph=graph, triangles=tri, noise=noise, seed=1000 * seed + r,
                             params=params, t_end=cfg["t_end"], n_samples=cfg["samples"])
        generate(spec, dataset_id=sid, store=store)
        manifest = manifest or read_manifest(sid, root)  # ground truth: read by the benchmark only
        df = store.load(sid).frame
        assert df is not None
        df.insert(1, "run", r)
        frames.append(df)
    buf = io.StringIO()
    pd.concat(frames, ignore_index=True).to_csv(buf, index=False)
    store.import_bytes(buf.getvalue().encode(), f"{tag}.csv", dataset_id=tag, reader=ReaderConfig(time_column="t"))
    return store.load(tag), manifest


def _config(system: str, seed: int, engine: str = "D18") -> Any:
    from ..schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    opts = {**SYSTEMS[system]["options"], "trajectory_column": "run"}
    task = "higher-order-network"
    if engine == "D15":
        opts = {k: v for k, v in opts.items() if k != "triadic_term"}
        opts["symmetrise"] = True
        task = "network-reconstruction"
    return DiscoveryConfiguration(engine_id=engine, dataset=DatasetRef(dataset_id="bench"),
                                  objective=DiscoveryObjective(task=task, time_column="t"), seed=seed,
                                  time_limit_s=1800.0, options=opts)


def _case(system: str, kind: str, noise: float, seed: int, root: Path) -> Row:
    from ..discovery.base import RunContext
    from ..discovery.network.higher_order import HigherOrderInteractionEngine
    from ..discovery.network.reconstruction import NetworkReconstructionEngine

    n = 25 if kind == "25 nodes" else N_NODES
    n_tri = 0 if kind == "control" else N_TRIANGLES
    row = Row(system=system, kind=kind, noise=noise, seed=seed, gated=kind in ("triangles", "control"), n_nodes=n)
    t0 = time.monotonic()
    try:
        data, man = make_data(system, seed, noise, n_tri, root, n=n, simplicial=kind == "simplicial")
        if kind == "D15 on triangle data":
            res = NetworkReconstructionEngine().run(data, _config(system, seed, "D15"), RunContext())
        else:
            res = HigherOrderInteractionEngine().run(data, _config(system, seed), RunContext())
    except Exception as e:  # a failure is a result: it goes in the table
        row.error = f"{type(e).__name__}: {e}"
        row.seconds = round(time.monotonic() - t0, 2)
        return row
    row.seconds = round(time.monotonic() - t0, 2)
    row.warnings = sorted({w.code for w in res.warnings} - {"inferred-not-observed", "partial-observation"})
    d = res.details
    true_e = {frozenset((str(int(a)), str(int(b)))) for a, b in man.edges or []}
    true_t = {frozenset(str(x) for x in tr) for tr in man.triangles or []}
    found_e = {frozenset((e["source"], e["target"])) for e in d["inferred_edges"]}
    row.true_triangles = len(true_t)
    row.f1_edges = f1(found_e, true_e)
    if kind == "D15 on triangle data":
        return row
    found_t = {frozenset(h["nodes"]) for h in d["inferred_hyperedges"]}
    row.found_triangles = len(found_t)
    row.f1_triangles = f1(found_t, true_t)
    row.delta_bic = d["delta_bic_higher_order"]
    row.kept = bool(d["higher_order_kept"])
    if kind == "control":
        row.passed = not row.kept and not found_t
    else:
        row.passed = row.f1_edges >= F1_MIN and row.f1_triangles >= F1_MIN
    return row


def run(quick: bool = False, progress: Callable[[str], None] = lambda m: None) -> dict[str, Any]:
    seeds = SEEDS[:1] if quick else SEEDS
    noises = NOISE_LEVELS[:1] if quick else NOISE_LEVELS
    rows: list[Row] = []
    with tempfile.TemporaryDirectory(prefix="usde-higher-order-") as tmp:
        root = Path(tmp)
        for system in SYSTEMS:
            for noise in noises:
                for kind in ("triangles", "control"):
                    for seed in seeds:
                        progress(f"higher-order: {system} {kind} noise {noise:g} seed {seed}")
                        rows.append(_case(system, kind, noise, seed, root))
            if not quick:
                for kind in INFO_KINDS:
                    for seed in SEEDS[:2]:
                        progress(f"higher-order: {system} {kind} seed {seed} (information)")
                        rows.append(_case(system, kind, 0.0, seed, root))
    return {"rows": rows}


def summary(res: dict[str, Any]) -> dict[str, Any]:
    rows: list[Row] = res["rows"]
    groups: dict[str, dict[str, int]] = {}
    for r in rows:
        if r.gated:
            g = groups.setdefault(f"{r.system} {r.kind} noise {r.noise:g}", {"passed": 0, "of": 0})
            g["passed"] += int(r.passed)
            g["of"] += 1
    full = len(groups) == len(SYSTEMS) * len(NOISE_LEVELS) * 2 and all(g["of"] == len(SEEDS) for g in groups.values())
    return {"groups": groups, "gate": full and all(g["passed"] >= GATE for g in groups.values()), "quick": not full}


def _num(v: float | None, d: int = 3) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def to_markdown(res: dict[str, Any]) -> str:
    lines = ["| system | case | noise | seed | nodes | true triangles | found | edge F1 | triangle F1 | ΔBIC (order) "
             "| kept | pass | warnings | seconds |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        verdict = ("**pass**" if r.passed else "**fail**") if r.gated else "info"
        kept = "—" if r.kept is None else ("yes" if r.kept else "no")
        found = r.error or (str(r.found_triangles) if r.kind != "D15 on triangle data" else "—")
        lines.append(f"| {r.system} | {r.kind} | {r.noise:g} | {r.seed} | {r.n_nodes} | {r.true_triangles} | "
                     f"{found} | {_num(r.f1_edges)} | {_num(r.f1_triangles)} | "
                     f"{_num(r.delta_bic, 0)} | {kept} | {verdict} | {', '.join(r.warnings)} | {r.seconds:.1f} |")
    s = summary(res)
    lines.append("")
    lines.append("; ".join(f"{k}: {v['passed']} of {v['of']} pass" for k, v in s["groups"].items())
                 + f" (gate: at least {GATE} of {len(SEEDS)} each).")
    lines.append("")
    lines.append("Quick run: the gate is not evaluated." if s["quick"]
                 else f"**Gate: {'passed' if s['gate'] else 'failed'}.**")
    lines.append("")
    lines.append("Edge F1 compares undirected pairwise edges with the true graph (with simplicial triangles the true "
                 "graph includes their edges); triangle F1 compares the triangles found with the true ones.")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    print(to_markdown(run(quick="--quick" in args, progress=lambda m: print(m, file=sys.stderr))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
