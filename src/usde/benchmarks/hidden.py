"""Hidden-node inference gate (WP-S10, D20).

Data come from :mod:`usde.synthetic` (systems ``graph-diffusion`` and ``unde-kuramoto`` on
an Erdős–Rényi graph of :data:`N_NODES` nodes with mean degree 4, seeded). The full network
is simulated and then :data:`HIDDEN` nodes are left out of the data
(:class:`~usde.synthetic.generator.HideRecipe`: drawn among nodes of degree at least
:data:`MIN_DEGREE`, no two adjacent). The ground truth (the hidden nodes, their observed
neighbours and the full edge list) is read from the manifests by the benchmark only. Noise
is additive Gaussian, a stated fraction of each column's standard deviation.

* ``graph-diffusion`` (``dx_i/dt = sum_j A_ij (x_j - x_i)``): runs from independent uniform
  states; D20 gets the coupling term ``x_j - x_i``.
* ``unde-kuramoto`` (``dtheta_i/dt = omega_i + sum_j A_ij sin(theta_j - theta_i)``, ``omega_i
  ~ N(0, 1)`` the same in every run): runs from independent uniform phases; D20 gets the
  coupling term ``sin(theta_j - theta_i)`` and a free constant per node.

The number of runs, the record length and the sampling (:data:`SYSTEMS`) were set on
development seeds 100-102 before this gate; they are properties of the data. D20 runs with
its defaults. On those seeds the final engine passed 11 of 12 one-hidden-node cases (the
miss: Kuramoto, 1 % noise, one node reported as two sources with the same driven nodes),
12 of 12 controls, and 1 of 12 two-hidden-node cases (two hidden nodes were mostly merged
into one source or their driven nodes mixed); twenty runs instead of ten did not separate
them, and ``pa_null = revised`` separated them but also split single hidden nodes (USDE
decision D-30). The gate below was fixed before that and is run unchanged.

* **Hidden cases** (gated): a seed passes when D20 reports exactly as many sources as there
  are hidden nodes and the driven-node F1 is at least :data:`F1_MIN`: sources are matched
  to hidden nodes one to one so as to maximise the mean F1 between a source's driven nodes
  and the hidden node's observed neighbours.
* **Controls** (gated): the same systems with no hidden node; a seed passes when D20 reports
  no source.
* **Gate (fixed before the run, USDE decision D-30): at least 4 of 5 seeds pass for every
  system, number of hidden nodes (1 and 2) and noise level (0 and 1 %), and for the
  controls of every system and noise level.**
* Every row also counts, for information, the false edges (observed pairs that are not
  linked) and the missed edges (linked observed pairs found in neither direction) in D15's
  reconstruction and in D20's refit.
* For information, not gated (seeds 0 and 1, no noise): two hidden nodes that share an
  observed neighbour (``overlap``), and one hidden node at 5 % noise (``noise 5 %``).

Run ``python -m usde.benchmarks.hidden [--quick]`` to print a Markdown table. No result in
the documentation is typed by hand; they come from this module.
"""

from __future__ import annotations

import io
import itertools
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
HIDDEN = (1, 2)
N_NODES = 20
MEAN_DEGREE = 4.0
MIN_DEGREE = 3
F1_MIN = 0.8
SYSTEMS: dict[str, dict[str, Any]] = {
    "graph-diffusion": {"runs": 10, "t_end": 1.0, "samples": 101,
                        "options": {"coupling_term": "x_j - x_i"}},
    "unde-kuramoto": {"runs": 10, "t_end": 2.0, "samples": 101,
                      "options": {"coupling_term": "sin(theta_j - theta_i)", "node_intercept": True}},
}
INFO_KINDS = ("overlap", "noise 5 %")


@dataclass
class Row:
    system: str
    kind: str  # "hidden", "control", or an INFO_KINDS entry
    n_hidden: int
    noise: float
    seed: int
    gated: bool
    found: int = 0
    f1: float | None = None
    truth: list[list[str]] = field(default_factory=list)
    driven: list[list[str]] = field(default_factory=list)
    false_edges_d15: int | None = None
    false_edges_d20: int | None = None
    proxy_edges: int | None = None
    missed_edges_d15: int | None = None  # true observed links (undirected) found in neither direction
    missed_edges_d20: int | None = None
    passed: bool = False
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None


def f1(found: Sequence[str], truth: Sequence[str]) -> float:
    a, b = set(found), set(truth)
    if not a and not b:
        return 1.0
    tp = len(a & b)
    p = tp / len(a) if a else 0.0
    r = tp / len(b) if b else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def matched_f1(found: list[list[str]], truth: list[list[str]]) -> float:
    """Mean F1 over the hidden nodes under the best one-to-one matching (unmatched hidden nodes score 0)."""
    if not truth:
        return 1.0 if not found else 0.0
    if not found:
        return 0.0
    k = min(len(found), len(truth))
    best = 0.0
    for perm in itertools.permutations(range(len(found)), k):
        for sub in itertools.combinations(range(len(truth)), k):
            score = sum(f1(found[perm[q]], truth[sub[q]]) for q in range(k)) / len(truth)
            best = max(best, score)
    return best


def overlap_nodes(seed: int, n: int = N_NODES) -> list[int]:
    """Two non-adjacent nodes of degree >= MIN_DEGREE that share a neighbour (the first such pair, seeded order)."""
    from ..synthetic.generator import GraphRecipe, build_graph, edge_list

    g = build_graph(GraphRecipe(generator="erdos_renyi", n=n, args={"mean_degree": MEAN_DEGREE}, seed=seed))
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for a, b in edge_list(g):
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))
    order = [int(i) for i in np.random.default_rng([seed, 6]).permutation(n)]
    for a, b in itertools.combinations(order, 2):
        if (len(adj[a]) >= MIN_DEGREE and len(adj[b]) >= MIN_DEGREE and b not in adj[a] and adj[a] & adj[b]
                and len((adj[a] | adj[b]) - {a, b}) > len(adj[a] & adj[b])):
            return sorted([a, b])
    raise ValueError("no overlapping pair of hidden nodes in this graph")


def make_data(system: str, seed: int, noise: float, n_hidden: int, root: Path, nodes: list[int] | None = None
              ) -> tuple[Any, Any, str]:
    """Store the observed node series of every run (column ``run``); return (data, manifest of run 0, id)."""
    from ..datasets import DatasetStore
    from ..schemas import ReaderConfig
    from ..synthetic.generator import (
        GraphRecipe,
        HideRecipe,
        SyntheticSpec,
        generate,
        read_manifest,
    )

    cfg = SYSTEMS[system]
    store = DatasetStore(root / "datasets")
    frames: list[pd.DataFrame] = []
    manifest = None
    tag = (f"hid-{system[:4]}-s{seed}-z{round(noise * 1000)}-h{n_hidden}"
           + ("-" + "-".join(str(v) for v in nodes) if nodes else ""))
    graph = GraphRecipe(generator="erdos_renyi", n=N_NODES, args={"mean_degree": MEAN_DEGREE}, seed=seed)
    hide = (HideRecipe(n_hidden=n_hidden, min_degree=MIN_DEGREE, seed=seed, nodes=nodes)
            if n_hidden or nodes else None)
    for r in range(cfg["runs"]):
        sid = f"{tag}-r{r}"
        params: dict[str, Any] = {}
        if system == "unde-kuramoto":
            params = {"coupling": 1.0,
                      "omega": np.random.default_rng([seed, 58]).normal(0.0, 1.0, N_NODES).tolist()}
        spec = SyntheticSpec(system=system, graph=graph, hide=hide, noise=noise, seed=1000 * seed + r,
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
    return store.load(tag), manifest, tag


def _config(system: str, seed: int, dataset_id: str) -> Any:
    from ..schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    opts = {**SYSTEMS[system]["options"], "trajectory_column": "run"}
    return DiscoveryConfiguration(engine_id="D20", dataset=DatasetRef(dataset_id=dataset_id),
                                  objective=DiscoveryObjective(task="hidden-node", time_column="t"), seed=seed,
                                  time_limit_s=3600.0, options=opts)


def _false_edges(edges: list[dict[str, Any]], truth: set[frozenset[str]]) -> int:
    return sum(1 for e in edges if frozenset((e["source"], e["target"])) not in truth)


def _case(system: str, kind: str, n_hidden: int, noise: float, seed: int, gated: bool) -> Row:
    from ..discovery.base import RunContext
    from ..discovery.network.hidden import HiddenNodeEngine

    row = Row(system=system, kind=kind, n_hidden=n_hidden, noise=noise, seed=seed, gated=gated)
    t0 = time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as td:
            nodes = overlap_nodes(seed) if kind == "overlap" else None
            data, man, tag = make_data(system, seed, noise, n_hidden, Path(td), nodes)
            res = HiddenNodeEngine().run(data, _config(system, seed, tag), RunContext())
        d = res.details
        truth_nb = man.hidden_neighbours or {}
        row.truth = [[str(v) for v in truth_nb[h]] for h in sorted(truth_nb, key=int)]
        row.driven = [list(s["driven_nodes"]) for s in d["hidden_sources"]]
        row.found = len(row.driven)
        row.f1 = matched_f1(row.driven, row.truth)
        hidden = {str(h) for h in (man.hidden or [])}
        true_pairs = {frozenset((str(int(a)), str(int(b)))) for a, b in (man.edges or [])}
        observed_true = {p for p in true_pairs if not p & hidden}
        row.false_edges_d20 = _false_edges(d["inferred_edges"], observed_true)
        row.false_edges_d15 = sum(1 for a, b in d["d15_edges"] if frozenset((a, b)) not in observed_true)
        row.proxy_edges = int(d["n_proxy_edges"])
        found15 = {frozenset((a, b)) for a, b in d["d15_edges"]}
        found20 = {frozenset((e["source"], e["target"])) for e in d["inferred_edges"]}
        row.missed_edges_d15 = len(observed_true - found15)
        row.missed_edges_d20 = len(observed_true - found20)
        row.warnings = [w.code for w in res.warnings]
        if kind == "control":
            row.passed = row.found == 0
        else:
            row.passed = row.found == len(row.truth) and row.f1 >= F1_MIN
    except Exception as e:  # recorded in the table, never hidden
        row.error = f"{type(e).__name__}: {e}"
    row.seconds = round(time.monotonic() - t0, 1)
    return row


def _case_job(job: tuple[str, str, int, float, int, bool]) -> Row:
    return _case(*job)


def run(quick: bool = False, progress: Callable[[str], None] | None = None, jobs: int = 1) -> list[Row]:
    """The grid of the module docstring; ``quick``: seed 0, no noise, one hidden node, and the controls.

    ``jobs`` worker processes run cases side by side (each case is seeded and single-threaded,
    so the rows do not depend on it)."""
    say = progress or (lambda m: None)
    grid: list[tuple[str, str, int, float, int, bool]] = []
    seeds = (0,) if quick else SEEDS
    levels = (0.0,) if quick else NOISE_LEVELS
    hidden = (1,) if quick else HIDDEN
    for system in SYSTEMS:
        for z in levels:
            for h in hidden:
                grid += [(system, "hidden", h, z, s, True) for s in seeds]
            grid += [(system, "control", 0, z, s, True) for s in seeds]
        if not quick:
            grid += [(system, "overlap", 2, 0.0, s, False) for s in (0, 1)]
            grid += [(system, "noise 5 %", 1, 0.05, s, False) for s in (0, 1)]

    def report(k: int, job: tuple[str, str, int, float, int, bool], row: Row) -> None:
        say(f"[{k + 1}/{len(grid)}] {job[0]} {job[1]} h={job[2]} noise={job[3]} seed={job[4]}: "
            f"{'pass' if row.passed else 'FAIL'} found={row.found} f1={row.f1} ({row.seconds}s)"
            + (f" error {row.error}" if row.error else ""))

    rows: list[Row] = []
    if jobs <= 1:
        for k, job in enumerate(grid):
            rows.append(_case(*job))
            report(k, job, rows[-1])
        return rows
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    from ..inference.likelihood_free.abc import single_threaded_children

    with single_threaded_children(), ProcessPoolExecutor(max_workers=jobs,
                                                         mp_context=multiprocessing.get_context("spawn")) as ex:
        for k, (job, row) in enumerate(zip(grid, ex.map(_case_job, grid), strict=True)):
            rows.append(row)
            report(k, job, row)
    return rows


def summary(rows: list[Row]) -> dict[str, Any]:
    groups: dict[tuple[str, str, int, float], list[Row]] = {}
    for r in rows:
        if r.gated:
            groups.setdefault((r.system, r.kind, r.n_hidden, r.noise), []).append(r)
    table = {f"{s} {k} h={h} noise={z:g}": sum(r.passed for r in g) for (s, k, h, z), g in sorted(groups.items())}
    full = all(len(g) == len(SEEDS) for g in groups.values())
    gate = full and bool(groups) and all(sum(r.passed for r in g) >= GATE for g in groups.values())
    return {"groups": table, "gate_passed": gate, "complete": full}


def _fmt(v: float | None, nd: int = 2) -> str:
    return "" if v is None else f"{v:.{nd}f}"


def to_markdown(rows: list[Row]) -> str:
    s = summary(rows)
    out = ["| system | kind | hidden | noise | seed | sources | driven-node F1 | false edges D15 | false edges D20 "
           "| missed edges D15 | missed edges D20 | proxies | pass | warnings | s |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        warn = ", ".join(w for w in r.warnings if w not in ("inferred-not-observed", "merged-sources"))
        out.append(f"| {r.system} | {r.kind}{'' if r.gated else ' (info)'} | {r.n_hidden} | {r.noise:g} | {r.seed} "
                   f"| {r.found} | {_fmt(r.f1)} | {'' if r.false_edges_d15 is None else r.false_edges_d15} "
                   f"| {'' if r.false_edges_d20 is None else r.false_edges_d20} "
                   f"| {'' if r.missed_edges_d15 is None else r.missed_edges_d15} "
                   f"| {'' if r.missed_edges_d20 is None else r.missed_edges_d20} "
                   f"| {'' if r.proxy_edges is None else r.proxy_edges} | {'yes' if r.passed else 'no'} "
                   f"| {r.error or warn} | {r.seconds:g} |")
    out.append("")
    out.append("Seeds passing per gated group (of " + str(len(SEEDS)) + "): "
               + "; ".join(f"{k}: {v}" for k, v in s["groups"].items()) + ".")
    out.append("")
    out.append(f"**Gate (at least {GATE} of {len(SEEDS)} per group): "
               + ("passed" if s["gate_passed"] else "not passed" + ("" if s["complete"] else " (incomplete run)"))
               + ".**")
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    rows = run(quick="--quick" in args, progress=lambda m: print(m, file=sys.stderr))
    print(to_markdown(rows))


if __name__ == "__main__":
    main()
