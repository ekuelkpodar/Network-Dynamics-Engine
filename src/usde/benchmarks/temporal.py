"""Temporal network inference gate (WP-S8, D17).

Data come from :mod:`usde.synthetic` with graph switches (the ground truth, including the
switch times and each segment's edges, is read from the manifests by the benchmark only).
Nodes: 20; graphs: Erdős–Rényi with mean degree 4, seeded; the graph after a switch is an
independent draw (seed + 7919). Noise is additive Gaussian, a stated fraction of each
column's standard deviation.

* ``graph-diffusion`` (``dx_i/dt = sum_j A_ij (x_j - x_i)``): :data:`RUNS` trajectories from
  independent ``N(0, 1)`` starts, ``t`` in ``[0, 1]`` with 201 samples, one switch at
  ``t = 0.5``; D17 gets coupling ``x_j - x_i``.
* ``unde-kuramoto`` (UNDE PM-058, ``K = 1``, ``omega_i ~ N(0, 1)`` the same in every run):
  trajectories from independent uniform phases, ``t`` in ``[0, 1]`` with 101 samples, one
  switch at ``t = 0.5``; D17 gets coupling ``sin(theta_j - theta_i)`` and a free constant
  per node.

The number of runs, record length and switch time were set on development seeds 100-102
before this gate (with 10 diffusion runs or 6 Kuramoto runs over a longer record the
second segment, after the system has partly settled or synchronised, was poorly
identified by D15 itself); they are properties of the data. D17 runs with its defaults.

* **Switch cases** (gated): a seed passes when D17 finds exactly one switch within
  :data:`LOC_TOL` of the record length of the true one and the edge F1 of both segments
  (inferred directed edges against the true pairs, each undirected edge two pairs) is at
  least :data:`F1_MIN`.
* **Controls** (gated): the same systems without a switch; a seed passes when D17 finds no
  switch.
* **Gate (fixed before the run, USDE decision D-28): at least 4 of 5 seeds pass for every
  system and noise level (0 and 1 %), for switch cases and controls alike.**
* For information, not gated: two switches (``t = 0.3`` and ``0.6``) and windows mode on
  the one-switch data (median F1 of the windows that do not straddle the switch).

Run ``python -m usde.benchmarks.temporal [--quick]`` to print a Markdown table. No result
in the documentation is typed by hand; they come from this module.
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

from .network_recovery import edge_metrics

SEEDS = (0, 1, 2, 3, 4)
GATE = 4
NOISE_LEVELS = (0.0, 0.01)
N_NODES = 20
LOC_TOL = 0.05
F1_MIN = 0.9
GRAPH2_OFFSET = 7919
SYSTEMS: dict[str, dict[str, Any]] = {
    "graph-diffusion": {"runs": 20, "t_end": 1.0, "samples": 201, "switch": 0.5,
                        "options": {"coupling_term": "x_j - x_i"}},
    "unde-kuramoto": {"runs": 12, "t_end": 1.0, "samples": 101, "switch": 0.5,
                      "options": {"coupling_term": "sin(theta_j - theta_i)", "node_intercept": True}},
}
RUNS = {k: v["runs"] for k, v in SYSTEMS.items()}
TWO_SWITCHES = (0.3, 0.6)


@dataclass
class Row:
    system: str
    kind: str  # "switch", "control", "two switches", "windows"
    noise: float
    seed: int
    gated: bool
    true_switches: list[float] = field(default_factory=list)
    found: list[float] = field(default_factory=list)
    delta_bic: list[float] = field(default_factory=list)
    f1: list[float] = field(default_factory=list)
    passed: bool = False
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None


def _recipe(seed: int) -> Any:
    from ..synthetic.generator import GraphRecipe

    return GraphRecipe(generator="erdos_renyi", n=N_NODES, args={"mean_degree": 4.0}, seed=seed)


def make_data(system: str, seed: int, noise: float, switches: Sequence[float], root: Path) -> tuple[Any, Any]:
    """Store the node series of every run (column ``run``); return (data, manifest of run 0)."""
    from ..datasets import DatasetStore
    from ..schemas import ReaderConfig
    from ..synthetic.generator import GraphSwitch, SyntheticSpec, generate, read_manifest

    cfg = SYSTEMS[system]
    store = DatasetStore(root / "datasets")
    sw = [GraphSwitch(t=t, graph=_recipe(seed + (k + 1) * GRAPH2_OFFSET)) for k, t in enumerate(switches)]
    frames: list[pd.DataFrame] = []
    manifest = None
    tag = f"tn-{system[:4]}-s{seed}-z{round(noise * 1000)}-w{len(switches)}"
    for r in range(cfg["runs"]):
        sid = f"{tag}-r{r}"
        params: dict[str, Any] = {}
        if system == "unde-kuramoto":
            params = {"coupling": 1.0, "omega": np.random.default_rng([seed, 58]).normal(0.0, 1.0, N_NODES).tolist()}
        spec = SyntheticSpec(system=system, graph=_recipe(seed), switches=sw, noise=noise, seed=1000 * seed + r,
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


def _truth(edges: Sequence[Sequence[float]]) -> set[tuple[str, str]]:
    return ({(str(int(a)), str(int(b))) for a, b in edges} | {(str(int(b)), str(int(a))) for a, b in edges})


def _config(system: str, seed: int, extra: dict[str, Any]) -> Any:
    from ..schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    return DiscoveryConfiguration(engine_id="D17", dataset=DatasetRef(dataset_id="bench"),
                                  objective=DiscoveryObjective(task="temporal-network", time_column="t"), seed=seed,
                                  time_limit_s=1800.0,
                                  options={**SYSTEMS[system]["options"], "trajectory_column": "run", **extra})


def _case(system: str, kind: str, noise: float, seed: int, root: Path) -> Row:
    from ..discovery.base import RunContext
    from ..discovery.network.temporal import TemporalNetworkEngine

    cfg = SYSTEMS[system]
    switches: list[float] = {"switch": [cfg["switch"]], "control": [], "two switches": list(TWO_SWITCHES),
                             "windows": [cfg["switch"]]}[kind]
    row = Row(system=system, kind=kind, noise=noise, seed=seed, gated=kind in ("switch", "control"),
              true_switches=switches)
    t0 = time.monotonic()
    try:
        data, man = make_data(system, seed, noise, switches, root)
        extra = {"mode": "windows"} if kind == "windows" else {}
        res = TemporalNetworkEngine().run(data, _config(system, seed, extra), RunContext())
    except Exception as e:  # a failure is a result: it goes in the table
        row.error = f"{type(e).__name__}: {e}"
        row.seconds = round(time.monotonic() - t0, 2)
        return row
    row.seconds = round(time.monotonic() - t0, 2)
    row.warnings = sorted({w.code for w in res.warnings} - {"inferred-not-observed", "partial-observation"})
    d = res.details
    segs = man.segments or [{"t_from": 0.0, "t_to": cfg["t_end"], "edges": man.edges}]
    if kind == "windows":
        f1s = []
        for w in d["windows"]:
            inside = [s for s in segs if s["t_from"] <= w["t_from"] and w["t_to"] <= s["t_to"]]
            if not inside:
                continue
            found = {(e["source"], e["target"]) for e in d["inferred_edges"]
                     if e["t_from"] <= w["t_from"] and w["t_to"] <= e["t_to"]}
            f1s.append(edge_metrics(found, _truth(inside[0]["edges"]))["f1"])
        row.f1 = [float(np.median(f1s))] if f1s else []
        return row
    row.found = [float(c["t"]) for c in d["change_points"]]
    row.delta_bic = [float(c["delta_bic"]) for c in d["change_points"]]
    if len(d["segments"]) == len(segs):
        for s, ts in zip(d["segments"], segs, strict=True):
            found = {(e["source"], e["target"]) for e in d["inferred_edges"] if e["t_from"] == s["t_from"]}
            row.f1.append(edge_metrics(found, _truth(ts["edges"]))["f1"])
    located = len(row.found) == len(switches) and all(
        abs(f - t) <= LOC_TOL * cfg["t_end"] for f, t in zip(row.found, switches, strict=True))
    row.passed = located and (not switches or (bool(row.f1) and min(row.f1) >= F1_MIN))
    if kind == "control":
        row.passed = not row.found
    return row


def run(quick: bool = False, progress: Callable[[str], None] = lambda m: None) -> dict[str, Any]:
    seeds = SEEDS[:1] if quick else SEEDS
    noises = NOISE_LEVELS[:1] if quick else NOISE_LEVELS
    rows: list[Row] = []
    with tempfile.TemporaryDirectory(prefix="usde-temporal-") as tmp:
        root = Path(tmp)
        for system in SYSTEMS:
            for noise in noises:
                for kind in ("switch", "control"):
                    for seed in seeds:
                        progress(f"temporal: {system} {kind} noise {noise:g} seed {seed}")
                        rows.append(_case(system, kind, noise, seed, root))
            if not quick:
                for kind in ("two switches", "windows"):
                    for seed in SEEDS[:2]:
                        progress(f"temporal: {system} {kind} seed {seed} (information)")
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


def _list(v: Sequence[float], d: int = 3) -> str:
    return ", ".join(f"{x:.{d}f}" for x in v) or "—"


def to_markdown(res: dict[str, Any]) -> str:
    lines = ["| system | case | noise | seed | true switches | found | ΔBIC | F1 per segment | pass | warnings | "
             "seconds |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        verdict = ("**pass**" if r.passed else "**fail**") if r.gated else "info"
        lines.append(f"| {r.system} | {r.kind} | {r.noise:g} | {r.seed} | {_list(r.true_switches, 2)} | "
                     f"{r.error or _list(r.found)} | {_list(r.delta_bic, 0)} | {_list(r.f1)} | {verdict} | "
                     f"{', '.join(r.warnings)} | {r.seconds:.1f} |")
    s = summary(res)
    lines.append("")
    lines.append("; ".join(f"{k}: {v['passed']} of {v['of']} pass" for k, v in s["groups"].items())
                 + f" (gate: at least {GATE} of {len(SEEDS)} each).")
    lines.append("")
    lines.append("Quick run: the gate is not evaluated." if s["quick"]
                 else f"**Gate: {'passed' if s['gate'] else 'failed'}.**")
    lines.append("")
    lines.append("For the windows rows, F1 is the median over the windows that lie inside one true segment.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    print(to_markdown(run(quick="--quick" in args, progress=lambda m: print(m, file=sys.stderr))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
