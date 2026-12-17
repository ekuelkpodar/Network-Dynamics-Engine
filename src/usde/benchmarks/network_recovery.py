"""Network-recovery benchmark for D14 (network dynamics) and D15 (network reconstruction).

Data come from :mod:`usde.synthetic` (the ground truth is read from the manifests, by the
benchmark only):

* ``graph-diffusion`` (USDE reference system, ``dx_i/dt = D sum_j A_ij (x_j - x_i)``,
  ``D = 1``): :data:`DIFFUSION_RUNS` trajectories from independent ``N(0, 1)`` starts on
  the same graph, each over ``t`` in ``[0, DIFFUSION_T_END]``, told apart by a column
  ``run``. A single trajectory of a linear network does not identify its links (see
  ``docs/NETWORK_DISCOVERY.md``), so several runs are used for both engines. The number
  of runs and their length were set during development so that the noise-free 30-node
  case is identifiable (fewer, longer runs mostly repeat the slow modes); they are a
  property of the data, not a tuning of the engines.
* ``unde-kuramoto`` (UNDE PM-058, phases ``theta``, ``dtheta_i/dt = omega_i + K sum_j
  A_ij sin(theta_j - theta_i)``, ``K = 1``, ``omega_i ~ N(0, 1)``, the same in every run):
  :data:`KURAMOTO_RUNS` trajectories from independent uniform initial phases, each over
  ``t`` in ``[0, KURAMOTO_T_END]``.
  The natural frequencies differ per node: D15 gets a free constant per node
  (``node_intercept``), D14 per-node constants (``node_intercepts = per-node``).

Graphs: Erdős–Rényi (mean degree 4) and Barabási–Albert (``m = 2``), seeded. Noise is
additive Gaussian, a stated fraction of each column's standard deviation.

Scores:

* D15: precision, recall and F1 of the inferred directed edges at the engine's
  threshold against the true directed pairs (each undirected edge is two pairs), and
  the precision-recall AUC computed as average precision over all ordered pairs
  (:func:`average_precision`);
* D14: ``recovered``: the recommended node and coupling term sets equal the true ones
  (no node term besides the per-node constants; one coupling term), the largest
  relative coefficient error of the true terms, and for Kuramoto the largest absolute
  error of the per-node constants against the true ``omega_i``.

Run ``python -m usde.benchmarks.network_recovery [--quick]`` to print a Markdown table.
No result in the documentation is typed by hand; they come from this module.
"""

from __future__ import annotations

import io
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

NOISE_LEVELS = (0.0, 0.01)
SEEDS = (0, 1, 2)
GRAPHS = ("erdos_renyi", "barabasi_albert")
SYSTEMS = ("graph-diffusion", "unde-kuramoto")
N_NODES = 30
DIFFUSION_RUNS = 10
DIFFUSION_T_END = 1.0
DIFFUSION_SAMPLES = 101
KURAMOTO_RUNS = 6
KURAMOTO_T_END = 2.0
KURAMOTO_SAMPLES = 101
#: a coefficient below this magnitude counts as absent
PRESENT = 1e-10

TRUTH: dict[str, dict[str, Any]] = {
    "graph-diffusion": {"state": "x", "coupling": "x_j - x_i", "coef": 1.0},
    "unde-kuramoto": {"state": "theta", "coupling": "sin(theta_j - theta_i)", "coef": 1.0},
}


# ----------------------------------------------------------------- scores
def average_precision(scores: Sequence[float] | FloatArray, labels: Sequence[bool] | NDArray[np.bool_]) -> float:
    """Area under the precision-recall curve as average precision, with ties handled as one step.

    ``AP = sum_k (R_k - R_{k-1}) P_k`` over the distinct score values in decreasing order,
    where ``P_k`` and ``R_k`` are precision and recall when every item scoring at least the
    k-th value is called positive (the definition of scikit-learn's
    ``average_precision_score``). NaN if there is no positive label.
    """
    s = np.asarray(scores, np.float64)
    y = np.asarray(labels, bool)
    if s.shape != y.shape or s.ndim != 1:
        raise ValueError("scores and labels must be 1-d of the same length")
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    tp = np.cumsum(y)
    k = np.arange(1, s.size + 1)
    last = np.r_[np.flatnonzero(np.diff(s) != 0), s.size - 1]  # last index of each tie group
    prec = tp[last] / k[last]
    rec = tp[last] / n_pos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def edge_metrics(predicted: Iterable[tuple[str, str]], truth: Iterable[tuple[str, str]]) -> dict[str, float]:
    """Precision, recall and F1 of a predicted edge set (``nan`` precision when nothing is predicted)."""
    p, t = set(predicted), set(truth)
    tp = len(p & t)
    precision = tp / len(p) if p else float("nan")
    recall = tp / len(t) if t else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if p and t and (precision + recall) > 0 else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": float(tp), "n_predicted": float(len(p)),
            "n_true": float(len(t))}


# ----------------------------------------------------------------- cases
@dataclass(frozen=True)
class NetCase:
    """One dataset; both D14 and D15 run on it."""

    system: str
    graph: str
    n: int
    noise: float
    seed: int

    @property
    def runs(self) -> int:
        return DIFFUSION_RUNS if self.system == "graph-diffusion" else KURAMOTO_RUNS

    @property
    def dataset_id(self) -> str:
        return (f"netbench-{'diff' if self.system == 'graph-diffusion' else 'kur'}-{self.graph[:2]}-n{self.n}"
                f"-z{round(self.noise * 1000)}-s{self.seed}")


def cases(quick: bool = False) -> list[NetCase]:
    """The grid of the module docstring; ``quick``: Erdős–Rényi, 20 nodes, noise 0, seed 0."""
    if quick:
        return [NetCase(s, "erdos_renyi", 20, 0.0, 0) for s in SYSTEMS]
    return [NetCase(s, g, N_NODES, nz, sd) for s in SYSTEMS for g in GRAPHS for nz in NOISE_LEVELS for sd in SEEDS]


def _recipe(case: NetCase) -> Any:
    from ..synthetic.generator import GraphRecipe

    args = {"mean_degree": 4.0} if case.graph == "erdos_renyi" else {"m": 2.0}
    return GraphRecipe(generator=case.graph, n=case.n, args=args, seed=case.seed)


def make_data(case: NetCase, store: Any, root: Path) -> tuple[Any, list[list[float]], Any]:
    """Store the case's node series (all runs, column ``run``) and graph; return (data, true edges, manifest)."""
    from ..schemas import ReaderConfig
    from ..synthetic.generator import SyntheticSpec, generate, read_manifest

    frames: list[pd.DataFrame] = []
    manifest = None
    for r in range(case.runs):
        sid = case.dataset_id + f"-r{r}"
        if case.system == "graph-diffusion":
            spec = SyntheticSpec(system="graph-diffusion", graph=_recipe(case), noise=case.noise,
                                 seed=1000 * case.seed + r, t_end=DIFFUSION_T_END, n_samples=DIFFUSION_SAMPLES)
        else:
            # the same natural frequencies in every run; the initial phases differ (seeded per run)
            omega = np.random.default_rng([case.seed, 58]).normal(0.0, 1.0, case.n)
            spec = SyntheticSpec(system="unde-kuramoto", graph=_recipe(case), noise=case.noise,
                                 seed=1000 * case.seed + r, params={"coupling": 1.0, "omega": omega.tolist()},
                                 t_end=KURAMOTO_T_END, n_samples=KURAMOTO_SAMPLES)
        generate(spec, dataset_id=sid, store=store)
        man = read_manifest(sid, root)  # ground truth: read by the benchmark only
        manifest = manifest or man
        df = store.load(sid).frame
        df.insert(1, "run", r)
        frames.append(df)
    assert manifest is not None and manifest.edges is not None
    buf = io.StringIO()
    pd.concat(frames, ignore_index=True).to_csv(buf, index=False)
    store.import_bytes(buf.getvalue().encode(), f"{case.dataset_id}.csv", dataset_id=case.dataset_id,
                       reader=ReaderConfig(time_column="t"))
    return store.load(case.dataset_id), manifest.edges, manifest


def _config(engine: str, case: NetCase, options: dict[str, Any]) -> Any:
    from ..schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    task = "network-reconstruction" if engine == "D15" else "network-dynamics"
    return DiscoveryConfiguration(engine_id=engine, dataset=DatasetRef(dataset_id=case.dataset_id),
                                  objective=DiscoveryObjective(task=task, time_column="t"), seed=case.seed,
                                  time_limit_s=600.0, options=options)


def score_d15(details: dict[str, Any], truth_edges: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Edge metrics and PR-AUC of a D15 result against undirected true edges."""
    truth = {(str(int(a)), str(int(b))) for a, b in truth_edges} | {(str(int(b)), str(int(a)))
                                                                   for a, b in truth_edges}
    found = {(e["source"], e["target"]) for e in details["inferred_edges"]}
    m = edge_metrics(found, truth)
    rows = details["candidate_scores"]
    ap = average_precision([r[2] for r in rows], [(r[0], r[1]) in truth for r in rows])
    return {"precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "pr_auc": ap,
            "n_inferred": int(m["n_predicted"]), "n_true": int(m["n_true"]), "threshold": details.get("threshold")}


def score_d14(details: dict[str, Any], system: str, manifest: Any) -> dict[str, Any]:
    """Exact term recovery and coefficient errors of a D14 result."""
    tr = TRUTH[system]
    terms = details["recommended_terms"][tr["state"]]
    node = {k for k, v in terms["node"].items() if abs(v) > PRESENT}
    coup = {k: v for k, v in terms["coupling"].items() if abs(v) > PRESENT}
    recovered = not node and set(coup) == {tr["coupling"]}
    true_coef = float(manifest.true_params.get("D", manifest.true_params.get("K", tr["coef"])))
    coef_err = abs(coup[tr["coupling"]] - true_coef) / abs(true_coef) if tr["coupling"] in coup else None
    out: dict[str, Any] = {"recovered": recovered, "node_terms": " ".join(sorted(node)) or "-",
                           "coupling_terms": " ".join(sorted(coup)) or "-", "coef_err": coef_err,
                           "val_err": details.get("validation", {}).get("error")}
    if system == "unde-kuramoto":
        omega = np.asarray(manifest.true_params["omega"], np.float64)
        const = details.get("per_node_constants", {}).get("theta", {})
        out["omega_err"] = (max(abs(float(const[str(i)]) - float(omega[i])) for i in range(omega.size))
                            if len(const) == omega.size else None)
    return out


def run_case(case: NetCase, root: Path, progress: Callable[[str], None] = lambda m: None) -> list[dict[str, Any]]:
    """Generate the data, run D15 and D14, score both. A failure is a row with ``error``."""
    from ..datasets import DatasetStore
    from ..discovery.base import RunContext
    from ..discovery.network.dynamics import NetworkDynamicsEngine
    from ..discovery.network.reconstruction import NetworkReconstructionEngine

    store = DatasetStore(root / "datasets")
    base = {"system": case.system, "graph": case.graph, "n": case.n, "noise": case.noise, "seed": case.seed,
            "runs": case.runs}
    progress(f"{case.system} {case.graph} n={case.n} noise={case.noise:g} seed={case.seed}")
    try:
        data, edges, manifest = make_data(case, store, root)
    except Exception as e:
        return [{**base, "task": t, "error": f"data: {type(e).__name__}: {e}"} for t in ("D15", "D14")]
    traj = {"trajectory_column": "run"}
    rows: list[dict[str, Any]] = []
    d15_opts: dict[str, Any] = {"coupling_term": TRUTH[case.system]["coupling"], **traj}
    d14_opts: dict[str, Any] = {"graph_dataset": f"{case.dataset_id}-r0-graph", **traj}
    if case.system == "unde-kuramoto":
        d15_opts["node_intercept"] = True
        d14_opts["node_intercepts"] = "per-node"
    for task, engine, opts in (("D15", NetworkReconstructionEngine(), d15_opts),
                               ("D14", NetworkDynamicsEngine(datasets=store), d14_opts)):
        row: dict[str, Any] = {**base, "task": task}
        t0 = time.monotonic()
        try:
            res = engine.run(data, _config(task, case, opts), RunContext())
        except Exception as e:  # a failure is a result: it goes in the table
            row.update(seconds=round(time.monotonic() - t0, 2), error=f"{type(e).__name__}: {e}")
            rows.append(row)
            continue
        row["seconds"] = round(time.monotonic() - t0, 2)
        row["warnings"] = ", ".join(sorted({w.code for w in res.warnings}))
        if task == "D15":
            row.update(score_d15(res.details, edges))
        elif "recommended_terms" in res.details:
            row.update(score_d14(res.details, case.system, manifest))
        else:
            row.update(recovered=False, error="no recommended model")
        rows.append(row)
    return rows


def run(quick: bool = False, progress: Callable[[str], None] = lambda m: None) -> list[dict[str, Any]]:
    """Run the grid in a temporary data directory (deleted afterwards)."""
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="usde-bench-net-") as d:
        for c in cases(quick):
            rows += run_case(c, Path(d), progress)
    return rows


# ----------------------------------------------------------------- tables
def _fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return "n/a" if v != v else f"{v:.3g}"
    return str(v).replace("|", "\\|")


def summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per (task, system, graph, noise): mean D15 scores or D14 recovery counts over seeds."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["task"], r["system"], r["graph"], r["noise"]), []).append(r)
    out = []
    for (task, sysid, graph, noise), rs in groups.items():
        ok = [r for r in rs if not r.get("error")]
        row: dict[str, Any] = {"task": task, "system": sysid, "graph": graph, "noise": noise, "cases": len(rs),
                               "errors": len(rs) - len(ok)}
        if task == "D15":
            for k in ("precision", "recall", "f1", "pr_auc"):
                vals = [float(r[k]) for r in ok if r.get(k) is not None and r[k] == r[k]]
                row[k] = float(np.mean(vals)) if vals else None
        else:
            row["recovered"] = f"{sum(1 for r in ok if r.get('recovered'))}/{len(rs)}"
            errs = [float(r["coef_err"]) for r in ok if r.get("coef_err") is not None]
            row["max_coef_err"] = max(errs) if errs else None
        out.append(row)
    return out


def to_markdown(rows: list[dict[str, Any]]) -> str:
    """Summary tables (D15, D14), then every run (failures included)."""
    srows = summary(rows)
    md = ""
    for task, cols in (("D15", ["system", "graph", "noise", "cases", "precision", "recall", "f1", "pr_auc",
                                "errors"]),
                       ("D14", ["system", "graph", "noise", "cases", "recovered", "max_coef_err", "errors"])):
        sel = [r for r in srows if r["task"] == task]
        if not sel:
            continue
        title = "D15 network reconstruction (means over seeds)" if task == "D15" else \
            "D14 network dynamics discovery (exact term recovery)"
        md += (f"### {title}\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
               + "".join("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |\n" for r in sel) + "\n")
    cols = ["task", "system", "graph", "n", "noise", "seed", "runs", "precision", "recall", "f1", "pr_auc",
            "n_inferred", "n_true", "threshold", "recovered", "node_terms", "coupling_terms", "coef_err",
            "omega_err", "val_err", "warnings", "seconds", "error"]
    md += ("### Every run\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
           + "".join("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |\n" for r in rows))
    return md


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    rows = run(quick="--quick" in args, progress=lambda m: print(m, file=sys.stderr))
    print(to_markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
