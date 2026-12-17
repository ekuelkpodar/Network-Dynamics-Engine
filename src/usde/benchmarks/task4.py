"""Task 4 check: unknown network and unknown dynamics (WP-S6, D14 task network-and-dynamics).

Node time series are simulated with USDE's integrator (:mod:`usde.simulation.ode`, the
equations of the reference system ``graph-diffusion`` and of UNDE PM-058 Kuramoto) on UNDE
Erdős–Rényi graphs (mean degree 4), seeds 0-2, and given to D14's ``network-and-dynamics``
task. No graph and no dynamics are given to the engine.

* graph diffusion, dx_i/dt = sum_j A_ij (x_j - x_i): n = 15, six runs from random states,
  t in [0, 1], 101 samples; default options;
* Kuramoto, dtheta_i/dt = omega_i + sum_j A_ij sin(theta_j - theta_i), omega_i ~ N(0, 1):
  n = 12, four runs, t in [0, 2], 101 samples; option node_intercepts per-node (natural
  frequencies), otherwise default, so the first step uses the diffusive coupling
  theta_j - theta_i, not the true one.

* **A case passes** when the inferred undirected edges have F1 >= 0.9 against the true graph
  AND the recommended coupling terms are exactly the true one (x_j - x_i, or
  sin(theta_j - theta_i)).
* **Check (fixed before the run, USDE decision D-26): at least 2 of 3 noise-free seeds pass for
  each system.** It is a component check of WP-S6; the package gate is the browser test.
* For information, not checked: the same cases with Gaussian noise of 1 % of each node's
  standard deviation.

Run ``python -m usde.benchmarks.task4`` to print a Markdown table. No result in the
documentation is typed by hand; they come from this module.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SEEDS = (0, 1, 2)
CHECK = 2
F1_MIN = 0.9
NOISE_INFO = 0.01
SYSTEMS: dict[str, dict[str, Any]] = {
    "graph-diffusion": {"n": 15, "runs": 6, "t_end": 1.0, "state": "x", "true": ["x_j - x_i"], "options": {}},
    "kuramoto": {"n": 12, "runs": 4, "t_end": 2.0, "state": "theta", "true": ["sin(theta_j - theta_i)"],
                 "options": {"node_intercepts": "per-node"}},
}
N_SAMPLES = 101


@dataclass
class Row:
    system: str
    seed: int
    noise: float
    f1: float = float("nan")
    precision: float = float("nan")
    recall: float = float("nan")
    coupling: list[str] = field(default_factory=list)
    coupling_expr: str | None = None
    node_term: str | None = None
    rounds: int = 0
    converged: bool = False
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None

    @property
    def checked(self) -> bool:
        return self.noise == 0.0

    @property
    def passed(self) -> bool:
        return (self.error is None and self.f1 >= F1_MIN
                and sorted(self.coupling) == sorted(SYSTEMS[self.system]["true"]))


def simulate(system: str, seed: int, noise: float = 0.0) -> tuple[Any, set[tuple[str, str]]]:
    """Node series of one case as loaded data, and the true undirected edges."""
    import pandas as pd
    import unde

    from ..expressions import parse
    from ..ingestion.readers import read
    from ..schemas import ReaderConfig
    from ..simulation.ode import NetworkTerms, integrate, network_rhs

    spec = SYSTEMS[system]
    n = spec["n"]
    g = unde.graphs.erdos_renyi(n, 4.0, seed=seed + 1)
    rng = np.random.default_rng([seed, 4])
    t = np.linspace(0.0, spec["t_end"], N_SAMPLES)
    if system == "graph-diffusion":
        terms, params = NetworkTerms(None, parse("D*(x_j - x_i)")), {"D": 1.0}
    else:
        terms, params = NetworkTerms(parse("omega"), parse("K*sin(theta_j - theta_i)")), \
            {"omega": rng.normal(0.0, 1.0, n), "K": 1.0}
    st = spec["state"]
    f = network_rhs({st: terms}, [st], params, g)
    frames = []
    for r in range(spec["runs"]):
        y0 = rng.normal(0.0, 1.0, n) if system == "graph-diffusion" else rng.uniform(-np.pi, np.pi, n)
        x = integrate(f, y0, t, [st], n_nodes=n).series[st]
        x = x + noise * x.std(axis=0) * rng.normal(size=x.shape)
        df = pd.DataFrame(x, columns=[f"{st}_{k}" for k in range(n)])
        df.insert(0, "run", r)
        df.insert(0, "t", t)
        frames.append(df)
    csv = pd.concat(frames, ignore_index=True).to_csv(index=False).encode()
    rows = np.repeat(np.arange(g.n_nodes), np.diff(g.indptr))
    truth = {tuple(sorted((str(int(i)), str(int(j))))) for i, j in zip(rows, g.indices, strict=True) if i != j}
    return read(csv, "nodes.csv", ReaderConfig(time_column="t")), truth  # type: ignore[return-value]


def _case(system: str, seed: int, noise: float) -> Row:
    from ..discovery.base import RunContext
    from ..discovery.network.dynamics import NetworkDynamicsEngine
    from ..schemas import DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    row = Row(system, seed, noise)
    t0 = time.perf_counter()
    try:
        data, truth = simulate(system, seed, noise)
        cfg = DiscoveryConfiguration(engine_id="D14", dataset=DatasetRef(dataset_id="task4"),
                                     objective=DiscoveryObjective(task="network-and-dynamics"), seed=seed,
                                     options={"trajectory_column": "run", **SYSTEMS[system]["options"]})
        res = NetworkDynamicsEngine().run(data, cfg, RunContext())
        d = res.details
        found = {tuple(sorted(e[:2])) for e in d["edges"]}
        tp = len(found & truth)
        row.precision = tp / len(found) if found else 0.0
        row.recall = tp / len(truth) if truth else 0.0
        s = row.precision + row.recall
        row.f1 = 2 * row.precision * row.recall / s if s > 0 else 0.0
        terms = (d.get("recommended_terms") or {}).get(SYSTEMS[system]["state"]) or {}
        row.coupling = sorted(terms.get("coupling", {}))
        row.coupling_expr, row.node_term = d.get("coupling_term"), d.get("node_term")
        row.rounds, row.converged = d["rounds"], d["converged"]
        row.warnings = sorted({w.code for w in res.warnings if w.severity != "info"})
    except Exception as e:  # noqa: BLE001 - a failed case is a row, not a crash
        row.error = f"{type(e).__name__}: {e}"
    row.seconds = time.perf_counter() - t0
    return row


def run(quick: bool = False, progress: Callable[[str], None] = lambda m: None) -> list[Row]:
    rows = []
    seeds = SEEDS[:1] if quick else SEEDS
    for noise in (0.0,) if quick else (0.0, NOISE_INFO):
        for system in SYSTEMS:
            for seed in seeds:
                progress(f"task4: {system} seed {seed} noise {noise}")
                rows.append(_case(system, seed, noise))
    return rows


def summary(rows: list[Row]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for system in SYSTEMS:
        rs = [r for r in rows if r.system == system and r.checked]
        out[system] = {"passed": sum(r.passed for r in rs), "of": len(rs)}
    full = all(v["of"] == len(SEEDS) for v in out.values())
    out["check"] = full and all(v["passed"] >= CHECK for v in out.values() if isinstance(v, dict))
    out["quick"] = not full
    return out


def _f(x: float) -> str:
    return "—" if x != x else f"{x:.3f}"


def to_markdown(rows: list[Row]) -> str:
    lines = ["| system | seed | noise | edge F1 | precision | recall | coupling found | g | f | rounds | converged "
             "| pass | warnings | seconds |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        verdict = ("**pass**" if r.passed else "**fail**") if r.checked else ("(pass)" if r.passed else "(fail)")
        lines.append(
            f"| {r.system} | {r.seed} | {r.noise:g} | {_f(r.f1)} | {_f(r.precision)} | {_f(r.recall)} | "
            f"{', '.join(f'`{c}`' for c in r.coupling) or '—'} | {f'`{r.coupling_expr}`' if r.coupling_expr else '—'} "
            f"| {f'`{r.node_term}`' if r.node_term else '—'} | {r.rounds} | {'yes' if r.converged else 'no'} | "
            f"{verdict} | {', '.join(r.warnings) or (r.error or '')} | {r.seconds:.1f} |")
    s = summary(rows)
    parts = [f"{k}: {v['passed']} of {v['of']} pass" for k, v in s.items() if isinstance(v, dict)]
    lines.append("")
    lines.append("; ".join(parts) + f" (check: at least {CHECK} of {len(SEEDS)} noise-free seeds each).")
    lines.append("")
    lines.append("Quick run: the check is not evaluated." if s["quick"]
                 else f"**Check: {'passed' if s['check'] else 'failed'}.**")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    rows = run(quick="--quick" in args, progress=lambda m: print(m, file=sys.stderr))
    print(to_markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
