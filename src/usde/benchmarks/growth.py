"""Growth-rule discovery benchmark (WP-S5, D16 task growth-rule-discovery).

Graphs of 500 nodes from UNDE's Barabási–Albert generator (m = 3; igraph's Barabasi, whose
attachment weight is deg + 1) and Erdős–Rényi generator with the same expected edge count
(mean degree 5.976), seeds 0-4, are given to D16's growth-rule discovery with its default
options (both processes; GP population 150, at most 30 generations; 2 simulations per rule;
30 graphs per pattern check). The recommended process and the behaviour of its rule are
compared with the generator that made the graph.

* **BA passes** when the recommended rule is of the growth (node-arrival) process and
  behaves like linear preferential attachment, w = deg + a with a in [0, 2] (mean total
  variation of the choice probabilities at most 0.05); this covers w proportional to deg
  (a = 0) and igraph's deg + 1. The distance to w = deg itself is reported.
* **ER passes** when the recommended rule is of the edge (fixed node set) process and
  behaves like a constant.
* **Gate (fixed before the run, USDE decision D-25): at least 4 of 5 BA graphs and at least
  4 of 5 ER graphs pass.**
* Not gated, for information: one Watts–Strogatz graph (k = 6, p = 0.1) and one two-block
  SBM (p_in = 0.04, p_out = 0.004), which neither process was built for.

Run ``python -m usde.benchmarks.growth [--quick] [--jobs N]`` to print a Markdown table.
No result in the documentation is typed by hand; they come from this module.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from unde.substrates.generators import (
    barabasi_albert,
    erdos_renyi,
    stochastic_block_model,
    watts_strogatz,
)
from unde.substrates.static import StaticGraph

N = 500
M_BA = 3
SEEDS = (0, 1, 2, 3, 4)
GATE = 4
QUICK_SEED = 100
#: the expected edge count of BA(500, 3) is 3 * 497 + 3 = 1494, mean degree 5.976
ER_MEAN_DEGREE = 2 * (M_BA * (N - M_BA) + M_BA * (M_BA - 1) // 2) / N
EXPECT = {"barabasi_albert": ("growth", "linear preferential attachment"), "erdos_renyi": ("edge", "constant")}
NAMES = {"barabasi_albert": "BA", "erdos_renyi": "ER", "watts_strogatz": "WS", "stochastic_block_model": "SBM"}


def make(generator: str, n: int, seed: int) -> StaticGraph:
    if generator == "barabasi_albert":
        return barabasi_albert(n, M_BA, seed=seed)
    if generator == "erdos_renyi":
        return erdos_renyi(n, ER_MEAN_DEGREE, seed=seed)
    if generator == "watts_strogatz":
        return watts_strogatz(n, 6, 0.1, seed=seed)
    if generator == "stochastic_block_model":
        return stochastic_block_model([n // 2, n - n // 2], [[0.04, 0.004], [0.004, 0.04]], seed=seed)
    raise ValueError(generator)


@dataclass
class Row:
    truth: str
    seed: int
    recommended: str | None
    rules: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0
    error: str = ""

    @property
    def gated(self) -> bool:
        return self.truth in EXPECT

    @property
    def passed(self) -> bool:
        if not self.gated or self.recommended is None or self.error:
            return False
        proc, form = EXPECT[self.truth]
        return self.recommended == proc and self.rules[proc]["form"] == form


def _case(truth: str, seed: int, options: dict[str, Any]) -> Row:
    from ..discovery.base import RunContext
    from ..discovery.structure.engine import StructureSelectionEngine
    from ..ingestion.readers import LoadedData
    from ..schemas import DataSchema, DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    t = time.perf_counter()
    g = make(truth, N, seed)
    cfg = DiscoveryConfiguration(engine_id="D16", dataset=DatasetRef(dataset_id="benchmark-graph"),
                                 objective=DiscoveryObjective(task="growth-rule-discovery"), seed=seed,
                                 options=options)
    data = LoadedData(kind="network", schema=DataSchema(kind="network"), graph=g)
    try:
        res = StructureSelectionEngine().run(data, cfg, RunContext())
    except Exception as e:  # reported as a row, never hidden
        return Row(truth, seed, None, seconds=time.perf_counter() - t, error=repr(e))
    rules = {}
    for r in res.details["acceptance"]:
        c = r["classification"]
        p = res.details["processes"][r["process"]]
        rules[r["process"]] = {"rule": r["rule"], "fitness": r["fitness"], "size": r["n_params"],
                               "accepted": r["accepted"], "distance": r["distance"], "n_failed": r["n_failed"],
                               "threshold": r["threshold"], "form": c["form"], "form_rule": c["form_rule"],
                               "tv_constant": c["tv_constant"], "tv_degree": c["tv_degree"],
                               "tv_linear": c["tv_linear"], "linear_offset": c["linear_offset"],
                               "generations": p["generations"], "evaluations": p["n_evaluations"]}
    return Row(truth, seed, res.recommended_id, rules, sorted({w.code for w in res.warnings}),
               time.perf_counter() - t)


def run(quick: bool = False, jobs: int = 1, progress: Callable[[str], None] | None = None) -> list[Row]:
    """Run the benchmark; cases run one after the other, each with ``jobs`` workers for its fitness."""
    say = progress or (lambda _m: None)
    options: dict[str, Any] = {"jobs": jobs}
    if quick:
        options.update(population=40, generations=8, n_members=10)
    seeds = (QUICK_SEED,) if quick else SEEDS  # the quick run never touches the gate's graphs
    cases = [(tr, s) for tr in ("barabasi_albert", "erdos_renyi") for s in seeds]
    if not quick:
        cases += [("watts_strogatz", 0), ("stochastic_block_model", 0)]
    rows = []
    for tr, s in cases:
        r = _case(tr, s, options)
        rows.append(r)
        best = r.rules.get(r.recommended or "", {})
        say(f"{NAMES[tr]} seed {s}: recommended {r.recommended} "
            f"{('w = ' + best['rule'] + ' (' + str(best['form']) + ')') if best else ''}"
            f"{' PASS' if r.passed else (' fail' if r.gated else '')} {r.error} ({r.seconds:.0f} s)")
    return rows


def summary(rows: list[Row]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tr in EXPECT:
        rs = [r for r in rows if r.truth == tr]
        out[tr] = {"passed": sum(r.passed for r in rs), "of": len(rs)}
    full = all(v["of"] == len(SEEDS) for v in out.values())
    out["gate"] = full and all(v["passed"] >= GATE for v in out.values() if isinstance(v, dict))
    out["quick"] = not full
    return out


def _f(x: Any, d: int = 3) -> str:
    return "—" if x is None else f"{x:.{d}f}"


def to_markdown(rows: list[Row]) -> str:
    lines = ["| graph | seed | recommended | growth rule | its form | edge rule | its form | TV to deg (growth) | "
             "TV to constant (edge) | accepted | pass | warnings | seconds |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        gr, er = r.rules.get("growth", {}), r.rules.get("edge", {})
        acc = ", ".join(p for p, v in r.rules.items() if v["accepted"]) or "none"
        verdict = ("**pass**" if r.passed else "fail") if r.gated else "—"
        if r.error:
            lines.append(f"| {NAMES[r.truth]} | {r.seed} | error | {r.error} | | | | | | | {verdict} | | "
                         f"{r.seconds:.0f} |")
            continue
        lines.append(
            f"| {NAMES[r.truth]} | {r.seed} | {r.recommended or 'none'} | `{gr.get('rule', '')}` | "
            f"{gr.get('form_rule') or 'none'} | `{er.get('rule', '')}` | {er.get('form_rule') or 'none'} | "
            f"{_f(gr.get('tv_degree'))} | {_f(er.get('tv_constant'))} | {acc} | {verdict} | "
            f"{', '.join(r.warnings)} | {r.seconds:.0f} |")
    s = summary(rows)
    lines += ["", f"BA: {s['barabasi_albert']['passed']} of {s['barabasi_albert']['of']} pass; "
                  f"ER: {s['erdos_renyi']['passed']} of {s['erdos_renyi']['of']} pass (gate: at least {GATE} of 5 "
                  "each).", "",
              f"**Gate: {'not judged (quick run)' if s['quick'] else ('passed' if s['gate'] else 'failed')}.**", ""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 1
    print(to_markdown(run(quick="--quick" in sys.argv, jobs=jobs, progress=lambda m: print(m, file=sys.stderr))))
