"""Structure model selection benchmark (WP-S3, D16): which generator made each graph?

Graphs of 500 nodes are simulated from six undirected generators with known arguments,
seeds 0-4 (30 cases), and given to the D16 engine with its default options (30 ensemble
members, 10 bootstrap graphs, 10 rewirings, ABC reference table of 200 graphs per
generator). The engine's recommendation is compared with the generator that made the
graph, giving a confusion matrix (a "none" column counts runs in which no generator was
accepted). The ABC random forest's choice is scored beside it.

* Erdős–Rényi, mean degree 6; Barabási–Albert, m = 3; Watts–Strogatz, k = 6, p = 0.1;
  random regular, k = 4; power-law configuration (USDE), gamma = 2.5, k_min = 2;
  stochastic block model, 2 equal blocks, p_in = 0.04, p_out = 0.004.
* **Gate (fixed before the run, USDE decision D-23): at least 27 of the 30 noise-free cases
  correct (90 %).**
* Not gated, for information: the same 30 graphs with 5 % of their edges moved to random
  non-adjacent pairs (seeded), and one directed random graph (mean degree 4), which only the
  directed generator can fit.

Run ``python -m usde.benchmarks.structure [--quick] [--jobs N]`` to print a Markdown table.
No result in the documentation is typed by hand; they come from this module.
"""

from __future__ import annotations

import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from unde.substrates.generators import (
    barabasi_albert,
    directed_random,
    erdos_renyi,
    random_regular,
    stochastic_block_model,
    watts_strogatz,
)
from unde.substrates.static import StaticGraph

from ..structure.generators import power_law_configuration_es

N = 500
SEEDS = (0, 1, 2, 3, 4)
NOISE = 0.05
GATE = 27
TRUTHS: tuple[tuple[str, str], ...] = (
    ("erdos_renyi", "Erdős–Rényi"), ("barabasi_albert", "Barabási–Albert"), ("watts_strogatz", "Watts–Strogatz"),
    ("random_regular", "random regular"), ("power_law_configuration_es", "power-law configuration"),
    ("stochastic_block_model", "SBM, 2 blocks"))
SHORT = {"erdos_renyi": "ER", "barabasi_albert": "BA", "watts_strogatz": "WS", "random_regular": "RR",
         "power_law_configuration_es": "PL", "stochastic_block_model": "SBM", "directed_random": "DR",
         "random_geometric": "RGG", None: "none"}


def make(generator: str, n: int, seed: int) -> StaticGraph:
    if generator == "erdos_renyi":
        return erdos_renyi(n, 6, seed=seed)
    if generator == "barabasi_albert":
        return barabasi_albert(n, 3, seed=seed)
    if generator == "watts_strogatz":
        return watts_strogatz(n, 6, 0.1, seed=seed)
    if generator == "random_regular":
        return random_regular(n, 4, seed=seed)
    if generator == "power_law_configuration_es":
        return power_law_configuration_es(n, 2.5, 2, seed=seed)
    if generator == "stochastic_block_model":
        return stochastic_block_model([n // 2, n - n // 2], [[0.04, 0.004], [0.004, 0.04]], seed=seed)
    if generator == "directed_random":
        return directed_random(n, 4, seed=seed)
    raise ValueError(generator)


def move_edges(g: StaticGraph, share: float, seed: int) -> StaticGraph:
    """Move ``share`` of the undirected edges of ``g`` to random non-adjacent pairs (seeded)."""
    from ..structure._graph import edge_arrays

    src, dst, _ = edge_arrays(g)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 303]))
    n, m = g.n_nodes, src.size
    k = round(share * m)
    drop = set(rng.choice(m, size=k, replace=False).tolist())
    edges = {(int(a), int(b)) for i, (a, b) in enumerate(zip(src, dst, strict=True)) if i not in drop}
    present = {(int(a), int(b)) for a, b in zip(src, dst, strict=True)}
    while len(edges) < m:
        a, b = (int(x) for x in rng.integers(0, n, size=2))
        e = (min(a, b), max(a, b))
        if a != b and e not in present and e not in edges:
            edges.add(e)
    arr = np.array(sorted(edges), dtype=np.int64)
    return StaticGraph.from_edges(n, arr[:, 0], arr[:, 1])


@dataclass
class Row:
    truth: str
    seed: int
    noise: float
    recommended: str | None
    accepted: list[str]
    abc_choice: str | None
    abc_posterior: float | None
    distances: dict[str, float | None]
    warnings: list[str]
    seconds: float
    error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def correct(self) -> bool:
        return self.recommended == self.truth


def _case(args: tuple[str, int, float, str, dict[str, Any]]) -> Row:
    from ..discovery.base import RunContext
    from ..discovery.structure.engine import StructureSelectionEngine
    from ..ingestion.readers import LoadedData
    from ..schemas import DataSchema, DatasetRef, DiscoveryConfiguration, DiscoveryObjective

    truth, seed, noise, root, options = args
    t = time.perf_counter()
    g = make(truth, N, seed)
    if noise > 0:
        g = move_edges(g, noise, seed)
    cfg = DiscoveryConfiguration(engine_id="D16", dataset=DatasetRef(dataset_id="benchmark-graph"),
                                 objective=DiscoveryObjective(task="structure-selection"), seed=seed,
                                 options=options)
    data = LoadedData(kind="network", schema=DataSchema(kind="network"), graph=g)
    try:
        res = StructureSelectionEngine().run(data, cfg, RunContext(data_root=Path(root)))
    except Exception as e:  # reported as a row, never hidden
        return Row(truth, seed, noise, None, [], None, None, {}, [], time.perf_counter() - t, error=repr(e))
    d = res.details
    abc = d["abc"]
    return Row(truth, seed, noise, res.recommended_id, [r["generator"] for r in d["acceptance"] if r["accepted"]],
               abc.get("choice"), abc.get("posterior_probability"),
               {r["generator"]: r["distance"] for r in d["acceptance"]},
               sorted({w.code for w in res.warnings}), time.perf_counter() - t)


def run(quick: bool = False, jobs: int = 1, progress: Callable[[str], None] | None = None,
        cache_root: Path | None = None) -> list[Row]:
    """Run the benchmark; ``jobs`` cases at a time (each case is seeded, so the result does not depend on it)."""
    say = progress or (lambda _m: None)
    options: dict[str, Any] = ({"n_members": 12, "n_boot": 2, "abc_reference": 40} if quick else {})
    seeds = (0,) if quick else SEEDS
    tmp = None
    if cache_root is None:
        tmp = tempfile.TemporaryDirectory(prefix="usde-structure-bench-")
        cache_root = Path(tmp.name)
    cases = [(tr, s, 0.0, str(cache_root), options) for tr, _ in TRUTHS for s in seeds]
    if not quick:
        cases += [(tr, s, NOISE, str(cache_root), options) for tr, _ in TRUTHS for s in seeds]
    cases.append(("directed_random", 0, 0.0, str(cache_root), options))
    rows: list[Row] = []
    try:
        if jobs <= 1:
            for c in cases:
                rows.append(_case(c))
                _say(say, rows[-1])
        else:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                for r in pool.map(_case, cases):
                    rows.append(r)
                    _say(say, r)
    finally:
        if tmp is not None:
            tmp.cleanup()
    return rows


def _say(say: Callable[[str], None], r: Row) -> None:
    say(f"{SHORT[r.truth]} seed={r.seed} noise={r.noise:g}: {SHORT.get(r.recommended, r.recommended)} "
        f"({'ok' if r.correct else 'WRONG'}), ABC {SHORT.get(r.abc_choice, r.abc_choice)}, {r.seconds:.0f} s"
        + (f" error {r.error}" if r.error else ""))


def _matrix(rows: list[Row], key: Callable[[Row], str | None]) -> list[str]:
    names = [t for t, _ in TRUTHS]
    cols = [*names, None]
    out = ["| truth \\ chosen | " + " | ".join(SHORT[c] for c in cols) + " | correct |",
           "|---" * (len(cols) + 2) + "|"]
    for t, label in TRUTHS:
        sel = [r for r in rows if r.truth == t]
        counts = [sum(1 for r in sel if key(r) == c) for c in cols]
        other = sum(1 for r in sel if key(r) not in cols)
        out.append(f"| {label} | " + " | ".join(str(c) for c in counts) + f" | {counts[names.index(t)]} of "
                   f"{len(sel)}" + (f" ({other} other)" if other else "") + " |")
    return out


def summary(rows: list[Row]) -> dict[str, Any]:
    clean = [r for r in rows if r.noise == 0 and r.truth != "directed_random"]
    noisy = [r for r in rows if r.noise > 0]
    return {"clean_correct": sum(r.correct for r in clean), "clean_total": len(clean),
            "abc_correct": sum(r.abc_choice == r.truth for r in clean),
            "noisy_correct": sum(r.correct for r in noisy), "noisy_total": len(noisy),
            "gate_passed": len(clean) == len(SEEDS) * len(TRUTHS) and sum(r.correct for r in clean) >= GATE}


def to_markdown(rows: list[Row]) -> str:
    s = summary(rows)
    clean = [r for r in rows if r.noise == 0 and r.truth != "directed_random"]
    noisy = [r for r in rows if r.noise > 0]
    out = [f"**Gate: {s['clean_correct']} of {s['clean_total']} noise-free cases correct "
           f"({'passed' if s['gate_passed'] else 'not passed'}; the gate is at least {GATE} of 30).** "
           f"The ABC random forest chose correctly in {s['abc_correct']} of {s['clean_total']}.", "",
           "Recommendation (rows: generator that made the graph; columns: generator recommended):", "",
           *_matrix(clean, lambda r: r.recommended), "", "ABC random-forest choice on the same graphs:", "",
           *_matrix(clean, lambda r: r.abc_choice), ""]
    if noisy:
        out += [f"With {NOISE:.0%} of edges moved (not gated): {s['noisy_correct']} of {s['noisy_total']} correct.",
                "", *_matrix(noisy, lambda r: r.recommended), ""]
    out += ["| truth | seed | edges moved | recommended | accepted | ABC choice (posterior) | distance to the truth's "
            "ensemble | warnings | seconds |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d = r.distances.get(r.truth)
        post = f" ({r.abc_posterior:.2f})" if r.abc_posterior is not None else ""
        rec = SHORT.get(r.recommended, r.recommended) if not r.error else f"error: {r.error}"
        out.append(f"| {SHORT[r.truth]} | {r.seed} | {r.noise:.0%} | {rec}{'' if r.correct else ' ✗'} | "
                   f"{', '.join(SHORT.get(a, a) for a in r.accepted) or '—'} | "
                   f"{SHORT.get(r.abc_choice, r.abc_choice) if r.abc_choice else '—'}{post} | "
                   f"{'—' if d is None else f'{d:.2f}'} | {', '.join(r.warnings) or '—'} | {r.seconds:.0f} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":  # pragma: no cover
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 1
    print(to_markdown(run(quick="--quick" in sys.argv, jobs=jobs, progress=lambda m: print(m, file=sys.stderr))))
